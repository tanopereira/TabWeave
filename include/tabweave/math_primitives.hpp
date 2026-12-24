#ifndef TABWEAVE_MATH_PRIMITIVES_HPP
#define TABWEAVE_MATH_PRIMITIVES_HPP

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__APPLE__) && !defined(TABWEAVE_NO_ACCELERATE)
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK 1
#endif
#if defined(__has_include)
#  if __has_include(<vecLib/cblas_new.h>)
#    include <vecLib/cblas_new.h>
#    include <vecLib/vForce.h>
#    define TABWEAVE_HAS_ACCELERATE_VFORCE 1
#  endif
#  if __has_include(<vecLib/thread_api.h>)
#    include <vecLib/thread_api.h>
#    define TABWEAVE_HAS_ACCELERATE_THREAD_API 1
#  endif
#else
#  include <vecLib/cblas_new.h>
#  include <vecLib/vForce.h>
#  define TABWEAVE_HAS_ACCELERATE_VFORCE 1
#endif
#endif

namespace tabweave {

enum class TaskType : int {
  Regression = 0,
  Binary = 1,
  Multiclass = 2
};

enum class AblationStage : int {
  Stage1_SmoothBase = 1,
  Stage2_PlainTrees = 2,
  Stage3_SlopeTrees = 3,
  Stage4_ResidualMLP = 4,
  Stage5_FullBlend = 5
};

namespace math {

// Per-thread Apple Accelerate BLAS threading control (BLASSetThreading is thread-local TLS on macOS)
#ifdef TABWEAVE_HAS_ACCELERATE_THREAD_API
inline void ensure_blas_threading_for_call(bool want_single) noexcept {
  if (__builtin_available(macOS 15.0, *)) {
    thread_local int cached_mode = -1; // -1 = unset, 0 = MULTI, 1 = SINGLE
    const int target = want_single ? 1 : 0;
    const enum BLAS_THREADING cur = BLASGetThreading();
    const int cur_i = (cur == BLAS_THREADING_SINGLE_THREADED) ? 1 : 0;
    if (cached_mode != target || cur_i != target) {
      BLASSetThreading(want_single ? BLAS_THREADING_SINGLE_THREADED
                                   : BLAS_THREADING_MULTI_THREADED);
      cached_mode = target;
    }
  }
}
#else
inline void ensure_blas_threading_for_call(bool) noexcept {}
#endif

inline bool& tl_omp_disabled_flag() noexcept {
  static thread_local bool flag = false;
  return flag;
}

inline bool is_omp_disabled() noexcept {
  return tl_omp_disabled_flag();
}

// Disables all OpenMP/libomp calls on the current std::thread without touching libomp TLS.
struct ScopedDisableOmp {
  bool prev = false;
  ScopedDisableOmp() noexcept : prev(tl_omp_disabled_flag()) {
    tl_omp_disabled_flag() = true;
  }
  ~ScopedDisableOmp() noexcept {
    tl_omp_disabled_flag() = prev;
  }
  ScopedDisableOmp(const ScopedDisableOmp&) = delete;
  ScopedDisableOmp& operator=(const ScopedDisableOmp&) = delete;
};

template <typename Fn>
inline void run_blocks_dyn4(int n_blocks, bool par, Fn&& fn) {
  if (par && !is_omp_disabled()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4)
#endif
    for (int b = 0; b < n_blocks; ++b) {
      fn(b);
    }
  } else {
    for (int b = 0; b < n_blocks; ++b) {
      fn(b);
    }
  }
}

template <typename Fn>
inline void run_for_static(int n, bool par, Fn&& fn) {
  if (par && !is_omp_disabled()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
      fn(i);
    }
  } else {
    for (int i = 0; i < n; ++i) {
      fn(i);
    }
  }
}

inline bool want_single_thread_blas(int64_t flops) noexcept {
  if (is_omp_disabled()) return true;
#ifdef _OPENMP
  if (omp_in_parallel() != 0) return true;
  if (omp_get_max_threads() <= 1) return true;
#endif
  return flops < 10000000LL;
}

// RAII OpenMP thread count & Accelerate BLAS state guard restoring host state on exit
struct OmpThreadsGuard {
  int prev_threads = 0;
  bool changed = false;
#ifdef TABWEAVE_HAS_ACCELERATE_THREAD_API
  bool blas_saved = false;
  enum BLAS_THREADING prev_blas_threading = BLAS_THREADING_MULTI_THREADED;
#endif
  explicit OmpThreadsGuard(int n_threads) noexcept {
#ifdef _OPENMP
    if (n_threads > 0 && !omp_in_parallel()) {
      prev_threads = omp_get_max_threads();
      if (prev_threads != n_threads) {
        omp_set_num_threads(n_threads);
        changed = true;
      }
    }
#else
    (void)n_threads;
#endif
#ifdef TABWEAVE_HAS_ACCELERATE_THREAD_API
#ifdef _OPENMP
    if (!omp_in_parallel())
#endif
    {
      if (__builtin_available(macOS 15.0, *)) {
        prev_blas_threading = BLASGetThreading();
        blas_saved = true;
        if (n_threads == 1 && prev_blas_threading != BLAS_THREADING_SINGLE_THREADED) {
          BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        }
      }
    }
#endif
  }
  ~OmpThreadsGuard() noexcept {
#ifdef TABWEAVE_HAS_ACCELERATE_THREAD_API
    if (blas_saved) {
      if (__builtin_available(macOS 15.0, *)) {
        if (BLASGetThreading() != prev_blas_threading) {
          BLASSetThreading(prev_blas_threading);
        }
      }
    }
#endif
#ifdef _OPENMP
    if (changed && prev_threads > 0) {
      omp_set_num_threads(prev_threads);
    }
#endif
  }
  OmpThreadsGuard(const OmpThreadsGuard&) = delete;
  OmpThreadsGuard& operator=(const OmpThreadsGuard&) = delete;
};

inline uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint32_t lemire_range(uint64_t r64, uint32_t bound) noexcept {
  uint32_t hi32 = static_cast<uint32_t>(r64 >> 32);
  return static_cast<uint32_t>((static_cast<uint64_t>(hi32) * static_cast<uint64_t>(bound)) >> 32);
}

// Deterministic target-stratified (or regression quantile-serpentine) CV fold assignment
inline std::vector<int> make_stratified_folds(const double* y, TaskType task, int N,
                                              int k_folds, uint64_t seed) {
  if (N <= 0) return {};
  if (k_folds <= 1) return std::vector<int>(N, 0);
  std::vector<int> idx(N);
  std::iota(idx.begin(), idx.end(), 0);
  std::vector<uint64_t> row_hash(N);
  for (int i = 0; i < N; ++i) {
    row_hash[i] = splitmix64(static_cast<uint64_t>(i) ^ seed);
  }
  if (y == nullptr) {
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
      return (row_hash[a] != row_hash[b]) ? (row_hash[a] < row_hash[b]) : (a < b);
    });
    std::vector<int> folds(N, 0);
    for (int rank = 0; rank < N; ++rank) folds[idx[rank]] = rank % k_folds;
    return folds;
  }
  if (task == TaskType::Regression) {
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
      double ya = y[a], yb = y[b];
      if (ya != yb) return ya < yb;
      return (row_hash[a] != row_hash[b]) ? (row_hash[a] < row_hash[b]) : (a < b);
    });
    std::vector<int> folds(N, 0);
    for (int rank = 0; rank < N; ++rank) {
      int block = rank / k_folds;
      int rem = rank % k_folds;
      int f = ((block & 1) != 0) ? (k_folds - 1 - rem) : rem;
      folds[idx[rank]] = f;
    }
    return folds;
  }
  std::sort(idx.begin(), idx.end(), [&](int a, int b) {
    int ca = (task == TaskType::Binary) ? ((y[a] > 0.5) ? 1 : 0)
                                        : static_cast<int>(std::llround(y[a]));
    int cb = (task == TaskType::Binary) ? ((y[b] > 0.5) ? 1 : 0)
                                        : static_cast<int>(std::llround(y[b]));
    if (ca != cb) return ca < cb;
    return (row_hash[a] != row_hash[b]) ? (row_hash[a] < row_hash[b]) : (a < b);
  });
  std::vector<int> folds(N, 0);
  int shift = static_cast<int>(seed % static_cast<uint64_t>(k_folds));
  for (int rank = 0; rank < N; ++rank) {
    folds[idx[rank]] = (rank + shift) % k_folds;
  }
  return folds;
}

using LogFn = void (*)(const char*);

inline void log_line(LogFn fn, const char* fmt, ...) {
  char buf[1024];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, args);
  va_end(args);
  if (fn) {
    fn(buf);
  } else {
    std::fputs(buf, stdout);
    std::fflush(stdout);
  }
}

inline const char* task_name(TaskType t) noexcept {
  switch (t) {
    case TaskType::Binary: return "classification";
    case TaskType::Multiclass: return "multiclass";
    default: return "regression";
  }
}

inline const char* loss_metric_name(TaskType t, bool use_ts = false) noexcept {
  switch (t) {
    case TaskType::Binary: return use_ts ? "TS-Ref" : "LogLoss";
    case TaskType::Multiclass: return use_ts ? "MultiTS-Ref" : "MultiLogLoss";
    default: return "RMSE";
  }
}

constexpr double kPi = 3.14159265358979323846;

// Fast SIMD-friendly IEEE-754 + 5th-degree minimax polynomial expf (NaN-safe)
inline float fast_expf(float x) noexcept {
  if (!(x >= -87.3f)) return 0.0f;
  if (x > 88.0f) x = 88.0f;
  float z = x * 1.4426950408889634f;
  float k = std::nearbyintf(z);
  float f = (x - k * 0.693145751953125f) - k * 1.428606765330187e-6f;
  float p = 1.0f + f * (1.0f + f * (0.5000009f + f * (0.1666680f + f * (0.0416520f + f * 0.0083298f))));
  int32_t ki = static_cast<int32_t>(k) + 127;
  uint32_t bits = static_cast<uint32_t>(ki) << 23;
  float scale;
  std::memcpy(&scale, &bits, sizeof(float));
  return p * scale;
}

// Smooth outlier-safe clipping: z / sqrt(1 + (z/c)^2), bounded in (-c, c)
inline double soft_clip(double z, double c = 8.0) noexcept {
  if (std::isnan(z)) return 0.0;
  if (std::isinf(z)) return std::copysign(c, z);
  double s = z / c;
  if (std::abs(s) > 1e8) return std::copysign(c, z);
  return z / std::sqrt(1.0 + s * s);
}

inline float soft_clip_f(float z, float c = 8.0f) noexcept {
  if (std::isnan(z)) return 0.0f;
  if (std::isinf(z)) return std::copysign(c, z);
  float s = z / c;
  if (std::abs(s) > 1e4f) return std::copysign(c, z);
  return z / std::sqrt(1.0f + s * s);
}

// Acklam's rational minimax inverse standard normal CDF (max rel error < 1.15e-9)
inline double norm_inv_cdf(double p) noexcept {
  if (!std::isfinite(p)) return 0.0;
  p = std::clamp(p, 1e-6, 1.0 - 1e-6);
  static constexpr double a[6] = {
      -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
  static constexpr double b[5] = {
      -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01};
  static constexpr double c[6] = {
      -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
  static constexpr double d[4] = {
      7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00};
  constexpr double p_low = 0.02425;
  constexpr double p_high = 1.0 - p_low;
  double x = 0.0;
  if (p < p_low) {
    double q = std::sqrt(-2.0 * std::log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  } else if (p <= p_high) {
    double q = p - 0.5;
    double r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
  } else {
    double q = std::sqrt(-2.0 * std::log(1.0 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  }
  return std::clamp(x, -4.5, 4.5);
}

inline float silu_f(float z) noexcept {
  if (z > 20.0f) return z;
  if (z < -87.3f) return 0.0f;
  if (z < -20.0f) return z * fast_expf(z);
  return z / (1.0f + fast_expf(-z));
}

inline float silu_grad_from_pre(float z) noexcept {
  if (z > 20.0f) return 1.0f;
  if (z < -87.3f) return 0.0f;
  if (z < -20.0f) return fast_expf(z) * (1.0f + z);
  float sig = 1.0f / (1.0f + fast_expf(-z));
  return sig * (1.0f + z * (1.0f - sig));
}

// Column-major FP32 GEMM wrapper dispatching to Apple Accelerate AMX/BLAS
inline void gemm_f32_raw(bool transA, bool transB, int M, int N, int K,
                         const float* A, int lda,
                         const float* B, int ldb,
                         float* C, int ldc,
                         float alpha = 1.0f, float beta = 0.0f) {
  if (M <= 0 || N <= 0) return;
  if (K <= 0 || alpha == 0.0f) {
    for (int col = 0; col < N; ++col) {
      float* cp = C + static_cast<size_t>(col) * static_cast<size_t>(ldc);
      if (beta == 0.0f) {
        std::fill(cp, cp + M, 0.0f);
      } else if (beta != 1.0f) {
        for (int row = 0; row < M; ++row) cp[row] *= beta;
      }
    }
    return;
  }
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  ensure_blas_threading_for_call(want_single_thread_blas(
      2LL * static_cast<int64_t>(M) * static_cast<int64_t>(N) * static_cast<int64_t>(K)));
  cblas_sgemm(CblasColMajor,
              transA ? CblasTrans : CblasNoTrans,
              transB ? CblasTrans : CblasNoTrans,
              M, N, K, alpha,
              A, lda,
              B, ldb,
              beta,
              C, ldc);
#else
  using ConstMatMap = Eigen::Map<const Eigen::MatrixXf, 0, Eigen::OuterStride<>>;
  using MatMap = Eigen::Map<Eigen::MatrixXf, 0, Eigen::OuterStride<>>;
  ConstMatMap A_map(A, transA ? K : M, transA ? M : K, Eigen::OuterStride<>(lda));
  ConstMatMap B_map(B, transB ? N : K, transB ? K : N, Eigen::OuterStride<>(ldb));
  MatMap C_map(C, M, N, Eigen::OuterStride<>(ldc));
  if (beta == 0.0f) {
    if (!transA && !transB) C_map.noalias() = (A_map * B_map) * alpha;
    else if (!transA && transB) C_map.noalias() = (A_map * B_map.transpose()) * alpha;
    else if (transA && !transB) C_map.noalias() = (A_map.transpose() * B_map) * alpha;
    else C_map.noalias() = (A_map.transpose() * B_map.transpose()) * alpha;
  } else {
    if (beta != 1.0f) C_map *= beta;
    if (!transA && !transB) C_map.noalias() += (A_map * B_map) * alpha;
    else if (!transA && transB) C_map.noalias() += (A_map * B_map.transpose()) * alpha;
    else if (transA && !transB) C_map.noalias() += (A_map.transpose() * B_map) * alpha;
    else C_map.noalias() += (A_map.transpose() * B_map.transpose()) * alpha;
  }
#endif
}

inline void gemm_f32(bool transA, bool transB, int M, int N, int K,
                     const Eigen::MatrixXf& A, const Eigen::MatrixXf& B,
                     Eigen::MatrixXf& C, float alpha = 1.0f, float beta = 0.0f) {
  gemm_f32_raw(transA, transB, M, N, K,
               A.data(), static_cast<int>(A.outerStride()),
               B.data(), static_cast<int>(B.outerStride()),
               C.data(), static_cast<int>(C.outerStride()),
               alpha, beta);
}

inline void gemm_f64_raw(bool transA, bool transB, int M, int N, int K,
                         const double* A, int lda,
                         const double* B, int ldb,
                         double* C, int ldc,
                         double alpha = 1.0, double beta = 0.0) {
  if (M <= 0 || N <= 0) return;
  if (K <= 0 || alpha == 0.0) {
    for (int col = 0; col < N; ++col) {
      double* cp = C + static_cast<size_t>(col) * static_cast<size_t>(ldc);
      if (beta == 0.0) {
        std::fill(cp, cp + M, 0.0);
      } else if (beta != 1.0) {
        for (int row = 0; row < M; ++row) cp[row] *= beta;
      }
    }
    return;
  }
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  ensure_blas_threading_for_call(want_single_thread_blas(
      2LL * static_cast<int64_t>(M) * static_cast<int64_t>(N) * static_cast<int64_t>(K)));
  cblas_dgemm(CblasColMajor,
              transA ? CblasTrans : CblasNoTrans,
              transB ? CblasTrans : CblasNoTrans,
              M, N, K, alpha,
              A, lda,
              B, ldb,
              beta,
              C, ldc);
#else
  using ConstMatMap = Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
  using MatMap = Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
  ConstMatMap A_map(A, transA ? K : M, transA ? M : K, Eigen::OuterStride<>(lda));
  ConstMatMap B_map(B, transB ? N : K, transB ? K : N, Eigen::OuterStride<>(ldb));
  MatMap C_map(C, M, N, Eigen::OuterStride<>(ldc));
  if (beta == 0.0) {
    if (!transA && !transB) C_map.noalias() = (A_map * B_map) * alpha;
    else if (!transA && transB) C_map.noalias() = (A_map * B_map.transpose()) * alpha;
    else if (transA && !transB) C_map.noalias() = (A_map.transpose() * B_map) * alpha;
    else C_map.noalias() = (A_map.transpose() * B_map.transpose()) * alpha;
  } else {
    if (beta != 1.0) C_map *= beta;
    if (!transA && !transB) C_map.noalias() += (A_map * B_map) * alpha;
    else if (!transA && transB) C_map.noalias() += (A_map * B_map.transpose()) * alpha;
    else if (transA && !transB) C_map.noalias() += (A_map.transpose() * B_map) * alpha;
    else C_map.noalias() += (A_map.transpose() * B_map.transpose()) * alpha;
  }
#endif
}

inline void gemv_f64_raw(bool transA, int M, int N,
                         const double* A, int lda,
                         const double* x, double* y,
                         double alpha = 1.0, double beta = 0.0) {
  int len_x = transA ? M : N;
  int len_y = transA ? N : M;
  if (len_y <= 0) return;
  if (len_x <= 0 || alpha == 0.0) {
    if (beta == 0.0) std::fill(y, y + len_y, 0.0);
    else if (beta != 1.0) for (int i = 0; i < len_y; ++i) y[i] *= beta;
    return;
  }
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  ensure_blas_threading_for_call(want_single_thread_blas(
      2LL * static_cast<int64_t>(M) * static_cast<int64_t>(N)));
  cblas_dgemv(CblasColMajor,
              transA ? CblasTrans : CblasNoTrans,
              M, N, alpha, A, lda, x, 1, beta, y, 1);
#else
  Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> A_map(A, M, N, Eigen::OuterStride<>(lda));
  Eigen::Map<const Eigen::VectorXd> x_map(x, len_x);
  Eigen::Map<Eigen::VectorXd> y_map(y, len_y);
  if (beta == 0.0) {
    if (!transA) y_map.noalias() = (A_map * x_map) * alpha;
    else y_map.noalias() = (A_map.transpose() * x_map) * alpha;
  } else {
    if (beta != 1.0) y_map *= beta;
    if (!transA) y_map.noalias() += (A_map * x_map) * alpha;
    else y_map.noalias() += (A_map.transpose() * x_map) * alpha;
  }
#endif
}

inline void gemv_f32_raw(bool transA, int M, int N,
                         const float* A, int lda,
                         const float* x, float* y,
                         float alpha = 1.0f, float beta = 0.0f) {
  int len_x = transA ? M : N;
  int len_y = transA ? N : M;
  if (len_y <= 0) return;
  if (len_x <= 0 || alpha == 0.0f) {
    if (beta == 0.0f) std::fill(y, y + len_y, 0.0f);
    else if (beta != 1.0f) for (int i = 0; i < len_y; ++i) y[i] *= beta;
    return;
  }
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  ensure_blas_threading_for_call(want_single_thread_blas(
      2LL * static_cast<int64_t>(M) * static_cast<int64_t>(N)));
  cblas_sgemv(CblasColMajor,
              transA ? CblasTrans : CblasNoTrans,
              M, N, alpha, A, lda, x, 1, beta, y, 1);
#else
  Eigen::Map<const Eigen::MatrixXf, 0, Eigen::OuterStride<>> A_map(A, M, N, Eigen::OuterStride<>(lda));
  Eigen::Map<const Eigen::VectorXf> x_map(x, len_x);
  Eigen::Map<Eigen::VectorXf> y_map(y, len_y);
  if (beta == 0.0f) {
    if (!transA) y_map.noalias() = (A_map * x_map) * alpha;
    else y_map.noalias() = (A_map.transpose() * x_map) * alpha;
  } else {
    if (beta != 1.0f) y_map *= beta;
    if (!transA) y_map.noalias() += (A_map * x_map) * alpha;
    else y_map.noalias() += (A_map.transpose() * x_map) * alpha;
  }
#endif
}

inline void vcos_f32(int n, const float* in, float* out) noexcept {
  if (n <= 0) return;
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  vvcosf(out, in, &n);
#else
  for (int i = 0; i < n; ++i) out[i] = std::cos(in[i]);
#endif
}

inline void vsin_f32(int n, const float* in, float* out) noexcept {
  if (n <= 0) return;
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  vvsinf(out, in, &n);
#else
  for (int i = 0; i < n; ++i) out[i] = std::sin(in[i]);
#endif
}

inline void vexp_f32(int n, const float* in, float* out) noexcept {
  if (n <= 0) return;
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  vvexpf(out, in, &n);
#else
  for (int i = 0; i < n; ++i) out[i] = std::exp(in[i]);
#endif
}

inline void vtanh_f32(int n, const float* in, float* out) noexcept {
  if (n <= 0) return;
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  vvtanhf(out, in, &n);
#else
  for (int i = 0; i < n; ++i) out[i] = std::tanh(in[i]);
#endif
}

inline void vexp_f64(int n, const double* in, double* out) noexcept {
  if (n <= 0) return;
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  vvexp(out, in, &n);
#else
  for (int i = 0; i < n; ++i) out[i] = std::exp(in[i]);
#endif
}

inline void vlog1p_f64(int n, const double* in, double* out) noexcept {
  if (n <= 0) return;
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  vvlog1p(out, in, &n);
#else
  for (int i = 0; i < n; ++i) out[i] = std::log1p(in[i]);
#endif
}

inline void vlog_f64(int n, const double* in, double* out) noexcept {
  if (n <= 0) return;
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  vvlog(out, in, &n);
#else
  for (int i = 0; i < n; ++i) out[i] = std::log(in[i]);
#endif
}

// sin_out is first output, cos_out is second output (matches Apple Accelerate vvsincosf)
inline void vsincos_f32(int n, const float* in, float* sin_out, float* cos_out) noexcept {
  if (n <= 0) return;
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  vvsincosf(sin_out, cos_out, in, &n);
#else
  for (int i = 0; i < n; ++i) {
    sin_out[i] = std::sin(in[i]);
    cos_out[i] = std::cos(in[i]);
  }
#endif
}

// Column-major symmetric rank-k update into lower triangle: C_low = alpha * A_op * A_op^T + beta * C_low
inline void syrk_f64_lower(bool transA, int N, int K,
                           const double* A, int lda,
                           double* C, int ldc,
                           double alpha = 1.0, double beta = 0.0) {
  if (N <= 0) return;
  if (K <= 0 || alpha == 0.0) {
    for (int col = 0; col < N; ++col) {
      double* cp = C + static_cast<size_t>(col) * static_cast<size_t>(ldc);
      if (beta == 0.0) {
        for (int row = col; row < N; ++row) cp[row] = 0.0;
      } else if (beta != 1.0) {
        for (int row = col; row < N; ++row) cp[row] *= beta;
      }
    }
    return;
  }
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  ensure_blas_threading_for_call(want_single_thread_blas(
      static_cast<int64_t>(N) * static_cast<int64_t>(N) * static_cast<int64_t>(K)));
  cblas_dsyrk(CblasColMajor, CblasLower, transA ? CblasTrans : CblasNoTrans,
              N, K, alpha, A, lda, beta, C, ldc);
#else
  using ConstMatMap = Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
  using MatMap = Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
  ConstMatMap A_map(A, transA ? K : N, transA ? N : K, Eigen::OuterStride<>(lda));
  MatMap C_map(C, N, N, Eigen::OuterStride<>(ldc));
  if (beta == 0.0) {
    C_map.triangularView<Eigen::Lower>().setZero();
  } else if (beta != 1.0) {
    C_map.triangularView<Eigen::Lower>() *= beta;
  }
  if (transA) {
    C_map.selfadjointView<Eigen::Lower>().rankUpdate(A_map.transpose(), alpha);
  } else {
    C_map.selfadjointView<Eigen::Lower>().rankUpdate(A_map, alpha);
  }
#endif
}

inline void syrk_f32_lower(bool transA, int N, int K,
                           const float* A, int lda,
                           float* C, int ldc,
                           float alpha = 1.0f, float beta = 0.0f) {
  if (N <= 0) return;
  if (K <= 0 || alpha == 0.0f) {
    for (int col = 0; col < N; ++col) {
      float* cp = C + static_cast<size_t>(col) * static_cast<size_t>(ldc);
      if (beta == 0.0f) {
        for (int row = col; row < N; ++row) cp[row] = 0.0f;
      } else if (beta != 1.0f) {
        for (int row = col; row < N; ++row) cp[row] *= beta;
      }
    }
    return;
  }
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  ensure_blas_threading_for_call(want_single_thread_blas(
      static_cast<int64_t>(N) * static_cast<int64_t>(N) * static_cast<int64_t>(K)));
  cblas_ssyrk(CblasColMajor, CblasLower, transA ? CblasTrans : CblasNoTrans,
              N, K, alpha, A, lda, beta, C, ldc);
#else
  using ConstMatMap = Eigen::Map<const Eigen::MatrixXf, 0, Eigen::OuterStride<>>;
  using MatMap = Eigen::Map<Eigen::MatrixXf, 0, Eigen::OuterStride<>>;
  ConstMatMap A_map(A, transA ? K : N, transA ? N : K, Eigen::OuterStride<>(lda));
  MatMap C_map(C, N, N, Eigen::OuterStride<>(ldc));
  if (beta == 0.0f) {
    C_map.triangularView<Eigen::Lower>().setZero();
  } else if (beta != 1.0f) {
    C_map.triangularView<Eigen::Lower>() *= beta;
  }
  if (transA) {
    C_map.selfadjointView<Eigen::Lower>().rankUpdate(A_map.transpose(), alpha);
  } else {
    C_map.selfadjointView<Eigen::Lower>().rankUpdate(A_map, alpha);
  }
#endif
}

inline void mirror_lower_to_upper(int N, double* C, int ldc) noexcept {
  for (int col = 0; col < N; ++col) {
    const double* c_ptr = C + static_cast<size_t>(col) * static_cast<size_t>(ldc);
    for (int row = col + 1; row < N; ++row) {
      C[static_cast<size_t>(row) * static_cast<size_t>(ldc) + col] = c_ptr[row];
    }
  }
}

// Solve L * X = B in-place for lower-triangular L (M x M) and column-major B (M x N)
inline void trsm_f64_left_lower(int M, int N, const double* L, int ldl,
                                double* B, int ldb) {
  if (M <= 0 || N <= 0) return;
#ifdef TABWEAVE_HAS_ACCELERATE_VFORCE
  ensure_blas_threading_for_call(want_single_thread_blas(
      static_cast<int64_t>(M) * static_cast<int64_t>(M) * static_cast<int64_t>(N)));
  cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit,
              M, N, 1.0, L, ldl, B, ldb);
#else
  Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> L_map(L, M, M, Eigen::OuterStride<>(ldl));
  Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>> B_map(B, M, N, Eigen::OuterStride<>(ldb));
  L_map.triangularView<Eigen::Lower>().solveInPlace(B_map);
#endif
}

// Box-constrained quadratic solver via projected Gauss-Seidel on z = w_out - w_cur:
// min_{lo <= w_cur + z <= hi} 0.5 * z^T H z + g^T z
inline void solve_box_qp(int d, const double* H_colmajor, const double* g,
                         const double* w_cur, const double* lo, const double* hi,
                         double* w_out, int n_sweeps = 24) {
  if (d <= 0) return;
  for (int a = 0; a < d; ++a) w_out[a] = std::clamp(w_cur[a], lo[a], hi[a]);
  for (int sweep = 0; sweep < n_sweeps; ++sweep) {
    double max_chg = 0.0;
    for (int a = 0; a < d; ++a) {
      double h_aa = H_colmajor[a * d + a];
      if (!std::isfinite(h_aa) || h_aa <= 1e-12) continue;
      double grad_a = g[a];
      for (int b = 0; b < d; ++b) {
        grad_a += H_colmajor[b * d + a] * (w_out[b] - w_cur[b]);
      }
      if (!std::isfinite(grad_a)) continue;
      double w_new = std::clamp(w_out[a] - grad_a / h_aa, lo[a], hi[a]);
      max_chg = std::max(max_chg, std::abs(w_new - w_out[a]));
      w_out[a] = w_new;
    }
    if (max_chg < 1e-8) break;
  }
}

// Compute exact first and second derivatives (g_i, h_i) w.r.t. column-major logits eta(n, out_dim)
inline void compute_gradients_hessians(TaskType task, int n, int out_dim,
                                       const double* eta, const double* y,
                                       double* g, double* h,
                                       double huber_delta = 0.0,
                                       const double* sample_weight = nullptr) {
  if (n <= 0 || out_dim <= 0) return;
  if (task == TaskType::Regression) {
    if (huber_delta > 0.0) {
      double inv_d = 1.0 / huber_delta;
      for (int i = 0; i < n; ++i) {
        double r = eta[i] - y[i];
        double s = r * inv_d;
        if (std::isnan(r)) { g[i] = 0.0; h[i] = sample_weight ? (sample_weight[i] * 1e-4) : 1e-4; continue; }
        double gv, hv;
        if (std::isinf(r) || std::abs(s) > 1e8) {
          gv = std::copysign(huber_delta, r);
          hv = 1e-4;
        } else {
          double denom = std::sqrt(1.0 + s * s);
          gv = r / denom;
          hv = std::max(1e-4, 1.0 / (denom * denom * denom));
        }
        if (sample_weight) {
          double wi = sample_weight[i];
          gv *= wi;
          hv *= wi;
        }
        g[i] = gv;
        h[i] = hv;
      }
    } else {
      for (int i = 0; i < n; ++i) {
        double wi = sample_weight ? sample_weight[i] : 1.0;
        g[i] = wi * (eta[i] - y[i]);
        h[i] = wi;
      }
    }
  } else if (task == TaskType::Binary) {
    for (int i = 0; i < n; ++i) {
      double e = std::clamp(eta[i], -30.0, 30.0);
      double p = 1.0 / (1.0 + std::exp(-e));
      double wi = sample_weight ? sample_weight[i] : 1.0;
      g[i] = wi * (p - y[i]);
      h[i] = wi * std::max(1e-6, p * (1.0 - p));
    }
  } else {
    if (out_dim < 2) return;
    for (int i = 0; i < n; ++i) {
      double max_e = eta[i];
      for (int c = 1; c < out_dim; ++c) {
        double ec = eta[static_cast<size_t>(c) * n + i];
        if (ec > max_e) max_e = ec;
      }
      double sum_exp = 0.0;
      for (int c = 0; c < out_dim; ++c) {
        double d = std::clamp(eta[static_cast<size_t>(c) * n + i] - max_e, -60.0, 0.0);
        double ep = std::exp(d);
        g[static_cast<size_t>(c) * n + i] = ep;
        sum_exp += ep;
      }
      double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : (1.0 / out_dim);
      int cls = std::clamp(static_cast<int>(std::llround(y[i])), 0, out_dim - 1);
      double wi = sample_weight ? sample_weight[i] : 1.0;
      for (int c = 0; c < out_dim; ++c) {
        size_t idx = static_cast<size_t>(c) * n + i;
        double p = g[idx] * inv_sum;
        g[idx] = wi * (p - ((c == cls) ? 1.0 : 0.0));
        h[idx] = wi * std::max(1e-6, p * (1.0 - p));
      }
    }
  }
}

// Compute exact gradients and hessians for indexed rows [li0, li1) -> offsets [li0, li1) in g_sub/h_sub
// (g_sub/h_sub have leading dimension total_m = rows.size())
inline void compute_gradients_hessians_indexed_range(TaskType task, int n, int out_dim,
                                                     const std::vector<int>& rows,
                                                     int li0, int li1,
                                                     const double* eta, const double* y,
                                                     double* g_sub, double* h_sub,
                                                     double huber_delta = 0.0,
                                                     const double* sample_weight = nullptr) {
  const int m = static_cast<int>(rows.size());
  li0 = std::max(0, li0);
  li1 = std::min(m, li1);
  if (n <= 0 || li0 >= li1 || out_dim <= 0) return;
  constexpr int kVecBuf = 4096;
  if (task == TaskType::Regression) {
    if (huber_delta > 0.0) {
      double inv_d = 1.0 / huber_delta;
      for (int li = li0; li < li1; ++li) {
        int i = rows[li];
        double r = eta[i] - y[i];
        double s = r * inv_d;
        double wi = sample_weight ? sample_weight[i] : 1.0;
        if (std::isnan(r)) { g_sub[li] = 0.0; h_sub[li] = wi * 1e-4; continue; }
        if (std::isinf(r) || std::abs(s) > 1e8) {
          g_sub[li] = wi * std::copysign(huber_delta, r);
          h_sub[li] = wi * 1e-4;
        } else {
          double denom = std::sqrt(1.0 + s * s);
          g_sub[li] = wi * (r / denom);
          h_sub[li] = wi * std::max(1e-4, 1.0 / (denom * denom * denom));
        }
      }
    } else if (sample_weight) {
      for (int li = li0; li < li1; ++li) {
        int i = rows[li];
        double wi = sample_weight[i];
        g_sub[li] = wi * (eta[i] - y[i]);
        h_sub[li] = wi;
      }
    } else {
      for (int li = li0; li < li1; ++li) {
        int i = rows[li];
        g_sub[li] = eta[i] - y[i];
        h_sub[li] = 1.0;
      }
    }
  } else if (task == TaskType::Binary) {
    double buf[kVecBuf];
    for (int st = li0; st < li1; st += kVecBuf) {
      int cnt = std::min(kVecBuf, li1 - st);
      for (int k = 0; k < cnt; ++k) {
        int i = rows[st + k];
        buf[k] = -std::clamp(eta[i], -30.0, 30.0);
      }
      vexp_f64(cnt, buf, buf);
      if (sample_weight) {
        for (int k = 0; k < cnt; ++k) {
          int li = st + k;
          int i = rows[li];
          double p = 1.0 / (1.0 + buf[k]);
          double wi = sample_weight[i];
          g_sub[li] = wi * (p - y[i]);
          h_sub[li] = wi * std::max(1e-6, p * (1.0 - p));
        }
      } else {
        for (int k = 0; k < cnt; ++k) {
          int li = st + k;
          int i = rows[li];
          double p = 1.0 / (1.0 + buf[k]);
          g_sub[li] = p - y[i];
          h_sub[li] = std::max(1e-6, p * (1.0 - p));
        }
      }
    }
  } else {
    if (out_dim < 2) return;
    double buf[kVecBuf];
    const int row_chunk = std::max(1, kVecBuf / out_dim);
    for (int st = li0; st < li1; st += row_chunk) {
      int r_cnt = std::min(row_chunk, li1 - st);
      if (out_dim <= kVecBuf) {
        for (int k = 0; k < r_cnt; ++k) {
          int i = rows[st + k];
          double max_e = eta[i];
          for (int c = 1; c < out_dim; ++c) {
            double ec = eta[static_cast<size_t>(c) * n + i];
            if (ec > max_e) max_e = ec;
          }
          double* row_b = buf + static_cast<size_t>(k) * out_dim;
          for (int c = 0; c < out_dim; ++c) {
            row_b[c] = std::clamp(eta[static_cast<size_t>(c) * n + i] - max_e, -60.0, 0.0);
          }
        }
        vexp_f64(r_cnt * out_dim, buf, buf);
        for (int k = 0; k < r_cnt; ++k) {
          int li = st + k;
          int i = rows[li];
          const double* row_b = buf + static_cast<size_t>(k) * out_dim;
          double sum_exp = 0.0;
          for (int c = 0; c < out_dim; ++c) sum_exp += row_b[c];
          double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : (1.0 / out_dim);
          int cls = std::clamp(static_cast<int>(std::llround(y[i])), 0, out_dim - 1);
          if (sample_weight) {
            double wi = sample_weight[i];
            for (int c = 0; c < out_dim; ++c) {
              size_t idx_out = static_cast<size_t>(c) * m + li;
              double p = row_b[c] * inv_sum;
              g_sub[idx_out] = wi * (p - ((c == cls) ? 1.0 : 0.0));
              h_sub[idx_out] = wi * std::max(1e-6, p * (1.0 - p));
            }
          } else {
            for (int c = 0; c < out_dim; ++c) {
              size_t idx_out = static_cast<size_t>(c) * m + li;
              double p = row_b[c] * inv_sum;
              g_sub[idx_out] = p - ((c == cls) ? 1.0 : 0.0);
              h_sub[idx_out] = std::max(1e-6, p * (1.0 - p));
            }
          }
        }
      } else {
        for (int k = 0; k < r_cnt; ++k) {
          int li = st + k;
          int i = rows[li];
          double max_e = eta[i];
          for (int c = 1; c < out_dim; ++c) {
            double ec = eta[static_cast<size_t>(c) * n + i];
            if (ec > max_e) max_e = ec;
          }
          double sum_exp = 0.0;
          for (int c = 0; c < out_dim; ++c) {
            double d = std::clamp(eta[static_cast<size_t>(c) * n + i] - max_e, -60.0, 0.0);
            double ep = std::exp(d);
            g_sub[static_cast<size_t>(c) * m + li] = ep;
            sum_exp += ep;
          }
          double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : (1.0 / out_dim);
          int cls = std::clamp(static_cast<int>(std::llround(y[i])), 0, out_dim - 1);
          if (sample_weight) {
            double wi = sample_weight[i];
            for (int c = 0; c < out_dim; ++c) {
              size_t idx_out = static_cast<size_t>(c) * m + li;
              double p = g_sub[idx_out] * inv_sum;
              g_sub[idx_out] = wi * (p - ((c == cls) ? 1.0 : 0.0));
              h_sub[idx_out] = wi * std::max(1e-6, p * (1.0 - p));
            }
          } else {
            for (int c = 0; c < out_dim; ++c) {
              size_t idx_out = static_cast<size_t>(c) * m + li;
              double p = g_sub[idx_out] * inv_sum;
              g_sub[idx_out] = p - ((c == cls) ? 1.0 : 0.0);
              h_sub[idx_out] = std::max(1e-6, p * (1.0 - p));
            }
          }
        }
      }
    }
  }
}

// Compute exact gradients and hessians only for indexed rows -> compact column-major (M x out_dim)
inline void compute_gradients_hessians_indexed(TaskType task, int n, int out_dim,
                                               const std::vector<int>& rows,
                                               const double* eta, const double* y,
                                               double* g_sub, double* h_sub,
                                               double huber_delta = 0.0,
                                               const double* sample_weight = nullptr) {
  compute_gradients_hessians_indexed_range(task, n, out_dim, rows, 0,
                                           static_cast<int>(rows.size()),
                                           eta, y, g_sub, h_sub, huber_delta, sample_weight);
}

// Convert column-major raw logits eta(n, out_dim) to predictions (probabilities for cls/multiclass)
inline void logits_to_predictions(TaskType task, int n, int out_dim,
                                  const double* eta, double* preds) {
  if (n <= 0) return;
  if (task == TaskType::Regression) {
    std::memcpy(preds, eta, static_cast<size_t>(n) * sizeof(double));
  } else if (task == TaskType::Binary) {
    for (int i = 0; i < n; ++i) {
      double e = std::clamp(eta[i], -34.0, 34.0);
      preds[i] = 1.0 / (1.0 + std::exp(-e));
    }
  } else {
    for (int i = 0; i < n; ++i) {
      double max_e = eta[i];
      for (int c = 1; c < out_dim; ++c) {
        double ec = eta[static_cast<size_t>(c) * n + i];
        if (ec > max_e) max_e = ec;
      }
      double sum_exp = 0.0;
      for (int c = 0; c < out_dim; ++c) {
        double d = std::clamp(eta[static_cast<size_t>(c) * n + i] - max_e, -60.0, 0.0);
        double ep = std::exp(d);
        preds[static_cast<size_t>(c) * n + i] = ep;
        sum_exp += ep;
      }
      double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : (1.0 / out_dim);
      for (int c = 0; c < out_dim; ++c) {
        preds[static_cast<size_t>(c) * n + i] *= inv_sum;
      }
    }
  }
}

inline double compute_rmse(int n, const double* y_true, const double* y_pred) {
  if (n <= 0) return 0.0;
  double sse = 0.0;
  for (int i = 0; i < n; ++i) {
    double d = y_true[i] - y_pred[i];
    sse += d * d;
  }
  return std::sqrt(sse / static_cast<double>(n));
}

inline double compute_r2(int n, const double* y_true, const double* y_pred) {
  if (n <= 0) return 0.0;
  double sum_y = 0.0;
  for (int i = 0; i < n; ++i) sum_y += y_true[i];
  double mean_y = sum_y / static_cast<double>(n);
  double sse = 0.0, sst = 0.0;
  for (int i = 0; i < n; ++i) {
    double r = y_true[i] - y_pred[i];
    double t = y_true[i] - mean_y;
    sse += r * r;
    sst += t * t;
  }
  if (sst < 1e-18) return 0.0;
  return 1.0 - sse / sst;
}

inline double compute_logloss(int n, const double* y_true, const double* p_pred) {
  if (n <= 0) return 0.0;
  double ll = 0.0;
  for (int i = 0; i < n; ++i) {
    double p = std::clamp(p_pred[i], 1e-15, 1.0 - 1e-15);
    double y = (y_true[i] > 0.5) ? 1.0 : 0.0;
    ll -= (y * std::log(p) + (1.0 - y) * std::log(1.0 - p));
  }
  return ll / static_cast<double>(n);
}

inline double compute_roc_auc(int n, const double* y_true, const double* scores) {
  if (n <= 1) return 0.5;
  std::vector<std::pair<double, int>> items(n);
  int n_pos = 0, n_neg = 0;
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(scores[i])) return 0.5;
    int y = (y_true[i] > 0.5) ? 1 : 0;
    n_pos += y;
    n_neg += (1 - y);
    items[i] = {scores[i], y};
  }
  if (n_pos == 0 || n_neg == 0) return 0.5;
  std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
    return a.first < b.first;
  });
  double rank_sum_pos = 0.0;
  int i = 0;
  while (i < n) {
    int j = i + 1;
    while (j < n && items[j].first == items[i].first) ++j;
    double avg_rank = 0.5 * (static_cast<double>(i + 1) + static_cast<double>(j));
    int pos_in_tie = 0;
    for (int k = i; k < j; ++k) pos_in_tie += items[k].second;
    rank_sum_pos += avg_rank * static_cast<double>(pos_in_tie);
    i = j;
  }
  return (rank_sum_pos - 0.5 * static_cast<double>(n_pos) * static_cast<double>(n_pos + 1)) /
         (static_cast<double>(n_pos) * static_cast<double>(n_neg));
}

inline double compute_multiclass_logloss(int n, int n_classes, const double* y_true_cls, const double* probs) {
  if (n <= 0 || n_classes <= 0) return 0.0;
  double ll = 0.0;
  for (int i = 0; i < n; ++i) {
    int cls = std::clamp(static_cast<int>(std::llround(y_true_cls[i])), 0, n_classes - 1);
    double p = std::clamp(probs[static_cast<size_t>(cls) * n + i], 1e-15, 1.0);
    ll -= std::log(p);
  }
  return ll / static_cast<double>(n);
}

inline double compute_accuracy(int n, int n_classes, const double* y_true_cls, const double* probs) {
  if (n <= 0 || n_classes <= 0) return 0.0;
  int correct = 0;
  for (int i = 0; i < n; ++i) {
    int best_c = 0;
    double best_p = probs[i];
    for (int c = 1; c < n_classes; ++c) {
      double p = probs[static_cast<size_t>(c) * n + i];
      if (p > best_p) {
        best_p = p;
        best_c = c;
      }
    }
    int cls = static_cast<int>(std::llround(y_true_cls[i]));
    if (best_c == cls) ++correct;
  }
  return static_cast<double>(correct) / static_cast<double>(n);
}

inline bool can_parallel_loss_blocks(int n_blocks) noexcept {
  if (n_blocks < 2 || is_omp_disabled()) return false;
#ifdef _OPENMP
  return omp_in_parallel() == 0;
#else
  return false;
#endif
}

inline double compute_task_loss_from_eta(TaskType task, int n, int out_dim,
                                         const double* eta, const double* y,
                                         const double* sample_weight = nullptr) {
  if (n <= 0) return 0.0;
  constexpr int kLossBlock = 4096;
  const bool use_blocked = (n >= 16384);
  const int n_blocks = use_blocked ? ((n + kLossBlock - 1) / kLossBlock) : 1;
  const bool par = use_blocked && can_parallel_loss_blocks(n_blocks);

  if (task == TaskType::Regression) {
    if (!sample_weight) {
      auto eval_block = [&](int i0, int i1) noexcept -> double {
        double sse = 0.0;
        for (int i = i0; i < i1; ++i) {
          double d = eta[i] - y[i];
          sse += d * d;
        }
        return sse;
      };
      double sse = 0.0;
      if (use_blocked) {
        std::vector<double> blk(n_blocks, 0.0);
        run_blocks_dyn4(n_blocks, par, [&](int b) {
          int i0 = b * kLossBlock;
          blk[b] = eval_block(i0, std::min(n, i0 + kLossBlock));
        });
        for (int b = 0; b < n_blocks; ++b) sse += blk[b];
      } else {
        sse = eval_block(0, n);
      }
      return 0.5 * sse / static_cast<double>(n);
    }
    auto eval_block_w = [&](int i0, int i1, double& out_w) noexcept -> double {
      double sse = 0.0, sw = 0.0;
      for (int i = i0; i < i1; ++i) {
        double wi = sample_weight[i];
        double d = eta[i] - y[i];
        sse += wi * d * d;
        sw += wi;
      }
      out_w = sw;
      return sse;
    };
    double sse = 0.0, sum_w = 0.0;
    if (use_blocked) {
      std::vector<double> blk(n_blocks, 0.0), blk_w(n_blocks, 0.0);
      run_blocks_dyn4(n_blocks, par, [&](int b) {
        int i0 = b * kLossBlock;
        blk[b] = eval_block_w(i0, std::min(n, i0 + kLossBlock), blk_w[b]);
      });
      for (int b = 0; b < n_blocks; ++b) {
        sse += blk[b];
        sum_w += blk_w[b];
      }
    } else {
      sse = eval_block_w(0, n, sum_w);
    }
    return 0.5 * sse / std::max(1e-12, sum_w);
  } else if (task == TaskType::Binary) {
    constexpr int kVec = 1024;
    if (!sample_weight) {
      auto eval_block = [&](int i0, int i1) noexcept -> double {
        double ll = 0.0;
        double e_buf[kVec], neg_abs[kVec], exp_buf[kVec], lp_buf[kVec];
        for (int c0 = i0; c0 < i1; c0 += kVec) {
          const int cn = std::min(kVec, i1 - c0);
          for (int k = 0; k < cn; ++k) {
            double e = std::clamp(eta[c0 + k], -34.0, 34.0);
            e_buf[k] = e;
            neg_abs[k] = -std::abs(e);
          }
          vexp_f64(cn, neg_abs, exp_buf);
          vlog1p_f64(cn, exp_buf, lp_buf);
          for (int k = 0; k < cn; ++k) {
            double e = e_buf[k];
            double yi = (y[c0 + k] > 0.5) ? 1.0 : 0.0;
            ll += ((e > 0.0) ? e : 0.0) + lp_buf[k] - yi * e;
          }
        }
        return ll;
      };
      double ll = 0.0;
      if (use_blocked) {
        std::vector<double> blk(n_blocks, 0.0);
        run_blocks_dyn4(n_blocks, par, [&](int b) {
          int i0 = b * kLossBlock;
          blk[b] = eval_block(i0, std::min(n, i0 + kLossBlock));
        });
        for (int b = 0; b < n_blocks; ++b) ll += blk[b];
      } else {
        ll = eval_block(0, n);
      }
      return ll / static_cast<double>(n);
    }
    auto eval_block_w = [&](int i0, int i1, double& out_w) noexcept -> double {
      double ll = 0.0, sw = 0.0;
      double e_buf[kVec], neg_abs[kVec], exp_buf[kVec], lp_buf[kVec];
      for (int c0 = i0; c0 < i1; c0 += kVec) {
        const int cn = std::min(kVec, i1 - c0);
        for (int k = 0; k < cn; ++k) {
          double e = std::clamp(eta[c0 + k], -34.0, 34.0);
          e_buf[k] = e;
          neg_abs[k] = -std::abs(e);
        }
        vexp_f64(cn, neg_abs, exp_buf);
        vlog1p_f64(cn, exp_buf, lp_buf);
        for (int k = 0; k < cn; ++k) {
          double wi = sample_weight[c0 + k];
          double e = e_buf[k];
          double yi = (y[c0 + k] > 0.5) ? 1.0 : 0.0;
          ll += wi * (((e > 0.0) ? e : 0.0) + lp_buf[k] - yi * e);
          sw += wi;
        }
      }
      out_w = sw;
      return ll;
    };
    double ll = 0.0, sum_w = 0.0;
    if (use_blocked) {
      std::vector<double> blk(n_blocks, 0.0), blk_w(n_blocks, 0.0);
      run_blocks_dyn4(n_blocks, par, [&](int b) {
        int i0 = b * kLossBlock;
        blk[b] = eval_block_w(i0, std::min(n, i0 + kLossBlock), blk_w[b]);
      });
      for (int b = 0; b < n_blocks; ++b) {
        ll += blk[b];
        sum_w += blk_w[b];
      }
    } else {
      ll = eval_block_w(0, n, sum_w);
    }
    return ll / std::max(1e-12, sum_w);
  } else {
    constexpr int kVec = 512;
    const size_t n_sz = static_cast<size_t>(n);
    if (!sample_weight) {
      auto eval_block = [&](int i0, int i1) noexcept -> double {
        double ll = 0.0;
        double max_e[kVec], sum_exp[kVec], arg_buf[kVec], exp_buf[kVec], log_se[kVec];
        for (int c0 = i0; c0 < i1; c0 += kVec) {
          const int cn = std::min(kVec, i1 - c0);
          const double* col0 = eta + c0;
          for (int k = 0; k < cn; ++k) max_e[k] = col0[k];
          for (int c = 1; c < out_dim; ++c) {
            const double* colc = eta + static_cast<size_t>(c) * n_sz + c0;
            for (int k = 0; k < cn; ++k) {
              if (colc[k] > max_e[k]) max_e[k] = colc[k];
            }
          }
          for (int k = 0; k < cn; ++k) sum_exp[k] = 0.0;
          for (int c = 0; c < out_dim; ++c) {
            const double* colc = eta + static_cast<size_t>(c) * n_sz + c0;
            for (int k = 0; k < cn; ++k) {
              arg_buf[k] = std::clamp(colc[k] - max_e[k], -60.0, 0.0);
            }
            vexp_f64(cn, arg_buf, exp_buf);
            for (int k = 0; k < cn; ++k) sum_exp[k] += exp_buf[k];
          }
          for (int k = 0; k < cn; ++k) sum_exp[k] = std::max(1e-30, sum_exp[k]);
          vlog_f64(cn, sum_exp, log_se);
          for (int k = 0; k < cn; ++k) {
            int cls = std::clamp(static_cast<int>(std::llround(y[c0 + k])), 0, out_dim - 1);
            double true_d = std::clamp(eta[static_cast<size_t>(cls) * n_sz + c0 + k] - max_e[k], -60.0, 0.0);
            ll -= (true_d - log_se[k]);
          }
        }
        return ll;
      };
      double ll = 0.0;
      if (use_blocked) {
        std::vector<double> blk(n_blocks, 0.0);
        run_blocks_dyn4(n_blocks, par, [&](int b) {
          int i0 = b * kLossBlock;
          blk[b] = eval_block(i0, std::min(n, i0 + kLossBlock));
        });
        for (int b = 0; b < n_blocks; ++b) ll += blk[b];
      } else {
        ll = eval_block(0, n);
      }
      return ll / static_cast<double>(n);
    }
    auto eval_block_w = [&](int i0, int i1, double& out_w) noexcept -> double {
      double ll = 0.0, sw = 0.0;
      double max_e[kVec], sum_exp[kVec], arg_buf[kVec], exp_buf[kVec], log_se[kVec];
      for (int c0 = i0; c0 < i1; c0 += kVec) {
        const int cn = std::min(kVec, i1 - c0);
        const double* col0 = eta + c0;
        for (int k = 0; k < cn; ++k) max_e[k] = col0[k];
        for (int c = 1; c < out_dim; ++c) {
          const double* colc = eta + static_cast<size_t>(c) * n_sz + c0;
          for (int k = 0; k < cn; ++k) {
            if (colc[k] > max_e[k]) max_e[k] = colc[k];
          }
        }
        for (int k = 0; k < cn; ++k) sum_exp[k] = 0.0;
        for (int c = 0; c < out_dim; ++c) {
          const double* colc = eta + static_cast<size_t>(c) * n_sz + c0;
          for (int k = 0; k < cn; ++k) {
            arg_buf[k] = std::clamp(colc[k] - max_e[k], -60.0, 0.0);
          }
          vexp_f64(cn, arg_buf, exp_buf);
          for (int k = 0; k < cn; ++k) sum_exp[k] += exp_buf[k];
        }
        for (int k = 0; k < cn; ++k) sum_exp[k] = std::max(1e-30, sum_exp[k]);
        vlog_f64(cn, sum_exp, log_se);
        for (int k = 0; k < cn; ++k) {
          double wi = sample_weight[c0 + k];
          int cls = std::clamp(static_cast<int>(std::llround(y[c0 + k])), 0, out_dim - 1);
          double true_d = std::clamp(eta[static_cast<size_t>(cls) * n_sz + c0 + k] - max_e[k], -60.0, 0.0);
          ll -= wi * (true_d - log_se[k]);
          sw += wi;
        }
      }
      out_w = sw;
      return ll;
    };
    double ll = 0.0, sum_w = 0.0;
    if (use_blocked) {
      std::vector<double> blk(n_blocks, 0.0), blk_w(n_blocks, 0.0);
      run_blocks_dyn4(n_blocks, par, [&](int b) {
        int i0 = b * kLossBlock;
        blk[b] = eval_block_w(i0, std::min(n, i0 + kLossBlock), blk_w[b]);
      });
      for (int b = 0; b < n_blocks; ++b) {
        ll += blk[b];
        sum_w += blk_w[b];
      }
    } else {
      ll = eval_block_w(0, n, sum_w);
    }
    return ll / std::max(1e-12, sum_w);
  }
}

namespace detail {

inline bool newton_bisect_beta_step(double g, double h, double inv_n,
                                    double& beta, double& lo, double& hi) noexcept {
  constexpr double kBetaMin = 0.1;
  constexpr double kBetaMax = 100.0;
  if (std::abs(g) * inv_n < 1e-8) return true;
  if ((beta >= hi - 1e-9 && g < 0.0) || (beta <= lo + 1e-9 && g > 0.0)) return true;

  if (g > 0.0) {
    hi = std::min(hi, beta);
  } else {
    lo = std::max(lo, beta);
  }

  double cand = -1.0;
  if (h > 1e-12) {
    double step = std::clamp(g / h, -2.5 * beta, 0.75 * beta);
    cand = beta - step;
  }
  if (cand <= lo || cand >= hi) {
    if (g < 0.0 && hi == kBetaMax) {
      cand = std::min(hi, beta * 4.0);
    } else if (g > 0.0 && lo == kBetaMin) {
      cand = std::max(lo, beta * 0.25);
    } else {
      cand = std::sqrt(lo * hi);
    }
  }

  cand = std::clamp(cand, kBetaMin, kBetaMax);
  if (std::abs(cand - beta) <= 1e-6 * beta || (hi - lo) <= 1e-6 * beta) {
    beta = cand;
    return true;
  }
  beta = cand;
  return false;
}

} // namespace detail

struct TSRefContext {
  bool initialized = false;
  TaskType task = TaskType::Regression;
  int n = 0;
  int out_dim = 1;
  double alpha = 1.0;
  int kLossBlock = 4096;
  bool use_blocked = false;
  int n_blocks = 1;
  bool has_degenerate = false;
  bool has_weights = false;
  const double* weight_ptr = nullptr;
  const double* y_ptr = nullptr;
  double y_chk = 0.0;
  std::vector<double> sw;
  double sum_sw = 0.0;

  // Binary cached data
  double w1 = 0.0, w0 = 0.0;
  std::vector<uint8_t> y_bin;
  std::vector<double> z;

  // Multiclass cached data
  std::vector<int> y_cls;
  std::vector<double> S;
  std::vector<double> Z;

  // Block reduction buffers
  std::vector<double> blk_wz, blk_raw, blk_g, blk_h, blk_ll;

  void init(TaskType t, int n_in, int out_d, const double* y, double alpha_in = 1.0,
            const double* sample_weight = nullptr) {
    initialized = false;
    task = t;
    n = n_in;
    out_dim = (t == TaskType::Multiclass) ? std::max(2, out_d) : 1;
    alpha = alpha_in;
    has_degenerate = false;
    has_weights = (sample_weight != nullptr);
    weight_ptr = sample_weight;
    y_ptr = y;
    y_chk = (y && n > 0) ? (y[0] + 2.0 * y[n / 2] + 3.0 * y[n - 1]) : 0.0;
    sum_sw = static_cast<double>(std::max(0, n));
    if (n <= 0 || t == TaskType::Regression || y == nullptr) {
      sw.clear();
      return;
    }

    const int C = out_dim;
    kLossBlock = (C > 1 && n < 16384) ? 1024 : 4096;
    use_blocked = (n > kLossBlock) || (static_cast<size_t>(n) * static_cast<size_t>(C) >= 8192u);
    n_blocks = use_blocked ? ((n + kLossBlock - 1) / kLossBlock) : 1;
    const bool par = (static_cast<size_t>(n) * static_cast<size_t>(C) >= 8192u) && can_parallel_loss_blocks(n_blocks);

    blk_wz.resize(n_blocks);
    blk_raw.resize(n_blocks);
    blk_g.resize(n_blocks);
    blk_h.resize(n_blocks);
    blk_ll.resize(n_blocks);

    if (has_weights) {
      sw.assign(sample_weight, sample_weight + n);
      sum_sw = 0.0;
      for (int i = 0; i < n; ++i) sum_sw += sw[i];
      if (sum_sw <= 1e-12) {
        has_degenerate = true;
        initialized = true;
        return;
      }
    } else {
      sw.clear();
    }

    if (t == TaskType::Binary) {
      y_bin.resize(n);
      if (has_weights) {
        double W1 = 0.0;
        for (int i = 0; i < n; ++i) {
          uint8_t yi = (y[i] > 0.5) ? 1 : 0;
          y_bin[i] = yi;
          if (yi) W1 += sw[i];
        }
        double W0 = sum_sw - W1;
        if (W1 <= 1e-12 || W0 <= 1e-12) {
          has_degenerate = true;
        } else {
          w1 = (W1 + alpha) / (W1 + 2.0 * alpha);
          w0 = alpha / (W0 + 2.0 * alpha);
          z.resize(n);
        }
      } else {
        int N1 = 0;
        if (use_blocked) {
          std::vector<int> blk_n1(n_blocks, 0);
          run_blocks_dyn4(n_blocks, par, [&](int b) {
            int i0 = b * kLossBlock;
            int i1 = std::min(n, i0 + kLossBlock);
            int c1 = 0;
            for (int i = i0; i < i1; ++i) {
              uint8_t yi = (y[i] > 0.5) ? 1 : 0;
              y_bin[i] = yi;
              c1 += yi;
            }
            blk_n1[b] = c1;
          });
          for (int b = 0; b < n_blocks; ++b) N1 += blk_n1[b];
        } else {
          for (int i = 0; i < n; ++i) {
            uint8_t yi = (y[i] > 0.5) ? 1 : 0;
            y_bin[i] = yi;
            N1 += yi;
          }
        }
        int N0 = n - N1;
        if (N1 == 0 || N0 == 0) {
          has_degenerate = true;
        } else {
          w1 = (static_cast<double>(N1) + alpha) / (static_cast<double>(N1) + 2.0 * alpha);
          w0 = alpha / (static_cast<double>(N0) + 2.0 * alpha);
          z.resize(n);
        }
      }
    } else {
      y_cls.resize(n);
      if (has_weights) {
        std::vector<double> W_c(C, 0.0);
        for (int i = 0; i < n; ++i) {
          int cls = std::clamp(static_cast<int>(std::llround(y[i])), 0, C - 1);
          y_cls[i] = cls;
          W_c[cls] += sw[i];
        }
        for (int c = 0; c < C; ++c) {
          if (W_c[c] >= sum_sw - 1e-12) {
            has_degenerate = true;
            break;
          }
        }
        if (!has_degenerate) {
          S.assign(static_cast<size_t>(C) * C, 0.0);
          for (int k = 0; k < C; ++k) {
            double Wk = W_c[k];
            double true_mass = (Wk + alpha) / (Wk + 2.0 * alpha);
            double leftover = alpha / (Wk + 2.0 * alpha);
            double others = sum_sw - Wk;
            double per_other = (others > 1e-12) ? (leftover / others) : 0.0;
            for (int j = 0; j < C; ++j) {
              S[static_cast<size_t>(k) * C + j] = (j == k) ? true_mass : (per_other * W_c[j]);
            }
          }
          Z.resize(static_cast<size_t>(n) * C);
        }
      } else {
        std::vector<int> N_c(C, 0);
        if (use_blocked) {
          std::vector<int> blk_nc(static_cast<size_t>(n_blocks) * C, 0);
          run_blocks_dyn4(n_blocks, par, [&](int b) {
            int i0 = b * kLossBlock;
            int i1 = std::min(n, i0 + kLossBlock);
            int* b_cnt = &blk_nc[static_cast<size_t>(b) * C];
            for (int i = i0; i < i1; ++i) {
              int cls = std::clamp(static_cast<int>(std::llround(y[i])), 0, C - 1);
              y_cls[i] = cls;
              b_cnt[cls]++;
            }
          });
          for (int b = 0; b < n_blocks; ++b) {
            const int* b_cnt = &blk_nc[static_cast<size_t>(b) * C];
            for (int c = 0; c < C; ++c) N_c[c] += b_cnt[c];
          }
        } else {
          for (int i = 0; i < n; ++i) {
            int cls = std::clamp(static_cast<int>(std::llround(y[i])), 0, C - 1);
            y_cls[i] = cls;
            N_c[cls]++;
          }
        }
        for (int c = 0; c < C; ++c) {
          if (N_c[c] == n) {
            has_degenerate = true;
            break;
          }
        }
        if (!has_degenerate) {
          S.assign(static_cast<size_t>(C) * C, 0.0);
          for (int k = 0; k < C; ++k) {
            int Nk = N_c[k];
            double true_mass = (static_cast<double>(Nk) + alpha) / (static_cast<double>(Nk) + 2.0 * alpha);
            double leftover = alpha / (static_cast<double>(Nk) + 2.0 * alpha);
            int others = n - Nk;
            double per_other = (others > 0) ? (leftover / static_cast<double>(others)) : 0.0;
            for (int j = 0; j < C; ++j) {
              S[static_cast<size_t>(k) * C + j] = (j == k) ? true_mass : (per_other * static_cast<double>(N_c[j]));
            }
          }
          Z.resize(static_cast<size_t>(n) * C);
        }
      }
    }
    initialized = true;
  }
};

// Strictly deterministic 1D convex inverse-temperature optimization + unsmoothed log-loss evaluation
// (Temperature-Scaled Refinement with Laplace target smoothing alpha during beta optimization).
inline double compute_ts_refinement(TaskType task, int n, int out_dim,
                                    const double* eta, const double* y,
                                    double alpha = 1.0, double* out_beta = nullptr,
                                    TSRefContext* ctx = nullptr,
                                    double* inout_beta = nullptr,
                                    double* out_raw_loss = nullptr,
                                    const double* sample_weight = nullptr) {
  if (out_beta) *out_beta = 1.0;
  if (n <= 0) {
    if (out_raw_loss) *out_raw_loss = 0.0;
    return 0.0;
  }
  if (task == TaskType::Regression) {
    double rl = compute_task_loss_from_eta(task, n, out_dim, eta, y, sample_weight);
    if (out_raw_loss) *out_raw_loss = rl;
    return rl;
  }

  TSRefContext local_ctx;
  TSRefContext* C_ptr = ctx;
  const int C_eff = (task == TaskType::Multiclass) ? std::max(2, out_dim) : 1;
  const double y_chk_now = (y && n > 0) ? (y[0] + 2.0 * y[n / 2] + 3.0 * y[n - 1]) : 0.0;
  if (C_ptr == nullptr || !C_ptr->initialized || C_ptr->task != task ||
      C_ptr->n != n || C_ptr->out_dim != C_eff || std::abs(C_ptr->alpha - alpha) > 1e-12 ||
      C_ptr->has_weights != (sample_weight != nullptr) || C_ptr->weight_ptr != sample_weight ||
      C_ptr->y_ptr != y || std::abs(C_ptr->y_chk - y_chk_now) > 1e-12) {
    if (C_ptr == nullptr) C_ptr = &local_ctx;
    C_ptr->init(task, n, out_dim, y, alpha, sample_weight);
  }
  TSRefContext& W = *C_ptr;
  if (W.has_degenerate) {
    double rl = compute_task_loss_from_eta(task, n, W.out_dim, eta, y, sample_weight);
    if (out_raw_loss) *out_raw_loss = rl;
    return rl;
  }

  const double inv_n = W.has_weights ? (1.0 / std::max(1e-12, W.sum_sw)) : (1.0 / static_cast<double>(n));
  const int n_blocks = W.n_blocks;
  const int blk_len = W.use_blocked ? W.kLossBlock : n;
  const bool par = (static_cast<size_t>(n) * static_cast<size_t>(W.out_dim) >= 8192u) &&
                   can_parallel_loss_blocks(n_blocks);
  const double beta_init = (inout_beta && std::isfinite(*inout_beta))
                               ? std::clamp(*inout_beta, 0.1, 100.0)
                               : 1.0;

  if (task == TaskType::Binary) {
    double sum_wz = 0.0;
    double raw_ll_sum = 0.0;
    double beta = beta_init;
    double lo = 0.1;
    double hi = 100.0;
    double ll = 0.0;
    double g = 0.0, h = 0.0;
    bool converged = false;
    const bool need_raw = (out_raw_loss != nullptr);
    const uint8_t* yb = W.y_bin.data();
    const double* swp = W.has_weights ? W.sw.data() : nullptr;
    double* zp = W.z.data();
    const double w1 = W.w1, w0 = W.w0;

    constexpr int kBufMax = 4096;
    auto bin_prep_blk = [&](int b, double* eb, double* lb) {
      int i0 = b * blk_len;
      int i1 = std::min(n, i0 + blk_len);
      double bwz = 0.0;
      double braw = 0.0;
      for (int i = i0; i < i1; ++i) {
        double raw = eta[i];
        double zi = std::isfinite(raw) ? std::clamp(raw, -35.0, 35.0) : 0.0;
        zp[i] = zi;
        double wi = swp ? swp[i] : 1.0;
        bwz += wi * (yb[i] ? w1 : w0) * zi;
      }
      if (need_raw) {
        for (int st = i0; st < i1; st += kBufMax) {
          int cnt = std::min(kBufMax, i1 - st);
          for (int k = 0; k < cnt; ++k) eb[k] = -std::abs(zp[st + k]);
          vexp_f64(cnt, eb, eb);
          vlog1p_f64(cnt, eb, lb);
          for (int k = 0; k < cnt; ++k) {
            int i = st + k;
            double zi = zp[i];
            double z_clip = std::clamp(zi, -34.0, 34.0);
            double log1p_exp = (z_clip > 0.0) ? (z_clip + lb[k]) : lb[k];
            if (std::abs(zi) > 34.0) {
              double az = std::abs(z_clip);
              log1p_exp = (z_clip > 0.0) ? (z_clip + std::log1p(std::exp(-az))) : std::log1p(std::exp(z_clip));
            }
            double wi = swp ? swp[i] : 1.0;
            braw += wi * (log1p_exp - (yb[i] ? z_clip : 0.0));
          }
        }
        W.blk_raw[b] = braw;
      }
      W.blk_wz[b] = bwz;
    };
    auto bin_gh_blk = [&](int b, double* eb) {
      int i0 = b * blk_len;
      int i1 = std::min(n, i0 + blk_len);
      double bg = 0.0, bh = 0.0;
      for (int st = i0; st < i1; st += kBufMax) {
        int cnt = std::min(kBufMax, i1 - st);
        for (int k = 0; k < cnt; ++k) {
          eb[k] = -std::clamp(beta * zp[st + k], -35.0, 35.0);
        }
        vexp_f64(cnt, eb, eb);
        for (int k = 0; k < cnt; ++k) {
          int i = st + k;
          double zi = zp[i];
          double p = 1.0 / (1.0 + eb[k]);
          double wi = swp ? swp[i] : 1.0;
          bg += wi * p * zi;
          bh += wi * p * (1.0 - p) * zi * zi;
        }
      }
      W.blk_g[b] = bg;
      W.blk_h[b] = bh;
    };
    auto bin_ll_blk = [&](int b, double* eb, double* lb) {
      int i0 = b * blk_len;
      int i1 = std::min(n, i0 + blk_len);
      double bll = 0.0;
      for (int st = i0; st < i1; st += kBufMax) {
        int cnt = std::min(kBufMax, i1 - st);
        for (int k = 0; k < cnt; ++k) {
          double bz = std::clamp(beta * zp[st + k], -35.0, 35.0);
          eb[k] = -std::abs(bz);
        }
        vexp_f64(cnt, eb, eb);
        vlog1p_f64(cnt, eb, lb);
        for (int k = 0; k < cnt; ++k) {
          int i = st + k;
          double bz = std::clamp(beta * zp[i], -35.0, 35.0);
          double log1p_exp = (bz > 0.0) ? (bz + lb[k]) : lb[k];
          double wi = swp ? swp[i] : 1.0;
          bll += wi * (log1p_exp - (yb[i] ? bz : 0.0));
        }
      }
      W.blk_ll[b] = bll;
    };

    if (par) {
#ifdef _OPENMP
#pragma omp parallel
#endif
      {
        double eb[kBufMax], lb[kBufMax];
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (int b = 0; b < n_blocks; ++b) bin_prep_blk(b, eb, lb);
#ifdef _OPENMP
#pragma omp single
#endif
        {
          sum_wz = 0.0;
          raw_ll_sum = 0.0;
          for (int b = 0; b < n_blocks; ++b) {
            sum_wz += W.blk_wz[b];
            if (need_raw) raw_ll_sum += W.blk_raw[b];
          }
          converged = false;
        }
        for (int iter = 0; iter < 15; ++iter) {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
          for (int b = 0; b < n_blocks; ++b) bin_gh_blk(b, eb);
#ifdef _OPENMP
#pragma omp single
#endif
          {
            g = -sum_wz;
            h = 0.0;
            for (int b = 0; b < n_blocks; ++b) {
              g += W.blk_g[b];
              h += W.blk_h[b];
            }
            converged = detail::newton_bisect_beta_step(g, h, inv_n, beta, lo, hi);
          }
          if (converged) break;
        }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (int b = 0; b < n_blocks; ++b) bin_ll_blk(b, eb, lb);
#ifdef _OPENMP
#pragma omp single
#endif
        {
          ll = 0.0;
          for (int b = 0; b < n_blocks; ++b) ll += W.blk_ll[b];
        }
      }
    } else {
      std::vector<double> eb_v(kBufMax), lb_v(kBufMax);
      for (int b = 0; b < n_blocks; ++b) bin_prep_blk(b, eb_v.data(), lb_v.data());
      sum_wz = 0.0;
      raw_ll_sum = 0.0;
      for (int b = 0; b < n_blocks; ++b) {
        sum_wz += W.blk_wz[b];
        if (need_raw) raw_ll_sum += W.blk_raw[b];
      }
      for (int iter = 0; iter < 15; ++iter) {
        for (int b = 0; b < n_blocks; ++b) bin_gh_blk(b, eb_v.data());
        g = -sum_wz;
        h = 0.0;
        for (int b = 0; b < n_blocks; ++b) {
          g += W.blk_g[b];
          h += W.blk_h[b];
        }
        if (detail::newton_bisect_beta_step(g, h, inv_n, beta, lo, hi)) break;
      }
      for (int b = 0; b < n_blocks; ++b) bin_ll_blk(b, eb_v.data(), lb_v.data());
      ll = 0.0;
      for (int b = 0; b < n_blocks; ++b) ll += W.blk_ll[b];
    }

    if (out_beta) *out_beta = beta;
    if (inout_beta) *inout_beta = beta;
    if (out_raw_loss) *out_raw_loss = raw_ll_sum * inv_n;
    return ll * inv_n;
  }

  // Multiclass branch: eta is column-major (n x C)
  const int C = W.out_dim;
  double sum_sz = 0.0;
  double raw_ll_sum = 0.0;
  double beta = beta_init;
  double lo = 0.1;
  double hi = 100.0;
  double ll = 0.0;
  double g = 0.0, h = 0.0;
  bool converged = false;
  const bool need_raw = (out_raw_loss != nullptr);
  const int* yc_ptr = W.y_cls.data();
  const double* swp = W.has_weights ? W.sw.data() : nullptr;
  const double* S_ptr = W.S.data();
  double* Z_ptr = W.Z.data();

  constexpr int kVecBuf = 4096;
  const int row_chunk = std::max(1, kVecBuf / C);
  auto mc_prep_blk = [&](int b, double* row_tmp) {
    int i0 = b * blk_len;
    int i1 = std::min(n, i0 + blk_len);
    double bsz = 0.0;
    double braw = 0.0;
    for (int i = i0; i < i1; ++i) {
      double wi = swp ? swp[i] : 1.0;
      double row_max = -std::numeric_limits<double>::infinity();
      for (int c = 0; c < C; ++c) {
        double raw = eta[static_cast<size_t>(c) * n + i];
        double val = std::isfinite(raw) ? raw : 0.0;
        row_tmp[c] = val;
        if (val > row_max) row_max = val;
      }
      const double* s_row = S_ptr + static_cast<size_t>(yc_ptr[i]) * C;
      double* z_row = Z_ptr + static_cast<size_t>(i) * C;
      double s_dot = 0.0;
      for (int c = 0; c < C; ++c) {
        double zc = std::clamp(row_tmp[c] - row_max, -60.0, 0.0);
        z_row[c] = zc;
        s_dot += s_row[c] * zc;
      }
      bsz += wi * s_dot;
      if (need_raw) {
        double max_e = -std::numeric_limits<double>::infinity();
        for (int c = 0; c < C; ++c) {
          double ec = eta[static_cast<size_t>(c) * n + i];
          if (ec > max_e) max_e = ec;
        }
        double sum_e = 0.0;
        for (int c = 0; c < C; ++c) {
          sum_e += std::exp(std::clamp(eta[static_cast<size_t>(c) * n + i] - max_e, -60.0, 0.0));
        }
        double true_d = std::clamp(eta[static_cast<size_t>(yc_ptr[i]) * n + i] - max_e, -60.0, 0.0);
        braw -= wi * (true_d - std::log(std::max(1e-30, sum_e)));
      }
    }
    W.blk_wz[b] = bsz;
    if (need_raw) W.blk_raw[b] = braw;
  };
  auto mc_gh_blk = [&](int b, double* eb) {
    int i0 = b * blk_len;
    int i1 = std::min(n, i0 + blk_len);
    double bg = 0.0, bh = 0.0;
    if (C <= kVecBuf) {
      for (int st = i0; st < i1; st += row_chunk) {
        int r_cnt = std::min(row_chunk, i1 - st);
        for (int k = 0; k < r_cnt; ++k) {
          const double* z_row = Z_ptr + static_cast<size_t>(st + k) * C;
          double* e_row = eb + static_cast<size_t>(k) * C;
          for (int c = 0; c < C; ++c) {
            e_row[c] = std::max(-60.0, beta * z_row[c]);
          }
        }
        vexp_f64(r_cnt * C, eb, eb);
        for (int k = 0; k < r_cnt; ++k) {
          int i = st + k;
          double wi = swp ? swp[i] : 1.0;
          const double* z_row = Z_ptr + static_cast<size_t>(i) * C;
          const double* e_row = eb + static_cast<size_t>(k) * C;
          double sum_e = 0.0, ez_acc = 0.0, ez2_acc = 0.0;
          for (int c = 0; c < C; ++c) {
            double ec = e_row[c];
            double zc = z_row[c];
            sum_e += ec;
            ez_acc += ec * zc;
            ez2_acc += ec * zc * zc;
          }
          double inv_se = (sum_e > 0.0) ? (1.0 / sum_e) : (1.0 / static_cast<double>(C));
          double ez = ez_acc * inv_se;
          double ez2 = ez2_acc * inv_se;
          bg += wi * ez;
          bh += wi * std::max(0.0, ez2 - ez * ez);
        }
      }
    } else {
      for (int i = i0; i < i1; ++i) {
        double wi = swp ? swp[i] : 1.0;
        const double* z_row = Z_ptr + static_cast<size_t>(i) * C;
        double sum_e = 0.0, ez_acc = 0.0, ez2_acc = 0.0;
        for (int c = 0; c < C; ++c) {
          double zc = z_row[c];
          double ec = std::exp(std::max(-60.0, beta * zc));
          sum_e += ec;
          ez_acc += ec * zc;
          ez2_acc += ec * zc * zc;
        }
        double inv_se = (sum_e > 0.0) ? (1.0 / sum_e) : (1.0 / static_cast<double>(C));
        double ez = ez_acc * inv_se;
        double ez2 = ez2_acc * inv_se;
        bg += wi * ez;
        bh += wi * std::max(0.0, ez2 - ez * ez);
      }
    }
    W.blk_g[b] = bg;
    W.blk_h[b] = bh;
  };
  auto mc_ll_blk = [&](int b, double* eb) {
    int i0 = b * blk_len;
    int i1 = std::min(n, i0 + blk_len);
    double bll = 0.0;
    if (C <= kVecBuf) {
      for (int st = i0; st < i1; st += row_chunk) {
        int r_cnt = std::min(row_chunk, i1 - st);
        for (int k = 0; k < r_cnt; ++k) {
          const double* z_row = Z_ptr + static_cast<size_t>(st + k) * C;
          double* e_row = eb + static_cast<size_t>(k) * C;
          for (int c = 0; c < C; ++c) {
            e_row[c] = std::max(-60.0, beta * z_row[c]);
          }
        }
        vexp_f64(r_cnt * C, eb, eb);
        for (int k = 0; k < r_cnt; ++k) {
          int i = st + k;
          double wi = swp ? swp[i] : 1.0;
          const double* z_row = Z_ptr + static_cast<size_t>(i) * C;
          const double* e_row = eb + static_cast<size_t>(k) * C;
          double sum_e = 0.0;
          for (int c = 0; c < C; ++c) sum_e += e_row[c];
          double true_bz = beta * z_row[yc_ptr[i]];
          double log_p = std::clamp(true_bz - std::log(std::max(1e-30, sum_e)), -34.54, 0.0);
          bll -= wi * log_p;
        }
      }
    } else {
      for (int i = i0; i < i1; ++i) {
        double wi = swp ? swp[i] : 1.0;
        const double* z_row = Z_ptr + static_cast<size_t>(i) * C;
        double sum_e = 0.0;
        for (int c = 0; c < C; ++c) sum_e += std::exp(std::max(-60.0, beta * z_row[c]));
        double true_bz = beta * z_row[yc_ptr[i]];
        double log_p = std::clamp(true_bz - std::log(std::max(1e-30, sum_e)), -34.54, 0.0);
        bll -= wi * log_p;
      }
    }
    W.blk_ll[b] = bll;
  };

  if (par) {
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      std::vector<double> row_tmp(C);
      double eb[kVecBuf];
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
      for (int b = 0; b < n_blocks; ++b) mc_prep_blk(b, row_tmp.data());
#ifdef _OPENMP
#pragma omp single
#endif
      {
        sum_sz = 0.0;
        raw_ll_sum = 0.0;
        for (int b = 0; b < n_blocks; ++b) {
          sum_sz += W.blk_wz[b];
          if (need_raw) raw_ll_sum += W.blk_raw[b];
        }
        converged = false;
      }
      for (int iter = 0; iter < 15; ++iter) {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (int b = 0; b < n_blocks; ++b) mc_gh_blk(b, eb);
#ifdef _OPENMP
#pragma omp single
#endif
        {
          g = -sum_sz;
          h = 0.0;
          for (int b = 0; b < n_blocks; ++b) {
            g += W.blk_g[b];
            h += W.blk_h[b];
          }
          converged = detail::newton_bisect_beta_step(g, h, inv_n, beta, lo, hi);
        }
        if (converged) break;
      }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
      for (int b = 0; b < n_blocks; ++b) mc_ll_blk(b, eb);
#ifdef _OPENMP
#pragma omp single
#endif
      {
        ll = 0.0;
        for (int b = 0; b < n_blocks; ++b) ll += W.blk_ll[b];
      }
    }
  } else {
    std::vector<double> row_tmp(C);
    std::vector<double> eb_v(kVecBuf);
    for (int b = 0; b < n_blocks; ++b) mc_prep_blk(b, row_tmp.data());
    sum_sz = 0.0;
    raw_ll_sum = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
      sum_sz += W.blk_wz[b];
      if (need_raw) raw_ll_sum += W.blk_raw[b];
    }
    for (int iter = 0; iter < 15; ++iter) {
      for (int b = 0; b < n_blocks; ++b) mc_gh_blk(b, eb_v.data());
      g = -sum_sz;
      h = 0.0;
      for (int b = 0; b < n_blocks; ++b) {
        g += W.blk_g[b];
        h += W.blk_h[b];
      }
      if (detail::newton_bisect_beta_step(g, h, inv_n, beta, lo, hi)) break;
    }
    for (int b = 0; b < n_blocks; ++b) mc_ll_blk(b, eb_v.data());
    ll = 0.0;
    for (int b = 0; b < n_blocks; ++b) ll += W.blk_ll[b];
  }

  if (out_beta) *out_beta = beta;
  if (inout_beta) *inout_beta = beta;
  if (out_raw_loss) *out_raw_loss = raw_ll_sum * inv_n;
  return ll * inv_n;
}

struct PairedOOFResult {
  double mean_d = 0.0;
  double t_stat = 0.0;
  double ref_loss = 0.0;
  double cand_loss = 0.0;
  double se = 0.0;
  double raw_se = 0.0;
};

// Strictly deterministic fixed-block paired OOF improvement evaluation with MAD Winsorized SE for Regression
inline PairedOOFResult eval_paired_oof_improvement(TaskType task, int N, int out_dim,
                                                   const double* eta_ref, const double* eta_cand,
                                                   const double* y,
                                                   double beta_ref = 1.0, double beta_cand = 1.0,
                                                   const double* sample_weight = nullptr) {
  PairedOOFResult res;
  if (N <= 0 || !eta_ref || !eta_cand || !y) return res;
  constexpr int kLossBlock = 4096;
  const int n_blocks = (N + kLossBlock - 1) / kLossBlock;
  const bool par = (N >= 8192) && can_parallel_loss_blocks(n_blocks);

  auto reg_row_loss_at = [&](const double* eta, int i) noexcept -> double {
    double r = eta[i] - y[i];
    return 0.5 * r * r;
  };

  std::vector<double> blk_ref(n_blocks, 0.0), blk_cand(n_blocks, 0.0);
  std::vector<double> blk_d(n_blocks, 0.0), blk_d2(n_blocks, 0.0);
  std::vector<double> blk_wt, blk_wt2;
  if (sample_weight) {
    blk_wt.assign(n_blocks, 0.0);
    blk_wt2.assign(n_blocks, 0.0);
  }
  const int C_mc = std::max(2, out_dim);
  const size_t N_sz = static_cast<size_t>(N);
  run_blocks_dyn4(n_blocks, par, [&](int b) {
    int i0 = b * kLossBlock;
    int i1 = std::min(N, i0 + kLossBlock);
    double sr = 0.0, sc = 0.0, sd = 0.0, sd2 = 0.0, sw = 0.0, sw2 = 0.0;
    if (task == TaskType::Regression) {
      for (int i = i0; i < i1; ++i) {
        double lr = reg_row_loss_at(eta_ref, i);
        double lc = reg_row_loss_at(eta_cand, i);
        double di = lr - lc;
        double wi = sample_weight ? sample_weight[i] : 1.0;
        sr += wi * lr;
        sc += wi * lc;
        sd += wi * di;
        sd2 += wi * di * di;
        if (sample_weight) {
          sw += wi;
          sw2 += wi * wi;
        }
      }
    } else if (task == TaskType::Binary) {
      constexpr int kVec = 1024;
      double zr[kVec], zc[kVec], ar[kVec], ac[kVec], er[kVec], ec[kVec], lpr[kVec], lpc[kVec];
      for (int c0 = i0; c0 < i1; c0 += kVec) {
        const int cn = std::min(kVec, i1 - c0);
        for (int k = 0; k < cn; ++k) {
          double br = std::clamp(beta_ref * eta_ref[c0 + k], -34.0, 34.0);
          double bc = std::clamp(beta_cand * eta_cand[c0 + k], -34.0, 34.0);
          zr[k] = br;
          zc[k] = bc;
          ar[k] = -std::abs(br);
          ac[k] = -std::abs(bc);
        }
        vexp_f64(cn, ar, er);
        vlog1p_f64(cn, er, lpr);
        vexp_f64(cn, ac, ec);
        vlog1p_f64(cn, ec, lpc);
        for (int k = 0; k < cn; ++k) {
          double yi = (y[c0 + k] > 0.5) ? 1.0 : 0.0;
          double br = zr[k], bc = zc[k];
          double lr = ((br > 0.0) ? br : 0.0) + lpr[k] - yi * br;
          double lc = ((bc > 0.0) ? bc : 0.0) + lpc[k] - yi * bc;
          double di = lr - lc;
          double wi = sample_weight ? sample_weight[c0 + k] : 1.0;
          sr += wi * lr;
          sc += wi * lc;
          sd += wi * di;
          sd2 += wi * di * di;
          if (sample_weight) {
            sw += wi;
            sw2 += wi * wi;
          }
        }
      }
    } else {
      constexpr int kVec = 512;
      double max_r[kVec], se_r[kVec], lse_r[kVec];
      double max_c[kVec], se_c[kVec], lse_c[kVec];
      double arg_buf[kVec], exp_buf[kVec];
      for (int c0 = i0; c0 < i1; c0 += kVec) {
        const int cn = std::min(kVec, i1 - c0);
        for (int k = 0; k < cn; ++k) {
          max_r[k] = beta_ref * eta_ref[c0 + k];
          max_c[k] = beta_cand * eta_cand[c0 + k];
        }
        for (int c = 1; c < C_mc; ++c) {
          const double* er_col = eta_ref + static_cast<size_t>(c) * N_sz + c0;
          const double* ec_col = eta_cand + static_cast<size_t>(c) * N_sz + c0;
          for (int k = 0; k < cn; ++k) {
            double vr = beta_ref * er_col[k];
            double vc = beta_cand * ec_col[k];
            if (vr > max_r[k]) max_r[k] = vr;
            if (vc > max_c[k]) max_c[k] = vc;
          }
        }
        for (int k = 0; k < cn; ++k) { se_r[k] = 0.0; se_c[k] = 0.0; }
        for (int c = 0; c < C_mc; ++c) {
          const double* er_col = eta_ref + static_cast<size_t>(c) * N_sz + c0;
          for (int k = 0; k < cn; ++k) arg_buf[k] = std::clamp(beta_ref * er_col[k] - max_r[k], -60.0, 0.0);
          vexp_f64(cn, arg_buf, exp_buf);
          for (int k = 0; k < cn; ++k) se_r[k] += exp_buf[k];

          const double* ec_col = eta_cand + static_cast<size_t>(c) * N_sz + c0;
          for (int k = 0; k < cn; ++k) arg_buf[k] = std::clamp(beta_cand * ec_col[k] - max_c[k], -60.0, 0.0);
          vexp_f64(cn, arg_buf, exp_buf);
          for (int k = 0; k < cn; ++k) se_c[k] += exp_buf[k];
        }
        for (int k = 0; k < cn; ++k) {
          se_r[k] = std::max(1e-30, se_r[k]);
          se_c[k] = std::max(1e-30, se_c[k]);
        }
        vlog_f64(cn, se_r, lse_r);
        vlog_f64(cn, se_c, lse_c);
        for (int k = 0; k < cn; ++k) {
          int cls = std::clamp(static_cast<int>(std::llround(y[c0 + k])), 0, C_mc - 1);
          double tr_r = std::clamp(beta_ref * eta_ref[static_cast<size_t>(cls) * N_sz + c0 + k] - max_r[k], -60.0, 0.0);
          double tr_c = std::clamp(beta_cand * eta_cand[static_cast<size_t>(cls) * N_sz + c0 + k] - max_c[k], -60.0, 0.0);
          double lr = std::clamp(-(tr_r - lse_r[k]), 0.0, 34.54);
          double lc = std::clamp(-(tr_c - lse_c[k]), 0.0, 34.54);
          double di = lr - lc;
          double wi = sample_weight ? sample_weight[c0 + k] : 1.0;
          sr += wi * lr;
          sc += wi * lc;
          sd += wi * di;
          sd2 += wi * di * di;
          if (sample_weight) {
            sw += wi;
            sw2 += wi * wi;
          }
        }
      }
    }
    blk_ref[b] = sr;
    blk_cand[b] = sc;
    blk_d[b] = sd;
    blk_d2[b] = sd2;
    if (sample_weight) {
      blk_wt[b] = sw;
      blk_wt2[b] = sw2;
    }
  });

  double sum_r = 0.0, sum_c = 0.0, sum_d = 0.0, sum_d2 = 0.0, sum_wt = 0.0, sum_wt2 = 0.0;
  for (int b = 0; b < n_blocks; ++b) {
    sum_r += blk_ref[b];
    sum_c += blk_cand[b];
    sum_d += blk_d[b];
    sum_d2 += blk_d2[b];
    if (sample_weight) {
      sum_wt += blk_wt[b];
      sum_wt2 += blk_wt2[b];
    }
  }
  const double inv_n = sample_weight ? (1.0 / std::max(1e-12, sum_wt)) : (1.0 / static_cast<double>(N));
  const double eff_n = sample_weight ? std::max(1.0, (sum_wt * sum_wt) / std::max(1e-24, sum_wt2)) : static_cast<double>(N);
  const double inv_eff_n = 1.0 / eff_n;
  res.ref_loss = sum_r * inv_n;
  res.cand_loss = sum_c * inv_n;
  res.mean_d = sum_d * inv_n;

  if (!std::isfinite(res.mean_d) || N < 4 || (sample_weight && sum_wt <= 1e-12)) {
    res.t_stat = 0.0;
    return res;
  }

  double var_d = std::max(0.0, sum_d2 * inv_n - res.mean_d * res.mean_d);
  double raw_var_d = var_d;
  if (task == TaskType::Regression && N >= 40) {
    int ns = std::min(N, 4096);
    std::vector<double> sub_d(ns);
    for (int k = 0; k < ns; ++k) {
      int i = static_cast<int>((static_cast<int64_t>(k) * N) / ns);
      sub_d[k] = reg_row_loss_at(eta_ref, i) - reg_row_loss_at(eta_cand, i);
    }
    std::nth_element(sub_d.begin(), sub_d.begin() + ns / 2, sub_d.end());
    double med = sub_d[ns / 2];
    for (int k = 0; k < ns; ++k) sub_d[k] = std::abs(sub_d[k] - med);
    std::nth_element(sub_d.begin(), sub_d.begin() + ns / 2, sub_d.end());
    double mad = std::max(1e-12, 1.4826 * sub_d[ns / 2]);
    double lo_w = med - 12.0 * mad;
    double hi_w = med + 12.0 * mad;
    double sum_w = 0.0, sum_w2 = 0.0;
    std::vector<double> blk_w(n_blocks, 0.0), blk_w2(n_blocks, 0.0);
    run_blocks_dyn4(n_blocks, par, [&](int b) {
      int i0 = b * kLossBlock;
      int i1 = std::min(N, i0 + kLossBlock);
      double sw = 0.0, sw2 = 0.0;
      for (int i = i0; i < i1; ++i) {
        double di = reg_row_loss_at(eta_ref, i) - reg_row_loss_at(eta_cand, i);
        double dw = std::clamp(di, lo_w, hi_w);
        double wi = sample_weight ? sample_weight[i] : 1.0;
        sw += wi * dw;
        sw2 += wi * dw * dw;
      }
      blk_w[b] = sw;
      blk_w2[b] = sw2;
    });
    for (int b = 0; b < n_blocks; ++b) {
      sum_w += blk_w[b];
      sum_w2 += blk_w2[b];
    }
    double mw = sum_w * inv_n;
    double var_w = std::max(0.0, sum_w2 * inv_n - mw * mw);
    res.raw_se = std::sqrt(std::max(1e-24, raw_var_d * inv_eff_n));
    if (std::isfinite(var_w) && var_w > 0.0 && var_w < var_d) {
      double se_w = std::sqrt(std::max(1e-24, var_w * inv_eff_n));
      double t_raw = res.mean_d / res.raw_se;
      double t_win = mw / se_w;
      res.se = se_w;
      if (res.mean_d > 0.0) {
        res.t_stat = (mw > 0.0) ? std::min(t_raw, t_win) : 0.0;
      } else if (res.mean_d < 0.0) {
        res.t_stat = (mw < 0.0) ? std::max(t_raw, t_win) : 0.0;
      } else {
        res.t_stat = 0.0;
      }
      return res;
    }
  }
  double se = std::sqrt(std::max(1e-24, var_d * inv_eff_n));
  res.se = se;
  res.raw_se = std::sqrt(std::max(1e-24, raw_var_d * inv_eff_n));
  res.t_stat = res.mean_d / se;
  return res;
}

inline double softplus_stable(double x) noexcept {
  return (x > 0.0) ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
}

inline double apply_beta_cal_logit(double eta, double a, double b, double c) noexcept {
  double e = std::isfinite(eta) ? std::clamp(eta, -35.0, 35.0) : 0.0;
  return b * softplus_stable(e) - a * softplus_stable(-e) + c;
}

struct AffineCalibrationResult {
  double beta = 1.0;
  std::vector<double> bias;
  bool accepted = false;
  bool affine_used = false;
  bool beta_cal_used = false;
  double beta_a = 1.0;
  double beta_b = 1.0;
  double raw_cv_loss = 0.0;
  double cal_cv_loss = 0.0;
};

namespace detail {

inline void precompute_beta_phi(int N, const double* eta,
                                std::vector<double>& phi1_out,
                                std::vector<double>& phi2_out) {
  phi1_out.resize(N);
  phi2_out.resize(N);
  if (N <= 0) return;
  constexpr int kBlk = 4096;
  constexpr int kVec = 1024;
  const int n_blocks = (N + kBlk - 1) / kBlk;
  const bool par = (N >= 16384) && can_parallel_loss_blocks(n_blocks);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par)
#endif
  for (int b = 0; b < n_blocks; ++b) {
    const int i0 = b * kBlk;
    const int i1 = std::min(N, i0 + kBlk);
    double e_buf[kVec], arg_buf[kVec], exp_buf[kVec], lp_buf[kVec];
    for (int c0 = i0; c0 < i1; c0 += kVec) {
      const int cn = std::min(kVec, i1 - c0);
      for (int k = 0; k < cn; ++k) {
        double raw = eta[c0 + k];
        double ei = std::isfinite(raw) ? std::clamp(raw, -35.0, 35.0) : 0.0;
        e_buf[k] = ei;
        arg_buf[k] = -std::abs(ei);
      }
      vexp_f64(cn, arg_buf, exp_buf);
      vlog1p_f64(cn, exp_buf, lp_buf);
      for (int k = 0; k < cn; ++k) {
        double ei = e_buf[k];
        double lp = lp_buf[k];
        // Cancellation-free exact softplus(ei) and -softplus(-ei) from lp = log1p(exp(-|ei|))
        if (ei >= 0.0) {
          phi2_out[c0 + k] = ei + lp;
          phi1_out[c0 + k] = -lp;
        } else {
          phi2_out[c0 + k] = lp;
          phi1_out[c0 + k] = ei - lp;
        }
      }
    }
  }
}

inline void fit_beta_calibration_precomputed(int m,
                                             const double* phi1_v,
                                             const double* phi2_v,
                                             const double* y_v,
                                             const double* w_v,
                                             double& out_a, double& out_b, double& out_c) {
  out_a = 1.0;
  out_b = 1.0;
  out_c = 0.0;
  if (m <= 0) return;

  constexpr double lam_s = 1.0;
  constexpr double lam_d = 4.0;
  constexpr double lam_c = 1.0;
  constexpr int kBlk = 4096;
  constexpr int kVec = 1024;
  const bool use_blocked = (m >= 16384);
  const int n_blocks = use_blocked ? ((m + kBlk - 1) / kBlk) : 1;
  const bool par = use_blocked && can_parallel_loss_blocks(n_blocks);

  struct BetaAcc {
    double obj = 0.0;
    double g0 = 0.0, g1 = 0.0, g2 = 0.0;
    double h00 = 0.0, h01 = 0.0, h02 = 0.0, h11 = 0.0, h12 = 0.0, h22 = 0.0;
  };
  std::vector<BetaAcc> blk_acc(use_blocked ? n_blocks : 1);

  auto eval_range = [&](int i0, int i1, double ca, double cb, double cc, bool need_gh) noexcept -> BetaAcc {
    BetaAcc acc;
    double z_buf[kVec], arg_buf[kVec], exp_buf[kVec], lp_buf[kVec];
    for (int c0 = i0; c0 < i1; c0 += kVec) {
      const int cn = std::min(kVec, i1 - c0);
      for (int k = 0; k < cn; ++k) {
        double z = std::clamp(ca * phi1_v[c0 + k] + cb * phi2_v[c0 + k] + cc, -34.0, 34.0);
        z_buf[k] = z;
        arg_buf[k] = -std::abs(z);
      }
      vexp_f64(cn, arg_buf, exp_buf);
      vlog1p_f64(cn, exp_buf, lp_buf);
      if (!need_gh) {
        if (!w_v) {
          for (int k = 0; k < cn; ++k) {
            double z = z_buf[k];
            acc.obj += ((z > 0.0) ? z : 0.0) + lp_buf[k] - y_v[c0 + k] * z;
          }
        } else {
          for (int k = 0; k < cn; ++k) {
            double z = z_buf[k];
            acc.obj += w_v[c0 + k] * (((z > 0.0) ? z : 0.0) + lp_buf[k] - y_v[c0 + k] * z);
          }
        }
      } else {
        for (int k = 0; k < cn; ++k) {
          const int idx = c0 + k;
          double z = z_buf[k];
          double em = exp_buf[k];
          double yi = y_v[idx];
          double wi = w_v ? w_v[idx] : 1.0;
          acc.obj += wi * (((z > 0.0) ? z : 0.0) + lp_buf[k] - yi * z);
          double inv1p = 1.0 / (1.0 + em);
          double p = (z >= 0.0) ? inv1p : (em * inv1p);
          double w = wi * p * (1.0 - p);
          double diff = wi * (p - yi);
          double p1 = phi1_v[idx];
          double p2 = phi2_v[idx];
          acc.g0 += diff * p1;
          acc.g1 += diff * p2;
          acc.g2 += diff;
          acc.h00 += w * p1 * p1;
          acc.h01 += w * p1 * p2;
          acc.h02 += w * p1;
          acc.h11 += w * p2 * p2;
          acc.h12 += w * p2;
          acc.h22 += w;
        }
      }
    }
    return acc;
  };

  auto eval_obj = [&](double ca, double cb, double cc, bool need_gh,
                      Eigen::Vector3d& g_vec, Eigen::Matrix3d& H_mat) -> double {
    double obj = 0.5 * lam_s * ((ca - 1.0) * (ca - 1.0) + (cb - 1.0) * (cb - 1.0)) +
                 0.5 * lam_d * (ca - cb) * (ca - cb) +
                 0.5 * lam_c * cc * cc;
    if (need_gh) {
      g_vec(0) = lam_s * (ca - 1.0) + lam_d * (ca - cb);
      g_vec(1) = lam_s * (cb - 1.0) - lam_d * (ca - cb);
      g_vec(2) = lam_c * cc;
      H_mat(0, 0) = lam_s + lam_d + 1e-6;
      H_mat(0, 1) = -lam_d;
      H_mat(0, 2) = 0.0;
      H_mat(1, 0) = -lam_d;
      H_mat(1, 1) = lam_s + lam_d + 1e-6;
      H_mat(1, 2) = 0.0;
      H_mat(2, 0) = 0.0;
      H_mat(2, 1) = 0.0;
      H_mat(2, 2) = lam_c + 1e-6;
    }
    if (use_blocked) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par)
#endif
      for (int b = 0; b < n_blocks; ++b) {
        int i0 = b * kBlk;
        blk_acc[b] = eval_range(i0, std::min(m, i0 + kBlk), ca, cb, cc, need_gh);
      }
      for (int b = 0; b < n_blocks; ++b) {
        const BetaAcc& a = blk_acc[b];
        obj += a.obj;
        if (need_gh) {
          g_vec(0) += a.g0; g_vec(1) += a.g1; g_vec(2) += a.g2;
          H_mat(0, 0) += a.h00; H_mat(0, 1) += a.h01; H_mat(0, 2) += a.h02;
          H_mat(1, 1) += a.h11; H_mat(1, 2) += a.h12; H_mat(2, 2) += a.h22;
        }
      }
    } else {
      BetaAcc a = eval_range(0, m, ca, cb, cc, need_gh);
      obj += a.obj;
      if (need_gh) {
        g_vec(0) += a.g0; g_vec(1) += a.g1; g_vec(2) += a.g2;
        H_mat(0, 0) += a.h00; H_mat(0, 1) += a.h01; H_mat(0, 2) += a.h02;
        H_mat(1, 1) += a.h11; H_mat(1, 2) += a.h12; H_mat(2, 2) += a.h22;
      }
    }
    if (need_gh) {
      H_mat(1, 0) = H_mat(0, 1);
      H_mat(2, 0) = H_mat(0, 2);
      H_mat(2, 1) = H_mat(1, 2);
    }
    return obj;
  };

  double a = 1.0, b = 1.0, c = 0.0;
  Eigen::Vector3d g_vec;
  Eigen::Matrix3d H_mat;
  for (int it = 0; it < 12; ++it) {
    double cur_obj = eval_obj(a, b, c, true, g_vec, H_mat);
    Eigen::LDLT<Eigen::Matrix3d> ldlt(H_mat);
    if (ldlt.info() != Eigen::Success) break;
    Eigen::Vector3d step = ldlt.solve(g_vec);
    if (!step.allFinite()) break;
    double step_s = 1.0;
    bool acc = false;
    for (int ls = 0; ls < 6; ++ls) {
      double ac = std::clamp(a - step_s * step(0), 0.45, 2.25);
      double bc = std::clamp(b - step_s * step(1), 0.45, 2.25);
      double cc = std::clamp(c - step_s * step(2), -1.5, 1.5);
      Eigen::Vector3d dg;
      Eigen::Matrix3d dH;
      double no = eval_obj(ac, bc, cc, false, dg, dH);
      if (std::isfinite(no) && no <= cur_obj) {
        double chg = std::abs(ac - a) + std::abs(bc - b) + std::abs(cc - c);
        a = ac;
        b = bc;
        c = cc;
        acc = true;
        if (chg < 1e-6) it = 99;
        break;
      }
      step_s *= 0.5;
    }
    if (!acc) break;
  }
  out_a = a;
  out_b = b;
  out_c = c;
}

} // namespace detail

inline void fit_beta_calibration_on_rows(int N, const double* eta, const double* y,
                                         const std::vector<int>& rows,
                                         double& out_a, double& out_b, double& out_c,
                                         const double* sample_weight = nullptr) {
  out_a = 1.0;
  out_b = 1.0;
  out_c = 0.0;
  const int nr = static_cast<int>(rows.size());
  if (nr <= 0 || !eta || !y) return;

  std::vector<double> phi1_v, phi2_v, y_v, w_v;
  phi1_v.reserve(nr);
  phi2_v.reserve(nr);
  y_v.reserve(nr);
  if (sample_weight) w_v.reserve(nr);

  constexpr int kVec = 1024;
  double e_buf[kVec], arg_buf[kVec], exp_buf[kVec], lp_buf[kVec];
  int k = 0;
  while (k < nr) {
    int cn = 0;
    while (k < nr && cn < kVec) {
      int r = rows[k++];
      if (r < 0 || r >= N) continue;
      double raw = eta[r];
      double ei = std::isfinite(raw) ? std::clamp(raw, -35.0, 35.0) : 0.0;
      e_buf[cn] = ei;
      arg_buf[cn] = -std::abs(ei);
      y_v.push_back((y[r] > 0.5) ? 1.0 : 0.0);
      if (sample_weight) w_v.push_back(sample_weight[r]);
      ++cn;
    }
    if (cn == 0) break;
    vexp_f64(cn, arg_buf, exp_buf);
    vlog1p_f64(cn, exp_buf, lp_buf);
    for (int j = 0; j < cn; ++j) {
      double ei = e_buf[j];
      double lp = lp_buf[j];
      if (ei >= 0.0) {
        phi2_v.push_back(ei + lp);
        phi1_v.push_back(-lp);
      } else {
        phi2_v.push_back(lp);
        phi1_v.push_back(ei - lp);
      }
    }
  }
  detail::fit_beta_calibration_precomputed(
      static_cast<int>(phi1_v.size()), phi1_v.data(), phi2_v.data(),
      y_v.data(), sample_weight ? w_v.data() : nullptr, out_a, out_b, out_c);
}

inline void fit_affine_calibration_on_rows(TaskType task, int N, int out_dim,
                                           const double* eta, const double* y,
                                           const std::vector<int>& rows,
                                           bool fit_bias,
                                           double& out_beta, std::vector<double>& out_bias,
                                           const double* sample_weight = nullptr) {
  out_beta = 1.0;
  out_bias.assign(out_dim, 0.0);
  const int nr = static_cast<int>(rows.size());
  if (nr <= 0 || task == TaskType::Regression) return;

  if (!fit_bias) {
    std::vector<double> eta_sub(static_cast<size_t>(nr) * out_dim);
    std::vector<double> y_sub(nr);
    std::vector<double> w_sub;
    if (sample_weight) w_sub.resize(nr);
    for (int k = 0; k < nr; ++k) {
      int r = rows[k];
      y_sub[k] = y[r];
      if (sample_weight) w_sub[k] = sample_weight[r];
      for (int c = 0; c < out_dim; ++c) {
        eta_sub[static_cast<size_t>(c) * nr + k] = eta[static_cast<size_t>(c) * N + r];
      }
    }
    double b_opt = 1.0;
    compute_ts_refinement(task, nr, out_dim, eta_sub.data(), y_sub.data(), 1.0, &b_opt,
                          nullptr, nullptr, nullptr, sample_weight ? w_sub.data() : nullptr);
    out_beta = std::clamp(b_opt, 0.1, 10.0);
    return;
  }

  const double u_lo = std::log(0.1);
  const double u_hi = std::log(10.0);
  if (task == TaskType::Binary) {
    std::vector<double> e_v(nr), y_v(nr), w_v;
    if (sample_weight) w_v.resize(nr);
    for (int k = 0; k < nr; ++k) {
      int r = rows[k];
      double raw = eta[r];
      e_v[k] = std::isfinite(raw) ? std::clamp(raw, -35.0, 35.0) : 0.0;
      y_v[k] = (y[r] > 0.5) ? 1.0 : 0.0;
      if (sample_weight) w_v[k] = sample_weight[r];
    }
    const double* wp = sample_weight ? w_v.data() : nullptr;
    constexpr int kBlk = 4096;
    constexpr int kVec = 1024;
    const bool use_blocked = (nr >= 16384);
    const int n_blocks = use_blocked ? ((nr + kBlk - 1) / kBlk) : 1;
    const bool par = use_blocked && can_parallel_loss_blocks(n_blocks);

    struct AffAcc {
      double ll = 0.0, g0 = 0.0, g1 = 0.0, h00 = 0.0, h01 = 0.0, h11 = 0.0;
    };
    std::vector<AffAcc> blk_acc(use_blocked ? n_blocks : 1);

    auto eval_range = [&](int i0, int i1, double bt, double bb, bool need_gh) noexcept -> AffAcc {
      AffAcc acc;
      double z_buf[kVec], arg_buf[kVec], exp_buf[kVec], lp_buf[kVec];
      for (int c0 = i0; c0 < i1; c0 += kVec) {
        const int cn = std::min(kVec, i1 - c0);
        for (int k = 0; k < cn; ++k) {
          double z = std::clamp(bt * e_v[c0 + k] + bb, -34.0, 34.0);
          z_buf[k] = z;
          arg_buf[k] = -std::abs(z);
        }
        vexp_f64(cn, arg_buf, exp_buf);
        vlog1p_f64(cn, exp_buf, lp_buf);
        if (!need_gh) {
          if (!wp) {
            for (int k = 0; k < cn; ++k) {
              double z = z_buf[k];
              acc.ll += ((z > 0.0) ? z : 0.0) + lp_buf[k] - y_v[c0 + k] * z;
            }
          } else {
            for (int k = 0; k < cn; ++k) {
              double z = z_buf[k];
              acc.ll += wp[c0 + k] * (((z > 0.0) ? z : 0.0) + lp_buf[k] - y_v[c0 + k] * z);
            }
          }
        } else {
          for (int k = 0; k < cn; ++k) {
            const int idx = c0 + k;
            double z = z_buf[k];
            double em = exp_buf[k];
            double yi = y_v[idx];
            double wi = wp ? wp[idx] : 1.0;
            acc.ll += wi * (((z > 0.0) ? z : 0.0) + lp_buf[k] - yi * z);
            double inv1p = 1.0 / (1.0 + em);
            double p = (z >= 0.0) ? inv1p : (em * inv1p);
            double w = wi * p * (1.0 - p);
            double diff = wi * (p - yi);
            double be = bt * e_v[idx];
            acc.g0 += diff * be;
            acc.g1 += diff;
            acc.h00 += w * be * be;
            acc.h01 += w * be;
            acc.h11 += w;
          }
        }
      }
      return acc;
    };

    double u = 0.0, b = 0.0;
    auto eval_obj = [&](double uu, double bb, bool need_gh,
                        double& g0, double& g1, double& h00, double& h01, double& h11) -> double {
      double bt = std::exp(uu);
      double ll = 0.5 * 1.0 * uu * uu + 0.5 * 1.0 * bb * bb;
      if (need_gh) {
        g0 = 1.0 * uu;
        g1 = 1.0 * bb;
        h00 = 1.0;
        h01 = 0.0;
        h11 = 1.0;
      }
      if (use_blocked) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par)
#endif
        for (int bi = 0; bi < n_blocks; ++bi) {
          int i0 = bi * kBlk;
          blk_acc[bi] = eval_range(i0, std::min(nr, i0 + kBlk), bt, bb, need_gh);
        }
        for (int bi = 0; bi < n_blocks; ++bi) {
          const AffAcc& a = blk_acc[bi];
          ll += a.ll;
          if (need_gh) {
            g0 += a.g0; g1 += a.g1;
            h00 += a.h00; h01 += a.h01; h11 += a.h11;
          }
        }
      } else {
        AffAcc a = eval_range(0, nr, bt, bb, need_gh);
        ll += a.ll;
        if (need_gh) {
          g0 += a.g0; g1 += a.g1;
          h00 += a.h00; h01 += a.h01; h11 += a.h11;
        }
      }
      return ll;
    };
    for (int it = 0; it < 12; ++it) {
      double g0 = 0.0, g1 = 0.0, h00 = 0.0, h01 = 0.0, h11 = 0.0;
      double cur_obj = eval_obj(u, b, true, g0, g1, h00, h01, h11);
      double det = h00 * h11 - h01 * h01;
      if (det <= 1e-12) break;
      double du = (h11 * g0 - h01 * g1) / det;
      double db = (-h01 * g0 + h00 * g1) / det;
      double step_s = 1.0;
      bool acc = false;
      for (int ls = 0; ls < 5; ++ls) {
        double uc = std::clamp(u - step_s * du, u_lo, u_hi);
        double bc = std::clamp(b - step_s * db, -3.0, 3.0);
        double d0 = 0.0, d1 = 0.0, d00 = 0.0, d01 = 0.0, d11 = 0.0;
        double no = eval_obj(uc, bc, false, d0, d1, d00, d01, d11);
        if (std::isfinite(no) && no <= cur_obj) {
          if (std::abs(uc - u) + std::abs(bc - b) < 1e-6) {
            u = uc; b = bc; acc = true; it = 99; break;
          }
          u = uc; b = bc; acc = true; break;
        }
        step_s *= 0.5;
      }
      if (!acc) break;
    }
    out_beta = std::clamp(std::exp(u), 0.1, 10.0);
    out_bias[0] = std::clamp(b, -3.0, 3.0);
    return;
  }

  // Multiclass: log-temperature u + zero-sum class bias vector b in R^C
  const int C = std::max(2, out_dim);
  const size_t nr_sz = static_cast<size_t>(nr);
  const size_t N_sz = static_cast<size_t>(N);
  std::vector<double> E_sub(nr_sz * C);
  std::vector<int> cls_v(nr);
  std::vector<double> w_v;
  if (sample_weight) w_v.resize(nr);
  for (int k = 0; k < nr; ++k) {
    int r = rows[k];
    cls_v[k] = std::clamp(static_cast<int>(std::llround(y[r])), 0, C - 1);
    if (sample_weight) w_v[k] = sample_weight[r];
  }
  for (int c = 0; c < C; ++c) {
    const double* src = eta + static_cast<size_t>(c) * N_sz;
    double* dst = E_sub.data() + static_cast<size_t>(c) * nr_sz;
    for (int k = 0; k < nr; ++k) {
      double ev = src[rows[k]];
      dst[k] = std::isfinite(ev) ? std::clamp(ev, -35.0, 35.0) : 0.0;
    }
  }
  const double* wp = sample_weight ? w_v.data() : nullptr;
  constexpr int kBlk = 4096;
  constexpr int kVec = 512;
  const bool use_blocked = (nr >= 16384);
  const int n_blocks = use_blocked ? ((nr + kBlk - 1) / kBlk) : 1;
  const bool par = use_blocked && can_parallel_loss_blocks(n_blocks);

  double u = 0.0;
  std::vector<double> b(C, 0.0);
  Eigen::MatrixXd H_gn(C + 1, C + 1);
  Eigen::VectorXd g_gn(C + 1);
  std::vector<double> blk_obj(use_blocked ? n_blocks : 1, 0.0);
  std::vector<Eigen::VectorXd> blk_g;
  std::vector<Eigen::MatrixXd> blk_H;
  if (use_blocked) {
    blk_g.assign(n_blocks, Eigen::VectorXd::Zero(C + 1));
    blk_H.assign(n_blocks, Eigen::MatrixXd::Zero(C + 1, C + 1));
  }

  auto eval_mc_range = [&](int i0, int i1, double bt, const std::vector<double>& bv,
                           bool need_gh, Eigen::VectorXd& g_loc, Eigen::MatrixXd& H_loc) -> double {
    double obj_l = 0.0;
    if (need_gh) {
      g_loc.setZero(C + 1);
      H_loc.setZero(C + 1, C + 1);
    }
    double max_z[kVec], se_buf[kVec], lse_buf[kVec], arg_buf[kVec];
    std::vector<double> P_ch(static_cast<size_t>(kVec) * C);
    for (int c0 = i0; c0 < i1; c0 += kVec) {
      const int cn = std::min(kVec, i1 - c0);
      const double* e0 = E_sub.data() + c0;
      const double b0 = bv[0];
      for (int k = 0; k < cn; ++k) max_z[k] = bt * e0[k] + b0;
      for (int c = 1; c < C; ++c) {
        const double* ec = E_sub.data() + static_cast<size_t>(c) * nr_sz + c0;
        const double bc = bv[c];
        for (int k = 0; k < cn; ++k) {
          double zv = bt * ec[k] + bc;
          if (zv > max_z[k]) max_z[k] = zv;
        }
      }
      for (int k = 0; k < cn; ++k) se_buf[k] = 0.0;
      for (int c = 0; c < C; ++c) {
        const double* ec = E_sub.data() + static_cast<size_t>(c) * nr_sz + c0;
        const double bc = bv[c];
        double* pc = P_ch.data() + static_cast<size_t>(c) * kVec;
        for (int k = 0; k < cn; ++k) arg_buf[k] = std::clamp(bt * ec[k] + bc - max_z[k], -60.0, 0.0);
        vexp_f64(cn, arg_buf, pc);
        for (int k = 0; k < cn; ++k) se_buf[k] += pc[k];
      }
      for (int k = 0; k < cn; ++k) arg_buf[k] = std::max(1e-30, se_buf[k]);
      vlog_f64(cn, arg_buf, lse_buf);
      for (int k = 0; k < cn; ++k) {
        const int idx = c0 + k;
        const int cls = cls_v[idx];
        const double wi = wp ? wp[idx] : 1.0;
        const double true_d = std::clamp(
            bt * E_sub[static_cast<size_t>(cls) * nr_sz + idx] + bv[cls] - max_z[k], -60.0, 0.0);
        obj_l -= wi * (true_d - lse_buf[k]);
      }
      if (need_gh) {
        for (int k = 0; k < cn; ++k) {
          const int idx = c0 + k;
          const int cls = cls_v[idx];
          const double wi = wp ? wp[idx] : 1.0;
          const double inv_se = (se_buf[k] > 0.0) ? (1.0 / se_buf[k]) : (1.0 / static_cast<double>(C));
          double mu_e = 0.0, mu_e2 = 0.0, dot_ge = 0.0;
          for (int c = 0; c < C; ++c) {
            double p = P_ch[static_cast<size_t>(c) * kVec + k] * inv_se;
            P_ch[static_cast<size_t>(c) * kVec + k] = p;
            double e_cl = E_sub[static_cast<size_t>(c) * nr_sz + idx];
            double gc = p - ((c == cls) ? 1.0 : 0.0);
            dot_ge += gc * e_cl;
            mu_e += p * e_cl;
            mu_e2 += p * e_cl * e_cl;
            g_loc(1 + c) += wi * gc;
          }
          g_loc(0) += wi * bt * dot_ge;
          H_loc(0, 0) += wi * bt * bt * std::max(0.0, mu_e2 - mu_e * mu_e);
          for (int c = 0; c < C; ++c) {
            double pc = P_ch[static_cast<size_t>(c) * kVec + k];
            double e_cl = E_sub[static_cast<size_t>(c) * nr_sz + idx];
            double hub = wi * bt * pc * (e_cl - mu_e);
            H_loc(0, 1 + c) += hub;
            H_loc(1 + c, 0) += hub;
            H_loc(1 + c, 1 + c) += wi * pc;
            for (int c2 = 0; c2 < C; ++c2) {
              H_loc(1 + c, 1 + c2) -= wi * pc * P_ch[static_cast<size_t>(c2) * kVec + k];
            }
          }
        }
      }
    }
    return obj_l;
  };

  auto eval_mc = [&](double uu, const std::vector<double>& bv, bool need_gh) -> double {
    double bt = std::exp(uu);
    double obj = 0.5 * 1.0 * uu * uu;
    for (int c = 0; c < C; ++c) obj += 0.5 * 2.0 * bv[c] * bv[c];
    if (need_gh) {
      H_gn.setZero();
      g_gn.setZero();
      g_gn(0) = 1.0 * uu;
      H_gn(0, 0) = 1.0 + 1e-4;
      for (int c = 0; c < C; ++c) {
        g_gn(1 + c) = 2.0 * bv[c];
        H_gn(1 + c, 1 + c) = 2.0 + 1e-4;
      }
    }
    if (use_blocked) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par)
#endif
      for (int bi = 0; bi < n_blocks; ++bi) {
        int i0 = bi * kBlk;
        blk_obj[bi] = eval_mc_range(i0, std::min(nr, i0 + kBlk), bt, bv, need_gh, blk_g[bi], blk_H[bi]);
      }
      for (int bi = 0; bi < n_blocks; ++bi) {
        obj += blk_obj[bi];
        if (need_gh) {
          g_gn += blk_g[bi];
          H_gn += blk_H[bi];
        }
      }
    } else {
      Eigen::VectorXd g_loc;
      Eigen::MatrixXd H_loc;
      obj += eval_mc_range(0, nr, bt, bv, need_gh, g_loc, H_loc);
      if (need_gh) {
        g_gn += g_loc;
        H_gn += H_loc;
      }
    }
    return obj;
  };

  for (int it = 0; it < 10; ++it) {
    double cur_obj = eval_mc(u, b, true);
    Eigen::LDLT<Eigen::MatrixXd> ldlt(H_gn);
    if (ldlt.info() != Eigen::Success) break;
    Eigen::VectorXd step = ldlt.solve(g_gn);
    if (!step.allFinite()) break;
    double step_s = 1.0;
    bool acc = false;
    for (int ls = 0; ls < 5; ++ls) {
      double uc = std::clamp(u - step_s * step(0), u_lo, u_hi);
      std::vector<double> bc(C);
      double mb = 0.0;
      for (int c = 0; c < C; ++c) {
        bc[c] = std::clamp(b[c] - step_s * step(1 + c), -3.0, 3.0);
        mb += bc[c];
      }
      mb /= static_cast<double>(C);
      for (int c = 0; c < C; ++c) bc[c] -= mb;
      double no = eval_mc(uc, bc, false);
      if (std::isfinite(no) && no <= cur_obj) {
        double chg = std::abs(uc - u);
        for (int c = 0; c < C; ++c) chg += std::abs(bc[c] - b[c]);
        u = uc;
        b = std::move(bc);
        acc = true;
        if (chg < 1e-6) it = 99;
        break;
      }
      step_s *= 0.5;
    }
    if (!acc) break;
  }
  out_beta = std::clamp(std::exp(u), 0.1, 10.0);
  for (int c = 0; c < C; ++c) out_bias[c] = b[c];
}

// 5-fold cross-validated scalar/affine logit calibration preserving OOF strictness
inline AffineCalibrationResult fit_cv_affine_calibration(TaskType task, int N, int out_dim,
                                                         const double* eta, const double* y,
                                                         int seed,
                                                         const double* sample_weight = nullptr,
                                                         const std::vector<int>* ext_fold_of = nullptr,
                                                         int ext_k_cv = -1) {
  AffineCalibrationResult res;
  const int C = (task == TaskType::Multiclass) ? std::max(2, out_dim) : 1;
  res.bias.assign(C, 0.0);
  if (task == TaskType::Regression || N < 40 || !eta || !y) {
    if (N > 0 && eta && y) {
      res.raw_cv_loss = compute_task_loss_from_eta(task, N, C, eta, y, sample_weight);
      res.cal_cv_loss = res.raw_cv_loss;
    }
    return res;
  }

  int kCalFolds = 5;
  std::vector<int> fold_of;
  if (ext_fold_of && static_cast<int>(ext_fold_of->size()) == N && ext_k_cv >= 2) {
    bool ok_f = true;
    std::vector<int> fcnt(ext_k_cv, 0);
    for (int i = 0; i < N; ++i) {
      int fi = (*ext_fold_of)[i];
      if (fi < 0 || fi >= ext_k_cv) { ok_f = false; break; }
      fcnt[fi]++;
    }
    for (int f = 0; f < ext_k_cv && ok_f; ++f) {
      if (fcnt[f] < 1) ok_f = false;
    }
    if (ok_f) {
      kCalFolds = ext_k_cv;
      fold_of = *ext_fold_of;
    }
  }
  if (fold_of.empty()) {
    fold_of = make_stratified_folds(y, task, N, kCalFolds, static_cast<uint64_t>(seed + 1511));
  }
  std::vector<std::vector<int>> tr_r(kCalFolds), va_r(kCalFolds);
  for (int f = 0; f < kCalFolds; ++f) {
    va_r[f].reserve(N / kCalFolds + 4);
    tr_r[f].reserve(N - N / kCalFolds + 4);
  }
  for (int i = 0; i < N; ++i) {
    int rf = fold_of[i];
    va_r[rf].push_back(i);
    for (int f = 0; f < kCalFolds; ++f) {
      if (f != rf) tr_r[f].push_back(i);
    }
  }

  const bool allow_affine = (task == TaskType::Binary) || (N >= 25 * C);
  const bool allow_beta = (task == TaskType::Binary) && (N >= 400);
  std::vector<double> oof_scalar(static_cast<size_t>(N) * C, 0.0);
  std::vector<double> oof_affine;
  if (allow_affine) oof_affine.assign(static_cast<size_t>(N) * C, 0.0);
  std::vector<double> oof_beta;
  std::vector<double> phi1_all, phi2_all, y_bin_all;
  if (allow_beta) {
    oof_beta.assign(N, 0.0);
    detail::precompute_beta_phi(N, eta, phi1_all, phi2_all);
    y_bin_all.resize(N);
    for (int i = 0; i < N; ++i) y_bin_all[i] = (y[i] > 0.5) ? 1.0 : 0.0;
  }

  const bool par_folds = (N >= 1024) && can_parallel_loss_blocks(kCalFolds);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_folds)
#endif
  for (int f = 0; f < kCalFolds; ++f) {
    double sb = 1.0;
    std::vector<double> sbias;
    fit_affine_calibration_on_rows(task, N, C, eta, y, tr_r[f], false, sb, sbias, sample_weight);
    for (int r : va_r[f]) {
      for (int c = 0; c < C; ++c) {
        oof_scalar[static_cast<size_t>(c) * N + r] = sb * eta[static_cast<size_t>(c) * N + r];
      }
    }
    if (allow_affine) {
      double ab = 1.0;
      std::vector<double> abias;
      fit_affine_calibration_on_rows(task, N, C, eta, y, tr_r[f], true, ab, abias, sample_weight);
      for (int r : va_r[f]) {
        for (int c = 0; c < C; ++c) {
          oof_affine[static_cast<size_t>(c) * N + r] = ab * eta[static_cast<size_t>(c) * N + r] + abias[c];
        }
      }
    }
    if (allow_beta) {
      const int nr = static_cast<int>(tr_r[f].size());
      std::vector<double> p1_f(nr), p2_f(nr), y_f(nr), w_f;
      if (sample_weight) w_f.resize(nr);
      for (int k = 0; k < nr; ++k) {
        int r = tr_r[f][k];
        p1_f[k] = phi1_all[r];
        p2_f[k] = phi2_all[r];
        y_f[k] = y_bin_all[r];
        if (sample_weight) w_f[k] = sample_weight[r];
      }
      double ba = 1.0, bb = 1.0, bc = 0.0;
      detail::fit_beta_calibration_precomputed(
          nr, p1_f.data(), p2_f.data(), y_f.data(),
          sample_weight ? w_f.data() : nullptr, ba, bb, bc);
      for (int r : va_r[f]) {
        oof_beta[r] = ba * phi1_all[r] + bb * phi2_all[r] + bc;
      }
    }
  }

  PairedOOFResult pr_scalar = eval_paired_oof_improvement(task, N, C, eta, oof_scalar.data(), y, 1.0, 1.0, sample_weight);
  res.raw_cv_loss = pr_scalar.ref_loss;
  res.cal_cv_loss = pr_scalar.ref_loss;
  bool use_scalar = std::isfinite(pr_scalar.cand_loss) && (pr_scalar.mean_d > 0.0) && (pr_scalar.t_stat > 1.0);
  const double* cur_best_eta = use_scalar ? oof_scalar.data() : eta;
  double cur_best_loss = use_scalar ? pr_scalar.cand_loss : pr_scalar.ref_loss;

  bool use_affine = false;
  if (allow_affine) {
    PairedOOFResult pr_aff_raw = eval_paired_oof_improvement(task, N, C, eta, oof_affine.data(), y, 1.0, 1.0, sample_weight);
    PairedOOFResult pr_aff_best = eval_paired_oof_improvement(task, N, C, cur_best_eta, oof_affine.data(), y, 1.0, 1.0, sample_weight);
    if (std::isfinite(pr_aff_raw.cand_loss) &&
        pr_aff_raw.mean_d > 0.0 && pr_aff_raw.t_stat > 1.0 &&
        pr_aff_best.mean_d > 0.0 && pr_aff_best.t_stat > 1.0) {
      use_affine = true;
      cur_best_eta = oof_affine.data();
      cur_best_loss = pr_aff_raw.cand_loss;
    }
  }

  bool use_beta = false;
  if (allow_beta) {
    PairedOOFResult pr_beta_raw = eval_paired_oof_improvement(task, N, 1, eta, oof_beta.data(), y, 1.0, 1.0, sample_weight);
    PairedOOFResult pr_beta_best = eval_paired_oof_improvement(task, N, 1, cur_best_eta, oof_beta.data(), y, 1.0, 1.0, sample_weight);
    if (std::isfinite(pr_beta_raw.cand_loss) &&
        pr_beta_raw.mean_d > 0.0 && pr_beta_raw.t_stat > 1.80 &&
        pr_beta_best.mean_d > 0.0 && pr_beta_best.t_stat > 1.80) {
      use_beta = true;
      cur_best_loss = pr_beta_raw.cand_loss;
    }
  }

  if (use_beta) {
    double ba_all = 1.0, bb_all = 1.0, bc_all = 0.0;
    detail::fit_beta_calibration_precomputed(
        N, phi1_all.data(), phi2_all.data(), y_bin_all.data(), sample_weight,
        ba_all, bb_all, bc_all);
    res.accepted = true;
    res.beta_cal_used = true;
    res.affine_used = false;
    res.beta_a = ba_all;
    res.beta_b = bb_all;
    res.beta = 0.5 * (ba_all + bb_all);
    res.bias[0] = bc_all;
    res.cal_cv_loss = cur_best_loss;
  } else if (use_affine || use_scalar) {
    std::vector<int> all_rows(N);
    std::iota(all_rows.begin(), all_rows.end(), 0);
    fit_affine_calibration_on_rows(task, N, C, eta, y, all_rows, use_affine, res.beta, res.bias, sample_weight);
    res.accepted = true;
    res.affine_used = use_affine;
    res.cal_cv_loss = cur_best_loss;
  }
  return res;
}

inline double compute_eval_metric(TaskType task, int n, int out_dim,
                                  const double* eta_raw, const double* y_raw,
                                  bool use_ts = false,
                                  const double* sample_weight = nullptr) {
  if (task == TaskType::Regression) {
    if (sample_weight) {
      return std::sqrt(std::max(0.0, 2.0 * compute_task_loss_from_eta(TaskType::Regression, n, out_dim, eta_raw, y_raw, sample_weight)));
    }
    return compute_rmse(n, y_raw, eta_raw);
  }
  if (use_ts) {
    return compute_ts_refinement(task, n, out_dim, eta_raw, y_raw, 1.0, nullptr, nullptr, nullptr, nullptr, sample_weight);
  }
  return compute_task_loss_from_eta(task, n, out_dim, eta_raw, y_raw, sample_weight);
}

// Reusable FP32 AdamW state container
struct AdamParam {
  Eigen::MatrixXf val;
  Eigen::MatrixXf m;
  Eigen::MatrixXf v;

  void init(int rows, int cols, float fill_val = 0.0f) {
    val = Eigen::MatrixXf::Constant(rows, cols, fill_val);
    m = Eigen::MatrixXf::Zero(rows, cols);
    v = Eigen::MatrixXf::Zero(rows, cols);
  }

  void reset_moments() {
    m.setZero();
    v.setZero();
  }

  void reset_first_moment() {
    m.setZero();
  }

  void update(const Eigen::MatrixXf& grad, double lr, double beta1, double beta2, double eps,
              double b1_corr, double b2_corr, double weight_decay = 0.0) {
    float alpha = static_cast<float>(lr * std::sqrt(b2_corr) / std::max(1e-12, b1_corr));
    float eps_scaled = static_cast<float>(eps * std::sqrt(b2_corr));
    float b1 = static_cast<float>(beta1);
    float omb1 = static_cast<float>(1.0 - beta1);
    float b2 = static_cast<float>(beta2);
    float omb2 = static_cast<float>(1.0 - beta2);
    float wd_step = std::min(0.5f, static_cast<float>(lr * weight_decay));

    float* __restrict__ vp = val.data();
    float* __restrict__ mp = m.data();
    float* __restrict__ wp = v.data();
    const float* __restrict__ gp = grad.data();
    int sz = static_cast<int>(val.size());

    if (wd_step > 0.0f) {
      for (int i = 0; i < sz; ++i) {
        float g = gp[i];
        float mv = b1 * mp[i] + omb1 * g;
        float vv = b2 * wp[i] + omb2 * g * g;
        mp[i] = mv;
        wp[i] = vv;
        float step = alpha * mv / (std::sqrt(std::max(0.0f, vv)) + eps_scaled);
        vp[i] = vp[i] * (1.0f - wd_step) - step;
      }
    } else {
      for (int i = 0; i < sz; ++i) {
        float g = gp[i];
        float mv = b1 * mp[i] + omb1 * g;
        float vv = b2 * wp[i] + omb2 * g * g;
        mp[i] = mv;
        wp[i] = vv;
        vp[i] -= alpha * mv / (std::sqrt(std::max(0.0f, vv)) + eps_scaled);
      }
    }
  }
};

// Yeo-Johnson / shifted Box-Cox MLE target transform with 7-point Gauss-Hermite quadrature unwarping
// for RMSE and exact direct median inverse for MAE.
struct YeoJohnsonTransform {
  bool active = false;
  bool use_mae = false;
  bool use_boxcox = false;
  double lambda = 1.0;
  double y_med = 0.0;
  double y_iqr = 1.0;
  double y_shift = 0.0;
  double y_lo_clamp = -1e9;
  double y_hi_clamp = 1e9;
  double sigma_z_def = 0.0;

  void reset() noexcept {
    active = false;
    use_mae = false;
    use_boxcox = false;
    lambda = 1.0;
    y_med = 0.0;
    y_iqr = 1.0;
    y_shift = 0.0;
    y_lo_clamp = -1e9;
    y_hi_clamp = 1e9;
    sigma_z_def = 0.0;
  }

  static inline double bc_fwd(double u, double lam) noexcept {
    u = std::max(1e-12, u);
    if (std::abs(lam) < 1e-6) return std::log(u);
    return (std::pow(u, lam) - 1.0) / lam;
  }

  static inline double bc_inv(double w, double lam) noexcept {
    w = std::clamp(w, -20.0, 20.0);
    if (std::abs(lam) < 1e-6) return std::exp(w);
    double inner = lam * w + 1.0;
    if (inner <= 1e-12) return (lam > 0.0) ? 0.0 : std::exp(20.0);
    return std::exp(std::clamp(std::log(inner) / lam, -20.0, 20.0));
  }

  static inline double yj_fwd(double z, double lam) noexcept {
    if (z >= 0.0) {
      if (std::abs(lam) < 1e-6) return std::log1p(z);
      return (std::pow(z + 1.0, lam) - 1.0) / lam;
    } else {
      double m = 2.0 - lam;
      if (std::abs(m) < 1e-6) return -std::log1p(-z);
      return -(std::pow(1.0 - z, m) - 1.0) / m;
    }
  }

  static inline double yj_inv(double w, double lam) noexcept {
    // Clamp extreme w so pow/exp never overflows to Inf/NaN
    w = std::clamp(w, -25.0, 25.0);
    if (w >= 0.0) {
      if (std::abs(lam) < 1e-6) return std::expm1(std::min(w, 20.0));
      double inner = lam * w + 1.0;
      if (inner <= 1e-8) return (lam < 0.0) ? std::expm1(20.0) : 0.0;
      double lp = std::log(inner) / lam;
      return std::expm1(std::clamp(lp, -20.0, 20.0));
    } else {
      double m = 2.0 - lam;
      if (std::abs(m) < 1e-6) return -std::expm1(std::min(-w, 20.0));
      double inner = 1.0 - m * w;
      if (inner <= 1e-8) return (m < 0.0) ? -std::expm1(20.0) : 0.0;
      double lp = std::log(inner) / m;
      return -std::expm1(std::clamp(lp, -20.0, 20.0));
    }
  }

  inline double forward(double y) const noexcept {
    if (!active) return y;
    if (use_boxcox) {
      double u = std::clamp((y + y_shift) / y_med, 1e-12, 1e12);
      return bc_fwd(u, lambda);
    }
    double z = std::clamp((y - y_med) / y_iqr, -1e6, 1e6);
    return yj_fwd(z, lambda);
  }

  inline double inverse_direct(double w) const noexcept {
    if (!active) return w;
    double y = use_boxcox ? (y_med * bc_inv(w, lambda) - y_shift)
                          : (y_med + y_iqr * yj_inv(w, lambda));
    return std::clamp(y, y_lo_clamp, y_hi_clamp);
  }

  // 7-point probabilists' Gauss-Hermite nodes and weights for E[g^-1(w + sigma * xi)], xi ~ N(0, 1)
  inline void inverse_gh7_with_se(double w, double sigma_w,
                                  double& out_mean, double& out_se) const noexcept {
    if (!active) {
      out_mean = w;
      out_se = (std::isfinite(sigma_w) && sigma_w > 0.0) ? sigma_w : 0.0;
      return;
    }
    if (use_mae) {
      out_mean = inverse_direct(w);
      double s = (std::isfinite(sigma_w) && sigma_w > 1e-6) ? std::min(sigma_w, 3.0) : 0.0;
      out_se = (s > 0.0)
                   ? std::max(1e-12, 0.5 * std::abs(inverse_direct(w + s) - inverse_direct(w - s)))
                   : 0.0;
      return;
    }
    if (!std::isfinite(sigma_w) || sigma_w <= 1e-6) {
      out_mean = inverse_direct(w);
      out_se = 0.0;
      return;
    }
    double sig = std::min(sigma_w, 3.0);
    // Probabilists' GH-7 nodes: sqrt(2) * physicists' roots; weights / sqrt(pi)
    static constexpr double kNodes[7] = {
        -3.750439717725742, -2.366759410734541, -1.154405394739968,
         0.0,
         1.154405394739968,  2.366759410734541,  3.750439717725742};
    static constexpr double kWeights[7] = {
        0.000548268855972, 0.030757123967585, 0.240123178599399,
        0.457142857142857,
        0.240123178599399, 0.030757123967585, 0.000548268855972};
    double yk[7];
    double mu = 0.0;
    for (int k = 0; k < 7; ++k) {
      yk[k] = inverse_direct(w + sig * kNodes[k]);
      mu += kWeights[k] * yk[k];
    }
    double var = 0.0;
    for (int k = 0; k < 7; ++k) {
      double d = yk[k] - mu;
      var += kWeights[k] * d * d;
    }
    out_mean = std::clamp(mu, y_lo_clamp, y_hi_clamp);
    out_se = std::sqrt(std::max(0.0, var));
  }

  inline double inverse_gh7(double w, double sigma_w) const noexcept {
    double out_mean = 0.0, out_se = 0.0;
    inverse_gh7_with_se(w, sigma_w, out_mean, out_se);
    return out_mean;
  }

  static inline double compute_skewness(const double* y, int N) {
    if (N < 8) return 0.0;
    double m = 0.0;
    for (int i = 0; i < N; ++i) m += y[i];
    m /= N;
    double m2 = 0.0, m3 = 0.0;
    for (int i = 0; i < N; ++i) {
      double d = y[i] - m;
      m2 += d * d;
      m3 += d * d * d;
    }
    m2 /= N;
    if (m2 <= 1e-18) return 0.0;
    return (m3 / N) / std::pow(m2, 1.5);
  }

  bool fit(const double* y, int N, int mode, int eval_metric_code) {
    reset();
    if (mode == 0 || N < 40 || !y) return false;
    use_mae = (eval_metric_code == 4);

    std::vector<double> ys;
    ys.reserve(N);
    double y_min = std::numeric_limits<double>::infinity();
    double y_max = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < N; ++i) {
      if (std::isfinite(y[i])) {
        ys.push_back(y[i]);
        if (y[i] < y_min) y_min = y[i];
        if (y[i] > y_max) y_max = y[i];
      }
    }
    if (static_cast<int>(ys.size()) < 40 || y_max - y_min <= 1e-12) return false;

    double skew = compute_skewness(ys.data(), static_cast<int>(ys.size()));
    // Auto-mode only warps genuinely right-skewed / heavy upper-tail regression targets
    if (mode < 0 && (N < 80 || skew <= 1.25)) return false;

    std::sort(ys.begin(), ys.end());
    size_t n_ok = ys.size();
    y_med = ys[n_ok / 2];
    double q25 = ys[n_ok / 4];
    double q75 = ys[(3 * n_ok) / 4];
    double iqr = q75 - q25;
    if (iqr <= 1e-12) iqr = (y_max - y_min) * 0.25;
    y_iqr = std::max(1e-9, iqr);
    double span = std::max(1e-9, y_max - y_min);
    // Safe tail bounds allow realistic extrapolation without exp() overflow
    y_lo_clamp = (y_min >= 0.0) ? 0.0 : (y_min - 3.0 * span);
    y_hi_clamp = y_max + 4.0 * span;

    std::vector<double> z(n_ok);
    double sum_jac = 0.0;
    if (y_min >= 0.0) {
      use_boxcox = true;
      if (y_min > 1e-9 * y_iqr) {
        y_shift = 0.0;
      } else {
        double pos_min = 0.05 * y_iqr;
        for (size_t i = 0; i < n_ok; ++i) {
          if (ys[i] > 1e-12) {
            pos_min = ys[i];
            break;
          }
        }
        y_shift = 0.5 * pos_min;
      }
      y_med = std::max(1e-9, ys[n_ok / 2] + y_shift);
      for (size_t i = 0; i < n_ok; ++i) {
        z[i] = std::max(1e-12, (ys[i] + y_shift) / y_med);
        sum_jac += std::log(z[i]);
      }
    } else {
      use_boxcox = false;
      y_shift = 0.0;
      for (size_t i = 0; i < n_ok; ++i) {
        z[i] = (ys[i] - y_med) / y_iqr;
        sum_jac += (z[i] >= 0.0) ? std::log1p(z[i]) : -std::log1p(-z[i]);
      }
    }

    // 1D profile MLE over lambda (auto: pole-free [0.0, 0.90]; forced: [-1.0, 2.0])
    const double lam_lo = (mode < 0) ? 0.0 : -1.0;
    const double lam_hi = (mode < 0) ? 0.90 : 2.0;
    const int n_grid = (mode < 0) ? 36 : 60;
    double best_lam = 1.0;
    double best_ll = -std::numeric_limits<double>::infinity();
    std::vector<double> w(n_ok);
    for (int gi = 0; gi <= n_grid; ++gi) {
      double lam = lam_lo + (lam_hi - lam_lo) * (static_cast<double>(gi) / static_cast<double>(n_grid));
      double mu = 0.0;
      bool fin = true;
      for (size_t i = 0; i < n_ok; ++i) {
        double v = use_boxcox ? bc_fwd(z[i], lam) : yj_fwd(z[i], lam);
        if (!std::isfinite(v)) { fin = false; break; }
        w[i] = v;
        mu += v;
      }
      if (!fin) continue;
      mu /= static_cast<double>(n_ok);
      double var = 0.0;
      for (size_t i = 0; i < n_ok; ++i) {
        double d = w[i] - mu;
        var += d * d;
      }
      var /= static_cast<double>(n_ok);
      if (var <= 1e-18 || !std::isfinite(var)) continue;
      double ll = -0.5 * static_cast<double>(n_ok) * std::log(var) + (lam - 1.0) * sum_jac;
      if (ll > best_ll) {
        best_ll = ll;
        best_lam = lam;
      }
    }
    if (!std::isfinite(best_ll)) return false;
    // Skip near-identity warp (|lambda - 1| < 0.08) in auto mode
    if (mode < 0 && std::abs(best_lam - 1.0) < 0.08) return false;
    // Also verify skewness strictly improves in warped space in auto mode
    if (mode < 0) {
      for (size_t i = 0; i < n_ok; ++i) w[i] = use_boxcox ? bc_fwd(z[i], best_lam) : yj_fwd(z[i], best_lam);
      double w_skew = compute_skewness(w.data(), static_cast<int>(n_ok));
      if (std::abs(w_skew) >= 0.75 * std::abs(skew)) return false;
    }

    lambda = best_lam;
    active = true;
    return true;
  }

  // Fast K-fold ridge OOF check in original y-space to guarantee auto-mode never regresses RMSE/MAE.
  bool verify_oof_gain(const float* z_soft_cm, int N, int d_cols,
                       const double* y_orig, const std::vector<int>& fold_of,
                       int k_folds, const double* sample_weight = nullptr) {
    if (!active) return false;
    if (!z_soft_cm || !y_orig || N < 40 || d_cols <= 0 || k_folds < 2 ||
        static_cast<int>(fold_of.size()) != N) {
      reset();
      return false;
    }

    const int P = std::min(d_cols, 24);
    const int D = P + 1; // + intercept at index P
    std::vector<double> w_vec(N, 0.0);
    for (int i = 0; i < N; ++i) w_vec[i] = forward(y_orig[i]);

    std::vector<double> pred_raw(N, 0.0);
    std::vector<double> pred_yj(N, 0.0);
    std::vector<uint8_t> seen(N, 0u);
    std::vector<double> xrow(D, 1.0);

    for (int f = 0; f < k_folds; ++f) {
      Eigen::MatrixXd XtX = Eigen::MatrixXd::Zero(D, D);
      Eigen::VectorXd Xty = Eigen::VectorXd::Zero(D);
      Eigen::VectorXd Xtw = Eigen::VectorXd::Zero(D);
      int n_tr = 0;
      for (int i = 0; i < N; ++i) {
        if (fold_of[i] == f) continue;
        double wi = sample_weight ? std::max(0.0, sample_weight[i]) : 1.0;
        if (wi <= 0.0) continue;
        for (int j = 0; j < P; ++j) {
          float v = z_soft_cm[static_cast<size_t>(j) * static_cast<size_t>(N) + static_cast<size_t>(i)];
          xrow[j] = std::isfinite(v) ? std::clamp(static_cast<double>(v), -6.0, 6.0) : 0.0;
        }
        xrow[P] = 1.0;
        for (int j = 0; j < D; ++j) {
          double wxj = wi * xrow[j];
          Xty(j) += wxj * y_orig[i];
          Xtw(j) += wxj * w_vec[i];
          for (int k = j; k < D; ++k) XtX(j, k) += wxj * xrow[k];
        }
        ++n_tr;
      }
      if (n_tr < D + 4) {
        reset();
        return false;
      }
      for (int j = 0; j < D; ++j) {
        for (int k = 0; k < j; ++k) XtX(j, k) = XtX(k, j);
      }
      for (int j = 0; j < P; ++j) XtX(j, j) += 1.0;
      XtX(P, P) += 1e-8;
      Eigen::LDLT<Eigen::MatrixXd> ldlt(XtX);
      if (ldlt.info() != Eigen::Success) {
        reset();
        return false;
      }
      Eigen::VectorXd b_y = ldlt.solve(Xty);
      Eigen::VectorXd b_w = ldlt.solve(Xtw);
      if (!b_y.allFinite() || !b_w.allFinite()) {
        reset();
        return false;
      }

      double w_ss = 0.0, w_wt = 0.0;
      for (int i = 0; i < N; ++i) {
        if (fold_of[i] == f) continue;
        double wi = sample_weight ? std::max(0.0, sample_weight[i]) : 1.0;
        if (wi <= 0.0) continue;
        double wh = b_w(P);
        for (int j = 0; j < P; ++j) {
          float v = z_soft_cm[static_cast<size_t>(j) * static_cast<size_t>(N) + static_cast<size_t>(i)];
          double xv = std::isfinite(v) ? std::clamp(static_cast<double>(v), -6.0, 6.0) : 0.0;
          wh += b_w(j) * xv;
        }
        double d = w_vec[i] - wh;
        w_ss += wi * d * d;
        w_wt += wi;
      }
      double sig_f = (w_wt > 1.0) ? std::clamp(std::sqrt(w_ss / w_wt), 1e-4, 3.0) : 0.0;

      for (int i = 0; i < N; ++i) {
        if (fold_of[i] != f) continue;
        double yh = b_y(P);
        double wh = b_w(P);
        for (int j = 0; j < P; ++j) {
          float v = z_soft_cm[static_cast<size_t>(j) * static_cast<size_t>(N) + static_cast<size_t>(i)];
          double xv = std::isfinite(v) ? std::clamp(static_cast<double>(v), -6.0, 6.0) : 0.0;
          yh += b_y(j) * xv;
          wh += b_w(j) * xv;
        }
        pred_raw[i] = yh;
        pred_yj[i] = inverse_gh7(wh, sig_f);
        seen[i] = 1u;
      }
    }

    double sum_raw = 0.0, sum_yj = 0.0, sum_w = 0.0;
    double sum_wd = 0.0, sum_wd2 = 0.0;
    int n_ev = 0;
    for (int i = 0; i < N; ++i) {
      if (!seen[i]) continue;
      double wi = sample_weight ? std::max(0.0, sample_weight[i]) : 1.0;
      if (wi <= 0.0) continue;
      double er = y_orig[i] - pred_raw[i];
      double ey = y_orig[i] - pred_yj[i];
      if (!std::isfinite(er) || !std::isfinite(ey)) {
        reset();
        return false;
      }
      double lr = use_mae ? std::abs(er) : (0.5 * er * er);
      double ly = use_mae ? std::abs(ey) : (0.5 * ey * ey);
      double di = lr - ly;
      sum_raw += wi * lr;
      sum_yj += wi * ly;
      sum_w += wi;
      sum_wd += wi * di;
      sum_wd2 += wi * di * di;
      ++n_ev;
    }
    if (n_ev < 20 || sum_w <= 1e-12 || sum_raw <= 1e-18) {
      reset();
      return false;
    }
    double ratio = use_mae ? (sum_yj / sum_raw) : std::sqrt(std::max(0.0, sum_yj) / sum_raw);
    if (use_mae) {
      double mean_d = sum_wd / sum_w;
      double var_d = std::max(0.0, (sum_wd2 / sum_w) - mean_d * mean_d);
      double se_d = std::sqrt(var_d / static_cast<double>(std::max(1, n_ev)));
      double t_stat = (se_d > 1e-18) ? (mean_d / se_d) : 0.0;
      if (ratio <= 0.985 && t_stat >= 1.65) {
        return true;
      }
    } else {
      auto pr = eval_paired_oof_improvement(
          TaskType::Regression, N, 1, pred_raw.data(), pred_yj.data(), y_orig, 1.0, 1.0, sample_weight);
      if (ratio <= 0.985 && pr.mean_d > 0.0 && pr.t_stat >= 1.65) {
        return true;
      }
    }
    reset();
    return false;
  }
};

} // namespace math
} // namespace tabweave

#endif // TABWEAVE_MATH_PRIMITIVES_HPP

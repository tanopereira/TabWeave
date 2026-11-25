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

// RAII OpenMP thread count guard restoring host ICV on scope exit
struct OmpThreadsGuard {
  int prev_threads = 0;
  bool changed = false;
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
  }
  ~OmpThreadsGuard() noexcept {
#ifdef _OPENMP
    if (changed && prev_threads > 0) {
      omp_set_num_threads(prev_threads);
    }
#endif
  }
  OmpThreadsGuard(const OmpThreadsGuard&) = delete;
  OmpThreadsGuard& operator=(const OmpThreadsGuard&) = delete;
};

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
                                       double huber_delta = 0.0) {
  if (n <= 0 || out_dim <= 0) return;
  if (task == TaskType::Regression) {
    if (huber_delta > 0.0) {
      double inv_d = 1.0 / huber_delta;
      for (int i = 0; i < n; ++i) {
        double r = eta[i] - y[i];
        double s = r * inv_d;
        if (std::isnan(r)) { g[i] = 0.0; h[i] = 1e-4; continue; }
        if (std::isinf(r) || std::abs(s) > 1e8) {
          g[i] = std::copysign(huber_delta, r);
          h[i] = 1e-4;
        } else {
          double denom = std::sqrt(1.0 + s * s);
          g[i] = r / denom;
          h[i] = std::max(1e-4, 1.0 / (denom * denom * denom));
        }
      }
    } else {
      for (int i = 0; i < n; ++i) {
        g[i] = eta[i] - y[i];
        h[i] = 1.0;
      }
    }
  } else if (task == TaskType::Binary) {
    for (int i = 0; i < n; ++i) {
      double e = std::clamp(eta[i], -30.0, 30.0);
      double p = 1.0 / (1.0 + std::exp(-e));
      g[i] = p - y[i];
      h[i] = std::max(1e-6, p * (1.0 - p));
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
      for (int c = 0; c < out_dim; ++c) {
        size_t idx = static_cast<size_t>(c) * n + i;
        double p = g[idx] * inv_sum;
        g[idx] = p - ((c == cls) ? 1.0 : 0.0);
        h[idx] = std::max(1e-6, p * (1.0 - p));
      }
    }
  }
}

// Compute exact gradients and hessians only for indexed rows -> compact column-major (M x out_dim)
inline void compute_gradients_hessians_indexed(TaskType task, int n, int out_dim,
                                               const std::vector<int>& rows,
                                               const double* eta, const double* y,
                                               double* g_sub, double* h_sub,
                                               double huber_delta = 0.0) {
  const int m = static_cast<int>(rows.size());
  if (n <= 0 || m <= 0 || out_dim <= 0) return;
  if (task == TaskType::Regression) {
    if (huber_delta > 0.0) {
      double inv_d = 1.0 / huber_delta;
      for (int li = 0; li < m; ++li) {
        int i = rows[li];
        double r = eta[i] - y[i];
        double s = r * inv_d;
        if (std::isnan(r)) { g_sub[li] = 0.0; h_sub[li] = 1e-4; continue; }
        if (std::isinf(r) || std::abs(s) > 1e8) {
          g_sub[li] = std::copysign(huber_delta, r);
          h_sub[li] = 1e-4;
        } else {
          double denom = std::sqrt(1.0 + s * s);
          g_sub[li] = r / denom;
          h_sub[li] = std::max(1e-4, 1.0 / (denom * denom * denom));
        }
      }
    } else {
      for (int li = 0; li < m; ++li) {
        int i = rows[li];
        g_sub[li] = eta[i] - y[i];
        h_sub[li] = 1.0;
      }
    }
  } else if (task == TaskType::Binary) {
    for (int li = 0; li < m; ++li) {
      int i = rows[li];
      double e = std::clamp(eta[i], -30.0, 30.0);
      double p = 1.0 / (1.0 + std::exp(-e));
      g_sub[li] = p - y[i];
      h_sub[li] = std::max(1e-6, p * (1.0 - p));
    }
  } else {
    if (out_dim < 2) return;
    for (int li = 0; li < m; ++li) {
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
      for (int c = 0; c < out_dim; ++c) {
        size_t idx_out = static_cast<size_t>(c) * m + li;
        double p = g_sub[idx_out] * inv_sum;
        g_sub[idx_out] = p - ((c == cls) ? 1.0 : 0.0);
        h_sub[idx_out] = std::max(1e-6, p * (1.0 - p));
      }
    }
  }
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
  if (n_blocks < 2) return false;
#ifdef _OPENMP
  return omp_in_parallel() == 0;
#else
  return false;
#endif
}

inline double compute_task_loss_from_eta(TaskType task, int n, int out_dim,
                                         const double* eta, const double* y) {
  if (n <= 0) return 0.0;
  constexpr int kLossBlock = 4096;
  const bool use_blocked = (n >= 16384);
  const int n_blocks = use_blocked ? ((n + kLossBlock - 1) / kLossBlock) : 1;
  const bool par = use_blocked && can_parallel_loss_blocks(n_blocks);

  if (task == TaskType::Regression) {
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
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (par)
#endif
      for (int b = 0; b < n_blocks; ++b) {
        int i0 = b * kLossBlock;
        blk[b] = eval_block(i0, std::min(n, i0 + kLossBlock));
      }
      for (int b = 0; b < n_blocks; ++b) sse += blk[b];
    } else {
      sse = eval_block(0, n);
    }
    return 0.5 * sse / static_cast<double>(n);
  } else if (task == TaskType::Binary) {
    auto eval_block = [&](int i0, int i1) noexcept -> double {
      double ll = 0.0;
      for (int i = i0; i < i1; ++i) {
        double e = std::clamp(eta[i], -34.0, 34.0);
        double p = 1.0 / (1.0 + std::exp(-e));
        p = std::clamp(p, 1e-15, 1.0 - 1e-15);
        double yi = (y[i] > 0.5) ? 1.0 : 0.0;
        ll -= (yi * std::log(p) + (1.0 - yi) * std::log(1.0 - p));
      }
      return ll;
    };
    double ll = 0.0;
    if (use_blocked) {
      std::vector<double> blk(n_blocks, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (par)
#endif
      for (int b = 0; b < n_blocks; ++b) {
        int i0 = b * kLossBlock;
        blk[b] = eval_block(i0, std::min(n, i0 + kLossBlock));
      }
      for (int b = 0; b < n_blocks; ++b) ll += blk[b];
    } else {
      ll = eval_block(0, n);
    }
    return ll / static_cast<double>(n);
  } else {
    auto eval_block = [&](int i0, int i1) noexcept -> double {
      double ll = 0.0;
      for (int i = i0; i < i1; ++i) {
        double max_e = eta[i];
        for (int c = 1; c < out_dim; ++c) {
          double ec = eta[static_cast<size_t>(c) * n + i];
          if (ec > max_e) max_e = ec;
        }
        double sum_exp = 0.0;
        for (int c = 0; c < out_dim; ++c) {
          double d = std::clamp(eta[static_cast<size_t>(c) * n + i] - max_e, -60.0, 0.0);
          sum_exp += std::exp(d);
        }
        int cls = std::clamp(static_cast<int>(std::llround(y[i])), 0, out_dim - 1);
        double log_p = std::clamp(eta[static_cast<size_t>(cls) * n + i] - max_e, -60.0, 0.0) - std::log(std::max(1e-30, sum_exp));
        ll -= log_p;
      }
      return ll;
    };
    double ll = 0.0;
    if (use_blocked) {
      std::vector<double> blk(n_blocks, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (par)
#endif
      for (int b = 0; b < n_blocks; ++b) {
        int i0 = b * kLossBlock;
        blk[b] = eval_block(i0, std::min(n, i0 + kLossBlock));
      }
      for (int b = 0; b < n_blocks; ++b) ll += blk[b];
    } else {
      ll = eval_block(0, n);
    }
    return ll / static_cast<double>(n);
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

// Strictly deterministic 1D convex inverse-temperature optimization + unsmoothed log-loss evaluation
// (Temperature-Scaled Refinement with Laplace target smoothing alpha during beta optimization).
inline double compute_ts_refinement(TaskType task, int n, int out_dim,
                                    const double* eta, const double* y,
                                    double alpha = 1.0, double* out_beta = nullptr) {
  if (out_beta) *out_beta = 1.0;
  if (n <= 0) return 0.0;
  if (task == TaskType::Regression) {
    return compute_task_loss_from_eta(task, n, out_dim, eta, y);
  }

  const double inv_n = 1.0 / static_cast<double>(n);
  constexpr int kLossBlock = 4096;
  const bool use_blocked = (n >= 16384);
  const int n_blocks = use_blocked ? ((n + kLossBlock - 1) / kLossBlock) : 1;
  const bool par = use_blocked && can_parallel_loss_blocks(n_blocks);

  if (task == TaskType::Binary) {
    int N1 = 0;
    std::vector<uint8_t> y_bin(n);
    if (use_blocked) {
      std::vector<int> blk_n1(n_blocks, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (par)
#endif
      for (int b = 0; b < n_blocks; ++b) {
        int i0 = b * kLossBlock;
        int i1 = std::min(n, i0 + kLossBlock);
        int c1 = 0;
        for (int i = i0; i < i1; ++i) {
          uint8_t yi = (y[i] > 0.5) ? 1 : 0;
          y_bin[i] = yi;
          c1 += yi;
        }
        blk_n1[b] = c1;
      }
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
      return compute_task_loss_from_eta(TaskType::Binary, n, 1, eta, y);
    }

    const double w1 = (static_cast<double>(N1) + alpha) / (static_cast<double>(N1) + 2.0 * alpha);
    const double w0 = alpha / (static_cast<double>(N0) + 2.0 * alpha);

    std::vector<double> z(n);
    double sum_wz = 0.0;
    if (use_blocked) {
      std::vector<double> blk_wz(n_blocks, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (par)
#endif
      for (int b = 0; b < n_blocks; ++b) {
        int i0 = b * kLossBlock;
        int i1 = std::min(n, i0 + kLossBlock);
        double bwz = 0.0;
        for (int i = i0; i < i1; ++i) {
          double raw = eta[i];
          double zi = std::isfinite(raw) ? std::clamp(raw, -35.0, 35.0) : 0.0;
          z[i] = zi;
          bwz += (y_bin[i] ? w1 : w0) * zi;
        }
        blk_wz[b] = bwz;
      }
      for (int b = 0; b < n_blocks; ++b) sum_wz += blk_wz[b];
    } else {
      for (int i = 0; i < n; ++i) {
        double raw = eta[i];
        double zi = std::isfinite(raw) ? std::clamp(raw, -35.0, 35.0) : 0.0;
        z[i] = zi;
        sum_wz += (y_bin[i] ? w1 : w0) * zi;
      }
    }

    double beta = 1.0;
    double lo = 0.1;
    double hi = 100.0;
    std::vector<double> blk_g, blk_h;
    if (use_blocked) {
      blk_g.assign(n_blocks, 0.0);
      blk_h.assign(n_blocks, 0.0);
    }
    for (int iter = 0; iter < 15; ++iter) {
      double g = -sum_wz;
      double h = 0.0;
      if (use_blocked) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (par)
#endif
        for (int b = 0; b < n_blocks; ++b) {
          int i0 = b * kLossBlock;
          int i1 = std::min(n, i0 + kLossBlock);
          double bg = 0.0, bh = 0.0;
          for (int i = i0; i < i1; ++i) {
            double zi = z[i];
            double bz = std::clamp(beta * zi, -35.0, 35.0);
            double p = 1.0 / (1.0 + std::exp(-bz));
            bg += p * zi;
            bh += p * (1.0 - p) * zi * zi;
          }
          blk_g[b] = bg;
          blk_h[b] = bh;
        }
        for (int b = 0; b < n_blocks; ++b) {
          g += blk_g[b];
          h += blk_h[b];
        }
      } else {
        for (int i = 0; i < n; ++i) {
          double zi = z[i];
          double bz = std::clamp(beta * zi, -35.0, 35.0);
          double p = 1.0 / (1.0 + std::exp(-bz));
          g += p * zi;
          h += p * (1.0 - p) * zi * zi;
        }
      }
      if (detail::newton_bisect_beta_step(g, h, inv_n, beta, lo, hi)) {
        break;
      }
    }

    if (out_beta) *out_beta = beta;

    double ll = 0.0;
    if (use_blocked) {
      std::vector<double> blk_ll(n_blocks, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (par)
#endif
      for (int b = 0; b < n_blocks; ++b) {
        int i0 = b * kLossBlock;
        int i1 = std::min(n, i0 + kLossBlock);
        double bll = 0.0;
        for (int i = i0; i < i1; ++i) {
          double bz = std::clamp(beta * z[i], -35.0, 35.0);
          double log1p_exp = (bz > 0.0) ? (bz + std::log1p(std::exp(-bz))) : std::log1p(std::exp(bz));
          bll += log1p_exp - (y_bin[i] ? bz : 0.0);
        }
        blk_ll[b] = bll;
      }
      for (int b = 0; b < n_blocks; ++b) ll += blk_ll[b];
    } else {
      for (int i = 0; i < n; ++i) {
        double bz = std::clamp(beta * z[i], -35.0, 35.0);
        double log1p_exp = (bz > 0.0) ? (bz + std::log1p(std::exp(-bz))) : std::log1p(std::exp(bz));
        ll += log1p_exp - (y_bin[i] ? bz : 0.0);
      }
    }
    return ll * inv_n;
  }

  // Multiclass branch: eta is column-major (n x C)
  const int C = std::max(2, out_dim);
  std::vector<int> N_c(C, 0);
  std::vector<int> y_cls(n, 0);
  if (use_blocked) {
    std::vector<int> blk_nc(static_cast<size_t>(n_blocks) * C, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (par)
#endif
    for (int b = 0; b < n_blocks; ++b) {
      int i0 = b * kLossBlock;
      int i1 = std::min(n, i0 + kLossBlock);
      int* b_cnt = &blk_nc[static_cast<size_t>(b) * C];
      for (int i = i0; i < i1; ++i) {
        int cls = std::clamp(static_cast<int>(std::llround(y[i])), 0, C - 1);
        y_cls[i] = cls;
        b_cnt[cls]++;
      }
    }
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
      return compute_task_loss_from_eta(TaskType::Multiclass, n, C, eta, y);
    }
  }

  std::vector<double> S(static_cast<size_t>(C) * C, 0.0);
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

  std::vector<double> Z(static_cast<size_t>(n) * C, 0.0);
  double sum_sz = 0.0;
  if (use_blocked) {
    std::vector<double> blk_sz(n_blocks, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (par)
#endif
    for (int b = 0; b < n_blocks; ++b) {
      int i0 = b * kLossBlock;
      int i1 = std::min(n, i0 + kLossBlock);
      std::vector<double> row_tmp(C);
      double bsz = 0.0;
      for (int i = i0; i < i1; ++i) {
        double row_max = -std::numeric_limits<double>::infinity();
        for (int c = 0; c < C; ++c) {
          double raw = eta[static_cast<size_t>(c) * n + i];
          double val = std::isfinite(raw) ? std::clamp(raw, -35.0, 35.0) : 0.0;
          row_tmp[c] = val;
          if (val > row_max) row_max = val;
        }
        const double* s_row = &S[static_cast<size_t>(y_cls[i]) * C];
        double* z_row = &Z[static_cast<size_t>(i) * C];
        for (int c = 0; c < C; ++c) {
          double zc = row_tmp[c] - row_max;
          z_row[c] = zc;
          bsz += s_row[c] * zc;
        }
      }
      blk_sz[b] = bsz;
    }
    for (int b = 0; b < n_blocks; ++b) sum_sz += blk_sz[b];
  } else {
    std::vector<double> row_tmp(C);
    for (int i = 0; i < n; ++i) {
      double row_max = -std::numeric_limits<double>::infinity();
      for (int c = 0; c < C; ++c) {
        double raw = eta[static_cast<size_t>(c) * n + i];
        double val = std::isfinite(raw) ? std::clamp(raw, -35.0, 35.0) : 0.0;
        row_tmp[c] = val;
        if (val > row_max) row_max = val;
      }
      const double* s_row = &S[static_cast<size_t>(y_cls[i]) * C];
      double* z_row = &Z[static_cast<size_t>(i) * C];
      for (int c = 0; c < C; ++c) {
        double zc = row_tmp[c] - row_max;
        z_row[c] = zc;
        sum_sz += s_row[c] * zc;
      }
    }
  }

  double beta = 1.0;
  double lo = 0.1;
  double hi = 100.0;
  std::vector<double> blk_g, blk_h;
  if (use_blocked) {
    blk_g.assign(n_blocks, 0.0);
    blk_h.assign(n_blocks, 0.0);
  }
  for (int iter = 0; iter < 15; ++iter) {
    double g = -sum_sz;
    double h = 0.0;
    if (use_blocked) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (par)
#endif
      for (int b = 0; b < n_blocks; ++b) {
        int i0 = b * kLossBlock;
        int i1 = std::min(n, i0 + kLossBlock);
        double bg = 0.0, bh = 0.0;
        for (int i = i0; i < i1; ++i) {
          const double* z_row = &Z[static_cast<size_t>(i) * C];
          double sum_e = 0.0;
          double ez_acc = 0.0;
          double ez2_acc = 0.0;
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
          bg += ez;
          bh += std::max(0.0, ez2 - ez * ez);
        }
        blk_g[b] = bg;
        blk_h[b] = bh;
      }
      for (int b = 0; b < n_blocks; ++b) {
        g += blk_g[b];
        h += blk_h[b];
      }
    } else {
      for (int i = 0; i < n; ++i) {
        const double* z_row = &Z[static_cast<size_t>(i) * C];
        double sum_e = 0.0;
        double ez_acc = 0.0;
        double ez2_acc = 0.0;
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
        g += ez;
        h += std::max(0.0, ez2 - ez * ez);
      }
    }
    if (detail::newton_bisect_beta_step(g, h, inv_n, beta, lo, hi)) {
      break;
    }
  }

  if (out_beta) *out_beta = beta;

  double ll = 0.0;
  if (use_blocked) {
    std::vector<double> blk_ll(n_blocks, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (par)
#endif
    for (int b = 0; b < n_blocks; ++b) {
      int i0 = b * kLossBlock;
      int i1 = std::min(n, i0 + kLossBlock);
      double bll = 0.0;
      for (int i = i0; i < i1; ++i) {
        const double* z_row = &Z[static_cast<size_t>(i) * C];
        double sum_e = 0.0;
        for (int c = 0; c < C; ++c) {
          sum_e += std::exp(std::max(-60.0, beta * z_row[c]));
        }
        double true_bz = beta * z_row[y_cls[i]];
        double log_p = std::clamp(true_bz - std::log(std::max(1e-30, sum_e)), -34.54, 0.0);
        bll -= log_p;
      }
      blk_ll[b] = bll;
    }
    for (int b = 0; b < n_blocks; ++b) ll += blk_ll[b];
  } else {
    for (int i = 0; i < n; ++i) {
      const double* z_row = &Z[static_cast<size_t>(i) * C];
      double sum_e = 0.0;
      for (int c = 0; c < C; ++c) {
        sum_e += std::exp(std::max(-60.0, beta * z_row[c]));
      }
      double true_bz = beta * z_row[y_cls[i]];
      double log_p = std::clamp(true_bz - std::log(std::max(1e-30, sum_e)), -34.54, 0.0);
      ll -= log_p;
    }
  }
  return ll * inv_n;
}

inline double compute_eval_metric(TaskType task, int n, int out_dim,
                                  const double* eta_raw, const double* y_raw,
                                  bool use_ts = false) {
  if (task == TaskType::Regression) {
    return compute_rmse(n, y_raw, eta_raw);
  }
  if (use_ts) {
    return compute_ts_refinement(task, n, out_dim, eta_raw, y_raw);
  }
  return compute_task_loss_from_eta(task, n, out_dim, eta_raw, y_raw);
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

} // namespace math
} // namespace tabweave

#endif // TABWEAVE_MATH_PRIMITIVES_HPP

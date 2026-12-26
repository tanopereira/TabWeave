#ifndef TABWEAVE_MODULATED_TRUNK_HPP
#define TABWEAVE_MODULATED_TRUNK_HPP

#include "math_primitives.hpp"
#include "quantized_grid.hpp"
#include "spectral_anchor.hpp"
#ifdef TABWEAVE_USE_METAL
#include "metal_backend.hpp"
#endif
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tabweave {

namespace trunk_detail {

inline int apple_p_core_count() noexcept {
  static const int cached = []() -> int {
#if defined(__APPLE__)
    int p_cores = 0;
    size_t sz = sizeof(p_cores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &p_cores, &sz, nullptr, 0) == 0 && p_cores > 0) {
      return p_cores;
    }
    int phys = 0;
    sz = sizeof(phys);
    if (sysctlbyname("hw.physicalcpu", &phys, &sz, nullptr, 0) == 0 && phys > 0) {
      return phys;
    }
#endif
    return 0;
  }();
  return cached;
}

inline int trunk_omp_threads() noexcept {
  if (math::is_omp_disabled()) return 1;
#ifdef _OPENMP
  int nt = std::max(1, omp_get_max_threads());
  int pc = apple_p_core_count();
  return (pc > 0) ? std::min(nt, pc) : nt;
#else
  return 1;
#endif
}

inline int metal_conc_folds_env() noexcept {
  const char* v = std::getenv("TABWEAVE_METAL_CONC_FOLDS");
  if (!v || !*v) return 2;
  int n = std::atoi(v);
  return std::clamp(n, 1, 2);
}

inline bool overlap_env_enabled() noexcept {
  const char* v = std::getenv("TABWEAVE_NO_OVERLAP");
  if (!v || !*v) return true;
  if (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return false;
  return true;
}

// Per-thread log capture so background std::threads never interleave output or call Rprintf off main thread.
struct ScopedThreadLogCapture {
  static inline thread_local std::vector<std::string>* tl_buf = nullptr;
  static std::mutex& fallback_mu() {
    static std::mutex m;
    return m;
  }
  static std::vector<std::string>*& fallback_buf() {
    static std::vector<std::string>* ptr = nullptr;
    return ptr;
  }

  std::vector<std::string>* prev_tl = nullptr;
  std::vector<std::string>* prev_fb = nullptr;
  bool owns_fb = false;

  static void sink(const char* s) {
    if (!s) return;
    if (tl_buf) {
      tl_buf->emplace_back(s);
      return;
    }
    std::lock_guard<std::mutex> lk(fallback_mu());
    if (fallback_buf()) fallback_buf()->emplace_back(s);
  }

  explicit ScopedThreadLogCapture(std::vector<std::string>& out_buf, bool set_fallback = false)
      : prev_tl(tl_buf), owns_fb(set_fallback) {
    tl_buf = &out_buf;
    if (owns_fb) {
      std::lock_guard<std::mutex> lk(fallback_mu());
      prev_fb = fallback_buf();
      fallback_buf() = &out_buf;
    }
  }
  ~ScopedThreadLogCapture() {
    tl_buf = prev_tl;
    if (owns_fb) {
      std::lock_guard<std::mutex> lk(fallback_mu());
      fallback_buf() = prev_fb;
    }
  }

  static void flush_to(const std::vector<std::string>& lines, math::LogFn fn) {
    for (const auto& s : lines) {
      if (fn) {
        fn(s.c_str());
      } else {
        std::fputs(s.c_str(), stdout);
        std::fflush(stdout);
      }
    }
  }

  ScopedThreadLogCapture(const ScopedThreadLogCapture&) = delete;
  ScopedThreadLogCapture& operator=(const ScopedThreadLogCapture&) = delete;
};

struct ScopedSingleThreadBlas {
#if defined(TABWEAVE_HAS_ACCELERATE_THREAD_API)
  bool changed = false;
  enum BLAS_THREADING prev = BLAS_THREADING_MULTI_THREADED;
  ScopedSingleThreadBlas() noexcept {
    if (__builtin_available(macOS 15.0, *)) {
      prev = BLASGetThreading();
      if (prev != BLAS_THREADING_SINGLE_THREADED) {
        BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        changed = true;
      }
    }
  }
  ~ScopedSingleThreadBlas() noexcept {
    if (changed) {
      if (__builtin_available(macOS 15.0, *)) {
        BLASSetThreading(prev);
      }
    }
  }
#else
  ScopedSingleThreadBlas() noexcept = default;
  ~ScopedSingleThreadBlas() noexcept = default;
#endif
  ScopedSingleThreadBlas(const ScopedSingleThreadBlas&) = delete;
  ScopedSingleThreadBlas& operator=(const ScopedSingleThreadBlas&) = delete;
};

// Branchless IEEE-754 + 5th-degree minimax polynomial expf (rel err < 2e-7, NaN-safe)
static inline float fast_expf_branchless(float x) noexcept {
  const bool valid = (x >= -87.3f);
  const float xc = valid ? ((x < 88.0f) ? x : 88.0f) : -87.3f;
  const float z = xc * 1.4426950408889634f;
  const float k = std::rint(z);
  const float f = (xc - k * 0.693145751953125f) - k * 1.428606765330187e-6f;
  const float p = 1.0f + f * (1.0f + f * (0.5000009f + f * (0.1666680f + f * (0.0416520f + f * 0.0083298f))));
  const int32_t ki = static_cast<int32_t>(k) + 127;
  const uint32_t bits = static_cast<uint32_t>(ki) << 23;
  float scale;
  std::memcpy(&scale, &bits, sizeof(float));
  return valid ? (p * scale) : 0.0f;
}

static inline float fast_sigmoid_clamped20(float z) noexcept {
  const float neg_z = -std::clamp(z, -20.0f, 20.0f);
  return 1.0f / (1.0f + fast_expf_branchless(neg_z));
}

#if defined(__aarch64__)
static inline float32x4_t vfast_exp_clamped20_f32(float32x4_t x) noexcept {
  const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
  const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
  const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
  const float32x4_t c1 = vdupq_n_f32(1.0f);
  const float32x4_t c2 = vdupq_n_f32(0.5000009f);
  const float32x4_t c3 = vdupq_n_f32(0.1666680f);
  const float32x4_t c4 = vdupq_n_f32(0.0416520f);
  const float32x4_t c5 = vdupq_n_f32(0.0083298f);

  float32x4_t k = vrndnq_f32(vmulq_f32(x, inv_ln2));
  float32x4_t f = vfmsq_f32(vfmsq_f32(x, k, ln2_hi), k, ln2_lo);
  float32x4_t p = vfmaq_f32(c4, f, c5);
  p = vfmaq_f32(c3, f, p);
  p = vfmaq_f32(c2, f, p);
  p = vfmaq_f32(c1, f, p);
  p = vfmaq_f32(c1, f, p);

  int32x4_t ki = vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127));
  float32x4_t scale = vreinterpretq_f32_s32(vshlq_n_s32(ki, 23));
  return vmulq_f32(p, scale);
}

static inline float32x4_t vfast_sigmoid_clamped20_f32(float32x4_t z) noexcept {
  const float32x4_t vlo = vdupq_n_f32(-20.0f);
  const float32x4_t vhi = vdupq_n_f32(20.0f);
  const float32x4_t vone = vdupq_n_f32(1.0f);
  float32x4_t neg_z = vnegq_f32(vmaxq_f32(vlo, vminq_f32(vhi, z)));
  float32x4_t e = vfast_exp_clamped20_f32(neg_z);
  return vdivq_f32(vone, vaddq_f32(vone, e));
}
#endif

// Shared stateless 32-bit lowbias32 dropout hash (bit-for-bit identical between CPU NEON and Metal GPU)
static inline uint32_t lowbias32_base(uint64_t batch_salt, uint64_t layer_tag) noexcept {
  return static_cast<uint32_t>(batch_salt ^ (batch_salt >> 32)) ^
         (static_cast<uint32_t>(layer_tag) * 0x85ebca6bu);
}

static inline uint32_t lowbias32_hash(uint32_t x) noexcept {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

static inline bool lowbias32_keep(uint32_t row_seed, uint32_t coord_mix, uint32_t thresh_u24) noexcept {
  return (lowbias32_hash(row_seed ^ coord_mix) >> 8) >= thresh_u24;
}

#if defined(__aarch64__)
static inline uint32x4_t vlowbias32_keep_mask(uint32x4_t vrs, uint32x4_t vcm, uint32x4_t vth24) noexcept {
  const uint32x4_t vc1 = vdupq_n_u32(0x7feb352du);
  const uint32x4_t vc2 = vdupq_n_u32(0x846ca68bu);
  uint32x4_t x = veorq_u32(vrs, vcm);
  x = veorq_u32(x, vshrq_n_u32(x, 16));
  x = vmulq_u32(x, vc1);
  x = veorq_u32(x, vshrq_n_u32(x, 15));
  x = vmulq_u32(x, vc2);
  x = veorq_u32(x, vshrq_n_u32(x, 16));
  return vcgeq_u32(vshrq_n_u32(x, 8), vth24);
}
#endif

// Compute out[i] = b_out_k + sum_{c=0..H-1} h_data[c * h_ld + i] * (w_k[c] * inv_sqrt_H) for out_dim == 1
static inline void head_fwd_dim1(const float* __restrict__ h_data, int h_ld,
                                 const float* __restrict__ w_k, float bk,
                                 float inv_sqrt_H, int B, int H,
                                 float* __restrict__ out) noexcept {
  for (int i = 0; i < B; ++i) out[i] = bk;
  int c = 0;
#if defined(__aarch64__)
  for (; c + 3 < H; c += 4) {
    const float32x4_t vw0 = vdupq_n_f32(w_k[c] * inv_sqrt_H);
    const float32x4_t vw1 = vdupq_n_f32(w_k[c + 1] * inv_sqrt_H);
    const float32x4_t vw2 = vdupq_n_f32(w_k[c + 2] * inv_sqrt_H);
    const float32x4_t vw3 = vdupq_n_f32(w_k[c + 3] * inv_sqrt_H);
    const float* __restrict__ h0 = h_data + static_cast<size_t>(c) * static_cast<size_t>(h_ld);
    const float* __restrict__ h1 = h0 + h_ld;
    const float* __restrict__ h2 = h1 + h_ld;
    const float* __restrict__ h3 = h2 + h_ld;
    int i = 0;
    for (; i + 7 < B; i += 8) {
      float32x4_t a0 = vld1q_f32(out + i);
      float32x4_t a1 = vld1q_f32(out + i + 4);
      a0 = vfmaq_f32(a0, vld1q_f32(h0 + i), vw0);
      a1 = vfmaq_f32(a1, vld1q_f32(h0 + i + 4), vw0);
      a0 = vfmaq_f32(a0, vld1q_f32(h1 + i), vw1);
      a1 = vfmaq_f32(a1, vld1q_f32(h1 + i + 4), vw1);
      a0 = vfmaq_f32(a0, vld1q_f32(h2 + i), vw2);
      a1 = vfmaq_f32(a1, vld1q_f32(h2 + i + 4), vw2);
      a0 = vfmaq_f32(a0, vld1q_f32(h3 + i), vw3);
      a1 = vfmaq_f32(a1, vld1q_f32(h3 + i + 4), vw3);
      vst1q_f32(out + i, a0);
      vst1q_f32(out + i + 4, a1);
    }
    const float s0 = w_k[c] * inv_sqrt_H;
    const float s1 = w_k[c + 1] * inv_sqrt_H;
    const float s2 = w_k[c + 2] * inv_sqrt_H;
    const float s3 = w_k[c + 3] * inv_sqrt_H;
    for (; i < B; ++i) {
      out[i] += h0[i] * s0 + h1[i] * s1 + h2[i] * s2 + h3[i] * s3;
    }
  }
  for (; c < H; ++c) {
    const float sc = w_k[c] * inv_sqrt_H;
    const float32x4_t vwc = vdupq_n_f32(sc);
    const float* __restrict__ hc = h_data + static_cast<size_t>(c) * static_cast<size_t>(h_ld);
    int i = 0;
    for (; i + 3 < B; i += 4) {
      vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), vld1q_f32(hc + i), vwc));
    }
    for (; i < B; ++i) out[i] += hc[i] * sc;
  }
#else
  for (; c + 3 < H; c += 4) {
    const float s0 = w_k[c] * inv_sqrt_H;
    const float s1 = w_k[c + 1] * inv_sqrt_H;
    const float s2 = w_k[c + 2] * inv_sqrt_H;
    const float s3 = w_k[c + 3] * inv_sqrt_H;
    const float* __restrict__ h0 = h_data + static_cast<size_t>(c) * static_cast<size_t>(h_ld);
    const float* __restrict__ h1 = h0 + h_ld;
    const float* __restrict__ h2 = h1 + h_ld;
    const float* __restrict__ h3 = h2 + h_ld;
    for (int i = 0; i < B; ++i) {
      out[i] += h0[i] * s0 + h1[i] * s1 + h2[i] * s2 + h3[i] * s3;
    }
  }
  for (; c < H; ++c) {
    const float sc = w_k[c] * inv_sqrt_H;
    const float* __restrict__ hc = h_data + static_cast<size_t>(c) * static_cast<size_t>(h_ld);
    for (int i = 0; i < B; ++i) out[i] += hc[i] * sc;
  }
#endif
}

// Register-fused Periodic forward for a single feature u:
// CS_buf is ColMajor (B x 2*k_freq, ld = B), W_u is ColMajor (2*k_freq x d_proj),
// writes SiLU(CS @ W_u + bias) into out_base (d_proj cols, ld = out_ld) and optionally sigmoid into sig_base (ld = sig_ld).
static inline void periodic_feature_fwd(const float* __restrict__ xp, int B, int k_freq, int d_proj,
                                        const float* __restrict__ om_row, int om_stride,
                                        const float* __restrict__ W_u,
                                        const float* __restrict__ bias_row, int bias_stride,
                                        float* __restrict__ th_buf, float* __restrict__ CS_buf,
                                        float* __restrict__ per_pre_buf,
                                        float* __restrict__ out_base, int out_ld,
                                        float* __restrict__ sig_base = nullptr, int sig_ld = 0) noexcept {
  constexpr float kTwoPi = static_cast<float>(2.0 * math::kPi);
  for (int f = 0; f < k_freq; ++f) {
    const float w = kTwoPi * om_row[static_cast<size_t>(f) * static_cast<size_t>(om_stride)];
    float* __restrict__ th_f = th_buf + static_cast<size_t>(f) * static_cast<size_t>(B);
    for (int bi = 0; bi < B; ++bi) th_f[bi] = w * xp[bi];
  }
  const int n_th = B * k_freq;
  math::vsincos_f32(n_th, th_buf, CS_buf + static_cast<size_t>(n_th), CS_buf);

  const int two_kf = 2 * k_freq;
  auto apply_silu_col = [&](float* __restrict__ dst, float* __restrict__ sig_dst) noexcept {
    int bi = 0;
#if defined(__aarch64__)
    for (; bi + 3 < B; bi += 4) {
      float32x4_t zv = vld1q_f32(dst + bi);
      float32x4_t sv = vfast_sigmoid_clamped20_f32(zv);
      if (sig_dst) vst1q_f32(sig_dst + bi, sv);
      vst1q_f32(dst + bi, vmulq_f32(zv, sv));
    }
#endif
    for (; bi < B; ++bi) {
      float z = dst[bi];
      float sig = fast_sigmoid_clamped20(z);
      if (sig_dst) sig_dst[bi] = sig;
      dst[bi] = z * sig;
    }
  };

  if (d_proj == 4) {
    float* __restrict__ o0 = out_base;
    float* __restrict__ o1 = out_base + static_cast<size_t>(out_ld);
    float* __restrict__ o2 = out_base + static_cast<size_t>(2) * static_cast<size_t>(out_ld);
    float* __restrict__ o3 = out_base + static_cast<size_t>(3) * static_cast<size_t>(out_ld);
    const float b0 = bias_row[0];
    const float b1 = bias_row[static_cast<size_t>(bias_stride)];
    const float b2 = bias_row[static_cast<size_t>(2) * static_cast<size_t>(bias_stride)];
    const float b3 = bias_row[static_cast<size_t>(3) * static_cast<size_t>(bias_stride)];
    for (int bi = 0; bi < B; ++bi) { o0[bi] = b0; o1[bi] = b1; o2[bi] = b2; o3[bi] = b3; }
    const float* __restrict__ w0_col = W_u;
    const float* __restrict__ w1_col = W_u + two_kf;
    const float* __restrict__ w2_col = W_u + 2 * two_kf;
    const float* __restrict__ w3_col = W_u + 3 * two_kf;
    for (int r = 0; r < two_kf; ++r) {
      const float w0 = w0_col[r], w1 = w1_col[r], w2 = w2_col[r], w3 = w3_col[r];
      const float* __restrict__ cs_col = CS_buf + static_cast<size_t>(r) * static_cast<size_t>(B);
      int bi = 0;
#if defined(__aarch64__)
      const float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1);
      const float32x4_t vw2 = vdupq_n_f32(w2), vw3 = vdupq_n_f32(w3);
      for (; bi + 3 < B; bi += 4) {
        float32x4_t z = vld1q_f32(cs_col + bi);
        vst1q_f32(o0 + bi, vfmaq_f32(vld1q_f32(o0 + bi), z, vw0));
        vst1q_f32(o1 + bi, vfmaq_f32(vld1q_f32(o1 + bi), z, vw1));
        vst1q_f32(o2 + bi, vfmaq_f32(vld1q_f32(o2 + bi), z, vw2));
        vst1q_f32(o3 + bi, vfmaq_f32(vld1q_f32(o3 + bi), z, vw3));
      }
#endif
      for (; bi < B; ++bi) {
        const float z = cs_col[bi];
        o0[bi] += w0 * z; o1[bi] += w1 * z; o2[bi] += w2 * z; o3[bi] += w3 * z;
      }
    }
    apply_silu_col(o0, sig_base ? sig_base : nullptr);
    apply_silu_col(o1, sig_base ? (sig_base + static_cast<size_t>(sig_ld)) : nullptr);
    apply_silu_col(o2, sig_base ? (sig_base + static_cast<size_t>(2) * static_cast<size_t>(sig_ld)) : nullptr);
    apply_silu_col(o3, sig_base ? (sig_base + static_cast<size_t>(3) * static_cast<size_t>(sig_ld)) : nullptr);
  } else if (d_proj == 2) {
    float* __restrict__ o0 = out_base;
    float* __restrict__ o1 = out_base + static_cast<size_t>(out_ld);
    const float b0 = bias_row[0];
    const float b1 = bias_row[static_cast<size_t>(bias_stride)];
    for (int bi = 0; bi < B; ++bi) { o0[bi] = b0; o1[bi] = b1; }
    const float* __restrict__ w0_col = W_u;
    const float* __restrict__ w1_col = W_u + two_kf;
    for (int r = 0; r < two_kf; ++r) {
      const float w0 = w0_col[r], w1 = w1_col[r];
      const float* __restrict__ cs_col = CS_buf + static_cast<size_t>(r) * static_cast<size_t>(B);
      int bi = 0;
#if defined(__aarch64__)
      const float32x4_t vw0 = vdupq_n_f32(w0), vw1 = vdupq_n_f32(w1);
      for (; bi + 3 < B; bi += 4) {
        float32x4_t z = vld1q_f32(cs_col + bi);
        vst1q_f32(o0 + bi, vfmaq_f32(vld1q_f32(o0 + bi), z, vw0));
        vst1q_f32(o1 + bi, vfmaq_f32(vld1q_f32(o1 + bi), z, vw1));
      }
#endif
      for (; bi < B; ++bi) {
        const float z = cs_col[bi];
        o0[bi] += w0 * z; o1[bi] += w1 * z;
      }
    }
    apply_silu_col(o0, sig_base ? sig_base : nullptr);
    apply_silu_col(o1, sig_base ? (sig_base + static_cast<size_t>(sig_ld)) : nullptr);
  } else {
    math::gemm_f32_raw(false, false, B, d_proj, two_kf,
                       CS_buf, B, W_u, two_kf,
                       per_pre_buf, B, 1.0f, 0.0f);
    for (int c = 0; c < d_proj; ++c) {
      const float bv = bias_row[static_cast<size_t>(c) * static_cast<size_t>(bias_stride)];
      const float* __restrict__ pre_c = per_pre_buf + static_cast<size_t>(c) * static_cast<size_t>(B);
      float* __restrict__ out_c = out_base + static_cast<size_t>(c) * static_cast<size_t>(out_ld);
      float* __restrict__ sig_c = sig_base ? (sig_base + static_cast<size_t>(c) * static_cast<size_t>(sig_ld)) : nullptr;
      for (int bi = 0; bi < B; ++bi) out_c[bi] = pre_c[bi] + bv;
      apply_silu_col(out_c, sig_c);
    }
  }
}

// L1-tiled fused inference activation + RMSNorm + R-adapter (in-place H1/H2 write + out_norm_r write)
// When prev_skip != nullptr: adds 0.5f * prev_skip to silu(A + B) and writes H_cur to dst_h.
// When prev_skip == nullptr: writes silu(A + B) in-place into dst_h (which may alias A_in).
static inline void eval_fused_silu_skip_rmsnorm_r(
    const float* __restrict__ a_in, int a_ld,
    const float* __restrict__ prev_skip, int prev_ld,
    const float* __restrict__ bias_k,
    const float* __restrict__ r_k,
    float* __restrict__ dst_h, int h_ld,
    float* __restrict__ dst_nr, int nr_ld,
    int B, int H, float inv_H_f,
    const float* __restrict__ alpha_h = nullptr,
    const float* __restrict__ g_in = nullptr, int g_ld = 0,
    const float* __restrict__ bias_g_k = nullptr,
    const float* __restrict__ glu_beta_h = nullptr) noexcept {
  constexpr int kTile = 64;
  alignas(64) float ms[kTile];
  alignas(64) float inv_r[kTile];
  const bool use_glu = (g_in != nullptr && bias_g_k != nullptr && glu_beta_h != nullptr);
  for (int b0 = 0; b0 < B; b0 += kTile) {
    const int bt = std::min(kTile, B - b0);
    std::memset(ms, 0, static_cast<size_t>(bt) * sizeof(float));
    if (prev_skip == nullptr) {
      for (int c = 0; c < H; ++c) {
        const float bk = bias_k[c];
        const float al = alpha_h ? alpha_h[c] : 1.0f;
        const float* __restrict__ ac = a_in + static_cast<size_t>(c) * static_cast<size_t>(a_ld) + b0;
        float* __restrict__ hc = dst_h + static_cast<size_t>(c) * static_cast<size_t>(h_ld) + b0;
        int t = 0;
#if defined(__aarch64__)
        const float32x4_t vbk = vdupq_n_f32(bk);
        if (alpha_h) {
          const float32x4_t val = vdupq_n_f32(al);
          const float32x4_t vone = vdupq_n_f32(1.0f);
          for (; t + 3 < bt; t += 4) {
            float32x4_t zv = vaddq_f32(vld1q_f32(ac + t), vbk);
            float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
            float32x4_t hv = vfmaq_f32(zv, val, vmulq_f32(zv, vsubq_f32(sg, vone)));
            vst1q_f32(hc + t, hv);
            vst1q_f32(ms + t, vfmaq_f32(vld1q_f32(ms + t), hv, hv));
          }
        } else {
          for (; t + 3 < bt; t += 4) {
            float32x4_t zv = vaddq_f32(vld1q_f32(ac + t), vbk);
            float32x4_t hv = vmulq_f32(zv, vfast_sigmoid_clamped20_f32(zv));
            vst1q_f32(hc + t, hv);
            vst1q_f32(ms + t, vfmaq_f32(vld1q_f32(ms + t), hv, hv));
          }
        }
#endif
        for (; t < bt; ++t) {
          float z = ac[t] + bk;
          float sg = fast_sigmoid_clamped20(z);
          float h = alpha_h ? (z + al * z * (sg - 1.0f)) : (z * sg);
          hc[t] = h;
          ms[t] += h * h;
        }
      }
    } else {
      for (int c = 0; c < H; ++c) {
        const float bk = bias_k[c];
        const float al = alpha_h ? alpha_h[c] : 1.0f;
        const float bgk = use_glu ? bias_g_k[c] : 0.0f;
        const float mu = use_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta_h[c], -10.0f, 10.0f)))) : 0.0f;
        const float om_mu = 1.0f - mu;
        const float* __restrict__ ac = a_in + static_cast<size_t>(c) * static_cast<size_t>(a_ld) + b0;
        const float* __restrict__ gcol = use_glu ? (g_in + static_cast<size_t>(c) * static_cast<size_t>(g_ld) + b0) : nullptr;
        const float* __restrict__ pc = prev_skip + static_cast<size_t>(c) * static_cast<size_t>(prev_ld) + b0;
        float* __restrict__ hc = dst_h + static_cast<size_t>(c) * static_cast<size_t>(h_ld) + b0;
        int t = 0;
#if defined(__aarch64__)
        const float32x4_t vbk = vdupq_n_f32(bk);
        const float32x4_t vhalf = vdupq_n_f32(0.5f);
        if (use_glu) {
          const float32x4_t val = vdupq_n_f32(al);
          const float32x4_t vone = vdupq_n_f32(1.0f);
          const float32x4_t vbgk = vdupq_n_f32(bgk);
          const float32x4_t vmu = vdupq_n_f32(mu);
          const float32x4_t vom_mu = vdupq_n_f32(om_mu);
          for (; t + 3 < bt; t += 4) {
            float32x4_t zv = vaddq_f32(vld1q_f32(ac + t), vbk);
            float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
            float32x4_t av = alpha_h ? vfmaq_f32(zv, val, vmulq_f32(zv, vsubq_f32(sg, vone))) : vmulq_f32(zv, sg);
            float32x4_t gv = vaddq_f32(vld1q_f32(gcol + t), vbgk);
            float32x4_t sgg = vfast_sigmoid_clamped20_f32(gv);
            float32x4_t sv = vfmaq_f32(vmulq_f32(vom_mu, av), vmu, vmulq_f32(vmulq_f32(gv, sgg), zv));
            float32x4_t hv = vfmaq_f32(sv, vld1q_f32(pc + t), vhalf);
            vst1q_f32(hc + t, hv);
            vst1q_f32(ms + t, vfmaq_f32(vld1q_f32(ms + t), hv, hv));
          }
        } else if (alpha_h) {
          const float32x4_t val = vdupq_n_f32(al);
          const float32x4_t vone = vdupq_n_f32(1.0f);
          for (; t + 3 < bt; t += 4) {
            float32x4_t zv = vaddq_f32(vld1q_f32(ac + t), vbk);
            float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
            float32x4_t sv = vfmaq_f32(zv, val, vmulq_f32(zv, vsubq_f32(sg, vone)));
            float32x4_t hv = vfmaq_f32(sv, vld1q_f32(pc + t), vhalf);
            vst1q_f32(hc + t, hv);
            vst1q_f32(ms + t, vfmaq_f32(vld1q_f32(ms + t), hv, hv));
          }
        } else {
          for (; t + 3 < bt; t += 4) {
            float32x4_t zv = vaddq_f32(vld1q_f32(ac + t), vbk);
            float32x4_t sv = vmulq_f32(zv, vfast_sigmoid_clamped20_f32(zv));
            float32x4_t hv = vfmaq_f32(sv, vld1q_f32(pc + t), vhalf);
            vst1q_f32(hc + t, hv);
            vst1q_f32(ms + t, vfmaq_f32(vld1q_f32(ms + t), hv, hv));
          }
        }
#endif
        for (; t < bt; ++t) {
          float z = ac[t] + bk;
          float sg = fast_sigmoid_clamped20(z);
          float s = alpha_h ? (z + al * z * (sg - 1.0f)) : (z * sg);
          if (use_glu) {
            float g = gcol[t] + bgk;
            float sgg = fast_sigmoid_clamped20(g);
            s = om_mu * s + mu * ((g * sgg) * z);
          }
          float h = s + 0.5f * pc[t];
          hc[t] = h;
          ms[t] += h * h;
        }
      }
    }
    for (int t = 0; t < bt; ++t) {
      inv_r[t] = 1.0f / std::sqrt(ms[t] * inv_H_f + 1e-5f);
    }
    for (int c = 0; c < H; ++c) {
      const float rv = r_k[c];
      const float* __restrict__ hc = dst_h + static_cast<size_t>(c) * static_cast<size_t>(h_ld) + b0;
      float* __restrict__ nc = dst_nr + static_cast<size_t>(c) * static_cast<size_t>(nr_ld) + b0;
      int t = 0;
#if defined(__aarch64__)
      const float32x4_t vrv = vdupq_n_f32(rv);
      for (; t + 3 < bt; t += 4) {
        float32x4_t hv = vld1q_f32(hc + t);
        float32x4_t ir = vld1q_f32(inv_r + t);
        vst1q_f32(nc + t, vmulq_f32(vmulq_f32(hv, ir), vrv));
      }
#endif
      for (; t < bt; ++t) {
        nc[t] = hc[t] * inv_r[t] * rv;
      }
    }
  }
}

// Fused last-layer inference: dst = silu_or_swiglu(A + B, G + B_g) * (1 + Gamma) + Beta + 0.5 * prev_skip
static inline void eval_fused_last_silu_film_skip(
    float* __restrict__ a_inout, int a_ld,
    const float* __restrict__ prev_skip, int prev_ld,
    const float* __restrict__ bias_k,
    const float* __restrict__ gamma_b, int g_ld,
    const float* __restrict__ beta_b, int b_ld,
    int B, int H,
    const float* __restrict__ alpha_h = nullptr,
    const float* __restrict__ g_in = nullptr, int gin_ld = 0,
    const float* __restrict__ bias_g_k = nullptr,
    const float* __restrict__ glu_beta_h = nullptr) noexcept {
  const bool use_glu = (g_in != nullptr && bias_g_k != nullptr && glu_beta_h != nullptr);
  if (gamma_b != nullptr) {
    for (int c = 0; c < H; ++c) {
      const float bk = bias_k[c];
      const float al = alpha_h ? alpha_h[c] : 1.0f;
      const float bgk = use_glu ? bias_g_k[c] : 0.0f;
      const float mu = use_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta_h[c], -10.0f, 10.0f)))) : 0.0f;
      const float om_mu = 1.0f - mu;
      float* __restrict__ ac = a_inout + static_cast<size_t>(c) * static_cast<size_t>(a_ld);
      const float* __restrict__ gcol = use_glu ? (g_in + static_cast<size_t>(c) * static_cast<size_t>(gin_ld)) : nullptr;
      const float* __restrict__ pc = prev_skip + static_cast<size_t>(c) * static_cast<size_t>(prev_ld);
      const float* __restrict__ gc = gamma_b + static_cast<size_t>(c) * static_cast<size_t>(g_ld);
      const float* __restrict__ bc = beta_b + static_cast<size_t>(c) * static_cast<size_t>(b_ld);
      int i = 0;
#if defined(__aarch64__)
      const float32x4_t vbk = vdupq_n_f32(bk);
      const float32x4_t vone = vdupq_n_f32(1.0f);
      const float32x4_t vhalf = vdupq_n_f32(0.5f);
      if (use_glu) {
        const float32x4_t val = vdupq_n_f32(al);
        const float32x4_t vbgk = vdupq_n_f32(bgk);
        const float32x4_t vmu = vdupq_n_f32(mu);
        const float32x4_t vom_mu = vdupq_n_f32(om_mu);
        for (; i + 3 < B; i += 4) {
          float32x4_t zv = vaddq_f32(vld1q_f32(ac + i), vbk);
          float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
          float32x4_t av = alpha_h ? vfmaq_f32(zv, val, vmulq_f32(zv, vsubq_f32(sg, vone))) : vmulq_f32(zv, sg);
          float32x4_t gv = vaddq_f32(vld1q_f32(gcol + i), vbgk);
          float32x4_t sgg = vfast_sigmoid_clamped20_f32(gv);
          float32x4_t sv = vfmaq_f32(vmulq_f32(vom_mu, av), vmu, vmulq_f32(vmulq_f32(gv, sgg), zv));
          float32x4_t hv = vfmaq_f32(vld1q_f32(bc + i), sv, vaddq_f32(vone, vld1q_f32(gc + i)));
          hv = vfmaq_f32(hv, vld1q_f32(pc + i), vhalf);
          vst1q_f32(ac + i, hv);
        }
      } else if (alpha_h) {
        const float32x4_t val = vdupq_n_f32(al);
        for (; i + 3 < B; i += 4) {
          float32x4_t zv = vaddq_f32(vld1q_f32(ac + i), vbk);
          float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
          float32x4_t sv = vfmaq_f32(zv, val, vmulq_f32(zv, vsubq_f32(sg, vone)));
          float32x4_t hv = vfmaq_f32(vld1q_f32(bc + i), sv, vaddq_f32(vone, vld1q_f32(gc + i)));
          hv = vfmaq_f32(hv, vld1q_f32(pc + i), vhalf);
          vst1q_f32(ac + i, hv);
        }
      } else {
        for (; i + 3 < B; i += 4) {
          float32x4_t zv = vaddq_f32(vld1q_f32(ac + i), vbk);
          float32x4_t sv = vmulq_f32(zv, vfast_sigmoid_clamped20_f32(zv));
          float32x4_t hv = vfmaq_f32(vld1q_f32(bc + i), sv, vaddq_f32(vone, vld1q_f32(gc + i)));
          hv = vfmaq_f32(hv, vld1q_f32(pc + i), vhalf);
          vst1q_f32(ac + i, hv);
        }
      }
#endif
      for (; i < B; ++i) {
        float z = ac[i] + bk;
        float sg = fast_sigmoid_clamped20(z);
        float s = alpha_h ? (z + al * z * (sg - 1.0f)) : (z * sg);
        if (use_glu) {
          float g = gcol[i] + bgk;
          float sgg = fast_sigmoid_clamped20(g);
          s = om_mu * s + mu * ((g * sgg) * z);
        }
        ac[i] = s * (1.0f + gc[i]) + bc[i] + 0.5f * pc[i];
      }
    }
  } else {
    for (int c = 0; c < H; ++c) {
      const float bk = bias_k[c];
      const float al = alpha_h ? alpha_h[c] : 1.0f;
      const float bgk = use_glu ? bias_g_k[c] : 0.0f;
      const float mu = use_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta_h[c], -10.0f, 10.0f)))) : 0.0f;
      const float om_mu = 1.0f - mu;
      float* __restrict__ ac = a_inout + static_cast<size_t>(c) * static_cast<size_t>(a_ld);
      const float* __restrict__ gcol = use_glu ? (g_in + static_cast<size_t>(c) * static_cast<size_t>(gin_ld)) : nullptr;
      const float* __restrict__ pc = prev_skip + static_cast<size_t>(c) * static_cast<size_t>(prev_ld);
      int i = 0;
#if defined(__aarch64__)
      const float32x4_t vbk = vdupq_n_f32(bk);
      const float32x4_t vhalf = vdupq_n_f32(0.5f);
      if (use_glu) {
        const float32x4_t val = vdupq_n_f32(al);
        const float32x4_t vone = vdupq_n_f32(1.0f);
        const float32x4_t vbgk = vdupq_n_f32(bgk);
        const float32x4_t vmu = vdupq_n_f32(mu);
        const float32x4_t vom_mu = vdupq_n_f32(om_mu);
        for (; i + 3 < B; i += 4) {
          float32x4_t zv = vaddq_f32(vld1q_f32(ac + i), vbk);
          float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
          float32x4_t av = alpha_h ? vfmaq_f32(zv, val, vmulq_f32(zv, vsubq_f32(sg, vone))) : vmulq_f32(zv, sg);
          float32x4_t gv = vaddq_f32(vld1q_f32(gcol + i), vbgk);
          float32x4_t sgg = vfast_sigmoid_clamped20_f32(gv);
          float32x4_t sv = vfmaq_f32(vmulq_f32(vom_mu, av), vmu, vmulq_f32(vmulq_f32(gv, sgg), zv));
          vst1q_f32(ac + i, vfmaq_f32(sv, vld1q_f32(pc + i), vhalf));
        }
      } else if (alpha_h) {
        const float32x4_t val = vdupq_n_f32(al);
        const float32x4_t vone = vdupq_n_f32(1.0f);
        for (; i + 3 < B; i += 4) {
          float32x4_t zv = vaddq_f32(vld1q_f32(ac + i), vbk);
          float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
          float32x4_t sv = vfmaq_f32(zv, val, vmulq_f32(zv, vsubq_f32(sg, vone)));
          vst1q_f32(ac + i, vfmaq_f32(sv, vld1q_f32(pc + i), vhalf));
        }
      } else {
        for (; i + 3 < B; i += 4) {
          float32x4_t zv = vaddq_f32(vld1q_f32(ac + i), vbk);
          float32x4_t sv = vmulq_f32(zv, vfast_sigmoid_clamped20_f32(zv));
          vst1q_f32(ac + i, vfmaq_f32(sv, vld1q_f32(pc + i), vhalf));
        }
      }
#endif
      for (; i < B; ++i) {
        float z = ac[i] + bk;
        float sg = fast_sigmoid_clamped20(z);
        float s = alpha_h ? (z + al * z * (sg - 1.0f)) : (z * sg);
        if (use_glu) {
          float g = gcol[i] + bgk;
          float sgg = fast_sigmoid_clamped20(g);
          s = om_mu * s + mu * ((g * sgg) * z);
        }
        ac[i] = s + 0.5f * pc[i];
      }
    }
  }
}

// Compact reusable per-thread inference workspace (<= 3.5 MB/thread vs 96-128 MB/thread before!)
struct EvalThreadScratch {
  std::vector<float> tmp_xst_rm;
  std::vector<float> tmp_ctx_rm;
  std::vector<float> tmp_per_rm;
  std::vector<float> X_in;        // chunk_ld x d_in (ColMajor)
  std::vector<float> X_per_c;     // chunk x n_per
  std::vector<float> th_buf;      // chunk * k_freq
  std::vector<float> CS_buf;      // chunk * 2 * k_freq
  std::vector<float> per_pre_c;   // chunk * d_proj
  std::vector<float> Ctx_out;     // chunk * 2 * H (when use_film)
  std::vector<float> Gamma_c;     // chunk * H (when use_film)
  std::vector<float> buf0;        // chunk_ld * H
  std::vector<float> buf1;        // chunk_ld * H
  std::vector<float> buf2;        // chunk_ld * H
  std::vector<float> buf_g;       // chunk_ld * H (when use_glu)
  std::vector<float> eta_k;       // K * chunk * out_dim
  std::vector<double> h_sum;      // chunk * H (only if out_h_raw || q_nn_use > 0)
  std::vector<double> z_chunk;    // chunk * q_nn_use

  void ensure(int chunk, int chunk_ld, int K, int H, int d_in, int n_per, int k_freq, int d_proj,
              int out_dim, bool use_film, bool need_h, int q_nn_use, bool use_glu = false) {
    auto grow_f = [](std::vector<float>& v, size_t need) {
      if (v.size() < need) v.resize(need);
    };
    auto grow_d = [](std::vector<double>& v, size_t need) {
      if (v.size() < need) v.resize(need);
    };
    grow_f(X_in, static_cast<size_t>(chunk_ld) * static_cast<size_t>(std::max(1, d_in)));
    if (n_per > 0) {
      grow_f(X_per_c, static_cast<size_t>(chunk) * static_cast<size_t>(n_per));
      grow_f(th_buf, static_cast<size_t>(chunk) * static_cast<size_t>(std::max(1, k_freq)));
      grow_f(CS_buf, static_cast<size_t>(chunk) * static_cast<size_t>(2 * std::max(1, k_freq)));
      grow_f(per_pre_c, static_cast<size_t>(chunk) * static_cast<size_t>(std::max(1, d_proj)));
    }
    if (use_film) {
      grow_f(Ctx_out, static_cast<size_t>(chunk) * static_cast<size_t>(2 * H));
      grow_f(Gamma_c, static_cast<size_t>(chunk) * static_cast<size_t>(H));
    }
    const size_t bh = static_cast<size_t>(chunk_ld) * static_cast<size_t>(H);
    grow_f(buf0, bh);
    grow_f(buf1, bh);
    grow_f(buf2, bh);
    if (use_glu) grow_f(buf_g, bh);
    grow_f(eta_k, static_cast<size_t>(K) * static_cast<size_t>(chunk) * static_cast<size_t>(out_dim));
    if (need_h) {
      grow_d(h_sum, static_cast<size_t>(chunk) * static_cast<size_t>(H));
    }
    if (q_nn_use > 0) {
      grow_d(z_chunk, static_cast<size_t>(chunk) * static_cast<size_t>(q_nn_use));
    }
  }
};

// Deterministic 24-bit lowbias32 dropout on a single column, optionally packing 1-bit keep mask
static inline void apply_col_drop_lowbias32(float* __restrict__ col, int B,
                                            const int* __restrict__ row_ids,
                                            uint32_t drop_thresh24, float inv_keep,
                                            uint64_t batch_salt, uint32_t layer_tag, uint32_t col_id,
                                            uint8_t* __restrict__ mask_out) noexcept {
  if (drop_thresh24 == 0u) return;
  const uint32_t base_col = lowbias32_base(batch_salt, layer_tag) ^ (col_id * 0xc2b2ae35u);
  int i = 0;
#if defined(__aarch64__)
  const uint32x4_t vbase = vdupq_n_u32(base_col);
  const uint32x4_t vrowm = vdupq_n_u32(0x9e3779b1u);
  const uint32x4_t vth24 = vdupq_n_u32(drop_thresh24);
  const float32x4_t vinv = vdupq_n_f32(inv_keep);
  const uint32x4_t kBit03 = {1u, 2u, 4u, 8u};
  const uint32x4_t kBit47 = {16u, 32u, 64u, 128u};
  for (; i + 7 < B; i += 8) {
    uint32x4_t r0 = vmulq_u32(vreinterpretq_u32_s32(vld1q_s32(row_ids + i)), vrowm);
    uint32x4_t r1 = vmulq_u32(vreinterpretq_u32_s32(vld1q_s32(row_ids + i + 4)), vrowm);
    uint32x4_t m0 = vlowbias32_keep_mask(r0, vbase, vth24);
    uint32x4_t m1 = vlowbias32_keep_mask(r1, vbase, vth24);
    float32x4_t v0 = vmulq_f32(vld1q_f32(col + i), vinv);
    float32x4_t v1 = vmulq_f32(vld1q_f32(col + i + 4), vinv);
    vst1q_f32(col + i, vreinterpretq_f32_u32(vandq_u32(m0, vreinterpretq_u32_f32(v0))));
    vst1q_f32(col + i + 4, vreinterpretq_f32_u32(vandq_u32(m1, vreinterpretq_u32_f32(v1))));
    if (mask_out) {
      mask_out[i >> 3] = static_cast<uint8_t>(
          vaddvq_u32(vorrq_u32(vandq_u32(m0, kBit03), vandq_u32(m1, kBit47))));
    }
  }
#else
  for (; i + 7 < B; i += 8) {
    uint8_t mb = 0;
    for (int u = 0; u < 8; ++u) {
      const uint32_t rs = static_cast<uint32_t>(row_ids[i + u]) * 0x9e3779b1u;
      const bool keep = lowbias32_keep(rs, base_col, drop_thresh24);
      col[i + u] = keep ? (col[i + u] * inv_keep) : 0.0f;
      if (keep) mb |= static_cast<uint8_t>(1u << u);
    }
    if (mask_out) mask_out[i >> 3] = mb;
  }
#endif
  if (i < B) {
    uint8_t mb = 0;
    const int mb_idx = i >> 3;
    for (int bit = 0; i < B; ++i, ++bit) {
      const uint32_t rs = static_cast<uint32_t>(row_ids[i]) * 0x9e3779b1u;
      const bool keep = lowbias32_keep(rs, base_col, drop_thresh24);
      col[i] = keep ? (col[i] * inv_keep) : 0.0f;
      if (keep) mb |= static_cast<uint8_t>(1u << bit);
    }
    if (mask_out) mask_out[mb_idx] = mb;
  }
}

// L1-tiled training forward: Bias + SiLU + optional Skip(0.5*prev) + RMSNorm + Drop(1-bit mask) + R-adapter
static inline void train_fused_silu_skip_rmsnorm_drop_r_fwd(
    const float* __restrict__ a_in, int a_ld,
    const float* __restrict__ prev_skip, int prev_ld,
    const float* __restrict__ bias_k,
    const float* __restrict__ r_k,
    float* __restrict__ dst_h, int h_ld,
    float* __restrict__ dst_sig, int sig_ld,
    float* __restrict__ dst_h_drop, int hd_ld,
    float* __restrict__ dst_rms_inv,
    uint8_t* __restrict__ dst_mask, int mask_col_bytes,
    int B, int H, float inv_H_f,
    const int* __restrict__ row_ids,
    uint32_t drop_thresh24, float inv_keep,
    uint64_t batch_salt, uint32_t layer_tag, uint32_t k_id,
    const float* __restrict__ alpha_h = nullptr,
    float* __restrict__ dst_z = nullptr, int z_ld = 0,
    float* __restrict__ g_inout = nullptr, int g_ld = 0,
    const float* __restrict__ bias_g_k = nullptr,
    const float* __restrict__ glu_beta_h = nullptr,
    float* __restrict__ dst_sig_g = nullptr, int sg_ld = 0) noexcept {
  constexpr int kTile = 64;
  alignas(64) float ms[kTile];
  alignas(64) float inv_r[kTile];
  alignas(64) uint32_t rs[kTile];
  const uint32_t base_l = (drop_thresh24 > 0u) ? lowbias32_base(batch_salt, layer_tag) : 0u;
  const bool use_glu = (g_inout != nullptr && bias_g_k != nullptr && glu_beta_h != nullptr && dst_sig_g != nullptr);
  for (int b0 = 0; b0 < B; b0 += kTile) {
    const int bt = std::min(kTile, B - b0);
    std::memset(ms, 0, static_cast<size_t>(bt) * sizeof(float));
    if (prev_skip == nullptr) {
      for (int c = 0; c < H; ++c) {
        const float bk = bias_k[c];
        const float al = alpha_h ? alpha_h[c] : 1.0f;
        const float* __restrict__ ac = a_in + static_cast<size_t>(c) * static_cast<size_t>(a_ld) + b0;
        float* __restrict__ hc = dst_h + static_cast<size_t>(c) * static_cast<size_t>(h_ld) + b0;
        float* __restrict__ sc = dst_sig + static_cast<size_t>(c) * static_cast<size_t>(sig_ld) + b0;
        float* __restrict__ zc = dst_z ? (dst_z + static_cast<size_t>(c) * static_cast<size_t>(z_ld) + b0) : nullptr;
        int t = 0;
#if defined(__aarch64__)
        const float32x4_t vbk = vdupq_n_f32(bk);
        if (alpha_h) {
          const float32x4_t val = vdupq_n_f32(al);
          const float32x4_t vone = vdupq_n_f32(1.0f);
          for (; t + 3 < bt; t += 4) {
            float32x4_t zv = vaddq_f32(vld1q_f32(ac + t), vbk);
            float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
            float32x4_t hv = vfmaq_f32(zv, val, vmulq_f32(zv, vsubq_f32(sg, vone)));
            if (zc) vst1q_f32(zc + t, zv);
            vst1q_f32(sc + t, sg);
            vst1q_f32(hc + t, hv);
            vst1q_f32(ms + t, vfmaq_f32(vld1q_f32(ms + t), hv, hv));
          }
        } else {
          for (; t + 3 < bt; t += 4) {
            float32x4_t zv = vaddq_f32(vld1q_f32(ac + t), vbk);
            float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
            float32x4_t hv = vmulq_f32(zv, sg);
            if (zc) vst1q_f32(zc + t, zv);
            vst1q_f32(sc + t, sg);
            vst1q_f32(hc + t, hv);
            vst1q_f32(ms + t, vfmaq_f32(vld1q_f32(ms + t), hv, hv));
          }
        }
#endif
        for (; t < bt; ++t) {
          float z = ac[t] + bk;
          float sg = fast_sigmoid_clamped20(z);
          float h = alpha_h ? (z + al * z * (sg - 1.0f)) : (z * sg);
          if (zc) zc[t] = z;
          sc[t] = sg;
          hc[t] = h;
          ms[t] += h * h;
        }
      }
    } else {
      for (int c = 0; c < H; ++c) {
        const float bk = bias_k[c];
        const float al = alpha_h ? alpha_h[c] : 1.0f;
        const float bgk = use_glu ? bias_g_k[c] : 0.0f;
        const float mu = use_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta_h[c], -10.0f, 10.0f)))) : 0.0f;
        const float om_mu = 1.0f - mu;
        const float* __restrict__ ac = a_in + static_cast<size_t>(c) * static_cast<size_t>(a_ld) + b0;
        const float* __restrict__ pc = prev_skip + static_cast<size_t>(c) * static_cast<size_t>(prev_ld) + b0;
        float* __restrict__ hc = dst_h + static_cast<size_t>(c) * static_cast<size_t>(h_ld) + b0;
        float* __restrict__ sc = dst_sig + static_cast<size_t>(c) * static_cast<size_t>(sig_ld) + b0;
        float* __restrict__ zc = dst_z ? (dst_z + static_cast<size_t>(c) * static_cast<size_t>(z_ld) + b0) : nullptr;
        float* __restrict__ gc = use_glu ? (g_inout + static_cast<size_t>(c) * static_cast<size_t>(g_ld) + b0) : nullptr;
        float* __restrict__ sgc = use_glu ? (dst_sig_g + static_cast<size_t>(c) * static_cast<size_t>(sg_ld) + b0) : nullptr;
        int t = 0;
#if defined(__aarch64__)
        const float32x4_t vbk = vdupq_n_f32(bk);
        const float32x4_t vhalf = vdupq_n_f32(0.5f);
        if (use_glu) {
          const float32x4_t val = vdupq_n_f32(al);
          const float32x4_t vone = vdupq_n_f32(1.0f);
          const float32x4_t vbgk = vdupq_n_f32(bgk);
          const float32x4_t vmu = vdupq_n_f32(mu);
          const float32x4_t vom_mu = vdupq_n_f32(om_mu);
          for (; t + 3 < bt; t += 4) {
            float32x4_t zv = vaddq_f32(vld1q_f32(ac + t), vbk);
            float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
            float32x4_t av = alpha_h ? vfmaq_f32(zv, val, vmulq_f32(zv, vsubq_f32(sg, vone))) : vmulq_f32(zv, sg);
            float32x4_t gv = vaddq_f32(vld1q_f32(gc + t), vbgk);
            float32x4_t sgg = vfast_sigmoid_clamped20_f32(gv);
            float32x4_t sv = vfmaq_f32(vmulq_f32(vom_mu, av), vmu, vmulq_f32(vmulq_f32(gv, sgg), zv));
            float32x4_t hv = vfmaq_f32(sv, vld1q_f32(pc + t), vhalf);
            if (zc) vst1q_f32(zc + t, zv);
            vst1q_f32(sc + t, sg);
            vst1q_f32(gc + t, gv);
            vst1q_f32(sgc + t, sgg);
            vst1q_f32(hc + t, hv);
            vst1q_f32(ms + t, vfmaq_f32(vld1q_f32(ms + t), hv, hv));
          }
        } else if (alpha_h) {
          const float32x4_t val = vdupq_n_f32(al);
          const float32x4_t vone = vdupq_n_f32(1.0f);
          for (; t + 3 < bt; t += 4) {
            float32x4_t zv = vaddq_f32(vld1q_f32(ac + t), vbk);
            float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
            float32x4_t sv = vfmaq_f32(zv, val, vmulq_f32(zv, vsubq_f32(sg, vone)));
            float32x4_t hv = vfmaq_f32(sv, vld1q_f32(pc + t), vhalf);
            if (zc) vst1q_f32(zc + t, zv);
            vst1q_f32(sc + t, sg);
            vst1q_f32(hc + t, hv);
            vst1q_f32(ms + t, vfmaq_f32(vld1q_f32(ms + t), hv, hv));
          }
        } else {
          for (; t + 3 < bt; t += 4) {
            float32x4_t zv = vaddq_f32(vld1q_f32(ac + t), vbk);
            float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
            float32x4_t hv = vfmaq_f32(vmulq_f32(zv, sg), vld1q_f32(pc + t), vhalf);
            if (zc) vst1q_f32(zc + t, zv);
            vst1q_f32(sc + t, sg);
            vst1q_f32(hc + t, hv);
            vst1q_f32(ms + t, vfmaq_f32(vld1q_f32(ms + t), hv, hv));
          }
        }
#endif
        for (; t < bt; ++t) {
          float z = ac[t] + bk;
          float sg = fast_sigmoid_clamped20(z);
          float sv = alpha_h ? (z + al * z * (sg - 1.0f)) : (z * sg);
          if (use_glu) {
            float g = gc[t] + bgk;
            float sgg = fast_sigmoid_clamped20(g);
            gc[t] = g;
            sgc[t] = sgg;
            sv = om_mu * sv + mu * ((g * sgg) * z);
          }
          float h = sv + 0.5f * pc[t];
          if (zc) zc[t] = z;
          sc[t] = sg;
          hc[t] = h;
          ms[t] += h * h;
        }
      }
    }

    for (int t = 0; t < bt; ++t) {
      float ir = 1.0f / std::sqrt(ms[t] * inv_H_f + 1e-5f);
      inv_r[t] = ir;
      dst_rms_inv[b0 + t] = ir;
    }

    if (drop_thresh24 == 0u) {
      for (int c = 0; c < H; ++c) {
        const float rv = r_k[c];
        const float* __restrict__ hc = dst_h + static_cast<size_t>(c) * static_cast<size_t>(h_ld) + b0;
        float* __restrict__ hdc = dst_h_drop + static_cast<size_t>(c) * static_cast<size_t>(hd_ld) + b0;
        int t = 0;
#if defined(__aarch64__)
        const float32x4_t vrv = vdupq_n_f32(rv);
        for (; t + 3 < bt; t += 4) {
          vst1q_f32(hdc + t, vmulq_f32(vmulq_f32(vld1q_f32(hc + t), vld1q_f32(inv_r + t)), vrv));
        }
#endif
        for (; t < bt; ++t) hdc[t] = hc[t] * inv_r[t] * rv;
      }
    } else {
      for (int t = 0; t < bt; ++t) {
        rs[t] = base_l ^ (static_cast<uint32_t>(row_ids[b0 + t]) * 0x9e3779b1u);
      }
      const int byte_off = b0 >> 3;
      const uint32_t k_base = k_id * 1024u;
#if defined(__aarch64__)
      const uint32x4_t vth24 = vdupq_n_u32(drop_thresh24);
      const uint32x4_t kBit03 = {1u, 2u, 4u, 8u};
      const uint32x4_t kBit47 = {16u, 32u, 64u, 128u};
      for (int c = 0; c < H; ++c) {
        const float sc_r = r_k[c] * inv_keep;
        const float32x4_t vsc = vdupq_n_f32(sc_r);
        const uint32_t coord_mix = (k_base + static_cast<uint32_t>(c)) * 0xc2b2ae35u;
        const uint32x4_t vcm = vdupq_n_u32(coord_mix);
        const float* __restrict__ hc = dst_h + static_cast<size_t>(c) * static_cast<size_t>(h_ld) + b0;
        float* __restrict__ hdc = dst_h_drop + static_cast<size_t>(c) * static_cast<size_t>(hd_ld) + b0;
        uint8_t* __restrict__ mcol = dst_mask + static_cast<size_t>(c) * static_cast<size_t>(mask_col_bytes) + byte_off;
        int t = 0;
        for (; t + 7 < bt; t += 8) {
          uint32x4_t m0 = vlowbias32_keep_mask(vld1q_u32(rs + t), vcm, vth24);
          uint32x4_t m1 = vlowbias32_keep_mask(vld1q_u32(rs + t + 4), vcm, vth24);
          float32x4_t v0 = vmulq_f32(vmulq_f32(vld1q_f32(hc + t), vld1q_f32(inv_r + t)), vsc);
          float32x4_t v1 = vmulq_f32(vmulq_f32(vld1q_f32(hc + t + 4), vld1q_f32(inv_r + t + 4)), vsc);
          vst1q_f32(hdc + t, vreinterpretq_f32_u32(vandq_u32(m0, vreinterpretq_u32_f32(v0))));
          vst1q_f32(hdc + t + 4, vreinterpretq_f32_u32(vandq_u32(m1, vreinterpretq_u32_f32(v1))));
          mcol[t >> 3] = static_cast<uint8_t>(
              vaddvq_u32(vorrq_u32(vandq_u32(m0, kBit03), vandq_u32(m1, kBit47))));
        }
        if (t < bt) {
          uint8_t mb = 0;
          const int mb_idx = t >> 3;
          for (int bit = 0; t < bt; ++t, ++bit) {
            bool keep = lowbias32_keep(rs[t], coord_mix, drop_thresh24);
            hdc[t] = keep ? (hc[t] * inv_r[t] * sc_r) : 0.0f;
            if (keep) mb |= static_cast<uint8_t>(1u << bit);
          }
          mcol[mb_idx] = mb;
        }
      }
#else
      for (int c = 0; c < H; ++c) {
        const float sc_r = r_k[c] * inv_keep;
        const uint32_t coord_mix = (k_base + static_cast<uint32_t>(c)) * 0xc2b2ae35u;
        const float* __restrict__ hc = dst_h + static_cast<size_t>(c) * static_cast<size_t>(h_ld) + b0;
        float* __restrict__ hdc = dst_h_drop + static_cast<size_t>(c) * static_cast<size_t>(hd_ld) + b0;
        uint8_t* __restrict__ mcol = dst_mask + static_cast<size_t>(c) * static_cast<size_t>(mask_col_bytes) + byte_off;
        int t = 0;
        for (; t + 7 < bt; t += 8) {
          uint8_t mb = 0;
          for (int u = 0; u < 8; ++u) {
            bool keep = lowbias32_keep(rs[t + u], coord_mix, drop_thresh24);
            hdc[t + u] = keep ? (hc[t + u] * inv_r[t + u] * sc_r) : 0.0f;
            if (keep) mb |= static_cast<uint8_t>(1u << u);
          }
          mcol[t >> 3] = mb;
        }
        if (t < bt) {
          uint8_t mb = 0;
          const int mb_idx = t >> 3;
          for (int bit = 0; t < bt; ++t, ++bit) {
            bool keep = lowbias32_keep(rs[t], coord_mix, drop_thresh24);
            hdc[t] = keep ? (hc[t] * inv_r[t] * sc_r) : 0.0f;
            if (keep) mb |= static_cast<uint8_t>(1u << bit);
          }
          mcol[mb_idx] = mb;
        }
      }
#endif
    }
  }
}

// Last-layer training forward: Bias + SiLU + optional FiLM + Skip(0.5*prev) + Drop(1-bit mask)
static inline void train_fused_last_silu_film_skip_drop_fwd(
    const float* __restrict__ a_in, int a_ld,
    const float* __restrict__ prev_skip, int prev_ld,
    const float* __restrict__ bias_k,
    const float* __restrict__ gamma_b, int g_ld,
    const float* __restrict__ beta_b, int b_ld,
    float* __restrict__ dst_sig, int sig_ld,
    float* __restrict__ dst_s, int s_ld,
    float* __restrict__ dst_h_drop, int hd_ld,
    uint8_t* __restrict__ dst_mask, int mask_col_bytes,
    int B, int H,
    const int* __restrict__ row_ids,
    uint32_t drop_thresh24, float inv_keep,
    uint64_t batch_salt, uint32_t layer_tag, uint32_t k_id,
    const float* __restrict__ alpha_h = nullptr,
    float* __restrict__ dst_z = nullptr, int z_ld = 0,
    float* __restrict__ g_inout = nullptr, int gin_ld = 0,
    const float* __restrict__ bias_g_k = nullptr,
    const float* __restrict__ glu_beta_h = nullptr,
    float* __restrict__ dst_sig_g = nullptr, int sg_ld = 0) noexcept {
  const bool has_film = (gamma_b != nullptr);
  const bool use_glu = (g_inout != nullptr && bias_g_k != nullptr && glu_beta_h != nullptr && dst_sig_g != nullptr);
  if (drop_thresh24 == 0u) {
    for (int c = 0; c < H; ++c) {
      const float bk = bias_k[c];
      const float al = alpha_h ? alpha_h[c] : 1.0f;
      const float bgk = use_glu ? bias_g_k[c] : 0.0f;
      const float mu = use_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta_h[c], -10.0f, 10.0f)))) : 0.0f;
      const float om_mu = 1.0f - mu;
      const float* __restrict__ ac = a_in + static_cast<size_t>(c) * static_cast<size_t>(a_ld);
      const float* __restrict__ pc = prev_skip + static_cast<size_t>(c) * static_cast<size_t>(prev_ld);
      float* __restrict__ sgc = dst_sig + static_cast<size_t>(c) * static_cast<size_t>(sig_ld);
      float* __restrict__ sc = dst_s + static_cast<size_t>(c) * static_cast<size_t>(s_ld);
      float* __restrict__ zc = dst_z ? (dst_z + static_cast<size_t>(c) * static_cast<size_t>(z_ld)) : nullptr;
      float* __restrict__ gcol = use_glu ? (g_inout + static_cast<size_t>(c) * static_cast<size_t>(gin_ld)) : nullptr;
      float* __restrict__ sggc = use_glu ? (dst_sig_g + static_cast<size_t>(c) * static_cast<size_t>(sg_ld)) : nullptr;
      float* __restrict__ hdc = dst_h_drop + static_cast<size_t>(c) * static_cast<size_t>(hd_ld);
      const float* __restrict__ gc = has_film ? (gamma_b + static_cast<size_t>(c) * static_cast<size_t>(g_ld)) : nullptr;
      const float* __restrict__ bc = has_film ? (beta_b + static_cast<size_t>(c) * static_cast<size_t>(b_ld)) : nullptr;
      int i = 0;
#if defined(__aarch64__)
      const float32x4_t vbk = vdupq_n_f32(bk);
      const float32x4_t vhalf = vdupq_n_f32(0.5f);
      const float32x4_t vone = vdupq_n_f32(1.0f);
      const float32x4_t val = vdupq_n_f32(al);
      const float32x4_t vbgk = vdupq_n_f32(bgk);
      const float32x4_t vmu = vdupq_n_f32(mu);
      const float32x4_t vom_mu = vdupq_n_f32(om_mu);
      if (has_film) {
        for (; i + 3 < B; i += 4) {
          float32x4_t zv = vaddq_f32(vld1q_f32(ac + i), vbk);
          float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
          float32x4_t sv = alpha_h ? vfmaq_f32(zv, val, vmulq_f32(zv, vsubq_f32(sg, vone))) : vmulq_f32(zv, sg);
          if (use_glu) {
            float32x4_t gv = vaddq_f32(vld1q_f32(gcol + i), vbgk);
            float32x4_t sgg = vfast_sigmoid_clamped20_f32(gv);
            vst1q_f32(gcol + i, gv);
            vst1q_f32(sggc + i, sgg);
            sv = vfmaq_f32(vmulq_f32(vom_mu, sv), vmu, vmulq_f32(vmulq_f32(gv, sgg), zv));
          }
          if (zc) vst1q_f32(zc + i, zv);
          vst1q_f32(sgc + i, sg);
          vst1q_f32(sc + i, sv);
          float32x4_t hv = vfmaq_f32(vld1q_f32(bc + i), sv, vaddq_f32(vone, vld1q_f32(gc + i)));
          vst1q_f32(hdc + i, vfmaq_f32(hv, vld1q_f32(pc + i), vhalf));
        }
      } else {
        for (; i + 3 < B; i += 4) {
          float32x4_t zv = vaddq_f32(vld1q_f32(ac + i), vbk);
          float32x4_t sg = vfast_sigmoid_clamped20_f32(zv);
          float32x4_t sv = alpha_h ? vfmaq_f32(zv, val, vmulq_f32(zv, vsubq_f32(sg, vone))) : vmulq_f32(zv, sg);
          if (use_glu) {
            float32x4_t gv = vaddq_f32(vld1q_f32(gcol + i), vbgk);
            float32x4_t sgg = vfast_sigmoid_clamped20_f32(gv);
            vst1q_f32(gcol + i, gv);
            vst1q_f32(sggc + i, sgg);
            sv = vfmaq_f32(vmulq_f32(vom_mu, sv), vmu, vmulq_f32(vmulq_f32(gv, sgg), zv));
          }
          if (zc) vst1q_f32(zc + i, zv);
          vst1q_f32(sgc + i, sg);
          vst1q_f32(sc + i, sv);
          vst1q_f32(hdc + i, vfmaq_f32(sv, vld1q_f32(pc + i), vhalf));
        }
      }
#endif
      for (; i < B; ++i) {
        float z = ac[i] + bk;
        float sg = fast_sigmoid_clamped20(z);
        float sv = alpha_h ? (z + al * z * (sg - 1.0f)) : (z * sg);
        if (use_glu) {
          float g = gcol[i] + bgk;
          float sgg = fast_sigmoid_clamped20(g);
          gcol[i] = g;
          sggc[i] = sgg;
          sv = om_mu * sv + mu * ((g * sgg) * z);
        }
        if (zc) zc[i] = z;
        sgc[i] = sg;
        sc[i] = sv;
        hdc[i] = has_film ? (sv * (1.0f + gc[i]) + bc[i] + 0.5f * pc[i]) : (sv + 0.5f * pc[i]);
      }
    }
    return;
  }

  constexpr int kTile = 64;
  alignas(64) uint32_t rs[kTile];
  const uint32_t base_l = lowbias32_base(batch_salt, layer_tag);
  const uint32_t k_base = k_id * 1024u;
  for (int b0 = 0; b0 < B; b0 += kTile) {
    const int bt = std::min(kTile, B - b0);
    const int byte_off = b0 >> 3;
    for (int t = 0; t < bt; ++t) {
      rs[t] = base_l ^ (static_cast<uint32_t>(row_ids[b0 + t]) * 0x9e3779b1u);
    }
#if defined(__aarch64__)
    const uint32x4_t vth24 = vdupq_n_u32(drop_thresh24);
    const float32x4_t vinv = vdupq_n_f32(inv_keep);
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    const float32x4_t vone = vdupq_n_f32(1.0f);
    const uint32x4_t kBit03 = {1u, 2u, 4u, 8u};
    const uint32x4_t kBit47 = {16u, 32u, 64u, 128u};
    for (int c = 0; c < H; ++c) {
      const float bk = bias_k[c];
      const float al = alpha_h ? alpha_h[c] : 1.0f;
      const float bgk = use_glu ? bias_g_k[c] : 0.0f;
      const float mu = use_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta_h[c], -10.0f, 10.0f)))) : 0.0f;
      const float om_mu = 1.0f - mu;
      const float32x4_t vbk = vdupq_n_f32(bk);
      const float32x4_t val = vdupq_n_f32(al);
      const float32x4_t vbgk = vdupq_n_f32(bgk);
      const float32x4_t vmu = vdupq_n_f32(mu);
      const float32x4_t vom_mu = vdupq_n_f32(om_mu);
      const uint32_t coord_mix = (k_base + static_cast<uint32_t>(c)) * 0xc2b2ae35u;
      const uint32x4_t vcm = vdupq_n_u32(coord_mix);
      const float* __restrict__ ac = a_in + static_cast<size_t>(c) * static_cast<size_t>(a_ld) + b0;
      const float* __restrict__ pc = prev_skip + static_cast<size_t>(c) * static_cast<size_t>(prev_ld) + b0;
      float* __restrict__ sgc = dst_sig + static_cast<size_t>(c) * static_cast<size_t>(sig_ld) + b0;
      float* __restrict__ sc = dst_s + static_cast<size_t>(c) * static_cast<size_t>(s_ld) + b0;
      float* __restrict__ zc = dst_z ? (dst_z + static_cast<size_t>(c) * static_cast<size_t>(z_ld) + b0) : nullptr;
      float* __restrict__ gcol = use_glu ? (g_inout + static_cast<size_t>(c) * static_cast<size_t>(gin_ld) + b0) : nullptr;
      float* __restrict__ sggc = use_glu ? (dst_sig_g + static_cast<size_t>(c) * static_cast<size_t>(sg_ld) + b0) : nullptr;
      float* __restrict__ hdc = dst_h_drop + static_cast<size_t>(c) * static_cast<size_t>(hd_ld) + b0;
      uint8_t* __restrict__ mcol = dst_mask + static_cast<size_t>(c) * static_cast<size_t>(mask_col_bytes) + byte_off;
      const float* __restrict__ gc = has_film ? (gamma_b + static_cast<size_t>(c) * static_cast<size_t>(g_ld) + b0) : nullptr;
      const float* __restrict__ bc = has_film ? (beta_b + static_cast<size_t>(c) * static_cast<size_t>(b_ld) + b0) : nullptr;
      int t = 0;
      for (; t + 7 < bt; t += 8) {
        uint32x4_t m0 = vlowbias32_keep_mask(vld1q_u32(rs + t), vcm, vth24);
        uint32x4_t m1 = vlowbias32_keep_mask(vld1q_u32(rs + t + 4), vcm, vth24);
        float32x4_t z0 = vaddq_f32(vld1q_f32(ac + t), vbk);
        float32x4_t z1 = vaddq_f32(vld1q_f32(ac + t + 4), vbk);
        float32x4_t sg0 = vfast_sigmoid_clamped20_f32(z0);
        float32x4_t sg1 = vfast_sigmoid_clamped20_f32(z1);
        float32x4_t sv0 = alpha_h ? vfmaq_f32(z0, val, vmulq_f32(z0, vsubq_f32(sg0, vone))) : vmulq_f32(z0, sg0);
        float32x4_t sv1 = alpha_h ? vfmaq_f32(z1, val, vmulq_f32(z1, vsubq_f32(sg1, vone))) : vmulq_f32(z1, sg1);
        if (use_glu) {
          float32x4_t gv0 = vaddq_f32(vld1q_f32(gcol + t), vbgk);
          float32x4_t gv1 = vaddq_f32(vld1q_f32(gcol + t + 4), vbgk);
          float32x4_t sgg0 = vfast_sigmoid_clamped20_f32(gv0);
          float32x4_t sgg1 = vfast_sigmoid_clamped20_f32(gv1);
          vst1q_f32(gcol + t, gv0);
          vst1q_f32(gcol + t + 4, gv1);
          vst1q_f32(sggc + t, sgg0);
          vst1q_f32(sggc + t + 4, sgg1);
          sv0 = vfmaq_f32(vmulq_f32(vom_mu, sv0), vmu, vmulq_f32(vmulq_f32(gv0, sgg0), z0));
          sv1 = vfmaq_f32(vmulq_f32(vom_mu, sv1), vmu, vmulq_f32(vmulq_f32(gv1, sgg1), z1));
        }
        if (zc) {
          vst1q_f32(zc + t, z0);
          vst1q_f32(zc + t + 4, z1);
        }
        vst1q_f32(sgc + t, sg0);
        vst1q_f32(sgc + t + 4, sg1);
        vst1q_f32(sc + t, sv0);
        vst1q_f32(sc + t + 4, sv1);
        float32x4_t h0, h1;
        if (has_film) {
          h0 = vfmaq_f32(vfmaq_f32(vld1q_f32(bc + t), sv0, vaddq_f32(vone, vld1q_f32(gc + t))),
                         vld1q_f32(pc + t), vhalf);
          h1 = vfmaq_f32(vfmaq_f32(vld1q_f32(bc + t + 4), sv1, vaddq_f32(vone, vld1q_f32(gc + t + 4))),
                         vld1q_f32(pc + t + 4), vhalf);
        } else {
          h0 = vfmaq_f32(sv0, vld1q_f32(pc + t), vhalf);
          h1 = vfmaq_f32(sv1, vld1q_f32(pc + t + 4), vhalf);
        }
        vst1q_f32(hdc + t, vreinterpretq_f32_u32(vandq_u32(m0, vreinterpretq_u32_f32(vmulq_f32(h0, vinv)))));
        vst1q_f32(hdc + t + 4, vreinterpretq_f32_u32(vandq_u32(m1, vreinterpretq_u32_f32(vmulq_f32(h1, vinv)))));
        mcol[t >> 3] = static_cast<uint8_t>(
            vaddvq_u32(vorrq_u32(vandq_u32(m0, kBit03), vandq_u32(m1, kBit47))));
      }
      if (t < bt) {
        uint8_t mb = 0;
        const int mb_idx = t >> 3;
        for (int bit = 0; t < bt; ++t, ++bit) {
          bool keep = lowbias32_keep(rs[t], coord_mix, drop_thresh24);
          float z = ac[t] + bk;
          float sg = fast_sigmoid_clamped20(z);
          float sv = alpha_h ? (z + al * z * (sg - 1.0f)) : (z * sg);
          if (use_glu) {
            float g = gcol[t] + bgk;
            float sgg = fast_sigmoid_clamped20(g);
            gcol[t] = g;
            sggc[t] = sgg;
            sv = om_mu * sv + mu * ((g * sgg) * z);
          }
          if (zc) zc[t] = z;
          sgc[t] = sg;
          sc[t] = sv;
          float hv = has_film ? (sv * (1.0f + gc[t]) + bc[t] + 0.5f * pc[t]) : (sv + 0.5f * pc[t]);
          hdc[t] = keep ? (hv * inv_keep) : 0.0f;
          if (keep) mb |= static_cast<uint8_t>(1u << bit);
        }
        mcol[mb_idx] = mb;
      }
    }
#else
    for (int c = 0; c < H; ++c) {
      const float bk = bias_k[c];
      const float al = alpha_h ? alpha_h[c] : 1.0f;
      const float bgk = use_glu ? bias_g_k[c] : 0.0f;
      const float mu = use_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta_h[c], -10.0f, 10.0f)))) : 0.0f;
      const float om_mu = 1.0f - mu;
      const uint32_t coord_mix = (k_base + static_cast<uint32_t>(c)) * 0xc2b2ae35u;
      const float* __restrict__ ac = a_in + static_cast<size_t>(c) * static_cast<size_t>(a_ld) + b0;
      const float* __restrict__ pc = prev_skip + static_cast<size_t>(c) * static_cast<size_t>(prev_ld) + b0;
      float* __restrict__ sgc = dst_sig + static_cast<size_t>(c) * static_cast<size_t>(sig_ld) + b0;
      float* __restrict__ sc = dst_s + static_cast<size_t>(c) * static_cast<size_t>(s_ld) + b0;
      float* __restrict__ zc = dst_z ? (dst_z + static_cast<size_t>(c) * static_cast<size_t>(z_ld) + b0) : nullptr;
      float* __restrict__ gcol = use_glu ? (g_inout + static_cast<size_t>(c) * static_cast<size_t>(gin_ld) + b0) : nullptr;
      float* __restrict__ sggc = use_glu ? (dst_sig_g + static_cast<size_t>(c) * static_cast<size_t>(sg_ld) + b0) : nullptr;
      float* __restrict__ hdc = dst_h_drop + static_cast<size_t>(c) * static_cast<size_t>(hd_ld) + b0;
      uint8_t* __restrict__ mcol = dst_mask + static_cast<size_t>(c) * static_cast<size_t>(mask_col_bytes) + byte_off;
      const float* __restrict__ gc = has_film ? (gamma_b + static_cast<size_t>(c) * static_cast<size_t>(g_ld) + b0) : nullptr;
      const float* __restrict__ bc = has_film ? (beta_b + static_cast<size_t>(c) * static_cast<size_t>(b_ld) + b0) : nullptr;
      int t = 0;
      for (; t + 7 < bt; t += 8) {
        uint8_t mb = 0;
        for (int u = 0; u < 8; ++u) {
          int idx = t + u;
          bool keep = lowbias32_keep(rs[idx], coord_mix, drop_thresh24);
          float z = ac[idx] + bk;
          float sg = fast_sigmoid_clamped20(z);
          float sv = alpha_h ? (z + al * z * (sg - 1.0f)) : (z * sg);
          if (use_glu) {
            float g = gcol[idx] + bgk;
            float sgg = fast_sigmoid_clamped20(g);
            gcol[idx] = g;
            sggc[idx] = sgg;
            sv = om_mu * sv + mu * ((g * sgg) * z);
          }
          if (zc) zc[idx] = z;
          sgc[idx] = sg;
          sc[idx] = sv;
          float hv = has_film ? (sv * (1.0f + gc[idx]) + bc[idx] + 0.5f * pc[idx]) : (sv + 0.5f * pc[idx]);
          hdc[idx] = keep ? (hv * inv_keep) : 0.0f;
          if (keep) mb |= static_cast<uint8_t>(1u << u);
        }
        mcol[t >> 3] = mb;
      }
      if (t < bt) {
        uint8_t mb = 0;
        const int mb_idx = t >> 3;
        for (int bit = 0; t < bt; ++t, ++bit) {
          bool keep = lowbias32_keep(rs[t], coord_mix, drop_thresh24);
          float z = ac[t] + bk;
          float sg = fast_sigmoid_clamped20(z);
          float sv = alpha_h ? (z + al * z * (sg - 1.0f)) : (z * sg);
          if (use_glu) {
            float g = gcol[t] + bgk;
            float sgg = fast_sigmoid_clamped20(g);
            gcol[t] = g;
            sggc[t] = sgg;
            sv = om_mu * sv + mu * ((g * sgg) * z);
          }
          if (zc) zc[t] = z;
          sgc[t] = sg;
          sc[t] = sv;
          float hv = has_film ? (sv * (1.0f + gc[t]) + bc[t] + 0.5f * pc[t]) : (sv + 0.5f * pc[t]);
          hdc[t] = keep ? (hv * inv_keep) : 0.0f;
          if (keep) mb |= static_cast<uint8_t>(1u << bit);
        }
        mcol[mb_idx] = mb;
      }
    }
#endif
  }
}

// Single-pass fused Head + Drop + FiLM + SiLU/SwiGLU backward for out_dim == 1 (ZERO RNG, reads 1-bit mask!)
static inline void train_fused_head_drop_film_silu_bwd_dim1(
    const float* __restrict__ h_drop, int hd_ld,
    const float* __restrict__ d_eta,
    const float* __restrict__ w_out_k, float inv_sqrt_H,
    const float* __restrict__ sig_last, int sig_ld,
    const float* __restrict__ s_last, int s_ld,
    const float* __restrict__ gamma_b, int g_ld,
    const uint8_t* __restrict__ mask_last, int mask_col_bytes,
    bool do_drop, float inv_keep,
    float* __restrict__ dst_dh, int dh_ld,
    float* __restrict__ dst_da, int da_ld,
    float* __restrict__ dst_dctx, int dctx_ld,
    float* __restrict__ gw_out_acc,
    float* __restrict__ gb_last_acc,
    float& gb_out_acc,
    int B, int H,
    const float* __restrict__ z_last = nullptr, int z_ld = 0,
    const float* __restrict__ alpha_h = nullptr,
    float* __restrict__ ga_last_acc = nullptr,
    const float* __restrict__ g_last = nullptr, int gl_ld = 0,
    const float* __restrict__ sig_g_last = nullptr, int sgl_ld = 0,
    const float* __restrict__ glu_beta_h = nullptr,
    float* __restrict__ dst_dg = nullptr, int dg_ld = 0,
    float* __restrict__ gbg_last_acc = nullptr,
    float* __restrict__ ggb_last_acc = nullptr) noexcept {
  // Accumulate grad_b_out
  float bsum = 0.0f;
  for (int i = 0; i < B; ++i) bsum += d_eta[i];
  gb_out_acc += bsum;

  const bool has_film = (gamma_b != nullptr);
  const bool use_pa = (alpha_h != nullptr && z_last != nullptr);
  const bool use_glu = (g_last != nullptr && sig_g_last != nullptr && glu_beta_h != nullptr &&
                        dst_dg != nullptr && z_last != nullptr);
#if defined(__aarch64__)
  const float32x4_t vone = vdupq_n_f32(1.0f);
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  const uint32x4_t kBit03 = {1u, 2u, 4u, 8u};
  const uint32x4_t kBit47 = {16u, 32u, 64u, 128u};
#endif

  for (int c = 0; c < H; ++c) {
    const float* __restrict__ hdc = h_drop + static_cast<size_t>(c) * static_cast<size_t>(hd_ld);
    const float* __restrict__ sgc = sig_last + static_cast<size_t>(c) * static_cast<size_t>(sig_ld);
    const float* __restrict__ sc = s_last + static_cast<size_t>(c) * static_cast<size_t>(s_ld);
    const float* __restrict__ zc = (use_pa || use_glu) ? (z_last + static_cast<size_t>(c) * static_cast<size_t>(z_ld)) : nullptr;
    const float al = use_pa ? alpha_h[c] : 1.0f;
    const float* __restrict__ glc = use_glu ? (g_last + static_cast<size_t>(c) * static_cast<size_t>(gl_ld)) : nullptr;
    const float* __restrict__ sglc = use_glu ? (sig_g_last + static_cast<size_t>(c) * static_cast<size_t>(sgl_ld)) : nullptr;
    float* __restrict__ dglc = use_glu ? (dst_dg + static_cast<size_t>(c) * static_cast<size_t>(dg_ld)) : nullptr;
    const float mu = use_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta_h[c], -10.0f, 10.0f)))) : 0.0f;
    const float om_mu = 1.0f - mu;
    const float dmu = mu * om_mu;
    float* __restrict__ dhc = dst_dh + static_cast<size_t>(c) * static_cast<size_t>(dh_ld);
    float* __restrict__ dac = dst_da + static_cast<size_t>(c) * static_cast<size_t>(da_ld);
    const float* __restrict__ gc = has_film ? (gamma_b + static_cast<size_t>(c) * static_cast<size_t>(g_ld)) : nullptr;
    float* __restrict__ dgc = has_film ? (dst_dctx + static_cast<size_t>(c) * static_cast<size_t>(dctx_ld)) : nullptr;
    float* __restrict__ dbc = has_film ? (dst_dctx + static_cast<size_t>(H + c) * static_cast<size_t>(dctx_ld)) : nullptr;
    const uint8_t* __restrict__ mcol = do_drop ? (mask_last + static_cast<size_t>(c) * static_cast<size_t>(mask_col_bytes)) : nullptr;

    const float wc_scaled = w_out_k[c] * inv_sqrt_H;
    const float wc_drop = do_drop ? (wc_scaled * inv_keep) : wc_scaled;
    int i = 0;
#if defined(__aarch64__)
    float32x4_t gw0 = vzero, gw1 = vzero;
    float32x4_t gb0 = vzero, gb1 = vzero;
    float32x4_t ga0 = vzero, ga1 = vzero;
    float32x4_t gbg0 = vzero, gbg1 = vzero;
    float32x4_t ggb0 = vzero, ggb1 = vzero;
    const float32x4_t vwd = vdupq_n_f32(wc_drop);
    const float32x4_t val = vdupq_n_f32(al);
    const float32x4_t vmu = vdupq_n_f32(mu);
    const float32x4_t vom_mu = vdupq_n_f32(om_mu);
    const float32x4_t vdmu = vdupq_n_f32(dmu);
    for (; i + 7 < B; i += 8) {
      float32x4_t de0 = vld1q_f32(d_eta + i);
      float32x4_t de1 = vld1q_f32(d_eta + i + 4);
      gw0 = vfmaq_f32(gw0, vld1q_f32(hdc + i), de0);
      gw1 = vfmaq_f32(gw1, vld1q_f32(hdc + i + 4), de1);
      float32x4_t dh0 = vmulq_f32(de0, vwd);
      float32x4_t dh1 = vmulq_f32(de1, vwd);
      if (do_drop) {
        uint32x4_t vb = vdupq_n_u32(static_cast<uint32_t>(mcol[i >> 3]));
        uint32x4_t m0 = vtstq_u32(vb, kBit03);
        uint32x4_t m1 = vtstq_u32(vb, kBit47);
        dh0 = vreinterpretq_f32_u32(vandq_u32(m0, vreinterpretq_u32_f32(dh0)));
        dh1 = vreinterpretq_f32_u32(vandq_u32(m1, vreinterpretq_u32_f32(dh1)));
      }
      vst1q_f32(dhc + i, dh0);
      vst1q_f32(dhc + i + 4, dh1);
      float32x4_t sg0 = vld1q_f32(sgc + i);
      float32x4_t sg1 = vld1q_f32(sgc + i + 4);
      float32x4_t sv0 = vld1q_f32(sc + i);
      float32x4_t sv1 = vld1q_f32(sc + i + 4);
      float32x4_t ds0 = dh0, ds1 = dh1;
      if (has_film) {
        float32x4_t gv0 = vld1q_f32(gc + i);
        float32x4_t gv1 = vld1q_f32(gc + i + 4);
        vst1q_f32(dgc + i, vmulq_f32(vmulq_f32(dh0, sv0), vfmsq_f32(vone, gv0, gv0)));
        vst1q_f32(dgc + i + 4, vmulq_f32(vmulq_f32(dh1, sv1), vfmsq_f32(vone, gv1, gv1)));
        vst1q_f32(dbc + i, dh0);
        vst1q_f32(dbc + i + 4, dh1);
        ds0 = vmulq_f32(dh0, vaddq_f32(vone, gv0));
        ds1 = vmulq_f32(dh1, vaddq_f32(vone, gv1));
      }
      float32x4_t da0, da1;
      if (use_glu) {
        float32x4_t z0 = vld1q_f32(zc + i);
        float32x4_t z1 = vld1q_f32(zc + i + 4);
        float32x4_t silu0 = vmulq_f32(z0, sg0);
        float32x4_t silu1 = vmulq_f32(z1, sg1);
        float32x4_t av0 = use_pa ? vfmaq_f32(z0, val, vmulq_f32(z0, vsubq_f32(sg0, vone))) : silu0;
        float32x4_t av1 = use_pa ? vfmaq_f32(z1, val, vmulq_f32(z1, vsubq_f32(sg1, vone))) : silu1;
        float32x4_t dsilu0 = vfmaq_f32(sg0, silu0, vsubq_f32(vone, sg0));
        float32x4_t dsilu1 = vfmaq_f32(sg1, silu1, vsubq_f32(vone, sg1));
        float32x4_t dphi0 = use_pa ? vfmaq_f32(vone, val, vsubq_f32(dsilu0, vone)) : dsilu0;
        float32x4_t dphi1 = use_pa ? vfmaq_f32(vone, val, vsubq_f32(dsilu1, vone)) : dsilu1;
        float32x4_t gl0 = vld1q_f32(glc + i);
        float32x4_t gl1 = vld1q_f32(glc + i + 4);
        float32x4_t sgg0 = vld1q_f32(sglc + i);
        float32x4_t sgg1 = vld1q_f32(sglc + i + 4);
        float32x4_t silug0 = vmulq_f32(gl0, sgg0);
        float32x4_t silug1 = vmulq_f32(gl1, sgg1);
        float32x4_t dsilug0 = vfmaq_f32(sgg0, silug0, vsubq_f32(vone, sgg0));
        float32x4_t dsilug1 = vfmaq_f32(sgg1, silug1, vsubq_f32(vone, sgg1));
        da0 = vmulq_f32(ds0, vfmaq_f32(vmulq_f32(vom_mu, dphi0), vmu, silug0));
        da1 = vmulq_f32(ds1, vfmaq_f32(vmulq_f32(vom_mu, dphi1), vmu, silug1));
        float32x4_t dg0 = vmulq_f32(vmulq_f32(ds0, vmu), vmulq_f32(z0, dsilug0));
        float32x4_t dg1 = vmulq_f32(vmulq_f32(ds1, vmu), vmulq_f32(z1, dsilug1));
        vst1q_f32(dglc + i, dg0);
        vst1q_f32(dglc + i + 4, dg1);
        gbg0 = vaddq_f32(gbg0, dg0);
        gbg1 = vaddq_f32(gbg1, dg1);
        if (use_pa) {
          ga0 = vfmaq_f32(ga0, vmulq_f32(ds0, vom_mu), vmulq_f32(z0, vsubq_f32(sg0, vone)));
          ga1 = vfmaq_f32(ga1, vmulq_f32(ds1, vom_mu), vmulq_f32(z1, vsubq_f32(sg1, vone)));
        }
        ggb0 = vfmaq_f32(ggb0, vmulq_f32(ds0, vdmu), vsubq_f32(vmulq_f32(silug0, z0), av0));
        ggb1 = vfmaq_f32(ggb1, vmulq_f32(ds1, vdmu), vsubq_f32(vmulq_f32(silug1, z1), av1));
      } else if (use_pa) {
        float32x4_t z0 = vld1q_f32(zc + i);
        float32x4_t z1 = vld1q_f32(zc + i + 4);
        float32x4_t silu0 = vmulq_f32(z0, sg0);
        float32x4_t silu1 = vmulq_f32(z1, sg1);
        float32x4_t dsilu0 = vfmaq_f32(sg0, silu0, vsubq_f32(vone, sg0));
        float32x4_t dsilu1 = vfmaq_f32(sg1, silu1, vsubq_f32(vone, sg1));
        float32x4_t dphi0 = vfmaq_f32(vone, val, vsubq_f32(dsilu0, vone));
        float32x4_t dphi1 = vfmaq_f32(vone, val, vsubq_f32(dsilu1, vone));
        da0 = vmulq_f32(ds0, dphi0);
        da1 = vmulq_f32(ds1, dphi1);
        ga0 = vfmaq_f32(ga0, ds0, vmulq_f32(z0, vsubq_f32(sg0, vone)));
        ga1 = vfmaq_f32(ga1, ds1, vmulq_f32(z1, vsubq_f32(sg1, vone)));
      } else {
        da0 = vmulq_f32(ds0, vfmaq_f32(sg0, sv0, vsubq_f32(vone, sg0)));
        da1 = vmulq_f32(ds1, vfmaq_f32(sg1, sv1, vsubq_f32(vone, sg1)));
      }
      vst1q_f32(dac + i, da0);
      vst1q_f32(dac + i + 4, da1);
      gb0 = vaddq_f32(gb0, da0);
      gb1 = vaddq_f32(gb1, da1);
    }
    float gws = vaddvq_f32(vaddq_f32(gw0, gw1));
    float gbs = vaddvq_f32(vaddq_f32(gb0, gb1));
    float gas = vaddvq_f32(vaddq_f32(ga0, ga1));
    float gbgs = vaddvq_f32(vaddq_f32(gbg0, gbg1));
    float ggbs = vaddvq_f32(vaddq_f32(ggb0, ggb1));
#else
    float gws = 0.0f, gbs = 0.0f, gas = 0.0f, gbgs = 0.0f, ggbs = 0.0f;
#endif
    for (; i < B; ++i) {
      const float de = d_eta[i];
      gws += hdc[i] * de;
      float dh = de * wc_drop;
      if (do_drop && (((mcol[i >> 3] >> (i & 7)) & 1u) == 0u)) dh = 0.0f;
      dhc[i] = dh;
      const float sg = sgc[i];
      const float sv = sc[i];
      float ds = dh;
      if (has_film) {
        const float gv = gc[i];
        dgc[i] = dh * sv * (1.0f - gv * gv);
        dbc[i] = dh;
        ds = dh * (1.0f + gv);
      }
      float da;
      if (use_glu) {
        const float z = zc[i];
        const float a_v = use_pa ? (z + al * z * (sg - 1.0f)) : (z * sg);
        const float dsilu = sg + (z * sg) * (1.0f - sg);
        const float dphi = use_pa ? (1.0f + al * (dsilu - 1.0f)) : dsilu;
        const float gl = glc[i];
        const float sgg = sglc[i];
        const float silu_g = gl * sgg;
        const float dsilu_g = sgg + silu_g * (1.0f - sgg);
        da = ds * (om_mu * dphi + mu * silu_g);
        const float dg = ds * mu * z * dsilu_g;
        dglc[i] = dg;
        gbgs += dg;
        if (use_pa) gas += ds * om_mu * z * (sg - 1.0f);
        ggbs += ds * (silu_g * z - a_v) * dmu;
      } else if (use_pa) {
        const float z = zc[i];
        const float dsilu = sg + (z * sg) * (1.0f - sg);
        da = ds * (1.0f + al * (dsilu - 1.0f));
        gas += ds * z * (sg - 1.0f);
      } else {
        da = ds * (sg + sv * (1.0f - sg));
      }
      dac[i] = da;
      gbs += da;
    }
    gw_out_acc[c] += gws * inv_sqrt_H;
    gb_last_acc[c] += gbs;
    if (ga_last_acc && use_pa) ga_last_acc[c] += gas;
    if (use_glu) {
      if (gbg_last_acc) gbg_last_acc[c] += gbgs;
      if (ggb_last_acc) ggb_last_acc[c] += ggbs;
    }
  }
}

// General (out_dim > 1) fused Drop + FiLM + SiLU/SwiGLU backward (dH_last already in dst_dh from GEMM)
static inline void train_fused_drop_film_silu_bwd_general(
    float* __restrict__ dh_inout, int dh_ld,
    const float* __restrict__ sig_last, int sig_ld,
    const float* __restrict__ s_last, int s_ld,
    const float* __restrict__ gamma_b, int g_ld,
    const uint8_t* __restrict__ mask_last, int mask_col_bytes,
    bool do_drop, float inv_keep,
    float* __restrict__ dst_da, int da_ld,
    float* __restrict__ dst_dctx, int dctx_ld,
    float* __restrict__ gb_last_acc,
    int B, int H,
    const float* __restrict__ z_last = nullptr, int z_ld = 0,
    const float* __restrict__ alpha_h = nullptr,
    float* __restrict__ ga_last_acc = nullptr,
    const float* __restrict__ g_last = nullptr, int gl_ld = 0,
    const float* __restrict__ sig_g_last = nullptr, int sgl_ld = 0,
    const float* __restrict__ glu_beta_h = nullptr,
    float* __restrict__ dst_dg = nullptr, int dg_ld = 0,
    float* __restrict__ gbg_last_acc = nullptr,
    float* __restrict__ ggb_last_acc = nullptr) noexcept {
  const bool has_film = (gamma_b != nullptr);
  const bool use_pa = (alpha_h != nullptr && z_last != nullptr);
  const bool use_glu = (g_last != nullptr && sig_g_last != nullptr && glu_beta_h != nullptr &&
                        dst_dg != nullptr && z_last != nullptr);
#if defined(__aarch64__)
  const float32x4_t vone = vdupq_n_f32(1.0f);
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  const float32x4_t vinv = vdupq_n_f32(inv_keep);
  const uint32x4_t kBit03 = {1u, 2u, 4u, 8u};
  const uint32x4_t kBit47 = {16u, 32u, 64u, 128u};
#endif
  for (int c = 0; c < H; ++c) {
    float* __restrict__ dhc = dh_inout + static_cast<size_t>(c) * static_cast<size_t>(dh_ld);
    const float* __restrict__ sgc = sig_last + static_cast<size_t>(c) * static_cast<size_t>(sig_ld);
    const float* __restrict__ sc = s_last + static_cast<size_t>(c) * static_cast<size_t>(s_ld);
    const float* __restrict__ zc = (use_pa || use_glu) ? (z_last + static_cast<size_t>(c) * static_cast<size_t>(z_ld)) : nullptr;
    const float al = use_pa ? alpha_h[c] : 1.0f;
    const float* __restrict__ glc = use_glu ? (g_last + static_cast<size_t>(c) * static_cast<size_t>(gl_ld)) : nullptr;
    const float* __restrict__ sglc = use_glu ? (sig_g_last + static_cast<size_t>(c) * static_cast<size_t>(sgl_ld)) : nullptr;
    float* __restrict__ dglc = use_glu ? (dst_dg + static_cast<size_t>(c) * static_cast<size_t>(dg_ld)) : nullptr;
    const float mu = use_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta_h[c], -10.0f, 10.0f)))) : 0.0f;
    const float om_mu = 1.0f - mu;
    const float dmu = mu * om_mu;
    float* __restrict__ dac = dst_da + static_cast<size_t>(c) * static_cast<size_t>(da_ld);
    const float* __restrict__ gc = has_film ? (gamma_b + static_cast<size_t>(c) * static_cast<size_t>(g_ld)) : nullptr;
    float* __restrict__ dgc = has_film ? (dst_dctx + static_cast<size_t>(c) * static_cast<size_t>(dctx_ld)) : nullptr;
    float* __restrict__ dbc = has_film ? (dst_dctx + static_cast<size_t>(H + c) * static_cast<size_t>(dctx_ld)) : nullptr;
    const uint8_t* __restrict__ mcol = do_drop ? (mask_last + static_cast<size_t>(c) * static_cast<size_t>(mask_col_bytes)) : nullptr;
    int i = 0;
#if defined(__aarch64__)
    float32x4_t gb0 = vzero, gb1 = vzero;
    float32x4_t ga0 = vzero, ga1 = vzero;
    float32x4_t gbg0 = vzero, gbg1 = vzero;
    float32x4_t ggb0 = vzero, ggb1 = vzero;
    const float32x4_t val = vdupq_n_f32(al);
    const float32x4_t vmu = vdupq_n_f32(mu);
    const float32x4_t vom_mu = vdupq_n_f32(om_mu);
    const float32x4_t vdmu = vdupq_n_f32(dmu);
    for (; i + 7 < B; i += 8) {
      float32x4_t dh0 = vld1q_f32(dhc + i);
      float32x4_t dh1 = vld1q_f32(dhc + i + 4);
      if (do_drop) {
        uint32x4_t vb = vdupq_n_u32(static_cast<uint32_t>(mcol[i >> 3]));
        uint32x4_t m0 = vtstq_u32(vb, kBit03);
        uint32x4_t m1 = vtstq_u32(vb, kBit47);
        dh0 = vreinterpretq_f32_u32(vandq_u32(m0, vreinterpretq_u32_f32(vmulq_f32(dh0, vinv))));
        dh1 = vreinterpretq_f32_u32(vandq_u32(m1, vreinterpretq_u32_f32(vmulq_f32(dh1, vinv))));
        vst1q_f32(dhc + i, dh0);
        vst1q_f32(dhc + i + 4, dh1);
      }
      float32x4_t sg0 = vld1q_f32(sgc + i);
      float32x4_t sg1 = vld1q_f32(sgc + i + 4);
      float32x4_t sv0 = vld1q_f32(sc + i);
      float32x4_t sv1 = vld1q_f32(sc + i + 4);
      float32x4_t ds0 = dh0, ds1 = dh1;
      if (has_film) {
        float32x4_t gv0 = vld1q_f32(gc + i);
        float32x4_t gv1 = vld1q_f32(gc + i + 4);
        vst1q_f32(dgc + i, vmulq_f32(vmulq_f32(dh0, sv0), vfmsq_f32(vone, gv0, gv0)));
        vst1q_f32(dgc + i + 4, vmulq_f32(vmulq_f32(dh1, sv1), vfmsq_f32(vone, gv1, gv1)));
        vst1q_f32(dbc + i, dh0);
        vst1q_f32(dbc + i + 4, dh1);
        ds0 = vmulq_f32(dh0, vaddq_f32(vone, gv0));
        ds1 = vmulq_f32(dh1, vaddq_f32(vone, gv1));
      }
      float32x4_t da0, da1;
      if (use_glu) {
        float32x4_t z0 = vld1q_f32(zc + i);
        float32x4_t z1 = vld1q_f32(zc + i + 4);
        float32x4_t silu0 = vmulq_f32(z0, sg0);
        float32x4_t silu1 = vmulq_f32(z1, sg1);
        float32x4_t av0 = use_pa ? vfmaq_f32(z0, val, vmulq_f32(z0, vsubq_f32(sg0, vone))) : silu0;
        float32x4_t av1 = use_pa ? vfmaq_f32(z1, val, vmulq_f32(z1, vsubq_f32(sg1, vone))) : silu1;
        float32x4_t dsilu0 = vfmaq_f32(sg0, silu0, vsubq_f32(vone, sg0));
        float32x4_t dsilu1 = vfmaq_f32(sg1, silu1, vsubq_f32(vone, sg1));
        float32x4_t dphi0 = use_pa ? vfmaq_f32(vone, val, vsubq_f32(dsilu0, vone)) : dsilu0;
        float32x4_t dphi1 = use_pa ? vfmaq_f32(vone, val, vsubq_f32(dsilu1, vone)) : dsilu1;
        float32x4_t gl0 = vld1q_f32(glc + i);
        float32x4_t gl1 = vld1q_f32(glc + i + 4);
        float32x4_t sgg0 = vld1q_f32(sglc + i);
        float32x4_t sgg1 = vld1q_f32(sglc + i + 4);
        float32x4_t silug0 = vmulq_f32(gl0, sgg0);
        float32x4_t silug1 = vmulq_f32(gl1, sgg1);
        float32x4_t dsilug0 = vfmaq_f32(sgg0, silug0, vsubq_f32(vone, sgg0));
        float32x4_t dsilug1 = vfmaq_f32(sgg1, silug1, vsubq_f32(vone, sgg1));
        da0 = vmulq_f32(ds0, vfmaq_f32(vmulq_f32(vom_mu, dphi0), vmu, silug0));
        da1 = vmulq_f32(ds1, vfmaq_f32(vmulq_f32(vom_mu, dphi1), vmu, silug1));
        float32x4_t dg0 = vmulq_f32(vmulq_f32(ds0, vmu), vmulq_f32(z0, dsilug0));
        float32x4_t dg1 = vmulq_f32(vmulq_f32(ds1, vmu), vmulq_f32(z1, dsilug1));
        vst1q_f32(dglc + i, dg0);
        vst1q_f32(dglc + i + 4, dg1);
        gbg0 = vaddq_f32(gbg0, dg0);
        gbg1 = vaddq_f32(gbg1, dg1);
        if (use_pa) {
          ga0 = vfmaq_f32(ga0, vmulq_f32(ds0, vom_mu), vmulq_f32(z0, vsubq_f32(sg0, vone)));
          ga1 = vfmaq_f32(ga1, vmulq_f32(ds1, vom_mu), vmulq_f32(z1, vsubq_f32(sg1, vone)));
        }
        ggb0 = vfmaq_f32(ggb0, vmulq_f32(ds0, vdmu), vsubq_f32(vmulq_f32(silug0, z0), av0));
        ggb1 = vfmaq_f32(ggb1, vmulq_f32(ds1, vdmu), vsubq_f32(vmulq_f32(silug1, z1), av1));
      } else if (use_pa) {
        float32x4_t z0 = vld1q_f32(zc + i);
        float32x4_t z1 = vld1q_f32(zc + i + 4);
        float32x4_t silu0 = vmulq_f32(z0, sg0);
        float32x4_t silu1 = vmulq_f32(z1, sg1);
        float32x4_t dsilu0 = vfmaq_f32(sg0, silu0, vsubq_f32(vone, sg0));
        float32x4_t dsilu1 = vfmaq_f32(sg1, silu1, vsubq_f32(vone, sg1));
        float32x4_t dphi0 = vfmaq_f32(vone, val, vsubq_f32(dsilu0, vone));
        float32x4_t dphi1 = vfmaq_f32(vone, val, vsubq_f32(dsilu1, vone));
        da0 = vmulq_f32(ds0, dphi0);
        da1 = vmulq_f32(ds1, dphi1);
        ga0 = vfmaq_f32(ga0, ds0, vmulq_f32(z0, vsubq_f32(sg0, vone)));
        ga1 = vfmaq_f32(ga1, ds1, vmulq_f32(z1, vsubq_f32(sg1, vone)));
      } else {
        da0 = vmulq_f32(ds0, vfmaq_f32(sg0, sv0, vsubq_f32(vone, sg0)));
        da1 = vmulq_f32(ds1, vfmaq_f32(sg1, sv1, vsubq_f32(vone, sg1)));
      }
      vst1q_f32(dac + i, da0);
      vst1q_f32(dac + i + 4, da1);
      gb0 = vaddq_f32(gb0, da0);
      gb1 = vaddq_f32(gb1, da1);
    }
    float gbs = vaddvq_f32(vaddq_f32(gb0, gb1));
    float gas = vaddvq_f32(vaddq_f32(ga0, ga1));
    float gbgs = vaddvq_f32(vaddq_f32(gbg0, gbg1));
    float ggbs = vaddvq_f32(vaddq_f32(ggb0, ggb1));
#else
    float gbs = 0.0f, gas = 0.0f, gbgs = 0.0f, ggbs = 0.0f;
#endif
    for (; i < B; ++i) {
      float dh = dhc[i];
      if (do_drop) {
        dh = (((mcol[i >> 3] >> (i & 7)) & 1u) != 0u) ? (dh * inv_keep) : 0.0f;
        dhc[i] = dh;
      }
      const float sg = sgc[i];
      const float sv = sc[i];
      float ds = dh;
      if (has_film) {
        const float gv = gc[i];
        dgc[i] = dh * sv * (1.0f - gv * gv);
        dbc[i] = dh;
        ds = dh * (1.0f + gv);
      }
      float da;
      if (use_glu) {
        const float z = zc[i];
        const float a_v = use_pa ? (z + al * z * (sg - 1.0f)) : (z * sg);
        const float dsilu = sg + (z * sg) * (1.0f - sg);
        const float dphi = use_pa ? (1.0f + al * (dsilu - 1.0f)) : dsilu;
        const float gl = glc[i];
        const float sgg = sglc[i];
        const float silu_g = gl * sgg;
        const float dsilu_g = sgg + silu_g * (1.0f - sgg);
        da = ds * (om_mu * dphi + mu * silu_g);
        const float dg = ds * mu * z * dsilu_g;
        dglc[i] = dg;
        gbgs += dg;
        if (use_pa) gas += ds * om_mu * z * (sg - 1.0f);
        ggbs += ds * (silu_g * z - a_v) * dmu;
      } else if (use_pa) {
        const float z = zc[i];
        const float dsilu = sg + (z * sg) * (1.0f - sg);
        da = ds * (1.0f + al * (dsilu - 1.0f));
        gas += ds * z * (sg - 1.0f);
      } else {
        da = ds * (sg + sv * (1.0f - sg));
      }
      dac[i] = da;
      gbs += da;
    }
    gb_last_acc[c] += gbs;
    if (ga_last_acc && use_pa) ga_last_acc[c] += gas;
    if (use_glu) {
      if (gbg_last_acc) gbg_last_acc[c] += gbgs;
      if (ggb_last_acc) ggb_last_acc[c] += ggbs;
    }
  }
}

// L1-tiled fused RMSNorm + R-adapter + Drop(1-bit mask) + Skip(0.5*dH_next) + SiLU/SwiGLU backward
// Note: dhn_inout is overwritten in-place with g_yn; dst_dh may alias dh_next (safe: elementwise read-then-write).
static inline void train_fused_rmsnorm_r_drop_skip_silu_bwd(
    float* __restrict__ dhn_inout, int dhn_ld,
    const float* __restrict__ h_cur, int h_ld,
    const float* __restrict__ prev_h_for_s, int prev_h_ld, // nullptr for L1 (s1=h1), H1 for L2 (s2=H2-0.5*H1)
    const float* __restrict__ sig_cur, int sig_ld,
    const float* __restrict__ dh_next, int dhnx_ld,
    const float* __restrict__ rms_inv,
    const float* __restrict__ r_k,
    const uint8_t* __restrict__ mask_cur, int mask_col_bytes,
    bool do_drop, float inv_keep,
    float* __restrict__ dst_dh, int dst_dh_ld, // nullptr for L1, may alias dh_next for L2
    float* __restrict__ dst_da, int dst_da_ld,
    float* __restrict__ gr_acc,
    float* __restrict__ gb_acc,
    int B, int H, float inv_H_f,
    const float* __restrict__ z_cur = nullptr, int z_ld = 0,
    const float* __restrict__ alpha_h = nullptr,
    float* __restrict__ ga_acc = nullptr,
    const float* __restrict__ g_cur = nullptr, int gc_ld = 0,
    const float* __restrict__ sig_g_cur = nullptr, int sgc_ld = 0,
    const float* __restrict__ glu_beta_h = nullptr,
    float* __restrict__ dst_dg = nullptr, int dg_ld = 0,
    float* __restrict__ gbg_acc = nullptr,
    float* __restrict__ ggb_acc = nullptr) noexcept {
  constexpr int kTile = 64;
  alignas(64) float ms[kTile];
#if defined(__aarch64__)
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  const float32x4_t vone = vdupq_n_f32(1.0f);
  const float32x4_t vhalf = vdupq_n_f32(0.5f);
  const float32x4_t vinv = vdupq_n_f32(inv_keep);
  const uint32x4_t kBit03 = {1u, 2u, 4u, 8u};
  const uint32x4_t kBit47 = {16u, 32u, 64u, 128u};
#endif

  for (int b0 = 0; b0 < B; b0 += kTile) {
    const int bt = std::min(kTile, B - b0);
    const float* __restrict__ ir_b = rms_inv + b0;
    const int byte_off = b0 >> 3;
    std::memset(ms, 0, static_cast<size_t>(bt) * sizeof(float));

    // Pass 1: R-adapter + drop mask + ms accumulation (writes g_yn in-place to dhn_inout, hot in L1!)
    for (int c = 0; c < H; ++c) {
      const float rv = r_k[c];
      float* __restrict__ dhnc = dhn_inout + static_cast<size_t>(c) * static_cast<size_t>(dhn_ld) + b0;
      const float* __restrict__ hc = h_cur + static_cast<size_t>(c) * static_cast<size_t>(h_ld) + b0;
      const uint8_t* __restrict__ mcol = do_drop ? (mask_cur + static_cast<size_t>(c) * static_cast<size_t>(mask_col_bytes) + byte_off) : nullptr;
      int t = 0;
#if defined(__aarch64__)
      float32x4_t gr0 = vzero, gr1 = vzero;
      const float32x4_t vrv = vdupq_n_f32(rv);
      if (!do_drop) {
        for (; t + 7 < bt; t += 8) {
          float32x4_t dv0 = vld1q_f32(dhnc + t);
          float32x4_t dv1 = vld1q_f32(dhnc + t + 4);
          float32x4_t yn0 = vmulq_f32(vld1q_f32(hc + t), vld1q_f32(ir_b + t));
          float32x4_t yn1 = vmulq_f32(vld1q_f32(hc + t + 4), vld1q_f32(ir_b + t + 4));
          gr0 = vfmaq_f32(gr0, dv0, yn0);
          gr1 = vfmaq_f32(gr1, dv1, yn1);
          float32x4_t gy0 = vmulq_f32(dv0, vrv);
          float32x4_t gy1 = vmulq_f32(dv1, vrv);
          vst1q_f32(dhnc + t, gy0);
          vst1q_f32(dhnc + t + 4, gy1);
          vst1q_f32(ms + t, vfmaq_f32(vld1q_f32(ms + t), gy0, yn0));
          vst1q_f32(ms + t + 4, vfmaq_f32(vld1q_f32(ms + t + 4), gy1, yn1));
        }
      } else {
        for (; t + 7 < bt; t += 8) {
          uint32x4_t vb = vdupq_n_u32(static_cast<uint32_t>(mcol[t >> 3]));
          float32x4_t ds0 = vreinterpretq_f32_u32(vandq_u32(vtstq_u32(vb, kBit03), vreinterpretq_u32_f32(vinv)));
          float32x4_t ds1 = vreinterpretq_f32_u32(vandq_u32(vtstq_u32(vb, kBit47), vreinterpretq_u32_f32(vinv)));
          float32x4_t dv0 = vld1q_f32(dhnc + t);
          float32x4_t dv1 = vld1q_f32(dhnc + t + 4);
          float32x4_t yn0 = vmulq_f32(vld1q_f32(hc + t), vld1q_f32(ir_b + t));
          float32x4_t yn1 = vmulq_f32(vld1q_f32(hc + t + 4), vld1q_f32(ir_b + t + 4));
          float32x4_t ynds0 = vmulq_f32(yn0, ds0);
          float32x4_t ynds1 = vmulq_f32(yn1, ds1);
          gr0 = vfmaq_f32(gr0, dv0, ynds0);
          gr1 = vfmaq_f32(gr1, dv1, ynds1);
          float32x4_t gy0 = vmulq_f32(vmulq_f32(dv0, vrv), ds0);
          float32x4_t gy1 = vmulq_f32(vmulq_f32(dv1, vrv), ds1);
          vst1q_f32(dhnc + t, gy0);
          vst1q_f32(dhnc + t + 4, gy1);
          vst1q_f32(ms + t, vfmaq_f32(vld1q_f32(ms + t), gy0, yn0));
          vst1q_f32(ms + t + 4, vfmaq_f32(vld1q_f32(ms + t + 4), gy1, yn1));
        }
      }
      float grs = vaddvq_f32(vaddq_f32(gr0, gr1));
#else
      float grs = 0.0f;
#endif
      for (; t < bt; ++t) {
        const float dv = dhnc[t];
        const float yn = hc[t] * ir_b[t];
        const float ds = do_drop ? ((((mcol[t >> 3] >> (t & 7)) & 1u) != 0u) ? inv_keep : 0.0f) : 1.0f;
        grs += dv * (yn * ds);
        const float gy = dv * rv * ds;
        dhnc[t] = gy;
        ms[t] += gy * yn;
      }
      gr_acc[c] += grs;
    }

    for (int t = 0; t < bt; ++t) ms[t] *= inv_H_f;

    // Pass 2: RMSNorm bwd + Skip(0.5*dH_next) + SiLU/SwiGLU bwd + grad_B (all buffers hot in L1!)
    const bool use_pa = (alpha_h != nullptr && z_cur != nullptr);
    const bool use_glu = (g_cur != nullptr && sig_g_cur != nullptr && glu_beta_h != nullptr &&
                          dst_dg != nullptr && z_cur != nullptr);
    for (int c = 0; c < H; ++c) {
      const float* __restrict__ gyc = dhn_inout + static_cast<size_t>(c) * static_cast<size_t>(dhn_ld) + b0;
      const float* __restrict__ hc = h_cur + static_cast<size_t>(c) * static_cast<size_t>(h_ld) + b0;
      const float* __restrict__ phc = prev_h_for_s ? (prev_h_for_s + static_cast<size_t>(c) * static_cast<size_t>(prev_h_ld) + b0) : nullptr;
      const float* __restrict__ sgc = sig_cur + static_cast<size_t>(c) * static_cast<size_t>(sig_ld) + b0;
      const float* __restrict__ zc = (use_pa || use_glu) ? (z_cur + static_cast<size_t>(c) * static_cast<size_t>(z_ld) + b0) : nullptr;
      const float al = use_pa ? alpha_h[c] : 1.0f;
      const float* __restrict__ glc = use_glu ? (g_cur + static_cast<size_t>(c) * static_cast<size_t>(gc_ld) + b0) : nullptr;
      const float* __restrict__ sglc = use_glu ? (sig_g_cur + static_cast<size_t>(c) * static_cast<size_t>(sgc_ld) + b0) : nullptr;
      float* __restrict__ out_dg = use_glu ? (dst_dg + static_cast<size_t>(c) * static_cast<size_t>(dg_ld) + b0) : nullptr;
      const float mu = use_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta_h[c], -10.0f, 10.0f)))) : 0.0f;
      const float om_mu = 1.0f - mu;
      const float dmu = mu * om_mu;
      const float* __restrict__ dnx = dh_next + static_cast<size_t>(c) * static_cast<size_t>(dhnx_ld) + b0;
      float* __restrict__ out_dh = dst_dh ? (dst_dh + static_cast<size_t>(c) * static_cast<size_t>(dst_dh_ld) + b0) : nullptr;
      float* __restrict__ out_da = dst_da + static_cast<size_t>(c) * static_cast<size_t>(dst_da_ld) + b0;
      int t = 0;
#if defined(__aarch64__)
      float32x4_t gb0 = vzero, gb1 = vzero;
      float32x4_t ga0 = vzero, ga1 = vzero;
      float32x4_t gbg0 = vzero, gbg1 = vzero;
      float32x4_t ggb0 = vzero, ggb1 = vzero;
      const float32x4_t val = vdupq_n_f32(al);
      const float32x4_t vmu = vdupq_n_f32(mu);
      const float32x4_t vom_mu = vdupq_n_f32(om_mu);
      const float32x4_t vdmu = vdupq_n_f32(dmu);
      for (; t + 7 < bt; t += 8) {
        float32x4_t ir0 = vld1q_f32(ir_b + t);
        float32x4_t ir1 = vld1q_f32(ir_b + t + 4);
        float32x4_t h0 = vld1q_f32(hc + t);
        float32x4_t h1 = vld1q_f32(hc + t + 4);
        float32x4_t yn0 = vmulq_f32(h0, ir0);
        float32x4_t yn1 = vmulq_f32(h1, ir1);
        float32x4_t dn0 = vmulq_f32(ir0, vfmsq_f32(vld1q_f32(gyc + t), yn0, vld1q_f32(ms + t)));
        float32x4_t dn1 = vmulq_f32(ir1, vfmsq_f32(vld1q_f32(gyc + t + 4), yn1, vld1q_f32(ms + t + 4)));
        float32x4_t dh0 = vfmaq_f32(dn0, vld1q_f32(dnx + t), vhalf);
        float32x4_t dh1 = vfmaq_f32(dn1, vld1q_f32(dnx + t + 4), vhalf);
        if (out_dh) {
          vst1q_f32(out_dh + t, dh0);
          vst1q_f32(out_dh + t + 4, dh1);
        }
        float32x4_t sg0 = vld1q_f32(sgc + t);
        float32x4_t sg1 = vld1q_f32(sgc + t + 4);
        float32x4_t da0, da1;
        if (use_glu) {
          float32x4_t z0 = vld1q_f32(zc + t);
          float32x4_t z1 = vld1q_f32(zc + t + 4);
          float32x4_t silu0 = vmulq_f32(z0, sg0);
          float32x4_t silu1 = vmulq_f32(z1, sg1);
          float32x4_t av0 = use_pa ? vfmaq_f32(z0, val, vmulq_f32(z0, vsubq_f32(sg0, vone))) : silu0;
          float32x4_t av1 = use_pa ? vfmaq_f32(z1, val, vmulq_f32(z1, vsubq_f32(sg1, vone))) : silu1;
          float32x4_t dsilu0 = vfmaq_f32(sg0, silu0, vsubq_f32(vone, sg0));
          float32x4_t dsilu1 = vfmaq_f32(sg1, silu1, vsubq_f32(vone, sg1));
          float32x4_t dphi0 = use_pa ? vfmaq_f32(vone, val, vsubq_f32(dsilu0, vone)) : dsilu0;
          float32x4_t dphi1 = use_pa ? vfmaq_f32(vone, val, vsubq_f32(dsilu1, vone)) : dsilu1;
          float32x4_t gl0 = vld1q_f32(glc + t);
          float32x4_t gl1 = vld1q_f32(glc + t + 4);
          float32x4_t sgg0 = vld1q_f32(sglc + t);
          float32x4_t sgg1 = vld1q_f32(sglc + t + 4);
          float32x4_t silug0 = vmulq_f32(gl0, sgg0);
          float32x4_t silug1 = vmulq_f32(gl1, sgg1);
          float32x4_t dsilug0 = vfmaq_f32(sgg0, silug0, vsubq_f32(vone, sgg0));
          float32x4_t dsilug1 = vfmaq_f32(sgg1, silug1, vsubq_f32(vone, sgg1));
          da0 = vmulq_f32(dh0, vfmaq_f32(vmulq_f32(vom_mu, dphi0), vmu, silug0));
          da1 = vmulq_f32(dh1, vfmaq_f32(vmulq_f32(vom_mu, dphi1), vmu, silug1));
          float32x4_t dg0 = vmulq_f32(vmulq_f32(dh0, vmu), vmulq_f32(z0, dsilug0));
          float32x4_t dg1 = vmulq_f32(vmulq_f32(dh1, vmu), vmulq_f32(z1, dsilug1));
          vst1q_f32(out_dg + t, dg0);
          vst1q_f32(out_dg + t + 4, dg1);
          gbg0 = vaddq_f32(gbg0, dg0);
          gbg1 = vaddq_f32(gbg1, dg1);
          if (use_pa) {
            ga0 = vfmaq_f32(ga0, vmulq_f32(dh0, vom_mu), vmulq_f32(z0, vsubq_f32(sg0, vone)));
            ga1 = vfmaq_f32(ga1, vmulq_f32(dh1, vom_mu), vmulq_f32(z1, vsubq_f32(sg1, vone)));
          }
          ggb0 = vfmaq_f32(ggb0, vmulq_f32(dh0, vdmu), vsubq_f32(vmulq_f32(silug0, z0), av0));
          ggb1 = vfmaq_f32(ggb1, vmulq_f32(dh1, vdmu), vsubq_f32(vmulq_f32(silug1, z1), av1));
        } else if (use_pa) {
          float32x4_t z0 = vld1q_f32(zc + t);
          float32x4_t z1 = vld1q_f32(zc + t + 4);
          float32x4_t silu0 = vmulq_f32(z0, sg0);
          float32x4_t silu1 = vmulq_f32(z1, sg1);
          float32x4_t dsilu0 = vfmaq_f32(sg0, silu0, vsubq_f32(vone, sg0));
          float32x4_t dsilu1 = vfmaq_f32(sg1, silu1, vsubq_f32(vone, sg1));
          float32x4_t dphi0 = vfmaq_f32(vone, val, vsubq_f32(dsilu0, vone));
          float32x4_t dphi1 = vfmaq_f32(vone, val, vsubq_f32(dsilu1, vone));
          da0 = vmulq_f32(dh0, dphi0);
          da1 = vmulq_f32(dh1, dphi1);
          ga0 = vfmaq_f32(ga0, dh0, vmulq_f32(z0, vsubq_f32(sg0, vone)));
          ga1 = vfmaq_f32(ga1, dh1, vmulq_f32(z1, vsubq_f32(sg1, vone)));
        } else {
          float32x4_t s0 = phc ? vfmsq_f32(h0, vld1q_f32(phc + t), vhalf) : h0;
          float32x4_t s1 = phc ? vfmsq_f32(h1, vld1q_f32(phc + t + 4), vhalf) : h1;
          da0 = vmulq_f32(dh0, vfmaq_f32(sg0, s0, vsubq_f32(vone, sg0)));
          da1 = vmulq_f32(dh1, vfmaq_f32(sg1, s1, vsubq_f32(vone, sg1)));
        }
        vst1q_f32(out_da + t, da0);
        vst1q_f32(out_da + t + 4, da1);
        gb0 = vaddq_f32(gb0, da0);
        gb1 = vaddq_f32(gb1, da1);
      }
      float gbs = vaddvq_f32(vaddq_f32(gb0, gb1));
      float gas = vaddvq_f32(vaddq_f32(ga0, ga1));
      float gbgs = vaddvq_f32(vaddq_f32(gbg0, gbg1));
      float ggbs = vaddvq_f32(vaddq_f32(ggb0, ggb1));
#else
      float gbs = 0.0f, gas = 0.0f, gbgs = 0.0f, ggbs = 0.0f;
#endif
      for (; t < bt; ++t) {
        const float ir = ir_b[t];
        const float hv = hc[t];
        const float yn = hv * ir;
        const float dnorm = ir * (gyc[t] - yn * ms[t]);
        const float dh = dnorm + 0.5f * dnx[t];
        if (out_dh) out_dh[t] = dh;
        const float sg = sgc[t];
        float da;
        if (use_glu) {
          const float z = zc[t];
          const float a_v = use_pa ? (z + al * z * (sg - 1.0f)) : (z * sg);
          const float dsilu = sg + (z * sg) * (1.0f - sg);
          const float dphi = use_pa ? (1.0f + al * (dsilu - 1.0f)) : dsilu;
          const float gl = glc[t];
          const float sgg = sglc[t];
          const float silu_g = gl * sgg;
          const float dsilu_g = sgg + silu_g * (1.0f - sgg);
          da = dh * (om_mu * dphi + mu * silu_g);
          const float dg = dh * mu * z * dsilu_g;
          out_dg[t] = dg;
          gbgs += dg;
          if (use_pa) gas += dh * om_mu * z * (sg - 1.0f);
          ggbs += dh * (silu_g * z - a_v) * dmu;
        } else if (use_pa) {
          const float z = zc[t];
          const float dsilu = sg + (z * sg) * (1.0f - sg);
          da = dh * (1.0f + al * (dsilu - 1.0f));
          gas += dh * z * (sg - 1.0f);
        } else {
          const float sv = phc ? (hv - 0.5f * phc[t]) : hv;
          da = dh * (sg + sv * (1.0f - sg));
        }
        out_da[t] = da;
        gbs += da;
      }
      gb_acc[c] += gbs;
      if (ga_acc && use_pa) ga_acc[c] += gas;
      if (use_glu) {
        if (gbg_acc) gbg_acc[c] += gbgs;
        if (ggb_acc) ggb_acc[c] += ggbs;
      }
    }
  }
}

// Register-fused Periodic backward for a single feature u (CS is ColMajor B x 2*k_freq, dpre is B x d_proj)
static inline void periodic_feature_bwd(const float* __restrict__ xp, int B, int k_freq, int d_proj,
                                        const float* __restrict__ CS_buf,
                                        const float* __restrict__ W_u,
                                        const float* __restrict__ dpre, int dpre_ld,
                                        float* __restrict__ grad_W_u,
                                        float* __restrict__ grad_om_row, int grad_om_stride,
                                        float* __restrict__ grad_cs_tmp) noexcept {
  constexpr float kTwoPi = static_cast<float>(2.0 * math::kPi);
  const int two_kf = 2 * k_freq;
  if (d_proj == 4) {
    const float* __restrict__ p0 = dpre;
    const float* __restrict__ p1 = dpre + static_cast<size_t>(dpre_ld);
    const float* __restrict__ p2 = dpre + static_cast<size_t>(2) * static_cast<size_t>(dpre_ld);
    const float* __restrict__ p3 = dpre + static_cast<size_t>(3) * static_cast<size_t>(dpre_ld);
    for (int r = 0; r < two_kf; ++r) {
      const float* __restrict__ cs = CS_buf + static_cast<size_t>(r) * static_cast<size_t>(B);
      int bi = 0;
#if defined(__aarch64__)
      float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
      float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
      for (; bi + 3 < B; bi += 4) {
        float32x4_t z = vld1q_f32(cs + bi);
        a0 = vfmaq_f32(a0, z, vld1q_f32(p0 + bi));
        a1 = vfmaq_f32(a1, z, vld1q_f32(p1 + bi));
        a2 = vfmaq_f32(a2, z, vld1q_f32(p2 + bi));
        a3 = vfmaq_f32(a3, z, vld1q_f32(p3 + bi));
      }
      float d0 = vaddvq_f32(a0), d1 = vaddvq_f32(a1), d2 = vaddvq_f32(a2), d3 = vaddvq_f32(a3);
#else
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#endif
      for (; bi < B; ++bi) {
        const float z = cs[bi];
        d0 += z * p0[bi]; d1 += z * p1[bi]; d2 += z * p2[bi]; d3 += z * p3[bi];
      }
      grad_W_u[r] = d0;
      grad_W_u[two_kf + r] = d1;
      grad_W_u[2 * two_kf + r] = d2;
      grad_W_u[3 * two_kf + r] = d3;
    }
    for (int f = 0; f < k_freq; ++f) {
      const float wc0 = W_u[f], wc1 = W_u[two_kf + f], wc2 = W_u[2 * two_kf + f], wc3 = W_u[3 * two_kf + f];
      const float ws0 = W_u[k_freq + f], ws1 = W_u[two_kf + k_freq + f], ws2 = W_u[2 * two_kf + k_freq + f], ws3 = W_u[3 * two_kf + k_freq + f];
      const float* __restrict__ v_cos = CS_buf + static_cast<size_t>(f) * static_cast<size_t>(B);
      const float* __restrict__ v_sin = CS_buf + static_cast<size_t>(k_freq + f) * static_cast<size_t>(B);
      int bi = 0;
#if defined(__aarch64__)
      float32x4_t acc = vdupq_n_f32(0.0f);
      const float32x4_t vwc0 = vdupq_n_f32(wc0), vwc1 = vdupq_n_f32(wc1), vwc2 = vdupq_n_f32(wc2), vwc3 = vdupq_n_f32(wc3);
      const float32x4_t vws0 = vdupq_n_f32(ws0), vws1 = vdupq_n_f32(ws1), vws2 = vdupq_n_f32(ws2), vws3 = vdupq_n_f32(ws3);
      for (; bi + 3 < B; bi += 4) {
        float32x4_t u0 = vld1q_f32(p0 + bi), u1 = vld1q_f32(p1 + bi);
        float32x4_t u2 = vld1q_f32(p2 + bi), u3 = vld1q_f32(p3 + bi);
        float32x4_t gc = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vwc0, u0), vwc1, u1), vwc2, u2), vwc3, u3);
        float32x4_t gs = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vws0, u0), vws1, u1), vws2, u2), vws3, u3);
        float32x4_t gth = vfmsq_f32(vmulq_f32(gs, vld1q_f32(v_cos + bi)), gc, vld1q_f32(v_sin + bi));
        acc = vfmaq_f32(acc, vld1q_f32(xp + bi), gth);
      }
      float sum_om = vaddvq_f32(acc);
#else
      float sum_om = 0.0f;
#endif
      for (; bi < B; ++bi) {
        const float u0 = p0[bi], u1 = p1[bi], u2 = p2[bi], u3 = p3[bi];
        const float gc = wc0 * u0 + wc1 * u1 + wc2 * u2 + wc3 * u3;
        const float gs = ws0 * u0 + ws1 * u1 + ws2 * u2 + ws3 * u3;
        sum_om += xp[bi] * (gs * v_cos[bi] - gc * v_sin[bi]);
      }
      grad_om_row[static_cast<size_t>(f) * static_cast<size_t>(grad_om_stride)] = kTwoPi * sum_om;
    }
  } else if (d_proj == 2) {
    const float* __restrict__ p0 = dpre;
    const float* __restrict__ p1 = dpre + static_cast<size_t>(dpre_ld);
    for (int r = 0; r < two_kf; ++r) {
      const float* __restrict__ cs = CS_buf + static_cast<size_t>(r) * static_cast<size_t>(B);
      int bi = 0;
#if defined(__aarch64__)
      float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
      for (; bi + 3 < B; bi += 4) {
        float32x4_t z = vld1q_f32(cs + bi);
        a0 = vfmaq_f32(a0, z, vld1q_f32(p0 + bi));
        a1 = vfmaq_f32(a1, z, vld1q_f32(p1 + bi));
      }
      float d0 = vaddvq_f32(a0), d1 = vaddvq_f32(a1);
#else
      float d0 = 0.0f, d1 = 0.0f;
#endif
      for (; bi < B; ++bi) { const float z = cs[bi]; d0 += z * p0[bi]; d1 += z * p1[bi]; }
      grad_W_u[r] = d0;
      grad_W_u[two_kf + r] = d1;
    }
    for (int f = 0; f < k_freq; ++f) {
      const float wc0 = W_u[f], wc1 = W_u[two_kf + f];
      const float ws0 = W_u[k_freq + f], ws1 = W_u[two_kf + k_freq + f];
      const float* __restrict__ v_cos = CS_buf + static_cast<size_t>(f) * static_cast<size_t>(B);
      const float* __restrict__ v_sin = CS_buf + static_cast<size_t>(k_freq + f) * static_cast<size_t>(B);
      float sum_om = 0.0f;
      for (int bi = 0; bi < B; ++bi) {
        const float u0 = p0[bi], u1 = p1[bi];
        const float gc = wc0 * u0 + wc1 * u1;
        const float gs = ws0 * u0 + ws1 * u1;
        sum_om += xp[bi] * (gs * v_cos[bi] - gc * v_sin[bi]);
      }
      grad_om_row[static_cast<size_t>(f) * static_cast<size_t>(grad_om_stride)] = kTwoPi * sum_om;
    }
  } else {
    math::gemm_f32_raw(true, false, two_kf, d_proj, B,
                       CS_buf, B, dpre, dpre_ld,
                       grad_W_u, two_kf, 1.0f, 0.0f);
    math::gemm_f32_raw(false, true, B, two_kf, d_proj,
                       dpre, dpre_ld, W_u, two_kf,
                       grad_cs_tmp, B, 1.0f, 0.0f);
    for (int f = 0; f < k_freq; ++f) {
      const float* __restrict__ g_cos = grad_cs_tmp + static_cast<size_t>(f) * static_cast<size_t>(B);
      const float* __restrict__ g_sin = grad_cs_tmp + static_cast<size_t>(k_freq + f) * static_cast<size_t>(B);
      const float* __restrict__ v_cos = CS_buf + static_cast<size_t>(f) * static_cast<size_t>(B);
      const float* __restrict__ v_sin = CS_buf + static_cast<size_t>(k_freq + f) * static_cast<size_t>(B);
      float sum_om = 0.0f;
      for (int bi = 0; bi < B; ++bi) {
        sum_om += xp[bi] * (g_sin[bi] * v_cos[bi] - g_cos[bi] * v_sin[bi]);
      }
      grad_om_row[static_cast<size_t>(f) * static_cast<size_t>(grad_om_stride)] = kTwoPi * sum_om;
    }
  }
}

// Single-pass fused Clip + AdamW + EMA update over [0, sz)
static inline void adamw_ema_fused_update(float* __restrict__ vp,
                                          float* __restrict__ mp,
                                          float* __restrict__ wp,
                                          float* __restrict__ ep,
                                          const float* __restrict__ gp,
                                          int sz, float clip_sc,
                                          double lr_i, double beta1, double beta2, double eps,
                                          double b1c, double b2c, double wd_i,
                                          float ema_decay,
                                          bool do_clamp = false,
                                          float clamp_lo = -0.25f,
                                          float clamp_hi = 1.5f) noexcept {
  const float alpha = static_cast<float>(lr_i * std::sqrt(b2c) / std::max(1e-12, b1c));
  const float eps_scaled = static_cast<float>(eps * std::sqrt(b2c));
  const float b1 = static_cast<float>(beta1);
  const float omb1 = static_cast<float>(1.0 - beta1);
  const float b2 = static_cast<float>(beta2);
  const float omb2 = static_cast<float>(1.0 - beta2);
  const float wd_step = std::min(0.5f, static_cast<float>(lr_i * wd_i));
  const float one_m_wd = 1.0f - wd_step;
  const float one_m_ema = 1.0f - ema_decay;
  if (wd_step > 0.0f) {
    for (int i = 0; i < sz; ++i) {
      const float g = gp[i] * clip_sc;
      const float mv = b1 * mp[i] + omb1 * g;
      const float vv = b2 * wp[i] + omb2 * g * g;
      mp[i] = mv;
      wp[i] = vv;
      float nv = vp[i] * one_m_wd - alpha * mv / (std::sqrt(std::max(0.0f, vv)) + eps_scaled);
      if (do_clamp) nv = std::clamp(nv, clamp_lo, clamp_hi);
      vp[i] = nv;
      ep[i] = ema_decay * ep[i] + one_m_ema * nv;
    }
  } else {
    for (int i = 0; i < sz; ++i) {
      const float g = gp[i] * clip_sc;
      const float mv = b1 * mp[i] + omb1 * g;
      const float vv = b2 * wp[i] + omb2 * g * g;
      mp[i] = mv;
      wp[i] = vv;
      float nv = vp[i] - alpha * mv / (std::sqrt(std::max(0.0f, vv)) + eps_scaled);
      if (do_clamp) nv = std::clamp(nv, clamp_lo, clamp_hi);
      vp[i] = nv;
      ep[i] = ema_decay * ep[i] + one_m_ema * nv;
    }
  }
}

static inline void compute_sub_batch_plan(int B, int& n_sub, int& sub_step) noexcept {
  constexpr int kMaxSubB = 576;
  if (B <= kMaxSubB) {
    n_sub = 1;
    sub_step = B;
  } else {
    n_sub = (B + kMaxSubB - 1) / kMaxSubB;
    sub_step = (((B + n_sub - 1) / n_sub) + 63) & ~63;
  }
}

struct EpochShuffledData {
  bool use_xst_shuf = false;
  Eigen::MatrixXf X_st_shuf;  // n_tr x d_static ColMajor
  Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic> ple_m_shuf;  // n_tr x n_ple ColMajor
  Eigen::MatrixXf ple_f_shuf; // n_tr x n_ple ColMajor
  Eigen::MatrixXf X_per_shuf; // n_tr x n_per ColMajor
  Eigen::Matrix<uint16_t, Eigen::Dynamic, Eigen::Dynamic> cat_b_shuf;  // n_tr x n_cat ColMajor
  Eigen::MatrixXf C_ctx_shuf; // n_tr x d_ctx ColMajor (when use_film)
  std::vector<double> y_shuf;
  Eigen::MatrixXd base_shuf;  // n_tr x out_dim ColMajor
  std::vector<double> sw_shuf;

  void allocate(int n_tr, int d_static, int n_ple, int n_per, int n_cat,
                int d_ctx, int out_dim, bool use_film, bool has_sw) {
    use_xst_shuf = (d_static > 0) &&
                   (static_cast<size_t>(n_tr) * static_cast<size_t>(d_static) <= 100000000ULL);
    if (use_xst_shuf) X_st_shuf.resize(n_tr, d_static);
    if (n_ple > 0) {
      ple_m_shuf.resize(n_tr, n_ple);
      ple_f_shuf.resize(n_tr, n_ple);
    }
    if (n_per > 0) X_per_shuf.resize(n_tr, n_per);
    if (n_cat > 0) cat_b_shuf.resize(n_tr, n_cat);
    if (use_film && d_ctx > 0) C_ctx_shuf.resize(n_tr, d_ctx);
    y_shuf.resize(n_tr);
    base_shuf.resize(n_tr, out_dim);
    if (has_sw) sw_shuf.resize(n_tr);
  }

  void shuffle_from(const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& X_st_rm,
                    const Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& ple_m_rm,
                    const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& ple_f_rm,
                    const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& X_per_rm,
                    const Eigen::Matrix<uint16_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& cat_b_rm,
                    const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& C_ctx_rm,
                    const std::vector<double>& y_work, const Eigen::MatrixXd& base_work,
                    const double* sample_weight, const std::vector<int>& perm,
                    int d_static, int n_ple, int n_per, int n_cat, int d_ctx, int out_dim,
                    bool use_film, bool allow_par, int n_thr) {
    const int n_tr = static_cast<int>(perm.size());
    constexpr int kBlk = 64;
    const int n_blk = (n_tr + kBlk - 1) / kBlk;
    const int* pidx = perm.data();
    const bool par = allow_par && (n_thr > 1) && (n_blk >= 4) && (n_tr >= 2048);

#ifdef _OPENMP
#pragma omp parallel num_threads(n_thr) if (par)
#endif
    {
      std::vector<float> tmp_f;
      const int max_cols_f = std::max({use_xst_shuf ? d_static : 0, n_ple, n_per, use_film ? d_ctx : 0});
      if (max_cols_f > 0) tmp_f.resize(static_cast<size_t>(kBlk) * static_cast<size_t>(max_cols_f));
      std::vector<uint8_t> tmp_u8;
      if (n_ple > 0) tmp_u8.resize(static_cast<size_t>(kBlk) * static_cast<size_t>(n_ple));
      std::vector<uint16_t> tmp_u16;
      if (n_cat > 0) tmp_u16.resize(static_cast<size_t>(kBlk) * static_cast<size_t>(n_cat));

      auto gather_transpose_f = [&](const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& src,
                                    Eigen::MatrixXf& dst, int cols, int r0, int rn) {
        if (cols <= 0) return;
        const size_t row_bytes = static_cast<size_t>(cols) * sizeof(float);
        for (int t = 0; t < rn; ++t) {
          std::memcpy(tmp_f.data() + static_cast<size_t>(t) * static_cast<size_t>(cols),
                      src.data() + static_cast<size_t>(pidx[r0 + t]) * static_cast<size_t>(cols),
                      row_bytes);
        }
        float tile[8][8];
        for (int t0 = 0; t0 < rn; t0 += 8) {
          const int dt = std::min(8, rn - t0);
          for (int c0 = 0; c0 < cols; c0 += 8) {
            const int dc = std::min(8, cols - c0);
            for (int t = 0; t < dt; ++t) {
              const float* sr = tmp_f.data() + static_cast<size_t>(t0 + t) * static_cast<size_t>(cols) + c0;
              for (int c = 0; c < dc; ++c) tile[c][t] = sr[c];
            }
            for (int c = 0; c < dc; ++c) {
              float* dcol = dst.col(c0 + c).data() + r0 + t0;
              for (int t = 0; t < dt; ++t) dcol[t] = tile[c][t];
            }
          }
        }
      };

      auto gather_transpose_u8 = [&](const Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& src,
                                     Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic>& dst, int cols, int r0, int rn) {
        if (cols <= 0) return;
        const size_t row_bytes = static_cast<size_t>(cols);
        for (int t = 0; t < rn; ++t) {
          std::memcpy(tmp_u8.data() + static_cast<size_t>(t) * static_cast<size_t>(cols),
                      src.data() + static_cast<size_t>(pidx[r0 + t]) * static_cast<size_t>(cols),
                      row_bytes);
        }
        for (int c = 0; c < cols; ++c) {
          uint8_t* dcol = dst.col(c).data() + r0;
          for (int t = 0; t < rn; ++t) dcol[t] = tmp_u8[static_cast<size_t>(t) * static_cast<size_t>(cols) + c];
        }
      };

      auto gather_transpose_u16 = [&](const Eigen::Matrix<uint16_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& src,
                                      Eigen::Matrix<uint16_t, Eigen::Dynamic, Eigen::Dynamic>& dst, int cols, int r0, int rn) {
        if (cols <= 0) return;
        const size_t row_bytes = static_cast<size_t>(cols) * sizeof(uint16_t);
        for (int t = 0; t < rn; ++t) {
          std::memcpy(tmp_u16.data() + static_cast<size_t>(t) * static_cast<size_t>(cols),
                      src.data() + static_cast<size_t>(pidx[r0 + t]) * static_cast<size_t>(cols),
                      row_bytes);
        }
        for (int c = 0; c < cols; ++c) {
          uint16_t* dcol = dst.col(c).data() + r0;
          for (int t = 0; t < rn; ++t) dcol[t] = tmp_u16[static_cast<size_t>(t) * static_cast<size_t>(cols) + c];
        }
      };

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int blk = 0; blk < n_blk; ++blk) {
        const int r0 = blk * kBlk;
        const int rn = std::min(kBlk, n_tr - r0);
        if (use_xst_shuf) gather_transpose_f(X_st_rm, X_st_shuf, d_static, r0, rn);
        if (n_ple > 0) {
          gather_transpose_u8(ple_m_rm, ple_m_shuf, n_ple, r0, rn);
          gather_transpose_f(ple_f_rm, ple_f_shuf, n_ple, r0, rn);
        }
        if (n_per > 0) gather_transpose_f(X_per_rm, X_per_shuf, n_per, r0, rn);
        if (n_cat > 0) gather_transpose_u16(cat_b_rm, cat_b_shuf, n_cat, r0, rn);
        if (use_film && d_ctx > 0) gather_transpose_f(C_ctx_rm, C_ctx_shuf, d_ctx, r0, rn);
        for (int t = 0; t < rn; ++t) {
          const int r = pidx[r0 + t];
          y_shuf[r0 + t] = y_work[r];
          if (sample_weight) sw_shuf[r0 + t] = sample_weight[r];
        }
        for (int oc = 0; oc < out_dim; ++oc) {
          const double* bsrc = base_work.col(oc).data();
          double* bdst = base_shuf.col(oc).data() + r0;
          for (int t = 0; t < rn; ++t) bdst[t] = bsrc[pidx[r0 + t]];
        }
      }
    }
  }
};

struct alignas(128) KParThreadScratch {
  std::vector<float> H1, sig1, Z1, H1_drop;
  std::vector<float> H2, sig2, Z2, G2, sig_g2, H2_r3_drop;
  std::vector<float> S_last, sig_last, Z_last, G_last, sig_g_last, H_last_drop;
  std::vector<float> delta_a, delta_b, delta_g;
  std::vector<float> dCtx_sub;
  std::vector<float> W1_eff_tmp, grad_W1_eff_tmp;
  std::vector<float> Eta_tmp, dEta_tmp;
  std::vector<float> rms_inv1, rms_inv2;
  std::vector<uint8_t> mask1, mask2, mask3;
  std::vector<float> gb1_acc, gb2_acc, gb3_acc, gr2_acc, gr3_acc;
  std::vector<float> ga1_acc, ga2_acc, ga3_acc;
  std::vector<float> gbg2_acc, gbg3_acc, ggb2_acc, ggb3_acc;
  std::vector<float> col_dx;
  std::vector<float> per_th, per_pre, per_dpre, per_grad_cs;
  std::vector<float> ple_acc_pref, ple_acc_frac;
  std::vector<double> e_tmp;
  std::vector<double> loss_exp_buf;

  void allocate(int max_B, int max_sub_ld, int H, int d_in, int out_dim,
                int n_ple, int ple_bins, int k_ple_emb, int n_per, int k_freq, int d_proj,
                bool use_film, int n_layers, bool has_hid_drop, bool use_glu = false) {
    const size_t bh = static_cast<size_t>(max_sub_ld) * static_cast<size_t>(H);
    H1.resize(bh);
    sig1.resize(bh);
    Z1.resize(bh);
    H1_drop.resize(bh);
    if (n_layers >= 3) {
      H2.resize(bh);
      sig2.resize(bh);
      Z2.resize(bh);
      if (use_glu) {
        G2.resize(bh);
        sig_g2.resize(bh);
      }
      H2_r3_drop.resize(bh);
    }
    S_last.resize(bh);
    sig_last.resize(bh);
    Z_last.resize(bh);
    if (use_glu) {
      G_last.resize(bh);
      sig_g_last.resize(bh);
      delta_g.resize(bh);
    }
    H_last_drop.resize(bh);
    delta_a.resize(bh);
    delta_b.resize(bh);
    if (use_film) dCtx_sub.resize(static_cast<size_t>(max_sub_ld) * static_cast<size_t>(2 * H));
    W1_eff_tmp.resize(static_cast<size_t>(d_in) * static_cast<size_t>(H));
    grad_W1_eff_tmp.resize(static_cast<size_t>(d_in) * static_cast<size_t>(H));
    Eta_tmp.resize(static_cast<size_t>(max_sub_ld) * static_cast<size_t>(out_dim));
    dEta_tmp.resize(static_cast<size_t>(max_sub_ld) * static_cast<size_t>(out_dim));
    rms_inv1.resize(max_sub_ld);
    if (n_layers >= 3) rms_inv2.resize(max_sub_ld);
    if (has_hid_drop) {
      const size_t mb = static_cast<size_t>((max_sub_ld + 7) / 8) * static_cast<size_t>(H);
      mask1.resize(mb);
      mask2.resize(mb);
      if (n_layers >= 3) mask3.resize(mb);
    }
    gb1_acc.resize(H);
    gb2_acc.resize(H);
    gr2_acc.resize(H);
    ga1_acc.resize(H);
    ga2_acc.resize(H);
    if (use_glu) {
      gbg2_acc.resize(H);
      ggb2_acc.resize(H);
    }
    if (n_layers >= 3) {
      gb3_acc.resize(H);
      gr3_acc.resize(H);
      ga3_acc.resize(H);
      if (use_glu) {
        gbg3_acc.resize(H);
        ggb3_acc.resize(H);
      }
    }
    const int max_B_ld = (max_B + 3) & ~3;
    col_dx.resize(max_B_ld);
    if (n_per > 0) {
      per_th.resize(static_cast<size_t>(max_B) * static_cast<size_t>(k_freq));
      per_pre.resize(static_cast<size_t>(max_B) * static_cast<size_t>(d_proj));
      per_dpre.resize(static_cast<size_t>(max_B_ld) * static_cast<size_t>(d_proj));
      if (d_proj != 4 && d_proj != 2) {
        per_grad_cs.resize(static_cast<size_t>(max_B) * static_cast<size_t>(2 * k_freq));
      }
    }
    if (n_ple > 0) {
      ple_acc_pref.resize(static_cast<size_t>(ple_bins) * static_cast<size_t>(k_ple_emb));
      ple_acc_frac.resize(static_cast<size_t>(ple_bins) * static_cast<size_t>(k_ple_emb));
    }
    e_tmp.resize(out_dim);
    loss_exp_buf.resize(static_cast<size_t>(max_sub_ld) * static_cast<size_t>(out_dim));
  }
};

struct KParBatchWork {
  std::vector<float> X_in;        // max_B_ld * d_in
  std::vector<float> X_ple_sig;   // max_B_ld * (n_ple * k_ple_emb)
  std::vector<std::vector<float>> cache_CS; // n_per x (max_B * 2 * k_freq)
  std::vector<std::vector<float>> cache_Ps; // n_per x (max_B_ld * d_proj)
  std::vector<uint8_t> in_mask_tr; // ((max_B_ld + 7) / 8) * d_train
  std::vector<float> ple_pref, ple_beff;
  Eigen::MatrixXf W_ctx_pack;     // d_ctx x 2*H
  std::vector<float> Ctx_out;     // max_B_ld * 2*H
  std::vector<float> Gamma_b;     // max_B_ld * H

  // Per-k deterministic gradient outputs (enables 1T == 8T bitwise exactness + schedule(dynamic,1))
  std::vector<Eigen::MatrixXf> grad_W1_k;  // K x (d_in x H)
  std::vector<Eigen::VectorXf> grad_s_in_k; // K x d_in
  std::vector<Eigen::VectorXf> grad_alpha1_k, grad_alpha2_k, grad_alpha3_k; // K x H
  std::vector<Eigen::VectorXf> grad_glu_beta2_k, grad_glu_beta3_k;          // K x H
  std::vector<Eigen::MatrixXf> grad_W2_k;  // K x (H x H)
  std::vector<Eigen::MatrixXf> grad_W3_k;  // K x (H x H)
  std::vector<Eigen::MatrixXf> grad_W2_g_k; // K x (H x H)
  std::vector<Eigen::MatrixXf> grad_W3_g_k; // K x (H x H)
  std::vector<Eigen::MatrixXf> grad_ctx_k; // K x (d_ctx x 2*H)
  std::vector<std::vector<float>> dX_tr_k; // K x (max_B_ld * d_train)

  // Deterministic fixed-order norm2 reduction buffers
  std::vector<double> w1_col_n2, w2_col_n2, w3_col_n2, w2g_col_n2, w3g_col_n2;
  std::vector<double> ple_bias_n2, per_bias_n2, per_om_n2;

  void allocate(int max_B, int K, int H, int d_in, int d_train, int d_ctx,
                int n_ple, int ple_bins, int k_ple_emb, int n_per, int k_freq, int d_proj,
                bool use_film, int n_layers, bool has_in_drop, bool use_glu = false) {
    const int max_B_ld = (max_B + 3) & ~3;
    X_in.resize(static_cast<size_t>(max_B_ld) * static_cast<size_t>(std::max(1, d_in)));
    if (n_ple > 0) {
      X_ple_sig.resize(static_cast<size_t>(max_B_ld) * static_cast<size_t>(n_ple * k_ple_emb));
      ple_pref.resize(static_cast<size_t>(n_ple) * static_cast<size_t>((ple_bins + 1) * k_ple_emb));
      ple_beff.resize(static_cast<size_t>(n_ple) * static_cast<size_t>(k_ple_emb));
      ple_bias_n2.assign(n_ple, 0.0);
    }
    if (n_per > 0) {
      cache_CS.assign(n_per, std::vector<float>(static_cast<size_t>(max_B) * static_cast<size_t>(2 * k_freq)));
      cache_Ps.assign(n_per, std::vector<float>(static_cast<size_t>(max_B_ld) * static_cast<size_t>(d_proj)));
      per_bias_n2.assign(n_per, 0.0);
      per_om_n2.assign(n_per, 0.0);
    }
    if (has_in_drop && d_train > 0) {
      in_mask_tr.resize(static_cast<size_t>((max_B_ld + 7) / 8) * static_cast<size_t>(d_train));
    }
    if (use_film) {
      W_ctx_pack.resize(d_ctx, 2 * H);
      Ctx_out.resize(static_cast<size_t>(max_B_ld) * static_cast<size_t>(2 * H));
      Gamma_b.resize(static_cast<size_t>(max_B_ld) * static_cast<size_t>(H));
      grad_ctx_k.assign(K, Eigen::MatrixXf(d_ctx, 2 * H));
    }
    grad_W1_k.assign(K, Eigen::MatrixXf(d_in, H));
    grad_s_in_k.assign(K, Eigen::VectorXf::Zero(d_in));
    grad_alpha1_k.assign(K, Eigen::VectorXf::Zero(H));
    grad_alpha2_k.assign(K, Eigen::VectorXf::Zero(H));
    if (n_layers >= 3) grad_alpha3_k.assign(K, Eigen::VectorXf::Zero(H));
    grad_W2_k.assign(K, Eigen::MatrixXf(H, H));
    if (n_layers >= 3) grad_W3_k.assign(K, Eigen::MatrixXf(H, H));
    if (use_glu) {
      grad_W2_g_k.assign(K, Eigen::MatrixXf(H, H));
      grad_glu_beta2_k.assign(K, Eigen::VectorXf::Zero(H));
      w2g_col_n2.assign(H, 0.0);
      if (n_layers >= 3) {
        grad_W3_g_k.assign(K, Eigen::MatrixXf(H, H));
        grad_glu_beta3_k.assign(K, Eigen::VectorXf::Zero(H));
        w3g_col_n2.assign(H, 0.0);
      }
    }
    if (d_train > 0) {
      dX_tr_k.assign(K, std::vector<float>(static_cast<size_t>(max_B_ld) * static_cast<size_t>(d_train)));
    }
    w1_col_n2.assign(H, 0.0);
    w2_col_n2.assign(H, 0.0);
    if (n_layers >= 3) w3_col_n2.assign(H, 0.0);
  }
};

} // namespace trunk_detail

using RowMatXf = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMatU8 = Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMatU16 = Eigen::Matrix<uint16_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

inline RowMatXf transpose_to_rowmajor(const Eigen::MatrixXf& src) {
  const int R = static_cast<int>(src.rows());
  const int C = static_cast<int>(src.cols());
  RowMatXf dst(R, C);
  if (R <= 0 || C <= 0) return dst;
  constexpr int kRowBlk = 64;
  const int n_rb = (R + kRowBlk - 1) / kRowBlk;
  bool par = !math::is_omp_disabled() && (n_rb >= 2) && (static_cast<size_t>(R) * static_cast<size_t>(C) >= 32768u);
#ifdef _OPENMP
  if (par) par = !omp_in_parallel();
#else
  par = false;
#endif
  math::run_for_static(n_rb, par, [&](int rb) {
    const int r0 = rb * kRowBlk;
    const int r1 = std::min(R, r0 + kRowBlk);
    float tile[8][8];
    for (int r = r0; r < r1; r += 8) {
      const int dr_n = std::min(8, r1 - r);
      for (int c0 = 0; c0 < C; c0 += 8) {
        const int dc_n = std::min(8, C - c0);
        for (int dc = 0; dc < dc_n; ++dc) {
          const float* col_ptr = src.col(c0 + dc).data() + r;
          for (int dr = 0; dr < dr_n; ++dr) tile[dr][dc] = col_ptr[dr];
        }
        for (int dr = 0; dr < dr_n; ++dr) {
          float* dst_row = dst.row(r + dr).data() + c0;
          for (int dc = 0; dc < dc_n; ++dc) dst_row[dc] = tile[dr][dc];
        }
      }
    }
  });
  return dst;
}

// Gather rows from row-major matrix directly into contiguous row-major B x cols buffer
// (interpreted in column-major BLAS as cols x B = A^T with zero transpose overhead)
inline const float* gather_rows_rowmajor_view(const RowMatXf& src_rm, const int* row_ids, int row_offset,
                                              int B, int cols, std::vector<float>& tmp_rm) {
  if (B <= 0 || cols <= 0) return nullptr;
  const int n_src_cols = static_cast<int>(src_rm.cols());
  if (row_ids == nullptr && n_src_cols == cols) {
    return src_rm.data() + static_cast<size_t>(row_offset) * static_cast<size_t>(n_src_cols);
  }
  const size_t need = static_cast<size_t>(B) * static_cast<size_t>(cols);
  if (tmp_rm.size() < need) tmp_rm.resize(need);
  const size_t row_bytes = static_cast<size_t>(cols) * sizeof(float);
  for (int bi = 0; bi < B; ++bi) {
    int r = row_ids ? row_ids[row_offset + bi] : (row_offset + bi);
    std::memcpy(tmp_rm.data() + static_cast<size_t>(bi) * static_cast<size_t>(cols),
                src_rm.data() + static_cast<size_t>(r) * static_cast<size_t>(n_src_cols),
                row_bytes);
  }
  return tmp_rm.data();
}

inline void gather_rows_to_colmajor(const RowMatXf& src_rm, const int* row_ids, int row_offset,
                                    int B, int cols, float* dst_cm, int ld_dst,
                                    std::vector<float>& tmp_rm) {
  if (B <= 0 || cols <= 0) return;
  const float* rm_ptr = gather_rows_rowmajor_view(src_rm, row_ids, row_offset, B, cols, tmp_rm);
  float tile[8][8];
  for (int b0 = 0; b0 < B; b0 += 8) {
    const int db_n = std::min(8, B - b0);
    for (int c0 = 0; c0 < cols; c0 += 8) {
      const int dc_n = std::min(8, cols - c0);
      for (int db = 0; db < db_n; ++db) {
        const float* src_r = rm_ptr + static_cast<size_t>(b0 + db) * static_cast<size_t>(cols) + c0;
        for (int dc = 0; dc < dc_n; ++dc) tile[dc][db] = src_r[dc];
      }
      for (int dc = 0; dc < dc_n; ++dc) {
        float* dst_c = dst_cm + static_cast<size_t>(c0 + dc) * static_cast<size_t>(ld_dst) + b0;
        for (int db = 0; db < db_n; ++db) dst_c[db] = tile[dc][db];
      }
    }
  }
}

struct TrunkConfig {
  int k_folds = 5;
  int active_folds = -1;
  const std::vector<int>* shared_fold_of = nullptr;
  int k_pathways = 4;
  int hidden_dim = 48;
  int n_layers = 2;
  int max_epochs = 16;
  int batch_size = 128;
  int patience = 5;
  double lr = 4e-3;
  double weight_decay = -1.0; // <0 triggers scale-corrected auto WD
  double wd_mult = 1.0;       // relative multiplier when weight_decay < 0
  double dropout_mult = 1.0;  // relative multiplier on adaptive dropout
  bool use_qnorm = false;     // quantile-normal continuous encoding (for DirectTabM)
  int max_tree_knots = 24;
  int max_ple_cols = 16;
  int ple_bins = 12;
  int max_periodic_cols = 16;
  int periodic_k_freq = 8;
  int periodic_d_proj = 2;
  bool use_ts_refinement = true;
  bool use_film = true;
  bool use_input_scaling = true; // RealMLP learnable diagonal input scaling s_in folded into W1_eff
  bool use_param_act = true;     // RealMLP learnable linear-to-SiLU activation per hidden unit
  bool use_glu = false;          // Real per-neuron adaptive SwiGLU gated hidden layers (L2 & L3)
  double label_smoothing = -1.0; // <0: adaptive (DirectTabM cls when not crisp), 0: off, >0: explicit
  double adam_beta2 = 0.95;      // RealMLP short-epoch AdamW beta2
  const char* log_label = "ResidualMLP";
  int verbose = 0;
  math::LogFn log_fn = nullptr;
  bool has_deadline = false;
  std::chrono::steady_clock::time_point deadline{};
  bool two_cycle_cosine = false; // Intact Cycle-1 cosine + conditional Cycle-2 warm-cosine polish + SWA-2 for DirectTabM
  bool allow_cycle2 = true;
  int cycle1_epochs_cfg = 0;     // Primary cosine cycle length (if 0, uses max_epochs)
  double ref_s2_loss = -1.0;     // Step-2 SlopeTrees active-metric work loss for Cycle-2 & Fold-0 attention gates
  double plr_sigma = -1.0;       // <0 uses RealMLP default 0.15
  int eval_metric_code = 0;      // 0=auto, 1=roc_auc, 2=log_loss, 3=rmse, 4=mae
  bool is_final_stage5 = false;  // When true, relax per-model ResidualMLP gating so FinalBlend decides weight
  int nn_arch_mode = 0;          // -1=auto (anchor.pairs-screened TabGLU), 0=off, 1=force TabGLU
};

struct TrunkFitResult {
  Eigen::MatrixXd train_oob_eta;   // N x out_dim (strictly out-of-fold prediction)
  Eigen::MatrixXd train_psi_nn;    // N x q_nn (out-of-fold neural latent coordinates for Step 4)
  Eigen::VectorXd train_sigma_nn;  // N (OOF pathway epistemic std)
  double best_oob_loss = 0.0;
  int active_folds = 0;
  int avg_best_epoch = 0;
  int avg_ran_epochs = 0;
  int max_epochs = 0;
  bool improved = false;
  bool used_metal = false;
};

struct ExternalTrunkVal {
  const EncodedGrid* grid = nullptr;
  const double* y_raw = nullptr;
  int n = 0;
  const Eigen::MatrixXd* res_base_eta = nullptr;    // n x out_dim
  const Eigen::MatrixXd* u_val = nullptr;           // n x q_dim
  const Eigen::MatrixXd* tree_delta_val = nullptr;  // n x out_dim
  const Eigen::VectorXd* tree_std_val = nullptr;    // n
  const Eigen::MatrixXd* dir_base_eta = nullptr;    // n x out_dim
};

struct SubTrunk {
  static constexpr int kMaxPathways = 32;
  static constexpr int kPleEmb = 3;

  int K = 4;
  int H = 48;
  int n_layers = 2;
  int d_static = 1;
  int d_train = 0;
  int d_in = 1;
  int d_ctx = 1;
  int out_dim = 1;
  int n_ple = 0;
  int ple_bins = 12;
  int n_per = 0;
  int k_freq = 8;
  int d_proj = 2;
  int n_cat = 0;
  int d_cat_emb = 0;
  std::vector<int> cat_card;
  std::vector<int> cat_dims;
  bool use_film = true;
  bool use_input_scaling = true;
  bool use_param_act = true;
  bool use_glu = false;
  bool active = false;
  bool used_metal_fit = false;
  int best_epoch = 0;
  int ran_epochs = 0;
  double best_alpha = 0.0;
  double ts_beta = 1.0;
  bool use_bma = false;
  std::vector<float> bma_prior;
  double fold_base_val_loss = 0.0;
  double fold_best_val_loss = 0.0;
  std::vector<std::string> epoch_logs;

  // Trainable PLE-LR bottleneck parameters (n_ple x ple_bins -> n_ple x kPleEmb)
  std::vector<math::AdamParam> ple_W; // n_ple x (ple_bins x kPleEmb)
  math::AdamParam ple_bias;           // n_ple x kPleEmb

  // Trainable periodic [cos, sin] -> Linear -> SiLU embeddings
  math::AdamParam per_omega;          // n_per x k_freq
  std::vector<math::AdamParam> per_W; // n_per x ((2 * k_freq) x d_proj)
  math::AdamParam per_bias;           // n_per x d_proj

  // Trainable nominal categorical embeddings (cat_card[c] x cat_dims[c])
  std::vector<math::AdamParam> cat_E;

  math::AdamParam s_in;        // d_in x 1 (RealMLP diagonal input scaling)
  math::AdamParam act_alpha1;  // H x 1 (RealMLP parametric linear-to-SiLU slope L1)
  math::AdamParam act_alpha2;  // H x 1 (RealMLP parametric linear-to-SiLU slope L2)
  math::AdamParam act_alpha3;  // H x 1 (RealMLP parametric linear-to-SiLU slope L3 when n_layers >= 3)
  math::AdamParam R_in;        // d_in x K
  math::AdamParam W1;          // d_in x H
  math::AdamParam B1;          // H x K
  math::AdamParam R2;          // H x K (Layer-2 TabM Rademacher adapter)
  math::AdamParam W2;          // H x H
  math::AdamParam B2;          // H x K
  math::AdamParam R3;          // H x K (Layer-3 TabM Rademacher adapter when n_layers >= 3)
  math::AdamParam W3;          // H x H (when n_layers >= 3)
  math::AdamParam B3;          // H x K (when n_layers >= 3)
  math::AdamParam W2_g;        // H x H (SwiGLU gate projection L2 when use_glu)
  math::AdamParam B2_g;        // H x K (SwiGLU gate bias L2 when use_glu)
  math::AdamParam glu_beta2;   // H x 1 (per-neuron adaptive SwiGLU blend logit L2)
  math::AdamParam W3_g;        // H x H (SwiGLU gate projection L3 when use_glu && n_layers >= 3)
  math::AdamParam B3_g;        // H x K (SwiGLU gate bias L3 when use_glu && n_layers >= 3)
  math::AdamParam glu_beta3;   // H x 1 (per-neuron adaptive SwiGLU blend logit L3)
  math::AdamParam Gamma_film;  // d_ctx x H
  math::AdamParam Beta_film;   // d_ctx x H
  std::vector<math::AdamParam> W_out;  // K x (H x out_dim)
  math::AdamParam b_out;       // out_dim x K

  void reset_first_moments() {
    for (auto& pw : ple_W) pw.reset_first_moment();
    ple_bias.reset_first_moment();
    per_omega.reset_first_moment();
    for (auto& pw : per_W) pw.reset_first_moment();
    per_bias.reset_first_moment();
    for (auto& ce : cat_E) ce.reset_first_moment();
    s_in.reset_first_moment();
    act_alpha1.reset_first_moment();
    act_alpha2.reset_first_moment();
    if (n_layers >= 3) act_alpha3.reset_first_moment();
    R_in.reset_first_moment();
    W1.reset_first_moment();
    B1.reset_first_moment();
    R2.reset_first_moment();
    W2.reset_first_moment();
    B2.reset_first_moment();
    if (n_layers >= 3) {
      R3.reset_first_moment();
      W3.reset_first_moment();
      B3.reset_first_moment();
    }
    if (use_glu) {
      W2_g.reset_first_moment();
      B2_g.reset_first_moment();
      glu_beta2.reset_first_moment();
      if (n_layers >= 3) {
        W3_g.reset_first_moment();
        B3_g.reset_first_moment();
        glu_beta3.reset_first_moment();
      }
    }
    Gamma_film.reset_first_moment();
    Beta_film.reset_first_moment();
    for (auto& wo : W_out) wo.reset_first_moment();
    b_out.reset_first_moment();
  }

  struct Snapshot {
    std::vector<Eigen::MatrixXf> ple_W;
    Eigen::MatrixXf ple_bias;
    Eigen::MatrixXf per_omega, per_bias;
    std::vector<Eigen::MatrixXf> per_W;
    std::vector<Eigen::MatrixXf> cat_E;
    Eigen::MatrixXf s_in, act_alpha1, act_alpha2, act_alpha3;
    Eigen::MatrixXf R_in, W1, B1, R2, W2, B2, R3, W3, B3, Gamma_film, Beta_film, b_out;
    Eigen::MatrixXf W2_g, B2_g, glu_beta2, W3_g, B3_g, glu_beta3;
    std::vector<Eigen::MatrixXf> W_out;

    void capture(const SubTrunk& m) {
      ple_W.resize(m.ple_W.size());
      for (size_t i = 0; i < m.ple_W.size(); ++i) ple_W[i] = m.ple_W[i].val;
      ple_bias = m.ple_bias.val;
      per_omega = m.per_omega.val;
      per_bias = m.per_bias.val;
      per_W.resize(m.per_W.size());
      for (size_t i = 0; i < m.per_W.size(); ++i) per_W[i] = m.per_W[i].val;
      cat_E.resize(m.cat_E.size());
      for (size_t i = 0; i < m.cat_E.size(); ++i) cat_E[i] = m.cat_E[i].val;
      s_in = m.s_in.val;
      act_alpha1 = m.act_alpha1.val;
      act_alpha2 = m.act_alpha2.val;
      if (m.n_layers >= 3) act_alpha3 = m.act_alpha3.val;
      R_in = m.R_in.val;
      W1 = m.W1.val;
      B1 = m.B1.val;
      R2 = m.R2.val;
      W2 = m.W2.val;
      B2 = m.B2.val;
      if (m.n_layers >= 3) {
        R3 = m.R3.val;
        W3 = m.W3.val;
        B3 = m.B3.val;
      }
      if (m.use_glu) {
        W2_g = m.W2_g.val;
        B2_g = m.B2_g.val;
        glu_beta2 = m.glu_beta2.val;
        if (m.n_layers >= 3) {
          W3_g = m.W3_g.val;
          B3_g = m.B3_g.val;
          glu_beta3 = m.glu_beta3.val;
        }
      }
      Gamma_film = m.Gamma_film.val;
      Beta_film = m.Beta_film.val;
      b_out = m.b_out.val;
      W_out.resize(m.W_out.size());
      for (size_t k = 0; k < m.W_out.size(); ++k) W_out[k] = m.W_out[k].val;
    }

    void restore(SubTrunk& m) const {
      for (size_t i = 0; i < ple_W.size(); ++i) m.ple_W[i].val = ple_W[i];
      m.ple_bias.val = ple_bias;
      m.per_omega.val = per_omega;
      m.per_bias.val = per_bias;
      for (size_t i = 0; i < per_W.size(); ++i) m.per_W[i].val = per_W[i];
      for (size_t i = 0; i < cat_E.size(); ++i) m.cat_E[i].val = cat_E[i];
      if (s_in.size() > 0) m.s_in.val = s_in;
      if (act_alpha1.size() > 0) m.act_alpha1.val = act_alpha1;
      if (act_alpha2.size() > 0) m.act_alpha2.val = act_alpha2;
      if (m.n_layers >= 3 && act_alpha3.size() > 0) m.act_alpha3.val = act_alpha3;
      m.R_in.val = R_in;
      m.W1.val = W1;
      m.B1.val = B1;
      m.R2.val = R2;
      m.W2.val = W2;
      m.B2.val = B2;
      if (m.n_layers >= 3) {
        m.R3.val = R3;
        m.W3.val = W3;
        m.B3.val = B3;
      }
      if (m.use_glu) {
        if (W2_g.size() > 0) m.W2_g.val = W2_g;
        if (B2_g.size() > 0) m.B2_g.val = B2_g;
        if (glu_beta2.size() > 0) m.glu_beta2.val = glu_beta2;
        if (m.n_layers >= 3) {
          if (W3_g.size() > 0) m.W3_g.val = W3_g;
          if (B3_g.size() > 0) m.B3_g.val = B3_g;
          if (glu_beta3.size() > 0) m.glu_beta3.val = glu_beta3;
        }
      }
      m.Gamma_film.val = Gamma_film;
      m.Beta_film.val = Beta_film;
      m.b_out.val = b_out;
      for (size_t k = 0; k < W_out.size(); ++k) m.W_out[k].val = W_out[k];
    }

    static void blend_from(const Snapshot& a, const Snapshot& b, float lam_b, SubTrunk& m) {
      float lam_a = 1.0f - lam_b;
      for (size_t i = 0; i < a.ple_W.size(); ++i) m.ple_W[i].val.noalias() = lam_a * a.ple_W[i] + lam_b * b.ple_W[i];
      m.ple_bias.val.noalias() = lam_a * a.ple_bias + lam_b * b.ple_bias;
      m.per_omega.val.noalias() = lam_a * a.per_omega + lam_b * b.per_omega;
      m.per_bias.val.noalias() = lam_a * a.per_bias + lam_b * b.per_bias;
      for (size_t i = 0; i < a.per_W.size(); ++i) m.per_W[i].val.noalias() = lam_a * a.per_W[i] + lam_b * b.per_W[i];
      for (size_t i = 0; i < a.cat_E.size(); ++i) m.cat_E[i].val.noalias() = lam_a * a.cat_E[i] + lam_b * b.cat_E[i];
      if (a.s_in.size() > 0 && b.s_in.size() == a.s_in.size()) {
        m.s_in.val.noalias() = lam_a * a.s_in + lam_b * b.s_in;
      }
      if (a.act_alpha1.size() > 0 && b.act_alpha1.size() == a.act_alpha1.size()) {
        m.act_alpha1.val.noalias() = lam_a * a.act_alpha1 + lam_b * b.act_alpha1;
      }
      if (a.act_alpha2.size() > 0 && b.act_alpha2.size() == a.act_alpha2.size()) {
        m.act_alpha2.val.noalias() = lam_a * a.act_alpha2 + lam_b * b.act_alpha2;
      }
      if (m.n_layers >= 3 && a.act_alpha3.size() > 0 && b.act_alpha3.size() == a.act_alpha3.size()) {
        m.act_alpha3.val.noalias() = lam_a * a.act_alpha3 + lam_b * b.act_alpha3;
      }
      m.R_in.val.noalias() = lam_a * a.R_in + lam_b * b.R_in;
      m.W1.val.noalias() = lam_a * a.W1 + lam_b * b.W1;
      m.B1.val.noalias() = lam_a * a.B1 + lam_b * b.B1;
      m.R2.val.noalias() = lam_a * a.R2 + lam_b * b.R2;
      m.W2.val.noalias() = lam_a * a.W2 + lam_b * b.W2;
      m.B2.val.noalias() = lam_a * a.B2 + lam_b * b.B2;
      if (m.n_layers >= 3) {
        m.R3.val.noalias() = lam_a * a.R3 + lam_b * b.R3;
        m.W3.val.noalias() = lam_a * a.W3 + lam_b * b.W3;
        m.B3.val.noalias() = lam_a * a.B3 + lam_b * b.B3;
      }
      if (m.use_glu) {
        if (a.W2_g.size() > 0 && b.W2_g.size() == a.W2_g.size()) m.W2_g.val.noalias() = lam_a * a.W2_g + lam_b * b.W2_g;
        if (a.B2_g.size() > 0 && b.B2_g.size() == a.B2_g.size()) m.B2_g.val.noalias() = lam_a * a.B2_g + lam_b * b.B2_g;
        if (a.glu_beta2.size() > 0 && b.glu_beta2.size() == a.glu_beta2.size()) {
          m.glu_beta2.val.noalias() = lam_a * a.glu_beta2 + lam_b * b.glu_beta2;
        }
        if (m.n_layers >= 3) {
          if (a.W3_g.size() > 0 && b.W3_g.size() == a.W3_g.size()) m.W3_g.val.noalias() = lam_a * a.W3_g + lam_b * b.W3_g;
          if (a.B3_g.size() > 0 && b.B3_g.size() == a.B3_g.size()) m.B3_g.val.noalias() = lam_a * a.B3_g + lam_b * b.B3_g;
          if (a.glu_beta3.size() > 0 && b.glu_beta3.size() == a.glu_beta3.size()) {
            m.glu_beta3.val.noalias() = lam_a * a.glu_beta3 + lam_b * b.glu_beta3;
          }
        }
      }
      m.Gamma_film.val.noalias() = lam_a * a.Gamma_film + lam_b * b.Gamma_film;
      m.Beta_film.val.noalias() = lam_a * a.Beta_film + lam_b * b.Beta_film;
      m.b_out.val.noalias() = lam_a * a.b_out + lam_b * b.b_out;
      for (size_t k = 0; k < a.W_out.size(); ++k) m.W_out[k].val.noalias() = lam_a * a.W_out[k] + lam_b * b.W_out[k];
    }
  };

#ifdef TABWEAVE_USE_METAL
  metal_backend::MetalTrunkSpec build_metal_spec(TaskType task, int n_rows_total,
                                                 int max_batch, int max_eval_chunk) const {
    metal_backend::MetalTrunkSpec sp;
    sp.K = K;
    sp.H = H;
    sp.n_layers = n_layers;
    sp.d_static = d_static;
    sp.d_train = d_train;
    sp.d_in = d_in;
    sp.d_ctx = d_ctx;
    sp.out_dim = out_dim;
    sp.n_ple = n_ple;
    sp.ple_bins = ple_bins;
    sp.k_ple_emb = kPleEmb;
    sp.n_per = n_per;
    sp.k_freq = k_freq;
    sp.d_proj = d_proj;
    sp.n_cat = n_cat;
    sp.d_cat_emb = d_cat_emb;
    sp.use_film = use_film;
    sp.use_input_scaling = use_input_scaling && (s_in.val.rows() == d_in);
    sp.use_param_act = use_param_act && (act_alpha1.val.rows() == H) && (act_alpha2.val.rows() == H) &&
                       (n_layers < 3 || act_alpha3.val.rows() == H);
    sp.use_glu = use_glu && (W2_g.val.rows() == H) && (W2_g.val.cols() == H) &&
                 (B2_g.val.rows() == H) && (B2_g.val.cols() == K) && (glu_beta2.val.rows() == H) &&
                 (n_layers < 3 || ((W3_g.val.rows() == H) && (W3_g.val.cols() == H) &&
                                   (B3_g.val.rows() == H) && (B3_g.val.cols() == K) && (glu_beta3.val.rows() == H)));
    sp.task = task;
    sp.n_rows_total = n_rows_total;
    sp.max_batch = max_batch;
    sp.max_eval_chunk = max_eval_chunk;
    int emb_col = n_ple * kPleEmb + n_per * d_proj;
    int grad_off = 0;
    sp.cat_cols.reserve(n_cat);
    for (int c = 0; c < n_cat; ++c) {
      metal_backend::MetalCatColSpec cs;
      cs.card = cat_card[c];
      cs.dim = cat_dims[c];
      cs.emb_col_offset = emb_col;
      cs.grad_offset = grad_off;
      sp.cat_cols.push_back(cs);
      emb_col += cat_dims[c];
      grad_off += cat_card[c] * cat_dims[c];
    }
    return sp;
  }

  void pack_to_metal_flat(const metal_backend::MetalParamLayout& lay,
                          std::vector<float>& flat) const {
    flat.resize(lay.total_params);
    for (int r = 0; r < d_in; ++r) {
      for (int c = 0; c < H; ++c) {
        flat[lay.off_W1 + static_cast<size_t>(r) * H + c] = W1.val(r, c);
      }
      for (int k = 0; k < K; ++k) {
        flat[lay.off_R_in + static_cast<size_t>(r) * K + k] = R_in.val(r, k);
      }
      if (use_input_scaling && s_in.val.rows() == d_in &&
          lay.off_s_in + static_cast<size_t>(d_in) <= lay.total_params) {
        flat[lay.off_s_in + static_cast<size_t>(r)] = s_in.val(r, 0);
      }
    }
    for (int k = 0; k < K; ++k) {
      for (int h = 0; h < H; ++h) {
        size_t kh = static_cast<size_t>(k) * H + h;
        flat[lay.off_B1 + kh] = B1.val(h, k);
        flat[lay.off_R2 + kh] = R2.val(h, k);
        flat[lay.off_B2 + kh] = B2.val(h, k);
        if (n_layers >= 3) {
          flat[lay.off_R3 + kh] = R3.val(h, k);
          flat[lay.off_B3 + kh] = B3.val(h, k);
        }
      }
      for (int oc = 0; oc < out_dim; ++oc) {
        flat[lay.off_b_out + static_cast<size_t>(k) * out_dim + oc] = b_out.val(oc, k);
        for (int h = 0; h < H; ++h) {
          flat[lay.off_W_out + (static_cast<size_t>(k) * H + h) * out_dim + oc] = W_out[k].val(h, oc);
        }
      }
    }
    for (int r = 0; r < H; ++r) {
      for (int c = 0; c < H; ++c) {
        flat[lay.off_W2 + static_cast<size_t>(r) * H + c] = W2.val(r, c);
        if (n_layers >= 3) {
          flat[lay.off_W3 + static_cast<size_t>(r) * H + c] = W3.val(r, c);
        }
      }
    }
    if (use_film) {
      for (int dc = 0; dc < d_ctx; ++dc) {
        for (int h = 0; h < H; ++h) {
          flat[lay.off_W_ctx_pack + static_cast<size_t>(dc) * (2 * H) + h] = Gamma_film.val(dc, h);
          flat[lay.off_W_ctx_pack + static_cast<size_t>(dc) * (2 * H) + H + h] = Beta_film.val(dc, h);
        }
      }
    }
    for (int p = 0; p < n_ple; ++p) {
      for (int c = 0; c < kPleEmb; ++c) {
        flat[lay.off_ple_bias + static_cast<size_t>(p) * kPleEmb + c] = ple_bias.val(p, c);
        for (int mb = 0; mb < ple_bins; ++mb) {
          flat[lay.off_ple_W + (static_cast<size_t>(p) * ple_bins + mb) * kPleEmb + c] = ple_W[p].val(mb, c);
        }
      }
    }
    for (int u = 0; u < n_per; ++u) {
      for (int c = 0; c < d_proj; ++c) {
        flat[lay.off_per_bias + static_cast<size_t>(u) * d_proj + c] = per_bias.val(u, c);
        for (int r = 0; r < 2 * k_freq; ++r) {
          flat[lay.off_per_W + (static_cast<size_t>(u) * (2 * k_freq) + r) * d_proj + c] = per_W[u].val(r, c);
        }
      }
      for (int f = 0; f < k_freq; ++f) {
        flat[lay.off_per_omega + static_cast<size_t>(u) * k_freq + f] = per_omega.val(u, f);
      }
    }
    size_t cat_off = lay.off_cat_E;
    for (int c = 0; c < n_cat; ++c) {
      int crd = cat_card[c];
      int dm = cat_dims[c];
      for (int s = 0; s < crd; ++s) {
        for (int u = 0; u < dm; ++u) {
          flat[cat_off + static_cast<size_t>(s) * dm + u] = cat_E[c].val(s, u);
        }
      }
      cat_off += static_cast<size_t>(crd) * dm;
    }
    if (use_param_act && lay.off_alpha_end > lay.off_alpha1) {
      for (int h = 0; h < H; ++h) {
        if (act_alpha1.val.rows() == H) flat[lay.off_alpha1 + static_cast<size_t>(h)] = act_alpha1.val(h, 0);
        if (act_alpha2.val.rows() == H) flat[lay.off_alpha2 + static_cast<size_t>(h)] = act_alpha2.val(h, 0);
        if (n_layers >= 3 && act_alpha3.val.rows() == H) {
          flat[lay.off_alpha3 + static_cast<size_t>(h)] = act_alpha3.val(h, 0);
        }
      }
    }
    if (use_glu && lay.off_glu_beta_end > lay.off_glu_beta2) {
      for (int r = 0; r < H; ++r) {
        for (int c = 0; c < H; ++c) {
          flat[lay.off_W2_g + static_cast<size_t>(r) * H + c] = W2_g.val(r, c);
          if (n_layers >= 3) {
            flat[lay.off_W3_g + static_cast<size_t>(r) * H + c] = W3_g.val(r, c);
          }
        }
      }
      for (int k = 0; k < K; ++k) {
        for (int h = 0; h < H; ++h) {
          size_t kh = static_cast<size_t>(k) * H + h;
          flat[lay.off_B2_g + kh] = B2_g.val(h, k);
          if (n_layers >= 3) flat[lay.off_B3_g + kh] = B3_g.val(h, k);
        }
      }
      for (int h = 0; h < H; ++h) {
        flat[lay.off_glu_beta2 + static_cast<size_t>(h)] = glu_beta2.val(h, 0);
        if (n_layers >= 3) flat[lay.off_glu_beta3 + static_cast<size_t>(h)] = glu_beta3.val(h, 0);
      }
    }
  }

  void unpack_from_metal_flat(const metal_backend::MetalParamLayout& lay,
                              const float* flat) {
    for (int r = 0; r < d_in; ++r) {
      for (int c = 0; c < H; ++c) {
        W1.val(r, c) = flat[lay.off_W1 + static_cast<size_t>(r) * H + c];
      }
      for (int k = 0; k < K; ++k) {
        R_in.val(r, k) = flat[lay.off_R_in + static_cast<size_t>(r) * K + k];
      }
      if (use_input_scaling && s_in.val.rows() == d_in &&
          lay.off_s_in + static_cast<size_t>(d_in) <= lay.total_params) {
        s_in.val(r, 0) = flat[lay.off_s_in + static_cast<size_t>(r)];
      }
    }
    for (int k = 0; k < K; ++k) {
      for (int h = 0; h < H; ++h) {
        size_t kh = static_cast<size_t>(k) * H + h;
        B1.val(h, k) = flat[lay.off_B1 + kh];
        R2.val(h, k) = flat[lay.off_R2 + kh];
        B2.val(h, k) = flat[lay.off_B2 + kh];
        if (n_layers >= 3) {
          R3.val(h, k) = flat[lay.off_R3 + kh];
          B3.val(h, k) = flat[lay.off_B3 + kh];
        }
      }
      for (int oc = 0; oc < out_dim; ++oc) {
        b_out.val(oc, k) = flat[lay.off_b_out + static_cast<size_t>(k) * out_dim + oc];
        for (int h = 0; h < H; ++h) {
          W_out[k].val(h, oc) = flat[lay.off_W_out + (static_cast<size_t>(k) * H + h) * out_dim + oc];
        }
      }
    }
    for (int r = 0; r < H; ++r) {
      for (int c = 0; c < H; ++c) {
        W2.val(r, c) = flat[lay.off_W2 + static_cast<size_t>(r) * H + c];
        if (n_layers >= 3) {
          W3.val(r, c) = flat[lay.off_W3 + static_cast<size_t>(r) * H + c];
        }
      }
    }
    if (use_film) {
      for (int dc = 0; dc < d_ctx; ++dc) {
        for (int h = 0; h < H; ++h) {
          Gamma_film.val(dc, h) = flat[lay.off_W_ctx_pack + static_cast<size_t>(dc) * (2 * H) + h];
          Beta_film.val(dc, h) = flat[lay.off_W_ctx_pack + static_cast<size_t>(dc) * (2 * H) + H + h];
        }
      }
    }
    for (int p = 0; p < n_ple; ++p) {
      for (int c = 0; c < kPleEmb; ++c) {
        ple_bias.val(p, c) = flat[lay.off_ple_bias + static_cast<size_t>(p) * kPleEmb + c];
        for (int mb = 0; mb < ple_bins; ++mb) {
          ple_W[p].val(mb, c) = flat[lay.off_ple_W + (static_cast<size_t>(p) * ple_bins + mb) * kPleEmb + c];
        }
      }
    }
    for (int u = 0; u < n_per; ++u) {
      for (int c = 0; c < d_proj; ++c) {
        per_bias.val(u, c) = flat[lay.off_per_bias + static_cast<size_t>(u) * d_proj + c];
        for (int r = 0; r < 2 * k_freq; ++r) {
          per_W[u].val(r, c) = flat[lay.off_per_W + (static_cast<size_t>(u) * (2 * k_freq) + r) * d_proj + c];
        }
      }
      for (int f = 0; f < k_freq; ++f) {
        per_omega.val(u, f) = flat[lay.off_per_omega + static_cast<size_t>(u) * k_freq + f];
      }
    }
    size_t cat_off = lay.off_cat_E;
    for (int c = 0; c < n_cat; ++c) {
      int crd = cat_card[c];
      int dm = cat_dims[c];
      for (int s = 0; s < crd; ++s) {
        for (int u = 0; u < dm; ++u) {
          cat_E[c].val(s, u) = flat[cat_off + static_cast<size_t>(s) * dm + u];
        }
      }
      cat_off += static_cast<size_t>(crd) * dm;
    }
    if (use_param_act && lay.off_alpha_end > lay.off_alpha1) {
      if (act_alpha1.val.rows() != H) act_alpha1.init(H, 1, 1.0f);
      if (act_alpha2.val.rows() != H) act_alpha2.init(H, 1, 1.0f);
      if (n_layers >= 3 && act_alpha3.val.rows() != H) act_alpha3.init(H, 1, 1.0f);
      for (int h = 0; h < H; ++h) {
        act_alpha1.val(h, 0) = flat[lay.off_alpha1 + static_cast<size_t>(h)];
        act_alpha2.val(h, 0) = flat[lay.off_alpha2 + static_cast<size_t>(h)];
        if (n_layers >= 3) {
          act_alpha3.val(h, 0) = flat[lay.off_alpha3 + static_cast<size_t>(h)];
        }
      }
    }
    if (use_glu && lay.off_glu_beta_end > lay.off_glu_beta2) {
      if (W2_g.val.rows() != H || W2_g.val.cols() != H) W2_g.init(H, H, 0.0f);
      if (B2_g.val.rows() != H || B2_g.val.cols() != K) B2_g.init(H, K, 0.0f);
      if (glu_beta2.val.rows() != H) glu_beta2.init(H, 1, -1.10f);
      if (n_layers >= 3) {
        if (W3_g.val.rows() != H || W3_g.val.cols() != H) W3_g.init(H, H, 0.0f);
        if (B3_g.val.rows() != H || B3_g.val.cols() != K) B3_g.init(H, K, 0.0f);
        if (glu_beta3.val.rows() != H) glu_beta3.init(H, 1, -1.10f);
      }
      for (int r = 0; r < H; ++r) {
        for (int c = 0; c < H; ++c) {
          W2_g.val(r, c) = flat[lay.off_W2_g + static_cast<size_t>(r) * H + c];
          if (n_layers >= 3) {
            W3_g.val(r, c) = flat[lay.off_W3_g + static_cast<size_t>(r) * H + c];
          }
        }
      }
      for (int k = 0; k < K; ++k) {
        for (int h = 0; h < H; ++h) {
          size_t kh = static_cast<size_t>(k) * H + h;
          B2_g.val(h, k) = flat[lay.off_B2_g + kh];
          if (n_layers >= 3) B3_g.val(h, k) = flat[lay.off_B3_g + kh];
        }
      }
      for (int h = 0; h < H; ++h) {
        glu_beta2.val(h, 0) = flat[lay.off_glu_beta2 + static_cast<size_t>(h)];
        if (n_layers >= 3) glu_beta3.val(h, 0) = flat[lay.off_glu_beta3 + static_cast<size_t>(h)];
      }
    }
  }
#endif

  void init_weights(int k_path, int h_dim, int d_st, int n_ple_arg, int pb_arg,
                    int n_periodic, int kf, int dp,
                    int n_cat_arg, const std::vector<int>& cat_card_arg, const std::vector<int>& cat_dims_arg,
                    int d_context, int out_d, bool use_film_arg, std::mt19937& rng,
                    int n_layers_arg = 2, double plr_sigma_arg = -1.0, bool use_glu_arg = false) {
    use_film = use_film_arg;
    use_glu = use_glu_arg;
    n_layers = std::clamp(n_layers_arg, 2, 3);
    K = std::clamp(k_path, 1, kMaxPathways);
    H = h_dim;
    d_static = std::max(0, d_st);
    n_ple = std::max(0, n_ple_arg);
    ple_bins = std::max(1, pb_arg);
    n_per = std::max(0, n_periodic);
    k_freq = std::max(1, kf);
    d_proj = std::max(1, dp);
    n_cat = std::max(0, n_cat_arg);
    cat_card.assign(n_cat, 2);
    cat_dims.assign(n_cat, 2);
    d_cat_emb = 0;
    for (int c = 0; c < n_cat; ++c) {
      if (c < static_cast<int>(cat_card_arg.size())) cat_card[c] = std::max(2, cat_card_arg[c]);
      if (c < static_cast<int>(cat_dims_arg.size())) cat_dims[c] = std::max(1, cat_dims_arg[c]);
      d_cat_emb += cat_dims[c];
    }
    d_train = n_ple * kPleEmb + n_per * d_proj + d_cat_emb;
    d_in = std::max(1, d_static + d_train);
    d_ctx = std::max(1, d_context);
    out_dim = std::max(1, out_d);
    active = false;
    best_epoch = 0;
    ran_epochs = 0;
    used_metal_fit = false;
    best_alpha = 0.0;
    ts_beta = 1.0;
    use_bma = false;
    bma_prior.clear();
    fold_base_val_loss = 0.0;
    fold_best_val_loss = 0.0;
    epoch_logs.clear();

    ple_bias.init(n_ple, kPleEmb, 0.0f);
    ple_W.resize(n_ple);
    double wple_bound = 1.0 / std::sqrt(static_cast<double>(std::max(1, ple_bins)));
    std::uniform_real_distribution<double> uni_ple(-wple_bound, wple_bound);
    for (int p = 0; p < n_ple; ++p) {
      ple_W[p].init(ple_bins, kPleEmb);
      for (int m = 0; m < ple_bins; ++m) {
        for (int c = 0; c < kPleEmb; ++c) ple_W[p].val(m, c) = static_cast<float>(uni_ple(rng));
      }
    }

    per_omega.init(n_per, k_freq);
    per_bias.init(n_per, d_proj, 0.0f);
    per_W.resize(n_per);

    // Default multi-scale log-spaced frequencies across [0.15, 3.0]; optional Gaussian PBLD when plr_sigma_arg > 0
    const bool use_gauss_plr = (plr_sigma_arg > 0.0 && std::isfinite(plr_sigma_arg));
    const double sigma_plr = use_gauss_plr ? plr_sigma_arg : 0.15;
    std::normal_distribution<double> norm_plr(0.0, sigma_plr);
    double wp_bound = (use_gauss_plr ? 0.25 : 1.0) / std::sqrt(static_cast<double>(std::max(1, 2 * k_freq)));
    std::uniform_real_distribution<double> uni_wp(-wp_bound, wp_bound);
    for (int u = 0; u < n_per; ++u) {
      for (int f = 0; f < k_freq; ++f) {
        if (use_gauss_plr) {
          per_omega.val(u, f) = static_cast<float>(norm_plr(rng));
        } else {
          double frac = (k_freq > 1) ? (static_cast<double>(f) / static_cast<double>(k_freq - 1)) : 0.5;
          per_omega.val(u, f) = static_cast<float>(0.15 * std::pow(20.0, frac));
        }
      }
      per_W[u].init(2 * k_freq, d_proj);
      for (int r = 0; r < 2 * k_freq; ++r) {
        for (int c = 0; c < d_proj; ++c) per_W[u].val(r, c) = static_cast<float>(uni_wp(rng));
      }
    }

    cat_E.resize(n_cat);
    for (int c = 0; c < n_cat; ++c) {
      int crd = cat_card[c];
      int dm = cat_dims[c];
      cat_E[c].init(crd, dm, 0.0f);
      double ec_bound = 0.5 / std::sqrt(static_cast<double>(std::max(1, dm)));
      std::uniform_real_distribution<double> uni_cat(-ec_bound, ec_bound);
      for (int s = 0; s < crd - 1; ++s) {
        for (int u = 0; u < dm; ++u) cat_E[c].val(s, u) = static_cast<float>(uni_cat(rng));
      }
    }

    s_in.init(d_in, 1, 1.0f);
    act_alpha1.init(H, 1, 1.0f);
    act_alpha2.init(H, 1, 1.0f);
    if (n_layers >= 3) act_alpha3.init(H, 1, 1.0f);
    R_in.init(d_in, K, 1.0f);
    R2.init(H, K, 1.0f); // TabM-mini coherent hidden frame (R2 = 1.0f at init)
    {
      std::uniform_int_distribution<int> rad_d(0, 1);
      for (int c = 0; c < d_in; ++c) {
        for (int k = 0; k < K; ++k) R_in.val(c, k) = rad_d(rng) ? 1.0f : -1.0f;
      }
    }

    std::normal_distribution<double> norm_w(0.0, 1.0);
    std::normal_distribution<double> norm_b(0.0, 0.06);
    std::uniform_real_distribution<double> uni_b1(use_film ? -0.35 : -1.5, use_film ? 0.35 : 1.5);
    W1.init(d_in, H);
    for (int i = 0; i < W1.val.size(); ++i) W1.val.data()[i] = static_cast<float>(norm_w(rng));
    B1.init(H, K);
    for (int i = 0; i < B1.val.size(); ++i) B1.val.data()[i] = static_cast<float>(uni_b1(rng));

    W2.init(H, H);
    for (int i = 0; i < W2.val.size(); ++i) W2.val.data()[i] = static_cast<float>(norm_w(rng));
    B2.init(H, K);
    for (int i = 0; i < B2.val.size(); ++i) B2.val.data()[i] = static_cast<float>(norm_b(rng));

    if (n_layers >= 3) {
      R3.init(H, K, 1.0f); // TabM-mini coherent hidden frame (R3 = 1.0f at init)
      W3.init(H, H);
      for (int i = 0; i < W3.val.size(); ++i) W3.val.data()[i] = static_cast<float>(norm_w(rng));
      B3.init(H, K);
      for (int i = 0; i < B3.val.size(); ++i) B3.val.data()[i] = static_cast<float>(norm_b(rng));
    }
    if (use_glu) {
      W2_g.init(H, H);
      for (int i = 0; i < W2_g.val.size(); ++i) W2_g.val.data()[i] = static_cast<float>(norm_w(rng));
      B2_g.init(H, K);
      for (int i = 0; i < B2_g.val.size(); ++i) B2_g.val.data()[i] = static_cast<float>(norm_b(rng));
      glu_beta2.init(H, 1, -1.10f); // sigmoid(-1.10) ~= 0.25 variance-preserving adaptive SwiGLU blend at init
      if (n_layers >= 3) {
        W3_g.init(H, H);
        for (int i = 0; i < W3_g.val.size(); ++i) W3_g.val.data()[i] = static_cast<float>(norm_w(rng));
        B3_g.init(H, K);
        for (int i = 0; i < B3_g.val.size(); ++i) B3_g.val.data()[i] = static_cast<float>(norm_b(rng));
        glu_beta3.init(H, 1, -1.10f);
      }
    }

    Gamma_film.init(d_ctx, H, 0.0f);
    Beta_film.init(d_ctx, H, 0.0f);
    W_out.resize(K);
    for (int k = 0; k < K; ++k) {
      W_out[k].init(H, out_dim, 0.0f);
    }
    if (K >= 2) {
      // Zero-mean across K heads keeps step-0 ensemble delta == 0 (R1 Rademacher signs break FiLM symmetry across heads)
      std::normal_distribution<double> norm_out(0.0, use_film ? 0.02 : 0.35);
      std::vector<double> v(K);
      for (int r = 0; r < H; ++r) {
        for (int oc = 0; oc < out_dim; ++oc) {
          double sum_v = 0.0;
          for (int k = 0; k < K; ++k) {
            v[k] = norm_out(rng);
            sum_v += v[k];
          }
          double mu_v = sum_v / static_cast<double>(K);
          for (int k = 0; k < K; ++k) {
            W_out[k].val(r, oc) = static_cast<float>(v[k] - mu_v);
          }
        }
      }
    }
    b_out.init(out_dim, K, 0.0f);
  }

  struct BatchPrecomp {
    Eigen::MatrixXf W1_eff;     // d_in x (K * H)
    Eigen::MatrixXf W_ctx_pack; // d_ctx x (2 * H) when use_film
    std::vector<float> ple_pref; // n_ple * (ple_bins + 1) * kPleEmb
    std::vector<float> ple_beff; // n_ple * kPleEmb

    void build(const SubTrunk& m, const std::vector<float>& ple_mean, const std::vector<float>& ple_mult) {
      const int KH = m.K * m.H;
      W1_eff.resize(m.d_in, KH);
      const bool has_sin = m.use_input_scaling && (m.s_in.val.rows() == m.d_in);
      const float* sinp = has_sin ? m.s_in.val.data() : nullptr;
      auto fill_k = [&](int k) {
        const float* rk = m.R_in.val.col(k).data();
        for (int h = 0; h < m.H; ++h) {
          float* __restrict__ dst = W1_eff.col(k * m.H + h).data();
          const float* __restrict__ w1_h = m.W1.val.col(h).data();
          if (sinp) {
            for (int c = 0; c < m.d_in; ++c) dst[c] = sinp[c] * w1_h[c] * rk[c];
          } else {
            for (int c = 0; c < m.d_in; ++c) dst[c] = w1_h[c] * rk[c];
          }
        }
      };
#ifdef _OPENMP
      const int n_thr_bp = std::min(m.K, trunk_detail::trunk_omp_threads());
      const bool par_bp = !math::is_omp_disabled() && (n_thr_bp > 1) &&
                          (static_cast<size_t>(m.K) * static_cast<size_t>(m.H) * static_cast<size_t>(m.d_in) >= 65536u) &&
                          (omp_in_parallel() == 0);
      if (par_bp) {
#pragma omp parallel for schedule(static) num_threads(n_thr_bp)
        for (int k = 0; k < m.K; ++k) fill_k(k);
      } else
#endif
      {
        for (int k = 0; k < m.K; ++k) fill_k(k);
      }

      if (m.use_film) {
        W_ctx_pack.resize(m.d_ctx, 2 * m.H);
        for (int c = 0; c < m.H; ++c) {
          std::memcpy(W_ctx_pack.col(c).data(), m.Gamma_film.val.col(c).data(),
                      static_cast<size_t>(m.d_ctx) * sizeof(float));
          std::memcpy(W_ctx_pack.col(m.H + c).data(), m.Beta_film.val.col(c).data(),
                      static_cast<size_t>(m.d_ctx) * sizeof(float));
        }
      }

      if (m.n_ple > 0) {
        const int stride_p = (m.ple_bins + 1) * kPleEmb;
        ple_pref.assign(static_cast<size_t>(m.n_ple) * static_cast<size_t>(stride_p), 0.0f);
        ple_beff.resize(static_cast<size_t>(m.n_ple) * kPleEmb);
        for (int p = 0; p < m.n_ple; ++p) {
          const Eigen::MatrixXf& Wp = m.ple_W[p].val;
          for (int c = 0; c < kPleEmb; ++c) {
            float acc = 0.0f;
            float b_shift = 0.0f;
            float* pr = ple_pref.data() + static_cast<size_t>(p) * stride_p;
            pr[c] = 0.0f;
            for (int mb = 0; mb < m.ple_bins; ++mb) {
              int idx = p * m.ple_bins + mb;
              float sw = ple_mult[idx] * Wp(mb, c);
              acc += sw;
              pr[(mb + 1) * kPleEmb + c] = acc;
              b_shift += ple_mean[idx] * sw;
            }
            ple_beff[p * kPleEmb + c] = m.ple_bias.val(p, c) - b_shift;
          }
        }
      }
    }
  };

  struct SliceWork {
    int max_rows = 0;
    std::vector<float> tmp_xst_rm, tmp_ctx_rm, tmp_per_rm;
    Eigen::MatrixXf X_tr_b, dX_tr_b;       // max_rows x d_train
    Eigen::MatrixXf X_ple_sig;             // max_rows x (n_ple * kPleEmb)
    Eigen::MatrixXf X_per_b;               // max_rows x n_per
    std::vector<Eigen::MatrixXf> cache_CS; // n_per x (max_rows x 2*k_freq) [cos, sin]
    std::vector<Eigen::MatrixXf> cache_Ps; // n_per x (max_rows x d_proj) sigmoid
    Eigen::MatrixXf Ctx_out, Gamma_b, dCtx_out; // max_rows x (2*H + K)
    Eigen::MatrixXf A1_all, Z1_all, H1_all, H1_norm, H1_drop;
    Eigen::MatrixXf A2_all, Z2_all, G2_all, sig_g2_all, S2_all, H2_all, H2_drop;
    Eigen::MatrixXf H2_norm, H2_r3_drop, A3_all, Z3_all, G3_all, sig_g3_all, S3_all, H3_all, H3_drop;
    Eigen::MatrixXf dH3_all, dA3_all, dG3_all, dH2_norm, dH2_all, dA2_all, dG2_all, dH1_norm, dH1_all, dA1_all;
    std::vector<float> rms_inv1, rms_inv2, ms_buf;   // k * max_rows, max_rows
    std::vector<Eigen::MatrixXf> Eta_k, dEta_k;
    Eigen::MatrixXf grad_W1_eff, grad_ctx_pack;
    Eigen::MatrixXf grad_CS, per_pre;
    std::vector<float> acc_pref, acc_frac, grad_ple_b;
    std::vector<double> e_tmp;

    void allocate(int max_b, int k_arg, int h_arg, int d_in_arg, int d_train_arg,
                  int d_ctx_arg, int out_dim_arg, int n_ple_arg, int pb_arg,
                  int n_per_arg, int k_freq_arg, int d_proj_arg, bool use_film_arg,
                  int n_layers_arg = 2, bool use_glu_arg = false) {
      max_rows = std::max(1, max_b);
      int k_max = k_arg * max_rows;
      int dt = std::max(1, d_train_arg);
      X_tr_b.resize(max_rows, dt);
      dX_tr_b.resize(max_rows, dt);
      X_ple_sig.resize(max_rows, std::max(1, n_ple_arg * kPleEmb));
      X_per_b.resize(max_rows, std::max(1, n_per_arg));
      cache_CS.assign(n_per_arg, Eigen::MatrixXf(max_rows, 2 * std::max(1, k_freq_arg)));
      cache_Ps.assign(n_per_arg, Eigen::MatrixXf(max_rows, std::max(1, d_proj_arg)));
      if (use_film_arg) {
        Ctx_out.resize(max_rows, 2 * h_arg);
        Gamma_b.resize(max_rows, h_arg);
        dCtx_out.resize(max_rows, 2 * h_arg);
        grad_ctx_pack.resize(d_ctx_arg, 2 * h_arg);
      } else {
        Ctx_out.resize(0, 0);
        Gamma_b.resize(0, 0);
        dCtx_out.resize(0, 0);
        grad_ctx_pack.resize(0, 0);
      }
      A1_all.resize(k_max, h_arg);
      Z1_all.resize(k_max, h_arg);
      H1_all.resize(k_max, h_arg);
      H1_norm.resize(k_max, h_arg);
      H1_drop.resize(k_max, h_arg);
      A2_all.resize(k_max, h_arg);
      Z2_all.resize(k_max, h_arg);
      if (use_glu_arg) {
        G2_all.resize(k_max, h_arg);
        sig_g2_all.resize(k_max, h_arg);
        dG2_all.resize(k_max, h_arg);
      } else {
        G2_all.resize(0, 0);
        sig_g2_all.resize(0, 0);
        dG2_all.resize(0, 0);
      }
      S2_all.resize(k_max, h_arg);
      H2_all.resize(k_max, h_arg);
      H2_drop.resize(k_max, h_arg);
      if (n_layers_arg >= 3) {
        H2_norm.resize(k_max, h_arg);
        H2_r3_drop.resize(k_max, h_arg);
        A3_all.resize(k_max, h_arg);
        Z3_all.resize(k_max, h_arg);
        if (use_glu_arg) {
          G3_all.resize(k_max, h_arg);
          sig_g3_all.resize(k_max, h_arg);
          dG3_all.resize(k_max, h_arg);
        } else {
          G3_all.resize(0, 0);
          sig_g3_all.resize(0, 0);
          dG3_all.resize(0, 0);
        }
        S3_all.resize(k_max, h_arg);
        H3_all.resize(k_max, h_arg);
        H3_drop.resize(k_max, h_arg);
        dH3_all.resize(k_max, h_arg);
        dA3_all.resize(k_max, h_arg);
        dH2_norm.resize(k_max, h_arg);
        rms_inv2.resize(k_max);
      } else {
        H2_norm.resize(0, 0);
        H2_r3_drop.resize(0, 0);
        A3_all.resize(0, 0);
        Z3_all.resize(0, 0);
        G3_all.resize(0, 0);
        sig_g3_all.resize(0, 0);
        dG3_all.resize(0, 0);
        S3_all.resize(0, 0);
        H3_all.resize(0, 0);
        H3_drop.resize(0, 0);
        dH3_all.resize(0, 0);
        dA3_all.resize(0, 0);
        dH2_norm.resize(0, 0);
        rms_inv2.clear();
      }
      dH2_all.resize(k_max, h_arg);
      dA2_all.resize(k_max, h_arg);
      dH1_norm.resize(k_max, h_arg);
      dH1_all.resize(k_max, h_arg);
      dA1_all.resize(k_max, h_arg);
      rms_inv1.resize(k_max);
      ms_buf.resize(max_rows);
      Eta_k.assign(k_arg, Eigen::MatrixXf(max_rows, out_dim_arg));
      dEta_k.assign(k_arg, Eigen::MatrixXf(max_rows, out_dim_arg));
      grad_W1_eff.resize(d_in_arg, k_arg * h_arg);
      grad_CS.resize(max_rows, 2 * std::max(1, k_freq_arg));
      per_pre.resize(max_rows, std::max(1, d_proj_arg));
      acc_pref.resize(static_cast<size_t>(std::max(1, pb_arg)) * kPleEmb);
      acc_frac.resize(static_cast<size_t>(std::max(1, pb_arg)) * kPleEmb);
      grad_ple_b.resize(kPleEmb);
      e_tmp.resize(out_dim_arg);
    }
  };

  struct SliceGrad {
    std::vector<Eigen::MatrixXf> grad_ple_W;
    Eigen::MatrixXf grad_ple_bias;
    Eigen::MatrixXf grad_per_om, grad_per_bias;
    std::vector<Eigen::MatrixXf> grad_per_W;
    std::vector<Eigen::MatrixXf> grad_cat_E;
    Eigen::MatrixXf grad_s_in, grad_alpha1, grad_alpha2, grad_alpha3;
    Eigen::MatrixXf grad_R_in, grad_W1, grad_B1, grad_R2, grad_W2, grad_B2, grad_R3, grad_W3, grad_B3, grad_Gamma, grad_Beta;
    Eigen::MatrixXf grad_W2_g, grad_B2_g, grad_glu_beta2, grad_W3_g, grad_B3_g, grad_glu_beta3;
    Eigen::MatrixXf grad_b_out;
    std::vector<Eigen::MatrixXf> grad_W_out;

    void allocate(int k_arg, int h_arg, int d_in_arg, int d_ctx_arg, int out_dim_arg,
                  int n_ple_arg, int pb_arg, int n_per_arg, int k_freq_arg, int d_proj_arg,
                  int n_cat_arg, const std::vector<int>& cat_card_arg, const std::vector<int>& cat_dims_arg,
                  bool use_film_arg, int n_layers_arg = 2, bool use_glu_arg = false) {
      grad_ple_W.assign(n_ple_arg, Eigen::MatrixXf(pb_arg, kPleEmb));
      grad_ple_bias.resize(n_ple_arg, kPleEmb);
      grad_per_om.resize(n_per_arg, k_freq_arg);
      grad_per_bias.resize(n_per_arg, d_proj_arg);
      grad_per_W.assign(n_per_arg, Eigen::MatrixXf(2 * k_freq_arg, d_proj_arg));
      grad_cat_E.resize(std::max(0, n_cat_arg));
      for (int c = 0; c < n_cat_arg; ++c) {
        int crd = (c < static_cast<int>(cat_card_arg.size())) ? cat_card_arg[c] : 2;
        int dm = (c < static_cast<int>(cat_dims_arg.size())) ? cat_dims_arg[c] : 2;
        grad_cat_E[c].resize(crd, dm);
      }
      grad_s_in.resize(d_in_arg, 1);
      grad_alpha1.resize(h_arg, 1);
      grad_alpha2.resize(h_arg, 1);
      if (n_layers_arg >= 3) grad_alpha3.resize(h_arg, 1);
      else grad_alpha3.resize(0, 0);
      grad_R_in.resize(d_in_arg, k_arg);
      grad_W1.resize(d_in_arg, h_arg);
      grad_B1.resize(h_arg, k_arg);
      grad_R2.resize(h_arg, k_arg);
      grad_W2.resize(h_arg, h_arg);
      grad_B2.resize(h_arg, k_arg);
      if (n_layers_arg >= 3) {
        grad_R3.resize(h_arg, k_arg);
        grad_W3.resize(h_arg, h_arg);
        grad_B3.resize(h_arg, k_arg);
      } else {
        grad_R3.resize(0, 0);
        grad_W3.resize(0, 0);
        grad_B3.resize(0, 0);
      }
      if (use_glu_arg) {
        grad_W2_g.resize(h_arg, h_arg);
        grad_B2_g.resize(h_arg, k_arg);
        grad_glu_beta2.resize(h_arg, 1);
        if (n_layers_arg >= 3) {
          grad_W3_g.resize(h_arg, h_arg);
          grad_B3_g.resize(h_arg, k_arg);
          grad_glu_beta3.resize(h_arg, 1);
        } else {
          grad_W3_g.resize(0, 0);
          grad_B3_g.resize(0, 0);
          grad_glu_beta3.resize(0, 0);
        }
      } else {
        grad_W2_g.resize(0, 0);
        grad_B2_g.resize(0, 0);
        grad_glu_beta2.resize(0, 0);
        grad_W3_g.resize(0, 0);
        grad_B3_g.resize(0, 0);
        grad_glu_beta3.resize(0, 0);
      }
      if (use_film_arg) {
        grad_Gamma.resize(d_ctx_arg, h_arg);
        grad_Beta.resize(d_ctx_arg, h_arg);
      } else {
        grad_Gamma.resize(0, 0);
        grad_Beta.resize(0, 0);
      }
      grad_b_out.resize(out_dim_arg, k_arg);
      grad_W_out.assign(k_arg, Eigen::MatrixXf(h_arg, out_dim_arg));
    }
  };

  struct ParamSlot {
    math::AdamParam* param = nullptr;
    float lr_mult = 1.0f;
    float wd_mult = 1.0f;
    bool clamp_range = false;
    float clamp_lo = -0.25f;
    float clamp_hi = 1.5f;
    Eigen::MatrixXf ema;
    std::vector<Eigen::MatrixXf*> s_grad;
    double norm2 = 0.0;
  };

  static inline float det_drop_scale(uint64_t batch_salt, int row_id, uint64_t layer_tag,
                                     uint64_t coord, uint32_t thresh_u24, float inv_keep) noexcept {
    if (thresh_u24 == 0u) return 1.0f;
    uint32_t s = trunk_detail::lowbias32_base(batch_salt, layer_tag) ^
                 (static_cast<uint32_t>(row_id) * 0x9e3779b1u);
    uint32_t x = trunk_detail::lowbias32_hash(s ^ (static_cast<uint32_t>(coord) * 0xc2b2ae35u));
    return ((x >> 8) < thresh_u24) ? 0.0f : inv_keep;
  }

  void compute_slice_grads(const RowMatXf& X_st_rm, const RowMatU8& ple_m_rm, const RowMatXf& ple_f_rm,
                           const RowMatXf& X_per_rm, const RowMatU16& cat_b_rm, const RowMatXf& C_ctx_rm,
                           const std::vector<float>& ple_mean, const std::vector<float>& ple_mult,
                           const BatchPrecomp& bp, const std::vector<double>& y_work,
                           const Eigen::MatrixXd& base_work, const int* row_ids, int B,
                           float inv_b, TaskType task, double huber_delta,
                           uint64_t batch_salt, uint32_t in_thresh_u24, float inv_keep_in,
                           uint32_t hid_thresh_u24, float inv_keep_hid,
                           SliceWork& sw, SliceGrad& sg,
                           const double* sample_weight = nullptr,
                           double label_smooth = 0.0) const {
    const int KH = K * H;
    const int KB = K * B;
    const float inv_sqrt_din = 1.0f / std::sqrt(static_cast<float>(std::max(1, d_in)));
    const float inv_sqrt_dctx = 1.0f / std::sqrt(static_cast<float>(std::max(1, d_ctx)));
    const float inv_sqrt_H = 1.0f / std::sqrt(static_cast<float>(std::max(1, H)));
    const float w1_scale = 1.55f * inv_sqrt_din;
    const float w2_scale = 1.60f * inv_sqrt_H;
    constexpr float kTwoPi = static_cast<float>(2.0 * math::kPi);

    // 0. Zero-transpose row-major gather + fused FiLM context GEMM
    const float* X_st_ptr = nullptr;
    if (d_static > 0) {
      X_st_ptr = gather_rows_rowmajor_view(X_st_rm, row_ids, 0, B, d_static, sw.tmp_xst_rm);
      if (in_thresh_u24 > 0u) {
        if (X_st_ptr != sw.tmp_xst_rm.data()) {
          size_t need = static_cast<size_t>(B) * static_cast<size_t>(d_static);
          if (sw.tmp_xst_rm.size() < need) sw.tmp_xst_rm.resize(need);
          std::memcpy(sw.tmp_xst_rm.data(), X_st_ptr, need * sizeof(float));
          X_st_ptr = sw.tmp_xst_rm.data();
        }
        float* xst_mut = sw.tmp_xst_rm.data();
        for (int bi = 0; bi < B; ++bi) {
          int r = row_ids[bi];
          float* row_p = xst_mut + static_cast<size_t>(bi) * static_cast<size_t>(d_static);
          for (int c = 0; c < d_static; ++c) {
            row_p[c] *= det_drop_scale(batch_salt, r, 1ULL, static_cast<uint64_t>(c), in_thresh_u24, inv_keep_in);
          }
        }
      }
    }

    const int ctx_pack_cols = use_film ? 2 * H : 0;
    const float* C_rm_ptr = nullptr;
    if (ctx_pack_cols > 0) {
      C_rm_ptr = gather_rows_rowmajor_view(C_ctx_rm, row_ids, 0, B, d_ctx, sw.tmp_ctx_rm);
      math::gemm_f32_raw(true, false, B, ctx_pack_cols, d_ctx,
                         C_rm_ptr, d_ctx, bp.W_ctx_pack.data(), d_ctx,
                         sw.Ctx_out.data(), B, inv_sqrt_dctx, 0.0f);
      math::vtanh_f32(B * H, sw.Ctx_out.data(), sw.Gamma_b.data());
    }

    // 0b. Implicit PLE-LR forward (zero thermometer buffer!) + Periodic [cos, sin] -> Linear -> SiLU
    if (n_ple > 0) {
      const int stride_p = (ple_bins + 1) * kPleEmb;
      for (int p = 0; p < n_ple; ++p) {
        const float* pr = bp.ple_pref.data() + static_cast<size_t>(p) * stride_p;
        const float* wm_p = ple_W[p].val.data();
        for (int c = 0; c < kPleEmb; ++c) {
          float be = bp.ple_beff[p * kPleEmb + c];
          float* dst = sw.X_tr_b.data() + static_cast<size_t>(p * kPleEmb + c) * B;
          float* sig_dst = sw.X_ple_sig.data() + static_cast<size_t>(p * kPleEmb + c) * B;
          const float* wm_c = wm_p + static_cast<size_t>(c) * ple_bins;
          const float* pm_c = ple_mult.data() + p * ple_bins;
          for (int bi = 0; bi < B; ++bi) {
            int r = row_ids[bi];
            uint8_t ms = ple_m_rm(r, p);
            float f = ple_f_rm(r, p);
            float z = (ms >= ple_bins)
                          ? be
                          : (be + pr[ms * kPleEmb + c] + f * pm_c[ms] * wm_c[ms]);
            dst[bi] = z;
            sig_dst[bi] = -std::clamp(z, -20.0f, 20.0f);
          }
          math::vexp_f32(B, sig_dst, sig_dst);
          for (int bi = 0; bi < B; ++bi) {
            float sig = 1.0f / (1.0f + sig_dst[bi]);
            sig_dst[bi] = sig;
            dst[bi] *= sig;
          }
        }
      }
    }
    if (n_per > 0) {
      gather_rows_to_colmajor(X_per_rm, row_ids, 0, B, n_per, sw.X_per_b.data(), B, sw.tmp_per_rm);
      const int per_col0 = n_ple * kPleEmb;
      for (int u = 0; u < n_per; ++u) {
        const float* xp = sw.X_per_b.data() + static_cast<size_t>(u) * B;
        Eigen::MatrixXf& CS = sw.cache_CS[u];
        for (int f = 0; f < k_freq; ++f) {
          float w = kTwoPi * per_omega.val(u, f);
          float* th = sw.grad_CS.data();
          for (int bi = 0; bi < B; ++bi) th[bi] = w * xp[bi];
          math::vsincos_f32(B, th,
                            CS.data() + static_cast<size_t>(k_freq + f) * B,
                            CS.data() + static_cast<size_t>(f) * B);
        }
        math::gemm_f32_raw(false, false, B, d_proj, 2 * k_freq,
                           CS.data(), B, per_W[u].val.data(), 2 * k_freq,
                           sw.per_pre.data(), B, 1.0f, 0.0f);
        for (int c = 0; c < d_proj; ++c) {
          float bv = per_bias.val(u, c);
          const float* pre_c = sw.per_pre.data() + static_cast<size_t>(c) * B;
          float* sig_c = sw.cache_Ps[u].data() + static_cast<size_t>(c) * B;
          float* out_c = sw.X_tr_b.data() + static_cast<size_t>(per_col0 + u * d_proj + c) * B;
          for (int bi = 0; bi < B; ++bi) {
            float z = pre_c[bi] + bv;
            float sig = 1.0f / (1.0f + std::exp(-std::clamp(z, -20.0f, 20.0f)));
            sig_c[bi] = sig;
            out_c[bi] = z * sig;
          }
        }
      }
    }
    if (n_cat > 0) {
      int cat_off = n_ple * kPleEmb + n_per * d_proj;
      for (int c = 0; c < n_cat; ++c) {
        const int dm = cat_dims[c];
        const int crd = cat_card[c];
        const Eigen::MatrixXf& Ec = cat_E[c].val;
        for (int u = 0; u < dm; ++u) {
          const float* e_col = Ec.col(u).data();
          float* dst = sw.X_tr_b.data() + static_cast<size_t>(cat_off + u) * B;
          for (int bi = 0; bi < B; ++bi) {
            int r = row_ids[bi];
            int slot = std::min(static_cast<int>(cat_b_rm(r, c)), crd - 1);
            dst[bi] = e_col[slot];
          }
        }
        cat_off += dm;
      }
    }
    if (d_train > 0 && in_thresh_u24 > 0u) {
      for (int c = 0; c < d_train; ++c) {
        float* col_p = sw.X_tr_b.data() + static_cast<size_t>(c) * B;
        uint64_t cid = static_cast<uint64_t>(d_static + c);
        for (int bi = 0; bi < B; ++bi) {
          col_p[bi] *= det_drop_scale(batch_salt, row_ids[bi], 1ULL, cid, in_thresh_u24, inv_keep_in);
        }
      }
    }

    // 1. Fused Layer-1 GEMM using W1_eff(d_in, K * H) directly into A1_all(B, K * H)
    if (d_static > 0) {
      math::gemm_f32_raw(true, false, B, KH, d_static,
                         X_st_ptr, d_static, bp.W1_eff.data(), d_in,
                         sw.A1_all.data(), B, w1_scale, 0.0f);
    }
    if (d_train > 0) {
      math::gemm_f32_raw(false, false, B, KH, d_train,
                         sw.X_tr_b.data(), B, bp.W1_eff.data() + d_static, d_in,
                         sw.A1_all.data(), B, w1_scale, (d_static > 0) ? 1.0f : 0.0f);
    }

    // SiLU / Parametric Linear-to-SiLU(A1 + B1)
    const bool has_pa = use_param_act && (act_alpha1.val.rows() == H) && (act_alpha2.val.rows() == H) &&
                        (n_layers < 3 || act_alpha3.val.rows() == H);
    const int n_act = KB * H;
    float* a1_base = sw.A1_all.data();
    float* z1_base = sw.Z1_all.data();
    float* neg_buf = sw.dA1_all.data();
    float* h1_base = sw.H1_all.data();
    for (int k = 0; k < K; ++k) {
      for (int c = 0; c < H; ++c) {
        size_t off = static_cast<size_t>(k * H + c) * B;
        float* a_col = a1_base + off;
        float* z_col = z1_base + off;
        float* n_col = neg_buf + off;
        float bk = B1.val(c, k);
        for (int bi = 0; bi < B; ++bi) {
          float z = a_col[bi] + bk;
          a_col[bi] = z;
          z_col[bi] = z;
          n_col[bi] = std::clamp(-z, -20.0f, 20.0f);
        }
      }
    }
    math::vexp_f32(n_act, neg_buf, h1_base);
    if (has_pa) {
      for (int k = 0; k < K; ++k) {
        for (int c = 0; c < H; ++c) {
          size_t off = static_cast<size_t>(k * H + c) * B;
          float* a_col = a1_base + off;
          float* h_col = h1_base + off;
          float al1 = act_alpha1.val(c, 0);
          for (int bi = 0; bi < B; ++bi) {
            float z = a_col[bi];
            float sig = 1.0f / (1.0f + h_col[bi]);
            h_col[bi] = z + al1 * z * (sig - 1.0f);
            a_col[bi] = sig;
          }
        }
      }
    } else {
      for (int i = 0; i < n_act; ++i) {
        float sig = 1.0f / (1.0f + h1_base[i]);
        h1_base[i] = a1_base[i] * sig;
        a1_base[i] = sig;
      }
    }

    // Stride-1 Contiguous Pre-Layer-2 RMSNorm + Dropout + R2 adapter (F5 + P8 cache fix)
    const float inv_H_f = 1.0f / static_cast<float>(std::max(1, H));
    for (int k = 0; k < K; ++k) {
      float* ms = sw.ms_buf.data();
      std::memset(ms, 0, static_cast<size_t>(B) * sizeof(float));
      for (int c = 0; c < H; ++c) {
        const float* h1_c = h1_base + static_cast<size_t>(k * H + c) * B;
        for (int bi = 0; bi < B; ++bi) ms[bi] += h1_c[bi] * h1_c[bi];
      }
      float* inv_r_k = sw.rms_inv1.data() + static_cast<size_t>(k) * B;
      for (int bi = 0; bi < B; ++bi) inv_r_k[bi] = 1.0f / std::sqrt(ms[bi] * inv_H_f + 1e-5f);

      for (int c = 0; c < H; ++c) {
        const float* h1_c = h1_base + static_cast<size_t>(k * H + c) * B;
        float* hn_c = sw.H1_norm.data() + static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
        float* hd_c = sw.H1_drop.data() + static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
        float r2v = R2.val(c, k);
        if (hid_thresh_u24 == 0u) {
          for (int bi = 0; bi < B; ++bi) {
            float yn = h1_c[bi] * inv_r_k[bi];
            hn_c[bi] = yn;
            hd_c[bi] = yn * r2v;
          }
        } else {
          uint64_t cid = static_cast<uint64_t>(k) * 1024ULL + static_cast<uint64_t>(c);
          for (int bi = 0; bi < B; ++bi) {
            float yn = h1_c[bi] * inv_r_k[bi];
            hn_c[bi] = yn;
            float ds = det_drop_scale(batch_salt, row_ids[bi], 2ULL, cid, hid_thresh_u24, inv_keep_hid);
            hd_c[bi] = yn * ds * r2v;
          }
        }
      }
    }

    // Layer 2 GEMM across packed KB rows
    const bool has_glu = use_glu && (W2_g.val.rows() == H) && (W2_g.val.cols() == H) &&
                         (B2_g.val.rows() == H) && (B2_g.val.cols() == K) && (glu_beta2.val.rows() == H) &&
                         (n_layers < 3 || ((W3_g.val.rows() == H) && (W3_g.val.cols() == H) &&
                                           (B3_g.val.rows() == H) && (B3_g.val.cols() == K) && (glu_beta3.val.rows() == H)));
    math::gemm_f32_raw(false, false, KB, H, H,
                       sw.H1_drop.data(), KB, W2.val.data(), H,
                       sw.A2_all.data(), KB, w2_scale, 0.0f);
    if (has_glu) {
      math::gemm_f32_raw(false, false, KB, H, H,
                         sw.H1_drop.data(), KB, W2_g.val.data(), H,
                         sw.G2_all.data(), KB, w2_scale, 0.0f);
      float* g2_base_all = sw.G2_all.data();
      float* sgg2_base_all = sw.sig_g2_all.data();
      for (int c = 0; c < H; ++c) {
        float* g2_cbase = g2_base_all + static_cast<size_t>(c) * KB;
        float* sgg2_cbase = sgg2_base_all + static_cast<size_t>(c) * KB;
        for (int k = 0; k < K; ++k) {
          float bgk = B2_g.val(c, k);
          size_t off = static_cast<size_t>(k) * B;
          float* g2_col = g2_cbase + off;
          float* sgg2_col = sgg2_cbase + off;
          for (int bi = 0; bi < B; ++bi) {
            float gv = g2_col[bi] + bgk;
            g2_col[bi] = gv;
            sgg2_col[bi] = std::clamp(-gv, -20.0f, 20.0f);
          }
        }
      }
      math::vexp_f32(n_act, sgg2_base_all, sgg2_base_all);
      for (int i = 0; i < n_act; ++i) sgg2_base_all[i] = 1.0f / (1.0f + sgg2_base_all[i]);
    }
    float* a2_base_all = sw.A2_all.data();
    float* z2_base_all = sw.Z2_all.data();
    float* neg2_buf = sw.dA2_all.data();
    float* s2_base_all = sw.S2_all.data();
    for (int c = 0; c < H; ++c) {
      float* a2_cbase = a2_base_all + static_cast<size_t>(c) * KB;
      float* z2_cbase = z2_base_all + static_cast<size_t>(c) * KB;
      float* n2_cbase = neg2_buf + static_cast<size_t>(c) * KB;
      for (int k = 0; k < K; ++k) {
        float bk = B2.val(c, k);
        size_t off = static_cast<size_t>(k) * B;
        float* a2_col = a2_cbase + off;
        float* z2_col = z2_cbase + off;
        float* n2_col = n2_cbase + off;
        for (int bi = 0; bi < B; ++bi) {
          float z = a2_col[bi] + bk;
          a2_col[bi] = z;
          z2_col[bi] = z;
          n2_col[bi] = std::clamp(-z, -20.0f, 20.0f);
        }
      }
    }
    math::vexp_f32(n_act, neg2_buf, s2_base_all);
    if (n_layers >= 3) {
      for (int c = 0; c < H; ++c) {
        float al2 = has_pa ? act_alpha2.val(c, 0) : 1.0f;
        float mu2 = has_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta2.val(c, 0), -10.0f, 10.0f)))) : 0.0f;
        float om_mu2 = 1.0f - mu2;
        float* a2_cbase = a2_base_all + static_cast<size_t>(c) * KB;
        float* s2_cbase = s2_base_all + static_cast<size_t>(c) * KB;
        float* h2_cbase = sw.H2_all.data() + static_cast<size_t>(c) * KB;
        const float* g2_cbase = has_glu ? (sw.G2_all.data() + static_cast<size_t>(c) * KB) : nullptr;
        const float* sgg2_cbase = has_glu ? (sw.sig_g2_all.data() + static_cast<size_t>(c) * KB) : nullptr;
        for (int k = 0; k < K; ++k) {
          size_t off = static_cast<size_t>(k) * B;
          size_t off_h1 = static_cast<size_t>(k * H + c) * B;
          float* a2_col = a2_cbase + off;
          float* s2_col = s2_cbase + off;
          float* h2_col = h2_cbase + off;
          const float* h1_col = h1_base + off_h1;
          const float* g2_col = has_glu ? (g2_cbase + off) : nullptr;
          const float* sgg2_col = has_glu ? (sgg2_cbase + off) : nullptr;
          for (int bi = 0; bi < B; ++bi) {
            float z = a2_col[bi];
            float sig = 1.0f / (1.0f + s2_col[bi]);
            float s2 = has_pa ? (z + al2 * z * (sig - 1.0f)) : (z * sig);
            if (has_glu) s2 = om_mu2 * s2 + mu2 * ((g2_col[bi] * sgg2_col[bi]) * z);
            a2_col[bi] = sig;
            s2_col[bi] = s2;
            h2_col[bi] = s2 + 0.5f * h1_col[bi];
          }
        }
      }

      // Pre-Layer-3 RMSNorm + Dropout(tag=3UL) + R3 adapter
      for (int k = 0; k < K; ++k) {
        float* ms = sw.ms_buf.data();
        std::memset(ms, 0, static_cast<size_t>(B) * sizeof(float));
        for (int c = 0; c < H; ++c) {
          const float* h2_c = sw.H2_all.data() + static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
          for (int bi = 0; bi < B; ++bi) ms[bi] += h2_c[bi] * h2_c[bi];
        }
        float* inv_r2_k = sw.rms_inv2.data() + static_cast<size_t>(k) * B;
        for (int bi = 0; bi < B; ++bi) inv_r2_k[bi] = 1.0f / std::sqrt(ms[bi] * inv_H_f + 1e-5f);

        for (int c = 0; c < H; ++c) {
          const float* h2_c = sw.H2_all.data() + static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
          float* hn2_c = sw.H2_norm.data() + static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
          float* hr3_c = sw.H2_r3_drop.data() + static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
          float r3v = R3.val(c, k);
          if (hid_thresh_u24 == 0u) {
            for (int bi = 0; bi < B; ++bi) {
              float yn = h2_c[bi] * inv_r2_k[bi];
              hn2_c[bi] = yn;
              hr3_c[bi] = yn * r3v;
            }
          } else {
            uint64_t cid = static_cast<uint64_t>(k) * 1024ULL + static_cast<uint64_t>(c);
            for (int bi = 0; bi < B; ++bi) {
              float yn = h2_c[bi] * inv_r2_k[bi];
              hn2_c[bi] = yn;
              float ds = det_drop_scale(batch_salt, row_ids[bi], 3ULL, cid, hid_thresh_u24, inv_keep_hid);
              hr3_c[bi] = yn * ds * r3v;
            }
          }
        }
      }

      // Layer 3 GEMM + SiLU/SwiGLU + FiLM + Skip(0.5*H2) + Drop(tag=4UL)
      math::gemm_f32_raw(false, false, KB, H, H,
                         sw.H2_r3_drop.data(), KB, W3.val.data(), H,
                         sw.A3_all.data(), KB, w2_scale, 0.0f);
      if (has_glu) {
        math::gemm_f32_raw(false, false, KB, H, H,
                           sw.H2_r3_drop.data(), KB, W3_g.val.data(), H,
                           sw.G3_all.data(), KB, w2_scale, 0.0f);
        float* g3_base_all = sw.G3_all.data();
        float* sgg3_base_all = sw.sig_g3_all.data();
        for (int c = 0; c < H; ++c) {
          float* g3_cbase = g3_base_all + static_cast<size_t>(c) * KB;
          float* sgg3_cbase = sgg3_base_all + static_cast<size_t>(c) * KB;
          for (int k = 0; k < K; ++k) {
            float bgk = B3_g.val(c, k);
            size_t off = static_cast<size_t>(k) * B;
            float* g3_col = g3_cbase + off;
            float* sgg3_col = sgg3_cbase + off;
            for (int bi = 0; bi < B; ++bi) {
              float gv = g3_col[bi] + bgk;
              g3_col[bi] = gv;
              sgg3_col[bi] = std::clamp(-gv, -20.0f, 20.0f);
            }
          }
        }
        math::vexp_f32(n_act, sgg3_base_all, sgg3_base_all);
        for (int i = 0; i < n_act; ++i) sgg3_base_all[i] = 1.0f / (1.0f + sgg3_base_all[i]);
      }
      float* a3_base_all = sw.A3_all.data();
      float* z3_base_all = sw.Z3_all.data();
      float* neg3_buf = sw.dA3_all.data();
      float* s3_base_all = sw.S3_all.data();
      for (int c = 0; c < H; ++c) {
        float* a3_cbase = a3_base_all + static_cast<size_t>(c) * KB;
        float* z3_cbase = z3_base_all + static_cast<size_t>(c) * KB;
        float* n3_cbase = neg3_buf + static_cast<size_t>(c) * KB;
        for (int k = 0; k < K; ++k) {
          float bk = B3.val(c, k);
          size_t off = static_cast<size_t>(k) * B;
          float* a3_col = a3_cbase + off;
          float* z3_col = z3_cbase + off;
          float* n3_col = n3_cbase + off;
          for (int bi = 0; bi < B; ++bi) {
            float z = a3_col[bi] + bk;
            a3_col[bi] = z;
            z3_col[bi] = z;
            n3_col[bi] = std::clamp(-z, -20.0f, 20.0f);
          }
        }
      }
      math::vexp_f32(n_act, neg3_buf, s3_base_all);
      for (int c = 0; c < H; ++c) {
        float al3 = has_pa ? act_alpha3.val(c, 0) : 1.0f;
        float mu3 = has_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta3.val(c, 0), -10.0f, 10.0f)))) : 0.0f;
        float om_mu3 = 1.0f - mu3;
        const float* g_col = use_film ? (sw.Gamma_b.data() + static_cast<size_t>(c) * B) : nullptr;
        const float* b_col = use_film ? (sw.Ctx_out.data() + static_cast<size_t>(H + c) * B) : nullptr;
        float* a3_cbase = a3_base_all + static_cast<size_t>(c) * KB;
        float* s3_cbase = s3_base_all + static_cast<size_t>(c) * KB;
        const float* g3_cbase = has_glu ? (sw.G3_all.data() + static_cast<size_t>(c) * KB) : nullptr;
        const float* sgg3_cbase = has_glu ? (sw.sig_g3_all.data() + static_cast<size_t>(c) * KB) : nullptr;
        const float* h2_cbase = sw.H2_all.data() + static_cast<size_t>(c) * KB;
        float* h3_cbase = sw.H3_all.data() + static_cast<size_t>(c) * KB;
        float* hd3_cbase = sw.H3_drop.data() + static_cast<size_t>(c) * KB;
        for (int k = 0; k < K; ++k) {
          size_t off = static_cast<size_t>(k) * B;
          float* a3_col = a3_cbase + off;
          float* s3_col = s3_cbase + off;
          const float* g3_col = has_glu ? (g3_cbase + off) : nullptr;
          const float* sgg3_col = has_glu ? (sgg3_cbase + off) : nullptr;
          const float* h2_col = h2_cbase + off;
          float* h3_col = h3_cbase + off;
          float* hd3_col = hd3_cbase + off;
          if (hid_thresh_u24 == 0u) {
            if (use_film) {
              for (int bi = 0; bi < B; ++bi) {
                float z = a3_col[bi];
                float sig = 1.0f / (1.0f + s3_col[bi]);
                float s3 = has_pa ? (z + al3 * z * (sig - 1.0f)) : (z * sig);
                if (has_glu) s3 = om_mu3 * s3 + mu3 * ((g3_col[bi] * sgg3_col[bi]) * z);
                a3_col[bi] = sig;
                s3_col[bi] = s3;
                float h3v = s3 * (1.0f + g_col[bi]) + b_col[bi] + 0.5f * h2_col[bi];
                h3_col[bi] = h3v;
                hd3_col[bi] = h3v;
              }
            } else {
              for (int bi = 0; bi < B; ++bi) {
                float z = a3_col[bi];
                float sig = 1.0f / (1.0f + s3_col[bi]);
                float s3 = has_pa ? (z + al3 * z * (sig - 1.0f)) : (z * sig);
                if (has_glu) s3 = om_mu3 * s3 + mu3 * ((g3_col[bi] * sgg3_col[bi]) * z);
                a3_col[bi] = sig;
                s3_col[bi] = s3;
                float h3v = s3 + 0.5f * h2_col[bi];
                h3_col[bi] = h3v;
                hd3_col[bi] = h3v;
              }
            }
          } else {
            uint64_t cid = static_cast<uint64_t>(k) * 1024ULL + static_cast<uint64_t>(c);
            for (int bi = 0; bi < B; ++bi) {
              float z = a3_col[bi];
              float sig = 1.0f / (1.0f + s3_col[bi]);
              float s3 = has_pa ? (z + al3 * z * (sig - 1.0f)) : (z * sig);
              if (has_glu) s3 = om_mu3 * s3 + mu3 * ((g3_col[bi] * sgg3_col[bi]) * z);
              a3_col[bi] = sig;
              s3_col[bi] = s3;
              float h3v = use_film ? (s3 * (1.0f + g_col[bi]) + b_col[bi] + 0.5f * h2_col[bi])
                                   : (s3 + 0.5f * h2_col[bi]);
              h3_col[bi] = h3v;
              hd3_col[bi] = h3v * det_drop_scale(batch_salt, row_ids[bi], 4ULL, cid, hid_thresh_u24, inv_keep_hid);
            }
          }
        }
      }
      for (int k = 0; k < K; ++k) {
        const float* h3_k = sw.H3_drop.data() + static_cast<size_t>(k) * B;
        math::gemm_f32_raw(false, false, B, out_dim, H,
                           h3_k, KB, W_out[k].val.data(), H,
                           sw.Eta_k[k].data(), B, inv_sqrt_H, 0.0f);
      }
    } else {
      for (int c = 0; c < H; ++c) {
        float al2 = has_pa ? act_alpha2.val(c, 0) : 1.0f;
        float mu2 = has_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta2.val(c, 0), -10.0f, 10.0f)))) : 0.0f;
        float om_mu2 = 1.0f - mu2;
        const float* g_col = use_film ? (sw.Gamma_b.data() + static_cast<size_t>(c) * B) : nullptr;
        const float* b_col = use_film ? (sw.Ctx_out.data() + static_cast<size_t>(H + c) * B) : nullptr;
        float* a2_cbase = a2_base_all + static_cast<size_t>(c) * KB;
        float* s2_cbase = s2_base_all + static_cast<size_t>(c) * KB;
        const float* g2_cbase = has_glu ? (sw.G2_all.data() + static_cast<size_t>(c) * KB) : nullptr;
        const float* sgg2_cbase = has_glu ? (sw.sig_g2_all.data() + static_cast<size_t>(c) * KB) : nullptr;
        float* h2_cbase = sw.H2_all.data() + static_cast<size_t>(c) * KB;
        float* hd_cbase = sw.H2_drop.data() + static_cast<size_t>(c) * KB;
        for (int k = 0; k < K; ++k) {
          size_t off = static_cast<size_t>(k) * B;
          size_t off_h1 = static_cast<size_t>(k * H + c) * B;
          float* a2_col = a2_cbase + off;
          float* s2_col = s2_cbase + off;
          const float* g2_col = has_glu ? (g2_cbase + off) : nullptr;
          const float* sgg2_col = has_glu ? (sgg2_cbase + off) : nullptr;
          float* h2_col = h2_cbase + off;
          float* hd_col = hd_cbase + off;
          const float* h1_col = h1_base + off_h1;
          if (hid_thresh_u24 == 0u) {
            if (use_film) {
              for (int bi = 0; bi < B; ++bi) {
                float z = a2_col[bi];
                float sig = 1.0f / (1.0f + s2_col[bi]);
                float s2 = has_pa ? (z + al2 * z * (sig - 1.0f)) : (z * sig);
                if (has_glu) s2 = om_mu2 * s2 + mu2 * ((g2_col[bi] * sgg2_col[bi]) * z);
                a2_col[bi] = sig;
                s2_col[bi] = s2;
                float h2v = s2 * (1.0f + g_col[bi]) + b_col[bi] + 0.5f * h1_col[bi];
                h2_col[bi] = h2v;
                hd_col[bi] = h2v;
              }
            } else {
              for (int bi = 0; bi < B; ++bi) {
                float z = a2_col[bi];
                float sig = 1.0f / (1.0f + s2_col[bi]);
                float s2 = has_pa ? (z + al2 * z * (sig - 1.0f)) : (z * sig);
                if (has_glu) s2 = om_mu2 * s2 + mu2 * ((g2_col[bi] * sgg2_col[bi]) * z);
                a2_col[bi] = sig;
                s2_col[bi] = s2;
                float h2v = s2 + 0.5f * h1_col[bi];
                h2_col[bi] = h2v;
                hd_col[bi] = h2v;
              }
            }
          } else {
            uint64_t cid = static_cast<uint64_t>(k) * 1024ULL + static_cast<uint64_t>(c);
            for (int bi = 0; bi < B; ++bi) {
              float z = a2_col[bi];
              float sig = 1.0f / (1.0f + s2_col[bi]);
              float s2 = has_pa ? (z + al2 * z * (sig - 1.0f)) : (z * sig);
              if (has_glu) s2 = om_mu2 * s2 + mu2 * ((g2_col[bi] * sgg2_col[bi]) * z);
              a2_col[bi] = sig;
              s2_col[bi] = s2;
              float h2v = use_film ? (s2 * (1.0f + g_col[bi]) + b_col[bi] + 0.5f * h1_col[bi])
                                   : (s2 + 0.5f * h1_col[bi]);
              h2_col[bi] = h2v;
              hd_col[bi] = h2v * det_drop_scale(batch_salt, row_ids[bi], 3ULL, cid, hid_thresh_u24, inv_keep_hid);
            }
          }
        }
      }
      for (int k = 0; k < K; ++k) {
        const float* h2_k = sw.H2_drop.data() + static_cast<size_t>(k) * B;
        math::gemm_f32_raw(false, false, B, out_dim, H,
                           h2_k, KB, W_out[k].val.data(), H,
                           sw.Eta_k[k].data(), B, inv_sqrt_H, 0.0f);
      }
    }

    // 2. Output Loss: Independent TabM per-pathway loss
    double* e_tmp = sw.e_tmp.data();
    {
      const double inv_K = 1.0 / static_cast<double>(K);
      for (int bi = 0; bi < B; ++bi) {
        int r = row_ids[bi];
        double wi = sample_weight ? sample_weight[r] : 1.0;
        for (int k = 0; k < K; ++k) {
          if (task == TaskType::Regression) {
            double err_k = base_work(r, 0) + static_cast<double>(sw.Eta_k[k].data()[bi] + b_out.val(0, k)) - y_work[r];
            double ratio_k = err_k / huber_delta;
            sw.dEta_k[k].data()[bi] = static_cast<float>(wi * (err_k / std::sqrt(1.0 + ratio_k * ratio_k)) * inv_b * inv_K);
          } else if (task == TaskType::Binary) {
            double eta = std::clamp(base_work(r, 0) + static_cast<double>(sw.Eta_k[k].data()[bi] + b_out.val(0, k)), -30.0, 30.0);
            double p = 1.0 / (1.0 + std::exp(-eta));
            double y_eff = (label_smooth > 0.0) ? (y_work[r] * (1.0 - label_smooth) + 0.5 * label_smooth) : y_work[r];
            sw.dEta_k[k].data()[bi] = static_cast<float>(wi * (p - y_eff) * inv_b * inv_K);
          } else {
            double max_e = -std::numeric_limits<double>::infinity();
            int cls = std::clamp(static_cast<int>(std::llround(y_work[r])), 0, out_dim - 1);
            for (int oc = 0; oc < out_dim; ++oc) {
              double ev = base_work(r, oc) + static_cast<double>(sw.Eta_k[k].data()[static_cast<size_t>(oc) * B + bi] + b_out.val(oc, k));
              e_tmp[oc] = ev;
              if (ev > max_e) max_e = ev;
            }
            double se = 0.0;
            for (int oc = 0; oc < out_dim; ++oc) {
              e_tmp[oc] = std::exp(std::clamp(e_tmp[oc] - max_e, -60.0, 0.0));
              se += e_tmp[oc];
            }
            double inv_se = (se > 0.0) ? (1.0 / se) : (1.0 / out_dim);
            double ls_base = (label_smooth > 0.0) ? (label_smooth / static_cast<double>(out_dim)) : 0.0;
            double ls_hi = 1.0 - label_smooth;
            for (int oc = 0; oc < out_dim; ++oc) {
              double target = ((oc == cls) ? ls_hi : 0.0) + ls_base;
              sw.dEta_k[k].data()[static_cast<size_t>(oc) * B + bi] =
                  static_cast<float>(wi * (e_tmp[oc] * inv_se - target) * inv_b * inv_K);
            }
          }
        }
      }
    }

    // 3. Backward through heads, FiLM, R2 adapter, Stride-1 RMSNorm & Dropout
    if (use_film) {
      std::memset(sw.dCtx_out.data(), 0, static_cast<size_t>(2 * H) * B * sizeof(float));
    }
    sg.grad_alpha1.setZero();
    sg.grad_alpha2.setZero();
    if (n_layers >= 3) sg.grad_alpha3.setZero();
    if (has_glu) {
      sg.grad_glu_beta2.setZero();
      if (n_layers >= 3) sg.grad_glu_beta3.setZero();
    }

    if (n_layers >= 3) {
      for (int k = 0; k < K; ++k) {
        const float* h3_k = sw.H3_drop.data() + static_cast<size_t>(k) * B;
        float* dh3_k = sw.dH3_all.data() + static_cast<size_t>(k) * B;

        math::gemm_f32_raw(true, false, H, out_dim, B,
                           h3_k, KB, sw.dEta_k[k].data(), B,
                           sg.grad_W_out[k].data(), H, inv_sqrt_H, 0.0f);
        for (int oc = 0; oc < out_dim; ++oc) {
          float s = 0.0f;
          const float* de = sw.dEta_k[k].data() + static_cast<size_t>(oc) * B;
          for (int bi = 0; bi < B; ++bi) s += de[bi];
          sg.grad_b_out(oc, k) = s;
        }
        math::gemm_f32_raw(false, true, B, H, out_dim,
                           sw.dEta_k[k].data(), B, W_out[k].val.data(), H,
                           dh3_k, KB, inv_sqrt_H, 0.0f);
        if (hid_thresh_u24 > 0u) {
          for (int c = 0; c < H; ++c) {
            float* dh3_c = dh3_k + static_cast<size_t>(c) * KB;
            uint64_t cid = static_cast<uint64_t>(k) * 1024ULL + static_cast<uint64_t>(c);
            for (int bi = 0; bi < B; ++bi) {
              dh3_c[bi] *= det_drop_scale(batch_salt, row_ids[bi], 4ULL, cid, hid_thresh_u24, inv_keep_hid);
            }
          }
        }

        for (int c = 0; c < H; ++c) {
          float gb3 = 0.0f;
          float ga3 = 0.0f;
          float gbg3 = 0.0f;
          float ggb3 = 0.0f;
          float al3 = has_pa ? act_alpha3.val(c, 0) : 1.0f;
          float mu3 = has_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta3.val(c, 0), -10.0f, 10.0f)))) : 0.0f;
          float om_mu3 = 1.0f - mu3;
          float dmu3 = mu3 * om_mu3;
          size_t col_off = static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
          const float* dh3_c = sw.dH3_all.data() + col_off;
          const float* s3_c = sw.S3_all.data() + col_off;
          const float* a3_c = sw.A3_all.data() + col_off;
          const float* z3_c = sw.Z3_all.data() + col_off;
          const float* g3_c = has_glu ? (sw.G3_all.data() + col_off) : nullptr;
          const float* sgg3_c = has_glu ? (sw.sig_g3_all.data() + col_off) : nullptr;
          float* da3_c = sw.dA3_all.data() + col_off;
          float* dg3_c = has_glu ? (sw.dG3_all.data() + col_off) : nullptr;
          const float* g_c = use_film ? (sw.Gamma_b.data() + static_cast<size_t>(c) * B) : nullptr;
          float* dg_c = use_film ? (sw.dCtx_out.data() + static_cast<size_t>(c) * B) : nullptr;
          float* db_c = use_film ? (sw.dCtx_out.data() + static_cast<size_t>(H + c) * B) : nullptr;
          for (int bi = 0; bi < B; ++bi) {
            float dh3v = dh3_c[bi];
            float s3v = s3_c[bi];
            float sig = a3_c[bi];
            float ds3 = dh3v;
            if (use_film) {
              float gv = g_c[bi];
              dg_c[bi] += dh3v * s3v * (1.0f - gv * gv);
              db_c[bi] += dh3v;
              ds3 = dh3v * (1.0f + gv);
            }
            float da3;
            if (has_glu) {
              float z = z3_c[bi];
              float a_v = has_pa ? (z + al3 * z * (sig - 1.0f)) : (z * sig);
              float dsilu = sig + (z * sig) * (1.0f - sig);
              float dphi = has_pa ? (1.0f + al3 * (dsilu - 1.0f)) : dsilu;
              float gl = g3_c[bi];
              float sgg = sgg3_c[bi];
              float silu_g = gl * sgg;
              float dsilu_g = sgg + silu_g * (1.0f - sgg);
              da3 = ds3 * (om_mu3 * dphi + mu3 * silu_g);
              float dg3 = ds3 * mu3 * z * dsilu_g;
              dg3_c[bi] = dg3;
              gbg3 += dg3;
              if (has_pa) ga3 += ds3 * om_mu3 * z * (sig - 1.0f);
              ggb3 += ds3 * (silu_g * z - a_v) * dmu3;
            } else if (has_pa) {
              float z = z3_c[bi];
              float dsilu = sig + (z * sig) * (1.0f - sig);
              da3 = ds3 * (1.0f + al3 * (dsilu - 1.0f));
              ga3 += ds3 * z * (sig - 1.0f);
            } else {
              da3 = ds3 * (sig + s3v * (1.0f - sig));
            }
            da3_c[bi] = da3;
            gb3 += da3;
          }
          sg.grad_B3(c, k) = gb3;
          if (has_pa) sg.grad_alpha3(c, 0) += ga3;
          if (has_glu) {
            sg.grad_B3_g(c, k) = gbg3;
            sg.grad_glu_beta3(c, 0) += ggb3;
          }
        }
      }

      math::gemm_f32_raw(true, false, H, H, KB,
                         sw.H2_r3_drop.data(), KB, sw.dA3_all.data(), KB,
                         sg.grad_W3.data(), H, w2_scale, 0.0f);
      if (has_glu) {
        math::gemm_f32_raw(true, false, H, H, KB,
                           sw.H2_r3_drop.data(), KB, sw.dG3_all.data(), KB,
                           sg.grad_W3_g.data(), H, w2_scale, 0.0f);
      }
      math::gemm_f32_raw(false, true, KB, H, H,
                         sw.dA3_all.data(), KB, W3.val.data(), H,
                         sw.dH2_norm.data(), KB, w2_scale, 0.0f);
      if (has_glu) {
        math::gemm_f32_raw(false, true, KB, H, H,
                           sw.dG3_all.data(), KB, W3_g.val.data(), H,
                           sw.dH2_norm.data(), KB, w2_scale, 1.0f);
      }

      sg.grad_R3.setZero();
      for (int k = 0; k < K; ++k) {
        float* ms = sw.ms_buf.data();
        std::memset(ms, 0, static_cast<size_t>(B) * sizeof(float));
        for (int c = 0; c < H; ++c) {
          size_t col_l3 = static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
          float* dhn_c = sw.dH2_norm.data() + col_l3;
          const float* hn_c = sw.H2_norm.data() + col_l3;
          float r3v = R3.val(c, k);
          float gr3 = 0.0f;
          if (hid_thresh_u24 == 0u) {
            for (int bi = 0; bi < B; ++bi) {
              float d_v = dhn_c[bi];
              float yn = hn_c[bi];
              gr3 += d_v * yn;
              float g_yn = d_v * r3v;
              dhn_c[bi] = g_yn;
              ms[bi] += g_yn * yn;
            }
          } else {
            uint64_t cid = static_cast<uint64_t>(k) * 1024ULL + static_cast<uint64_t>(c);
            for (int bi = 0; bi < B; ++bi) {
              float ds = det_drop_scale(batch_salt, row_ids[bi], 3ULL, cid, hid_thresh_u24, inv_keep_hid);
              float d_v = dhn_c[bi];
              float yn = hn_c[bi];
              gr3 += d_v * (yn * ds);
              float g_yn = d_v * r3v * ds;
              dhn_c[bi] = g_yn;
              ms[bi] += g_yn * yn;
            }
          }
          sg.grad_R3(c, k) = gr3;
        }
        for (int bi = 0; bi < B; ++bi) ms[bi] *= inv_H_f;
        const float* inv_r2_k = sw.rms_inv2.data() + static_cast<size_t>(k) * B;
        for (int c = 0; c < H; ++c) {
          size_t col_l2 = static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
          const float* dhn_c = sw.dH2_norm.data() + col_l2;
          const float* hn_c = sw.H2_norm.data() + col_l2;
          const float* dh3_c = sw.dH3_all.data() + col_l2;
          const float* sig2_c = sw.A2_all.data() + col_l2;
          const float* z2_c = sw.Z2_all.data() + col_l2;
          const float* s2_c = sw.S2_all.data() + col_l2;
          const float* g2_c = has_glu ? (sw.G2_all.data() + col_l2) : nullptr;
          const float* sgg2_c = has_glu ? (sw.sig_g2_all.data() + col_l2) : nullptr;
          float* dh2_c = sw.dH2_all.data() + col_l2;
          float* da2_c = sw.dA2_all.data() + col_l2;
          float* dg2_c = has_glu ? (sw.dG2_all.data() + col_l2) : nullptr;
          float gb2 = 0.0f;
          float ga2 = 0.0f;
          float gbg2 = 0.0f;
          float ggb2 = 0.0f;
          float al2 = has_pa ? act_alpha2.val(c, 0) : 1.0f;
          float mu2 = has_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta2.val(c, 0), -10.0f, 10.0f)))) : 0.0f;
          float om_mu2 = 1.0f - mu2;
          float dmu2 = mu2 * om_mu2;
          for (int bi = 0; bi < B; ++bi) {
            float dnorm = inv_r2_k[bi] * (dhn_c[bi] - hn_c[bi] * ms[bi]);
            float dh2 = dnorm + 0.5f * dh3_c[bi];
            dh2_c[bi] = dh2;
            float sig = sig2_c[bi];
            float da2;
            if (has_glu) {
              float z = z2_c[bi];
              float a_v = has_pa ? (z + al2 * z * (sig - 1.0f)) : (z * sig);
              float dsilu = sig + (z * sig) * (1.0f - sig);
              float dphi = has_pa ? (1.0f + al2 * (dsilu - 1.0f)) : dsilu;
              float gl = g2_c[bi];
              float sgg = sgg2_c[bi];
              float silu_g = gl * sgg;
              float dsilu_g = sgg + silu_g * (1.0f - sgg);
              da2 = dh2 * (om_mu2 * dphi + mu2 * silu_g);
              float dg2 = dh2 * mu2 * z * dsilu_g;
              dg2_c[bi] = dg2;
              gbg2 += dg2;
              if (has_pa) ga2 += dh2 * om_mu2 * z * (sig - 1.0f);
              ggb2 += dh2 * (silu_g * z - a_v) * dmu2;
            } else if (has_pa) {
              float z = z2_c[bi];
              float dsilu = sig + (z * sig) * (1.0f - sig);
              da2 = dh2 * (1.0f + al2 * (dsilu - 1.0f));
              ga2 += dh2 * z * (sig - 1.0f);
            } else {
              da2 = dh2 * (sig + s2_c[bi] * (1.0f - sig));
            }
            da2_c[bi] = da2;
            gb2 += da2;
          }
          sg.grad_B2(c, k) = gb2;
          if (has_pa) sg.grad_alpha2(c, 0) += ga2;
          if (has_glu) {
            sg.grad_B2_g(c, k) = gbg2;
            sg.grad_glu_beta2(c, 0) += ggb2;
          }
        }
      }
    } else {
      for (int k = 0; k < K; ++k) {
        const float* h2_k = sw.H2_drop.data() + static_cast<size_t>(k) * B;
        float* dh2_k = sw.dH2_all.data() + static_cast<size_t>(k) * B;

        math::gemm_f32_raw(true, false, H, out_dim, B,
                           h2_k, KB, sw.dEta_k[k].data(), B,
                           sg.grad_W_out[k].data(), H, inv_sqrt_H, 0.0f);
        for (int oc = 0; oc < out_dim; ++oc) {
          float s = 0.0f;
          const float* de = sw.dEta_k[k].data() + static_cast<size_t>(oc) * B;
          for (int bi = 0; bi < B; ++bi) s += de[bi];
          sg.grad_b_out(oc, k) = s;
        }
        math::gemm_f32_raw(false, true, B, H, out_dim,
                           sw.dEta_k[k].data(), B, W_out[k].val.data(), H,
                           dh2_k, KB, inv_sqrt_H, 0.0f);
        if (hid_thresh_u24 > 0u) {
          for (int c = 0; c < H; ++c) {
            float* dh2_c = dh2_k + static_cast<size_t>(c) * KB;
            uint64_t cid = static_cast<uint64_t>(k) * 1024ULL + static_cast<uint64_t>(c);
            for (int bi = 0; bi < B; ++bi) {
              dh2_c[bi] *= det_drop_scale(batch_salt, row_ids[bi], 3ULL, cid, hid_thresh_u24, inv_keep_hid);
            }
          }
        }

        for (int c = 0; c < H; ++c) {
          float gb2 = 0.0f;
          float ga2 = 0.0f;
          float gbg2 = 0.0f;
          float ggb2 = 0.0f;
          float al2 = has_pa ? act_alpha2.val(c, 0) : 1.0f;
          float mu2 = has_glu ? (1.0f / (1.0f + std::exp(-std::clamp(glu_beta2.val(c, 0), -10.0f, 10.0f)))) : 0.0f;
          float om_mu2 = 1.0f - mu2;
          float dmu2 = mu2 * om_mu2;
          size_t col_off = static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
          const float* dh2_c = sw.dH2_all.data() + col_off;
          const float* s2_c = sw.S2_all.data() + col_off;
          const float* a2_c = sw.A2_all.data() + col_off;
          const float* z2_c = sw.Z2_all.data() + col_off;
          const float* g2_c = has_glu ? (sw.G2_all.data() + col_off) : nullptr;
          const float* sgg2_c = has_glu ? (sw.sig_g2_all.data() + col_off) : nullptr;
          float* da2_c = sw.dA2_all.data() + col_off;
          float* dg2_c = has_glu ? (sw.dG2_all.data() + col_off) : nullptr;
          const float* g_c = use_film ? (sw.Gamma_b.data() + static_cast<size_t>(c) * B) : nullptr;
          float* dg_c = use_film ? (sw.dCtx_out.data() + static_cast<size_t>(c) * B) : nullptr;
          float* db_c = use_film ? (sw.dCtx_out.data() + static_cast<size_t>(H + c) * B) : nullptr;
          for (int bi = 0; bi < B; ++bi) {
            float dh2v = dh2_c[bi];
            float s2v = s2_c[bi];
            float sig = a2_c[bi];
            float ds2 = dh2v;
            if (use_film) {
              float gv = g_c[bi];
              dg_c[bi] += dh2v * s2v * (1.0f - gv * gv);
              db_c[bi] += dh2v;
              ds2 = dh2v * (1.0f + gv);
            }
            float da2;
            if (has_glu) {
              float z = z2_c[bi];
              float a_v = has_pa ? (z + al2 * z * (sig - 1.0f)) : (z * sig);
              float dsilu = sig + (z * sig) * (1.0f - sig);
              float dphi = has_pa ? (1.0f + al2 * (dsilu - 1.0f)) : dsilu;
              float gl = g2_c[bi];
              float sgg = sgg2_c[bi];
              float silu_g = gl * sgg;
              float dsilu_g = sgg + silu_g * (1.0f - sgg);
              da2 = ds2 * (om_mu2 * dphi + mu2 * silu_g);
              float dg2 = ds2 * mu2 * z * dsilu_g;
              dg2_c[bi] = dg2;
              gbg2 += dg2;
              if (has_pa) ga2 += ds2 * om_mu2 * z * (sig - 1.0f);
              ggb2 += ds2 * (silu_g * z - a_v) * dmu2;
            } else if (has_pa) {
              float z = z2_c[bi];
              float dsilu = sig + (z * sig) * (1.0f - sig);
              da2 = ds2 * (1.0f + al2 * (dsilu - 1.0f));
              ga2 += ds2 * z * (sig - 1.0f);
            } else {
              da2 = ds2 * (sig + s2v * (1.0f - sig));
            }
            da2_c[bi] = da2;
            gb2 += da2;
          }
          sg.grad_B2(c, k) = gb2;
          if (has_pa) sg.grad_alpha2(c, 0) += ga2;
          if (has_glu) {
            sg.grad_B2_g(c, k) = gbg2;
            sg.grad_glu_beta2(c, 0) += ggb2;
          }
        }
      }
    }

    math::gemm_f32_raw(true, false, H, H, KB,
                       sw.H1_drop.data(), KB, sw.dA2_all.data(), KB,
                       sg.grad_W2.data(), H, w2_scale, 0.0f);
    if (has_glu) {
      math::gemm_f32_raw(true, false, H, H, KB,
                         sw.H1_drop.data(), KB, sw.dG2_all.data(), KB,
                         sg.grad_W2_g.data(), H, w2_scale, 0.0f);
    }
    math::gemm_f32_raw(false, true, KB, H, H,
                       sw.dA2_all.data(), KB, W2.val.data(), H,
                       sw.dH1_norm.data(), KB, w2_scale, 0.0f);
    if (has_glu) {
      math::gemm_f32_raw(false, true, KB, H, H,
                         sw.dG2_all.data(), KB, W2_g.val.data(), H,
                         sw.dH1_norm.data(), KB, w2_scale, 1.0f);
    }

    // Stride-1 contiguous backprop through R2 -> H1 dropout -> Pre-Layer-2 RMSNorm -> + 0.5*dH2 -> SiLU(A1+B1)
    sg.grad_R2.setZero();
    for (int k = 0; k < K; ++k) {
      float* ms = sw.ms_buf.data();
      std::memset(ms, 0, static_cast<size_t>(B) * sizeof(float));
      for (int c = 0; c < H; ++c) {
        size_t col_l2 = static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
        float* dhn_c = sw.dH1_norm.data() + col_l2;
        const float* hn_c = sw.H1_norm.data() + col_l2;
        float r2v = R2.val(c, k);
        float gr2 = 0.0f;
        if (hid_thresh_u24 == 0u) {
          for (int bi = 0; bi < B; ++bi) {
            float d_v = dhn_c[bi];
            float yn = hn_c[bi];
            gr2 += d_v * yn;
            float g_yn = d_v * r2v;
            dhn_c[bi] = g_yn;
            ms[bi] += g_yn * yn;
          }
        } else {
          uint64_t cid = static_cast<uint64_t>(k) * 1024ULL + static_cast<uint64_t>(c);
          for (int bi = 0; bi < B; ++bi) {
            float ds = det_drop_scale(batch_salt, row_ids[bi], 2ULL, cid, hid_thresh_u24, inv_keep_hid);
            float d_v = dhn_c[bi];
            float yn = hn_c[bi];
            gr2 += d_v * (yn * ds);
            float g_yn = d_v * r2v * ds;
            dhn_c[bi] = g_yn;
            ms[bi] += g_yn * yn;
          }
        }
        sg.grad_R2(c, k) = gr2;
      }
      for (int bi = 0; bi < B; ++bi) ms[bi] *= inv_H_f;
      const float* inv_r_k = sw.rms_inv1.data() + static_cast<size_t>(k) * B;
      for (int c = 0; c < H; ++c) {
        size_t col_l2 = static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
        size_t col_in = static_cast<size_t>(k * H + c) * B;
        const float* dhn_c = sw.dH1_norm.data() + col_l2;
        const float* hn_c = sw.H1_norm.data() + col_l2;
        const float* dh2_c = sw.dH2_all.data() + col_l2;
        const float* sig_c = sw.A1_all.data() + col_in;
        const float* z1_c = sw.Z1_all.data() + col_in;
        const float* h1_c = sw.H1_all.data() + col_in;
        float* da1_c = sw.dA1_all.data() + col_in;
        float gb1 = 0.0f;
        float ga1 = 0.0f;
        float al1 = has_pa ? act_alpha1.val(c, 0) : 1.0f;
        for (int bi = 0; bi < B; ++bi) {
          float dnorm = inv_r_k[bi] * (dhn_c[bi] - hn_c[bi] * ms[bi]);
          float dh1 = dnorm + 0.5f * dh2_c[bi];
          float sig = sig_c[bi];
          float da1;
          if (has_pa) {
            float z = z1_c[bi];
            float dsilu = sig + (z * sig) * (1.0f - sig);
            da1 = dh1 * (1.0f + al1 * (dsilu - 1.0f));
            ga1 += dh1 * z * (sig - 1.0f);
          } else {
            da1 = dh1 * (sig + h1_c[bi] * (1.0f - sig));
          }
          da1_c[bi] = da1;
          gb1 += da1;
        }
        sg.grad_B1(c, k) = gb1;
        if (has_pa) sg.grad_alpha1(c, 0) += ga1;
      }
    }

    // 4. Packed context backward GEMM + Fused Layer-1 backward GEMM (P6)
    if (ctx_pack_cols > 0) {
      math::gemm_f32_raw(false, false, d_ctx, ctx_pack_cols, B,
                         C_rm_ptr, d_ctx, sw.dCtx_out.data(), B,
                         sw.grad_ctx_pack.data(), d_ctx, inv_sqrt_dctx, 0.0f);
      for (int c = 0; c < H; ++c) {
        std::memcpy(sg.grad_Gamma.col(c).data(), sw.grad_ctx_pack.col(c).data(),
                    static_cast<size_t>(d_ctx) * sizeof(float));
        std::memcpy(sg.grad_Beta.col(c).data(), sw.grad_ctx_pack.col(H + c).data(),
                    static_cast<size_t>(d_ctx) * sizeof(float));
      }
    }

    if (d_static > 0) {
      math::gemm_f32_raw(false, false, d_static, KH, B,
                         X_st_ptr, d_static, sw.dA1_all.data(), B,
                         sw.grad_W1_eff.data(), d_in, w1_scale, 0.0f);
    }
    if (d_train > 0) {
      math::gemm_f32_raw(true, false, d_train, KH, B,
                         sw.X_tr_b.data(), B, sw.dA1_all.data(), B,
                         sw.grad_W1_eff.data() + d_static, d_in, w1_scale, 0.0f);
    }

    sg.grad_W1.setZero();
    sg.grad_R_in.setZero();
    sg.grad_s_in.setZero();
    const bool has_sin = use_input_scaling && (s_in.val.rows() == d_in);
    const float* sinp = has_sin ? s_in.val.data() : nullptr;
    float* gsin = sg.grad_s_in.data();
    for (int k = 0; k < K; ++k) {
      const float* rk = R_in.val.col(k).data();
      float* grk = sg.grad_R_in.col(k).data();
      for (int h = 0; h < H; ++h) {
        const float* ge = sw.grad_W1_eff.col(k * H + h).data();
        float* gw1 = sg.grad_W1.col(h).data();
        const float* w1h = W1.val.col(h).data();
        if (sinp) {
          for (int c = 0; c < d_in; ++c) {
            float g_val = ge[c];
            float sv = sinp[c];
            gw1[c] += g_val * rk[c] * sv;
            grk[c] += g_val * w1h[c] * sv;
            gsin[c] += g_val * w1h[c] * rk[c];
          }
        } else {
          for (int c = 0; c < d_in; ++c) {
            float g_val = ge[c];
            gw1[c] += g_val * rk[c];
            grk[c] += g_val * w1h[c];
          }
        }
      }
    }

    if (d_train == 0) return;

    // Backprop ONLY through the d_train trainable embedding columns (P6 eliminates 89% of dXk!)
    math::gemm_f32_raw(false, true, B, d_train, KH,
                       sw.dA1_all.data(), B, bp.W1_eff.data() + d_static, d_in,
                       sw.dX_tr_b.data(), B, w1_scale, 0.0f);
    if (in_thresh_u24 > 0u) {
      for (int c = 0; c < d_train; ++c) {
        float* col_p = sw.dX_tr_b.data() + static_cast<size_t>(c) * B;
        uint64_t cid = static_cast<uint64_t>(d_static + c);
        for (int bi = 0; bi < B; ++bi) {
          col_p[bi] *= det_drop_scale(batch_salt, row_ids[bi], 1ULL, cid, in_thresh_u24, inv_keep_in);
        }
      }
    }

    // 5. Implicit reverse suffix-sum PLE-LR backward + Periodic [cos, sin] backward
    if (n_ple > 0) {
      for (int p = 0; p < n_ple; ++p) {
        std::fill(sw.acc_pref.begin(), sw.acc_pref.begin() + ple_bins * kPleEmb, 0.0f);
        std::fill(sw.acc_frac.begin(), sw.acc_frac.begin() + ple_bins * kPleEmb, 0.0f);
        std::fill(sw.grad_ple_b.begin(), sw.grad_ple_b.begin() + kPleEmb, 0.0f);
        for (int c = 0; c < kPleEmb; ++c) {
          const float* dx_col = sw.dX_tr_b.data() + static_cast<size_t>(p * kPleEmb + c) * B;
          const float* out_col = sw.X_tr_b.data() + static_cast<size_t>(p * kPleEmb + c) * B;
          const float* sig_col = sw.X_ple_sig.data() + static_cast<size_t>(p * kPleEmb + c) * B;
          float gb = 0.0f;
          for (int bi = 0; bi < B; ++bi) {
            int r = row_ids[bi];
            float ds = (in_thresh_u24 > 0u)
                           ? det_drop_scale(batch_salt, r, 1ULL, static_cast<uint64_t>(d_static + p * kPleEmb + c),
                                            in_thresh_u24, inv_keep_in)
                           : 1.0f;
            float clean_y = (ds > 0.0f) ? (out_col[bi] / ds) : 0.0f;
            float sig = sig_col[bi];
            float dz = dx_col[bi] * (sig + clean_y * (1.0f - sig));
            gb += dz;
            uint8_t ms = ple_m_rm(r, p);
            if (ms < ple_bins) {
              sw.acc_pref[static_cast<size_t>(ms) * kPleEmb + c] += dz;
              sw.acc_frac[static_cast<size_t>(ms) * kPleEmb + c] += dz * ple_f_rm(r, p);
            }
          }
          sg.grad_ple_bias(p, c) = gb;
          float suf = 0.0f;
          float* gw = sg.grad_ple_W[p].col(c).data();
          const float* pm_c = ple_mult.data() + p * ple_bins;
          const float* mu_c = ple_mean.data() + p * ple_bins;
          for (int mb = ple_bins - 1; mb >= 0; --mb) {
            float g_m = suf + sw.acc_frac[static_cast<size_t>(mb) * kPleEmb + c] - mu_c[mb] * gb;
            gw[mb] = g_m * pm_c[mb];
            suf += sw.acc_pref[static_cast<size_t>(mb) * kPleEmb + c];
          }
        }
      }
    }

    if (n_per > 0) {
      const int per_col0 = n_ple * kPleEmb;
      for (int u = 0; u < n_per; ++u) {
        const Eigen::MatrixXf& CS = sw.cache_CS[u];
        for (int c = 0; c < d_proj; ++c) {
          const float* dx_col = sw.dX_tr_b.data() + static_cast<size_t>(per_col0 + u * d_proj + c) * B;
          const float* out_col = sw.X_tr_b.data() + static_cast<size_t>(per_col0 + u * d_proj + c) * B;
          const float* sig_col = sw.cache_Ps[u].data() + static_cast<size_t>(c) * B;
          float* dpre = sw.per_pre.data() + static_cast<size_t>(c) * B;
          float gb = 0.0f;
          for (int bi = 0; bi < B; ++bi) {
            float ds = (in_thresh_u24 > 0u)
                           ? det_drop_scale(batch_salt, row_ids[bi], 1ULL,
                                            static_cast<uint64_t>(d_static + per_col0 + u * d_proj + c),
                                            in_thresh_u24, inv_keep_in)
                           : 1.0f;
            float clean_y = (ds > 0.0f) ? (out_col[bi] / ds) : 0.0f;
            float sig = sig_col[bi];
            float d = dx_col[bi] * (sig + clean_y * (1.0f - sig));
            dpre[bi] = d;
            gb += d;
          }
          sg.grad_per_bias(u, c) = gb;
        }
        math::gemm_f32_raw(true, false, 2 * k_freq, d_proj, B,
                           CS.data(), B, sw.per_pre.data(), B,
                           sg.grad_per_W[u].data(), 2 * k_freq, 1.0f, 0.0f);
        math::gemm_f32_raw(false, true, B, 2 * k_freq, d_proj,
                           sw.per_pre.data(), B, per_W[u].val.data(), 2 * k_freq,
                           sw.grad_CS.data(), B, 1.0f, 0.0f);
        const float* xp_col = sw.X_per_b.data() + static_cast<size_t>(u) * B;
        for (int f = 0; f < k_freq; ++f) {
          const float* g_cos = sw.grad_CS.data() + static_cast<size_t>(f) * B;
          const float* g_sin = sw.grad_CS.data() + static_cast<size_t>(k_freq + f) * B;
          const float* v_cos = CS.data() + static_cast<size_t>(f) * B;
          const float* v_sin = CS.data() + static_cast<size_t>(k_freq + f) * B;
          float sum_om = 0.0f;
          for (int bi = 0; bi < B; ++bi) {
            float gth = g_sin[bi] * v_cos[bi] - g_cos[bi] * v_sin[bi];
            sum_om += xp_col[bi] * gth;
          }
          sg.grad_per_om(u, f) = kTwoPi * sum_om;
        }
      }
    }
    if (n_cat > 0) {
      int cat_off = n_ple * kPleEmb + n_per * d_proj;
      for (int c = 0; c < n_cat; ++c) {
        const int dm = cat_dims[c];
        const int crd = cat_card[c];
        sg.grad_cat_E[c].setZero();
        Eigen::MatrixXf& gEc = sg.grad_cat_E[c];
        for (int u = 0; u < dm; ++u) {
          const float* dx_col = sw.dX_tr_b.data() + static_cast<size_t>(cat_off + u) * B;
          float* ge_col = gEc.col(u).data();
          for (int bi = 0; bi < B; ++bi) {
            int r = row_ids[bi];
            int slot = std::min(static_cast<int>(cat_b_rm(r, c)), crd - 1);
            ge_col[slot] += dx_col[bi];
          }
        }
        cat_off += dm;
      }
    }
  }

  // Evaluate rows using compact reusable L2-resident ping-pong workspace (zero per-call mmap storm)
  void eval_rows(const RowMatXf& X_st_rm, const RowMatU8& ple_m_rm, const RowMatXf& ple_f_rm,
                 const RowMatXf& X_per_rm, const RowMatU16& cat_b_rm, const RowMatXf& C_ctx_rm,
                 const std::vector<float>& ple_mean, const std::vector<float>& ple_mult,
                 const std::vector<int>& rows,
                 Eigen::MatrixXd& out_delta,
                 const Eigen::MatrixXd* P_nn_f, const Eigen::VectorXd* h_mean_f,
                 Eigen::MatrixXd* out_z_nn, Eigen::MatrixXd* out_h_raw = nullptr,
                 Eigen::VectorXd* out_sigma_nn = nullptr) const {
    const int n_eval = rows.empty() ? static_cast<int>(X_st_rm.rows()) : static_cast<int>(rows.size());
    if (n_eval <= 0) return;

    BatchPrecomp bp;
    bp.build(*this, ple_mean, ple_mult);

    // Pure function of n_eval (independent of thread count) for strict 1T == 8T bitwise determinism
    const int kEvalChunk = (n_eval >= 16384) ? 512 : 256;
    const int chunk = std::min(n_eval, kEvalChunk);
    const int chunk_ld = (chunk + 3) & ~3;
    const int n_chunks = (n_eval + chunk - 1) / chunk;
    const int* row_ids = rows.empty() ? nullptr : rows.data();
    const int ctx_pack_cols = use_film ? 2 * H : 0;
    const float inv_sqrt_din = 1.0f / std::sqrt(static_cast<float>(std::max(1, d_in)));
    const float inv_sqrt_dctx = 1.0f / std::sqrt(static_cast<float>(std::max(1, d_ctx)));
    const float inv_sqrt_H = 1.0f / std::sqrt(static_cast<float>(std::max(1, H)));
    const float w1_scale = 1.55f * inv_sqrt_din;
    const float w2_scale = 1.60f * inv_sqrt_H;
    const float inv_H_f = 1.0f / static_cast<float>(std::max(1, H));
    const int q_nn_use = (out_z_nn && P_nn_f && h_mean_f && P_nn_f->rows() == H && h_mean_f->size() == H)
                             ? static_cast<int>(P_nn_f->cols())
                             : 0;
    const bool need_h = (out_h_raw != nullptr) || (q_nn_use > 0);
    const double inv_K = 1.0 / static_cast<double>(K);
    const double inv_out_d = 1.0 / static_cast<double>(out_dim);

    auto run_eval_chunk = [&](int ch, trunk_detail::EvalThreadScratch& tls) {
        const int st = ch * chunk;
        const int B = std::min(chunk, n_eval - st);
        const int B_ld = (B + 3) & ~3;

        // 1. Gather static + trainable embeddings into unified ColMajor X_in (B_ld x d_in)
        if (d_static > 0) {
          gather_rows_to_colmajor(X_st_rm, row_ids, st, B, d_static, tls.X_in.data(), B_ld, tls.tmp_xst_rm);
        }
        if (ctx_pack_cols > 0) {
          const float* C_rm_ptr = gather_rows_rowmajor_view(C_ctx_rm, row_ids, st, B, d_ctx, tls.tmp_ctx_rm);
          math::gemm_f32_raw(true, false, B, ctx_pack_cols, d_ctx,
                             C_rm_ptr, d_ctx, bp.W_ctx_pack.data(), d_ctx,
                             tls.Ctx_out.data(), B, inv_sqrt_dctx, 0.0f);
          math::vtanh_f32(B * H, tls.Ctx_out.data(), tls.Gamma_c.data());
        }

        if (n_ple > 0) {
          const int stride_p = (ple_bins + 1) * kPleEmb;
          for (int p = 0; p < n_ple; ++p) {
            const float* pr = bp.ple_pref.data() + static_cast<size_t>(p) * stride_p;
            const float* wm_p = ple_W[p].val.data();
            const float* pm_c = ple_mult.data() + p * ple_bins;
            for (int c = 0; c < kPleEmb; ++c) {
              const float be = bp.ple_beff[p * kPleEmb + c];
              float* __restrict__ dst = tls.X_in.data() + static_cast<size_t>(d_static + p * kPleEmb + c) * B_ld;
              const float* wm_c = wm_p + static_cast<size_t>(c) * ple_bins;
              for (int bi = 0; bi < B; ++bi) {
                int r = row_ids ? row_ids[st + bi] : (st + bi);
                uint8_t ms = ple_m_rm(r, p);
                float f = ple_f_rm(r, p);
                dst[bi] = (ms >= ple_bins)
                              ? be
                              : (be + pr[ms * kPleEmb + c] + f * pm_c[ms] * wm_c[ms]);
              }
              int bi = 0;
#if defined(__aarch64__)
              for (; bi + 3 < B; bi += 4) {
                float32x4_t zv = vld1q_f32(dst + bi);
                vst1q_f32(dst + bi, vmulq_f32(zv, trunk_detail::vfast_sigmoid_clamped20_f32(zv)));
              }
#endif
              for (; bi < B; ++bi) {
                float z = dst[bi];
                dst[bi] = z * trunk_detail::fast_sigmoid_clamped20(z);
              }
            }
          }
        }
        if (n_per > 0) {
          gather_rows_to_colmajor(X_per_rm, row_ids, st, B, n_per, tls.X_per_c.data(), B, tls.tmp_per_rm);
          const int per_col0 = d_static + n_ple * kPleEmb;
          for (int u = 0; u < n_per; ++u) {
            const float* xp = tls.X_per_c.data() + static_cast<size_t>(u) * B;
            float* out_u = tls.X_in.data() + static_cast<size_t>(per_col0 + u * d_proj) * B_ld;
            trunk_detail::periodic_feature_fwd(
                xp, B, k_freq, d_proj,
                &per_omega.val(u, 0), static_cast<int>(per_omega.val.outerStride()),
                per_W[u].val.data(),
                &per_bias.val(u, 0), static_cast<int>(per_bias.val.outerStride()),
                tls.th_buf.data(), tls.CS_buf.data(), tls.per_pre_c.data(),
                out_u, B_ld, nullptr, 0);
          }
        }
        if (n_cat > 0) {
          int cat_off = d_static + n_ple * kPleEmb + n_per * d_proj;
          for (int c = 0; c < n_cat; ++c) {
            const int dm = cat_dims[c];
            const int crd = cat_card[c];
            const Eigen::MatrixXf& Ec = cat_E[c].val;
            for (int u = 0; u < dm; ++u) {
              const float* e_col = Ec.col(u).data();
              float* __restrict__ dst = tls.X_in.data() + static_cast<size_t>(cat_off + u) * B_ld;
              for (int bi = 0; bi < B; ++bi) {
                int r = row_ids ? row_ids[st + bi] : (st + bi);
                int slot = std::min(static_cast<int>(cat_b_rm(r, c)), crd - 1);
                dst[bi] = e_col[slot];
              }
            }
            cat_off += dm;
          }
        }

        if (need_h) {
          std::memset(tls.h_sum.data(), 0, static_cast<size_t>(B) * static_cast<size_t>(H) * sizeof(double));
        }

        float* buf0 = tls.buf0.data();
        float* buf1 = tls.buf1.data();
        float* buf2 = tls.buf2.data();
        const float* g_ptr = use_film ? tls.Gamma_c.data() : nullptr;
        const float* b_ptr = use_film ? (tls.Ctx_out.data() + static_cast<size_t>(H) * B) : nullptr;

        // 2. Pathway-sequential L2-resident ping-pong forward across k = 0..K-1
        const bool has_pa_ev = use_param_act && (act_alpha1.val.rows() == H) && (act_alpha2.val.rows() == H) &&
                               (n_layers < 3 || act_alpha3.val.rows() == H);
        const bool has_glu_ev = use_glu && (W2_g.val.rows() == H) && (W2_g.val.cols() == H) &&
                                (B2_g.val.rows() == H) && (B2_g.val.cols() == K) && (glu_beta2.val.rows() == H) &&
                                (n_layers < 3 || ((W3_g.val.rows() == H) && (W3_g.val.cols() == H) &&
                                                  (B3_g.val.rows() == H) && (B3_g.val.cols() == K) && (glu_beta3.val.rows() == H)));
        const float* al1_ev = has_pa_ev ? act_alpha1.val.data() : nullptr;
        const float* al2_ev = has_pa_ev ? act_alpha2.val.data() : nullptr;
        const float* al3_ev = (has_pa_ev && n_layers >= 3) ? act_alpha3.val.data() : nullptr;
        float* buf_g = has_glu_ev ? tls.buf_g.data() : nullptr;
        for (int k = 0; k < K; ++k) {
          const float* w1_eff_k = bp.W1_eff.data() + static_cast<size_t>(k * H) * static_cast<size_t>(d_in);
          math::gemm_f32_raw(false, false, B, H, d_in,
                             tls.X_in.data(), B_ld, w1_eff_k, d_in,
                             buf0, B_ld, w1_scale, 0.0f);

          // Fused L1 SiLU + RMSNorm1 + R2: buf0 -> buf0 (H1), buf1 (H1_norm * R2)
          trunk_detail::eval_fused_silu_skip_rmsnorm_r(
              buf0, B_ld, nullptr, 0,
              B1.val.col(k).data(), R2.val.col(k).data(),
              buf0, B_ld, buf1, B_ld, B, H, inv_H_f, al1_ev);

          // L2 GEMM: buf2 = w2_scale * buf1 @ W2 [+ buf_g = w2_scale * buf1 @ W2_g if SwiGLU]
          math::gemm_f32_raw(false, false, B, H, H,
                             buf1, B_ld, W2.val.data(), H,
                             buf2, B_ld, w2_scale, 0.0f);
          if (has_glu_ev) {
            math::gemm_f32_raw(false, false, B, H, H,
                               buf1, B_ld, W2_g.val.data(), H,
                               buf_g, B_ld, w2_scale, 0.0f);
          }

          if (n_layers >= 3) {
            // Fused L2 SiLU/SwiGLU + Skip(0.5*H1) + RMSNorm2 + R3: (buf2, buf0) -> buf0 (H2), buf1 (H2_norm * R3)
            trunk_detail::eval_fused_silu_skip_rmsnorm_r(
                buf2, B_ld, buf0, B_ld,
                B2.val.col(k).data(), R3.val.col(k).data(),
                buf0, B_ld, buf1, B_ld, B, H, inv_H_f, al2_ev,
                buf_g, B_ld, has_glu_ev ? B2_g.val.col(k).data() : nullptr,
                has_glu_ev ? glu_beta2.val.data() : nullptr);

            // L3 GEMM: buf2 = w2_scale * buf1 @ W3 [+ buf_g = w2_scale * buf1 @ W3_g if SwiGLU]
            math::gemm_f32_raw(false, false, B, H, H,
                               buf1, B_ld, W3.val.data(), H,
                               buf2, B_ld, w2_scale, 0.0f);
            if (has_glu_ev) {
              math::gemm_f32_raw(false, false, B, H, H,
                                 buf1, B_ld, W3_g.val.data(), H,
                                 buf_g, B_ld, w2_scale, 0.0f);
            }

            // Fused L3 SiLU/SwiGLU + FiLM + Skip(0.5*H2) in-place into buf2
            trunk_detail::eval_fused_last_silu_film_skip(
                buf2, B_ld, buf0, B_ld, B3.val.col(k).data(),
                g_ptr, B, b_ptr, B, B, H, al3_ev,
                buf_g, B_ld, has_glu_ev ? B3_g.val.col(k).data() : nullptr,
                has_glu_ev ? glu_beta3.val.data() : nullptr);
          } else {
            // Fused L2 SiLU/SwiGLU + FiLM + Skip(0.5*H1) in-place into buf2
            trunk_detail::eval_fused_last_silu_film_skip(
                buf2, B_ld, buf0, B_ld, B2.val.col(k).data(),
                g_ptr, B, b_ptr, B, B, H, al2_ev,
                buf_g, B_ld, has_glu_ev ? B2_g.val.col(k).data() : nullptr,
                has_glu_ev ? glu_beta2.val.data() : nullptr);
          }

          // Output head into eta_k[k] (B x out_dim ColMajor)
          float* ek_dst = tls.eta_k.data() + static_cast<size_t>(k) * static_cast<size_t>(B) * static_cast<size_t>(out_dim);
          if (out_dim == 1) {
            trunk_detail::head_fwd_dim1(buf2, B_ld, W_out[k].val.data(), b_out.val(0, k),
                                        inv_sqrt_H, B, H, ek_dst);
          } else {
            math::gemm_f32_raw(false, false, B, out_dim, H,
                               buf2, B_ld, W_out[k].val.data(), H,
                               ek_dst, B, inv_sqrt_H, 0.0f);
            for (int oc = 0; oc < out_dim; ++oc) {
              const float bk = b_out.val(oc, k);
              float* __restrict__ oc_p = ek_dst + static_cast<size_t>(oc) * B;
              for (int bi = 0; bi < B; ++bi) oc_p[bi] += bk;
            }
          }

          if (need_h) {
            for (int c = 0; c < H; ++c) {
              const float* __restrict__ hc = buf2 + static_cast<size_t>(c) * B_ld;
              double* __restrict__ hs = tls.h_sum.data() + static_cast<size_t>(c) * B;
              for (int bi = 0; bi < B; ++bi) hs[bi] += static_cast<double>(hc[bi]);
            }
          }
        }

        // 3. Finalize mean delta (or exact TabM probability-space BMA), epistemic sigma_nn, raw hidden state, and z_nn projection
        const size_t k_stride_ek = static_cast<size_t>(B) * static_cast<size_t>(out_dim);
        const bool do_bma = use_bma && (static_cast<int>(bma_prior.size()) >= out_dim);
        if (do_bma && out_dim == 1) {
          const double p0 = static_cast<double>(bma_prior[0]);
          double* __restrict__ od_col = out_delta.col(0).data() + st;
          for (int bi = 0; bi < B; ++bi) {
            double sp = 0.0;
            for (int k = 0; k < K; ++k) {
              double ek = static_cast<double>(tls.eta_k[static_cast<size_t>(k) * k_stride_ek + bi]);
              double zc = std::clamp(p0 + ts_beta * ek, -30.0, 30.0);
              sp += 1.0 / (1.0 + std::exp(-zc));
            }
            double pb = std::clamp(sp * inv_K, 1e-7, 1.0 - 1e-7);
            od_col[bi] = std::log(pb / (1.0 - pb)) - p0;
          }
        } else if (do_bma && out_dim >= 2) {
          std::vector<double> psum(out_dim, 0.0), zrow(out_dim, 0.0);
          for (int bi = 0; bi < B; ++bi) {
            std::fill(psum.begin(), psum.end(), 0.0);
            for (int k = 0; k < K; ++k) {
              const size_t k_base = static_cast<size_t>(k) * k_stride_ek + bi;
              double mz = -1e300;
              for (int oc = 0; oc < out_dim; ++oc) {
                double z = static_cast<double>(bma_prior[oc]) +
                           ts_beta * static_cast<double>(tls.eta_k[k_base + static_cast<size_t>(oc) * B]);
                zrow[oc] = z;
                if (z > mz) mz = z;
              }
              double se = 0.0;
              for (int oc = 0; oc < out_dim; ++oc) {
                double ev = std::exp(std::clamp(zrow[oc] - mz, -60.0, 0.0));
                zrow[oc] = ev;
                se += ev;
              }
              double inv_se = 1.0 / std::max(1e-300, se);
              for (int oc = 0; oc < out_dim; ++oc) psum[oc] += zrow[oc] * inv_se;
            }
            double lmean = 0.0;
            for (int oc = 0; oc < out_dim; ++oc) {
              double lv = std::log(std::clamp(psum[oc] * inv_K, 1e-7, 1.0));
              psum[oc] = lv;
              lmean += lv;
            }
            lmean /= static_cast<double>(out_dim);
            for (int oc = 0; oc < out_dim; ++oc) {
              out_delta(st + bi, oc) = (psum[oc] - lmean) - static_cast<double>(bma_prior[oc]);
            }
          }
        } else {
          for (int oc = 0; oc < out_dim; ++oc) {
            double* __restrict__ od_col = out_delta.col(oc).data() + st;
            const size_t oc_off = static_cast<size_t>(oc) * B;
            for (int bi = 0; bi < B; ++bi) {
              double dv = 0.0;
              for (int k = 0; k < K; ++k) {
                dv += static_cast<double>(tls.eta_k[static_cast<size_t>(k) * k_stride_ek + oc_off + bi]);
              }
              od_col[bi] = dv * inv_K;
            }
          }
        }
        if (out_sigma_nn) {
          double* __restrict__ sig_out = out_sigma_nn->data() + st;
          for (int bi = 0; bi < B; ++bi) {
            double var_acc = 0.0;
            for (int oc = 0; oc < out_dim; ++oc) {
              const size_t oc_off = static_cast<size_t>(oc) * B + bi;
              double dv = 0.0;
              for (int k = 0; k < K; ++k) {
                dv += static_cast<double>(tls.eta_k[static_cast<size_t>(k) * k_stride_ek + oc_off]);
              }
              dv *= inv_K;
              for (int k = 0; k < K; ++k) {
                double diff = static_cast<double>(tls.eta_k[static_cast<size_t>(k) * k_stride_ek + oc_off]) - dv;
                var_acc += inv_K * diff * diff;
              }
            }
            sig_out[bi] = std::sqrt(std::max(0.0, var_acc * inv_out_d));
          }
        }
        if (need_h) {
          for (int c = 0; c < H; ++c) {
            double* __restrict__ hs = tls.h_sum.data() + static_cast<size_t>(c) * B;
            if (out_h_raw && q_nn_use > 0) {
              double* __restrict__ hr = out_h_raw->col(c).data() + st;
              const double hm = (*h_mean_f)(c);
              for (int bi = 0; bi < B; ++bi) {
                double hv = hs[bi] * inv_K;
                hr[bi] = hv;
                hs[bi] = hv - hm;
              }
            } else if (out_h_raw) {
              double* __restrict__ hr = out_h_raw->col(c).data() + st;
              for (int bi = 0; bi < B; ++bi) hr[bi] = hs[bi] * inv_K;
            } else {
              const double hm = (*h_mean_f)(c);
              for (int bi = 0; bi < B; ++bi) hs[bi] = hs[bi] * inv_K - hm;
            }
          }
          if (q_nn_use > 0) {
            math::gemm_f64_raw(false, false, B, q_nn_use, H,
                               tls.h_sum.data(), B, P_nn_f->data(), H,
                               tls.z_chunk.data(), B, 1.0, 0.0);
            for (int m = 0; m < q_nn_use; ++m) {
              std::memcpy(out_z_nn->col(m).data() + st,
                          tls.z_chunk.data() + static_cast<size_t>(m) * B,
                          static_cast<size_t>(B) * sizeof(double));
            }
          }
        }
    };

    const int n_thr_cap = trunk_detail::trunk_omp_threads();
#ifdef _OPENMP
    const bool par = !math::is_omp_disabled() && (n_thr_cap > 1) && (n_chunks >= 2) && (n_eval >= 512) &&
                     (omp_in_parallel() == 0);
    if (par) {
      const int n_thr_use = std::min(n_thr_cap, n_chunks);
#pragma omp parallel num_threads(n_thr_use)
      {
        trunk_detail::ScopedSingleThreadBlas blas_guard;
        thread_local trunk_detail::EvalThreadScratch tls;
        tls.ensure(chunk, chunk_ld, K, H, d_in, n_per, k_freq, d_proj, out_dim, use_film, need_h, q_nn_use, use_glu);
#pragma omp for schedule(dynamic, 1)
        for (int ch = 0; ch < n_chunks; ++ch) {
          run_eval_chunk(ch, tls);
        }
      }
    } else
#endif
    {
      trunk_detail::ScopedSingleThreadBlas blas_guard;
      thread_local trunk_detail::EvalThreadScratch tls;
      tls.ensure(chunk, chunk_ld, K, H, d_in, n_per, k_freq, d_proj, out_dim, use_film, need_h, q_nn_use, use_glu);
      for (int ch = 0; ch < n_chunks; ++ch) {
        run_eval_chunk(ch, tls);
      }
    }
  }

#ifdef TABWEAVE_USE_METAL
  struct MetalPostEvalReq {
    const std::vector<int>* oof_rows = nullptr;
    Eigen::MatrixXd* out_oof_delta = nullptr;
    Eigen::VectorXd* out_oof_sigma = nullptr;
    Eigen::MatrixXd* out_oof_h_raw = nullptr;
    bool* oof_ok = nullptr;

    const std::vector<int>* ext_rows = nullptr;
    Eigen::MatrixXd* out_ext_delta = nullptr;
    bool* ext_ok = nullptr;
  };
#endif

  void train_fold(const RowMatXf& X_st_rm, const RowMatU8& ple_m_rm, const RowMatXf& ple_f_rm,
                  const RowMatXf& X_per_rm, const RowMatU16& cat_b_rm, const RowMatXf& C_ctx_rm,
                  const std::vector<float>& ple_mean, const std::vector<float>& ple_mult,
                  const std::vector<double>& y_work, const Eigen::MatrixXd& base_work,
                  const std::vector<int>& tr_rows, const std::vector<int>& va_rows,
                  TaskType task, const TrunkConfig& cfg, double eff_wd, double huber_delta,
                  double out_lr_scale, int seed, int fold_idx = 0, double y_scale = 1.0,
                  bool parallel_slices = false, const double* sample_weight = nullptr,
                  int n_raw_cols = -1, bool use_metal = false
#ifdef TABWEAVE_USE_METAL
                  , const metal_backend::MetalDatasetHandle* shared_metal_ds = nullptr,
                  bool dedicated_metal_queue = false,
                  const MetalPostEvalReq* post_eval_req = nullptr
#endif
  ) {
    int n_tr = static_cast<int>(tr_rows.size());
    int n_va = static_cast<int>(va_rows.size());
    if (n_tr < 8 || n_va < 2) return;

    used_metal_fit = false;

    std::mt19937 rng(static_cast<uint32_t>(seed));
    int eff_batch = std::min(n_tr, std::max(24, cfg.batch_size));
    if (n_tr <= 400) eff_batch = std::min(eff_batch, 48);

    std::vector<double> y_va(n_va);
    std::vector<double> sw_va;
    double sum_sw_va = static_cast<double>(n_va);
    if (sample_weight) {
      sw_va.resize(n_va);
      sum_sw_va = 0.0;
    }
    Eigen::MatrixXd base_va(n_va, out_dim);
    for (int i = 0; i < n_va; ++i) {
      int r = va_rows[i];
      y_va[i] = y_work[r];
      if (sample_weight) {
        sw_va[i] = sample_weight[r];
        sum_sw_va += sw_va[i];
      }
      for (int oc = 0; oc < out_dim; ++oc) base_va(i, oc) = base_work(r, oc);
    }
    const double* sw_va_ptr = sample_weight ? sw_va.data() : nullptr;

    const int eff_raw_cols = (n_raw_cols > 0) ? n_raw_cols : d_static;
    // Scale dropout conservatively by N when FiLM-residual; use raw-column-aware TabM dropout when direct
    double p_in = 0.0;
    double p_hid = 0.0;
    if (use_film) {
      p_in = (n_tr >= 80000) ? 0.0 : ((n_tr >= 5000) ? 0.08 : 0.10);
      if (d_static <= 4 && d_train == 0) p_in = 0.0;
      else if (d_in <= 12) p_in *= static_cast<double>(d_in) / 12.0;
      p_hid = (n_tr >= 80000) ? 0.0 : ((n_tr >= 5000) ? 0.15 : 0.22);
      if (n_tr < 500 && H <= 32) p_hid = 0.10;
    } else {
      if (task == TaskType::Regression) {
        p_in = (eff_raw_cols >= 24 && n_tr < 2000) ? 0.05 : 0.0;
        if (n_tr < 600) {
          p_hid = (eff_raw_cols <= 8) ? 0.08 : 0.12;
        } else if (n_tr < 2000) {
          p_hid = (eff_raw_cols <= 16) ? 0.05 : 0.08;
        } else {
          p_hid = (eff_raw_cols <= 16) ? 0.04 : ((n_tr >= 50000) ? 0.04 : 0.08);
        }
      } else {
        p_in = (eff_raw_cols >= 24 && n_tr < 1500) ? 0.08 : 0.0;
        p_hid = (n_tr < 1000) ? 0.15 : ((n_tr >= 50000) ? 0.05 : ((n_tr >= 5000) ? 0.08 : 0.12));
      }
    }
    if (std::isfinite(cfg.dropout_mult) && cfg.dropout_mult >= 0.0) {
      p_in = std::clamp(p_in * cfg.dropout_mult, 0.0, 0.35);
      p_hid = std::clamp(p_hid * cfg.dropout_mult, 0.0, 0.50);
    }
    const uint32_t in_thresh_u24 = (p_in > 1e-4) ? static_cast<uint32_t>(std::lround(p_in * 16777216.0)) : 0u;
    const float inv_keep_in = (p_in > 1e-4) ? static_cast<float>(1.0 / (1.0 - p_in)) : 1.0f;
    const uint32_t hid_thresh_u24 = (p_hid > 1e-4) ? static_cast<uint32_t>(std::lround(p_hid * 16777216.0)) : 0u;
    const float inv_keep_hid = (p_hid > 1e-4) ? static_cast<float>(1.0 / (1.0 - p_hid)) : 1.0f;

    const bool use_ts = (cfg.use_ts_refinement && task != TaskType::Regression);
    math::TSRefContext va_ts_ctx;
    if (use_ts) {
      va_ts_ctx.init(task, n_va, out_dim, y_va.data(), 1.0, sw_va_ptr);
    }
    double va_ts_beta = 1.0;
    auto eval_val = [&](const Eigen::MatrixXd& eta_va) -> double {
      if (use_ts) {
        return math::compute_ts_refinement(task, n_va, out_dim, eta_va.data(), y_va.data(),
                                           1.0, &va_ts_beta, &va_ts_ctx, nullptr, nullptr, sw_va_ptr);
      }
      return math::compute_task_loss_from_eta(task, n_va, out_dim, eta_va.data(), y_va.data(), sw_va_ptr);
    };
    auto eval_raw_val = [&](const Eigen::MatrixXd& eta_va) -> double {
      return math::compute_task_loss_from_eta(task, n_va, out_dim, eta_va.data(), y_va.data(), sw_va_ptr);
    };

    double base_val_loss = eval_val(base_va);
    double best_val_loss = base_val_loss;
    double raw_base_val_loss = eval_raw_val(base_va);
    fold_base_val_loss = base_val_loss;
    fold_best_val_loss = base_val_loss;
    epoch_logs.clear();
    use_input_scaling = cfg.use_input_scaling;
    if (s_in.val.rows() != d_in) s_in.init(d_in, 1, 1.0f);
    use_param_act = cfg.use_param_act;
    if (act_alpha1.val.rows() != H) act_alpha1.init(H, 1, 1.0f);
    if (act_alpha2.val.rows() != H) act_alpha2.init(H, 1, 1.0f);
    if (n_layers >= 3 && act_alpha3.val.rows() != H) act_alpha3.init(H, 1, 1.0f);
    use_glu = cfg.use_glu;
    if (use_glu) {
      std::mt19937 rng_g(static_cast<uint32_t>(seed + 4242));
      std::normal_distribution<double> norm_wg(0.0, 1.0);
      std::normal_distribution<double> norm_bg(0.0, 0.06);
      if (W2_g.val.rows() != H || W2_g.val.cols() != H) {
        W2_g.init(H, H);
        for (int i = 0; i < W2_g.val.size(); ++i) W2_g.val.data()[i] = static_cast<float>(norm_wg(rng_g));
      }
      if (B2_g.val.rows() != H || B2_g.val.cols() != K) {
        B2_g.init(H, K);
        for (int i = 0; i < B2_g.val.size(); ++i) B2_g.val.data()[i] = static_cast<float>(norm_bg(rng_g));
      }
      if (glu_beta2.val.rows() != H) glu_beta2.init(H, 1, -1.10f);
      if (n_layers >= 3) {
        if (W3_g.val.rows() != H || W3_g.val.cols() != H) {
          W3_g.init(H, H);
          for (int i = 0; i < W3_g.val.size(); ++i) W3_g.val.data()[i] = static_cast<float>(norm_wg(rng_g));
        }
        if (B3_g.val.rows() != H || B3_g.val.cols() != K) {
          B3_g.init(H, K);
          for (int i = 0; i < B3_g.val.size(); ++i) B3_g.val.data()[i] = static_cast<float>(norm_bg(rng_g));
        }
        if (glu_beta3.val.rows() != H) glu_beta3.init(H, 1, -1.10f);
      }
    }
    Snapshot best_snap, c1_snap, second_snap, live_snap;
    best_snap.capture(*this);
    Eigen::MatrixXd best_va_delta = Eigen::MatrixXd::Zero(n_va, out_dim);
    int c1_best_epoch = 0;
    int second_epoch_cpu = 0;
    best_epoch = 0;
    ran_epochs = 0;

    Eigen::MatrixXd va_delta(n_va, out_dim), va_eta(n_va, out_dim);
    std::vector<int> perm = tr_rows;

    int global_step = 0;
    int adam_step = 0;
    int steps_per_epoch = std::max(1, (n_tr + eff_batch - 1) / eff_batch);
    const bool dir_two_cyc = (!use_film && cfg.two_cycle_cosine && cfg.cycle1_epochs_cfg > 0 &&
                              cfg.cycle1_epochs_cfg < cfg.max_epochs);
    const int dir_c1_epochs = dir_two_cyc ? cfg.cycle1_epochs_cfg : cfg.max_epochs;
    const int dir_c2_epochs = dir_two_cyc ? std::max(1, cfg.max_epochs - dir_c1_epochs) : 0;
    const int dir_c1_steps = std::max(1, dir_c1_epochs * steps_per_epoch);
    const int dir_c2_steps = std::max(1, dir_c2_epochs * steps_per_epoch);
    int dir_warmup_steps = std::clamp(2 * steps_per_epoch, 1, std::max(1, dir_c1_steps / 5));
    int dir_c2_warmup = std::max(1, steps_per_epoch);
    int cycle1_epochs = std::max(4, cfg.max_epochs / 2);
    int cycle2_epochs = std::max(1, cfg.max_epochs - cycle1_epochs);
    int c1_steps = cycle1_epochs * steps_per_epoch;
    int c2_steps = cycle2_epochs * steps_per_epoch;
    int warmup_steps = std::max(1, steps_per_epoch);
    double eff_label_smooth = 0.0;
    if (task != TaskType::Regression) {
      if (cfg.label_smoothing >= 0.0) {
        eff_label_smooth = std::clamp(cfg.label_smoothing, 0.0, 0.20);
      } else if (!use_film) {
        const bool crisp_task = (cfg.ref_s2_loss > 0.0 && cfg.ref_s2_loss < 0.06);
        if (!crisp_task) {
          eff_label_smooth = (task == TaskType::Multiclass) ? 0.035 : 0.025;
        }
      }
    }
    double beta1 = 0.9, beta2 = std::clamp(cfg.adam_beta2, 0.80, 0.9999), eps = 1e-7;
    const float kEmaDecay = (steps_per_epoch <= 20) ? 0.96f : 0.985f;
    const float kDirEmaMax = (steps_per_epoch <= 20) ? 0.96f : 0.99f;
    const char* metric_lbl = math::loss_metric_name(task, use_ts);

    auto compute_lr_mult = [&](int ep, int step_idx) -> double {
      if (!use_film) {
        if (!dir_two_cyc || ep < dir_c1_epochs) {
          if (step_idx <= dir_warmup_steps) {
            double w_prog = static_cast<double>(step_idx) / static_cast<double>(dir_warmup_steps);
            return 0.10 + 0.90 * w_prog;
          }
          double c_prog = static_cast<double>(step_idx - dir_warmup_steps) /
                          static_cast<double>(std::max(1, dir_c1_steps - dir_warmup_steps));
          return 0.02 + 0.98 * 0.5 * (1.0 + std::cos(math::kPi * std::min(1.0, c_prog)));
        }
        int step_in_c2 = std::max(1, step_idx - dir_c1_steps);
        if (step_in_c2 <= dir_c2_warmup) {
          double w_prog = static_cast<double>(step_in_c2) / static_cast<double>(dir_c2_warmup);
          return 0.10 + 0.28 * w_prog;
        }
        double c2_prog = static_cast<double>(step_in_c2 - dir_c2_warmup) /
                         static_cast<double>(std::max(1, dir_c2_steps - dir_c2_warmup));
        return 0.01 + 0.37 * 0.5 * (1.0 + std::cos(math::kPi * std::min(1.0, c2_prog)));
      }
      if (ep < cycle1_epochs) {
        if (step_idx <= warmup_steps) {
          double w_prog = static_cast<double>(step_idx) / static_cast<double>(warmup_steps);
          return 0.20 + 0.80 * w_prog;
        }
        double c_prog = static_cast<double>(step_idx - warmup_steps) /
                        static_cast<double>(std::max(1, c1_steps - warmup_steps));
        return 0.03 + 0.97 * 0.5 * (1.0 + std::cos(math::kPi * std::min(1.0, c_prog)));
      }
      int c2_warmup = std::max(1, warmup_steps / 2);
      int step_in_c2 = std::max(1, step_idx - c1_steps);
      if (step_in_c2 <= c2_warmup) {
        double w_prog = static_cast<double>(step_in_c2) / static_cast<double>(c2_warmup);
        return 0.15 + 0.45 * w_prog;
      }
      double c2_prog = static_cast<double>(step_in_c2 - c2_warmup) /
                       static_cast<double>(std::max(1, c2_steps - c2_warmup));
      return 0.03 + 0.57 * 0.5 * (1.0 + std::cos(math::kPi * std::min(1.0, c2_prog)));
    };

    // Active-metric damped validation helper (includes fine 0.05/0.10 steps for ResidualMLP across all n_va)
    auto eval_damped_va = [&](const Eigen::MatrixXd& delta_mat,
                              double& out_val_loss, double& out_alpha) {
      if (!use_film) {
        va_eta.noalias() = base_va + delta_mat;
        out_val_loss = eval_val(va_eta);
        out_alpha = 1.0;
        return;
      }
      const double alphas[6] = {0.05, 0.10, 0.20, 0.40, 0.70, 1.00};
      const int n_a = 6;
      double best_v = std::numeric_limits<double>::infinity();
      double best_a = 1.0;
      for (int ai = 0; ai < n_a; ++ai) {
        double a = alphas[ai];
        va_eta.noalias() = base_va + a * delta_mat;
        double vl = eval_val(va_eta);
        if (std::isfinite(vl) && vl < best_v) {
          best_v = vl;
          best_a = a;
        }
      }
      out_val_loss = best_v;
      out_alpha = best_a;
    };

    int no_imp_c2 = 0;
    int no_imp_dir = 0;
    double second_val_loss_cpu = std::numeric_limits<double>::infinity();
    const int dir_min_es_epoch = (!use_film && cfg.two_cycle_cosine)
                                     ? std::max(8, (dir_c1_epochs * 3) / 5)
                                     : ((n_va < 200) ? std::max(8, cfg.max_epochs / 5) : std::max(4, cfg.max_epochs / 6));

    bool use_metal_ok = false;
#ifdef TABWEAVE_USE_METAL
    std::unique_ptr<metal_backend::MetalTrunkRunner> mrunner;
    metal_backend::MetalParamLayout mlay;
    std::vector<float> flat_best;
    if (use_metal && metal_backend::metal_is_available()) {
      const int n_rows_tot = static_cast<int>(y_work.size());
      const int max_eval_n = std::max(
          n_va,
          (post_eval_req && post_eval_req->oof_rows) ? static_cast<int>(post_eval_req->oof_rows->size()) : n_va);
      const int eval_chunk = std::min(max_eval_n, std::max(512, eff_batch));
      metal_backend::MetalTrunkSpec mspec = build_metal_spec(task, n_rows_tot, eff_batch, eval_chunk);
      mspec.dedicated_queue = dedicated_metal_queue;
      mlay = metal_backend::MetalParamLayout::build(mspec, out_lr_scale);
      if (shared_metal_ds && shared_metal_ds->is_valid() && shared_metal_ds->n_rows_total() == n_rows_tot) {
        mrunner = std::make_unique<metal_backend::MetalTrunkRunner>(mspec, mlay, *shared_metal_ds);
      } else {
        metal_backend::MetalDatasetHostView mview;
        mview.X_st_rm = (d_static > 0) ? X_st_rm.data() : nullptr;
        mview.ple_m_rm = (n_ple > 0) ? ple_m_rm.data() : nullptr;
        mview.ple_f_rm = (n_ple > 0) ? ple_f_rm.data() : nullptr;
        mview.X_per_rm = (n_per > 0) ? X_per_rm.data() : nullptr;
        mview.cat_b_rm = (n_cat > 0) ? cat_b_rm.data() : nullptr;
        mview.C_ctx_rm = use_film ? C_ctx_rm.data() : nullptr;
        mview.ple_mean = (n_ple > 0) ? ple_mean.data() : nullptr;
        mview.ple_mult = (n_ple > 0) ? ple_mult.data() : nullptr;
        mview.y_work = y_work.data();
        mview.base_work_cm = base_work.data();
        mview.sample_weight = sample_weight;
        mrunner = std::make_unique<metal_backend::MetalTrunkRunner>(mspec, mlay, mview);
      }
      if (mrunner && mrunner->is_valid()) {
        use_metal_ok = true;
        used_metal_fit = true;
        std::vector<float> flat_c1, flat_second;
        int second_epoch = 0;
        double second_val_loss = std::numeric_limits<double>::infinity();
        pack_to_metal_flat(mlay, flat_best);
        flat_second = flat_best;
        mrunner->set_theta_and_init_ema(flat_best.data());

        const int n_batches = (n_tr + eff_batch - 1) / eff_batch;
        std::vector<metal_backend::MetalEpochBatchSchedule> batches(n_batches);
        for (int ep = 0; ep < cfg.max_epochs; ++ep) {
          if (cfg.has_deadline && ep > 0 && std::chrono::steady_clock::now() >= cfg.deadline) break;
          ran_epochs = ep + 1;
          std::shuffle(perm.begin(), perm.end(), rng);
          double ep_lr_mult_avg = 1.0;
          for (int b_idx = 0; b_idx < n_batches; ++b_idx) {
            const int st = b_idx * eff_batch;
            const int B = std::min(eff_batch, n_tr - st);
            ++global_step;
            ++adam_step;
            auto& bs = batches[b_idx];
            bs.st = st;
            bs.B = B;
            bs.inv_b = 1.0f / static_cast<float>(B);
            bs.batch_salt = math::splitmix64(static_cast<uint64_t>(seed) ^
                                             (static_cast<uint64_t>(fold_idx) << 32) ^
                                             (static_cast<uint64_t>(ep) << 16) ^
                                             static_cast<uint64_t>(b_idx));
            double lm_b = compute_lr_mult(ep, global_step);
            if (b_idx == n_batches - 1) ep_lr_mult_avg = lm_b;
            bs.cur_lr = cfg.lr * lm_b;
            bs.b1c = 1.0 - std::pow(beta1, adam_step);
            bs.b2c = 1.0 - std::pow(beta2, global_step);
            bs.ema_decay = use_film ? kEmaDecay
                                    : std::min(kDirEmaMax, static_cast<float>(global_step) /
                                                               static_cast<float>(global_step + 10));
          }
          mrunner->run_epoch(perm.data(), n_tr, batches, eff_wd, huber_delta,
                             in_thresh_u24, inv_keep_in, hid_thresh_u24, inv_keep_hid,
                             beta1, beta2, eps, eff_label_smooth);

          const bool small_val = (n_va < 200);
          double val_loss = best_val_loss, ep_alpha = 1.0;
          bool improved = false;
          bool checked_val = false;
          if (!small_val) {
            mrunner->eval_rows(va_rows.data(), n_va, false, va_delta.data(), static_cast<int>(va_delta.rows()));
            eval_damped_va(va_delta, val_loss, ep_alpha);
            checked_val = true;
            double eps_eval = std::max(1e-12, 1e-6 * std::abs(best_val_loss));
            if (std::isfinite(val_loss) && (val_loss < best_val_loss - eps_eval)) {
              if (!use_film && best_epoch > 0 && (ep + 1 - best_epoch >= 2)) {
                flat_second = flat_best;
                second_epoch = best_epoch;
                second_val_loss = best_val_loss;
              }
              best_val_loss = val_loss;
              best_epoch = ep + 1;
              mrunner->get_theta(flat_best.data());
              best_va_delta = va_delta;
              improved = true;
            } else if (!use_film && std::isfinite(val_loss) && best_epoch > 0 &&
                       (ep + 1 - best_epoch >= 2) &&
                       val_loss < second_val_loss - std::max(1e-5, 1e-4 * std::abs(best_val_loss))) {
              mrunner->get_theta(flat_second.data());
              second_epoch = ep + 1;
              second_val_loss = val_loss;
            }
          }
          const bool try_ema = small_val
                                   ? ((ep >= 3 && (ep % 2 == 1)) ||
                                      (use_film && ep == cycle1_epochs - 1) ||
                                      (dir_two_cyc && ep == dir_c1_epochs - 1) ||
                                      (ep == cfg.max_epochs - 1))
                                   : (!use_film
                                          ? ((ep >= 4 && (ep % 2 == 1)) ||
                                             (dir_two_cyc && ep == dir_c1_epochs - 1) ||
                                             (ep == cfg.max_epochs - 1))
                                          : ((ep >= 2) &&
                                             (n_va < 30000 || (ep % 2 == 1) ||
                                              (ep == cycle1_epochs - 1) || (ep == cfg.max_epochs - 1))));
          if (try_ema) {
            mrunner->eval_rows(va_rows.data(), n_va, true, va_delta.data(), static_cast<int>(va_delta.rows()));
            double vl_ema = 0.0, al_ema = 1.0;
            eval_damped_va(va_delta, vl_ema, al_ema);
            checked_val = true;
            if (small_val) {
              val_loss = vl_ema;
              ep_alpha = al_ema;
            }
            double eps_ema = std::max(1e-12, 1e-6 * std::abs(best_val_loss));
            if (std::isfinite(vl_ema) && (vl_ema < best_val_loss - eps_ema)) {
              if (!use_film && best_epoch > 0 && (ep + 1 - best_epoch >= 2)) {
                flat_second = flat_best;
                second_epoch = best_epoch;
                second_val_loss = best_val_loss;
              }
              best_val_loss = vl_ema;
              best_epoch = ep + 1;
              mrunner->get_ema(flat_best.data());
              best_va_delta = va_delta;
              val_loss = vl_ema;
              ep_alpha = al_ema;
              improved = true;
            } else if (!use_film && std::isfinite(vl_ema) && best_epoch > 0 &&
                       (ep + 1 - best_epoch >= 2) &&
                       vl_ema < second_val_loss - std::max(1e-5, 1e-4 * std::abs(best_val_loss))) {
              mrunner->get_ema(flat_second.data());
              second_epoch = ep + 1;
              second_val_loss = vl_ema;
            }
          }

          if (!use_film) {
            if (checked_val) {
              int min_es = (dir_two_cyc && ep >= dir_c1_epochs) ? (dir_c1_epochs + dir_c2_epochs / 2) : dir_min_es_epoch;
              if (improved) no_imp_dir = 0;
              else if (ep >= min_es) no_imp_dir += (small_val ? 2 : 1);
            }
          } else if (ep >= cycle1_epochs && checked_val) {
            if (improved) no_imp_c2 = 0;
            else no_imp_c2 += (small_val ? 2 : 1);
          }

          if (cfg.verbose >= 3 && checked_val &&
              (ep == 0 || (ep + 1) % 8 == 0 || (use_film && ep + 1 == cycle1_epochs) || ep + 1 == cfg.max_epochs || improved)) {
            double v_disp = (task == TaskType::Regression) ? (std::sqrt(std::max(0.0, 2.0 * val_loss)) * y_scale) : val_loss;
            double b_disp = (task == TaskType::Regression) ? (std::sqrt(std::max(0.0, 2.0 * best_val_loss)) * y_scale) : best_val_loss;
            char lbuf[256];
            std::snprintf(lbuf, sizeof(lbuf),
                          "      [%s Fold %d] Epoch %2d/%d (a=%.2f) | Val %s: %.6f (best: %.6f%s)\n",
                          cfg.log_label ? cfg.log_label : "ResidualMLP",
                          fold_idx + 1, ep + 1, cfg.max_epochs, ep_alpha, metric_lbl,
                          v_disp, b_disp, improved ? "*" : "");
            epoch_logs.emplace_back(lbuf);
          }

          if (!use_film) {
            if (dir_two_cyc && ep == dir_c1_epochs - 1) {
              bool run_c2 = cfg.allow_cycle2 && (dir_c2_epochs >= 6) && (best_epoch >= std::max(3, dir_c1_epochs / 4));
              if (run_c2 && cfg.ref_s2_loss > 1e-12 && std::isfinite(best_val_loss)) {
                double ratio = best_val_loss / cfg.ref_s2_loss;
                double tol = (task == TaskType::Regression) ? 1.10 : 1.045;
                if (ratio > tol) run_c2 = false;
              }
              if (!run_c2) {
                break;
              }
              flat_c1 = flat_best;
              c1_best_epoch = best_epoch;
              no_imp_dir = 0;
              adam_step = 0;
              mrunner->set_theta_and_init_ema(flat_best.data());
              mrunner->reset_first_moments();
              if (cfg.verbose >= 2) {
                double b_disp = (task == TaskType::Regression)
                                    ? (std::sqrt(std::max(0.0, 2.0 * best_val_loss)) * y_scale)
                                    : best_val_loss;
                math::log_line(cfg.log_fn,
                               "      [%s Fold %d] Cycle 1 done (best_ep=%d, Val=%.6f) -> starting Cycle 2 polish (%d ep)\n",
                               cfg.log_label ? cfg.log_label : "DirectTabM",
                               fold_idx + 1, best_epoch, b_disp, dir_c2_epochs);
              }
            } else {
              int pat_eff = (dir_two_cyc && ep >= dir_c1_epochs) ? std::max(5, (cfg.patience * 2) / 3) : std::max(4, cfg.patience);
              if (no_imp_dir >= pat_eff) break;
            }
          } else {
            if (ep < cycle1_epochs - 1 && ep >= 3 && best_epoch == 0 && checked_val &&
                (!std::isfinite(val_loss) || val_loss > base_val_loss * 1.05)) {
              break;
            }
            if (ep == cycle1_epochs - 1) {
              if (best_epoch > 0) {
                flat_c1 = flat_best;
                c1_best_epoch = best_epoch;
                mrunner->set_theta(flat_best.data());
                mrunner->reset_first_moments();
                adam_step = 0;
              } else {
                double raw_val_loss = use_ts ? eval_raw_val(base_va + ep_alpha * va_delta) : val_loss;
                if (!std::isfinite(raw_val_loss) || raw_val_loss > raw_base_val_loss * 1.015) break;
                mrunner->reset_first_moments();
                adam_step = 0;
              }
              no_imp_c2 = 0;
            } else if (ep >= cycle1_epochs && no_imp_c2 >= std::max(2, cfg.patience)) {
              break;
            }
          }
        }

        if (!use_film && dir_two_cyc && best_epoch > dir_c1_epochs && c1_best_epoch > 0 && !flat_c1.empty()) {
          std::vector<float> flat_c2 = flat_best;
          std::vector<float> flat_blend(mlay.total_params);
          const float swa_lambdas[2] = {0.5f, 0.7f};
          for (float lam_b : swa_lambdas) {
            float lam_a = 1.0f - lam_b;
            for (size_t i = 0; i < mlay.total_params; ++i) {
              flat_blend[i] = lam_a * flat_c1[i] + lam_b * flat_c2[i];
            }
            mrunner->set_theta(flat_blend.data());
            mrunner->eval_rows(va_rows.data(), n_va, false, va_delta.data(), static_cast<int>(va_delta.rows()));
            double vl = 0.0, lam_a_d = 1.0;
            eval_damped_va(va_delta, vl, lam_a_d);
            double eps_eval = std::max(1e-12, 1e-6 * std::abs(best_val_loss));
            if (std::isfinite(vl) && (vl < best_val_loss - eps_eval)) {
              best_val_loss = vl;
              flat_best = flat_blend;
              best_va_delta = va_delta;
            }
          }
        } else if (!use_film && second_epoch > 0 && !flat_second.empty()) {
          std::vector<float> flat_1 = flat_best;
          std::vector<float> flat_blend(mlay.total_params);
          const float soup_w[2] = {0.5f, 0.35f};
          for (float lam_b : soup_w) {
            float lam_a = 1.0f - lam_b;
            for (size_t i = 0; i < mlay.total_params; ++i) {
              flat_blend[i] = lam_a * flat_1[i] + lam_b * flat_second[i];
            }
            mrunner->set_theta(flat_blend.data());
            mrunner->eval_rows(va_rows.data(), n_va, false, va_delta.data(), static_cast<int>(va_delta.rows()));
            double vl = 0.0, lam_a_d = 1.0;
            eval_damped_va(va_delta, vl, lam_a_d);
            double eps_eval = std::max(1e-4, 5e-4 * std::abs(best_val_loss));
            if (std::isfinite(vl) && (vl < best_val_loss - eps_eval)) {
              best_val_loss = vl;
              flat_best = flat_blend;
              best_va_delta = va_delta;
            }
          }
        } else if (use_film && (n_va >= 200) && best_epoch > cycle1_epochs && c1_best_epoch > 0 && !flat_c1.empty()) {
          std::vector<float> flat_c2 = flat_best;
          std::vector<float> flat_blend(mlay.total_params);
          const float swa_lambdas[2] = {0.5f, 0.7f};
          for (float lam_b : swa_lambdas) {
            float lam_a = 1.0f - lam_b;
            for (size_t i = 0; i < mlay.total_params; ++i) {
              flat_blend[i] = lam_a * flat_c1[i] + lam_b * flat_c2[i];
            }
            mrunner->set_theta(flat_blend.data());
            mrunner->eval_rows(va_rows.data(), n_va, false, va_delta.data(), static_cast<int>(va_delta.rows()));
            double vl = 0.0, lam_a_d = 1.0;
            eval_damped_va(va_delta, vl, lam_a_d);
            double eps_eval = std::max(1e-12, 1e-6 * std::abs(best_val_loss));
            if (std::isfinite(vl) && (vl < best_val_loss - eps_eval)) {
              best_val_loss = vl;
              flat_best = flat_blend;
              best_va_delta = va_delta;
            }
          }
        }

        unpack_from_metal_flat(mlay, flat_best.data());
        fold_best_val_loss = best_val_loss;
      } else {
        mrunner.reset();
      }
    }
#else
    (void)use_metal;
#endif

    if (!use_metal_ok) {
    const int n_thr_cpu = parallel_slices ? trunk_detail::trunk_omp_threads() : 1;
    const bool use_kpar = (K >= 4);
    const float keep_prob_in = (in_thresh_u24 > 0u) ? (1.0f / inv_keep_in) : 1.0f;

    // Pre-allocate gradient container(s): 1 SliceGrad for K-parallel engine, max_slices only for K < 4 fallback
    const int kTrainSlice = (eff_batch >= 512) ? 128 : 64;
    const int max_slice = (!use_kpar) ? std::min(eff_batch, kTrainSlice) : eff_batch;
    const int max_slices = (!use_kpar) ? ((eff_batch + max_slice - 1) / max_slice) : 1;
    std::vector<SliceGrad> slice_grads(max_slices);
    for (int si = 0; si < max_slices; ++si) {
      slice_grads[si].allocate(K, H, d_in, d_ctx, out_dim, n_ple, ple_bins, n_per, k_freq, d_proj,
                               n_cat, cat_card, cat_dims, use_film, n_layers, use_glu);
    }

    // Build flat descriptor table for deterministic norm2 + clip + AdamW + EMA
    std::vector<ParamSlot> slots;
    auto push_slot = [&](math::AdamParam* p, auto get_grad, float lrm, float wdm,
                         bool clamp_r = false, float clo = -0.25f, float chi = 1.5f) -> int {
      int idx = static_cast<int>(slots.size());
      ParamSlot s;
      s.param = p;
      s.lr_mult = lrm;
      s.wd_mult = wdm;
      s.clamp_range = clamp_r;
      s.clamp_lo = clo;
      s.clamp_hi = chi;
      s.ema = p->val;
      s.s_grad.resize(max_slices);
      for (int si = 0; si < max_slices; ++si) s.s_grad[si] = get_grad(slice_grads[si]);
      slots.push_back(std::move(s));
      return idx;
    };
    const int slot_W1 = push_slot(&W1, [](SliceGrad& sg) { return &sg.grad_W1; }, 1.0f, 1.0f);
    const int slot_B1 = push_slot(&B1, [](SliceGrad& sg) { return &sg.grad_B1; }, 1.0f, 0.0f);
    const int slot_R2 = push_slot(&R2, [](SliceGrad& sg) { return &sg.grad_R2; }, 1.0f, use_film ? 0.15f : 0.0f);
    const int slot_W2 = push_slot(&W2, [](SliceGrad& sg) { return &sg.grad_W2; }, 1.0f, 1.0f);
    const int slot_B2 = push_slot(&B2, [](SliceGrad& sg) { return &sg.grad_B2; }, 1.0f, 0.0f);
    int slot_R3 = -1, slot_W3 = -1, slot_B3 = -1;
    if (n_layers >= 3) {
      slot_R3 = push_slot(&R3, [](SliceGrad& sg) { return &sg.grad_R3; }, 1.0f, use_film ? 0.15f : 0.0f);
      slot_W3 = push_slot(&W3, [](SliceGrad& sg) { return &sg.grad_W3; }, 1.0f, 1.0f);
      slot_B3 = push_slot(&B3, [](SliceGrad& sg) { return &sg.grad_B3; }, 1.0f, 0.0f);
    }
    const int slot_R_in = push_slot(&R_in, [](SliceGrad& sg) { return &sg.grad_R_in; }, use_film ? 0.5f : 1.0f, use_film ? 0.5f : 0.0f);
    int slot_s_in = -1;
    if (use_input_scaling && s_in.val.rows() == d_in) {
      slot_s_in = push_slot(&s_in, [](SliceGrad& sg) { return &sg.grad_s_in; }, use_film ? 3.0f : 6.0f, 0.0f);
    }
    int slot_alpha1 = -1, slot_alpha2 = -1, slot_alpha3 = -1;
    const bool has_pa_tr = use_param_act && (act_alpha1.val.rows() == H) && (act_alpha2.val.rows() == H) &&
                           (n_layers < 3 || act_alpha3.val.rows() == H);
    if (has_pa_tr) {
      slot_alpha1 = push_slot(&act_alpha1, [](SliceGrad& sg) { return &sg.grad_alpha1; }, 2.0f, 0.0f, true, -0.25f, 1.5f);
      slot_alpha2 = push_slot(&act_alpha2, [](SliceGrad& sg) { return &sg.grad_alpha2; }, 2.0f, 0.0f, true, -0.25f, 1.5f);
      if (n_layers >= 3) {
        slot_alpha3 = push_slot(&act_alpha3, [](SliceGrad& sg) { return &sg.grad_alpha3; }, 2.0f, 0.0f, true, -0.25f, 1.5f);
      }
    }
    int slot_W2_g = -1, slot_B2_g = -1, slot_glu_beta2 = -1;
    int slot_W3_g = -1, slot_B3_g = -1, slot_glu_beta3 = -1;
    const bool has_glu_tr = use_glu && (W2_g.val.rows() == H) && (W2_g.val.cols() == H) &&
                            (B2_g.val.rows() == H) && (B2_g.val.cols() == K) && (glu_beta2.val.rows() == H) &&
                            (n_layers < 3 || ((W3_g.val.rows() == H) && (W3_g.val.cols() == H) &&
                                              (B3_g.val.rows() == H) && (B3_g.val.cols() == K) && (glu_beta3.val.rows() == H)));
    if (has_glu_tr) {
      slot_W2_g = push_slot(&W2_g, [](SliceGrad& sg) { return &sg.grad_W2_g; }, 1.0f, 1.0f);
      slot_B2_g = push_slot(&B2_g, [](SliceGrad& sg) { return &sg.grad_B2_g; }, 1.0f, 0.0f);
      slot_glu_beta2 = push_slot(&glu_beta2, [](SliceGrad& sg) { return &sg.grad_glu_beta2; }, 2.0f, 0.0f, true, -6.0f, 6.0f);
      if (n_layers >= 3) {
        slot_W3_g = push_slot(&W3_g, [](SliceGrad& sg) { return &sg.grad_W3_g; }, 1.0f, 1.0f);
        slot_B3_g = push_slot(&B3_g, [](SliceGrad& sg) { return &sg.grad_B3_g; }, 1.0f, 0.0f);
        slot_glu_beta3 = push_slot(&glu_beta3, [](SliceGrad& sg) { return &sg.grad_glu_beta3; }, 2.0f, 0.0f, true, -6.0f, 6.0f);
      }
    }
    int slot_Gamma = -1, slot_Beta = -1;
    if (use_film) {
      slot_Gamma = push_slot(&Gamma_film, [](SliceGrad& sg) { return &sg.grad_Gamma; }, 0.5f, 1.0f);
      slot_Beta = push_slot(&Beta_film, [](SliceGrad& sg) { return &sg.grad_Beta; }, 0.5f, 1.0f);
    }
    const int slot_b_out = push_slot(&b_out, [](SliceGrad& sg) { return &sg.grad_b_out; },
                                     use_film ? static_cast<float>(0.40 * out_lr_scale) : 1.0f, 0.0f);
    const int slot_W_out0 = static_cast<int>(slots.size());
    for (int k = 0; k < K; ++k) {
      push_slot(&W_out[k], [k](SliceGrad& sg) { return &sg.grad_W_out[k]; },
                use_film ? static_cast<float>(0.65 * out_lr_scale) : 1.0f,
                use_film ? 1.5f : 0.5f);
    }
    int slot_ple_bias = -1, slot_ple_W0 = -1;
    if (n_ple > 0) {
      slot_ple_bias = push_slot(&ple_bias, [](SliceGrad& sg) { return &sg.grad_ple_bias; }, 1.0f, 0.0f);
      slot_ple_W0 = static_cast<int>(slots.size());
      for (int p = 0; p < n_ple; ++p) {
        push_slot(&ple_W[p], [p](SliceGrad& sg) { return &sg.grad_ple_W[p]; }, 1.0f, 1.0f);
      }
    }
    int slot_per_bias = -1, slot_per_om = -1, slot_per_W0 = -1;
    if (n_per > 0) {
      slot_per_bias = push_slot(&per_bias, [](SliceGrad& sg) { return &sg.grad_per_bias; }, 1.0f, 0.0f);
      slot_per_om = push_slot(&per_omega, [](SliceGrad& sg) { return &sg.grad_per_om; },
                              use_film ? 0.5f : 0.75f, use_film ? 1.0f : 0.0f);
      slot_per_W0 = static_cast<int>(slots.size());
      for (int u = 0; u < n_per; ++u) {
        push_slot(&per_W[u], [u](SliceGrad& sg) { return &sg.grad_per_W[u]; }, 1.0f, 1.0f);
      }
    }
    int slot_cat0 = -1;
    if (n_cat > 0) {
      slot_cat0 = static_cast<int>(slots.size());
      for (int c = 0; c < n_cat; ++c) {
        push_slot(&cat_E[c], [c](SliceGrad& sg) { return &sg.grad_cat_E[c]; }, 1.0f, 0.5f);
      }
    }
    const int n_slots = static_cast<int>(slots.size());

    // Direct slots whose gradients are written directly by k-tasks (no cross-k reduction needed)
    std::vector<int> direct_norm_slots;
    direct_norm_slots.reserve(10 + K);
    direct_norm_slots.push_back(slot_B1);
    direct_norm_slots.push_back(slot_R2);
    direct_norm_slots.push_back(slot_B2);
    if (n_layers >= 3) {
      direct_norm_slots.push_back(slot_R3);
      direct_norm_slots.push_back(slot_B3);
    }
    if (has_glu_tr) {
      direct_norm_slots.push_back(slot_B2_g);
      if (n_layers >= 3) direct_norm_slots.push_back(slot_B3_g);
    }
    direct_norm_slots.push_back(slot_R_in);
    direct_norm_slots.push_back(slot_b_out);
    for (int k = 0; k < K; ++k) direct_norm_slots.push_back(slot_W_out0 + k);
    const int n_direct_norm = static_cast<int>(direct_norm_slots.size());

    // Non-W1/W2/W3/W2_g/W3_g slots for Stage 4 AdamW+EMA update
    std::vector<int> other_update_slots;
    other_update_slots.reserve(n_slots);
    for (int ti = 0; ti < n_slots; ++ti) {
      if (ti != slot_W1 && ti != slot_W2 && ti != slot_W3 &&
          ti != slot_W2_g && ti != slot_W3_g) {
        other_update_slots.push_back(ti);
      }
    }
    const int n_other_update = static_cast<int>(other_update_slots.size());

    // Hoisted K-parallel workspaces (or fallback SliceWork only if K < 4 && parallel_slices)
    trunk_detail::EpochShuffledData shuf_data;
    trunk_detail::KParBatchWork kpar_bw;
    std::vector<trunk_detail::KParThreadScratch> kpar_tls;
    std::vector<double> gamma_col_n2, beta_col_n2;
    std::vector<SliceWork> sw_pool;
    BatchPrecomp bp_shared;

    if (use_kpar) {
      shuf_data.allocate(n_tr, d_static, n_ple, n_per, n_cat, d_ctx, out_dim, use_film, sample_weight != nullptr);
      kpar_bw.allocate(eff_batch, K, H, d_in, d_train, d_ctx, n_ple, ple_bins, kPleEmb,
                       n_per, k_freq, d_proj, use_film, n_layers, in_thresh_u24 > 0u, has_glu_tr);
      int max_n_sub = 1, max_sub_step = eff_batch;
      trunk_detail::compute_sub_batch_plan(eff_batch, max_n_sub, max_sub_step);
      (void)max_n_sub;
      (void)max_sub_step;
      const int max_sub_ld = (std::min(eff_batch, 576) + 3) & ~3;
      kpar_tls.resize(n_thr_cpu);
      for (int t = 0; t < n_thr_cpu; ++t) {
        kpar_tls[t].allocate(eff_batch, max_sub_ld, H, d_in, out_dim, n_ple, ple_bins, kPleEmb,
                             n_per, k_freq, d_proj, use_film, n_layers, hid_thresh_u24 > 0u, has_glu_tr);
      }
      if (use_film) {
        gamma_col_n2.assign(H, 0.0);
        beta_col_n2.assign(H, 0.0);
      }
    } else {
      sw_pool.resize(n_thr_cpu);
      for (auto& sw_i : sw_pool) {
        sw_i.allocate(max_slice, K, H, d_in, d_train, d_ctx, out_dim, n_ple, ple_bins, n_per, k_freq, d_proj, use_film, n_layers, has_glu_tr);
      }
    }

    auto apply_ema_to_model = [&]() {
      for (int ti = 0; ti < n_slots; ++ti) slots[ti].param->val = slots[ti].ema;
    };

    const float inv_sqrt_din = 1.0f / std::sqrt(static_cast<float>(std::max(1, d_in)));
    const float inv_sqrt_dctx = 1.0f / std::sqrt(static_cast<float>(std::max(1, d_ctx)));
    const float inv_sqrt_H = 1.0f / std::sqrt(static_cast<float>(std::max(1, H)));
    const float w1_scale = 1.55f * inv_sqrt_din;
    const float w2_scale = 1.60f * inv_sqrt_H;
    const float inv_H_f = 1.0f / static_cast<float>(std::max(1, H));
    const double inv_K_d = 1.0 / static_cast<double>(K);

    for (int ep = 0; ep < cfg.max_epochs; ++ep) {
      if (cfg.has_deadline && ep > 0 && std::chrono::steady_clock::now() >= cfg.deadline) break;
      ran_epochs = ep + 1;
      std::shuffle(perm.begin(), perm.end(), rng);
      const int n_batches = (n_tr + eff_batch - 1) / eff_batch;

      if (use_kpar) {
        shuf_data.shuffle_from(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm,
                               y_work, base_work, sample_weight, perm,
                               d_static, n_ple, n_per, n_cat, d_ctx, out_dim,
                               use_film, parallel_slices && (n_thr_cpu > 1), n_thr_cpu);

        SliceGrad& gtot = slice_grads[0];
        const int base_step = global_step;
        const int base_adam = adam_step;
        float shared_clip_sc = 1.0f;
        double shared_cur_lr = cfg.lr;
        double shared_b1c = 1.0, shared_b2c = 1.0;
        float shared_ema_decay = kEmaDecay;
        const bool par_ep = parallel_slices && (n_thr_cpu > 1);
        const int n_emb_tasks = n_ple + n_per + n_cat;
        const int n_stage1_tasks = d_static + n_ple + n_per + n_cat;
        const int per_col0_tr = n_ple * kPleEmb;
        const int cat_col0_tr = per_col0_tr + n_per * d_proj;

        // Precompute categorical column offsets inside d_train
        std::vector<int> cat_tr_off(n_cat, 0);
        {
          int co = cat_col0_tr;
          for (int c = 0; c < n_cat; ++c) {
            cat_tr_off[c] = co;
            co += cat_dims[c];
          }
        }

#ifdef _OPENMP
#pragma omp parallel num_threads(n_thr_cpu) if (par_ep)
#endif
        {
          trunk_detail::ScopedSingleThreadBlas blas_guard;
          int tid = 0;
#ifdef _OPENMP
          tid = par_ep ? std::min(n_thr_cpu - 1, omp_get_thread_num()) : 0;
#endif
          trunk_detail::KParThreadScratch& ts = kpar_tls[tid];

          for (int b_idx = 0; b_idx < n_batches; ++b_idx) {
            const int st = b_idx * eff_batch;
            const int B = std::min(eff_batch, n_tr - st);
            const int B_ld = (B + 3) & ~3;
            const int in_mask_bytes = (B + 7) >> 3;
            const float inv_b = 1.0f / static_cast<float>(B);
            const double scale_loss = static_cast<double>(inv_b) * inv_K_d;
            const uint64_t b_salt = math::splitmix64(static_cast<uint64_t>(seed) ^
                                                     (static_cast<uint64_t>(fold_idx) << 32) ^
                                                     (static_cast<uint64_t>(ep) << 16) ^
                                                     static_cast<uint64_t>(b_idx));
            int n_sub = 1, sub_step = B;
            trunk_detail::compute_sub_batch_plan(B, n_sub, sub_step);

            // Stage 1a: Rebuild tiny PLE prefix sums & FiLM packed context matrix
            if (n_ple > 0 || use_film) {
#ifdef _OPENMP
#pragma omp single
#endif
              {
                if (use_film) {
                  for (int c = 0; c < H; ++c) {
                    std::memcpy(kpar_bw.W_ctx_pack.col(c).data(), Gamma_film.val.col(c).data(),
                                static_cast<size_t>(d_ctx) * sizeof(float));
                    std::memcpy(kpar_bw.W_ctx_pack.col(H + c).data(), Beta_film.val.col(c).data(),
                                static_cast<size_t>(d_ctx) * sizeof(float));
                  }
                }
                if (n_ple > 0) {
                  const int stride_p = (ple_bins + 1) * kPleEmb;
                  std::fill(kpar_bw.ple_pref.begin(), kpar_bw.ple_pref.end(), 0.0f);
                  for (int p = 0; p < n_ple; ++p) {
                    const Eigen::MatrixXf& Wp = ple_W[p].val;
                    float* pr = kpar_bw.ple_pref.data() + static_cast<size_t>(p) * stride_p;
                    for (int c = 0; c < kPleEmb; ++c) {
                      float acc = 0.0f;
                      float b_shift = 0.0f;
                      pr[c] = 0.0f;
                      for (int mb = 0; mb < ple_bins; ++mb) {
                        int idx = p * ple_bins + mb;
                        float sw = ple_mult[idx] * Wp(mb, c);
                        acc += sw;
                        pr[(mb + 1) * kPleEmb + c] = acc;
                        b_shift += ple_mean[idx] * sw;
                      }
                      kpar_bw.ple_beff[p * kPleEmb + c] = ple_bias.val(p, c) - b_shift;
                    }
                  }
                }
              }
            }

            // Stage 1b: Parallel shared input & embeddings forward into ColMajor X_in (B_ld x d_in)
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int t_idx = 0; t_idx < n_stage1_tasks; ++t_idx) {
              if (t_idx < d_static) {
                const int c = t_idx;
                float* __restrict__ dst = kpar_bw.X_in.data() + static_cast<size_t>(c) * B_ld;
                if (shuf_data.use_xst_shuf) {
                  std::memcpy(dst, shuf_data.X_st_shuf.col(c).data() + st, static_cast<size_t>(B) * sizeof(float));
                } else {
                  const int* pidx = perm.data() + st;
                  for (int bi = 0; bi < B; ++bi) dst[bi] = X_st_rm(pidx[bi], c);
                }
                if (in_thresh_u24 > 0u) {
                  trunk_detail::apply_col_drop_lowbias32(
                      dst, B, perm.data() + st, in_thresh_u24, inv_keep_in, b_salt, 1u, static_cast<uint32_t>(c), nullptr);
                }
              } else if (t_idx < d_static + n_ple) {
                const int p = t_idx - d_static;
                const int stride_p = (ple_bins + 1) * kPleEmb;
                const float* pr = kpar_bw.ple_pref.data() + static_cast<size_t>(p) * stride_p;
                const float* wm_p = ple_W[p].val.data();
                const float* pm_c = ple_mult.data() + p * ple_bins;
                const uint8_t* m_col = shuf_data.ple_m_shuf.col(p).data() + st;
                const float* f_col = shuf_data.ple_f_shuf.col(p).data() + st;
                for (int c = 0; c < kPleEmb; ++c) {
                  const int tr_col = p * kPleEmb + c;
                  const float be = kpar_bw.ple_beff[tr_col];
                  const float* wm_c = wm_p + static_cast<size_t>(c) * ple_bins;
                  float* __restrict__ dst = kpar_bw.X_in.data() + static_cast<size_t>(d_static + tr_col) * B_ld;
                  float* __restrict__ sig_dst = kpar_bw.X_ple_sig.data() + static_cast<size_t>(tr_col) * B_ld;
                  for (int bi = 0; bi < B; ++bi) {
                    const uint8_t ms = m_col[bi];
                    dst[bi] = (ms >= ple_bins)
                                  ? be
                                  : (be + pr[ms * kPleEmb + c] + f_col[bi] * pm_c[ms] * wm_c[ms]);
                  }
                  int bi = 0;
#if defined(__aarch64__)
                  for (; bi + 3 < B; bi += 4) {
                    float32x4_t zv = vld1q_f32(dst + bi);
                    float32x4_t sg = trunk_detail::vfast_sigmoid_clamped20_f32(zv);
                    vst1q_f32(sig_dst + bi, sg);
                    vst1q_f32(dst + bi, vmulq_f32(zv, sg));
                  }
#endif
                  for (; bi < B; ++bi) {
                    float z = dst[bi];
                    float sg = trunk_detail::fast_sigmoid_clamped20(z);
                    sig_dst[bi] = sg;
                    dst[bi] = z * sg;
                  }
                  if (in_thresh_u24 > 0u) {
                    uint8_t* m_out = kpar_bw.in_mask_tr.data() + static_cast<size_t>(tr_col) * in_mask_bytes;
                    trunk_detail::apply_col_drop_lowbias32(
                        dst, B, perm.data() + st, in_thresh_u24, inv_keep_in, b_salt, 1u, static_cast<uint32_t>(d_static + tr_col), m_out);
                  }
                }
              } else if (t_idx < d_static + n_ple + n_per) {
                const int u = t_idx - d_static - n_ple;
                const float* xp = shuf_data.X_per_shuf.col(u).data() + st;
                const int tr_col0 = per_col0_tr + u * d_proj;
                float* out_u = kpar_bw.X_in.data() + static_cast<size_t>(d_static + tr_col0) * B_ld;
                float* sig_u = kpar_bw.cache_Ps[u].data();
                trunk_detail::periodic_feature_fwd(
                    xp, B, k_freq, d_proj,
                    &per_omega.val(u, 0), static_cast<int>(per_omega.val.outerStride()),
                    per_W[u].val.data(),
                    &per_bias.val(u, 0), static_cast<int>(per_bias.val.outerStride()),
                    ts.per_th.data(), kpar_bw.cache_CS[u].data(), ts.per_pre.data(),
                    out_u, B_ld, sig_u, B_ld);
                if (in_thresh_u24 > 0u) {
                  for (int c = 0; c < d_proj; ++c) {
                    const int tr_col = tr_col0 + c;
                    float* dst_c = out_u + static_cast<size_t>(c) * B_ld;
                    uint8_t* m_out = kpar_bw.in_mask_tr.data() + static_cast<size_t>(tr_col) * in_mask_bytes;
                    trunk_detail::apply_col_drop_lowbias32(
                        dst_c, B, perm.data() + st, in_thresh_u24, inv_keep_in, b_salt, 1u, static_cast<uint32_t>(d_static + tr_col), m_out);
                  }
                }
              } else {
                const int c = t_idx - d_static - n_ple - n_per;
                const int dm = cat_dims[c];
                const int crd = cat_card[c];
                const int tr_col0 = cat_tr_off[c];
                const Eigen::MatrixXf& Ec = cat_E[c].val;
                const uint16_t* cb_col = shuf_data.cat_b_shuf.col(c).data() + st;
                for (int u = 0; u < dm; ++u) {
                  const int tr_col = tr_col0 + u;
                  const float* e_col = Ec.col(u).data();
                  float* __restrict__ dst = kpar_bw.X_in.data() + static_cast<size_t>(d_static + tr_col) * B_ld;
                  for (int bi = 0; bi < B; ++bi) {
                    int slot = std::min(static_cast<int>(cb_col[bi]), crd - 1);
                    dst[bi] = e_col[slot];
                  }
                  if (in_thresh_u24 > 0u) {
                    uint8_t* m_out = kpar_bw.in_mask_tr.data() + static_cast<size_t>(tr_col) * in_mask_bytes;
                    trunk_detail::apply_col_drop_lowbias32(
                        dst, B, perm.data() + st, in_thresh_u24, inv_keep_in, b_salt, 1u, static_cast<uint32_t>(d_static + tr_col), m_out);
                  }
                }
              }
            }

            // FiLM forward in parallel across column blocks (nowait -> shared Barrier 1)
            if (use_film) {
              constexpr int kCtxBlk = 32;
              const int n_cblk = (2 * H + kCtxBlk - 1) / kCtxBlk;
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
              for (int cb = 0; cb < n_cblk; ++cb) {
                const int c0 = cb * kCtxBlk;
                const int cn = std::min(kCtxBlk, 2 * H - c0);
                math::gemm_f32_raw(false, false, B, cn, d_ctx,
                                   shuf_data.C_ctx_shuf.data() + st, n_tr,
                                   kpar_bw.W_ctx_pack.data() + static_cast<size_t>(c0) * d_ctx, d_ctx,
                                   kpar_bw.Ctx_out.data() + static_cast<size_t>(c0) * B_ld, B_ld,
                                   inv_sqrt_dctx, 0.0f);
                if (c0 < H) {
                  const int g_end = std::min(H, c0 + cn);
                  for (int c = c0; c < g_end; ++c) {
                    math::vtanh_f32(B,
                                    kpar_bw.Ctx_out.data() + static_cast<size_t>(c) * B_ld,
                                    kpar_bw.Gamma_b.data() + static_cast<size_t>(c) * B_ld);
                  }
                }
              }
            }

#ifdef _OPENMP
#pragma omp barrier
#endif

            // Stage 2: K-Parallel independent Forward -> Loss -> Backward per pathway k = 0..K-1
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int k = 0; k < K; ++k) {
              // Build L2-resident W1_eff_tmp = diag(s_in * R_in[:,k]) * W1 ONCE per pathway k (reused across sub-batches!)
              const float* __restrict__ rk = R_in.val.col(k).data();
              const bool has_sin_k = use_input_scaling && (s_in.val.rows() == d_in);
              const float* __restrict__ sinp_k = has_sin_k ? s_in.val.data() : nullptr;
              for (int h = 0; h < H; ++h) {
                const float* __restrict__ w1h = W1.val.col(h).data();
                float* __restrict__ dst = ts.W1_eff_tmp.data() + static_cast<size_t>(h) * d_in;
                if (sinp_k) {
                  for (int d = 0; d < d_in; ++d) dst[d] = sinp_k[d] * w1h[d] * rk[d];
                } else {
                  for (int d = 0; d < d_in; ++d) dst[d] = w1h[d] * rk[d];
                }
              }

              std::memset(ts.gb1_acc.data(), 0, static_cast<size_t>(H) * sizeof(float));
              std::memset(ts.gb2_acc.data(), 0, static_cast<size_t>(H) * sizeof(float));
              std::memset(ts.gr2_acc.data(), 0, static_cast<size_t>(H) * sizeof(float));
              if (has_pa_tr) {
                std::memset(ts.ga1_acc.data(), 0, static_cast<size_t>(H) * sizeof(float));
                std::memset(ts.ga2_acc.data(), 0, static_cast<size_t>(H) * sizeof(float));
              }
              if (has_glu_tr) {
                std::memset(ts.gbg2_acc.data(), 0, static_cast<size_t>(H) * sizeof(float));
                std::memset(ts.ggb2_acc.data(), 0, static_cast<size_t>(H) * sizeof(float));
              }
              if (n_layers >= 3) {
                std::memset(ts.gb3_acc.data(), 0, static_cast<size_t>(H) * sizeof(float));
                std::memset(ts.gr3_acc.data(), 0, static_cast<size_t>(H) * sizeof(float));
                if (has_pa_tr) std::memset(ts.ga3_acc.data(), 0, static_cast<size_t>(H) * sizeof(float));
                if (has_glu_tr) {
                  std::memset(ts.gbg3_acc.data(), 0, static_cast<size_t>(H) * sizeof(float));
                  std::memset(ts.ggb3_acc.data(), 0, static_cast<size_t>(H) * sizeof(float));
                }
              }
              const float* al1_tr = has_pa_tr ? act_alpha1.val.data() : nullptr;
              const float* al2_tr = has_pa_tr ? act_alpha2.val.data() : nullptr;
              const float* al3_tr = (has_pa_tr && n_layers >= 3) ? act_alpha3.val.data() : nullptr;
              const float* gb2_tr = has_glu_tr ? glu_beta2.val.data() : nullptr;
              const float* gb3_tr = (has_glu_tr && n_layers >= 3) ? glu_beta3.val.data() : nullptr;
              if (out_dim == 1) {
                gtot.grad_W_out[k].setZero();
                gtot.grad_b_out(0, k) = 0.0f;
              } else {
                for (int oc = 0; oc < out_dim; ++oc) gtot.grad_b_out(oc, k) = 0.0f;
              }

              for (int s = 0; s < n_sub; ++s) {
                const int s_off = s * sub_step;
                if (s_off >= B) break;
                const int Bs = std::min(sub_step, B - s_off);
                const int sub_ld = (Bs + 3) & ~3;
                const int mask_bytes = (Bs + 7) >> 3;
                const float beta_acc = (s == 0) ? 0.0f : 1.0f;
                const int row0 = st + s_off;

                // --- Forward L1 ---
                math::gemm_f32_raw(false, false, Bs, H, d_in,
                                   kpar_bw.X_in.data() + s_off, B_ld,
                                   ts.W1_eff_tmp.data(), d_in,
                                   ts.H1.data(), sub_ld, w1_scale, 0.0f);

                trunk_detail::train_fused_silu_skip_rmsnorm_drop_r_fwd(
                    ts.H1.data(), sub_ld, nullptr, 0,
                    B1.val.col(k).data(), R2.val.col(k).data(),
                    ts.H1.data(), sub_ld, ts.sig1.data(), sub_ld,
                    ts.H1_drop.data(), sub_ld, ts.rms_inv1.data(),
                    (hid_thresh_u24 > 0u) ? ts.mask1.data() : nullptr, mask_bytes,
                    Bs, H, inv_H_f, perm.data() + row0, hid_thresh_u24, inv_keep_hid,
                    b_salt, 2u, static_cast<uint32_t>(k),
                    al1_tr, has_pa_tr ? ts.Z1.data() : nullptr, sub_ld);

                // --- Forward L2 ---
                const float* g_sub = use_film ? (kpar_bw.Gamma_b.data() + s_off) : nullptr;
                const float* b_sub = use_film ? (kpar_bw.Ctx_out.data() + static_cast<size_t>(H) * B_ld + s_off) : nullptr;
                const bool need_z_l23 = has_pa_tr || has_glu_tr;
                if (n_layers >= 3) {
                  math::gemm_f32_raw(false, false, Bs, H, H,
                                     ts.H1_drop.data(), sub_ld, W2.val.data(), H,
                                     ts.H2.data(), sub_ld, w2_scale, 0.0f);
                  if (has_glu_tr) {
                    math::gemm_f32_raw(false, false, Bs, H, H,
                                       ts.H1_drop.data(), sub_ld, W2_g.val.data(), H,
                                       ts.G2.data(), sub_ld, w2_scale, 0.0f);
                  }

                  trunk_detail::train_fused_silu_skip_rmsnorm_drop_r_fwd(
                      ts.H2.data(), sub_ld, ts.H1.data(), sub_ld,
                      B2.val.col(k).data(), R3.val.col(k).data(),
                      ts.H2.data(), sub_ld, ts.sig2.data(), sub_ld,
                      ts.H2_r3_drop.data(), sub_ld, ts.rms_inv2.data(),
                      (hid_thresh_u24 > 0u) ? ts.mask2.data() : nullptr, mask_bytes,
                      Bs, H, inv_H_f, perm.data() + row0, hid_thresh_u24, inv_keep_hid,
                      b_salt, 3u, static_cast<uint32_t>(k),
                      al2_tr, need_z_l23 ? ts.Z2.data() : nullptr, sub_ld,
                      has_glu_tr ? ts.G2.data() : nullptr, sub_ld,
                      has_glu_tr ? B2_g.val.col(k).data() : nullptr, gb2_tr,
                      has_glu_tr ? ts.sig_g2.data() : nullptr, sub_ld);

                  // --- Forward L3 ---
                  math::gemm_f32_raw(false, false, Bs, H, H,
                                     ts.H2_r3_drop.data(), sub_ld, W3.val.data(), H,
                                     ts.delta_a.data(), sub_ld, w2_scale, 0.0f);
                  if (has_glu_tr) {
                    math::gemm_f32_raw(false, false, Bs, H, H,
                                       ts.H2_r3_drop.data(), sub_ld, W3_g.val.data(), H,
                                       ts.G_last.data(), sub_ld, w2_scale, 0.0f);
                  }

                  trunk_detail::train_fused_last_silu_film_skip_drop_fwd(
                      ts.delta_a.data(), sub_ld, ts.H2.data(), sub_ld,
                      B3.val.col(k).data(), g_sub, B_ld, b_sub, B_ld,
                      ts.sig_last.data(), sub_ld, ts.S_last.data(), sub_ld,
                      ts.H_last_drop.data(), sub_ld,
                      (hid_thresh_u24 > 0u) ? ts.mask3.data() : nullptr, mask_bytes,
                      Bs, H, perm.data() + row0, hid_thresh_u24, inv_keep_hid,
                      b_salt, 4u, static_cast<uint32_t>(k),
                      al3_tr, need_z_l23 ? ts.Z_last.data() : nullptr, sub_ld,
                      has_glu_tr ? ts.G_last.data() : nullptr, sub_ld,
                      has_glu_tr ? B3_g.val.col(k).data() : nullptr, gb3_tr,
                      has_glu_tr ? ts.sig_g_last.data() : nullptr, sub_ld);
                } else {
                  math::gemm_f32_raw(false, false, Bs, H, H,
                                     ts.H1_drop.data(), sub_ld, W2.val.data(), H,
                                     ts.delta_a.data(), sub_ld, w2_scale, 0.0f);
                  if (has_glu_tr) {
                    math::gemm_f32_raw(false, false, Bs, H, H,
                                       ts.H1_drop.data(), sub_ld, W2_g.val.data(), H,
                                       ts.G_last.data(), sub_ld, w2_scale, 0.0f);
                  }

                  trunk_detail::train_fused_last_silu_film_skip_drop_fwd(
                      ts.delta_a.data(), sub_ld, ts.H1.data(), sub_ld,
                      B2.val.col(k).data(), g_sub, B_ld, b_sub, B_ld,
                      ts.sig_last.data(), sub_ld, ts.S_last.data(), sub_ld,
                      ts.H_last_drop.data(), sub_ld,
                      (hid_thresh_u24 > 0u) ? ts.mask2.data() : nullptr, mask_bytes,
                      Bs, H, perm.data() + row0, hid_thresh_u24, inv_keep_hid,
                      b_salt, 3u, static_cast<uint32_t>(k),
                      al2_tr, need_z_l23 ? ts.Z_last.data() : nullptr, sub_ld,
                      has_glu_tr ? ts.G_last.data() : nullptr, sub_ld,
                      has_glu_tr ? B2_g.val.col(k).data() : nullptr, gb2_tr,
                      has_glu_tr ? ts.sig_g_last.data() : nullptr, sub_ld);
                }

                // --- Forward Head ---
                if (out_dim == 1) {
                  trunk_detail::head_fwd_dim1(ts.H_last_drop.data(), sub_ld, W_out[k].val.data(),
                                              b_out.val(0, k), inv_sqrt_H, Bs, H, ts.Eta_tmp.data());
                } else {
                  math::gemm_f32_raw(false, false, Bs, out_dim, H,
                                     ts.H_last_drop.data(), sub_ld, W_out[k].val.data(), H,
                                     ts.Eta_tmp.data(), Bs, inv_sqrt_H, 0.0f);
                  for (int oc = 0; oc < out_dim; ++oc) {
                    const float bk = b_out.val(oc, k);
                    float* __restrict__ ep_oc = ts.Eta_tmp.data() + static_cast<size_t>(oc) * Bs;
                    for (int bi = 0; bi < Bs; ++bi) ep_oc[bi] += bk;
                  }
                }

                // --- Independent Per-Pathway Loss Backward ---
                const double* y_p = shuf_data.y_shuf.data() + row0;
                const double* sw_p = sample_weight ? (shuf_data.sw_shuf.data() + row0) : nullptr;
                if (task == TaskType::Regression) {
                  const double* b_p = shuf_data.base_shuf.col(0).data() + row0;
                  const double inv_hd = 1.0 / huber_delta;
                  for (int bi = 0; bi < Bs; ++bi) {
                    const double wi = sw_p ? sw_p[bi] : 1.0;
                    const double err_k = b_p[bi] + static_cast<double>(ts.Eta_tmp[bi]) - y_p[bi];
                    const double ratio_k = err_k * inv_hd;
                    ts.dEta_tmp[bi] = static_cast<float>(wi * (err_k / std::sqrt(1.0 + ratio_k * ratio_k)) * scale_loss);
                  }
                } else if (task == TaskType::Binary) {
                  const double* b_p = shuf_data.base_shuf.col(0).data() + row0;
                  for (int bi = 0; bi < Bs; ++bi) {
                    double eta = std::clamp(b_p[bi] + static_cast<double>(ts.Eta_tmp[bi]), -30.0, 30.0);
                    ts.loss_exp_buf[bi] = -eta;
                  }
                  math::vexp_f64(Bs, ts.loss_exp_buf.data(), ts.loss_exp_buf.data());
                  for (int bi = 0; bi < Bs; ++bi) {
                    const double wi = sw_p ? sw_p[bi] : 1.0;
                    const double p = 1.0 / (1.0 + ts.loss_exp_buf[bi]);
                    const double y_eff = (eff_label_smooth > 0.0)
                                             ? (y_p[bi] * (1.0 - eff_label_smooth) + 0.5 * eff_label_smooth)
                                             : y_p[bi];
                    ts.dEta_tmp[bi] = static_cast<float>(wi * (p - y_eff) * scale_loss);
                  }
                } else {
                  double* e_tmp = ts.e_tmp.data();
                  const double ls_base = (eff_label_smooth > 0.0) ? (eff_label_smooth / static_cast<double>(out_dim)) : 0.0;
                  const double ls_hi = 1.0 - eff_label_smooth;
                  for (int bi = 0; bi < Bs; ++bi) {
                    const double wi = sw_p ? sw_p[bi] : 1.0;
                    const int cls = std::clamp(static_cast<int>(std::llround(y_p[bi])), 0, out_dim - 1);
                    double max_e = -std::numeric_limits<double>::infinity();
                    for (int oc = 0; oc < out_dim; ++oc) {
                      double ev = shuf_data.base_shuf(row0 + bi, oc) +
                                  static_cast<double>(ts.Eta_tmp[static_cast<size_t>(oc) * Bs + bi]);
                      e_tmp[oc] = ev;
                      if (ev > max_e) max_e = ev;
                    }
                    double se = 0.0;
                    for (int oc = 0; oc < out_dim; ++oc) {
                      e_tmp[oc] = std::exp(std::clamp(e_tmp[oc] - max_e, -60.0, 0.0));
                      se += e_tmp[oc];
                    }
                    const double inv_se = (se > 0.0) ? (1.0 / se) : (1.0 / out_dim);
                    for (int oc = 0; oc < out_dim; ++oc) {
                      const double target = ((oc == cls) ? ls_hi : 0.0) + ls_base;
                      ts.dEta_tmp[static_cast<size_t>(oc) * Bs + bi] =
                          static_cast<float>(wi * (e_tmp[oc] * inv_se - target) * scale_loss);
                    }
                  }
                }

                // --- Backward Head + Last Drop + FiLM + Last SiLU/SwiGLU ---
                const uint8_t* mask_last = (hid_thresh_u24 > 0u)
                                               ? ((n_layers >= 3) ? ts.mask3.data() : ts.mask2.data())
                                               : nullptr;
                float* gb_last_ptr = (n_layers >= 3) ? ts.gb3_acc.data() : ts.gb2_acc.data();
                const float* al_last_tr = (n_layers >= 3) ? al3_tr : al2_tr;
                float* ga_last_ptr = has_pa_tr ? ((n_layers >= 3) ? ts.ga3_acc.data() : ts.ga2_acc.data()) : nullptr;
                const float* gb_glu_last = (n_layers >= 3) ? gb3_tr : gb2_tr;
                float* gbg_last_ptr = has_glu_tr ? ((n_layers >= 3) ? ts.gbg3_acc.data() : ts.gbg2_acc.data()) : nullptr;
                float* ggb_last_ptr = has_glu_tr ? ((n_layers >= 3) ? ts.ggb3_acc.data() : ts.ggb2_acc.data()) : nullptr;
                if (out_dim == 1) {
                  float gb_out_ref = gtot.grad_b_out(0, k);
                  trunk_detail::train_fused_head_drop_film_silu_bwd_dim1(
                      ts.H_last_drop.data(), sub_ld, ts.dEta_tmp.data(),
                      W_out[k].val.data(), inv_sqrt_H,
                      ts.sig_last.data(), sub_ld, ts.S_last.data(), sub_ld,
                      g_sub, B_ld, mask_last, mask_bytes,
                      hid_thresh_u24 > 0u, inv_keep_hid,
                      ts.delta_a.data(), sub_ld, ts.delta_b.data(), sub_ld,
                      use_film ? ts.dCtx_sub.data() : nullptr, sub_ld,
                      gtot.grad_W_out[k].data(), gb_last_ptr, gb_out_ref, Bs, H,
                      need_z_l23 ? ts.Z_last.data() : nullptr, sub_ld, al_last_tr, ga_last_ptr,
                      has_glu_tr ? ts.G_last.data() : nullptr, sub_ld,
                      has_glu_tr ? ts.sig_g_last.data() : nullptr, sub_ld,
                      gb_glu_last, has_glu_tr ? ts.delta_g.data() : nullptr, sub_ld,
                      gbg_last_ptr, ggb_last_ptr);
                  gtot.grad_b_out(0, k) = gb_out_ref;
                } else {
                  math::gemm_f32_raw(true, false, H, out_dim, Bs,
                                     ts.H_last_drop.data(), sub_ld, ts.dEta_tmp.data(), Bs,
                                     gtot.grad_W_out[k].data(), H, inv_sqrt_H, beta_acc);
                  for (int oc = 0; oc < out_dim; ++oc) {
                    float sb = 0.0f;
                    const float* de = ts.dEta_tmp.data() + static_cast<size_t>(oc) * Bs;
                    for (int bi = 0; bi < Bs; ++bi) sb += de[bi];
                    gtot.grad_b_out(oc, k) += sb;
                  }
                  math::gemm_f32_raw(false, true, Bs, H, out_dim,
                                     ts.dEta_tmp.data(), Bs, W_out[k].val.data(), H,
                                     ts.delta_a.data(), sub_ld, inv_sqrt_H, 0.0f);
                  trunk_detail::train_fused_drop_film_silu_bwd_general(
                      ts.delta_a.data(), sub_ld, ts.sig_last.data(), sub_ld, ts.S_last.data(), sub_ld,
                      g_sub, B_ld, mask_last, mask_bytes,
                      hid_thresh_u24 > 0u, inv_keep_hid,
                      ts.delta_b.data(), sub_ld,
                      use_film ? ts.dCtx_sub.data() : nullptr, sub_ld,
                      gb_last_ptr, Bs, H,
                      need_z_l23 ? ts.Z_last.data() : nullptr, sub_ld, al_last_tr, ga_last_ptr,
                      has_glu_tr ? ts.G_last.data() : nullptr, sub_ld,
                      has_glu_tr ? ts.sig_g_last.data() : nullptr, sub_ld,
                      gb_glu_last, has_glu_tr ? ts.delta_g.data() : nullptr, sub_ld,
                      gbg_last_ptr, ggb_last_ptr);
                }

                if (use_film) {
                  math::gemm_f32_raw(true, false, d_ctx, 2 * H, Bs,
                                     shuf_data.C_ctx_shuf.data() + row0, n_tr,
                                     ts.dCtx_sub.data(), sub_ld,
                                     kpar_bw.grad_ctx_k[k].data(), d_ctx, inv_sqrt_dctx, beta_acc);
                }

                // --- Backward L3 (when n_layers >= 3) ---
                if (n_layers >= 3) {
                  math::gemm_f32_raw(true, false, H, H, Bs,
                                     ts.H2_r3_drop.data(), sub_ld, ts.delta_b.data(), sub_ld,
                                     kpar_bw.grad_W3_k[k].data(), H, w2_scale, beta_acc);
                  if (has_glu_tr) {
                    math::gemm_f32_raw(true, false, H, H, Bs,
                                       ts.H2_r3_drop.data(), sub_ld, ts.delta_g.data(), sub_ld,
                                       kpar_bw.grad_W3_g_k[k].data(), H, w2_scale, beta_acc);
                  }
                  // Overwrite now-dead H2_r3_drop with dH2_norm
                  math::gemm_f32_raw(false, true, Bs, H, H,
                                     ts.delta_b.data(), sub_ld, W3.val.data(), H,
                                     ts.H2_r3_drop.data(), sub_ld, w2_scale, 0.0f);
                  if (has_glu_tr) {
                    math::gemm_f32_raw(false, true, Bs, H, H,
                                       ts.delta_g.data(), sub_ld, W3_g.val.data(), H,
                                       ts.H2_r3_drop.data(), sub_ld, w2_scale, 1.0f);
                  }

                  trunk_detail::train_fused_rmsnorm_r_drop_skip_silu_bwd(
                      ts.H2_r3_drop.data(), sub_ld, ts.H2.data(), sub_ld, ts.H1.data(), sub_ld,
                      ts.sig2.data(), sub_ld, ts.delta_a.data(), sub_ld,
                      ts.rms_inv2.data(), R3.val.col(k).data(),
                      (hid_thresh_u24 > 0u) ? ts.mask2.data() : nullptr, mask_bytes,
                      hid_thresh_u24 > 0u, inv_keep_hid,
                      ts.delta_a.data(), sub_ld, ts.delta_b.data(), sub_ld,
                      ts.gr3_acc.data(), ts.gb2_acc.data(), Bs, H, inv_H_f,
                      need_z_l23 ? ts.Z2.data() : nullptr, sub_ld, al2_tr,
                      has_pa_tr ? ts.ga2_acc.data() : nullptr,
                      has_glu_tr ? ts.G2.data() : nullptr, sub_ld,
                      has_glu_tr ? ts.sig_g2.data() : nullptr, sub_ld,
                      gb2_tr, has_glu_tr ? ts.delta_g.data() : nullptr, sub_ld,
                      has_glu_tr ? ts.gbg2_acc.data() : nullptr,
                      has_glu_tr ? ts.ggb2_acc.data() : nullptr);
                }

                // --- Backward L2 ---
                math::gemm_f32_raw(true, false, H, H, Bs,
                                   ts.H1_drop.data(), sub_ld, ts.delta_b.data(), sub_ld,
                                   kpar_bw.grad_W2_k[k].data(), H, w2_scale, beta_acc);
                if (has_glu_tr) {
                  math::gemm_f32_raw(true, false, H, H, Bs,
                                     ts.H1_drop.data(), sub_ld, ts.delta_g.data(), sub_ld,
                                     kpar_bw.grad_W2_g_k[k].data(), H, w2_scale, beta_acc);
                }
                // Overwrite now-dead H1_drop with dH1_norm
                math::gemm_f32_raw(false, true, Bs, H, H,
                                   ts.delta_b.data(), sub_ld, W2.val.data(), H,
                                   ts.H1_drop.data(), sub_ld, w2_scale, 0.0f);
                if (has_glu_tr) {
                  math::gemm_f32_raw(false, true, Bs, H, H,
                                     ts.delta_g.data(), sub_ld, W2_g.val.data(), H,
                                     ts.H1_drop.data(), sub_ld, w2_scale, 1.0f);
                }

                trunk_detail::train_fused_rmsnorm_r_drop_skip_silu_bwd(
                    ts.H1_drop.data(), sub_ld, ts.H1.data(), sub_ld, nullptr, 0,
                    ts.sig1.data(), sub_ld, ts.delta_a.data(), sub_ld,
                    ts.rms_inv1.data(), R2.val.col(k).data(),
                    (hid_thresh_u24 > 0u) ? ts.mask1.data() : nullptr, mask_bytes,
                    hid_thresh_u24 > 0u, inv_keep_hid,
                    nullptr, 0, ts.delta_b.data(), sub_ld,
                    ts.gr2_acc.data(), ts.gb1_acc.data(), Bs, H, inv_H_f,
                    has_pa_tr ? ts.Z1.data() : nullptr, sub_ld, al1_tr,
                    has_pa_tr ? ts.ga1_acc.data() : nullptr);

                // --- Backward L1 ---
                math::gemm_f32_raw(true, false, d_in, H, Bs,
                                   kpar_bw.X_in.data() + s_off, B_ld,
                                   ts.delta_b.data(), sub_ld,
                                   ts.grad_W1_eff_tmp.data(), d_in, w1_scale, beta_acc);

                if (d_train > 0) {
                  math::gemm_f32_raw(false, true, Bs, d_train, H,
                                     ts.delta_b.data(), sub_ld,
                                     ts.W1_eff_tmp.data() + d_static, d_in,
                                     kpar_bw.dX_tr_k[k].data() + s_off, B_ld, w1_scale, 0.0f);
                }
              } // end sub-batch s loop

              // Unpack L1 grad_W1_eff_tmp into grad_W1_k[k], grad_R_in[:, k], and grad_s_in_k[k]
              float* __restrict__ grk = gtot.grad_R_in.col(k).data();
              float* __restrict__ gsik = has_sin_k ? kpar_bw.grad_s_in_k[k].data() : nullptr;
              std::memset(grk, 0, static_cast<size_t>(d_in) * sizeof(float));
              if (gsik) std::memset(gsik, 0, static_cast<size_t>(d_in) * sizeof(float));
              for (int h = 0; h < H; ++h) {
                const float* __restrict__ ge = ts.grad_W1_eff_tmp.data() + static_cast<size_t>(h) * d_in;
                float* __restrict__ gw1 = kpar_bw.grad_W1_k[k].col(h).data();
                const float* __restrict__ w1h = W1.val.col(h).data();
                if (sinp_k) {
                  for (int d = 0; d < d_in; ++d) {
                    const float gv = ge[d];
                    const float sv = sinp_k[d];
                    gw1[d] = gv * rk[d] * sv;
                    grk[d] += gv * w1h[d] * sv;
                    gsik[d] += gv * w1h[d] * rk[d];
                  }
                } else {
                  for (int d = 0; d < d_in; ++d) {
                    const float gv = ge[d];
                    gw1[d] = gv * rk[d];
                    grk[d] += gv * w1h[d];
                  }
                }
              }
              std::memcpy(gtot.grad_B1.col(k).data(), ts.gb1_acc.data(), static_cast<size_t>(H) * sizeof(float));
              std::memcpy(gtot.grad_B2.col(k).data(), ts.gb2_acc.data(), static_cast<size_t>(H) * sizeof(float));
              std::memcpy(gtot.grad_R2.col(k).data(), ts.gr2_acc.data(), static_cast<size_t>(H) * sizeof(float));
              if (has_pa_tr) {
                std::memcpy(kpar_bw.grad_alpha1_k[k].data(), ts.ga1_acc.data(), static_cast<size_t>(H) * sizeof(float));
                std::memcpy(kpar_bw.grad_alpha2_k[k].data(), ts.ga2_acc.data(), static_cast<size_t>(H) * sizeof(float));
              }
              if (has_glu_tr) {
                std::memcpy(gtot.grad_B2_g.col(k).data(), ts.gbg2_acc.data(), static_cast<size_t>(H) * sizeof(float));
                std::memcpy(kpar_bw.grad_glu_beta2_k[k].data(), ts.ggb2_acc.data(), static_cast<size_t>(H) * sizeof(float));
              }
              if (n_layers >= 3) {
                std::memcpy(gtot.grad_B3.col(k).data(), ts.gb3_acc.data(), static_cast<size_t>(H) * sizeof(float));
                std::memcpy(gtot.grad_R3.col(k).data(), ts.gr3_acc.data(), static_cast<size_t>(H) * sizeof(float));
                if (has_pa_tr) {
                  std::memcpy(kpar_bw.grad_alpha3_k[k].data(), ts.ga3_acc.data(), static_cast<size_t>(H) * sizeof(float));
                }
                if (has_glu_tr) {
                  std::memcpy(gtot.grad_B3_g.col(k).data(), ts.gbg3_acc.data(), static_cast<size_t>(H) * sizeof(float));
                  std::memcpy(kpar_bw.grad_glu_beta3_k[k].data(), ts.ggb3_acc.data(), static_cast<size_t>(H) * sizeof(float));
                }
              }
            } // end K-parallel for (implicit barrier)

            // Stage 3a: Deterministic fixed-order k=0..K-1 reduction of W1, W2, W3, W2_g, W3_g, FiLM
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int h = 0; h < H; ++h) {
              {
                float* __restrict__ dst = gtot.grad_W1.col(h).data();
                std::memcpy(dst, kpar_bw.grad_W1_k[0].col(h).data(), static_cast<size_t>(d_in) * sizeof(float));
                for (int k = 1; k < K; ++k) {
                  const float* __restrict__ src = kpar_bw.grad_W1_k[k].col(h).data();
                  for (int d = 0; d < d_in; ++d) dst[d] += src[d];
                }
                double cn2 = 0.0;
                for (int d = 0; d < d_in; ++d) cn2 += static_cast<double>(dst[d]) * static_cast<double>(dst[d]);
                kpar_bw.w1_col_n2[h] = cn2;
              }
              {
                float* __restrict__ dst = gtot.grad_W2.col(h).data();
                std::memcpy(dst, kpar_bw.grad_W2_k[0].col(h).data(), static_cast<size_t>(H) * sizeof(float));
                for (int k = 1; k < K; ++k) {
                  const float* __restrict__ src = kpar_bw.grad_W2_k[k].col(h).data();
                  for (int d = 0; d < H; ++d) dst[d] += src[d];
                }
                double cn2 = 0.0;
                for (int d = 0; d < H; ++d) cn2 += static_cast<double>(dst[d]) * static_cast<double>(dst[d]);
                kpar_bw.w2_col_n2[h] = cn2;
              }
              if (has_glu_tr) {
                float* __restrict__ dst = gtot.grad_W2_g.col(h).data();
                std::memcpy(dst, kpar_bw.grad_W2_g_k[0].col(h).data(), static_cast<size_t>(H) * sizeof(float));
                for (int k = 1; k < K; ++k) {
                  const float* __restrict__ src = kpar_bw.grad_W2_g_k[k].col(h).data();
                  for (int d = 0; d < H; ++d) dst[d] += src[d];
                }
                double cn2 = 0.0;
                for (int d = 0; d < H; ++d) cn2 += static_cast<double>(dst[d]) * static_cast<double>(dst[d]);
                kpar_bw.w2g_col_n2[h] = cn2;
              }
              if (n_layers >= 3) {
                float* __restrict__ dst = gtot.grad_W3.col(h).data();
                std::memcpy(dst, kpar_bw.grad_W3_k[0].col(h).data(), static_cast<size_t>(H) * sizeof(float));
                for (int k = 1; k < K; ++k) {
                  const float* __restrict__ src = kpar_bw.grad_W3_k[k].col(h).data();
                  for (int d = 0; d < H; ++d) dst[d] += src[d];
                }
                double cn2 = 0.0;
                for (int d = 0; d < H; ++d) cn2 += static_cast<double>(dst[d]) * static_cast<double>(dst[d]);
                kpar_bw.w3_col_n2[h] = cn2;
                if (has_glu_tr) {
                  float* __restrict__ dstg = gtot.grad_W3_g.col(h).data();
                  std::memcpy(dstg, kpar_bw.grad_W3_g_k[0].col(h).data(), static_cast<size_t>(H) * sizeof(float));
                  for (int k = 1; k < K; ++k) {
                    const float* __restrict__ srcg = kpar_bw.grad_W3_g_k[k].col(h).data();
                    for (int d = 0; d < H; ++d) dstg[d] += srcg[d];
                  }
                  double cn2g = 0.0;
                  for (int d = 0; d < H; ++d) cn2g += static_cast<double>(dstg[d]) * static_cast<double>(dstg[d]);
                  kpar_bw.w3g_col_n2[h] = cn2g;
                }
              }
              if (use_film) {
                float* __restrict__ dg = gtot.grad_Gamma.col(h).data();
                float* __restrict__ db = gtot.grad_Beta.col(h).data();
                std::memcpy(dg, kpar_bw.grad_ctx_k[0].col(h).data(), static_cast<size_t>(d_ctx) * sizeof(float));
                std::memcpy(db, kpar_bw.grad_ctx_k[0].col(H + h).data(), static_cast<size_t>(d_ctx) * sizeof(float));
                for (int k = 1; k < K; ++k) {
                  const float* __restrict__ sg = kpar_bw.grad_ctx_k[k].col(h).data();
                  const float* __restrict__ sb = kpar_bw.grad_ctx_k[k].col(H + h).data();
                  for (int d = 0; d < d_ctx; ++d) { dg[d] += sg[d]; db[d] += sb[d]; }
                }
                double gn2 = 0.0, bn2 = 0.0;
                for (int d = 0; d < d_ctx; ++d) {
                  gn2 += static_cast<double>(dg[d]) * static_cast<double>(dg[d]);
                  bn2 += static_cast<double>(db[d]) * static_cast<double>(db[d]);
                }
                gamma_col_n2[h] = gn2;
                beta_col_n2[h] = bn2;
              }
            }

            // Stage 3b: Parallel embedding backward (fused deterministic dX_tr_k reduction + PLE/Per/Cat bwd)
            if (n_emb_tasks > 0) {
              auto reduce_tr_col = [&](int tr_col, float* __restrict__ dst_dx) noexcept {
                const size_t col_off = static_cast<size_t>(tr_col) * B_ld;
                std::memcpy(dst_dx, kpar_bw.dX_tr_k[0].data() + col_off, static_cast<size_t>(B) * sizeof(float));
                for (int k = 1; k < K; ++k) {
                  const float* __restrict__ src = kpar_bw.dX_tr_k[k].data() + col_off;
                  for (int bi = 0; bi < B; ++bi) dst_dx[bi] += src[bi];
                }
                if (in_thresh_u24 > 0u) {
                  const uint8_t* mcol = kpar_bw.in_mask_tr.data() + static_cast<size_t>(tr_col) * in_mask_bytes;
                  for (int bi = 0; bi < B; ++bi) {
                    dst_dx[bi] = (((mcol[bi >> 3] >> (bi & 7)) & 1u) != 0u) ? (dst_dx[bi] * inv_keep_in) : 0.0f;
                  }
                }
              };

#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
              for (int et = 0; et < n_emb_tasks; ++et) {
                if (et < n_ple) {
                  const int p = et;
                  std::memset(ts.ple_acc_pref.data(), 0, static_cast<size_t>(ple_bins * kPleEmb) * sizeof(float));
                  std::memset(ts.ple_acc_frac.data(), 0, static_cast<size_t>(ple_bins * kPleEmb) * sizeof(float));
                  const uint8_t* m_col = shuf_data.ple_m_shuf.col(p).data() + st;
                  const float* f_col = shuf_data.ple_f_shuf.col(p).data() + st;
                  const float* pm_c = ple_mult.data() + p * ple_bins;
                  const float* mu_c = ple_mean.data() + p * ple_bins;
                  double pb_n2 = 0.0;
                  for (int c = 0; c < kPleEmb; ++c) {
                    const int tr_col = p * kPleEmb + c;
                    reduce_tr_col(tr_col, ts.col_dx.data());
                    const float* out_col = kpar_bw.X_in.data() + static_cast<size_t>(d_static + tr_col) * B_ld;
                    const float* sig_col = kpar_bw.X_ple_sig.data() + static_cast<size_t>(tr_col) * B_ld;
                    float gb = 0.0f;
                    for (int bi = 0; bi < B; ++bi) {
                      const float clean_y = (in_thresh_u24 > 0u) ? (out_col[bi] * keep_prob_in) : out_col[bi];
                      const float sg = sig_col[bi];
                      const float dz = ts.col_dx[bi] * (sg + clean_y * (1.0f - sg));
                      gb += dz;
                      const uint8_t ms = m_col[bi];
                      if (ms < ple_bins) {
                        ts.ple_acc_pref[static_cast<size_t>(ms) * kPleEmb + c] += dz;
                        ts.ple_acc_frac[static_cast<size_t>(ms) * kPleEmb + c] += dz * f_col[bi];
                      }
                    }
                    gtot.grad_ple_bias(p, c) = gb;
                    pb_n2 += static_cast<double>(gb) * static_cast<double>(gb);
                    float suf = 0.0f;
                    float* gw = gtot.grad_ple_W[p].col(c).data();
                    for (int mb = ple_bins - 1; mb >= 0; --mb) {
                      float g_m = suf + ts.ple_acc_frac[static_cast<size_t>(mb) * kPleEmb + c] - mu_c[mb] * gb;
                      gw[mb] = g_m * pm_c[mb];
                      suf += ts.ple_acc_pref[static_cast<size_t>(mb) * kPleEmb + c];
                    }
                  }
                  kpar_bw.ple_bias_n2[p] = pb_n2;
                  slots[slot_ple_W0 + p].norm2 = gtot.grad_ple_W[p].squaredNorm();
                } else if (et < n_ple + n_per) {
                  const int u = et - n_ple;
                  const int tr_col0 = per_col0_tr + u * d_proj;
                  double pb_n2 = 0.0;
                  for (int c = 0; c < d_proj; ++c) {
                    const int tr_col = tr_col0 + c;
                    reduce_tr_col(tr_col, ts.col_dx.data());
                    const float* out_col = kpar_bw.X_in.data() + static_cast<size_t>(d_static + tr_col) * B_ld;
                    const float* sig_col = kpar_bw.cache_Ps[u].data() + static_cast<size_t>(c) * B_ld;
                    float* __restrict__ dpre_c = ts.per_dpre.data() + static_cast<size_t>(c) * B_ld;
                    float gb = 0.0f;
                    for (int bi = 0; bi < B; ++bi) {
                      const float clean_y = (in_thresh_u24 > 0u) ? (out_col[bi] * keep_prob_in) : out_col[bi];
                      const float sg = sig_col[bi];
                      const float d = ts.col_dx[bi] * (sg + clean_y * (1.0f - sg));
                      dpre_c[bi] = d;
                      gb += d;
                    }
                    gtot.grad_per_bias(u, c) = gb;
                    pb_n2 += static_cast<double>(gb) * static_cast<double>(gb);
                  }
                  kpar_bw.per_bias_n2[u] = pb_n2;
                  trunk_detail::periodic_feature_bwd(
                      shuf_data.X_per_shuf.col(u).data() + st, B, k_freq, d_proj,
                      kpar_bw.cache_CS[u].data(), per_W[u].val.data(),
                      ts.per_dpre.data(), B_ld,
                      gtot.grad_per_W[u].data(),
                      &gtot.grad_per_om(u, 0), static_cast<int>(gtot.grad_per_om.outerStride()),
                      ts.per_grad_cs.empty() ? nullptr : ts.per_grad_cs.data());
                  double om_n2 = 0.0;
                  for (int f = 0; f < k_freq; ++f) {
                    double v = static_cast<double>(gtot.grad_per_om(u, f));
                    om_n2 += v * v;
                  }
                  kpar_bw.per_om_n2[u] = om_n2;
                  slots[slot_per_W0 + u].norm2 = gtot.grad_per_W[u].squaredNorm();
                } else {
                  const int c = et - n_ple - n_per;
                  const int dm = cat_dims[c];
                  const int crd = cat_card[c];
                  const int tr_col0 = cat_tr_off[c];
                  const uint16_t* cb_col = shuf_data.cat_b_shuf.col(c).data() + st;
                  gtot.grad_cat_E[c].setZero();
                  for (int u = 0; u < dm; ++u) {
                    reduce_tr_col(tr_col0 + u, ts.col_dx.data());
                    float* __restrict__ ge_col = gtot.grad_cat_E[c].col(u).data();
                    for (int bi = 0; bi < B; ++bi) {
                      int slot = std::min(static_cast<int>(cb_col[bi]), crd - 1);
                      ge_col[slot] += ts.col_dx[bi];
                    }
                  }
                  slots[slot_cat0 + c].norm2 = gtot.grad_cat_E[c].squaredNorm();
                }
              }
            }

            // Stage 3c: Norm2 for direct slots (B1..B3, R2..R3, R_in, b_out, W_out[k])
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int di = 0; di < n_direct_norm; ++di) {
              const int ti = direct_norm_slots[di];
              slots[ti].norm2 = slots[ti].s_grad[0]->squaredNorm();
            }

#ifdef _OPENMP
#pragma omp barrier
#endif

            // Stage 3d: Global grad norm + clip + LR schedule (fixed deterministic order!)
#ifdef _OPENMP
#pragma omp single
#endif
            {
              double n2_w1 = 0.0, n2_w2 = 0.0, n2_w3 = 0.0, n2_w2g = 0.0, n2_w3g = 0.0, n2_g = 0.0, n2_b = 0.0;
              for (int h = 0; h < H; ++h) {
                n2_w1 += kpar_bw.w1_col_n2[h];
                n2_w2 += kpar_bw.w2_col_n2[h];
                if (has_glu_tr) n2_w2g += kpar_bw.w2g_col_n2[h];
                if (n_layers >= 3) {
                  n2_w3 += kpar_bw.w3_col_n2[h];
                  if (has_glu_tr) n2_w3g += kpar_bw.w3g_col_n2[h];
                }
                if (use_film) { n2_g += gamma_col_n2[h]; n2_b += beta_col_n2[h]; }
              }
              slots[slot_W1].norm2 = n2_w1;
              slots[slot_W2].norm2 = n2_w2;
              if (slot_W3 >= 0) slots[slot_W3].norm2 = n2_w3;
              if (slot_W2_g >= 0) slots[slot_W2_g].norm2 = n2_w2g;
              if (slot_W3_g >= 0) slots[slot_W3_g].norm2 = n2_w3g;
              if (slot_Gamma >= 0) slots[slot_Gamma].norm2 = n2_g;
              if (slot_Beta >= 0) slots[slot_Beta].norm2 = n2_b;
              if (slot_s_in >= 0) {
                float* __restrict__ dst_s = gtot.grad_s_in.data();
                std::memcpy(dst_s, kpar_bw.grad_s_in_k[0].data(), static_cast<size_t>(d_in) * sizeof(float));
                for (int k = 1; k < K; ++k) {
                  const float* __restrict__ src_s = kpar_bw.grad_s_in_k[k].data();
                  for (int d = 0; d < d_in; ++d) dst_s[d] += src_s[d];
                }
                double n2_sin = 0.0;
                for (int d = 0; d < d_in; ++d) n2_sin += static_cast<double>(dst_s[d]) * static_cast<double>(dst_s[d]);
                slots[slot_s_in].norm2 = n2_sin;
              }
              auto reduce_alpha_slot = [&](int slot_a, Eigen::MatrixXf& dst_m,
                                           const std::vector<Eigen::VectorXf>& src_k) {
                if (slot_a < 0) return;
                float* __restrict__ dst_a = dst_m.data();
                std::memcpy(dst_a, src_k[0].data(), static_cast<size_t>(H) * sizeof(float));
                for (int k = 1; k < K; ++k) {
                  const float* __restrict__ src_a = src_k[k].data();
                  for (int h = 0; h < H; ++h) dst_a[h] += src_a[h];
                }
                double n2_a = 0.0;
                for (int h = 0; h < H; ++h) n2_a += static_cast<double>(dst_a[h]) * static_cast<double>(dst_a[h]);
                slots[slot_a].norm2 = n2_a;
              };
              reduce_alpha_slot(slot_alpha1, gtot.grad_alpha1, kpar_bw.grad_alpha1_k);
              reduce_alpha_slot(slot_alpha2, gtot.grad_alpha2, kpar_bw.grad_alpha2_k);
              reduce_alpha_slot(slot_alpha3, gtot.grad_alpha3, kpar_bw.grad_alpha3_k);
              reduce_alpha_slot(slot_glu_beta2, gtot.grad_glu_beta2, kpar_bw.grad_glu_beta2_k);
              reduce_alpha_slot(slot_glu_beta3, gtot.grad_glu_beta3, kpar_bw.grad_glu_beta3_k);
              if (slot_ple_bias >= 0) {
                double s_pb = 0.0;
                for (int p = 0; p < n_ple; ++p) s_pb += kpar_bw.ple_bias_n2[p];
                slots[slot_ple_bias].norm2 = s_pb;
              }
              if (slot_per_bias >= 0) {
                double s_pb = 0.0, s_om = 0.0;
                for (int u = 0; u < n_per; ++u) {
                  s_pb += kpar_bw.per_bias_n2[u];
                  s_om += kpar_bw.per_om_n2[u];
                }
                slots[slot_per_bias].norm2 = s_pb;
                slots[slot_per_om].norm2 = s_om;
              }

              double tot_n2 = 0.0;
              for (int ti = 0; ti < n_slots; ++ti) tot_n2 += slots[ti].norm2;
              double tot_n = std::sqrt(tot_n2);
              shared_clip_sc = (tot_n > 2.0 && std::isfinite(tot_n)) ? static_cast<float>(2.0 / tot_n) : 1.0f;
              int g_s = base_step + b_idx + 1;
              int a_s = base_adam + b_idx + 1;
              shared_cur_lr = cfg.lr * compute_lr_mult(ep, g_s);
              shared_b1c = 1.0 - std::pow(beta1, a_s);
              shared_b2c = 1.0 - std::pow(beta2, g_s);
              shared_ema_decay = use_film ? kEmaDecay
                                          : std::min(kDirEmaMax, static_cast<float>(g_s) /
                                                                     static_cast<float>(g_s + 10));
            }

            // Stage 4: Single-pass fused Clip + AdamW + EMA update across all parameters
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int h = 0; h < H; ++h) {
              {
                ParamSlot& sw1 = slots[slot_W1];
                const size_t off = static_cast<size_t>(h) * d_in;
                trunk_detail::adamw_ema_fused_update(
                    sw1.param->val.data() + off, sw1.param->m.data() + off, sw1.param->v.data() + off,
                    sw1.ema.data() + off, gtot.grad_W1.data() + off, d_in, shared_clip_sc,
                    shared_cur_lr * sw1.lr_mult, beta1, beta2, eps, shared_b1c, shared_b2c,
                    eff_wd * sw1.wd_mult, shared_ema_decay);
              }
              {
                ParamSlot& sw2 = slots[slot_W2];
                const size_t off = static_cast<size_t>(h) * H;
                trunk_detail::adamw_ema_fused_update(
                    sw2.param->val.data() + off, sw2.param->m.data() + off, sw2.param->v.data() + off,
                    sw2.ema.data() + off, gtot.grad_W2.data() + off, H, shared_clip_sc,
                    shared_cur_lr * sw2.lr_mult, beta1, beta2, eps, shared_b1c, shared_b2c,
                    eff_wd * sw2.wd_mult, shared_ema_decay);
              }
              if (slot_W3 >= 0) {
                ParamSlot& sw3 = slots[slot_W3];
                const size_t off = static_cast<size_t>(h) * H;
                trunk_detail::adamw_ema_fused_update(
                    sw3.param->val.data() + off, sw3.param->m.data() + off, sw3.param->v.data() + off,
                    sw3.ema.data() + off, gtot.grad_W3.data() + off, H, shared_clip_sc,
                    shared_cur_lr * sw3.lr_mult, beta1, beta2, eps, shared_b1c, shared_b2c,
                    eff_wd * sw3.wd_mult, shared_ema_decay);
              }
              if (slot_W2_g >= 0) {
                ParamSlot& sw2g = slots[slot_W2_g];
                const size_t off = static_cast<size_t>(h) * H;
                trunk_detail::adamw_ema_fused_update(
                    sw2g.param->val.data() + off, sw2g.param->m.data() + off, sw2g.param->v.data() + off,
                    sw2g.ema.data() + off, gtot.grad_W2_g.data() + off, H, shared_clip_sc,
                    shared_cur_lr * sw2g.lr_mult, beta1, beta2, eps, shared_b1c, shared_b2c,
                    eff_wd * sw2g.wd_mult, shared_ema_decay);
              }
              if (slot_W3_g >= 0) {
                ParamSlot& sw3g = slots[slot_W3_g];
                const size_t off = static_cast<size_t>(h) * H;
                trunk_detail::adamw_ema_fused_update(
                    sw3g.param->val.data() + off, sw3g.param->m.data() + off, sw3g.param->v.data() + off,
                    sw3g.ema.data() + off, gtot.grad_W3_g.data() + off, H, shared_clip_sc,
                    shared_cur_lr * sw3g.lr_mult, beta1, beta2, eps, shared_b1c, shared_b2c,
                    eff_wd * sw3g.wd_mult, shared_ema_decay);
              }
            }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int oi = 0; oi < n_other_update; ++oi) {
              ParamSlot& sl = slots[other_update_slots[oi]];
              const int sz = static_cast<int>(sl.param->val.size());
              trunk_detail::adamw_ema_fused_update(
                  sl.param->val.data(), sl.param->m.data(), sl.param->v.data(),
                  sl.ema.data(), sl.s_grad[0]->data(), sz, shared_clip_sc,
                  shared_cur_lr * sl.lr_mult, beta1, beta2, eps, shared_b1c, shared_b2c,
                  eff_wd * sl.wd_mult, shared_ema_decay,
                  sl.clamp_range, sl.clamp_lo, sl.clamp_hi);
            }
          } // end batch loop
        } // end single epoch-wide omp parallel region
        global_step += n_batches;
        adam_step += n_batches;
      } else {
        // Graceful batch-slice parallel fallback ONLY when K < 4 (bitwise identical 1T == 8T)
        const int base_step = global_step;
        const int base_adam = adam_step;
        float shared_clip_sc = 1.0f;
        double shared_cur_lr = cfg.lr;
        double shared_b1c = 1.0, shared_b2c = 1.0;
        float shared_ema_decay = kEmaDecay;

#ifdef _OPENMP
#pragma omp parallel num_threads(n_thr_cpu) if (n_thr_cpu > 1)
#endif
        {
          trunk_detail::ScopedSingleThreadBlas blas_guard;
          int tid = 0;
#ifdef _OPENMP
          tid = (n_thr_cpu > 1) ? std::min(n_thr_cpu - 1, omp_get_thread_num()) : 0;
#endif
          SliceWork& sw_local = sw_pool[tid];
          for (int b_idx = 0; b_idx < n_batches; ++b_idx) {
            const int st = b_idx * eff_batch;
            const int B = std::min(eff_batch, n_tr - st);
            const int n_slices = (B + max_slice - 1) / max_slice;
            const float inv_b = 1.0f / static_cast<float>(B);
            const uint64_t b_salt = math::splitmix64(static_cast<uint64_t>(seed) ^
                                                     (static_cast<uint64_t>(fold_idx) << 32) ^
                                                     (static_cast<uint64_t>(ep) << 16) ^
                                                     static_cast<uint64_t>(b_idx));
#ifdef _OPENMP
#pragma omp single
#endif
            {
              bp_shared.build(*this, ple_mean, ple_mult);
            }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int si = 0; si < n_slices; ++si) {
              int s_off = si * max_slice;
              int Bs = std::min(max_slice, B - s_off);
              compute_slice_grads(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm, ple_mean, ple_mult,
                                  bp_shared, y_work, base_work, &perm[st + s_off], Bs, inv_b, task, huber_delta,
                                  b_salt, in_thresh_u24, inv_keep_in, hid_thresh_u24, inv_keep_hid,
                                  sw_local, slice_grads[si], sample_weight, eff_label_smooth);
            }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int ti = 0; ti < n_slots; ++ti) {
              Eigen::MatrixXf& g0 = *slots[ti].s_grad[0];
              for (int si = 1; si < n_slices; ++si) {
                g0.noalias() += *slots[ti].s_grad[si];
              }
              slots[ti].norm2 = g0.squaredNorm();
            }
#ifdef _OPENMP
#pragma omp single
#endif
            {
              double tot_n2 = 0.0;
              for (int ti = 0; ti < n_slots; ++ti) tot_n2 += slots[ti].norm2;
              double tot_n = std::sqrt(tot_n2);
              shared_clip_sc = (tot_n > 2.0 && std::isfinite(tot_n)) ? static_cast<float>(2.0 / tot_n) : 1.0f;
              int g_s = base_step + b_idx + 1;
              int a_s = base_adam + b_idx + 1;
              shared_cur_lr = cfg.lr * compute_lr_mult(ep, g_s);
              shared_b1c = 1.0 - std::pow(beta1, a_s);
              shared_b2c = 1.0 - std::pow(beta2, g_s);
              shared_ema_decay = use_film ? kEmaDecay
                                          : std::min(kDirEmaMax, static_cast<float>(g_s) /
                                                                     static_cast<float>(g_s + 10));
            }
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int ti = 0; ti < n_slots; ++ti) {
              ParamSlot& sl = slots[ti];
              const int sz = static_cast<int>(sl.param->val.size());
              trunk_detail::adamw_ema_fused_update(
                  sl.param->val.data(), sl.param->m.data(), sl.param->v.data(),
                  sl.ema.data(), sl.s_grad[0]->data(), sz, shared_clip_sc,
                  shared_cur_lr * sl.lr_mult, beta1, beta2, eps, shared_b1c, shared_b2c,
                  eff_wd * sl.wd_mult, shared_ema_decay,
                  sl.clamp_range, sl.clamp_lo, sl.clamp_hi);
            }
          }
        }
        global_step += n_batches;
        adam_step += n_batches;
      }

      // Strictly held-out damped fold evaluation on active metric (EMA-only biennial on small_val to curb winner's-curse OOB optimism)
      const bool small_val = (n_va < 200);
      double val_loss = best_val_loss, ep_alpha = 1.0;
      bool improved = false;
      bool checked_val = false;
      if (!small_val) {
        eval_rows(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm, ple_mean, ple_mult,
                  va_rows, va_delta, nullptr, nullptr, nullptr, nullptr);
        eval_damped_va(va_delta, val_loss, ep_alpha);
        checked_val = true;
        double eps_eval = std::max(1e-12, 1e-6 * std::abs(best_val_loss));
        if (std::isfinite(val_loss) && (val_loss < best_val_loss - eps_eval)) {
          if (!use_film && best_epoch > 0 && (ep + 1 - best_epoch >= 2)) {
            second_snap = best_snap;
            second_epoch_cpu = best_epoch;
            second_val_loss_cpu = best_val_loss;
          }
          best_val_loss = val_loss;
          best_epoch = ep + 1;
          best_snap.capture(*this);
          best_va_delta = va_delta;
          improved = true;
        } else if (!use_film && std::isfinite(val_loss) && best_epoch > 0 &&
                   (ep + 1 - best_epoch >= 2) &&
                   val_loss < second_val_loss_cpu - std::max(1e-5, 1e-4 * std::abs(best_val_loss))) {
          second_snap.capture(*this);
          second_epoch_cpu = ep + 1;
          second_val_loss_cpu = val_loss;
        }
      }
      const bool try_ema = small_val
                               ? ((ep >= 3 && (ep % 2 == 1)) ||
                                  (use_film && ep == cycle1_epochs - 1) ||
                                  (dir_two_cyc && ep == dir_c1_epochs - 1) ||
                                  (ep == cfg.max_epochs - 1))
                               : (!use_film
                                      ? ((ep >= 4 && (ep % 2 == 1)) ||
                                         (dir_two_cyc && ep == dir_c1_epochs - 1) ||
                                         (ep == cfg.max_epochs - 1))
                                      : ((ep >= 2) &&
                                         (n_va < 30000 || (ep % 2 == 1) ||
                                          (ep == cycle1_epochs - 1) || (ep == cfg.max_epochs - 1))));
      if (try_ema) {
        live_snap.capture(*this);
        apply_ema_to_model();
        eval_rows(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm, ple_mean, ple_mult,
                  va_rows, va_delta, nullptr, nullptr, nullptr, nullptr);
        double vl_ema = 0.0, al_ema = 1.0;
        eval_damped_va(va_delta, vl_ema, al_ema);
        checked_val = true;
        if (small_val) {
          val_loss = vl_ema;
          ep_alpha = al_ema;
        }
        double eps_ema = std::max(1e-12, 1e-6 * std::abs(best_val_loss));
        if (std::isfinite(vl_ema) && (vl_ema < best_val_loss - eps_ema)) {
          if (!use_film && best_epoch > 0 && (ep + 1 - best_epoch >= 2)) {
            second_snap = best_snap;
            second_epoch_cpu = best_epoch;
            second_val_loss_cpu = best_val_loss;
          }
          best_val_loss = vl_ema;
          best_epoch = ep + 1;
          best_snap.capture(*this);
          best_va_delta = va_delta;
          val_loss = vl_ema;
          ep_alpha = al_ema;
          improved = true;
        } else if (!use_film && std::isfinite(vl_ema) && best_epoch > 0 &&
                   (ep + 1 - best_epoch >= 2) &&
                   vl_ema < second_val_loss_cpu - std::max(1e-5, 1e-4 * std::abs(best_val_loss))) {
          second_snap.capture(*this);
          second_epoch_cpu = ep + 1;
          second_val_loss_cpu = vl_ema;
        }
        live_snap.restore(*this);
      }

      if (!use_film) {
        if (checked_val) {
          int min_es = (dir_two_cyc && ep >= dir_c1_epochs) ? (dir_c1_epochs + dir_c2_epochs / 2) : dir_min_es_epoch;
          if (improved) no_imp_dir = 0;
          else if (ep >= min_es) no_imp_dir += (small_val ? 2 : 1);
        }
      } else if (ep >= cycle1_epochs && checked_val) {
        if (improved) no_imp_c2 = 0;
        else no_imp_c2 += (small_val ? 2 : 1);
      }

      if (cfg.verbose >= 3 && checked_val &&
          (ep == 0 || (ep + 1) % 8 == 0 || (use_film && ep + 1 == cycle1_epochs) || ep + 1 == cfg.max_epochs || improved)) {
        double v_disp = (task == TaskType::Regression) ? (std::sqrt(std::max(0.0, 2.0 * val_loss)) * y_scale) : val_loss;
        double b_disp = (task == TaskType::Regression) ? (std::sqrt(std::max(0.0, 2.0 * best_val_loss)) * y_scale) : best_val_loss;
        char lbuf[256];
        std::snprintf(lbuf, sizeof(lbuf),
                      "      [%s Fold %d] Epoch %2d/%d (a=%.2f) | Val %s: %.6f (best: %.6f%s)\n",
                      cfg.log_label ? cfg.log_label : "ResidualMLP",
                      fold_idx + 1, ep + 1, cfg.max_epochs, ep_alpha, metric_lbl,
                      v_disp, b_disp, improved ? "*" : "");
        epoch_logs.emplace_back(lbuf);
      }

      if (!use_film) {
        if (dir_two_cyc && ep == dir_c1_epochs - 1) {
          bool run_c2 = cfg.allow_cycle2 && (dir_c2_epochs >= 6) && (best_epoch >= std::max(3, dir_c1_epochs / 4));
          if (run_c2 && cfg.ref_s2_loss > 1e-12 && std::isfinite(best_val_loss)) {
            double ratio = best_val_loss / cfg.ref_s2_loss;
            double tol = (task == TaskType::Regression) ? 1.10 : 1.045;
            if (ratio > tol) run_c2 = false;
          }
          if (!run_c2) {
            break;
          }
          c1_snap = best_snap;
          c1_best_epoch = best_epoch;
          no_imp_dir = 0;
          adam_step = 0;
          best_snap.restore(*this);
          for (int ti = 0; ti < n_slots; ++ti) slots[ti].ema = slots[ti].param->val;
          reset_first_moments();
          if (cfg.verbose >= 2) {
            double b_disp = (task == TaskType::Regression)
                                ? (std::sqrt(std::max(0.0, 2.0 * best_val_loss)) * y_scale)
                                : best_val_loss;
#ifdef _OPENMP
#pragma omp critical(tw_log)
#endif
            math::log_line(cfg.log_fn,
                           "      [%s Fold %d] Cycle 1 done (best_ep=%d, Val=%.6f) -> starting Cycle 2 polish (%d ep)\n",
                           cfg.log_label ? cfg.log_label : "DirectTabM",
                           fold_idx + 1, best_epoch, b_disp, dir_c2_epochs);
          }
        } else {
          int pat_eff = (dir_two_cyc && ep >= dir_c1_epochs) ? std::max(5, (cfg.patience * 2) / 3) : std::max(4, cfg.patience);
          if (no_imp_dir >= pat_eff) break;
        }
      } else {
        if (ep < cycle1_epochs - 1 && ep >= 3 && best_epoch == 0 && checked_val &&
            (!std::isfinite(val_loss) || val_loss > base_val_loss * 1.05)) {
          break;
        }
        if (ep == cycle1_epochs - 1) {
          if (best_epoch > 0) {
            c1_snap = best_snap;
            c1_best_epoch = best_epoch;
            best_snap.restore(*this);
            reset_first_moments();
            adam_step = 0;
          } else {
            double raw_val_loss = use_ts ? eval_raw_val(base_va + ep_alpha * va_delta) : val_loss;
            if (!std::isfinite(raw_val_loss) || raw_val_loss > raw_base_val_loss * 1.015) break;
            reset_first_moments();
            adam_step = 0;
          }
          no_imp_c2 = 0;
        } else if (ep >= cycle1_epochs && no_imp_c2 >= std::max(2, cfg.patience)) {
          break;
        }
      }
    }

    // Weight-Space Snapshot Averaging: SWA-2 across C1/C2 (or top-2 soup fallback for DirectTabM)
    if (!use_film && dir_two_cyc && best_epoch > dir_c1_epochs && c1_best_epoch > 0) {
      Snapshot c2_snap = best_snap;
      const float swa_lambdas[2] = {0.5f, 0.7f};
      for (float lam_b : swa_lambdas) {
        Snapshot::blend_from(c1_snap, c2_snap, lam_b, *this);
        eval_rows(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm, ple_mean, ple_mult,
                  va_rows, va_delta, nullptr, nullptr, nullptr, nullptr);
        double vl = 0.0, lam_a = 1.0;
        eval_damped_va(va_delta, vl, lam_a);
        double eps_eval = std::max(1e-12, 1e-6 * std::abs(best_val_loss));
        if (std::isfinite(vl) && (vl < best_val_loss - eps_eval)) {
          best_val_loss = vl;
          best_snap.capture(*this);
          best_va_delta = va_delta;
        }
      }
    } else if (!use_film && second_epoch_cpu > 0) {
      Snapshot top1_snap = best_snap;
      const float soup_lambdas[2] = {0.5f, 0.35f};
      for (float lam_b : soup_lambdas) {
        Snapshot::blend_from(top1_snap, second_snap, lam_b, *this);
        eval_rows(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm, ple_mean, ple_mult,
                  va_rows, va_delta, nullptr, nullptr, nullptr, nullptr);
        double vl = 0.0, lam_a = 1.0;
        eval_damped_va(va_delta, vl, lam_a);
        double eps_eval = std::max(1e-4, 5e-4 * std::abs(best_val_loss));
        if (std::isfinite(vl) && (vl < best_val_loss - eps_eval)) {
          best_val_loss = vl;
          best_snap.capture(*this);
          best_va_delta = va_delta;
        }
      }
    } else if (use_film && (n_va >= 200) && best_epoch > cycle1_epochs && c1_best_epoch > 0) {
      Snapshot c2_snap = best_snap;
      const float swa_lambdas[2] = {0.5f, 0.7f};
      for (float lam_b : swa_lambdas) {
        Snapshot::blend_from(c1_snap, c2_snap, lam_b, *this);
        eval_rows(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm, ple_mean, ple_mult,
                  va_rows, va_delta, nullptr, nullptr, nullptr, nullptr);
        double vl = 0.0, lam_a = 1.0;
        eval_damped_va(va_delta, vl, lam_a);
        double eps_eval = std::max(1e-12, 1e-6 * std::abs(best_val_loss));
        if (std::isfinite(vl) && (vl < best_val_loss - eps_eval)) {
          best_val_loss = vl;
          best_snap.capture(*this);
          best_va_delta = va_delta;
        }
      }
    }

    best_snap.restore(*this);
    fold_best_val_loss = best_val_loss;
    } // end !use_metal_ok

    // Post-fit calibration & unified paired-t fold acceptance
    if (best_epoch > 0) {
      va_delta = best_va_delta;
      double eff_va_n = sw_va_ptr ? std::max(1.0, sum_sw_va) : static_cast<double>(n_va);
      double chosen_alpha = 0.0;
      if (!use_film) {
        double cand_a = 1.0;
        if (task == TaskType::Regression) {
          double ss_d = 0.0, dot_rd = 0.0, ss_res = 0.0;
          for (int i = 0; i < n_va; ++i) {
            double wi = sw_va_ptr ? sw_va_ptr[i] : 1.0;
            double r_i = y_va[i] - base_va(i, 0);
            double d_i = va_delta(i, 0);
            double res_i = r_i - d_i;
            ss_d += wi * d_i * d_i;
            dot_rd += wi * r_i * d_i;
            ss_res += wi * res_i * res_i;
          }
          double reg_1 = 4.0 * std::max(1e-8, ss_res / std::max(10.0, eff_va_n));
          double a_cal = (ss_d > 1e-12) ? std::clamp((dot_rd + reg_1) / (ss_d + reg_1), 0.75, 1.15) : 1.0;
          double l1 = eval_val(base_va + va_delta);
          double lcal = eval_val(base_va + a_cal * va_delta);
          if (std::isfinite(lcal) && lcal < l1 - 1e-9) cand_a = a_cal;
        }
        va_eta.noalias() = base_va + cand_a * va_delta;
        double beta_ref = 1.0, beta_cand = 1.0;
        if (use_ts) {
          math::compute_ts_refinement(task, n_va, out_dim, base_va.data(), y_va.data(), 1.0, &beta_ref, nullptr, nullptr, nullptr, sw_va_ptr);
          math::compute_ts_refinement(task, n_va, out_dim, va_eta.data(), y_va.data(), 1.0, &beta_cand, nullptr, nullptr, nullptr, sw_va_ptr);
        }
        math::PairedOOFResult pr = math::eval_paired_oof_improvement(
            task, n_va, out_dim, base_va.data(), va_eta.data(), y_va.data(), beta_ref, beta_cand, sw_va_ptr);
        if (std::isfinite(pr.cand_loss) && pr.mean_d > 0.0 && pr.t_stat > 0.75) {
          chosen_alpha = cand_a;
        }
      } else {
        const bool tiny_va_res = (n_va < 200);
        const double cls_reg_a = (tiny_va_res ? 3.0 : 1.5) / std::max(10.0, eff_va_n);
        double a_opt = 0.0;
        if (task == TaskType::Regression) {
          double ss_d = 0.0, dot_rd = 0.0, ss_r = 0.0;
          for (int i = 0; i < n_va; ++i) {
            double wi = sw_va_ptr ? sw_va_ptr[i] : 1.0;
            double r_i = y_va[i] - base_va(i, 0);
            double d_i = va_delta(i, 0);
            ss_r += wi * r_i * r_i;
            ss_d += wi * d_i * d_i;
            dot_rd += wi * r_i * d_i;
          }
          double reg_a = (tiny_va_res ? 4.0 : 2.0) * std::max(1e-8, ss_r / std::max(10.0, eff_va_n));
          a_opt = (ss_d > 1e-12) ? std::clamp(dot_rd / (ss_d + reg_a), 0.0, 1.0) : 0.0;
        } else if (task == TaskType::Binary) {
          double reg_a = cls_reg_a;
          double a_cur = 0.5;
          for (int it = 0; it < 6; ++it) {
            double g_a = reg_a * a_cur, h_a = reg_a + 1e-6;
            for (int i = 0; i < n_va; ++i) {
              double wi = sw_va_ptr ? sw_va_ptr[i] : 1.0;
              double d = va_delta(i, 0);
              double e = std::clamp(base_va(i, 0) + a_cur * d, -30.0, 30.0);
              double p = 1.0 / (1.0 + std::exp(-e));
              g_a += wi * (p - y_va[i]) * d / eff_va_n;
              h_a += wi * p * (1.0 - p) * d * d / eff_va_n;
            }
            double st_a = std::clamp(g_a / h_a, -0.5, 0.5);
            a_cur = std::clamp(a_cur - st_a, 0.0, 1.0);
            if (std::abs(st_a) < 1e-4) break;
          }
          a_opt = a_cur;
        } else {
          double reg_a = cls_reg_a;
          double a_cur = 0.5;
          std::vector<double> rp(out_dim);
          for (int it = 0; it < 6; ++it) {
            double g_a = reg_a * a_cur, h_a = reg_a + 1e-6;
            for (int i = 0; i < n_va; ++i) {
              double wi = sw_va_ptr ? sw_va_ptr[i] : 1.0;
              int cls = std::clamp(static_cast<int>(std::llround(y_va[i])), 0, out_dim - 1);
              double max_e = -std::numeric_limits<double>::infinity();
              for (int oc = 0; oc < out_dim; ++oc) {
                double ev = base_va(i, oc) + a_cur * va_delta(i, oc);
                rp[oc] = ev;
                if (ev > max_e) max_e = ev;
              }
              double se = 0.0;
              for (int oc = 0; oc < out_dim; ++oc) {
                rp[oc] = std::exp(std::clamp(rp[oc] - max_e, -60.0, 0.0));
                se += rp[oc];
              }
              double inv_se = (se > 0.0) ? (1.0 / se) : (1.0 / out_dim);
              double mean_d = 0.0;
              for (int oc = 0; oc < out_dim; ++oc) {
                rp[oc] *= inv_se;
                double d = va_delta(i, oc);
                g_a += wi * (rp[oc] - ((oc == cls) ? 1.0 : 0.0)) * d / eff_va_n;
                mean_d += rp[oc] * d;
              }
              double q_var = 0.0;
              for (int oc = 0; oc < out_dim; ++oc) {
                double dd = va_delta(i, oc) - mean_d;
                q_var += rp[oc] * dd * dd;
              }
              h_a += wi * q_var / eff_va_n;
            }
            double st_a = std::clamp(g_a / h_a, -0.5, 0.5);
            a_cur = std::clamp(a_cur - st_a, 0.0, 1.0);
            if (std::abs(st_a) < 1e-4) break;
          }
          a_opt = a_cur;
        }

        if (a_opt > 0.02) {
          double cand_a = std::clamp(a_opt * (tiny_va_res ? 0.80 : 0.90), 0.0, 1.0);
          va_eta.noalias() = base_va + cand_a * va_delta;
          double beta_ref = 1.0, beta_cand = 1.0;
          if (use_ts) {
            math::compute_ts_refinement(task, n_va, out_dim, base_va.data(), y_va.data(), 1.0, &beta_ref, nullptr, nullptr, nullptr, sw_va_ptr);
            math::compute_ts_refinement(task, n_va, out_dim, va_eta.data(), y_va.data(), 1.0, &beta_cand, nullptr, nullptr, nullptr, sw_va_ptr);
          }
          math::PairedOOFResult pr = math::eval_paired_oof_improvement(
              task, n_va, out_dim, base_va.data(), va_eta.data(), y_va.data(), beta_ref, beta_cand, sw_va_ptr);
          const double t_req = 0.75 + 0.35 / (1.0 + static_cast<double>(std::max(1, n_va)) / 200.0);
          if (std::isfinite(pr.cand_loss) && pr.mean_d > 0.0 && pr.t_stat > t_req) {
            chosen_alpha = cand_a;
          }
        }
      }

      if (chosen_alpha > 0.0) {
        best_alpha = chosen_alpha;
        fold_best_val_loss = eval_val(base_va + chosen_alpha * va_delta);
        active = true;
        float af = static_cast<float>(chosen_alpha);
        for (int k = 0; k < K; ++k) W_out[k].val *= af;
        b_out.val *= af;
        // RealTabM-v2: persist per-fold optimal BMA temperature scaling & enable exact probability-space BMA
        if (!use_film && task != TaskType::Regression && !va_rows.empty()) {
          bma_prior.resize(out_dim);
          for (int oc = 0; oc < out_dim; ++oc) {
            bma_prior[oc] = static_cast<float>(base_va(0, oc));
          }
          use_bma = true;
          double best_b = 1.0;
          double best_bma_loss = std::numeric_limits<double>::infinity();
          Eigen::MatrixXd va_bma_delta(n_va, out_dim);
          Eigen::MatrixXd best_bma_delta = va_delta;
          const double beta_grid[5] = {1.00, 0.90, 1.15, 0.75, 1.35};
          const int n_bg = use_ts ? 5 : 1;
          const double b_def[1] = {1.0};
          const double* bg = use_ts ? beta_grid : b_def;
#ifdef TABWEAVE_USE_METAL
          if (use_metal_ok && mrunner && mrunner->is_valid()) {
            pack_to_metal_flat(mlay, flat_best);
            mrunner->set_theta(flat_best.data());
          }
#endif
          for (int bi = 0; bi < n_bg; ++bi) {
            double b_cand = bg[bi];
            ts_beta = b_cand;
#ifdef TABWEAVE_USE_METAL
            if (use_metal_ok && mrunner && mrunner->is_valid()) {
              mrunner->set_bma(true, b_cand, bma_prior);
              mrunner->eval_rows(va_rows.data(), n_va, false, va_bma_delta.data(), n_va);
            } else
#endif
            {
              eval_rows(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm,
                        ple_mean, ple_mult, va_rows, va_bma_delta,
                        nullptr, nullptr, nullptr, nullptr);
            }
            double bl = eval_raw_val(base_va + va_bma_delta);
            if (std::isfinite(bl) && bl < best_bma_loss - ((bi == 0) ? -1e30 : 1e-4)) {
              best_bma_loss = bl;
              best_b = b_cand;
              best_bma_delta = va_bma_delta;
            }
          }
          ts_beta = best_b;
          fold_best_val_loss = eval_val(base_va + best_bma_delta);
        }
      } else {
        best_alpha = 0.0;
        fold_best_val_loss = base_val_loss;
        active = false;
        best_epoch = 0;
        for (int k = 0; k < K; ++k) W_out[k].val.setZero();
        b_out.val.setZero();
      }
    } else {
      active = false;
      best_alpha = 0.0;
    }

#ifdef TABWEAVE_USE_METAL
    // Evaluate OOF (delta, sigma_nn, h_raw) & optional ext_val directly on Metal before releasing runner
    if (use_metal_ok && mrunner && mrunner->is_valid() && active && post_eval_req != nullptr) {
      pack_to_metal_flat(mlay, flat_best);
      mrunner->set_theta(flat_best.data());
      mrunner->set_bma(use_bma, ts_beta, bma_prior);
      if (post_eval_req->oof_rows && !post_eval_req->oof_rows->empty() &&
          post_eval_req->out_oof_delta && post_eval_req->out_oof_sigma &&
          post_eval_req->out_oof_h_raw && post_eval_req->oof_ok) {
        const int nv_oof = static_cast<int>(post_eval_req->oof_rows->size());
        post_eval_req->out_oof_delta->resize(nv_oof, out_dim);
        post_eval_req->out_oof_sigma->resize(nv_oof);
        post_eval_req->out_oof_h_raw->resize(nv_oof, H);
        mrunner->eval_rows_ext(
            post_eval_req->oof_rows->data(), nv_oof, false,
            post_eval_req->out_oof_delta->data(), nv_oof,
            post_eval_req->out_oof_sigma->data(),
            post_eval_req->out_oof_h_raw->data(), nv_oof);
        *post_eval_req->oof_ok = true;
      }
      if (post_eval_req->ext_rows && !post_eval_req->ext_rows->empty() &&
          post_eval_req->out_ext_delta && post_eval_req->ext_ok) {
        const int nv_ext = static_cast<int>(post_eval_req->ext_rows->size());
        post_eval_req->out_ext_delta->resize(nv_ext, out_dim);
        mrunner->eval_rows_ext(
            post_eval_req->ext_rows->data(), nv_ext, false,
            post_eval_req->out_ext_delta->data(), nv_ext);
        *post_eval_req->ext_ok = true;
      }
    }
#endif
  }
};

class ModulatedTrunk {
public:
  TaskType task = TaskType::Regression;
  int n_cols = 0;
  std::vector<int> raw_cols;
  int n_miss_cols = 0;
  int n_te_cols = 0;
  int out_dim = 1;
  int k_folds = 5;
  int K = 4;
  int H = 48;
  int n_layers = 2;
  int d_ctx = 1;
  int d_static = 1;
  int d_train = 0;
  int d_in = 1;
  int q_nn = 4;

  double y_mean = 0.0;
  double y_std = 1.0;

  // Input preprocessing specs
  Eigen::VectorXd eb_gate;
  DiscreteTargetEncoder disc_te;
  std::vector<SplitKnot> knots;
  Eigen::VectorXd knot_mean;
  Eigen::VectorXd knot_inv_std;

  std::vector<int> ple_cols;
  std::vector<int> ple_col_nbins;
  int ple_bins = 12;
  std::vector<float> ple_mean; // n_ple * ple_bins
  std::vector<float> ple_mult; // n_ple * ple_bins = inv_std * 0.75 * sqrt(eb_gate(j))

  std::vector<int> per_cols;
  int k_freq = 8;
  int d_proj = 2;

  std::vector<int> cat_cols;
  std::vector<int> cat_card;
  std::vector<int> cat_dims;
  std::vector<int> cat_hi_idx;
  int d_cat_emb = 0;

  std::vector<int> oh_cols;
  std::vector<int> oh_nbins;
  std::vector<uint8_t> oh_has_miss;
  std::vector<int> tabglu_a;
  std::vector<int> tabglu_b;
  Eigen::VectorXd tabglu_mean;
  Eigen::VectorXd tabglu_inv_std;
  std::vector<float> bma_prior;

  std::vector<int> qnorm_col_nbins;
  Eigen::VectorXd qnorm_mean;
  Eigen::VectorXd qnorm_inv_std;

  Eigen::VectorXd ctx_mean;
  Eigen::VectorXd ctx_inv_std;

  // Strictly isolated cross-fitted sub-trunks (one per fold)
  std::vector<SubTrunk> fold_trunks;

  // Per-fold aligned neural latent projections (H x q_nn), means (H), & OOB standardization for Step 4
  std::vector<Eigen::MatrixXd> fold_P_nn;
  std::vector<Eigen::VectorXd> fold_h_mean;
  Eigen::VectorXd psi_nn_mean;
  Eigen::VectorXd psi_nn_inv_std;

  bool active_model = false;
  bool use_film_cfg = true;

  inline float eval_qnorm_col(const EncodedGrid& grid, int j, int i) const noexcept {
    int nb = (j >= 0 && j < static_cast<int>(qnorm_col_nbins.size())) ? qnorm_col_nbins[j] : 0;
    if (nb <= 0) return grid.z_soft(i, j);
    uint8_t b = grid.bin_col(j)[i];
    if (b == kMissingBin) return 0.0f;
    double u = std::clamp((static_cast<double>(b) + static_cast<double>(grid.fracs(i, j))) /
                              static_cast<double>(nb),
                          1e-5, 1.0 - 1e-5);
    double qn = math::norm_inv_cdf(u);
    double mu = (j < qnorm_mean.size()) ? qnorm_mean(j) : 0.0;
    double inv_s = (j < qnorm_inv_std.size()) ? qnorm_inv_std(j) : 1.0;
    return math::soft_clip_f(static_cast<float>((qn - mu) * inv_s), 6.0f);
  }

  Eigen::MatrixXf build_static_inputs(const EncodedGrid& grid,
                                      bool apply_std = true, bool use_train_oof = false) const {
    int N = grid.n_rows;
    Eigen::MatrixXf X_st(N, d_static);
    if (N <= 0 || d_static <= 0) return X_st;

    const int n_raw_in = raw_cols.empty() ? n_cols : static_cast<int>(raw_cols.size());
    const int n_knots = static_cast<int>(knots.size());
    const int miss_off = n_raw_in;
    const int te_off = miss_off + n_miss_cols;
    const int knot_off = te_off + n_te_cols;
    const bool has_qnorm = (static_cast<int>(qnorm_col_nbins.size()) == n_cols);

    math::run_for_static(n_raw_in, n_raw_in >= 4 && (N >= 256 || static_cast<int64_t>(n_raw_in) * N >= 65536), [&](int u) {
      int j = raw_cols.empty() ? u : raw_cols[u];
      float g = static_cast<float>(eb_gate(j));
      float* dst = X_st.col(u).data();
      if (has_qnorm && qnorm_col_nbins[j] > 0) {
        for (int i = 0; i < N; ++i) dst[i] = eval_qnorm_col(grid, j, i) * g;
      } else {
        const float* zc = grid.z_soft.col(j).data();
        for (int i = 0; i < N; ++i) dst[i] = zc[i] * g;
      }
    });

    for (int m = 0; m < n_miss_cols; ++m) {
      const float* mc = grid.miss_ind.col(m).data();
      float* dst = X_st.col(miss_off + m).data();
      std::memcpy(dst, mc, static_cast<size_t>(N) * sizeof(float));
    }

    if (n_te_cols > 0) {
      Eigen::MatrixXf TE = disc_te.encode(grid, use_train_oof);
      for (int t = 0; t < n_te_cols && t < TE.cols(); ++t) {
        std::memcpy(X_st.col(te_off + t).data(), TE.col(t).data(), static_cast<size_t>(N) * sizeof(float));
      }
    }

    math::run_for_static(n_knots, n_knots >= 4 && N >= 256, [&](int k) {
      const SplitKnot& kn = knots[k];
      const float* zc = grid.z_soft.col(kn.col).data();
      float thr = kn.threshold_z;
      float* dst_p = X_st.col(knot_off + 2 * k).data();
      float* dst_n = X_st.col(knot_off + 2 * k + 1).data();
      for (int i = 0; i < N; ++i) {
        float diff = zc[i] - thr;
        dst_p[i] = (diff > 0.0f) ? diff : 0.0f;
        dst_n[i] = (diff < 0.0f) ? (-diff) : 0.0f;
      }
      if (apply_std && knot_mean.size() >= 2 * n_knots) {
        float mp = static_cast<float>(knot_mean(2 * k));
        float sp = static_cast<float>(knot_inv_std(2 * k));
        float mn = static_cast<float>(knot_mean(2 * k + 1));
        float sn = static_cast<float>(knot_inv_std(2 * k + 1));
        for (int i = 0; i < N; ++i) {
          dst_p[i] = (dst_p[i] - mp) * sp;
          dst_n[i] = (dst_n[i] - mn) * sn;
        }
      }
    });

    int c = knot_off + 2 * n_knots;
    // Low-card nominal one-hot columns (active observed bins + miss indicator only when present)
    for (size_t u = 0; u < oh_cols.size() && u < oh_nbins.size(); ++u) {
      int j = oh_cols[u];
      int nb = std::max(2, oh_nbins[u]);
      bool has_m = (u < oh_has_miss.size()) && (oh_has_miss[u] != 0);
      float g = (j >= 0 && j < eb_gate.size()) ? static_cast<float>(eb_gate(j)) : 1.0f;
      const uint8_t* bcol = (j >= 0 && j < grid.n_cols) ? grid.bin_col(j) : nullptr;
      for (int bi = 0; bi < nb && c + bi < d_static; ++bi) {
        float* dst = X_st.col(c + bi).data();
        if (!bcol) {
          std::fill(dst, dst + N, 0.0f);
        } else {
          for (int i = 0; i < N; ++i) dst[i] = (bcol[i] == static_cast<uint8_t>(bi)) ? g : 0.0f;
        }
      }
      c += nb;
      if (has_m && c < d_static) {
        float* dst = X_st.col(c).data();
        if (!bcol) {
          std::fill(dst, dst + N, g);
        } else {
          for (int i = 0; i < N; ++i) dst[i] = (bcol[i] == kMissingBin || static_cast<int>(bcol[i]) >= nb) ? g : 0.0f;
        }
        ++c;
      }
    }
    // TabGLU: hybrid bilinear + SwiGLU gated pairwise continuous interaction features
    const int n_glu_pairs = static_cast<int>(std::min(tabglu_a.size(), tabglu_b.size()));
    const bool has_glu_std = apply_std && (tabglu_mean.size() >= 2 * n_glu_pairs) &&
                             (tabglu_inv_std.size() >= 2 * n_glu_pairs);
    for (int p = 0; p < n_glu_pairs && c + 1 < d_static; ++p) {
      const int ja = tabglu_a[p];
      const int jb = tabglu_b[p];
      float* dst0 = X_st.col(c).data();
      float* dst1 = X_st.col(c + 1).data();
      const float m0 = has_glu_std ? static_cast<float>(tabglu_mean(2 * p)) : 0.0f;
      const float s0 = has_glu_std ? static_cast<float>(tabglu_inv_std(2 * p)) : 1.0f;
      const float m1 = has_glu_std ? static_cast<float>(tabglu_mean(2 * p + 1)) : 0.0f;
      const float s1 = has_glu_std ? static_cast<float>(tabglu_inv_std(2 * p + 1)) : 1.0f;
      const bool qa = has_qnorm && ja >= 0 && ja < n_cols && qnorm_col_nbins[ja] > 0;
      const bool qb = has_qnorm && jb >= 0 && jb < n_cols && qnorm_col_nbins[jb] > 0;
      const float* zca = (ja >= 0 && ja < grid.n_cols) ? grid.z_soft.col(ja).data() : nullptr;
      const float* zcb = (jb >= 0 && jb < grid.n_cols) ? grid.z_soft.col(jb).data() : nullptr;
      for (int i = 0; i < N; ++i) {
        const float za = qa ? eval_qnorm_col(grid, ja, i) : (zca ? zca[i] : 0.0f);
        const float zb = qb ? eval_qnorm_col(grid, jb, i) : (zcb ? zcb[i] : 0.0f);
        const float v0 = math::soft_clip_f(za * zb, 9.0f);
        const float sga = 1.0f / (1.0f + std::exp(-std::clamp(za, -20.0f, 20.0f)));
        const float v1 = math::soft_clip_f((za * sga) * zb, 9.0f);
        dst0[i] = has_glu_std ? ((v0 - m0) * s0) : v0;
        dst1[i] = has_glu_std ? ((v1 - m1) * s1) : v1;
      }
      c += 2;
    }
    while (c < d_static) X_st.col(c++).setZero();
    return X_st;
  }

  RowMatU16 build_cat_bins(const EncodedGrid& grid) const {
    const int N = grid.n_rows;
    const int n_cat = static_cast<int>(cat_cols.size());
    RowMatU16 out(N, n_cat);
    if (N <= 0 || n_cat <= 0) return out;
    for (int i = 0; i < N; ++i) {
      uint16_t* dst = out.row(i).data();
      for (int c = 0; c < n_cat; ++c) {
        int j = cat_cols[c];
        int max_valid = std::max(1, cat_card[c] - 1);
        int hidx = (c < static_cast<int>(cat_hi_idx.size())) ? cat_hi_idx[c] : -1;
        if (hidx >= 0 && hidx < grid.n_hi_card_cols) {
          int16_t hv = grid.hi_card_col(hidx)[i];
          dst[c] = (hv >= 0 && static_cast<int>(hv) < max_valid)
                       ? static_cast<uint16_t>(hv)
                       : static_cast<uint16_t>(max_valid);
        } else {
          uint8_t b = (j >= 0 && j < grid.n_cols) ? grid.bin_col(j)[i] : kMissingBin;
          dst[c] = (b == kMissingBin || static_cast<int>(b) >= max_valid)
                       ? static_cast<uint16_t>(max_valid)
                       : static_cast<uint16_t>(b);
        }
      }
    }
    return out;
  }

  void build_ple_coords(const EncodedGrid& grid, RowMatU8& ple_m_rm, RowMatXf& ple_f_rm) const {
    const int N = grid.n_rows;
    const int n_ple = static_cast<int>(ple_cols.size());
    ple_m_rm.resize(N, n_ple);
    ple_f_rm.resize(N, n_ple);
    if (N <= 0 || n_ple <= 0) return;

    const float pb_f = static_cast<float>(ple_bins);
    math::run_for_static(N, n_ple >= 2 && N >= 512, [&](int i) {
      uint8_t* m_row = ple_m_rm.row(i).data();
      float* f_row = ple_f_rm.row(i).data();
      for (int p = 0; p < n_ple; ++p) {
        int j = ple_cols[p];
        int nb = std::max(1, ple_col_nbins[p]);
        uint8_t b = grid.bin_col(j)[i];
        if (b == kMissingBin) {
          m_row[p] = kMissingBin;
          f_row[p] = 0.0f;
        } else {
          float u = std::clamp((static_cast<float>(b) + grid.fracs(i, j)) / static_cast<float>(nb), 0.0f, 1.0f);
          float s = u * pb_f;
          int ms = std::clamp(static_cast<int>(std::floor(s)), 0, ple_bins - 1);
          m_row[p] = static_cast<uint8_t>(ms);
          f_row[p] = std::clamp(s - static_cast<float>(ms), 0.0f, 1.0f);
        }
      }
    });
  }

  Eigen::MatrixXf build_context(const Eigen::MatrixXd& u_pool,
                                const Eigen::MatrixXd& tree_delta_eta,
                                const Eigen::VectorXd& tree_std,
                                bool apply_std = true) const {
    int N = static_cast<int>(tree_delta_eta.rows());
    Eigen::MatrixXf C(N, d_ctx);
    int col = 0;
    int u_cols = static_cast<int>(u_pool.cols());
    for (int m = 0; m < u_cols && col < d_ctx; ++m) {
      for (int i = 0; i < N; ++i) C(i, col) = static_cast<float>(u_pool(i, m));
      col++;
    }
    for (int oc = 0; oc < out_dim && col < d_ctx; ++oc) {
      double scale = (task == TaskType::Regression && y_std > 1e-8) ? (1.0 / y_std) : 1.0;
      for (int i = 0; i < N; ++i) C(i, col) = static_cast<float>(tree_delta_eta(i, oc) * scale);
      col++;
    }
    if (col < d_ctx) {
      for (int i = 0; i < N; ++i) C(i, col) = static_cast<float>(tree_std(i));
      col++;
    }
    while (col < d_ctx) C.col(col++).setZero();

    if (apply_std && ctx_mean.size() == d_ctx && ctx_inv_std.size() == d_ctx) {
      for (int j = 0; j < d_ctx; ++j) {
        float mu = static_cast<float>(ctx_mean(j));
        float inv_s = static_cast<float>(ctx_inv_std(j));
        for (int i = 0; i < N; ++i) {
          C(i, j) = math::soft_clip_f((C(i, j) - mu) * inv_s, 6.0f);
        }
      }
    }
    return C;
  }

  struct InputBundle {
    int N = 0;
    int n_cols = 0;
    std::vector<int> raw_cols;
    int n_miss_cols = 0;
    int n_te_cols = 0;
    int n_ple = 0;
    int ple_bins = 12;
    int n_per = 0;
    int k_freq = 8;
    int d_proj = 2;
    int n_cat = 0;
    int d_cat_emb = 0;
    int d_static = 1;
    int d_train = 0;
    int d_in = 1;

    Eigen::VectorXd eb_gate;
    DiscreteTargetEncoder disc_te;
    std::vector<SplitKnot> knots;
    Eigen::VectorXd knot_mean;
    Eigen::VectorXd knot_inv_std;
    std::vector<int> ple_cols;
    std::vector<int> ple_col_nbins;
    std::vector<int> per_cols;
    std::vector<int> cat_cols;
    std::vector<int> cat_card;
    std::vector<int> cat_dims;
    std::vector<int> cat_hi_idx;
    std::vector<int> oh_cols;
    std::vector<int> oh_nbins;
    std::vector<uint8_t> oh_has_miss;
    int n_oh_cols_tot = 0;
    std::vector<int> tabglu_a;
    std::vector<int> tabglu_b;
    Eigen::VectorXd tabglu_mean;
    Eigen::VectorXd tabglu_inv_std;
    std::vector<int> qnorm_col_nbins;
    Eigen::VectorXd qnorm_mean;
    Eigen::VectorXd qnorm_inv_std;
    std::vector<float> ple_mean;
    std::vector<float> ple_mult;

    RowMatXf X_st_rm;
    RowMatU8 ple_m_rm;
    RowMatXf ple_f_rm;
    RowMatXf X_per_rm;
    RowMatU16 cat_b_rm;

    static InputBundle build(const DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                             const SpectralAnchor& anchor, const TrunkConfig& cfg,
                             bool is_direct = false) {
      InputBundle b;
      const int N = grid.n_rows;
      b.N = N;
      b.n_cols = grid.n_cols;
      b.n_miss_cols = grid.n_miss_cols;
      if (N < 10 || b.n_cols <= 0) return b;

      int k_folds = std::clamp(cfg.k_folds, 2, std::max(2, std::min(10, N / 8)));
      b.eb_gate = anchor.eb_gate;
      if (b.eb_gate.size() != b.n_cols) b.eb_gate = Eigen::VectorXd::Ones(b.n_cols);
      if (is_direct) {
        double gate_floor = (N < 1000) ? 0.45 : ((N >= 10 * b.n_cols) ? 1.0 : 0.55);
        for (int j = 0; j < b.n_cols; ++j) b.eb_gate(j) = std::max(gate_floor, b.eb_gate(j));
      } else {
        for (int j = 0; j < b.n_cols; ++j) b.eb_gate(j) = std::max(0.30, b.eb_gate(j));
      }

      b.disc_te = anchor.disc_te;
      b.n_te_cols = b.disc_te.n_te_cols;

      auto is_nom_cat = [&](int j) -> bool {
        return j >= 0 && j < static_cast<int>(feature_grid.cols.size()) &&
               feature_grid.cols[j].is_categorical && feature_grid.cols[j].n_unique >= 3;
      };

      std::vector<double> comb_imp(b.n_cols, 0.0);
      {
        double s_sum = 0.0, t_sum = 0.0;
        for (int j = 0; j < b.n_cols; ++j) {
          if (j < static_cast<int>(anchor.feat_scores.size()) && anchor.feat_scores[j] > 0.0) s_sum += anchor.feat_scores[j];
          if (j < static_cast<int>(feature_grid.feat_gain_totals.size()) && feature_grid.feat_gain_totals[j] > 0.0) {
            t_sum += feature_grid.feat_gain_totals[j];
          }
        }
        for (int j = 0; j < b.n_cols; ++j) {
          double si = (s_sum > 1e-18 && j < static_cast<int>(anchor.feat_scores.size()))
                          ? (std::max(0.0, anchor.feat_scores[j]) / s_sum)
                          : (1.0 / static_cast<double>(b.n_cols));
          double ti = (t_sum > 1e-18 && j < static_cast<int>(feature_grid.feat_gain_totals.size()))
                          ? (std::max(0.0, feature_grid.feat_gain_totals[j]) / t_sum)
                          : si;
          comb_imp[j] = 0.40 * si + 0.60 * ti;
        }
      }

      std::vector<int> order(b.n_cols);
      std::iota(order.begin(), order.end(), 0);
      std::sort(order.begin(), order.end(), [&](int a, int c) {
        if (comb_imp[a] != comb_imp[c]) return comb_imp[a] > comb_imp[c];
        return a < c;
      });

      if (b.n_cols > 1024) {
        int k_raw = std::min(b.n_cols, std::clamp(std::max(256, 2 * N), 256, 1024));
        b.raw_cols.assign(order.begin(), order.begin() + k_raw);
        std::sort(b.raw_cols.begin(), b.raw_cols.end());
        b.n_miss_cols = std::min(b.n_miss_cols, 256);
      }

      // Low-card nominal categoricals (2 <= n_unique <= 8) -> one-hot; remaining / high-card -> uint16 embeddings
      int oh_cap_cols = 0;
      const int max_cat_emb_tot = std::max(384, 3 * b.n_cols);
      for (int u = 0; u < b.n_cols; ++u) {
        int j = order[u];
        if (j < 0 || j >= static_cast<int>(feature_grid.cols.size())) continue;
        const ColumnSummary& cs = feature_grid.cols[j];
        if (!cs.is_categorical && !cs.is_hi_card_int) continue;
        if (cs.is_categorical && cs.n_unique >= 2 && cs.n_unique <= 8 && cs.n_bins >= 2 && cs.n_bins <= 8 &&
            oh_cap_cols + cs.n_bins + 1 <= 256) {
          const uint8_t* bcol = grid.bin_col(j);
          bool has_m = false;
          for (int i = 0; i < N; ++i) {
            if (bcol[i] == kMissingBin || static_cast<int>(bcol[i]) >= cs.n_bins) { has_m = true; break; }
          }
          b.oh_cols.push_back(j);
          b.oh_nbins.push_back(cs.n_bins);
          b.oh_has_miss.push_back(has_m ? 1u : 0u);
          int add_c = cs.n_bins + (has_m ? 1 : 0);
          b.n_oh_cols_tot += add_c;
          oh_cap_cols += add_c;
        } else if (cs.is_hi_card_int && cs.hi_card_idx >= 0 && cs.hi_card_idx < grid.n_hi_card_cols &&
                   b.d_cat_emb < max_cat_emb_tot) {
          int raw_card = std::max(2, static_cast<int>(cs.hi_card_keys.size()));
          int card_eff = std::min(raw_card, 29999) + 1;
          int dm = std::clamp(static_cast<int>(std::llround(1.6 * std::sqrt(static_cast<double>(card_eff)))), 4, 24);
          dm = std::min(dm, std::max(2, max_cat_emb_tot - b.d_cat_emb));
          b.cat_cols.push_back(j);
          b.cat_card.push_back(card_eff);
          b.cat_dims.push_back(dm);
          b.cat_hi_idx.push_back(cs.hi_card_idx);
          b.d_cat_emb += dm;
        } else if (is_nom_cat(j) && cs.n_bins <= 254 && b.d_cat_emb < max_cat_emb_tot) {
          int nb = std::max(2, cs.n_bins);
          int card_eff = nb + 1;
          int dm = (nb <= 32)
                       ? std::clamp((nb + 1) / 2, 2, 8)
                       : std::clamp(static_cast<int>(std::llround(1.6 * std::sqrt(static_cast<double>(card_eff)))), 4, 24);
          dm = std::min(dm, std::max(2, max_cat_emb_tot - b.d_cat_emb));
          b.cat_cols.push_back(j);
          b.cat_card.push_back(card_eff);
          b.cat_dims.push_back(dm);
          b.cat_hi_idx.push_back(-1);
          b.d_cat_emb += dm;
        }
      }
      b.n_cat = static_cast<int>(b.cat_cols.size());

      int n_tr_est = N - N / k_folds;
      int embed_cap = is_direct ? std::max(48, n_tr_est / 2) : std::max(16, n_tr_est / 6);
      int knot_cap = std::max(0, std::min({cfg.max_tree_knots, std::max(4, N / 30), embed_cap / 4}));
      if (knot_cap > 0) {
        auto raw_knots = feature_grid.top_knots(knot_cap + 8);
        for (const auto& kn : raw_knots) {
          if (!is_nom_cat(kn.col)) {
            b.knots.push_back(kn);
            if (static_cast<int>(b.knots.size()) >= knot_cap) break;
          }
        }
      }
      int rem_cap = std::max(0, embed_cap - 2 * static_cast<int>(b.knots.size()));

      b.ple_bins = (N >= 400) ? std::max(4, cfg.ple_bins)
                              : std::min(cfg.ple_bins, std::max(4, N / 35));
      int ple_cap_cols = rem_cap / std::max(1, SubTrunk::kPleEmb);
      int max_ple = std::max(0, std::min({b.n_cols, cfg.max_ple_cols, ple_cap_cols,
                                          (N >= 1000) ? cfg.max_ple_cols : std::max(2, N / 40)}));
      for (int u = 0; u < b.n_cols && static_cast<int>(b.ple_cols.size()) < max_ple; ++u) {
        int j = order[u];
        if (j < static_cast<int>(feature_grid.cols.size()) &&
            !feature_grid.cols[j].is_constant &&
            !is_nom_cat(j) &&
            feature_grid.cols[j].n_bins > 2) {
          b.ple_cols.push_back(j);
          b.ple_col_nbins.push_back(feature_grid.cols[j].n_bins);
        }
      }
      b.n_ple = static_cast<int>(b.ple_cols.size());
      int rem_per_cap = std::max(0, rem_cap - b.n_ple * SubTrunk::kPleEmb);
      b.k_freq = std::max(1, cfg.periodic_k_freq);
      b.d_proj = std::max(1, cfg.periodic_d_proj);
      int per_lim = std::max(0, std::min({b.n_cols, 192, std::max(0, cfg.max_periodic_cols),
                                          rem_per_cap / b.d_proj, std::max(2, N / 25)}));
      for (int u = 0; u < b.n_cols && static_cast<int>(b.per_cols.size()) < per_lim; ++u) {
        int j = order[u];
        if (j < static_cast<int>(feature_grid.cols.size()) &&
            !feature_grid.cols[j].is_constant &&
            !feature_grid.cols[j].is_categorical &&
            !is_nom_cat(j) &&
            feature_grid.cols[j].n_bins > 2) {
          b.per_cols.push_back(j);
        }
      }
      b.n_per = static_cast<int>(b.per_cols.size());

      b.qnorm_col_nbins.assign(b.n_cols, 0);
      b.qnorm_mean = Eigen::VectorXd::Zero(b.n_cols);
      b.qnorm_inv_std = Eigen::VectorXd::Ones(b.n_cols);
      if (cfg.use_qnorm) {
        for (int j = 0; j < b.n_cols && j < static_cast<int>(feature_grid.cols.size()); ++j) {
          const ColumnSummary& cs = feature_grid.cols[j];
          if (!cs.is_constant && !cs.is_categorical && !cs.is_discrete && cs.n_bins >= 8) {
            b.qnorm_col_nbins[j] = cs.n_bins;
          }
        }
        ModulatedTrunk qspec;
        qspec.n_cols = b.n_cols;
        qspec.qnorm_col_nbins = b.qnorm_col_nbins;
        qspec.qnorm_mean = b.qnorm_mean;
        qspec.qnorm_inv_std = b.qnorm_inv_std;
        const int n_scan_q = std::min(N, 32768);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (b.n_cols >= 2 && n_scan_q >= 256)
#endif
        for (int j = 0; j < b.n_cols; ++j) {
          if (b.qnorm_col_nbins[j] <= 0) continue;
          const int nb = b.qnorm_col_nbins[j];
          const uint8_t* bcol = grid.bin_col(j);
          const float* fcol = grid.fracs.col(j).data();
          std::vector<double> qv(n_scan_q, 0.0);
          double s = 0.0;
          for (int si = 0; si < n_scan_q; ++si) {
            int r = (n_scan_q == N) ? si : static_cast<int>((static_cast<int64_t>(si) * N) / n_scan_q);
            uint8_t bv = bcol[r];
            double val = 0.0;
            if (bv != kMissingBin) {
              double u = std::clamp((static_cast<double>(bv) + static_cast<double>(fcol[r])) /
                                        static_cast<double>(nb),
                                    1e-5, 1.0 - 1e-5);
              val = math::norm_inv_cdf(u);
            }
            qv[si] = val;
            s += val;
          }
          double mu = s / static_cast<double>(n_scan_q);
          double ss = 0.0;
          for (int si = 0; si < n_scan_q; ++si) {
            double d = qv[si] - mu;
            ss += d * d;
          }
          double sd = (n_scan_q > 1) ? std::sqrt(ss / static_cast<double>(n_scan_q - 1)) : 1.0;
          if (sd > 1e-6 && std::isfinite(sd)) {
            b.qnorm_mean(j) = mu;
            b.qnorm_inv_std(j) = 1.0 / sd;
          } else {
            b.qnorm_col_nbins[j] = 0;
          }
        }
      }

      // Legacy static tabglu_a/b input-product hack removed in favor of real learned
      // per-neuron Adaptive SwiGLU layers inside SubTrunk (cfg.use_glu).
      // (tabglu_a/b fields remain empty on newly trained v15 models; reader stays v14-compatible.)

      const int n_raw_in = b.raw_cols.empty() ? b.n_cols : static_cast<int>(b.raw_cols.size());
      int n_knot_cols = 2 * static_cast<int>(b.knots.size());
      int n_glu_cols = 0;
      b.d_static = std::max(1, n_raw_in + b.n_miss_cols + b.n_te_cols + n_knot_cols + b.n_oh_cols_tot + n_glu_cols);
      b.d_train = b.n_ple * SubTrunk::kPleEmb + b.n_per * b.d_proj + b.d_cat_emb;
      b.d_in = std::max(1, b.d_static + b.d_train);

      ModulatedTrunk spec;
      spec.n_cols = b.n_cols;
      spec.raw_cols = b.raw_cols;
      spec.n_miss_cols = b.n_miss_cols;
      spec.n_te_cols = b.n_te_cols;
      spec.d_static = b.d_static;
      spec.eb_gate = b.eb_gate;
      spec.disc_te = b.disc_te;
      spec.knots = b.knots;
      spec.ple_cols = b.ple_cols;
      spec.ple_col_nbins = b.ple_col_nbins;
      spec.ple_bins = b.ple_bins;
      spec.cat_cols = b.cat_cols;
      spec.cat_card = b.cat_card;
      spec.cat_dims = b.cat_dims;
      spec.cat_hi_idx = b.cat_hi_idx;
      spec.d_cat_emb = b.d_cat_emb;
      spec.oh_cols = b.oh_cols;
      spec.oh_nbins = b.oh_nbins;
      spec.oh_has_miss = b.oh_has_miss;
      spec.tabglu_a = b.tabglu_a;
      spec.tabglu_b = b.tabglu_b;
      spec.qnorm_col_nbins = b.qnorm_col_nbins;
      spec.qnorm_mean = b.qnorm_mean;
      spec.qnorm_inv_std = b.qnorm_inv_std;

      Eigen::MatrixXf X_st_raw = spec.build_static_inputs(grid, false, true);
      b.knot_mean = Eigen::VectorXd::Zero(n_knot_cols);
      b.knot_inv_std = Eigen::VectorXd::Ones(n_knot_cols);
      int knot_offset = n_raw_in + b.n_miss_cols + b.n_te_cols;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_knot_cols >= 4 && N >= 256)
#endif
      for (int k = 0; k < n_knot_cols; ++k) {
        double m = X_st_raw.col(knot_offset + k).cast<double>().mean();
        double ss = (X_st_raw.col(knot_offset + k).cast<double>().array() - m).square().sum();
        double sd = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
        b.knot_mean(k) = m;
        b.knot_inv_std(k) = (sd > 1e-6 && std::isfinite(sd)) ? (1.0 / sd) : 1.0;
        float mf = static_cast<float>(m);
        float inv_sf = static_cast<float>(b.knot_inv_std(k));
        for (int i = 0; i < N; ++i) {
          X_st_raw(i, knot_offset + k) = (X_st_raw(i, knot_offset + k) - mf) * inv_sf;
        }
      }
      b.tabglu_mean = Eigen::VectorXd::Zero(n_glu_cols);
      b.tabglu_inv_std = Eigen::VectorXd::Ones(n_glu_cols);
      if (n_glu_cols > 0) {
        const int glu_offset = knot_offset + n_knot_cols + b.n_oh_cols_tot;
        for (int k = 0; k < n_glu_cols; ++k) {
          const int pair_idx = k / 2;
          const int ja = b.tabglu_a[pair_idx];
          const int jb = b.tabglu_b[pair_idx];
          const double g_sc = 0.70 * std::sqrt(std::max(1e-6, b.eb_gate(ja) * b.eb_gate(jb)));
          double m = X_st_raw.col(glu_offset + k).cast<double>().mean();
          double ss = (X_st_raw.col(glu_offset + k).cast<double>().array() - m).square().sum();
          double sd = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
          double inv_s = ((sd > 1e-6 && std::isfinite(sd)) ? (1.0 / sd) : 1.0) * g_sc;
          b.tabglu_mean(k) = m;
          b.tabglu_inv_std(k) = inv_s;
          const float mf = static_cast<float>(m);
          const float inv_sf = static_cast<float>(inv_s);
          for (int i = 0; i < N; ++i) {
            X_st_raw(i, glu_offset + k) = (X_st_raw(i, glu_offset + k) - mf) * inv_sf;
          }
        }
      }

      spec.build_ple_coords(grid, b.ple_m_rm, b.ple_f_rm);
      const int n_ple_tot = b.n_ple * b.ple_bins;
      b.ple_mean.assign(n_ple_tot, 0.0f);
      b.ple_mult.assign(n_ple_tot, 1.0f);
      if (b.n_ple > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (b.n_ple >= 2 && N >= 256)
#endif
        for (int p = 0; p < b.n_ple; ++p) {
          int j = b.ple_cols[p];
          float g_scale = 0.75f * std::sqrt(static_cast<float>(b.eb_gate(j)));
          std::vector<double> sum_t(b.ple_bins, 0.0), ss_t(b.ple_bins, 0.0);
          for (int i = 0; i < N; ++i) {
            uint8_t ms = b.ple_m_rm(i, p);
            if (ms < b.ple_bins) {
              for (int m = 0; m < ms; ++m) sum_t[m] += 1.0;
              sum_t[ms] += static_cast<double>(b.ple_f_rm(i, p));
            }
          }
          double inv_N = 1.0 / static_cast<double>(N);
          std::vector<double> mu_v(b.ple_bins, 0.0);
          for (int m = 0; m < b.ple_bins; ++m) mu_v[m] = sum_t[m] * inv_N;
          for (int i = 0; i < N; ++i) {
            uint8_t ms = b.ple_m_rm(i, p);
            if (ms < b.ple_bins) {
              double f = static_cast<double>(b.ple_f_rm(i, p));
              for (int m = 0; m < b.ple_bins; ++m) {
                double t = (m < ms) ? 1.0 : ((m == ms) ? f : 0.0);
                double d = t - mu_v[m];
                ss_t[m] += d * d;
              }
            } else {
              for (int m = 0; m < b.ple_bins; ++m) ss_t[m] += mu_v[m] * mu_v[m];
            }
          }
          for (int m = 0; m < b.ple_bins; ++m) {
            double sd = (N > 1) ? std::sqrt(ss_t[m] / static_cast<double>(N - 1)) : 1.0;
            double inv_s = (sd > 1e-6 && std::isfinite(sd)) ? (1.0 / sd) : 1.0;
            b.ple_mean[p * b.ple_bins + m] = static_cast<float>(mu_v[m]);
            b.ple_mult[p * b.ple_bins + m] = static_cast<float>(inv_s) * g_scale;
          }
        }
      }

      Eigen::MatrixXf X_per(N, std::max(1, b.n_per));
      if (b.n_per == 0) {
        X_per.setZero();
      } else {
        for (int u = 0; u < b.n_per; ++u) {
          int j = b.per_cols[u];
          float* dst = X_per.col(u).data();
          if (b.qnorm_col_nbins[j] > 0) {
            for (int i = 0; i < N; ++i) dst[i] = spec.eval_qnorm_col(grid, j, i);
          } else {
            const float* zc = grid.z_soft.col(j).data();
            std::memcpy(dst, zc, static_cast<size_t>(N) * sizeof(float));
          }
        }
      }

      b.X_st_rm = transpose_to_rowmajor(X_st_raw);
      b.X_per_rm = (b.n_per > 0) ? transpose_to_rowmajor(X_per) : RowMatXf(N, 0);
      b.cat_b_rm = spec.build_cat_bins(grid);
      return b;
    }
  };

  struct FitState {
    TrunkConfig cfg;
    int k_act = 5;
    RowMatXf C_ctx_rm;
    std::vector<double> y_work;
    Eigen::MatrixXd base_work;
    std::vector<std::vector<int>> tr_rows;
    std::vector<std::vector<int>> va_rows;
    std::vector<int> es_va_rows;  // optional appended external-val row indices [N, N + n_ext)
    std::vector<double> sample_weight_buf;
    const double* sample_weight = nullptr;
    double eff_wd = 0.0;
    double huber_delta = 3.0;
    double out_lr_scale = 1.0;
    int seed = 42;
#ifdef TABWEAVE_USE_METAL
    std::vector<uint8_t> cached_oof_ok;
    std::vector<Eigen::MatrixXd> cached_oof_delta;
    std::vector<Eigen::VectorXd> cached_oof_sigma;
    std::vector<Eigen::MatrixXd> cached_oof_h_raw;
    std::vector<uint8_t> cached_ext_ok;
    std::vector<Eigen::MatrixXd> cached_ext_delta;
#endif
  };

  void reset_inactive(int N, TaskType task_type, int num_classes, const TrunkConfig& cfg_arg) {
    task = task_type;
    out_dim = (task == TaskType::Multiclass) ? std::max(2, num_classes) : 1;
    use_film_cfg = cfg_arg.use_film;
    active_model = false;
    fold_trunks.clear();
    q_nn = 0;
    fold_P_nn.clear();
    fold_h_mean.clear();
    psi_nn_mean = Eigen::VectorXd::Zero(0);
    psi_nn_inv_std = Eigen::VectorXd::Ones(0);
    (void)N;
  }

  FitState prepare_fit(const InputBundle& bundle, const double* y_raw,
                       const Eigen::MatrixXd& base_oob_eta,
                       const Eigen::MatrixXd& u_oob,
                       const Eigen::MatrixXd& tree_delta_oob,
                       const Eigen::VectorXd& tree_std,
                       TaskType task_type, int num_classes,
                       const TrunkConfig& cfg, int seed = 42,
                       const double* sample_weight = nullptr) {
    FitState st;
    st.cfg = cfg;
    st.seed = seed;
    st.sample_weight = sample_weight;

    const int N = bundle.N;
    task = task_type;
    n_cols = bundle.n_cols;
    raw_cols = bundle.raw_cols;
    n_miss_cols = bundle.n_miss_cols;
    n_te_cols = bundle.n_te_cols;
    out_dim = (task == TaskType::Multiclass) ? std::max(2, num_classes) : 1;
    use_film_cfg = cfg.use_film;
    active_model = false;
    fold_trunks.clear();

    k_folds = std::clamp(cfg.k_folds, 2, std::max(2, std::min(10, N / 8)));
    K = std::clamp(cfg.k_pathways, 2, SubTrunk::kMaxPathways);
    H = std::max(8, cfg.hidden_dim);
    n_layers = std::clamp(cfg.n_layers, 2, 3);

    eb_gate = bundle.eb_gate;
    disc_te = bundle.disc_te;
    knots = bundle.knots;
    knot_mean = bundle.knot_mean;
    knot_inv_std = bundle.knot_inv_std;
    ple_cols = bundle.ple_cols;
    ple_col_nbins = bundle.ple_col_nbins;
    ple_bins = bundle.ple_bins;
    ple_mean = bundle.ple_mean;
    ple_mult = bundle.ple_mult;
    per_cols = bundle.per_cols;
    k_freq = bundle.k_freq;
    d_proj = bundle.d_proj;
    cat_cols = bundle.cat_cols;
    cat_card = bundle.cat_card;
    cat_dims = bundle.cat_dims;
    cat_hi_idx = bundle.cat_hi_idx;
    d_cat_emb = bundle.d_cat_emb;
    oh_cols = bundle.oh_cols;
    oh_nbins = bundle.oh_nbins;
    oh_has_miss = bundle.oh_has_miss;
    tabglu_a = bundle.tabglu_a;
    tabglu_b = bundle.tabglu_b;
    tabglu_mean = bundle.tabglu_mean;
    tabglu_inv_std = bundle.tabglu_inv_std;
    bma_prior.clear();
    if (!use_film_cfg && task != TaskType::Regression && base_oob_eta.rows() > 0 && base_oob_eta.cols() >= out_dim) {
      bma_prior.resize(out_dim);
      for (int oc = 0; oc < out_dim; ++oc) bma_prior[oc] = static_cast<float>(base_oob_eta(0, oc));
    }
    qnorm_col_nbins = bundle.qnorm_col_nbins;
    qnorm_mean = bundle.qnorm_mean;
    qnorm_inv_std = bundle.qnorm_inv_std;
    d_static = bundle.d_static;
    d_train = bundle.d_train;
    d_in = bundle.d_in;

    st.y_work.assign(N, 0.0);
    st.base_work = base_oob_eta;
    double tot_w = static_cast<double>(N);
    if (sample_weight) {
      tot_w = 0.0;
      for (int i = 0; i < N; ++i) tot_w += sample_weight[i];
      tot_w = std::max(1e-12, tot_w);
    }
    if (task == TaskType::Regression) {
      if (sample_weight) {
        double s = 0.0;
        for (int i = 0; i < N; ++i) s += sample_weight[i] * y_raw[i];
        y_mean = s / tot_w;
        double ss = 0.0;
        for (int i = 0; i < N; ++i) { double d = y_raw[i] - y_mean; ss += sample_weight[i] * d * d; }
        double denom_w = std::max(1.0, tot_w - 1.0);
        y_std = (N > 1) ? std::sqrt(ss / denom_w) : 1.0;
      } else {
        double s = 0.0;
        for (int i = 0; i < N; ++i) s += y_raw[i];
        y_mean = (N > 0) ? (s / static_cast<double>(N)) : 0.0;
        double ss = 0.0;
        for (int i = 0; i < N; ++i) { double d = y_raw[i] - y_mean; ss += d * d; }
        y_std = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
      }
      if (!std::isfinite(y_std) || y_std < 1e-8) y_std = 1.0;
      for (int i = 0; i < N; ++i) {
        st.y_work[i] = (y_raw[i] - y_mean) / y_std;
        st.base_work(i, 0) = (base_oob_eta(i, 0) - y_mean) / y_std;
      }
    } else {
      y_mean = 0.0;
      y_std = 1.0;
      for (int i = 0; i < N; ++i) st.y_work[i] = y_raw[i];
    }

    if (!use_film_cfg) {
      st.huber_delta = 8.0;
      st.out_lr_scale = 1.0;
    } else if (task == TaskType::Regression) {
      double r_ss = 0.0;
      for (int i = 0; i < N; ++i) {
        double wi = sample_weight ? sample_weight[i] : 1.0;
        double d = st.y_work[i] - st.base_work(i, 0);
        r_ss += wi * d * d;
      }
      double denom_r = sample_weight ? std::max(1.0, tot_w - 1.0) : static_cast<double>(std::max(1, N - 1));
      double r_std = std::max(1e-4, std::sqrt(r_ss / denom_r));
      st.huber_delta = (cfg.eval_metric_code == 4) ? std::max(0.5, 3.0 * r_std) : std::max(2.5, 6.0 * r_std);
      st.out_lr_scale = std::clamp(std::sqrt(r_std), 0.35, 1.0);
    } else if (task == TaskType::Binary) {
      double p_prior = 0.0;
      for (int i = 0; i < N; ++i) p_prior += (sample_weight ? sample_weight[i] : 1.0) * st.y_work[i];
      p_prior = std::clamp(p_prior / tot_w, 1e-4, 1.0 - 1e-4);
      double ref_rms = std::sqrt(p_prior * (1.0 - p_prior));
      double r_ss = 0.0;
      for (int i = 0; i < N; ++i) {
        double wi = sample_weight ? sample_weight[i] : 1.0;
        double e = std::clamp(st.base_work(i, 0), -30.0, 30.0);
        double p = 1.0 / (1.0 + std::exp(-e));
        double d = st.y_work[i] - p;
        r_ss += wi * d * d;
      }
      double r_rms = std::sqrt(r_ss / tot_w);
      st.out_lr_scale = std::clamp(std::sqrt(r_rms / std::max(1e-4, ref_rms)), 0.40, 1.0);
    } else {
      double r_ss = 0.0;
      std::vector<double> pr(out_dim);
      for (int i = 0; i < N; ++i) {
        double wi = sample_weight ? sample_weight[i] : 1.0;
        int cls = std::clamp(static_cast<int>(std::llround(st.y_work[i])), 0, out_dim - 1);
        double mx = st.base_work.row(i).maxCoeff();
        double se = 0.0;
        for (int oc = 0; oc < out_dim; ++oc) {
          pr[oc] = std::exp(std::clamp(st.base_work(i, oc) - mx, -60.0, 0.0));
          se += pr[oc];
        }
        double inv_se = (se > 0.0) ? (1.0 / se) : (1.0 / out_dim);
        for (int oc = 0; oc < out_dim; ++oc) {
          double d = ((oc == cls) ? 1.0 : 0.0) - pr[oc] * inv_se;
          r_ss += wi * d * d;
        }
      }
      double r_rms = std::sqrt(r_ss / tot_w);
      st.out_lr_scale = std::clamp(std::sqrt(r_rms / 0.85), 0.40, 1.0);
    }

    if (use_film_cfg) {
      d_ctx = static_cast<int>(u_oob.cols()) + out_dim + 1;
      Eigen::MatrixXf C_ctx = build_context(u_oob, tree_delta_oob, tree_std, false);
      ctx_mean = Eigen::VectorXd::Zero(d_ctx);
      ctx_inv_std = Eigen::VectorXd::Ones(d_ctx);
      for (int j = 0; j < d_ctx; ++j) {
        double m = C_ctx.col(j).cast<double>().mean();
        double ss = (C_ctx.col(j).cast<double>().array() - m).square().sum();
        double sd = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
        ctx_mean(j) = m;
        ctx_inv_std(j) = (sd > 1e-6 && std::isfinite(sd)) ? (1.0 / sd) : 1.0;
        for (int i = 0; i < N; ++i) {
          C_ctx(i, j) = math::soft_clip_f(static_cast<float>((C_ctx(i, j) - m) * ctx_inv_std(j)), 6.0f);
        }
      }
      st.C_ctx_rm = transpose_to_rowmajor(C_ctx);
    } else {
      d_ctx = 1;
      ctx_mean = Eigen::VectorXd::Zero(1);
      ctx_inv_std = Eigen::VectorXd::Ones(1);
    }

    bool shared_folds_ok = (cfg.shared_fold_of && static_cast<int>(cfg.shared_fold_of->size()) == N);
    if (shared_folds_ok) {
      for (int rf : *cfg.shared_fold_of) {
        if (rf < 0 || rf >= k_folds) {
          shared_folds_ok = false;
          break;
        }
      }
    }
    std::vector<int> fold_of_row =
        shared_folds_ok
            ? *cfg.shared_fold_of
            : math::make_stratified_folds(y_raw, task, N, k_folds, static_cast<uint64_t>(seed + 503));
    st.k_act = (cfg.active_folds > 0) ? std::clamp(cfg.active_folds, 1, k_folds) : k_folds;
    st.tr_rows.resize(k_folds);
    st.va_rows.resize(k_folds);
    for (int i = 0; i < N; ++i) {
      int rf = fold_of_row[i];
      st.va_rows[rf].push_back(i);
      for (int f = 0; f < k_folds; ++f) {
        if (f != rf) st.tr_rows[f].push_back(i);
      }
    }

    if (cfg.weight_decay >= 0.0) {
      st.eff_wd = cfg.weight_decay;
    } else if (!use_film_cfg) {
      double ratio_dn = static_cast<double>(std::max(1, n_cols)) / std::max(80.0, 0.75 * N);
      if (task == TaskType::Regression) {
        if (N < 600) {
          st.eff_wd = std::clamp(0.014 * std::sqrt(ratio_dn) + 0.06 * ratio_dn, 1e-3, 0.10);
        } else {
          st.eff_wd = std::clamp(0.008 * std::sqrt(ratio_dn) + 0.04 * ratio_dn, 5e-4, 0.08);
        }
      } else {
        st.eff_wd = std::clamp(0.015 * std::sqrt(ratio_dn) + 0.08 * ratio_dn, 0.001, 0.14);
      }
    } else {
      st.eff_wd = std::clamp(0.15 * std::sqrt(static_cast<double>(d_in) / std::max(100.0, 0.75 * N)), 0.04, 0.40);
    }
    if (cfg.weight_decay < 0.0 && std::isfinite(cfg.wd_mult) && cfg.wd_mult > 0.0) {
      st.eff_wd = std::clamp(st.eff_wd * std::clamp(cfg.wd_mult, 0.05, 10.0), 1e-4, 1.0);
    }

    fold_trunks.resize(k_folds);
    for (int f = 0; f < k_folds; ++f) {
      std::mt19937 rng_f(static_cast<uint32_t>(seed + 907 + f * 131));
      fold_trunks[f].init_weights(K, H, d_static, bundle.n_ple, ple_bins, bundle.n_per, k_freq, d_proj,
                                  bundle.n_cat, cat_card, cat_dims,
                                  d_ctx, out_dim, use_film_cfg, rng_f, n_layers, cfg.plr_sigma, cfg.use_glu);
      fold_trunks[f].use_input_scaling = cfg.use_input_scaling;
      fold_trunks[f].use_param_act = cfg.use_param_act;
    }
#ifdef TABWEAVE_USE_METAL
    st.cached_oof_ok.assign(k_folds, 0);
    st.cached_oof_delta.resize(k_folds);
    st.cached_oof_sigma.resize(k_folds);
    st.cached_oof_h_raw.resize(k_folds);
    st.cached_ext_ok.assign(k_folds, 0);
    st.cached_ext_delta.resize(k_folds);
#endif
    return st;
  }

  void append_external_val(InputBundle& bundle, FitState& st,
                           const EncodedGrid& val_grid, const double* y_val_raw,
                           const Eigen::MatrixXd& val_base_eta,
                           const Eigen::MatrixXd& u_val,
                           const Eigen::MatrixXd& tree_delta_val,
                           const Eigen::VectorXd& tree_std_val) const {
    const int n_val = val_grid.n_rows;
    if (n_val < 16 || y_val_raw == nullptr) return;
    const int N = bundle.N;
    const int n_ext = std::min(n_val, 32768);
    std::vector<int> ext_idx(n_ext);
    if (n_ext == n_val) {
      std::iota(ext_idx.begin(), ext_idx.end(), 0);
    } else {
      for (int i = 0; i < n_ext; ++i) {
        ext_idx[i] = static_cast<int>((static_cast<int64_t>(i) * n_val) / n_ext);
      }
    }

    Eigen::MatrixXf X_st_v = build_static_inputs(val_grid, true, false);
    RowMatXf X_st_v_rm = transpose_to_rowmajor(X_st_v);
    X_st_v.resize(0, 0);

    RowMatU8 ple_m_v;
    RowMatXf ple_f_v;
    build_ple_coords(val_grid, ple_m_v, ple_f_v);

    const int n_per_v = static_cast<int>(per_cols.size());
    RowMatXf X_per_v_rm(n_val, n_per_v);
    if (n_per_v > 0) {
      Eigen::MatrixXf X_per_v(n_val, n_per_v);
      const bool has_qn = (static_cast<int>(qnorm_col_nbins.size()) == n_cols);
      for (int u = 0; u < n_per_v; ++u) {
        int j = per_cols[u];
        float* dst = X_per_v.col(u).data();
        if (has_qn && qnorm_col_nbins[j] > 0) {
          for (int i = 0; i < n_val; ++i) dst[i] = eval_qnorm_col(val_grid, j, i);
        } else {
          const float* zc = val_grid.z_soft.col(j).data();
          std::memcpy(dst, zc, static_cast<size_t>(n_val) * sizeof(float));
        }
      }
      X_per_v_rm = transpose_to_rowmajor(X_per_v);
    }

    RowMatU16 cat_b_v = build_cat_bins(val_grid);

    const int N_tot = N + n_ext;
    auto append_rm_f = [&](RowMatXf& mat, const RowMatXf& vmat) {
      int cols = static_cast<int>(mat.cols());
      if (cols <= 0) {
        mat.resize(N_tot, 0);
        return;
      }
      RowMatXf merged(N_tot, cols);
      merged.topRows(N) = mat;
      for (int i = 0; i < n_ext; ++i) {
        merged.row(N + i) = vmat.row(ext_idx[i]);
      }
      mat = std::move(merged);
    };
    append_rm_f(bundle.X_st_rm, X_st_v_rm);
    append_rm_f(bundle.ple_f_rm, ple_f_v);
    append_rm_f(bundle.X_per_rm, X_per_v_rm);
    {
      int cols = static_cast<int>(bundle.ple_m_rm.cols());
      if (cols > 0) {
        RowMatU8 merged(N_tot, cols);
        merged.topRows(N) = bundle.ple_m_rm;
        for (int i = 0; i < n_ext; ++i) merged.row(N + i) = ple_m_v.row(ext_idx[i]);
        bundle.ple_m_rm = std::move(merged);
      } else {
        bundle.ple_m_rm.resize(N_tot, 0);
      }
    }
    {
      int cols = static_cast<int>(bundle.cat_b_rm.cols());
      if (cols > 0) {
        RowMatU16 merged(N_tot, cols);
        merged.topRows(N) = bundle.cat_b_rm;
        for (int i = 0; i < n_ext; ++i) merged.row(N + i) = cat_b_v.row(ext_idx[i]);
        bundle.cat_b_rm = std::move(merged);
      } else {
        bundle.cat_b_rm.resize(N_tot, 0);
      }
    }

    if (use_film_cfg) {
      Eigen::MatrixXf C_ctx_v = build_context(u_val, tree_delta_val, tree_std_val, true);
      RowMatXf C_ctx_v_rm = transpose_to_rowmajor(C_ctx_v);
      append_rm_f(st.C_ctx_rm, C_ctx_v_rm);
    }

    st.y_work.resize(N_tot, 0.0);
    Eigen::MatrixXd merged_base(N_tot, out_dim);
    merged_base.topRows(N) = st.base_work;
    if (task == TaskType::Regression) {
      for (int i = 0; i < n_ext; ++i) {
        int vi = ext_idx[i];
        st.y_work[N + i] = (y_val_raw[vi] - y_mean) / y_std;
        merged_base(N + i, 0) = (val_base_eta(vi, 0) - y_mean) / y_std;
      }
    } else {
      for (int i = 0; i < n_ext; ++i) {
        int vi = ext_idx[i];
        st.y_work[N + i] = y_val_raw[vi];
        for (int c = 0; c < out_dim; ++c) merged_base(N + i, c) = val_base_eta(vi, c);
      }
    }
    st.base_work = std::move(merged_base);

    if (st.sample_weight != nullptr) {
      st.sample_weight_buf.resize(N_tot, 1.0);
      std::memcpy(st.sample_weight_buf.data(), st.sample_weight, static_cast<size_t>(N) * sizeof(double));
      st.sample_weight = st.sample_weight_buf.data();
    }

    st.es_va_rows.resize(n_ext);
    for (int i = 0; i < n_ext; ++i) st.es_va_rows[i] = N + i;
  }

  TrunkFitResult finalize_fit(const InputBundle& bundle, FitState& st,
                              bool parallel_within_fold,
                              const Eigen::MatrixXd* psi0_anchor = nullptr
#ifdef TABWEAVE_USE_METAL
                              , const metal_backend::MetalDatasetHandle* shared_metal_ds = nullptr
#endif
  ) {
    const int N = bundle.N;
    const TrunkConfig& cfg = st.cfg;
    const int K_act = std::clamp(st.k_act, 1, k_folds);
    int n_active = 0;
    std::vector<int> orig_ep(k_folds, 0);
    std::vector<double> orig_alpha(k_folds, 0.0);
    std::vector<bool> orig_active(k_folds, false);
    for (int f = 0; f < k_folds; ++f) {
      orig_ep[f] = fold_trunks[f].best_epoch;
      orig_alpha[f] = fold_trunks[f].best_alpha;
      orig_active[f] = fold_trunks[f].active;
      if (fold_trunks[f].active) n_active++;
    }

#ifdef TABWEAVE_USE_METAL
    std::unique_ptr<metal_backend::MetalTrunkRunner> eval_mrunner;
    metal_backend::MetalParamLayout eval_mlay;
    auto get_eval_mrunner = [&]() -> metal_backend::MetalTrunkRunner* {
      if (eval_mrunner) return eval_mrunner->is_valid() ? eval_mrunner.get() : nullptr;
      if (!shared_metal_ds || !shared_metal_ds->is_valid() || fold_trunks.empty()) return nullptr;
      const int n_tot = shared_metal_ds->n_rows_total();
      if (n_tot <= 0) return nullptr;
      const size_t h_pad_est = static_cast<size_t>((H + 63) & ~63);
      const int max_ch_mem = static_cast<int>(std::max<size_t>(
          256u, (64ULL * 1024ULL * 1024ULL) / std::max<size_t>(1u, static_cast<size_t>(K) * h_pad_est)));
      const int eval_ch = std::min({n_tot, 4096, max_ch_mem});
      metal_backend::MetalTrunkSpec mspec = fold_trunks[0].build_metal_spec(task, n_tot, 1, eval_ch);
      mspec.eval_only = true;
      eval_mlay = metal_backend::MetalParamLayout::build(mspec, 1.0);
      eval_mrunner = std::make_unique<metal_backend::MetalTrunkRunner>(mspec, eval_mlay, *shared_metal_ds);
      return eval_mrunner->is_valid() ? eval_mrunner.get() : nullptr;
    };
#endif

    Eigen::MatrixXd final_delta_oob = Eigen::MatrixXd::Zero(N, out_dim);
    Eigen::VectorXd final_sigma_nn = Eigen::VectorXd::Zero(N);
    std::vector<Eigen::MatrixXd> fh_va(k_folds);
    if (n_active * 2 >= K_act) {
      std::vector<int> uncached_folds;
      uncached_folds.reserve(K_act);
      for (int f = 0; f < K_act; ++f) {
        if (!fold_trunks[f].active) continue;
        int nv = static_cast<int>(st.va_rows[f].size());
        if (nv <= 0) continue;
#ifdef TABWEAVE_USE_METAL
        if (f < static_cast<int>(st.cached_oof_ok.size()) && st.cached_oof_ok[f] &&
            st.cached_oof_delta[f].rows() == nv && st.cached_oof_delta[f].cols() == out_dim &&
            st.cached_oof_sigma[f].size() == nv &&
            st.cached_oof_h_raw[f].rows() == nv && st.cached_oof_h_raw[f].cols() == H) {
          const Eigen::MatrixXd& fd = st.cached_oof_delta[f];
          const Eigen::VectorXd& fs = st.cached_oof_sigma[f];
          for (int vi = 0; vi < nv; ++vi) {
            int r = st.va_rows[f][vi];
            final_sigma_nn(r) = fs(vi) * ((task == TaskType::Regression) ? y_std : 1.0);
            for (int oc = 0; oc < out_dim; ++oc) final_delta_oob(r, oc) = fd(vi, oc);
          }
          fh_va[f] = std::move(st.cached_oof_h_raw[f]);
          st.cached_oof_delta[f].resize(0, 0);
          st.cached_oof_sigma[f].resize(0);
          continue;
        }
#endif
        uncached_folds.push_back(f);
      }
      if (!uncached_folds.empty()) {
        bool evaluated_on_metal = false;
#ifdef TABWEAVE_USE_METAL
        if (auto* mr = get_eval_mrunner()) {
          std::vector<float> flat_w;
          for (int f : uncached_folds) {
            int nv = static_cast<int>(st.va_rows[f].size());
            Eigen::MatrixXd fd(nv, out_dim);
            Eigen::VectorXd fs(nv);
            fh_va[f].resize(nv, H);
            fold_trunks[f].pack_to_metal_flat(eval_mlay, flat_w);
            mr->set_theta(flat_w.data());
            mr->set_bma(fold_trunks[f].use_bma, fold_trunks[f].ts_beta, fold_trunks[f].bma_prior);
            mr->eval_rows_ext(st.va_rows[f].data(), nv, false,
                              fd.data(), nv, fs.data(),
                              fh_va[f].data(), nv);
            for (int vi = 0; vi < nv; ++vi) {
              int r = st.va_rows[f][vi];
              final_sigma_nn(r) = fs(vi) * ((task == TaskType::Regression) ? y_std : 1.0);
              for (int oc = 0; oc < out_dim; ++oc) final_delta_oob(r, oc) = fd(vi, oc);
            }
          }
          evaluated_on_metal = true;
        }
#endif
        if (!evaluated_on_metal) {
          const int n_unc = static_cast<int>(uncached_folds.size());
          auto eval_unc_fold = [&](int ui) {
            int f = uncached_folds[ui];
            int nv = static_cast<int>(st.va_rows[f].size());
            Eigen::MatrixXd fd(nv, out_dim);
            Eigen::VectorXd fs(nv);
            fh_va[f].resize(nv, H);
            fold_trunks[f].eval_rows(bundle.X_st_rm, bundle.ple_m_rm, bundle.ple_f_rm, bundle.X_per_rm, bundle.cat_b_rm,
                                     st.C_ctx_rm, ple_mean, ple_mult, st.va_rows[f], fd,
                                     nullptr, nullptr, nullptr, &fh_va[f], &fs);
            for (int vi = 0; vi < nv; ++vi) {
              int r = st.va_rows[f][vi];
              final_sigma_nn(r) = fs(vi) * ((task == TaskType::Regression) ? y_std : 1.0);
              for (int oc = 0; oc < out_dim; ++oc) final_delta_oob(r, oc) = fd(vi, oc);
            }
          };
#ifdef _OPENMP
          const int n_thr_fin = std::min(n_unc, trunk_detail::trunk_omp_threads());
          const bool par_fin = !math::is_omp_disabled() && !parallel_within_fold && k_folds >= 2 && N >= 200 &&
                               n_thr_fin > 1 && (omp_in_parallel() == 0);
          if (par_fin) {
#pragma omp parallel num_threads(n_thr_fin)
            {
              trunk_detail::ScopedSingleThreadBlas blas_guard;
#pragma omp for schedule(dynamic, 1)
              for (int ui = 0; ui < n_unc; ++ui) eval_unc_fold(ui);
            }
          } else
#endif
          {
            trunk_detail::ScopedSingleThreadBlas blas_guard;
            for (int ui = 0; ui < n_unc; ++ui) eval_unc_fold(ui);
          }
        }
      }
    }

    const bool use_ts = (cfg.use_ts_refinement && task != TaskType::Regression);
    Eigen::MatrixXd train_base_work = (st.base_work.rows() == N) ? st.base_work : st.base_work.topRows(N).eval();
    Eigen::MatrixXd oob_eta_work = train_base_work + final_delta_oob;
    double beta_base = 1.0, beta_cand = 1.0;
    const bool gate_on_ext = !st.es_va_rows.empty();

    std::vector<int> eval_rows;
    if (!gate_on_ext && K_act < k_folds) {
      eval_rows.reserve(N);
      for (int f = 0; f < K_act; ++f) {
        eval_rows.insert(eval_rows.end(), st.va_rows[f].begin(), st.va_rows[f].end());
      }
      std::sort(eval_rows.begin(), eval_rows.end());
    }
    const bool use_compact_oob = (!gate_on_ext && K_act < k_folds);
    const int N_ev = use_compact_oob ? static_cast<int>(eval_rows.size()) : N;
    auto compact_m = [&](const Eigen::MatrixXd& src) -> Eigen::MatrixXd {
      if (!use_compact_oob) return src;
      Eigen::MatrixXd dst(N_ev, out_dim);
      for (int k = 0; k < N_ev; ++k) dst.row(k) = src.row(eval_rows[k]);
      return dst;
    };
    std::vector<double> y_ev, sw_ev;
    if (use_compact_oob) {
      y_ev.resize(N_ev);
      if (st.sample_weight) sw_ev.resize(N_ev);
      for (int k = 0; k < N_ev; ++k) {
        int r = eval_rows[k];
        y_ev[k] = st.y_work[r];
        if (st.sample_weight) sw_ev[k] = st.sample_weight[r];
      }
    }
    const double* y_oob_ptr = use_compact_oob ? y_ev.data() : st.y_work.data();
    const double* sw_oob_ptr = use_compact_oob ? (st.sample_weight ? sw_ev.data() : nullptr) : st.sample_weight;
    Eigen::MatrixXd base_eval_mat = compact_m(train_base_work);

    double base_eval_oob = use_ts ? math::compute_ts_refinement(task, N_ev, out_dim, base_eval_mat.data(), y_oob_ptr, 1.0, &beta_base, nullptr, nullptr, nullptr, sw_oob_ptr)
                                  : math::compute_task_loss_from_eta(task, N_ev, out_dim, base_eval_mat.data(), y_oob_ptr, sw_oob_ptr);
    double final_oob_loss = base_eval_oob;
    bool global_ok = false;
    if (n_active * 2 >= K_act) {
      if (gate_on_ext) {
        const int n_ext = static_cast<int>(st.es_va_rows.size());
        Eigen::MatrixXd ext_delta_avg = Eigen::MatrixXd::Zero(n_ext, out_dim);
#ifdef TABWEAVE_USE_METAL
        std::vector<float> flat_ext;
#endif
        for (int f = 0; f < K_act; ++f) {
          if (!fold_trunks[f].active) continue;
#ifdef TABWEAVE_USE_METAL
          if (f < static_cast<int>(st.cached_ext_ok.size()) && st.cached_ext_ok[f] &&
              st.cached_ext_delta[f].rows() == n_ext && st.cached_ext_delta[f].cols() == out_dim) {
            ext_delta_avg.noalias() += st.cached_ext_delta[f];
            st.cached_ext_delta[f].resize(0, 0);
            continue;
          }
          if (auto* mr = get_eval_mrunner()) {
            Eigen::MatrixXd fd(n_ext, out_dim);
            fold_trunks[f].pack_to_metal_flat(eval_mlay, flat_ext);
            mr->set_theta(flat_ext.data());
            mr->set_bma(fold_trunks[f].use_bma, fold_trunks[f].ts_beta, fold_trunks[f].bma_prior);
            mr->eval_rows_ext(st.es_va_rows.data(), n_ext, false, fd.data(), n_ext);
            ext_delta_avg.noalias() += fd;
            continue;
          }
#endif
          Eigen::MatrixXd fd(n_ext, out_dim);
          fold_trunks[f].eval_rows(bundle.X_st_rm, bundle.ple_m_rm, bundle.ple_f_rm, bundle.X_per_rm, bundle.cat_b_rm,
                                   st.C_ctx_rm, ple_mean, ple_mult, st.es_va_rows, fd,
                                   nullptr, nullptr, nullptr, nullptr, nullptr);
          ext_delta_avg.noalias() += fd;
        }
        ext_delta_avg *= (1.0 / static_cast<double>(n_active));
        Eigen::MatrixXd ext_base = st.base_work.bottomRows(n_ext).eval();
        Eigen::MatrixXd ext_cand = ext_base + ext_delta_avg;
        const double* ext_y = st.y_work.data() + N;
        double eb_base = 1.0, eb_cand = 1.0;
        double ext_base_loss = use_ts ? math::compute_ts_refinement(task, n_ext, out_dim, ext_base.data(), ext_y, 1.0, &eb_base, nullptr, nullptr, nullptr, nullptr)
                                      : math::compute_task_loss_from_eta(task, n_ext, out_dim, ext_base.data(), ext_y, nullptr);
        final_oob_loss = use_ts ? math::compute_ts_refinement(task, n_ext, out_dim, ext_cand.data(), ext_y, 1.0, &eb_cand, nullptr, nullptr, nullptr, nullptr)
                                : math::compute_task_loss_from_eta(task, n_ext, out_dim, ext_cand.data(), ext_y, nullptr);
        (void)ext_base_loss;
        math::PairedOOFResult pr = math::eval_paired_oof_improvement(
            task, n_ext, out_dim, ext_base.data(), ext_cand.data(), ext_y, eb_base, eb_cand, nullptr);
        const double global_t_min = use_film_cfg
                                        ? (1.28 + 1.00 / (1.0 + std::pow(static_cast<double>(std::max(1, n_ext)) / 1500.0, 1.3)))
                                        : 1.28;
        global_ok = std::isfinite(final_oob_loss) && std::isfinite(pr.cand_loss) &&
                    (pr.mean_d > 0.0) && (pr.t_stat > global_t_min);
      } else {
        Eigen::MatrixXd cand_eval_mat = compact_m(oob_eta_work);
        final_oob_loss = use_ts ? math::compute_ts_refinement(task, N_ev, out_dim, cand_eval_mat.data(), y_oob_ptr, 1.0, &beta_cand, nullptr, nullptr, nullptr, sw_oob_ptr)
                                : math::compute_task_loss_from_eta(task, N_ev, out_dim, cand_eval_mat.data(), y_oob_ptr, sw_oob_ptr);
        math::PairedOOFResult pr = math::eval_paired_oof_improvement(
            task, N_ev, out_dim, base_eval_mat.data(), cand_eval_mat.data(), y_oob_ptr, beta_base, beta_cand, sw_oob_ptr);
        double global_t_min = use_film_cfg
                                  ? (1.28 + 1.00 / (1.0 + std::pow(static_cast<double>(std::max(1, N)) / 1500.0, 1.3)))
                                  : 1.28;
        if (K_act < k_folds) global_t_min *= std::sqrt(static_cast<double>(K_act) / static_cast<double>(k_folds));
        global_ok = std::isfinite(final_oob_loss) && std::isfinite(pr.cand_loss) &&
                    (pr.mean_d > 0.0) && (pr.t_stat > global_t_min);
      }
    }

    if (global_ok && K_act < k_folds) {
      std::vector<int> rest_rows;
      for (int f = K_act; f < k_folds; ++f) {
        rest_rows.insert(rest_rows.end(), st.va_rows[f].begin(), st.va_rows[f].end());
      }
      const int n_rest = static_cast<int>(rest_rows.size());
      if (n_rest > 0 && n_active > 0) {
        Eigen::MatrixXd d_rest = Eigen::MatrixXd::Zero(n_rest, out_dim);
        Eigen::VectorXd s_rest = Eigen::VectorXd::Zero(n_rest);
        const double inv_act = 1.0 / static_cast<double>(n_active);
#ifdef TABWEAVE_USE_METAL
        metal_backend::MetalTrunkRunner* rest_mr = get_eval_mrunner();
        std::vector<float> flat_rest;
#endif
        for (int f = 0; f < K_act; ++f) {
          if (!fold_trunks[f].active) continue;
          Eigen::MatrixXd fd(n_rest, out_dim);
          Eigen::VectorXd fs(n_rest);
#ifdef TABWEAVE_USE_METAL
          if (rest_mr) {
            fold_trunks[f].pack_to_metal_flat(eval_mlay, flat_rest);
            rest_mr->set_theta(flat_rest.data());
            rest_mr->eval_rows_ext(rest_rows.data(), n_rest, false, fd.data(), n_rest, fs.data());
          } else
#endif
          {
            fold_trunks[f].eval_rows(bundle.X_st_rm, bundle.ple_m_rm, bundle.ple_f_rm, bundle.X_per_rm, bundle.cat_b_rm,
                                     st.C_ctx_rm, ple_mean, ple_mult, rest_rows, fd,
                                     nullptr, nullptr, nullptr, nullptr, &fs);
          }
          d_rest.noalias() += inv_act * fd;
          s_rest.noalias() += inv_act * fs;
        }
        for (int k = 0; k < n_rest; ++k) {
          int r = rest_rows[k];
          final_sigma_nn(r) = s_rest(k) * ((task == TaskType::Regression) ? y_std : 1.0);
          for (int oc = 0; oc < out_dim; ++oc) oob_eta_work(r, oc) = train_base_work(r, oc) + d_rest(k, oc);
        }
      }
    }

    if (!global_ok) {
      n_active = 0;
      final_delta_oob.setZero();
      final_sigma_nn.setZero();
      oob_eta_work = train_base_work;
      final_oob_loss = base_eval_oob;
      for (int f = 0; f < k_folds; ++f) {
        fold_trunks[f].active = false;
        fold_trunks[f].best_alpha = 0.0;
        fold_trunks[f].best_epoch = 0;
      }
    }

    int sum_ep = 0;
    int sum_ran_act = 0;
    int sum_ran_all = 0;
    int n_ran_folds = 0;
    bool any_metal = false;
    auto to_raw_metric = [&](double l) -> double {
      return (task == TaskType::Regression) ? (std::sqrt(std::max(0.0, 2.0 * l)) * y_std) : l;
    };
    const char* metric_lbl = math::loss_metric_name(task, use_ts);
    for (int f = 0; f < k_folds; ++f) {
      if (fold_trunks[f].used_metal_fit) any_metal = true;
      if (fold_trunks[f].ran_epochs > 0) {
        sum_ran_all += fold_trunks[f].ran_epochs;
        ++n_ran_folds;
      }
      if (fold_trunks[f].active) {
        sum_ep += fold_trunks[f].best_epoch;
        sum_ran_act += fold_trunks[f].ran_epochs;
      }
      if (cfg.verbose >= 3) {
        for (const auto& line : fold_trunks[f].epoch_logs) {
          math::log_line(cfg.log_fn, "%s", line.c_str());
        }
      }
      if (cfg.verbose >= 2) {
        const char* status_str = fold_trunks[f].active ? "active"
                                                       : (orig_active[f] ? "rejected-global" : "damped=0");
        math::log_line(cfg.log_fn,
                       "      [%s Fold %d/%d] best_ep=%d/%d/%d | alpha=%.2f | Val %s=%.6f -> %.6f (%s)\n",
                       cfg.log_label ? cfg.log_label : "ResidualMLP",
                       f + 1, k_folds, orig_ep[f], fold_trunks[f].ran_epochs, cfg.max_epochs, orig_alpha[f],
                       metric_lbl,
                       to_raw_metric(fold_trunks[f].fold_base_val_loss),
                       to_raw_metric(fold_trunks[f].fold_best_val_loss),
                       status_str);
      }
    }

    active_model = (n_active > 0);

    TrunkFitResult res;
    res.active_folds = n_active;
    res.avg_best_epoch = (n_active > 0) ? (sum_ep / n_active) : 0;
    res.avg_ran_epochs = (n_active > 0) ? (sum_ran_act / n_active)
                                        : ((n_ran_folds > 0) ? (sum_ran_all / n_ran_folds) : 0);
    res.max_epochs = cfg.max_epochs;
    res.best_oob_loss = final_oob_loss;
    res.improved = active_model;
    res.used_metal = any_metal;
    res.train_sigma_nn = std::move(final_sigma_nn);

    if (task == TaskType::Regression) {
      res.train_oob_eta.resize(N, 1);
      for (int i = 0; i < N; ++i) res.train_oob_eta(i, 0) = oob_eta_work(i, 0) * y_std + y_mean;
    } else {
      res.train_oob_eta = oob_eta_work;
    }

    if (active_model) {
#ifdef TABWEAVE_USE_METAL
      metal_backend::MetalTrunkRunner* lat_mr = get_eval_mrunner();
      res.train_psi_nn = fit_and_project_neural_latent(
          bundle.X_st_rm, bundle.ple_m_rm, bundle.ple_f_rm, bundle.X_per_rm, bundle.cat_b_rm, st.C_ctx_rm,
          st.va_rows, fh_va, parallel_within_fold, psi0_anchor,
          lat_mr, lat_mr ? &eval_mlay : nullptr);
#else
      res.train_psi_nn = fit_and_project_neural_latent(
          bundle.X_st_rm, bundle.ple_m_rm, bundle.ple_f_rm, bundle.X_per_rm, bundle.cat_b_rm, st.C_ctx_rm,
          st.va_rows, fh_va, parallel_within_fold, psi0_anchor);
#endif
    } else {
      q_nn = 4;
      fold_P_nn.assign(k_folds, Eigen::MatrixXd::Zero(H, q_nn));
      fold_h_mean.assign(k_folds, Eigen::VectorXd::Zero(H));
      psi_nn_mean = Eigen::VectorXd::Zero(q_nn);
      psi_nn_inv_std = Eigen::VectorXd::Ones(q_nn);
      res.train_psi_nn = Eigen::MatrixXd(N, 0);
    }
    return res;
  }

  TrunkFitResult fit(const DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                     const SpectralAnchor& anchor, const double* y_raw,
                     const Eigen::MatrixXd& base_oob_eta,
                     const Eigen::MatrixXd& u_oob,
                     const Eigen::MatrixXd& tree_delta_oob,
                     const Eigen::VectorXd& tree_std,
                     TaskType task_type, int num_classes,
                     const TrunkConfig& cfg, int seed = 42,
                     const Eigen::MatrixXd* psi0_anchor = nullptr,
                     const double* sample_weight = nullptr) {
    TrunkFitResult out;
    fit_dual(*this, cfg, base_oob_eta, u_oob, tree_delta_oob, tree_std, seed, out,
             nullptr, nullptr, nullptr, seed + 30, nullptr,
             feature_grid, grid, anchor, y_raw, task_type, num_classes, psi0_anchor, sample_weight);
    return out;
  }

  static void fit_dual(ModulatedTrunk& res_trunk, const TrunkConfig& res_cfg,
                       const Eigen::MatrixXd& res_base_oob,
                       const Eigen::MatrixXd& u_oob,
                       const Eigen::MatrixXd& tree_delta_oob,
                       const Eigen::VectorXd& tree_std,
                       int res_seed, TrunkFitResult& out_res,
                       ModulatedTrunk* dir_trunk, const TrunkConfig* dir_cfg,
                       const Eigen::MatrixXd* dir_base_oob,
                       int dir_seed, TrunkFitResult* out_dir,
                       const DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                       const SpectralAnchor& anchor, const double* y_raw,
                       TaskType task_type, int num_classes,
                       const Eigen::MatrixXd* psi0_anchor = nullptr,
                       const double* sample_weight = nullptr,
                       const ExternalTrunkVal* ext_val = nullptr,
                       const std::function<void()>& bg_cpu_task = nullptr,
                       bool* bg_task_ran = nullptr) {
    if (bg_task_ran) *bg_task_ran = false;
    const int N = grid.n_rows;
    if (N < 10 || grid.n_cols <= 0) {
      res_trunk.reset_inactive(N, task_type, num_classes, res_cfg);
      out_res = TrunkFitResult{};
      out_res.train_oob_eta = res_base_oob;
      out_res.train_psi_nn = Eigen::MatrixXd(std::max(0, N), 0);
      out_res.train_sigma_nn = Eigen::VectorXd::Zero(std::max(0, N));
      if (dir_trunk && out_dir && dir_cfg && dir_base_oob) {
        dir_trunk->reset_inactive(N, task_type, num_classes, *dir_cfg);
        *out_dir = TrunkFitResult{};
        out_dir->train_oob_eta = *dir_base_oob;
        out_dir->train_psi_nn = Eigen::MatrixXd(std::max(0, N), 0);
        out_dir->train_sigma_nn = Eigen::VectorXd::Zero(std::max(0, N));
      }
      return;
    }

    InputBundle bundle_res = InputBundle::build(feature_grid, grid, anchor, res_cfg, false);
    FitState st_res = res_trunk.prepare_fit(bundle_res, y_raw, res_base_oob, u_oob, tree_delta_oob,
                                            tree_std, task_type, num_classes, res_cfg, res_seed, sample_weight);
    const bool has_ext_val = (ext_val != nullptr && ext_val->grid != nullptr && ext_val->y_raw != nullptr && ext_val->n >= 16);
    if (has_ext_val && ext_val->res_base_eta != nullptr && ext_val->u_val != nullptr &&
        ext_val->tree_delta_val != nullptr && ext_val->tree_std_val != nullptr) {
      res_trunk.append_external_val(bundle_res, st_res, *ext_val->grid, ext_val->y_raw,
                                    *ext_val->res_base_eta, *ext_val->u_val,
                                    *ext_val->tree_delta_val, *ext_val->tree_std_val);
    }
    const bool has_dir = (dir_trunk != nullptr && dir_cfg != nullptr && dir_base_oob != nullptr && out_dir != nullptr);
    InputBundle bundle_dir;
    FitState st_dir;
    if (has_dir) {
      bundle_dir = InputBundle::build(feature_grid, grid, anchor, *dir_cfg, true);
      Eigen::MatrixXd empty_m;
      Eigen::VectorXd empty_v;
      st_dir = dir_trunk->prepare_fit(bundle_dir, y_raw, *dir_base_oob, empty_m, empty_m,
                                      empty_v, task_type, num_classes, *dir_cfg, dir_seed, sample_weight);
      if (has_ext_val && ext_val->dir_base_eta != nullptr) {
        dir_trunk->append_external_val(bundle_dir, st_dir, *ext_val->grid, ext_val->y_raw,
                                       *ext_val->dir_base_eta, empty_m, empty_m, empty_v);
      }
    }

    const bool parallel_within_fold = (N >= 100000);
    bool use_metal_res = false;
    bool use_metal_dir = false;
#ifdef TABWEAVE_USE_METAL
    {
      int n_tr_res = N - N / std::max(2, res_trunk.k_folds);
      use_metal_res = metal_backend::metal_should_use_trunk(n_tr_res, res_trunk.K, res_trunk.H, res_trunk.d_in, res_trunk.n_layers);
      if (has_dir) {
        int n_tr_dir = N - N / std::max(2, dir_trunk->k_folds);
        use_metal_dir = metal_backend::metal_should_use_trunk(n_tr_dir, dir_trunk->K, dir_trunk->H, dir_trunk->d_in, dir_trunk->n_layers);
      }
    }
#endif

    int host_threads = 1;
    bool in_omp_par = false;
#ifdef _OPENMP
    in_omp_par = (omp_in_parallel() != 0);
    if (!in_omp_par) host_threads = std::max(1, omp_get_max_threads());
#endif
    const bool can_spawn_threads = (host_threads >= 2) && !in_omp_par;
    const bool allow_overlap = can_spawn_threads && trunk_detail::overlap_env_enabled();
    const int p_cores = trunk_detail::apple_p_core_count();
    const int cpu_bg_threads = std::max(1, (p_cores > 0) ? std::min(p_cores, host_threads - 1) : (host_threads - 1));

    auto apply_f0_ucb_probe = [&](const ModulatedTrunk& tr, const InputBundle& bnd_tr,
                                  const FitState& st_tr, TrunkConfig& dyn_cfg, bool& skip_rest) {
      skip_rest = false;
      if (st_tr.k_act <= 1) return;
      const auto& va_use0 = st_tr.es_va_rows.empty() ? st_tr.va_rows[0] : st_tr.es_va_rows;
      const int nv0 = static_cast<int>(va_use0.size());
      if (nv0 < 16 || st_res.base_work.rows() != st_tr.base_work.rows()) return;

      if (tr.use_film_cfg && !tr.fold_trunks[0].active) {
        // Do not kill remaining folds based on a single damped fold 0; wait for multi-fold consensus
        return;
      }

      Eigen::MatrixXd fd0(nv0, tr.out_dim);
      if (tr.fold_trunks[0].active) {
        bool got_cached = false;
#ifdef TABWEAVE_USE_METAL
        if (st_tr.es_va_rows.empty() && !st_tr.cached_oof_ok.empty() && st_tr.cached_oof_ok[0] &&
            st_tr.cached_oof_delta[0].rows() == nv0 && st_tr.cached_oof_delta[0].cols() == tr.out_dim) {
          fd0 = st_tr.cached_oof_delta[0];
          got_cached = true;
        } else if (!st_tr.es_va_rows.empty() && !st_tr.cached_ext_ok.empty() && st_tr.cached_ext_ok[0] &&
                   st_tr.cached_ext_delta[0].rows() == nv0 && st_tr.cached_ext_delta[0].cols() == tr.out_dim) {
          fd0 = st_tr.cached_ext_delta[0];
          got_cached = true;
        }
#endif
        if (!got_cached) {
          tr.fold_trunks[0].eval_rows(bnd_tr.X_st_rm, bnd_tr.ple_m_rm, bnd_tr.ple_f_rm,
                                      bnd_tr.X_per_rm, bnd_tr.cat_b_rm, st_tr.C_ctx_rm,
                                      tr.ple_mean, tr.ple_mult, va_use0, fd0,
                                      nullptr, nullptr, nullptr, nullptr, nullptr);
        }
      } else {
        fd0.setZero();
      }
      Eigen::MatrixXd ref_va0(nv0, tr.out_dim), cand_va0(nv0, tr.out_dim);
      std::vector<double> y_va0(nv0), sw_va0;
      if (st_tr.sample_weight) sw_va0.resize(nv0);
      for (int k = 0; k < nv0; ++k) {
        int r = va_use0[k];
        y_va0[k] = st_tr.y_work[r];
        if (st_tr.sample_weight) sw_va0[k] = st_tr.sample_weight[r];
        ref_va0.row(k) = st_res.base_work.row(r);
        cand_va0.row(k) = st_tr.base_work.row(r) + fd0.row(k);
      }

      if (tr.use_film_cfg) {
        math::PairedOOFResult pr = math::eval_paired_oof_improvement(
            tr.task, nv0, tr.out_dim, ref_va0.data(), cand_va0.data(), y_va0.data(),
            1.0, 1.0, st_tr.sample_weight ? sw_va0.data() : nullptr);
        if (!std::isfinite(pr.se) || pr.se <= 1e-12) return;
        if (nv0 >= 40 && (pr.mean_d + 1.25 * pr.se <= 0.0)) {
          skip_rest = true;
          if (dyn_cfg.verbose >= 2) {
            math::log_line(dyn_cfg.log_fn,
                           "      [%s Fold-0 UCB] d=%.2e +/- %.2e (UCB=%.2e <= 0, nv0=%d) -> skipping remaining folds\n",
                           dyn_cfg.log_label ? dyn_cfg.log_label : "ResidualMLP",
                           pr.mean_d, pr.se, pr.mean_d + 1.25 * pr.se, nv0);
          }
        }
      } else if (dyn_cfg.two_cycle_cosine) {
        const double ucb_z = (N >= 15000) ? 1.96 : ((N >= 2500) ? 2.20 : 2.50);
        const double alphas[3] = {0.20, 0.45, 1.00};
        double best_ucb_skip = -1e30;
        double best_ucb_c2 = -1e30;
        math::PairedOOFResult best_pr{};
        bool any_finite = false;
        Eigen::MatrixXd blend_va0(nv0, tr.out_dim);
        for (int ai = 0; ai < 3; ++ai) {
          const double a = alphas[ai];
          if (a >= 0.999) {
            blend_va0 = cand_va0;
          } else {
            blend_va0 = (1.0 - a) * ref_va0 + a * cand_va0;
          }
          math::PairedOOFResult pr = math::eval_paired_oof_improvement(
              tr.task, nv0, tr.out_dim, ref_va0.data(), blend_va0.data(), y_va0.data(),
              1.0, 1.0, st_tr.sample_weight ? sw_va0.data() : nullptr);
          if (!std::isfinite(pr.se) || !std::isfinite(pr.mean_d)) continue;
          double u_skip = pr.mean_d + ucb_z * pr.se;
          double u_c2 = pr.mean_d + 0.85 * pr.se;
          if (!any_finite || u_skip > best_ucb_skip) {
            best_ucb_skip = u_skip;
            best_pr = pr;
          }
          if (!any_finite || u_c2 > best_ucb_c2) {
            best_ucb_c2 = u_c2;
          }
          any_finite = true;
        }
        if (!any_finite) return;
        if (nv0 >= 60 && best_ucb_skip < 0.0) {
          skip_rest = true;
          if (dyn_cfg.verbose >= 2) {
            math::log_line(dyn_cfg.log_fn,
                           "      [%s Fold-0 UCB] d=%.2e +/- %.2e (UCB=%.2e < 0, z=%.2f) -> skipping remaining folds\n",
                           dyn_cfg.log_label ? dyn_cfg.log_label : "DirectTabM",
                           best_pr.mean_d, best_pr.se, best_ucb_skip, ucb_z);
          }
        } else if (best_ucb_c2 < 0.0) {
          dyn_cfg.allow_cycle2 = false;
          if (dyn_cfg.verbose >= 2) {
            math::log_line(dyn_cfg.log_fn,
                           "      [%s Fold-0 UCB] d=%.2e +/- %.2e (UCB=%.2e < 0) -> disabling Cycle 2 polish\n",
                           dyn_cfg.log_label ? dyn_cfg.log_label : "DirectTabM",
                           best_pr.mean_d, best_pr.se, best_ucb_c2);
          }
        }
      }
    };

    auto run_seq_cpu = [&](ModulatedTrunk& tr, const InputBundle& bnd, const FitState& st, bool par_slices) {
      int n_act_so_far = 0;
      TrunkConfig dyn_cfg = st.cfg;
      const int k_run = std::clamp(st.k_act, 1, tr.k_folds);
      for (int f = 0; f < k_run; ++f) {
        if (dyn_cfg.has_deadline && f > 0 && std::chrono::steady_clock::now() >= dyn_cfg.deadline) break;
        TrunkConfig fold_cfg = dyn_cfg;
        if (fold_cfg.has_deadline) {
          auto now = std::chrono::steady_clock::now();
          int rem_folds = std::max(1, k_run - f);
          if (dyn_cfg.deadline > now) {
            fold_cfg.deadline = now + (dyn_cfg.deadline - now) / rem_folds;
          } else {
            fold_cfg.deadline = now;
          }
        }
        const auto& va_use = st.es_va_rows.empty() ? st.va_rows[f] : st.es_va_rows;
        auto t_f0 = std::chrono::steady_clock::now();
        tr.fold_trunks[f].train_fold(bnd.X_st_rm, bnd.ple_m_rm, bnd.ple_f_rm, bnd.X_per_rm, bnd.cat_b_rm, st.C_ctx_rm,
                                     tr.ple_mean, tr.ple_mult, st.y_work, st.base_work,
                                     st.tr_rows[f], va_use, tr.task, fold_cfg, st.eff_wd, st.huber_delta,
                                     st.out_lr_scale, st.seed + 1777 + f * 313, f, tr.y_std, par_slices,
                                     st.sample_weight, tr.n_cols, false);
        if (st.cfg.verbose >= 2) {
          double f_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_f0).count();
          double f_val = (tr.task == TaskType::Regression)
                             ? (std::sqrt(std::max(0.0, 2.0 * tr.fold_trunks[f].fold_best_val_loss)) * tr.y_std)
                             : tr.fold_trunks[f].fold_best_val_loss;
          math::log_line(st.cfg.log_fn,
                         "      [%s Fold %d/%d] live done (%.1fs) | best_ep=%d/%d/%d | active=%d | Val=%.6f\n",
                         st.cfg.log_label ? st.cfg.log_label : "ResidualMLP",
                         f + 1, tr.k_folds, f_sec, tr.fold_trunks[f].best_epoch,
                         tr.fold_trunks[f].ran_epochs, st.cfg.max_epochs,
                         tr.fold_trunks[f].active ? 1 : 0, f_val);
        }
        if (tr.fold_trunks[f].active) n_act_so_far++;
        if (tr.use_film_cfg && has_dir && f >= 1 && n_act_so_far == 0) {
          if (st.cfg.verbose >= 2 && f + 1 < k_run) {
            math::log_line(st.cfg.log_fn,
                           "      [%s] short-circuiting remaining %d folds (0/%d active)\n",
                           st.cfg.log_label ? st.cfg.log_label : "ResidualMLP",
                           k_run - 1 - f, f + 1);
          }
          break;
        }
        if (f == 0) {
          bool skip_rest = false;
          apply_f0_ucb_probe(tr, bnd, st, dyn_cfg, skip_rest);
          if (skip_rest) break;
        }
        int max_possible = n_act_so_far + (k_run - 1 - f);
        if (max_possible * 2 < k_run) break;
      }
    };

    struct FoldTask {
      ModulatedTrunk* trunk = nullptr;
      const InputBundle* bnd = nullptr;
      const FitState* st = nullptr;
      const TrunkConfig* cfg = nullptr;
      int f = 0;
    };
    auto run_cpu_tasks = [&](const std::vector<FoldTask>& tasks) {
      const int n_tasks = static_cast<int>(tasks.size());
      if (n_tasks == 0) return;
#ifdef _OPENMP
      const int n_thr_t = std::min(n_tasks, trunk_detail::trunk_omp_threads());
      const bool par = (omp_in_parallel() == 0) && (n_tasks >= 2) && (N >= 200) && (n_thr_t > 1);
#pragma omp parallel num_threads(n_thr_t) if (par)
#endif
      {
        trunk_detail::ScopedSingleThreadBlas blas_guard;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int ti = 0; ti < n_tasks; ++ti) {
          ModulatedTrunk* tr = tasks[ti].trunk;
          const InputBundle* bnd = tasks[ti].bnd;
          const FitState* st = tasks[ti].st;
          const TrunkConfig* fcfg = tasks[ti].cfg;
          int f = tasks[ti].f;
          if (fcfg->has_deadline && f > 0 && std::chrono::steady_clock::now() >= fcfg->deadline) continue;
          const auto& va_use = st->es_va_rows.empty() ? st->va_rows[f] : st->es_va_rows;
          tr->fold_trunks[f].train_fold(bnd->X_st_rm, bnd->ple_m_rm, bnd->ple_f_rm, bnd->X_per_rm, bnd->cat_b_rm, st->C_ctx_rm,
                                        tr->ple_mean, tr->ple_mult, st->y_work, st->base_work,
                                        st->tr_rows[f], va_use, tr->task, *fcfg, st->eff_wd, st->huber_delta,
                                        st->out_lr_scale, st->seed + 1777 + f * 313, f, tr->y_std, false,
                                        st->sample_weight, tr->n_cols, false);
        }
      }
    };

    auto run_single_cpu_trunk = [&](ModulatedTrunk& tr, const InputBundle& bnd, FitState& st, TrunkFitResult& out_tr) {
      if (parallel_within_fold) {
        run_seq_cpu(tr, bnd, st, true);
      } else {
        std::vector<FoldTask> stage_a;
        if (st.k_act >= 1) stage_a.push_back({&tr, &bnd, &st, &st.cfg, 0});
        if (N < 1000 && st.k_act >= 2 && tr.use_film_cfg && has_dir) {
          stage_a.push_back({&tr, &bnd, &st, &st.cfg, 1});
        }
        run_cpu_tasks(stage_a);

        TrunkConfig dyn_cfg = st.cfg;
        bool skip_rest = false;
        if (st.k_act >= 1) {
          if (N < 1000 && tr.use_film_cfg && has_dir && st.k_act >= 2 &&
              !tr.fold_trunks[0].active && !tr.fold_trunks[1].active) {
            skip_rest = true;
          } else {
            apply_f0_ucb_probe(tr, bnd, st, dyn_cfg, skip_rest);
          }
        }
        if (!skip_rest) {
          std::vector<FoldTask> stage_b;
          int start_f = (N < 1000 && st.k_act >= 2 && tr.use_film_cfg && has_dir) ? 2 : 1;
          for (int f = start_f; f < st.k_act; ++f) {
            stage_b.push_back({&tr, &bnd, &st, &dyn_cfg, f});
          }
          if (!stage_b.empty()) run_cpu_tasks(stage_b);
        }
      }
      out_tr = tr.finalize_fit(bnd, st, parallel_within_fold, psi0_anchor);
    };

#ifdef TABWEAVE_USE_METAL
    auto run_metal_trunk = [&](ModulatedTrunk& tr, const InputBundle& bnd, FitState& st,
                               TrunkFitResult& out_tr, std::vector<std::string>* log_sink) {
      // Build ONE shared immutable MetalDatasetHandle across all folds + finalize_fit + latent alignment
      std::unique_ptr<metal_backend::MetalDatasetHandle> shared_ds;
      if (metal_backend::metal_is_available() && !tr.fold_trunks.empty() && !st.y_work.empty()) {
        const int n_rows_tot = static_cast<int>(st.y_work.size());
        metal_backend::MetalTrunkSpec dspec = tr.fold_trunks[0].build_metal_spec(tr.task, n_rows_tot, 1, 1);
        metal_backend::MetalDatasetHostView mview;
        mview.X_st_rm = (dspec.d_static > 0) ? bnd.X_st_rm.data() : nullptr;
        mview.ple_m_rm = (dspec.n_ple > 0) ? bnd.ple_m_rm.data() : nullptr;
        mview.ple_f_rm = (dspec.n_ple > 0) ? bnd.ple_f_rm.data() : nullptr;
        mview.X_per_rm = (dspec.n_per > 0) ? bnd.X_per_rm.data() : nullptr;
        mview.cat_b_rm = (dspec.n_cat > 0) ? bnd.cat_b_rm.data() : nullptr;
        mview.C_ctx_rm = dspec.use_film ? st.C_ctx_rm.data() : nullptr;
        mview.ple_mean = (dspec.n_ple > 0) ? tr.ple_mean.data() : nullptr;
        mview.ple_mult = (dspec.n_ple > 0) ? tr.ple_mult.data() : nullptr;
        mview.y_work = st.y_work.data();
        mview.base_work_cm = st.base_work.data();
        mview.sample_weight = st.sample_weight;
        auto h = std::make_unique<metal_backend::MetalDatasetHandle>(dspec, mview);
        if (h->is_valid()) shared_ds = std::move(h);
      }

      const size_t h_pad_est = static_cast<size_t>((tr.H + 63) & ~63);
      const int max_b_est = std::min(N, std::max(24, st.cfg.batch_size));
      const size_t per_buf_bytes = static_cast<size_t>(tr.K) * static_cast<size_t>(max_b_est) * h_pad_est * sizeof(float);
      const size_t est_runner_bytes = per_buf_bytes * static_cast<size_t>(tr.n_layers >= 3 ? 20u : 14u);
      const bool allow_2q = can_spawn_threads && (shared_ds != nullptr) &&
                            (est_runner_bytes <= (2ULL << 30)) &&
                            (trunk_detail::metal_conc_folds_env() >= 2);

      auto run_one_metal_fold = [&](int f, const TrunkConfig& fold_cfg, bool ded_queue) {
        const auto& va_use = st.es_va_rows.empty() ? st.va_rows[f] : st.es_va_rows;
        bool oof_flag = false;
        bool ext_flag = false;
        SubTrunk::MetalPostEvalReq req;
        req.oof_rows = &st.va_rows[f];
        req.out_oof_delta = &st.cached_oof_delta[f];
        req.out_oof_sigma = &st.cached_oof_sigma[f];
        req.out_oof_h_raw = &st.cached_oof_h_raw[f];
        req.oof_ok = &oof_flag;
        if (!st.es_va_rows.empty()) {
          req.ext_rows = &st.es_va_rows;
          req.out_ext_delta = &st.cached_ext_delta[f];
          req.ext_ok = &ext_flag;
        }
        auto t_f0 = std::chrono::steady_clock::now();
        tr.fold_trunks[f].train_fold(bnd.X_st_rm, bnd.ple_m_rm, bnd.ple_f_rm, bnd.X_per_rm, bnd.cat_b_rm, st.C_ctx_rm,
                                     tr.ple_mean, tr.ple_mult, st.y_work, st.base_work,
                                     st.tr_rows[f], va_use, tr.task, fold_cfg, st.eff_wd, st.huber_delta,
                                     st.out_lr_scale, st.seed + 1777 + f * 313, f, tr.y_std, false,
                                     st.sample_weight, tr.n_cols, true,
                                     shared_ds.get(), ded_queue, &req);
        st.cached_oof_ok[f] = oof_flag ? 1 : 0;
        st.cached_ext_ok[f] = ext_flag ? 1 : 0;
        if (fold_cfg.verbose >= 2) {
          double f_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_f0).count();
          double f_val = (tr.task == TaskType::Regression)
                             ? (std::sqrt(std::max(0.0, 2.0 * tr.fold_trunks[f].fold_best_val_loss)) * tr.y_std)
                             : tr.fold_trunks[f].fold_best_val_loss;
          math::log_line(fold_cfg.log_fn,
                         "      [%s Fold %d/%d] live done (%.1fs) | best_ep=%d/%d/%d | active=%d | Val=%.6f\n",
                         fold_cfg.log_label ? fold_cfg.log_label : "ResidualMLP",
                         f + 1, tr.k_folds, f_sec, tr.fold_trunks[f].best_epoch,
                         tr.fold_trunks[f].ran_epochs, fold_cfg.max_epochs,
                         tr.fold_trunks[f].active ? 1 : 0, f_val);
        }
      };

      int n_act_so_far = 0;
      TrunkConfig dyn_cfg = st.cfg;
      const int k_run = std::clamp(st.k_act, 1, tr.k_folds);
      int f = 0;
      while (f < k_run) {
        if (dyn_cfg.has_deadline && f > 0 && std::chrono::steady_clock::now() >= dyn_cfg.deadline) break;

        // Multi-queue 2-fold concurrency after Fold-0 UCB when neither short-circuit nor active-majority can cut mid-wave
        const bool can_wave2 =
            allow_2q && (f >= 1) && (f + 1 < k_run) &&
            !(tr.use_film_cfg && has_dir && n_act_so_far == 0) &&
            ((n_act_so_far + (k_run - 1 - f)) * 2 >= k_run);

        if (can_wave2) {
          TrunkConfig fcfg0 = dyn_cfg;
          TrunkConfig fcfg1 = dyn_cfg;
          if (dyn_cfg.has_deadline) {
            auto now = std::chrono::steady_clock::now();
            int rem_waves = std::max(1, (k_run - f + 1) / 2);
            auto wave_dl = (dyn_cfg.deadline > now) ? (now + (dyn_cfg.deadline - now) / rem_waves) : now;
            fcfg0.deadline = wave_dl;
            fcfg1.deadline = wave_dl;
          }
          std::vector<std::string> logs0, logs1;
          fcfg0.log_fn = trunk_detail::ScopedThreadLogCapture::sink;
          fcfg1.log_fn = trunk_detail::ScopedThreadLogCapture::sink;
          std::exception_ptr exc1 = nullptr;
          std::thread t1([&]() {
            try {
              math::ScopedDisableOmp no_omp1;
              trunk_detail::ScopedThreadLogCapture cap1(logs1, false);
              run_one_metal_fold(f + 1, fcfg1, true);
            } catch (...) {
              exc1 = std::current_exception();
            }
          });
          std::exception_ptr exc0 = nullptr;
          try {
            math::ScopedDisableOmp no_omp0;
            trunk_detail::ScopedThreadLogCapture cap0(logs0, false);
            run_one_metal_fold(f, fcfg0, true);
          } catch (...) {
            exc0 = std::current_exception();
          }
          t1.join();
          if (exc0) std::rethrow_exception(exc0);
          if (exc1) std::rethrow_exception(exc1);

          if (log_sink) {
            log_sink->insert(log_sink->end(), logs0.begin(), logs0.end());
            log_sink->insert(log_sink->end(), logs1.begin(), logs1.end());
          } else {
            trunk_detail::ScopedThreadLogCapture::flush_to(logs0, st.cfg.log_fn);
            trunk_detail::ScopedThreadLogCapture::flush_to(logs1, st.cfg.log_fn);
          }

          bool stop_after_wave = false;
          for (int fi = f; fi <= f + 1; ++fi) {
            if (tr.fold_trunks[fi].active) n_act_so_far++;
            if (tr.use_film_cfg && has_dir && fi >= 1 && n_act_so_far == 0) {
              if (st.cfg.verbose >= 2 && fi + 1 < k_run) {
                math::log_line(st.cfg.log_fn,
                               "      [%s] short-circuiting remaining %d folds (0/%d active)\n",
                               st.cfg.log_label ? st.cfg.log_label : "ResidualMLP",
                               k_run - 1 - fi, fi + 1);
              }
              stop_after_wave = true;
              break;
            }
            int max_possible = n_act_so_far + (k_run - 1 - fi);
            if (max_possible * 2 < k_run) {
              stop_after_wave = true;
              break;
            }
          }
          if (stop_after_wave) break;
          f += 2;
        } else {
          TrunkConfig fold_cfg = dyn_cfg;
          if (fold_cfg.has_deadline) {
            auto now = std::chrono::steady_clock::now();
            int rem_folds = std::max(1, k_run - f);
            fold_cfg.deadline = (dyn_cfg.deadline > now) ? (now + (dyn_cfg.deadline - now) / rem_folds) : now;
          }
          run_one_metal_fold(f, fold_cfg, false);
          if (tr.fold_trunks[f].active) n_act_so_far++;
          if (tr.use_film_cfg && has_dir && f >= 1 && n_act_so_far == 0) {
            if (st.cfg.verbose >= 2 && f + 1 < k_run) {
              math::log_line(st.cfg.log_fn,
                             "      [%s] short-circuiting remaining %d folds (0/%d active)\n",
                             st.cfg.log_label ? st.cfg.log_label : "ResidualMLP",
                             k_run - 1 - f, f + 1);
            }
            break;
          }
          if (f == 0) {
            bool skip_rest = false;
            apply_f0_ucb_probe(tr, bnd, st, dyn_cfg, skip_rest);
            if (skip_rest) break;
          }
          int max_possible = n_act_so_far + (k_run - 1 - f);
          if (max_possible * 2 < k_run) break;
          f += 1;
        }
      }

      out_tr = tr.finalize_fit(bnd, st, parallel_within_fold, psi0_anchor, shared_ds.get());
    };
#endif

#ifdef TABWEAVE_USE_METAL
    if (has_dir && use_metal_dir && !use_metal_res) {
      // Flagship hybrid case: Main thread runs CPU OpenMP work (ResidualMLP -> ObliviousTable),
      // while metal_worker drives Metal DirectTabM with libomp disabled.
      if (allow_overlap) {
        std::vector<std::string> dir_logs;
        math::LogFn orig_dir_log = st_dir.cfg.log_fn;
        st_dir.cfg.log_fn = trunk_detail::ScopedThreadLogCapture::sink;
        std::exception_ptr mtl_exc = nullptr;
        std::thread metal_worker([&]() {
          try {
            math::ScopedDisableOmp no_omp;
            trunk_detail::ScopedThreadLogCapture cap_dir(dir_logs, false);
            if (!(dir_cfg->has_deadline && std::chrono::steady_clock::now() >= dir_cfg->deadline)) {
              run_metal_trunk(*dir_trunk, bundle_dir, st_dir, *out_dir, &dir_logs);
            } else {
              *out_dir = dir_trunk->finalize_fit(bundle_dir, st_dir, parallel_within_fold, psi0_anchor, nullptr);
            }
          } catch (...) {
            mtl_exc = std::current_exception();
          }
        });
        bool ran_bg_local = false;
        std::exception_ptr main_exc = nullptr;
        try {
          math::OmpThreadsGuard cpu_omp(cpu_bg_threads);
          run_single_cpu_trunk(res_trunk, bundle_res, st_res, out_res);
          if (bg_cpu_task) {
            bg_cpu_task();
            ran_bg_local = true;
          }
        } catch (...) {
          main_exc = std::current_exception();
        }
        metal_worker.join();
        st_dir.cfg.log_fn = orig_dir_log;
        trunk_detail::ScopedThreadLogCapture::flush_to(dir_logs, orig_dir_log);
        if (bg_task_ran) *bg_task_ran = ran_bg_local;
        if (main_exc) std::rethrow_exception(main_exc);
        if (mtl_exc) std::rethrow_exception(mtl_exc);
      } else {
        run_single_cpu_trunk(res_trunk, bundle_res, st_res, out_res);
        if (!(dir_cfg->has_deadline && std::chrono::steady_clock::now() >= dir_cfg->deadline)) {
          run_metal_trunk(*dir_trunk, bundle_dir, st_dir, *out_dir, nullptr);
        } else {
          *out_dir = dir_trunk->finalize_fit(bundle_dir, st_dir, parallel_within_fold, psi0_anchor, nullptr);
        }
      }
      return;
    }

    if (use_metal_res && (!has_dir || use_metal_dir)) {
      // Both trunks (or single trunk) on Metal GPU: Main thread runs CPU OpenMP bg_cpu_task (ObliviousTable),
      // while metal_worker drives Metal trunk(s) with libomp disabled.
      if (allow_overlap && bg_cpu_task) {
        std::vector<std::string> res_logs, dir_logs;
        math::LogFn orig_res_log = st_res.cfg.log_fn;
        math::LogFn orig_dir_log = has_dir ? st_dir.cfg.log_fn : nullptr;
        st_res.cfg.log_fn = trunk_detail::ScopedThreadLogCapture::sink;
        if (has_dir) st_dir.cfg.log_fn = trunk_detail::ScopedThreadLogCapture::sink;
        std::exception_ptr mtl_exc = nullptr;
        std::thread metal_worker([&]() {
          try {
            math::ScopedDisableOmp no_omp;
            {
              trunk_detail::ScopedThreadLogCapture cap_res(res_logs, false);
              run_metal_trunk(res_trunk, bundle_res, st_res, out_res, &res_logs);
            }
            if (has_dir) {
              trunk_detail::ScopedThreadLogCapture cap_dir(dir_logs, false);
              if (!(dir_cfg->has_deadline && std::chrono::steady_clock::now() >= dir_cfg->deadline)) {
                run_metal_trunk(*dir_trunk, bundle_dir, st_dir, *out_dir, &dir_logs);
              } else {
                *out_dir = dir_trunk->finalize_fit(bundle_dir, st_dir, parallel_within_fold, psi0_anchor, nullptr);
              }
            }
          } catch (...) {
            mtl_exc = std::current_exception();
          }
        });
        bool ran_bg_local = false;
        std::exception_ptr main_exc = nullptr;
        try {
          math::OmpThreadsGuard cpu_omp(cpu_bg_threads);
          bg_cpu_task();
          ran_bg_local = true;
        } catch (...) {
          main_exc = std::current_exception();
        }
        metal_worker.join();
        st_res.cfg.log_fn = orig_res_log;
        if (has_dir) st_dir.cfg.log_fn = orig_dir_log;
        trunk_detail::ScopedThreadLogCapture::flush_to(res_logs, orig_res_log);
        if (has_dir) trunk_detail::ScopedThreadLogCapture::flush_to(dir_logs, orig_dir_log);
        if (bg_task_ran) *bg_task_ran = ran_bg_local;
        if (main_exc) std::rethrow_exception(main_exc);
        if (mtl_exc) std::rethrow_exception(mtl_exc);
      } else {
        run_metal_trunk(res_trunk, bundle_res, st_res, out_res, nullptr);
        if (has_dir) {
          if (!(dir_cfg->has_deadline && std::chrono::steady_clock::now() >= dir_cfg->deadline)) {
            run_metal_trunk(*dir_trunk, bundle_dir, st_dir, *out_dir, nullptr);
          } else {
            *out_dir = dir_trunk->finalize_fit(bundle_dir, st_dir, parallel_within_fold, psi0_anchor, nullptr);
          }
        }
      }
      return;
    }

    if (use_metal_res && has_dir && !use_metal_dir) {
      // Symmetric hybrid case: Main thread runs CPU OpenMP DirectTabM -> ObliviousTable,
      // while metal_worker drives Metal ResidualMLP with libomp disabled.
      if (allow_overlap) {
        std::vector<std::string> res_logs, dir_logs;
        math::LogFn orig_res_log = st_res.cfg.log_fn;
        math::LogFn orig_dir_log = st_dir.cfg.log_fn;
        st_res.cfg.log_fn = trunk_detail::ScopedThreadLogCapture::sink;
        st_dir.cfg.log_fn = trunk_detail::ScopedThreadLogCapture::sink;
        std::exception_ptr mtl_exc = nullptr;
        std::thread metal_worker([&]() {
          try {
            math::ScopedDisableOmp no_omp;
            trunk_detail::ScopedThreadLogCapture cap_res(res_logs, false);
            run_metal_trunk(res_trunk, bundle_res, st_res, out_res, &res_logs);
          } catch (...) {
            mtl_exc = std::current_exception();
          }
        });
        bool ran_bg_local = false;
        std::exception_ptr main_exc = nullptr;
        try {
          math::OmpThreadsGuard cpu_omp(cpu_bg_threads);
          {
            trunk_detail::ScopedThreadLogCapture cap_dir(dir_logs, true);
            if (!(dir_cfg->has_deadline && std::chrono::steady_clock::now() >= dir_cfg->deadline)) {
              run_single_cpu_trunk(*dir_trunk, bundle_dir, st_dir, *out_dir);
            } else {
              *out_dir = dir_trunk->finalize_fit(bundle_dir, st_dir, parallel_within_fold, psi0_anchor, nullptr);
            }
          }
          if (bg_cpu_task) {
            bg_cpu_task();
            ran_bg_local = true;
          }
        } catch (...) {
          main_exc = std::current_exception();
        }
        metal_worker.join();
        st_res.cfg.log_fn = orig_res_log;
        st_dir.cfg.log_fn = orig_dir_log;
        trunk_detail::ScopedThreadLogCapture::flush_to(res_logs, orig_res_log);
        trunk_detail::ScopedThreadLogCapture::flush_to(dir_logs, orig_dir_log);
        if (bg_task_ran) *bg_task_ran = ran_bg_local;
        if (main_exc) std::rethrow_exception(main_exc);
        if (mtl_exc) std::rethrow_exception(mtl_exc);
      } else {
        run_metal_trunk(res_trunk, bundle_res, st_res, out_res, nullptr);
        if (!(dir_cfg->has_deadline && std::chrono::steady_clock::now() >= dir_cfg->deadline)) {
          run_single_cpu_trunk(*dir_trunk, bundle_dir, st_dir, *out_dir);
        } else {
          *out_dir = dir_trunk->finalize_fit(bundle_dir, st_dir, parallel_within_fold, psi0_anchor, nullptr);
        }
      }
      return;
    }
#else
    (void)bg_cpu_task;
    (void)allow_overlap;
    (void)cpu_bg_threads;
#endif

    // Pure CPU path for all trunks (exact original behavior)
    if (parallel_within_fold) {
      run_seq_cpu(res_trunk, bundle_res, st_res, true);
      if (has_dir && !(dir_cfg->has_deadline && std::chrono::steady_clock::now() >= dir_cfg->deadline)) {
        run_seq_cpu(*dir_trunk, bundle_dir, st_dir, true);
      }
    } else {
      std::vector<FoldTask> stage_a;
      if (st_res.k_act >= 1) stage_a.push_back({&res_trunk, &bundle_res, &st_res, &st_res.cfg, 0});
      if (N < 1000 && st_res.k_act >= 2 && res_trunk.use_film_cfg && has_dir) {
        stage_a.push_back({&res_trunk, &bundle_res, &st_res, &st_res.cfg, 1});
      }
      if (has_dir && st_dir.k_act >= 1) {
        stage_a.push_back({dir_trunk, &bundle_dir, &st_dir, &st_dir.cfg, 0});
      }
      run_cpu_tasks(stage_a);

      TrunkConfig dyn_cfg_res = st_res.cfg;
      bool skip_res_rest = false;
      if (st_res.k_act >= 1) {
        if (N < 1000 && res_trunk.use_film_cfg && has_dir && st_res.k_act >= 2 &&
            !res_trunk.fold_trunks[0].active && !res_trunk.fold_trunks[1].active) {
          skip_res_rest = true;
        } else {
          apply_f0_ucb_probe(res_trunk, bundle_res, st_res, dyn_cfg_res, skip_res_rest);
        }
      }
      TrunkConfig dyn_cfg_dir = st_dir.cfg;
      bool skip_dir_rest = false;
      if (has_dir && st_dir.k_act >= 1) {
        apply_f0_ucb_probe(*dir_trunk, bundle_dir, st_dir, dyn_cfg_dir, skip_dir_rest);
      }

      std::vector<FoldTask> stage_b;
      if (!skip_res_rest) {
        int start_f = (N < 1000 && st_res.k_act >= 2 && res_trunk.use_film_cfg && has_dir) ? 2 : 1;
        for (int f = start_f; f < st_res.k_act; ++f) {
          stage_b.push_back({&res_trunk, &bundle_res, &st_res, &dyn_cfg_res, f});
        }
      }
      if (has_dir && !skip_dir_rest) {
        for (int f = 1; f < st_dir.k_act; ++f) {
          stage_b.push_back({dir_trunk, &bundle_dir, &st_dir, &dyn_cfg_dir, f});
        }
      }
      if (!stage_b.empty()) run_cpu_tasks(stage_b);
    }

    out_res = res_trunk.finalize_fit(bundle_res, st_res, parallel_within_fold, psi0_anchor);
    if (has_dir) {
      *out_dir = dir_trunk->finalize_fit(bundle_dir, st_dir, parallel_within_fold, psi0_anchor);
    }
  }

  bool will_use_metal_predict(int N) const noexcept {
#ifdef TABWEAVE_USE_METAL
    if (N <= 0 || !active_model || fold_trunks.empty()) return false;
    const int mmode = metal_backend::metal_env_mode();
    if (mmode == 0 || !metal_backend::metal_is_available()) return false;
    return (mmode == 2 || N >= 4096 || (static_cast<long long>(N) * K * H >= 2000000LL));
#else
    (void)N;
    return false;
#endif
  }

  void predict_delta(const EncodedGrid& grid,
                     const Eigen::MatrixXd& u_pool,
                     const Eigen::MatrixXd& tree_delta_eta,
                     const Eigen::VectorXd& tree_std,
                     Eigen::MatrixXd& delta_eta_out,
                     Eigen::MatrixXd* psi_nn_out = nullptr,
                     Eigen::VectorXd* sigma_nn_out = nullptr) const {
    int N = grid.n_rows;
    delta_eta_out = Eigen::MatrixXd::Zero(N, out_dim);
    if (psi_nn_out) *psi_nn_out = Eigen::MatrixXd::Zero(N, q_nn);
    if (sigma_nn_out) *sigma_nn_out = Eigen::VectorXd::Zero(N);
    if (N <= 0 || !active_model || fold_trunks.empty()) return;

    int n_act = 0;
    for (int f = 0; f < k_folds; ++f) {
      if (fold_trunks[f].active) n_act++;
    }
    if (n_act <= 0) return;

    RowMatXf C_ctx_rm;
    if (use_film_cfg) {
      Eigen::MatrixXf C_ctx = build_context(u_pool, tree_delta_eta, tree_std, true);
      C_ctx_rm = transpose_to_rowmajor(C_ctx);
    }
    Eigen::MatrixXf X_st = build_static_inputs(grid, true, false);
    RowMatXf X_st_rm = transpose_to_rowmajor(X_st);
    X_st.resize(0, 0);
    RowMatU8 ple_m_rm;
    RowMatXf ple_f_rm;
    build_ple_coords(grid, ple_m_rm, ple_f_rm);
    int n_per = static_cast<int>(per_cols.size());
    RowMatXf X_per_rm(N, n_per);
    if (n_per > 0) {
      Eigen::MatrixXf X_per(N, n_per);
      const bool has_qn = (static_cast<int>(qnorm_col_nbins.size()) == n_cols);
      for (int u = 0; u < n_per; ++u) {
        int j = per_cols[u];
        float* dst = X_per.col(u).data();
        if (has_qn && qnorm_col_nbins[j] > 0) {
          for (int i = 0; i < N; ++i) dst[i] = eval_qnorm_col(grid, j, i);
        } else {
          const float* zc = grid.z_soft.col(j).data();
          std::memcpy(dst, zc, static_cast<size_t>(N) * sizeof(float));
        }
      }
      X_per_rm = transpose_to_rowmajor(X_per);
    }
    RowMatU16 cat_b_rm = build_cat_bins(grid);

    std::vector<int> empty_rows;
    std::vector<Eigen::MatrixXd> fd_folds(k_folds);
    std::vector<Eigen::MatrixXd> z_folds(k_folds);
    std::vector<Eigen::VectorXd> s_folds(k_folds);
    bool need_z = (psi_nn_out != nullptr) &&
                  (static_cast<int>(fold_P_nn.size()) == k_folds) &&
                  (static_cast<int>(fold_h_mean.size()) == k_folds);
    bool need_s = (sigma_nn_out != nullptr);
    for (int f = 0; f < k_folds; ++f) {
      if (fold_trunks[f].active) {
        fd_folds[f] = Eigen::MatrixXd::Zero(N, out_dim);
        if (need_z) z_folds[f] = Eigen::MatrixXd::Zero(N, q_nn);
        if (need_s) s_folds[f] = Eigen::VectorXd::Zero(N);
      }
    }

    bool used_metal_pred = false;
#ifdef TABWEAVE_USE_METAL
    if (will_use_metal_predict(N)) {
      int f0 = -1;
      for (int f = 0; f < k_folds; ++f) {
        if (fold_trunks[f].active) { f0 = f; break; }
      }
      if (f0 >= 0) {
        const size_t h_pad_est = static_cast<size_t>((H + 63) & ~63);
        const int max_ch_mem = static_cast<int>(std::max<size_t>(
            256u, (64ULL * 1024ULL * 1024ULL) / std::max<size_t>(1u, static_cast<size_t>(K) * h_pad_est)));
        const int eval_chunk = std::min({N, 4096, max_ch_mem});
        metal_backend::MetalTrunkSpec mspec = fold_trunks[f0].build_metal_spec(task, N, 1, eval_chunk);
        mspec.eval_only = true;
        mspec.dedicated_queue = true;
        metal_backend::MetalParamLayout mlay = metal_backend::MetalParamLayout::build(mspec, 1.0);
        metal_backend::MetalDatasetHostView mview;
        mview.X_st_rm = (mspec.d_static > 0) ? X_st_rm.data() : nullptr;
        mview.ple_m_rm = (mspec.n_ple > 0) ? ple_m_rm.data() : nullptr;
        mview.ple_f_rm = (mspec.n_ple > 0) ? ple_f_rm.data() : nullptr;
        mview.X_per_rm = (mspec.n_per > 0) ? X_per_rm.data() : nullptr;
        mview.cat_b_rm = (mspec.n_cat > 0) ? cat_b_rm.data() : nullptr;
        mview.C_ctx_rm = mspec.use_film ? C_ctx_rm.data() : nullptr;
        mview.ple_mean = (mspec.n_ple > 0) ? ple_mean.data() : nullptr;
        mview.ple_mult = (mspec.n_ple > 0) ? ple_mult.data() : nullptr;

        metal_backend::MetalTrunkRunner mrunner(mspec, mlay, mview);
        if (mrunner.is_valid()) {
          std::vector<float> flat_w;
          for (int f = 0; f < k_folds; ++f) {
            if (!fold_trunks[f].active) continue;
            fold_trunks[f].pack_to_metal_flat(mlay, flat_w);
            mrunner.set_theta(flat_w.data());
            mrunner.set_bma(fold_trunks[f].use_bma, fold_trunks[f].ts_beta, fold_trunks[f].bma_prior);
            const bool z_ok_f = need_z && q_nn > 0 &&
                                fold_P_nn[f].rows() == H && fold_P_nn[f].cols() == q_nn &&
                                fold_h_mean[f].size() == H;
            mrunner.eval_rows_ext(
                nullptr, N, false,
                fd_folds[f].data(), N,
                need_s ? s_folds[f].data() : nullptr,
                nullptr, 0,
                z_ok_f ? fold_P_nn[f].data() : nullptr,
                z_ok_f ? fold_h_mean[f].data() : nullptr,
                z_ok_f ? z_folds[f].data() : nullptr, N,
                z_ok_f ? q_nn : 0);
          }
          used_metal_pred = true;
        }
      }
    }
#endif

    if (!used_metal_pred) {
      const bool parallel_within_fold = (N >= 12000);
      auto eval_pd_fold = [&](int f) {
        if (fold_trunks[f].active) {
          fold_trunks[f].eval_rows(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm,
                                   ple_mean, ple_mult, empty_rows, fd_folds[f],
                                   need_z ? &fold_P_nn[f] : nullptr,
                                   need_z ? &fold_h_mean[f] : nullptr,
                                   need_z ? &z_folds[f] : nullptr,
                                   nullptr,
                                   need_s ? &s_folds[f] : nullptr);
        }
      };
#ifdef _OPENMP
      const int n_thr_pd = std::min(k_folds, trunk_detail::trunk_omp_threads());
      const bool par_pd = !math::is_omp_disabled() && !parallel_within_fold && k_folds >= 2 && N >= 200 &&
                          n_thr_pd > 1 && (omp_in_parallel() == 0);
      if (par_pd) {
#pragma omp parallel num_threads(n_thr_pd)
        {
          trunk_detail::ScopedSingleThreadBlas blas_guard;
#pragma omp for schedule(dynamic, 1)
          for (int f = 0; f < k_folds; ++f) eval_pd_fold(f);
        }
      } else
#endif
      {
        trunk_detail::ScopedSingleThreadBlas blas_guard;
        for (int f = 0; f < k_folds; ++f) eval_pd_fold(f);
      }
    }

    const double inv_act = 1.0 / static_cast<double>(n_act);
    Eigen::MatrixXd Z_sum;
    if (need_z) Z_sum = Eigen::MatrixXd::Zero(N, q_nn);
    const bool use_fold_bma = (!use_film_cfg && task != TaskType::Regression &&
                               static_cast<int>(bma_prior.size()) >= out_dim);
    if (use_fold_bma && out_dim == 1) {
      const double p0 = static_cast<double>(bma_prior[0]);
      for (int i = 0; i < N; ++i) {
        double sp = 0.0;
        for (int f = 0; f < k_folds; ++f) {
          if (!fold_trunks[f].active) continue;
          double zc = std::clamp(p0 + fd_folds[f](i, 0), -30.0, 30.0);
          sp += 1.0 / (1.0 + std::exp(-zc));
        }
        double pb = std::clamp(sp * inv_act, 1e-7, 1.0 - 1e-7);
        delta_eta_out(i, 0) = std::log(pb / (1.0 - pb)) - p0;
      }
      for (int f = 0; f < k_folds; ++f) {
        if (!fold_trunks[f].active) continue;
        if (need_z) Z_sum.noalias() += inv_act * z_folds[f];
        if (need_s) sigma_nn_out->noalias() += inv_act * s_folds[f];
      }
    } else if (use_fold_bma && out_dim >= 2) {
      std::vector<double> psum(out_dim, 0.0), zrow(out_dim, 0.0);
      for (int i = 0; i < N; ++i) {
        std::fill(psum.begin(), psum.end(), 0.0);
        for (int f = 0; f < k_folds; ++f) {
          if (!fold_trunks[f].active) continue;
          double mz = -1e300;
          for (int oc = 0; oc < out_dim; ++oc) {
            double z = static_cast<double>(bma_prior[oc]) + fd_folds[f](i, oc);
            zrow[oc] = z;
            if (z > mz) mz = z;
          }
          double se = 0.0;
          for (int oc = 0; oc < out_dim; ++oc) {
            double ev = std::exp(std::clamp(zrow[oc] - mz, -60.0, 0.0));
            zrow[oc] = ev;
            se += ev;
          }
          double inv_se = 1.0 / std::max(1e-300, se);
          for (int oc = 0; oc < out_dim; ++oc) psum[oc] += zrow[oc] * inv_se;
        }
        double lmean = 0.0;
        for (int oc = 0; oc < out_dim; ++oc) {
          double lv = std::log(std::clamp(psum[oc] * inv_act, 1e-7, 1.0));
          psum[oc] = lv;
          lmean += lv;
        }
        lmean /= static_cast<double>(out_dim);
        for (int oc = 0; oc < out_dim; ++oc) {
          delta_eta_out(i, oc) = (psum[oc] - lmean) - static_cast<double>(bma_prior[oc]);
        }
      }
      for (int f = 0; f < k_folds; ++f) {
        if (!fold_trunks[f].active) continue;
        if (need_z) Z_sum.noalias() += inv_act * z_folds[f];
        if (need_s) sigma_nn_out->noalias() += inv_act * s_folds[f];
      }
    } else {
      for (int f = 0; f < k_folds; ++f) {
        if (!fold_trunks[f].active) continue;
        delta_eta_out.noalias() += inv_act * fd_folds[f];
        if (need_z) Z_sum.noalias() += inv_act * z_folds[f];
        if (need_s) sigma_nn_out->noalias() += inv_act * s_folds[f];
      }
    }

    if (task == TaskType::Regression) {
      delta_eta_out *= y_std;
      if (need_s) *sigma_nn_out *= y_std;
    }
    if (need_z) {
      for (int m = 0; m < q_nn; ++m) {
        double mu = psi_nn_mean(m);
        double inv_s = psi_nn_inv_std(m);
        for (int i = 0; i < N; ++i) {
          (*psi_nn_out)(i, m) = math::soft_clip((Z_sum(i, m) - mu) * inv_s, 6.0);
        }
      }
    }
  }

private:
  Eigen::MatrixXd fit_and_project_neural_latent(const RowMatXf& X_st_rm,
                                                const RowMatU8& ple_m_rm,
                                                const RowMatXf& ple_f_rm,
                                                const RowMatXf& X_per_rm,
                                                const RowMatU16& cat_b_rm,
                                                const RowMatXf& C_ctx_rm,
                                                const std::vector<std::vector<int>>& va_rows,
                                                const std::vector<Eigen::MatrixXd>& fh_va,
                                                bool parallel_within_fold,
                                                const Eigen::MatrixXd* psi0_anchor = nullptr
#ifdef TABWEAVE_USE_METAL
                                                , metal_backend::MetalTrunkRunner* eval_mrunner = nullptr,
                                                const metal_backend::MetalParamLayout* eval_mlay = nullptr
#endif
  ) {
    int N = static_cast<int>(X_st_rm.rows());
    q_nn = 4;
    fold_P_nn.assign(k_folds, Eigen::MatrixXd::Zero(H, q_nn));
    fold_h_mean.assign(k_folds, Eigen::VectorXd::Zero(H));
    psi_nn_mean = Eigen::VectorXd::Zero(q_nn);
    psi_nn_inv_std = Eigen::VectorXd::Ones(q_nn);
    Eigen::MatrixXd Z_oob = Eigen::MatrixXd::Zero(N, q_nn);
    if (N < 8 || H <= 0) return Z_oob;

    int f0 = -1;
    for (int f = 0; f < k_folds; ++f) {
      if (fold_trunks[f].active) { f0 = f; break; }
    }
    if (f0 < 0) return Z_oob;

    const int N_s = std::min(N, 4096);
    std::vector<int> align_rows(N_s);
    for (int k = 0; k < N_s; ++k) {
      align_rows[k] = static_cast<int>((static_cast<long long>(k) * N) / N_s);
    }

    std::vector<Eigen::MatrixXd> fd_align(k_folds);
    std::vector<Eigen::MatrixXd> fh_align(k_folds);
    for (int f = 0; f < k_folds; ++f) {
      if (fold_trunks[f].active) {
        fd_align[f].resize(N_s, out_dim);
        fh_align[f].resize(N_s, H);
      }
    }

    bool align_eval_metal = false;
#ifdef TABWEAVE_USE_METAL
    if (eval_mrunner && eval_mrunner->is_valid() && eval_mlay) {
      std::vector<float> flat_al;
      for (int f = 0; f < k_folds; ++f) {
        if (!fold_trunks[f].active) continue;
        fold_trunks[f].pack_to_metal_flat(*eval_mlay, flat_al);
        eval_mrunner->set_theta(flat_al.data());
        eval_mrunner->eval_rows_ext(
            align_rows.data(), N_s, false,
            fd_align[f].data(), N_s,
            nullptr,
            fh_align[f].data(), N_s);
      }
      align_eval_metal = true;
    }
#endif
    if (!align_eval_metal) {
      auto eval_al_fold = [&](int f) {
        if (!fold_trunks[f].active) return;
        fold_trunks[f].eval_rows(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm,
                                 ple_mean, ple_mult, align_rows, fd_align[f],
                                 nullptr, nullptr, nullptr, &fh_align[f]);
      };
#ifdef _OPENMP
      const int n_thr_al = std::min(k_folds, trunk_detail::trunk_omp_threads());
      const bool par_al = !math::is_omp_disabled() && !parallel_within_fold && k_folds >= 2 && N_s >= 200 &&
                          n_thr_al > 1 && (omp_in_parallel() == 0);
      if (par_al) {
#pragma omp parallel num_threads(n_thr_al)
        {
          trunk_detail::ScopedSingleThreadBlas blas_guard;
#pragma omp for schedule(dynamic, 1)
          for (int f = 0; f < k_folds; ++f) eval_al_fold(f);
        }
      } else
#endif
      {
        trunk_detail::ScopedSingleThreadBlas blas_guard;
        for (int f = 0; f < k_folds; ++f) eval_al_fold(f);
      }
    }

    std::vector<Eigen::MatrixXd> Hc_align(k_folds);
    for (int f = 0; f < k_folds; ++f) {
      if (!fold_trunks[f].active) continue;
      fold_h_mean[f] = fh_align[f].colwise().mean();
      Hc_align[f] = fh_align[f].rowwise() - fold_h_mean[f].transpose();
    }

    const double inv_ns1 = 1.0 / static_cast<double>(std::max(1, N_s - 1));
    Eigen::MatrixXd Hc0_orth = Hc_align[f0];
    if (psi0_anchor != nullptr && psi0_anchor->cols() > 0 && psi0_anchor->rows() == N) {
      int q0 = static_cast<int>(psi0_anchor->cols());
      Eigen::MatrixXd P0(N_s, q0);
      for (int c = 0; c < q0; ++c) {
        for (int k = 0; k < N_s; ++k) P0(k, c) = (*psi0_anchor)(align_rows[k], c);
      }
      P0.rowwise() -= P0.colwise().mean();
      Eigen::MatrixXd G0 = P0.transpose() * P0;
      G0 += 1e-4 * Eigen::MatrixXd::Identity(q0, q0);
      Eigen::LDLT<Eigen::MatrixXd> ldlt0(G0);
      if (ldlt0.info() == Eigen::Success) {
        Eigen::MatrixXd proj = ldlt0.solve(P0.transpose() * Hc0_orth);
        Hc0_orth.noalias() -= P0 * proj;
      }
    }

    Eigen::MatrixXd Cov = Eigen::MatrixXd::Zero(H, H);
    math::gemm_f64_raw(true, false, H, H, N_s, Hc0_orth.data(), N_s, Hc0_orth.data(), N_s, Cov.data(), H, inv_ns1, 0.0);

    auto canonicalize_dir = [&](Eigen::VectorXd& vec, int filled_cols) {
      for (int prev = 0; prev < filled_cols; ++prev) {
        vec -= vec.dot(fold_P_nn[f0].col(prev)) * fold_P_nn[f0].col(prev);
      }
      double nrm = vec.norm();
      if (nrm <= 1e-10 || !std::isfinite(nrm)) return false;
      vec /= nrm;
      int r_max = 0;
      double ma = -1.0;
      for (int r = 0; r < H; ++r) {
        if (std::abs(vec(r)) > ma + 1e-15) { ma = std::abs(vec(r)); r_max = r; }
      }
      if (vec(r_max) < 0.0) vec = -vec;
      return true;
    };

    int filled = 0;
    // All-class regularized PLS/CCA across all out_dim outputs (F9)
    Eigen::MatrixXd Y_d = fd_align[f0].rowwise() - fd_align[f0].colwise().mean();
    Eigen::MatrixXd C_hy = Eigen::MatrixXd::Zero(H, out_dim);
    math::gemm_f64_raw(true, false, H, out_dim, N_s, Hc0_orth.data(), N_s, Y_d.data(), N_s, C_hy.data(), H, inv_ns1, 0.0);
    Eigen::MatrixXd A_r = Cov + 0.1 * Eigen::MatrixXd::Identity(H, H);
    Eigen::LDLT<Eigen::MatrixXd> ldlt_pls(A_r);
    if (ldlt_pls.info() == Eigen::Success) {
      Eigen::MatrixXd W_pls = ldlt_pls.solve(C_hy);
      Eigen::MatrixXd G_y = C_hy.transpose() * W_pls;
      G_y = 0.5 * (G_y + G_y.transpose());
      Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_y(G_y);
      int max_sup = std::min({out_dim, 3, H});
      if (es_y.info() == Eigen::Success) {
        double max_ev = std::max(0.0, es_y.eigenvalues()(out_dim - 1));
        for (int k = 0; k < max_sup && max_ev > 1e-12; ++k) {
          double ev = es_y.eigenvalues()(out_dim - 1 - k);
          if (ev <= 1e-10 * max_ev) break;
          Eigen::VectorXd u = W_pls * es_y.eigenvectors().col(out_dim - 1 - k);
          if (canonicalize_dir(u, filled)) {
            fold_P_nn[f0].col(filled++) = u;
          }
        }
      }
    }

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Cov);
    if (es.info() == Eigen::Success) {
      for (int k = 0; k < H && filled < q_nn; ++k) {
        Eigen::VectorXd vec = es.eigenvectors().col(H - 1 - k);
        if (canonicalize_dir(vec, filled)) {
          fold_P_nn[f0].col(filled++) = vec;
        }
      }
    }
    while (filled < q_nn) {
      Eigen::VectorXd ek = Eigen::VectorXd::Zero(H);
      ek(filled % H) = 1.0;
      if (!canonicalize_dir(ek, filled)) ek(filled % H) = 1.0;
      fold_P_nn[f0].col(filled++) = ek;
    }

    Eigen::MatrixXd Z_ref(N_s, q_nn);
    math::gemm_f64_raw(false, false, N_s, q_nn, H, Hc_align[f0].data(), N_s, fold_P_nn[f0].data(), H, Z_ref.data(), N_s, 1.0, 0.0);

    const double inv_ns = 1.0 / static_cast<double>(std::max(1, N_s));
    for (int f = 0; f < k_folds; ++f) {
      if (!fold_trunks[f].active || f == f0) continue;
      Eigen::MatrixXd Cov_f = Eigen::MatrixXd::Zero(H, H);
      math::gemm_f64_raw(true, false, H, H, N_s, Hc_align[f].data(), N_s, Hc_align[f].data(), N_s, Cov_f.data(), H, inv_ns, 0.0);
      Cov_f += 1e-2 * Eigen::MatrixXd::Identity(H, H);
      Eigen::MatrixXd C_fz(H, q_nn);
      math::gemm_f64_raw(true, false, H, q_nn, N_s, Hc_align[f].data(), N_s, Z_ref.data(), N_s, C_fz.data(), H, inv_ns, 0.0);
      Eigen::LDLT<Eigen::MatrixXd> ldlt_f(Cov_f);
      if (ldlt_f.info() == Eigen::Success) fold_P_nn[f] = ldlt_f.solve(C_fz);
    }

    size_t n_act_rows = 0;
    for (int f = 0; f < k_folds; ++f) {
      if (!fold_trunks[f].active) continue;
      int nv = static_cast<int>(va_rows[f].size());
      n_act_rows += static_cast<size_t>(nv);
      if (nv <= 0 || fh_va[f].rows() != nv || fh_va[f].cols() != H) continue;
      Eigen::MatrixXd Hc_va = fh_va[f].rowwise() - fold_h_mean[f].transpose();
      Eigen::MatrixXd Z_f(nv, q_nn);
      math::gemm_f64_raw(false, false, nv, q_nn, H, Hc_va.data(), nv, fold_P_nn[f].data(), H, Z_f.data(), nv, 1.0, 0.0);
      for (int vi = 0; vi < nv; ++vi) {
        int r = va_rows[f][vi];
        for (int m = 0; m < q_nn; ++m) Z_oob(r, m) = Z_f(vi, m);
      }
    }

    if (n_act_rows > 0) {
      const double inv_act_n = 1.0 / static_cast<double>(n_act_rows);
      for (int m = 0; m < q_nn; ++m) {
        double sum = 0.0;
        for (int f = 0; f < k_folds; ++f) {
          if (!fold_trunks[f].active) continue;
          for (int r : va_rows[f]) sum += Z_oob(r, m);
        }
        double mu = sum * inv_act_n;
        double ss = 0.0;
        for (int f = 0; f < k_folds; ++f) {
          if (!fold_trunks[f].active) continue;
          for (int r : va_rows[f]) {
            double d = Z_oob(r, m) - mu;
            ss += d * d;
          }
        }
        double sd = (n_act_rows > 1) ? std::sqrt(ss / static_cast<double>(n_act_rows - 1)) : 1.0;
        double inv_s = (sd > 1e-8 && std::isfinite(sd)) ? (1.0 / sd) : 1.0;
        psi_nn_mean(m) = mu;
        psi_nn_inv_std(m) = inv_s;
        for (int f = 0; f < k_folds; ++f) {
          if (!fold_trunks[f].active) continue;
          for (int r : va_rows[f]) {
            Z_oob(r, m) = math::soft_clip((Z_oob(r, m) - mu) * inv_s, 6.0);
          }
        }
      }
    }
    // Inactive-fold rows stay at 0.0 (standardized mean): never evaluate active fold models on their own training rows!
    return Z_oob;
  }
};

} // namespace tabweave

#endif // TABWEAVE_MODULATED_TRUNK_HPP

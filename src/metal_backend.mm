#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "tabweave/metal_backend.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace tabweave {
namespace metal_backend {

namespace {

static inline uint32_t align_mps_dim(uint32_t d) {
  if (d == 0u) return 0u;
  if (d >= 192u) return (d + 63u) & ~63u;
  return (d + 31u) & ~31u;
}

static inline uint32_t choose_split_k(uint32_t k_red, uint32_t max_sk, uint32_t min_slice) {
  if (max_sk <= 1u || k_red < 2u * min_slice) return 1u;
  uint32_t cap = std::min(max_sk, k_red / min_slice);
  for (uint32_t d = cap; d >= 2u; --d) {
    if (k_red % d == 0u) return d;
  }
  return 1u;
}

struct alignas(16) MetalBatchArgs {
  uint64_t batch_salt;

  uint32_t st;
  uint32_t B;
  uint32_t K;
  uint32_t H;
  uint32_t H_pad;
  uint32_t d_static;
  uint32_t d_train;
  uint32_t d_train_pad;
  uint32_t d_in;
  uint32_t d_in_pad;
  uint32_t w1_eff_rows;
  uint32_t d_ctx;
  uint32_t out_dim;
  uint32_t n_ple;
  uint32_t ple_bins;
  uint32_t n_per;
  uint32_t k_freq;
  uint32_t d_proj;
  uint32_t n_cat;
  uint32_t use_film;
  uint32_t task_type;
  uint32_t use_weights;
  uint32_t use_row_ids;
  uint32_t in_thresh_u24;
  uint32_t hid_thresh_u24;
  uint32_t total_params;
  uint32_t n_cat_slots;
  uint32_t n_norm_groups;
  uint32_t n_layers;
  uint32_t b_tile_rms;
  uint32_t b_tile_head;
  uint32_t eval_flags; // bit 0: write_sigma, bit 1: write_h_raw, bit 2: bma_active

  uint32_t off_W1;
  uint32_t off_R_in;
  uint32_t off_B1;
  uint32_t off_R2;
  uint32_t off_W2;
  uint32_t off_B2;
  uint32_t off_R3;
  uint32_t off_W3;
  uint32_t off_B3;
  uint32_t off_W_out;
  uint32_t off_b_out;
  uint32_t off_W_ctx_pack;
  uint32_t off_ple_bias;
  uint32_t off_ple_W;
  uint32_t off_per_bias;
  uint32_t off_per_omega;
  uint32_t off_per_W;
  uint32_t off_cat_E;

  float inv_b;
  float inv_keep_in;
  float inv_keep_hid;
  float inv_sqrt_din;
  float inv_sqrt_dctx;
  float inv_sqrt_H;
  float w1_scale;
  float w2_scale;
  float inv_H_f;
  float huber_delta;
  float inv_K;
  float lr;
  float alpha_adam;
  float eps_scaled;
  float beta1;
  float omb1;
  float beta2;
  float omb2;
  float wd_eff;
  float ema_decay;

  uint32_t use_input_scaling;
  uint32_t off_s_in;
  float label_smooth;
  uint32_t use_param_act;
  uint32_t off_alpha1;
  uint32_t off_alpha2;
  uint32_t off_alpha3;
  uint32_t off_alpha_end;
  float bma_beta;
  uint32_t bma_pad0;
  uint32_t bma_pad1;
  uint32_t bma_pad2;
  uint32_t use_glu;
  uint32_t off_W2_g;
  uint32_t off_B2_g;
  uint32_t off_W3_g;
  uint32_t off_B3_g;
  uint32_t off_glu_beta2;
  uint32_t off_glu_beta3;
  uint32_t off_glu_beta_end;
};

struct CatDimLookup {
  uint16_t col;
  uint16_t u_dim;
  uint16_t card;
  uint16_t dim;
  uint32_t grad_offset;
};

struct CatSlotMeta {
  uint16_t col;
  uint16_t slot;
  uint16_t dim;
  uint16_t card;
  uint32_t emb_col_offset;
  uint32_t grad_base_offset;
};

static_assert(sizeof(MetalBatchArgs) % 16 == 0, "MetalBatchArgs alignment");

const char* kMetalShaderSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct MetalBatchArgs {
  ulong batch_salt;

  uint st;
  uint B;
  uint K;
  uint H;
  uint H_pad;
  uint d_static;
  uint d_train;
  uint d_train_pad;
  uint d_in;
  uint d_in_pad;
  uint w1_eff_rows;
  uint d_ctx;
  uint out_dim;
  uint n_ple;
  uint ple_bins;
  uint n_per;
  uint k_freq;
  uint d_proj;
  uint n_cat;
  uint use_film;
  uint task_type;
  uint use_weights;
  uint use_row_ids;
  uint in_thresh_u24;
  uint hid_thresh_u24;
  uint total_params;
  uint n_cat_slots;
  uint n_norm_groups;
  uint n_layers;
  uint b_tile_rms;
  uint b_tile_head;
  uint eval_flags;

  uint off_W1;
  uint off_R_in;
  uint off_B1;
  uint off_R2;
  uint off_W2;
  uint off_B2;
  uint off_R3;
  uint off_W3;
  uint off_B3;
  uint off_W_out;
  uint off_b_out;
  uint off_W_ctx_pack;
  uint off_ple_bias;
  uint off_ple_W;
  uint off_per_bias;
  uint off_per_omega;
  uint off_per_W;
  uint off_cat_E;

  float inv_b;
  float inv_keep_in;
  float inv_keep_hid;
  float inv_sqrt_din;
  float inv_sqrt_dctx;
  float inv_sqrt_H;
  float w1_scale;
  float w2_scale;
  float inv_H_f;
  float huber_delta;
  float inv_K;
  float lr;
  float alpha_adam;
  float eps_scaled;
  float beta1;
  float omb1;
  float beta2;
  float omb2;
  float wd_eff;
  float ema_decay;

  uint use_input_scaling;
  uint off_s_in;
  float label_smooth;
  uint use_param_act;
  uint off_alpha1;
  uint off_alpha2;
  uint off_alpha3;
  uint off_alpha_end;
  float bma_beta;
  uint bma_pad0;
  uint bma_pad1;
  uint bma_pad2;
  uint use_glu;
  uint off_W2_g;
  uint off_B2_g;
  uint off_W3_g;
  uint off_B3_g;
  uint off_glu_beta2;
  uint off_glu_beta3;
  uint off_glu_beta_end;
};

struct CatDimLookup {
  ushort col;
  ushort u_dim;
  ushort card;
  ushort dim;
  uint grad_offset;
};

struct CatSlotMeta {
  ushort col;
  ushort slot;
  ushort dim;
  ushort card;
  uint emb_col_offset;
  uint grad_base_offset;
};

// Shared 32-bit lowbias32 stateless dropout hash (matches CPU modulated_trunk.hpp bit-for-bit)
inline float det_drop_scale_dev(ulong batch_salt, int row_id, ulong layer_tag,
                                ulong coord, uint thresh_u24, float inv_keep) {
  if (thresh_u24 == 0u) return 1.0f;
  uint s = uint(batch_salt ^ (batch_salt >> 32))
         ^ (uint(row_id) * 0x9e3779b1u)
         ^ (uint(layer_tag) * 0x85ebca6bu);
  uint x = s ^ (uint(coord) * 0xc2b2ae35u);
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return ((x >> 8) < thresh_u24) ? 0.0f : inv_keep;
}

// Parametric linear-to-SiLU activation: phi(z) = z + alpha * (z * sig - z)
inline float param_act_fwd(float z, float sig, float alpha) {
  return fma(alpha, z * (sig - 1.0f), z);
}

inline float param_act_bwd_dphi(float z, float sig, float alpha) {
  float dsilu = sig + (z * sig) * (1.0f - sig);
  return fma(alpha, dsilu - 1.0f, 1.0f);
}

inline int fetch_row_id(constant MetalBatchArgs& a, const device int* row_ids, uint bi) {
  return (a.use_row_ids > 0u) ? row_ids[a.st + bi] : int(a.st + bi);
}

// ---------- M2: Aligned Zero-Padded Weight Packing ----------

kernel void k_build_w1_eff(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* params [[buffer(1)]],
    device float* W1_eff [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  uint KH_pad = a.K * a.H_pad;
  uint tot = a.w1_eff_rows * KH_pad;
  if (tid >= tot) return;
  uint c = tid / KH_pad;
  uint kh = tid % KH_pad;
  uint k = kh / a.H_pad;
  uint h = kh % a.H_pad;
  if (c < a.d_in && h < a.H) {
    float sv = (a.use_input_scaling > 0u) ? params[a.off_s_in + c] : 1.0f;
    W1_eff[tid] = sv * params[a.off_W1 + c * a.H + h] * params[a.off_R_in + c * a.K + k];
  } else {
    W1_eff[tid] = 0.0f;
  }
}

kernel void k_pad_square_mat(
    const device float* params [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint4& dims [[buffer(2)]], // x=H, y=H_pad, z=src_off, w=0
    uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x;
  uint r = gid.y;
  uint H = dims.x;
  uint H_pad = dims.y;
  if (c >= H_pad || r >= H_pad) return;
  dst[r * H_pad + c] = (r < H && c < H) ? params[dims.z + r * H + c] : 0.0f;
}

kernel void k_build_ple_prefix(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* params [[buffer(1)]],
    const device float* ple_mean [[buffer(2)]],
    const device float* ple_mult [[buffer(3)]],
    device float* ple_pref [[buffer(4)]],
    device float* ple_beff [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  uint tot = a.n_ple * 3u;
  if (tid >= tot) return;
  uint p = tid / 3u;
  uint c = tid % 3u;
  float acc = 0.0f;
  float b_shift = 0.0f;
  uint p_base = p * (a.ple_bins + 1u) * 3u;
  ple_pref[p_base + c] = 0.0f;
  for (uint mb = 0; mb < a.ple_bins; ++mb) {
    uint idx = p * a.ple_bins + mb;
    float sw = ple_mult[idx] * params[a.off_ple_W + idx * 3u + c];
    acc += sw;
    ple_pref[p_base + (mb + 1u) * 3u + c] = acc;
    b_shift += ple_mean[idx] * sw;
  }
  ple_beff[p * 3u + c] = params[a.off_ple_bias + p * 3u + c] - b_shift;
}

// ---------- Input Gather & Embeddings Forward (M2 padded X_b + M5 coalesced periodic) ----------

kernel void k_gather_static(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* X_st_rm [[buffer(2)]],
    device float* X_b [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  uint pad_cols = a.d_in_pad - a.d_in;
  uint n_cols = a.d_static + pad_cols;
  uint tot = a.B * n_cols;
  if (tid >= tot) return;
  uint bi = tid / n_cols;
  uint j = tid % n_cols;
  if (j < a.d_static) {
    int r = fetch_row_id(a, row_ids, bi);
    float v = X_st_rm[uint(r) * a.d_static + j];
    if (a.in_thresh_u24 > 0u) {
      v *= det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(j), a.in_thresh_u24, a.inv_keep_in);
    }
    X_b[bi * a.d_in_pad + j] = v;
  } else {
    X_b[bi * a.d_in_pad + a.d_in + (j - a.d_static)] = 0.0f;
  }
}

kernel void k_gather_ctx(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* C_ctx_rm [[buffer(2)]],
    device float* C_b [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  uint tot = a.B * a.d_ctx;
  if (tid >= tot) return;
  uint bi = tid / a.d_ctx;
  uint dc = tid % a.d_ctx;
  int r = fetch_row_id(a, row_ids, bi);
  C_b[tid] = C_ctx_rm[uint(r) * a.d_ctx + dc];
}

kernel void k_film_tanh(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* Ctx_out [[buffer(1)]],
    device float* Gamma_b [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  uint tot = a.B * a.H;
  if (tid >= tot) return;
  uint bi = tid / a.H;
  uint h = tid % a.H;
  float x = Ctx_out[bi * (2u * a.H) + h];
  Gamma_b[tid] = tanh(x);
}

kernel void k_ple_fwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device uchar* ple_m_rm [[buffer(2)]],
    const device float* ple_f_rm [[buffer(3)]],
    const device float* ple_mult [[buffer(4)]],
    const device float* params [[buffer(5)]],
    const device float* ple_pref [[buffer(6)]],
    const device float* ple_beff [[buffer(7)]],
    device float* X_ple_sig [[buffer(8)]],
    device float* X_b [[buffer(9)]],
    uint tid [[thread_position_in_grid]]) {
  uint ple_cols = a.n_ple * 3u;
  uint tot = a.B * ple_cols;
  if (tid >= tot) return;
  uint bi = tid / ple_cols;
  uint col = tid % ple_cols;
  uint p = col / 3u;
  uint c = col % 3u;
  int r = fetch_row_id(a, row_ids, bi);
  uint ms = uint(ple_m_rm[uint(r) * a.n_ple + p]);
  float f = ple_f_rm[uint(r) * a.n_ple + p];
  float be = ple_beff[col];
  float z = be;
  if (ms < a.ple_bins) {
    uint p_base = p * (a.ple_bins + 1u) * 3u;
    uint w_idx = (p * a.ple_bins + ms) * 3u + c;
    uint m_idx = p * a.ple_bins + ms;
    z = be + ple_pref[p_base + ms * 3u + c] + f * ple_mult[m_idx] * params[a.off_ple_W + w_idx];
  }
  float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
  X_ple_sig[tid] = sig;
  float y = z * sig;
  if (a.in_thresh_u24 > 0u) {
    y *= det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(a.d_static + col), a.in_thresh_u24, a.inv_keep_in);
  }
  X_b[bi * a.d_in_pad + a.d_static + col] = y;
}

kernel void k_ple_fwd_eval(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device uchar* ple_m_rm [[buffer(2)]],
    const device float* ple_f_rm [[buffer(3)]],
    const device float* ple_mult [[buffer(4)]],
    const device float* params [[buffer(5)]],
    const device float* ple_pref [[buffer(6)]],
    const device float* ple_beff [[buffer(7)]],
    device float* X_b [[buffer(8)]],
    uint tid [[thread_position_in_grid]]) {
  uint ple_cols = a.n_ple * 3u;
  uint tot = a.B * ple_cols;
  if (tid >= tot) return;
  uint bi = tid / ple_cols;
  uint col = tid % ple_cols;
  uint p = col / 3u;
  uint c = col % 3u;
  int r = fetch_row_id(a, row_ids, bi);
  uint ms = uint(ple_m_rm[uint(r) * a.n_ple + p]);
  float f = ple_f_rm[uint(r) * a.n_ple + p];
  float be = ple_beff[col];
  float z = be;
  if (ms < a.ple_bins) {
    uint p_base = p * (a.ple_bins + 1u) * 3u;
    uint w_idx = (p * a.ple_bins + ms) * 3u + c;
    uint m_idx = p * a.ple_bins + ms;
    z = be + ple_pref[p_base + ms * 3u + c] + f * ple_mult[m_idx] * params[a.off_ple_W + w_idx];
  }
  float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
  X_b[bi * a.d_in_pad + a.d_static + col] = z * sig;
}

// M5.1: Coalesced 2D Periodic Forward (no CS/Ps device spills, weights cached in threadgroup memory)
kernel void k_periodic_fwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* X_per_rm [[buffer(2)]],
    const device float* params [[buffer(3)]],
    device float* X_b [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]]) {
  uint lid = lid2.x;
  uint u = tg_id.y;
  if (u >= a.n_per) return;
  uint kf = a.k_freq;
  uint dp = a.d_proj;
  uint two_kf = 2u * kf;
  uint nw = two_kf * dp;
  uint per_col0 = a.n_ple * 3u;
  uint bi = tg_id.x * 64u + lid;

  if (kf <= 32u && dp <= 16u) {
    threadgroup float tg_omega[32];
    threadgroup float tg_bias[16];
    threadgroup float tg_W[64 * 16];

    if (lid < kf) tg_omega[lid] = params[a.off_per_omega + u * kf + lid];
    if (lid < dp) tg_bias[lid] = params[a.off_per_bias + u * dp + lid];
    uint w_base = a.off_per_W + u * nw;
    for (uint i = lid; i < nw; i += 64u) {
      tg_W[i] = params[w_base + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (bi >= a.B) return;
    int r = fetch_row_id(a, row_ids, bi);
    float x = X_per_rm[uint(r) * a.n_per + u];

    float z[16];
    for (uint c = 0; c < dp; ++c) z[c] = tg_bias[c];
    for (uint f = 0; f < kf; ++f) {
      float th = 6.28318530717958647692f * tg_omega[f] * x;
      float cv;
      float sv = sincos(th, cv);
      uint r_cos = f * dp;
      uint r_sin = (kf + f) * dp;
      for (uint c = 0; c < dp; ++c) {
        z[c] = fma(cv, tg_W[r_cos + c], z[c]);
        z[c] = fma(sv, tg_W[r_sin + c], z[c]);
      }
    }
    for (uint c = 0; c < dp; ++c) {
      float zv = z[c];
      float sig = 1.0f / (1.0f + exp(-clamp(zv, -20.0f, 20.0f)));
      float y = zv * sig;
      uint train_col = per_col0 + u * dp + c;
      if (a.in_thresh_u24 > 0u) {
        y *= det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(a.d_static + train_col), a.in_thresh_u24, a.inv_keep_in);
      }
      X_b[bi * a.d_in_pad + a.d_static + train_col] = y;
    }
  } else {
    if (bi >= a.B) return;
    int r = fetch_row_id(a, row_ids, bi);
    float x = X_per_rm[uint(r) * a.n_per + u];
    uint w_base = a.off_per_W + u * nw;
    for (uint c = 0; c < dp; ++c) {
      float zv = params[a.off_per_bias + u * dp + c];
      for (uint f = 0; f < kf; ++f) {
        float th = 6.28318530717958647692f * params[a.off_per_omega + u * kf + f] * x;
        float cv;
        float sv = sincos(th, cv);
        zv = fma(cv, params[w_base + f * dp + c], zv);
        zv = fma(sv, params[w_base + (kf + f) * dp + c], zv);
      }
      float sig = 1.0f / (1.0f + exp(-clamp(zv, -20.0f, 20.0f)));
      float y = zv * sig;
      uint train_col = per_col0 + u * dp + c;
      if (a.in_thresh_u24 > 0u) {
        y *= det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(a.d_static + train_col), a.in_thresh_u24, a.inv_keep_in);
      }
      X_b[bi * a.d_in_pad + a.d_static + train_col] = y;
    }
  }
}

kernel void k_cat_fwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device ushort* cat_b_rm [[buffer(2)]],
    const device CatDimLookup* cat_lookup [[buffer(3)]],
    const device float* params [[buffer(4)]],
    device float* X_b [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  uint d_cat_emb = a.d_train - (a.n_ple * 3u + a.n_per * a.d_proj);
  uint tot = a.B * d_cat_emb;
  if (tid >= tot) return;
  uint bi = tid / d_cat_emb;
  uint ei = tid % d_cat_emb;
  CatDimLookup lu = cat_lookup[ei];
  int r = fetch_row_id(a, row_ids, bi);
  uint slot = min(uint(cat_b_rm[uint(r) * a.n_cat + lu.col]), uint(lu.card - 1));
  float y = params[a.off_cat_E + lu.grad_offset + slot * uint(lu.dim) + uint(lu.u_dim)];
  uint train_col = a.n_ple * 3u + a.n_per * a.d_proj + ei;
  if (a.in_thresh_u24 > 0u) {
    y *= det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(a.d_static + train_col), a.in_thresh_u24, a.inv_keep_in);
  }
  X_b[bi * a.d_in_pad + a.d_static + train_col] = y;
}

// ---------- Trunk Layer 1 & 2 Forward (M2 padded + M3 deleted H1_norm/H2_norm/A_sig/S2) ----------

kernel void k_silu1_rmsnorm_r2_fwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* A1 [[buffer(3)]],
    device float* H1 [[buffer(4)]],
    device float* H1_drop [[buffer(5)]],
    device float* rms_inv1 [[buffer(6)]],
    uint kb_tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint k = kb_tg / a.B;
  uint b = kb_tg % a.B;
  int r = fetch_row_id(a, row_ids, b);
  uint a1_base = (b * a.K + k) * a.H_pad;
  uint kbh_base = kb_tg * a.H_pad;
  uint b1_base = a.off_B1 + k * a.H;
  uint r2_base = a.off_R2 + k * a.H;
  threadgroup float tg_sq[16];
  uint n_sg = (tg_size + 31u) / 32u;

  if (a.H_pad <= 256u) {
    uint h = lid;
    float h1v = 0.0f;
    if (h < a.H) {
      float z = A1[a1_base + h] + params[b1_base + h];
      float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
      float al = (a.use_param_act > 0u) ? params[a.off_alpha1 + h] : 1.0f;
      h1v = param_act_fwd(z, sig, al);
      H1[kbh_base + h] = h1v;
    } else if (h < a.H_pad) {
      H1[kbh_base + h] = 0.0f;
    }
    float s_sq = simd_sum(h1v * h1v);
    if (simd_lane == 0u) tg_sq[simd_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
      float v = (simd_lane < n_sg) ? tg_sq[simd_lane] : 0.0f;
      float tot_sq = simd_sum(v);
      if (simd_lane == 0u) tg_sq[0] = rsqrt(tot_sq * a.inv_H_f + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = tg_sq[0];
    if (lid == 0u) rms_inv1[kb_tg] = inv_r;
    if (h < a.H) {
      float ds = (a.hid_thresh_u24 > 0u)
                     ? det_drop_scale_dev(a.batch_salt, r, 2UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                     : 1.0f;
      H1_drop[kbh_base + h] = (h1v * inv_r) * ds * params[r2_base + h];
    } else if (h < a.H_pad) {
      H1_drop[kbh_base + h] = 0.0f;
    }
  } else {
    float sq = 0.0f;
    for (uint h = lid; h < a.H_pad; h += tg_size) {
      if (h < a.H) {
        float z = A1[a1_base + h] + params[b1_base + h];
        float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
        float al = (a.use_param_act > 0u) ? params[a.off_alpha1 + h] : 1.0f;
        float h1v = param_act_fwd(z, sig, al);
        H1[kbh_base + h] = h1v;
        sq += h1v * h1v;
      } else {
        H1[kbh_base + h] = 0.0f;
      }
    }
    float s_sq = simd_sum(sq);
    if (simd_lane == 0u) tg_sq[simd_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
      float v = (simd_lane < n_sg) ? tg_sq[simd_lane] : 0.0f;
      float tot_sq = simd_sum(v);
      if (simd_lane == 0u) tg_sq[0] = rsqrt(tot_sq * a.inv_H_f + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = tg_sq[0];
    if (lid == 0u) rms_inv1[kb_tg] = inv_r;
    for (uint h = lid; h < a.H_pad; h += tg_size) {
      if (h < a.H) {
        float yn = H1[kbh_base + h] * inv_r;
        float ds = (a.hid_thresh_u24 > 0u)
                       ? det_drop_scale_dev(a.batch_salt, r, 2UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                       : 1.0f;
        H1_drop[kbh_base + h] = yn * ds * params[r2_base + h];
      } else {
        H1_drop[kbh_base + h] = 0.0f;
      }
    }
  }
}

kernel void k_silu1_rmsnorm_r2_eval(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* params [[buffer(1)]],
    const device float* A1 [[buffer(2)]],
    device float* H1 [[buffer(3)]],
    device float* H1_drop [[buffer(4)]],
    uint kb_tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint k = kb_tg / a.B;
  uint b = kb_tg % a.B;
  uint a1_base = (b * a.K + k) * a.H_pad;
  uint kbh_base = kb_tg * a.H_pad;
  uint b1_base = a.off_B1 + k * a.H;
  uint r2_base = a.off_R2 + k * a.H;
  threadgroup float tg_sq[16];
  uint n_sg = (tg_size + 31u) / 32u;

  if (a.H_pad <= 256u) {
    uint h = lid;
    float h1v = 0.0f;
    if (h < a.H) {
      float z = A1[a1_base + h] + params[b1_base + h];
      float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
      float al = (a.use_param_act > 0u) ? params[a.off_alpha1 + h] : 1.0f;
      h1v = param_act_fwd(z, sig, al);
      H1[kbh_base + h] = h1v;
    }
    float s_sq = simd_sum(h1v * h1v);
    if (simd_lane == 0u) tg_sq[simd_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
      float v = (simd_lane < n_sg) ? tg_sq[simd_lane] : 0.0f;
      float tot_sq = simd_sum(v);
      if (simd_lane == 0u) tg_sq[0] = rsqrt(tot_sq * a.inv_H_f + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = tg_sq[0];
    if (h < a.H) {
      H1_drop[kbh_base + h] = (h1v * inv_r) * params[r2_base + h];
    } else if (h < a.H_pad) {
      H1_drop[kbh_base + h] = 0.0f;
    }
  } else {
    float sq = 0.0f;
    for (uint h = lid; h < a.H; h += tg_size) {
      float z = A1[a1_base + h] + params[b1_base + h];
      float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
      float al = (a.use_param_act > 0u) ? params[a.off_alpha1 + h] : 1.0f;
      float h1v = param_act_fwd(z, sig, al);
      H1[kbh_base + h] = h1v;
      sq += h1v * h1v;
    }
    float s_sq = simd_sum(sq);
    if (simd_lane == 0u) tg_sq[simd_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
      float v = (simd_lane < n_sg) ? tg_sq[simd_lane] : 0.0f;
      float tot_sq = simd_sum(v);
      if (simd_lane == 0u) tg_sq[0] = rsqrt(tot_sq * a.inv_H_f + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = tg_sq[0];
    for (uint h = lid; h < a.H_pad; h += tg_size) {
      if (h < a.H) {
        H1_drop[kbh_base + h] = (H1[kbh_base + h] * inv_r) * params[r2_base + h];
      } else {
        H1_drop[kbh_base + h] = 0.0f;
      }
    }
  }
}

kernel void k_silu2_rmsnorm_r3_fwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* H1 [[buffer(3)]],
    const device float* A2 [[buffer(4)]],
    device float* H2 [[buffer(5)]],
    device float* H2_r3_drop [[buffer(6)]],
    device float* rms_inv2 [[buffer(7)]],
    const device float* G2 [[buffer(8)]],
    uint kb_tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint k = kb_tg / a.B;
  uint b = kb_tg % a.B;
  int r = fetch_row_id(a, row_ids, b);
  uint kbh_base = kb_tg * a.H_pad;
  uint b2_base = a.off_B2 + k * a.H;
  uint b2g_base = a.off_B2_g + k * a.H;
  uint r3_base = a.off_R3 + k * a.H;
  threadgroup float tg_sq[16];
  uint n_sg = (tg_size + 31u) / 32u;

  if (a.H_pad <= 256u) {
    uint h = lid;
    float h2v = 0.0f;
    if (h < a.H) {
      float z = A2[kbh_base + h] + params[b2_base + h];
      float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
      float al = (a.use_param_act > 0u) ? params[a.off_alpha2 + h] : 1.0f;
      float s_val = param_act_fwd(z, sig, al);
      if (a.use_glu > 0u) {
        float g = G2[kbh_base + h] + params[b2g_base + h];
        float sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
        float mu = 1.0f / (1.0f + exp(-clamp(params[a.off_glu_beta2 + h], -10.0f, 10.0f)));
        s_val = (1.0f - mu) * s_val + mu * ((g * sig_g) * z);
      }
      h2v = s_val + 0.5f * H1[kbh_base + h];
      H2[kbh_base + h] = h2v;
    } else if (h < a.H_pad) {
      H2[kbh_base + h] = 0.0f;
    }
    float s_sq = simd_sum(h2v * h2v);
    if (simd_lane == 0u) tg_sq[simd_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
      float v = (simd_lane < n_sg) ? tg_sq[simd_lane] : 0.0f;
      float tot_sq = simd_sum(v);
      if (simd_lane == 0u) tg_sq[0] = rsqrt(tot_sq * a.inv_H_f + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = tg_sq[0];
    if (lid == 0u) rms_inv2[kb_tg] = inv_r;
    if (h < a.H) {
      float ds = (a.hid_thresh_u24 > 0u)
                     ? det_drop_scale_dev(a.batch_salt, r, 3UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                     : 1.0f;
      H2_r3_drop[kbh_base + h] = (h2v * inv_r) * ds * params[r3_base + h];
    } else if (h < a.H_pad) {
      H2_r3_drop[kbh_base + h] = 0.0f;
    }
  } else {
    float sq = 0.0f;
    for (uint h = lid; h < a.H_pad; h += tg_size) {
      if (h < a.H) {
        float z = A2[kbh_base + h] + params[b2_base + h];
        float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
        float al = (a.use_param_act > 0u) ? params[a.off_alpha2 + h] : 1.0f;
        float s_val = param_act_fwd(z, sig, al);
        if (a.use_glu > 0u) {
          float g = G2[kbh_base + h] + params[b2g_base + h];
          float sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
          float mu = 1.0f / (1.0f + exp(-clamp(params[a.off_glu_beta2 + h], -10.0f, 10.0f)));
          s_val = (1.0f - mu) * s_val + mu * ((g * sig_g) * z);
        }
        float h2v = s_val + 0.5f * H1[kbh_base + h];
        H2[kbh_base + h] = h2v;
        sq += h2v * h2v;
      } else {
        H2[kbh_base + h] = 0.0f;
      }
    }
    float s_sq = simd_sum(sq);
    if (simd_lane == 0u) tg_sq[simd_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
      float v = (simd_lane < n_sg) ? tg_sq[simd_lane] : 0.0f;
      float tot_sq = simd_sum(v);
      if (simd_lane == 0u) tg_sq[0] = rsqrt(tot_sq * a.inv_H_f + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = tg_sq[0];
    if (lid == 0u) rms_inv2[kb_tg] = inv_r;
    for (uint h = lid; h < a.H_pad; h += tg_size) {
      if (h < a.H) {
        float yn = H2[kbh_base + h] * inv_r;
        float ds = (a.hid_thresh_u24 > 0u)
                       ? det_drop_scale_dev(a.batch_salt, r, 3UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                       : 1.0f;
        H2_r3_drop[kbh_base + h] = yn * ds * params[r3_base + h];
      } else {
        H2_r3_drop[kbh_base + h] = 0.0f;
      }
    }
  }
}

kernel void k_silu2_rmsnorm_r3_eval(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* params [[buffer(1)]],
    const device float* H1 [[buffer(2)]],
    const device float* A2 [[buffer(3)]],
    device float* H2 [[buffer(4)]],
    device float* H2_r3_drop [[buffer(5)]],
    const device float* G2 [[buffer(6)]],
    uint kb_tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint k = kb_tg / a.B;
  uint kbh_base = kb_tg * a.H_pad;
  uint b2_base = a.off_B2 + k * a.H;
  uint b2g_base = a.off_B2_g + k * a.H;
  uint r3_base = a.off_R3 + k * a.H;
  threadgroup float tg_sq[16];
  uint n_sg = (tg_size + 31u) / 32u;

  if (a.H_pad <= 256u) {
    uint h = lid;
    float h2v = 0.0f;
    if (h < a.H) {
      float z = A2[kbh_base + h] + params[b2_base + h];
      float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
      float al = (a.use_param_act > 0u) ? params[a.off_alpha2 + h] : 1.0f;
      float s_val = param_act_fwd(z, sig, al);
      if (a.use_glu > 0u) {
        float g = G2[kbh_base + h] + params[b2g_base + h];
        float sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
        float mu = 1.0f / (1.0f + exp(-clamp(params[a.off_glu_beta2 + h], -10.0f, 10.0f)));
        s_val = (1.0f - mu) * s_val + mu * ((g * sig_g) * z);
      }
      h2v = s_val + 0.5f * H1[kbh_base + h];
      H2[kbh_base + h] = h2v;
    }
    float s_sq = simd_sum(h2v * h2v);
    if (simd_lane == 0u) tg_sq[simd_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
      float v = (simd_lane < n_sg) ? tg_sq[simd_lane] : 0.0f;
      float tot_sq = simd_sum(v);
      if (simd_lane == 0u) tg_sq[0] = rsqrt(tot_sq * a.inv_H_f + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = tg_sq[0];
    if (h < a.H) {
      H2_r3_drop[kbh_base + h] = (h2v * inv_r) * params[r3_base + h];
    } else if (h < a.H_pad) {
      H2_r3_drop[kbh_base + h] = 0.0f;
    }
  } else {
    float sq = 0.0f;
    for (uint h = lid; h < a.H; h += tg_size) {
      float z = A2[kbh_base + h] + params[b2_base + h];
      float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
      float al = (a.use_param_act > 0u) ? params[a.off_alpha2 + h] : 1.0f;
      float s_val = param_act_fwd(z, sig, al);
      if (a.use_glu > 0u) {
        float g = G2[kbh_base + h] + params[b2g_base + h];
        float sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
        float mu = 1.0f / (1.0f + exp(-clamp(params[a.off_glu_beta2 + h], -10.0f, 10.0f)));
        s_val = (1.0f - mu) * s_val + mu * ((g * sig_g) * z);
      }
      float h2v = s_val + 0.5f * H1[kbh_base + h];
      H2[kbh_base + h] = h2v;
      sq += h2v * h2v;
    }
    float s_sq = simd_sum(sq);
    if (simd_lane == 0u) tg_sq[simd_id] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
      float v = (simd_lane < n_sg) ? tg_sq[simd_lane] : 0.0f;
      float tot_sq = simd_sum(v);
      if (simd_lane == 0u) tg_sq[0] = rsqrt(tot_sq * a.inv_H_f + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_r = tg_sq[0];
    for (uint h = lid; h < a.H_pad; h += tg_size) {
      if (h < a.H) {
        H2_r3_drop[kbh_base + h] = (H2[kbh_base + h] * inv_r) * params[r3_base + h];
      } else {
        H2_r3_drop[kbh_base + h] = 0.0f;
      }
    }
  }
}

// ---------- M4.1: Fused Last-Layer SiLU + FiLM + Skip + Head + Loss (out_dim == 1) ----------

kernel void k_silu_last_fused_head_loss(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* Gamma_b [[buffer(3)]],
    const device float* Ctx_out [[buffer(4)]],
    const device float* H_prev [[buffer(5)]],
    const device float* A_last [[buffer(6)]],
    const device float* y_work [[buffer(7)]],
    const device float* base_work_rm [[buffer(8)]],
    const device float* sample_weight [[buffer(9)]],
    device float* dEta [[buffer(10)]],
    const device float* G_last [[buffer(11)]],
    uint kb_tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint k = kb_tg / a.B;
  uint b = kb_tg % a.B;
  int r = fetch_row_id(a, row_ids, b);
  uint kbh_base = kb_tg * a.H_pad;
  uint off_B = (a.n_layers >= 3u) ? a.off_B3 : a.off_B2;
  uint off_al = (a.n_layers >= 3u) ? a.off_alpha3 : a.off_alpha2;
  uint off_Bg = (a.n_layers >= 3u) ? a.off_B3_g : a.off_B2_g;
  uint off_gb = (a.n_layers >= 3u) ? a.off_glu_beta3 : a.off_glu_beta2;
  ulong dtag = (a.n_layers >= 3u) ? 4UL : 3UL;
  uint b_base = off_B + k * a.H;
  uint bg_base = off_Bg + k * a.H;
  uint w_base = a.off_W_out + k * a.H;

  float eta_part = 0.0f;
  for (uint h = lid; h < a.H; h += tg_size) {
    float z = A_last[kbh_base + h] + params[b_base + h];
    float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
    float al = (a.use_param_act > 0u) ? params[off_al + h] : 1.0f;
    float s_val = param_act_fwd(z, sig, al);
    if (a.use_glu > 0u) {
      float g = G_last[kbh_base + h] + params[bg_base + h];
      float sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
      float mu = 1.0f / (1.0f + exp(-clamp(params[off_gb + h], -10.0f, 10.0f)));
      s_val = (1.0f - mu) * s_val + mu * ((g * sig_g) * z);
    }
    float hv = s_val;
    if (a.use_film > 0u) {
      float gv = Gamma_b[b * a.H + h];
      float bv = Ctx_out[b * (2u * a.H) + a.H + h];
      hv = s_val * (1.0f + gv) + bv;
    }
    hv += 0.5f * H_prev[kbh_base + h];
    if (a.hid_thresh_u24 > 0u) {
      hv *= det_drop_scale_dev(a.batch_salt, r, dtag, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid);
    }
    eta_part = fma(hv, params[w_base + h], eta_part);
  }

  threadgroup float tg_eta[16];
  float s_eta = simd_sum(eta_part);
  if (simd_lane == 0u) tg_eta[simd_id] = s_eta;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n_sg = (tg_size + 31u) / 32u;
  if (simd_id == 0u) {
    float v = (simd_lane < n_sg) ? tg_eta[simd_lane] : 0.0f;
    float tot = simd_sum(v);
    if (simd_lane == 0u) {
      float eta = tot * a.inv_sqrt_H + params[a.off_b_out + k];
      float wi = (a.use_weights > 0u) ? sample_weight[r] : 1.0f;
      float sc = wi * a.inv_b * a.inv_K;
      if (a.task_type == 0u) {
        float err = base_work_rm[r] + eta - y_work[r];
        float ratio = err / a.huber_delta;
        dEta[kb_tg] = (err * rsqrt(1.0f + ratio * ratio)) * sc;
      } else {
        float e = clamp(base_work_rm[r] + eta, -30.0f, 30.0f);
        float p = 1.0f / (1.0f + exp(-e));
        float y_eff = (a.label_smooth > 0.0f) ? (y_work[r] * (1.0f - a.label_smooth) + 0.5f * a.label_smooth) : y_work[r];
        dEta[kb_tg] = (p - y_eff) * sc;
      }
    }
  }
}

// Multiclass (out_dim > 1) slim last-layer forward (no A_sig/S_last writes)
kernel void k_silu_last_mc_fwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* Gamma_b [[buffer(3)]],
    const device float* Ctx_out [[buffer(4)]],
    const device float* H_prev [[buffer(5)]],
    const device float* A_last [[buffer(6)]],
    device float* H_drop [[buffer(7)]],
    const device float* G_last [[buffer(8)]],
    uint tid [[thread_position_in_grid]]) {
  uint KB = a.K * a.B;
  uint tot = KB * a.H_pad;
  if (tid >= tot) return;
  uint kb = tid / a.H_pad;
  uint h = tid % a.H_pad;
  if (h >= a.H) {
    H_drop[tid] = 0.0f;
    return;
  }
  uint k = kb / a.B;
  uint b = kb % a.B;
  int r = fetch_row_id(a, row_ids, b);
  uint off_B = (a.n_layers >= 3u) ? a.off_B3 : a.off_B2;
  uint off_al = (a.n_layers >= 3u) ? a.off_alpha3 : a.off_alpha2;
  uint off_Bg = (a.n_layers >= 3u) ? a.off_B3_g : a.off_B2_g;
  uint off_gb = (a.n_layers >= 3u) ? a.off_glu_beta3 : a.off_glu_beta2;
  ulong dtag = (a.n_layers >= 3u) ? 4UL : 3UL;

  float z = A_last[tid] + params[off_B + k * a.H + h];
  float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
  float al = (a.use_param_act > 0u) ? params[off_al + h] : 1.0f;
  float s_val = param_act_fwd(z, sig, al);
  if (a.use_glu > 0u) {
    float g = G_last[tid] + params[off_Bg + k * a.H + h];
    float sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
    float mu = 1.0f / (1.0f + exp(-clamp(params[off_gb + h], -10.0f, 10.0f)));
    s_val = (1.0f - mu) * s_val + mu * ((g * sig_g) * z);
  }
  float hv = s_val;
  if (a.use_film > 0u) {
    float gv = Gamma_b[b * a.H + h];
    float bv = Ctx_out[b * (2u * a.H) + a.H + h];
    hv = s_val * (1.0f + gv) + bv;
  }
  hv += 0.5f * H_prev[tid];
  if (a.hid_thresh_u24 > 0u) {
    hv *= det_drop_scale_dev(a.batch_salt, r, dtag, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid);
  }
  H_drop[tid] = hv;
}

kernel void k_head_fwd_loss_bwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* y_work [[buffer(2)]],
    const device float* base_work_rm [[buffer(3)]],
    const device float* sample_weight [[buffer(4)]],
    const device float* params [[buffer(5)]],
    const device float* Eta [[buffer(6)]],
    device float* dEta [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  uint tot = a.K * a.B;
  if (tid >= tot) return;
  uint k = tid / a.B;
  uint b = tid % a.B;
  int r = fetch_row_id(a, row_ids, b);
  float wi = (a.use_weights > 0u) ? sample_weight[r] : 1.0f;
  float sc = wi * a.inv_b * a.inv_K;

  if (a.task_type == 0u) {
    float err = base_work_rm[r] + (Eta[tid] + params[a.off_b_out + k]) - y_work[r];
    float ratio = err / a.huber_delta;
    dEta[tid] = (err * rsqrt(1.0f + ratio * ratio)) * sc;
  } else if (a.task_type == 1u) {
    float eta = clamp(base_work_rm[r] + (Eta[tid] + params[a.off_b_out + k]), -30.0f, 30.0f);
    float p = 1.0f / (1.0f + exp(-eta));
    float y_eff = (a.label_smooth > 0.0f) ? (y_work[r] * (1.0f - a.label_smooth) + 0.5f * a.label_smooth) : y_work[r];
    dEta[tid] = (p - y_eff) * sc;
  } else {
    uint O = a.out_dim;
    uint e_off = tid * O;
    uint r_off = uint(r) * O;
    uint b_off = a.off_b_out + k * O;
    int cls = clamp(int(rint(y_work[r])), 0, int(O) - 1);
    float max_e = -1e30f;
    for (uint oc = 0; oc < O; ++oc) {
      float ev = base_work_rm[r_off + oc] + (Eta[e_off + oc] + params[b_off + oc]);
      if (ev > max_e) max_e = ev;
    }
    float se = 0.0f;
    for (uint oc = 0; oc < O; ++oc) {
      float ev = base_work_rm[r_off + oc] + (Eta[e_off + oc] + params[b_off + oc]);
      se += exp(clamp(ev - max_e, -60.0f, 0.0f));
    }
    float inv_se = (se > 0.0f) ? (1.0f / se) : (1.0f / float(O));
    float ls_base = a.label_smooth / float(O);
    float ls_hi = 1.0f - a.label_smooth;
    for (uint oc = 0; oc < O; ++oc) {
      float ev = base_work_rm[r_off + oc] + (Eta[e_off + oc] + params[b_off + oc]);
      float ep = exp(clamp(ev - max_e, -60.0f, 0.0f)) * inv_se;
      float target = ((int(oc) == cls) ? ls_hi : 0.0f) + ls_base;
      dEta[e_off + oc] = (ep - target) * sc;
    }
  }
}

// ---------- M6: Slim Eval-Only Head & Extended Outputs (delta, sigma_nn, h_raw) ----------

kernel void k_eval_silu_last_head_1d(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* params [[buffer(1)]],
    const device float* Gamma_b [[buffer(2)]],
    const device float* Ctx_out [[buffer(3)]],
    const device float* H_prev [[buffer(4)]],
    const device float* A_last [[buffer(5)]],
    device float* out_delta [[buffer(6)]],
    device float* out_sigma [[buffer(7)]],
    device float* out_h_raw [[buffer(8)]],
    constant uint& st_out [[buffer(9)]],
    const device float* bma_prior [[buffer(10)]],
    const device float* G_last [[buffer(11)]],
    uint b [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  if (b >= a.B) return;
  uint off_B = (a.n_layers >= 3u) ? a.off_B3 : a.off_B2;
  uint off_al = (a.n_layers >= 3u) ? a.off_alpha3 : a.off_alpha2;
  uint off_Bg = (a.n_layers >= 3u) ? a.off_B3_g : a.off_B2_g;
  uint off_gb = (a.n_layers >= 3u) ? a.off_glu_beta3 : a.off_glu_beta2;
  uint n_sg = (tg_size + 31u) / 32u;
  bool want_sigma = (a.eval_flags & 1u) != 0u;
  bool want_hraw = (a.eval_flags & 2u) != 0u;
  bool want_bma = (a.eval_flags & 4u) != 0u;
  float bma_p0 = want_bma ? bma_prior[0] : 0.0f;
  threadgroup float tg_dot[16];
  threadgroup float tg_eta[128];

  float sum_eta = 0.0f;
  float sum_prob = 0.0f;
  float wf_mean = 0.0f;
  float wf_m2 = 0.0f;

  if (a.H_pad <= 256u) {
    uint h = lid;
    bool active = (h < a.H);
    float gv = (active && a.use_film > 0u) ? Gamma_b[b * a.H + h] : 0.0f;
    float bv = (active && a.use_film > 0u) ? Ctx_out[b * (2u * a.H) + a.H + h] : 0.0f;
    float al = (active && a.use_param_act > 0u) ? params[off_al + h] : 1.0f;
    float mu = (active && a.use_glu > 0u)
                   ? (1.0f / (1.0f + exp(-clamp(params[off_gb + h], -10.0f, 10.0f))))
                   : 0.0f;
    float h_mean_acc = 0.0f;

    for (uint k = 0; k < a.K; ++k) {
      float prod = 0.0f;
      if (active) {
        uint idx = (k * a.B + b) * a.H_pad + h;
        float z = A_last[idx] + params[off_B + k * a.H + h];
        float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
        float s_val = param_act_fwd(z, sig, al);
        if (a.use_glu > 0u) {
          float g = G_last[idx] + params[off_Bg + k * a.H + h];
          float sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
          s_val = (1.0f - mu) * s_val + mu * ((g * sig_g) * z);
        }
        float hv = (a.use_film > 0u) ? (s_val * (1.0f + gv) + bv) : s_val;
        hv += 0.5f * H_prev[idx];
        if (want_hraw) h_mean_acc += hv;
        prod = hv * params[a.off_W_out + k * a.H + h];
      }
      float s_dot = simd_sum(prod);
      if (simd_lane == 0u) tg_dot[simd_id] = s_dot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (simd_id == 0u) {
        float v = (simd_lane < n_sg) ? tg_dot[simd_lane] : 0.0f;
        float tot = simd_sum(v);
        if (simd_lane == 0u) {
          float ek = tot * a.inv_sqrt_H + params[a.off_b_out + k];
          sum_eta += ek;
          if (want_bma) {
            float zc = clamp(bma_p0 + a.bma_beta * ek, -30.0f, 30.0f);
            sum_prob += 1.0f / (1.0f + exp(-zc));
          }
          if (want_sigma) {
            if (a.K <= 128u) {
              tg_eta[k] = ek;
            } else {
              float d = ek - wf_mean;
              wf_mean += d / float(k + 1u);
              wf_m2 += d * (ek - wf_mean);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0u) {
      float dv = sum_eta * a.inv_K;
      if (want_bma) {
        float pb = clamp(sum_prob * a.inv_K, 1e-7f, 1.0f - 1e-7f);
        out_delta[st_out + b] = log(pb / (1.0f - pb)) - bma_p0;
      } else {
        out_delta[st_out + b] = dv;
      }
      if (want_sigma) {
        float var_acc = 0.0f;
        if (a.K <= 128u) {
          for (uint k = 0; k < a.K; ++k) {
            float diff = tg_eta[k] - dv;
            var_acc += diff * diff;
          }
          var_acc *= a.inv_K;
        } else {
          var_acc = wf_m2 * a.inv_K;
        }
        out_sigma[st_out + b] = sqrt(max(0.0f, var_acc));
      }
    }
    if (want_hraw && active) {
      out_h_raw[b * a.H + h] = h_mean_acc * a.inv_K;
    }
  } else {
    float h_mean_arr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint k = 0; k < a.K; ++k) {
      float prod = 0.0f;
      uint slot = 0u;
      for (uint h = lid; h < a.H; h += tg_size, ++slot) {
        uint idx = (k * a.B + b) * a.H_pad + h;
        float z = A_last[idx] + params[off_B + k * a.H + h];
        float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
        float al = (a.use_param_act > 0u) ? params[off_al + h] : 1.0f;
        float s_val = param_act_fwd(z, sig, al);
        if (a.use_glu > 0u) {
          float g = G_last[idx] + params[off_Bg + k * a.H + h];
          float sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
          float mu = 1.0f / (1.0f + exp(-clamp(params[off_gb + h], -10.0f, 10.0f)));
          s_val = (1.0f - mu) * s_val + mu * ((g * sig_g) * z);
        }
        float hv = s_val;
        if (a.use_film > 0u) {
          float gv = Gamma_b[b * a.H + h];
          float bv = Ctx_out[b * (2u * a.H) + a.H + h];
          hv = s_val * (1.0f + gv) + bv;
        }
        hv += 0.5f * H_prev[idx];
        if (want_hraw && slot < 8u) h_mean_arr[slot] += hv;
        prod = fma(hv, params[a.off_W_out + k * a.H + h], prod);
      }
      float s_dot = simd_sum(prod);
      if (simd_lane == 0u) tg_dot[simd_id] = s_dot;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (simd_id == 0u) {
        float v = (simd_lane < n_sg) ? tg_dot[simd_lane] : 0.0f;
        float tot = simd_sum(v);
        if (simd_lane == 0u) {
          float ek = tot * a.inv_sqrt_H + params[a.off_b_out + k];
          sum_eta += ek;
          if (want_bma) {
            float zc = clamp(bma_p0 + a.bma_beta * ek, -30.0f, 30.0f);
            sum_prob += 1.0f / (1.0f + exp(-zc));
          }
          if (want_sigma) {
            if (a.K <= 128u) {
              tg_eta[k] = ek;
            } else {
              float d = ek - wf_mean;
              wf_mean += d / float(k + 1u);
              wf_m2 += d * (ek - wf_mean);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0u) {
      float dv = sum_eta * a.inv_K;
      if (want_bma) {
        float pb = clamp(sum_prob * a.inv_K, 1e-7f, 1.0f - 1e-7f);
        out_delta[st_out + b] = log(pb / (1.0f - pb)) - bma_p0;
      } else {
        out_delta[st_out + b] = dv;
      }
      if (want_sigma) {
        float var_acc = 0.0f;
        if (a.K <= 128u) {
          for (uint k = 0; k < a.K; ++k) {
            float diff = tg_eta[k] - dv;
            var_acc += diff * diff;
          }
          var_acc *= a.inv_K;
        } else {
          var_acc = wf_m2 * a.inv_K;
        }
        out_sigma[st_out + b] = sqrt(max(0.0f, var_acc));
      }
    }
    if (want_hraw) {
      uint slot = 0u;
      for (uint h = lid; h < a.H; h += tg_size, ++slot) {
        if (slot < 8u) {
          out_h_raw[b * a.H + h] = h_mean_arr[slot] * a.inv_K;
        }
      }
    }
  }
}

kernel void k_eval_silu_last_mc(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* params [[buffer(1)]],
    const device float* Gamma_b [[buffer(2)]],
    const device float* Ctx_out [[buffer(3)]],
    const device float* H_prev [[buffer(4)]],
    const device float* A_last [[buffer(5)]],
    device float* H_last_eval [[buffer(6)]],
    const device float* G_last [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  uint KB = a.K * a.B;
  uint tot = KB * a.H_pad;
  if (tid >= tot) return;
  uint kb = tid / a.H_pad;
  uint h = tid % a.H_pad;
  if (h >= a.H) {
    H_last_eval[tid] = 0.0f;
    return;
  }
  uint k = kb / a.B;
  uint b = kb % a.B;
  uint off_B = (a.n_layers >= 3u) ? a.off_B3 : a.off_B2;
  uint off_al = (a.n_layers >= 3u) ? a.off_alpha3 : a.off_alpha2;
  uint off_Bg = (a.n_layers >= 3u) ? a.off_B3_g : a.off_B2_g;
  uint off_gb = (a.n_layers >= 3u) ? a.off_glu_beta3 : a.off_glu_beta2;
  float z = A_last[tid] + params[off_B + k * a.H + h];
  float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
  float al = (a.use_param_act > 0u) ? params[off_al + h] : 1.0f;
  float s_val = param_act_fwd(z, sig, al);
  if (a.use_glu > 0u) {
    float g = G_last[tid] + params[off_Bg + k * a.H + h];
    float sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
    float mu = 1.0f / (1.0f + exp(-clamp(params[off_gb + h], -10.0f, 10.0f)));
    s_val = (1.0f - mu) * s_val + mu * ((g * sig_g) * z);
  }
  float hv = s_val;
  if (a.use_film > 0u) {
    float gv = Gamma_b[b * a.H + h];
    float bv = Ctx_out[b * (2u * a.H) + a.H + h];
    hv = s_val * (1.0f + gv) + bv;
  }
  H_last_eval[tid] = hv + 0.5f * H_prev[tid];
}

kernel void k_eval_head_avg_ext(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* params [[buffer(1)]],
    const device float* Eta [[buffer(2)]],
    device float* out_delta_rm [[buffer(3)]],
    device float* out_sigma [[buffer(4)]],
    constant uint& st_out [[buffer(5)]],
    const device float* bma_prior [[buffer(6)]],
    uint bi [[thread_position_in_grid]]) {
  if (bi >= a.B) return;
  uint O = a.out_dim;
  bool want_sigma = (a.eval_flags & 1u) != 0u;
  bool want_bma = (a.eval_flags & 4u) != 0u;
  float var_acc = 0.0f;
  for (uint oc = 0; oc < O; ++oc) {
    float acc = 0.0f;
    for (uint k = 0; k < a.K; ++k) {
      acc += Eta[(k * a.B + bi) * O + oc] + params[a.off_b_out + k * O + oc];
    }
    float dv = acc * a.inv_K;
    if (!want_bma) {
      out_delta_rm[(st_out + bi) * O + oc] = dv;
    }
    if (want_sigma) {
      for (uint k = 0; k < a.K; ++k) {
        float ek = Eta[(k * a.B + bi) * O + oc] + params[a.off_b_out + k * O + oc];
        float diff = ek - dv;
        var_acc += a.inv_K * diff * diff;
      }
    }
  }
  if (want_bma) {
    if (O == 1u) {
      float p0 = bma_prior[0];
      float sp = 0.0f;
      for (uint k = 0; k < a.K; ++k) {
        float ek = Eta[k * a.B + bi] + params[a.off_b_out + k];
        float zc = clamp(p0 + a.bma_beta * ek, -30.0f, 30.0f);
        sp += 1.0f / (1.0f + exp(-zc));
      }
      float pb = clamp(sp * a.inv_K, 1e-7f, 1.0f - 1e-7f);
      out_delta_rm[st_out + bi] = log(pb / (1.0f - pb)) - p0;
    } else if (O <= 64u) {
      float psum[64];
      for (uint oc = 0; oc < O; ++oc) psum[oc] = 0.0f;
      for (uint k = 0; k < a.K; ++k) {
        float mz = -1e30f;
        for (uint oc = 0; oc < O; ++oc) {
          float z = bma_prior[oc] + a.bma_beta * (Eta[(k * a.B + bi) * O + oc] + params[a.off_b_out + k * O + oc]);
          if (z > mz) mz = z;
        }
        float se = 0.0f;
        for (uint oc = 0; oc < O; ++oc) {
          float z = bma_prior[oc] + a.bma_beta * (Eta[(k * a.B + bi) * O + oc] + params[a.off_b_out + k * O + oc]);
          se += exp(clamp(z - mz, -60.0f, 0.0f));
        }
        float inv_se = 1.0f / max(1e-30f, se);
        for (uint oc = 0; oc < O; ++oc) {
          float z = bma_prior[oc] + a.bma_beta * (Eta[(k * a.B + bi) * O + oc] + params[a.off_b_out + k * O + oc]);
          psum[oc] += exp(clamp(z - mz, -60.0f, 0.0f)) * inv_se;
        }
      }
      float lmean = 0.0f;
      for (uint oc = 0; oc < O; ++oc) {
        float lv = log(clamp(psum[oc] * a.inv_K, 1e-7f, 1.0f));
        psum[oc] = lv;
        lmean += lv;
      }
      lmean /= float(O);
      for (uint oc = 0; oc < O; ++oc) {
        out_delta_rm[(st_out + bi) * O + oc] = (psum[oc] - lmean) - bma_prior[oc];
      }
    } else {
      for (uint oc = 0; oc < O; ++oc) {
        float acc = 0.0f;
        for (uint k = 0; k < a.K; ++k) {
          acc += Eta[(k * a.B + bi) * O + oc] + params[a.off_b_out + k * O + oc];
        }
        out_delta_rm[(st_out + bi) * O + oc] = acc * a.inv_K;
      }
    }
  }
  if (want_sigma) {
    out_sigma[st_out + bi] = sqrt(max(0.0f, var_acc / float(O)));
  }
}

kernel void k_eval_h_mean(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* H_last [[buffer(1)]],
    device float* out_h_raw [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint h = gid.x;
  uint b = gid.y;
  if (h >= a.H || b >= a.B) return;
  float acc = 0.0f;
  for (uint k = 0; k < a.K; ++k) {
    acc += H_last[(k * a.B + b) * a.H_pad + h];
  }
  out_h_raw[b * a.H + h] = acc * a.inv_K;
}

// ---------- M4.2: Head & Last-Layer Backward ----------

kernel void k_head_bwd_b_out(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* dEta [[buffer(1)]],
    device float* grad [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  uint k_oc = tg_id;
  uint O = a.out_dim;
  if (k_oc >= a.K * O) return;
  uint k = k_oc / O;
  uint oc = k_oc % O;
  float s = 0.0f;
  for (uint b = simd_lane; b < a.B; b += 32u) {
    s += dEta[(k * a.B + b) * O + oc];
  }
  s = simd_sum(s);
  if (simd_lane == 0u) {
    grad[a.off_b_out + k_oc] = s;
  }
}

// Fused head + last-layer backward for out_dim == 1, use_film == false
kernel void k_head_silu_last_bwd_nofilm_p1(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* H_prev [[buffer(3)]],
    const device float* A_last [[buffer(4)]],
    const device float* dEta [[buffer(5)]],
    device float* dA_last [[buffer(6)]],
    device float* part_gw [[buffer(7)]],
    device float* part_gb [[buffer(8)]],
    device float* part_ga [[buffer(9)]],
    const device float* G_last [[buffer(10)]],
    device float* dG_last [[buffer(11)]],
    device float* part_gg [[buffer(12)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  uint h = tg_id.x * 32u + lid.x;
  uint tile = tg_id.y;
  uint k = tg_id.z;
  uint b_tile = a.b_tile_head;
  uint n_b_tiles = (a.B + b_tile - 1u) / b_tile;
  uint b0 = tile * b_tile;
  uint b_end = min(b0 + b_tile, a.B);

  uint off_B = (a.n_layers >= 3u) ? a.off_B3 : a.off_B2;
  uint off_al = (a.n_layers >= 3u) ? a.off_alpha3 : a.off_alpha2;
  uint off_Bg = (a.n_layers >= 3u) ? a.off_B3_g : a.off_B2_g;
  uint off_gb = (a.n_layers >= 3u) ? a.off_glu_beta3 : a.off_glu_beta2;
  ulong dtag = (a.n_layers >= 3u) ? 4UL : 3UL;

  float gw_acc = 0.0f;
  float gb_acc = 0.0f;
  float ga_acc = 0.0f;
  float gg_acc = 0.0f;

  if (h < a.H) {
    float w_kh = params[a.off_W_out + k * a.H + h];
    float b_kh = params[off_B + k * a.H + h];
    float al_h = (a.use_param_act > 0u) ? params[off_al + h] : 1.0f;
    float bg_kh = (a.use_glu > 0u) ? params[off_Bg + k * a.H + h] : 0.0f;
    float mu = (a.use_glu > 0u)
                   ? (1.0f / (1.0f + exp(-clamp(params[off_gb + h], -10.0f, 10.0f))))
                   : 0.0f;
    float om_mu = 1.0f - mu;
    float dmu = mu * om_mu;
    for (uint b = b0 + lid.y; b < b_end; b += 4u) {
      uint kb = k * a.B + b;
      uint idx = kb * a.H_pad + h;
      int r = row_ids[a.st + b];
      float ds = (a.hid_thresh_u24 > 0u)
                     ? det_drop_scale_dev(a.batch_salt, r, dtag, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                     : 1.0f;
      float deta_sc = dEta[kb] * a.inv_sqrt_H;
      float z = A_last[idx] + b_kh;
      float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
      float a_v = param_act_fwd(z, sig, al_h);
      float s_val = a_v;
      float dphi = param_act_bwd_dphi(z, sig, al_h);
      float g = 0.0f, sig_g = 0.0f, silu_g = 0.0f;
      if (a.use_glu > 0u) {
        g = G_last[idx] + bg_kh;
        sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
        silu_g = g * sig_g;
        s_val = om_mu * a_v + mu * (silu_g * z);
      }
      float hv = s_val + 0.5f * H_prev[idx];
      float h_drop = hv * ds;
      gw_acc = fma(deta_sc, h_drop, gw_acc);
      float dh = deta_sc * w_kh * ds;
      if (a.use_glu > 0u) {
        float da = dh * (om_mu * dphi + mu * silu_g);
        float dsilu_g = sig_g + silu_g * (1.0f - sig_g);
        float dg = dh * mu * z * dsilu_g;
        dA_last[idx] = da;
        dG_last[idx] = dg;
        gb_acc += da;
        ga_acc = fma(dh * om_mu, z * (sig - 1.0f), ga_acc);
        gg_acc = fma(dh, (silu_g * z - a_v) * dmu, gg_acc);
      } else {
        float da = dh * dphi;
        dA_last[idx] = da;
        gb_acc += da;
        ga_acc = fma(dh, z * (sig - 1.0f), ga_acc);
      }
    }
  } else if (h < a.H_pad) {
    for (uint b = b0 + lid.y; b < b_end; b += 4u) {
      uint idx = (k * a.B + b) * a.H_pad + h;
      dA_last[idx] = 0.0f;
      if (a.use_glu > 0u) dG_last[idx] = 0.0f;
    }
  }

  threadgroup float tg_gw[4][32];
  threadgroup float tg_gb[4][32];
  threadgroup float tg_ga[4][32];
  threadgroup float tg_gg[4][32];
  tg_gw[lid.y][lid.x] = gw_acc;
  tg_gb[lid.y][lid.x] = gb_acc;
  tg_ga[lid.y][lid.x] = ga_acc;
  tg_gg[lid.y][lid.x] = gg_acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid.y == 0u && h < a.H) {
    float s_gw = tg_gw[0][lid.x] + tg_gw[1][lid.x] + tg_gw[2][lid.x] + tg_gw[3][lid.x];
    float s_gb = tg_gb[0][lid.x] + tg_gb[1][lid.x] + tg_gb[2][lid.x] + tg_gb[3][lid.x];
    float s_ga = tg_ga[0][lid.x] + tg_ga[1][lid.x] + tg_ga[2][lid.x] + tg_ga[3][lid.x];
    float s_gg = tg_gg[0][lid.x] + tg_gg[1][lid.x] + tg_gg[2][lid.x] + tg_gg[3][lid.x];
    uint p_idx = (k * n_b_tiles + tile) * a.H + h;
    part_gw[p_idx] = s_gw;
    part_gb[p_idx] = s_gb;
    if (a.use_param_act > 0u) part_ga[p_idx] = s_ga;
    if (a.use_glu > 0u) part_gg[p_idx] = s_gg;
  }
}

// Fused head + last-layer + FiLM backward for out_dim == 1, use_film == true
kernel void k_head_silu_last_bwd_film_p1(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* Gamma_b [[buffer(3)]],
    const device float* Ctx_out [[buffer(4)]],
    const device float* H_prev [[buffer(5)]],
    const device float* A_last [[buffer(6)]],
    const device float* dEta [[buffer(7)]],
    device float* dA_last [[buffer(8)]],
    device float* dCtx_out [[buffer(9)]],
    device float* part_gw [[buffer(10)]],
    device float* part_gb [[buffer(11)]],
    device float* part_ga [[buffer(12)]],
    const device float* G_last [[buffer(13)]],
    device float* dG_last [[buffer(14)]],
    device float* part_gg [[buffer(15)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]) {
  uint h = tg_id.x * 32u + lid.x;
  uint tile = tg_id.y;
  uint n_b_tiles = (a.B + 7u) / 8u;
  uint b0 = tile * 8u;
  uint b_0 = b0 + lid.y;
  uint b_1 = b0 + lid.y + 4u;
  bool v0 = (b_0 < a.B);
  bool v1 = (b_1 < a.B);

  uint off_B = (a.n_layers >= 3u) ? a.off_B3 : a.off_B2;
  uint off_al = (a.n_layers >= 3u) ? a.off_alpha3 : a.off_alpha2;
  uint off_Bg = (a.n_layers >= 3u) ? a.off_B3_g : a.off_B2_g;
  uint off_gb = (a.n_layers >= 3u) ? a.off_glu_beta3 : a.off_glu_beta2;
  ulong dtag = (a.n_layers >= 3u) ? 4UL : 3UL;

  int r0 = v0 ? row_ids[a.st + b_0] : 0;
  int r1 = v1 ? row_ids[a.st + b_1] : 0;
  float gv0 = (v0 && h < a.H) ? Gamma_b[b_0 * a.H + h] : 0.0f;
  float bv0 = (v0 && h < a.H) ? Ctx_out[b_0 * (2u * a.H) + a.H + h] : 0.0f;
  float gv1 = (v1 && h < a.H) ? Gamma_b[b_1 * a.H + h] : 0.0f;
  float bv1 = (v1 && h < a.H) ? Ctx_out[b_1 * (2u * a.H) + a.H + h] : 0.0f;
  float al_h = (h < a.H && a.use_param_act > 0u) ? params[off_al + h] : 1.0f;
  float mu = (h < a.H && a.use_glu > 0u)
                 ? (1.0f / (1.0f + exp(-clamp(params[off_gb + h], -10.0f, 10.0f))))
                 : 0.0f;
  float om_mu = 1.0f - mu;
  float dmu = mu * om_mu;
  float om_g0 = 1.0f - gv0 * gv0;
  float om_g1 = 1.0f - gv1 * gv1;
  float op_g0 = 1.0f + gv0;
  float op_g1 = 1.0f + gv1;

  float dg0 = 0.0f, db0 = 0.0f;
  float dg1 = 0.0f, db1 = 0.0f;

  threadgroup float tg_gw[4][32];
  threadgroup float tg_gb[4][32];
  threadgroup float tg_ga[4][32];
  threadgroup float tg_gg[4][32];

  for (uint k = 0; k < a.K; ++k) {
    float gw_k = 0.0f;
    float gb_k = 0.0f;
    float ga_k = 0.0f;
    float gg_k = 0.0f;
    if (h < a.H) {
      float w_kh = params[a.off_W_out + k * a.H + h];
      float b_kh = params[off_B + k * a.H + h];
      float bg_kh = (a.use_glu > 0u) ? params[off_Bg + k * a.H + h] : 0.0f;
      if (v0) {
        uint kb = k * a.B + b_0;
        uint idx = kb * a.H_pad + h;
        float ds = (a.hid_thresh_u24 > 0u)
                       ? det_drop_scale_dev(a.batch_salt, r0, dtag, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                       : 1.0f;
        float deta_sc = dEta[kb] * a.inv_sqrt_H;
        float z = A_last[idx] + b_kh;
        float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
        float a_v = param_act_fwd(z, sig, al_h);
        float s_val = a_v;
        float dphi = param_act_bwd_dphi(z, sig, al_h);
        float g = 0.0f, sig_g = 0.0f, silu_g = 0.0f;
        if (a.use_glu > 0u) {
          g = G_last[idx] + bg_kh;
          sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
          silu_g = g * sig_g;
          s_val = om_mu * a_v + mu * (silu_g * z);
        }
        float hv = s_val * op_g0 + bv0 + 0.5f * H_prev[idx];
        gw_k = fma(deta_sc, hv * ds, gw_k);
        float dh = deta_sc * w_kh * ds;
        dg0 = fma(dh * s_val, om_g0, dg0);
        db0 += dh;
        float ds_act = dh * op_g0;
        if (a.use_glu > 0u) {
          float da = ds_act * (om_mu * dphi + mu * silu_g);
          float dsilu_g = sig_g + silu_g * (1.0f - sig_g);
          dA_last[idx] = da;
          dG_last[idx] = ds_act * mu * z * dsilu_g;
          gb_k += da;
          ga_k = fma(ds_act * om_mu, z * (sig - 1.0f), ga_k);
          gg_k = fma(ds_act, (silu_g * z - a_v) * dmu, gg_k);
        } else {
          float da = ds_act * dphi;
          dA_last[idx] = da;
          gb_k += da;
          ga_k = fma(ds_act, z * (sig - 1.0f), ga_k);
        }
      }
      if (v1) {
        uint kb = k * a.B + b_1;
        uint idx = kb * a.H_pad + h;
        float ds = (a.hid_thresh_u24 > 0u)
                       ? det_drop_scale_dev(a.batch_salt, r1, dtag, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                       : 1.0f;
        float deta_sc = dEta[kb] * a.inv_sqrt_H;
        float z = A_last[idx] + b_kh;
        float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
        float a_v = param_act_fwd(z, sig, al_h);
        float s_val = a_v;
        float dphi = param_act_bwd_dphi(z, sig, al_h);
        float g = 0.0f, sig_g = 0.0f, silu_g = 0.0f;
        if (a.use_glu > 0u) {
          g = G_last[idx] + bg_kh;
          sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
          silu_g = g * sig_g;
          s_val = om_mu * a_v + mu * (silu_g * z);
        }
        float hv = s_val * op_g1 + bv1 + 0.5f * H_prev[idx];
        gw_k = fma(deta_sc, hv * ds, gw_k);
        float dh = deta_sc * w_kh * ds;
        dg1 = fma(dh * s_val, om_g1, dg1);
        db1 += dh;
        float ds_act = dh * op_g1;
        if (a.use_glu > 0u) {
          float da = ds_act * (om_mu * dphi + mu * silu_g);
          float dsilu_g = sig_g + silu_g * (1.0f - sig_g);
          dA_last[idx] = da;
          dG_last[idx] = ds_act * mu * z * dsilu_g;
          gb_k += da;
          ga_k = fma(ds_act * om_mu, z * (sig - 1.0f), ga_k);
          gg_k = fma(ds_act, (silu_g * z - a_v) * dmu, gg_k);
        } else {
          float da = ds_act * dphi;
          dA_last[idx] = da;
          gb_k += da;
          ga_k = fma(ds_act, z * (sig - 1.0f), ga_k);
        }
      }
    } else if (h < a.H_pad) {
      if (v0) {
        uint idx = (k * a.B + b_0) * a.H_pad + h;
        dA_last[idx] = 0.0f;
        if (a.use_glu > 0u) dG_last[idx] = 0.0f;
      }
      if (v1) {
        uint idx = (k * a.B + b_1) * a.H_pad + h;
        dA_last[idx] = 0.0f;
        if (a.use_glu > 0u) dG_last[idx] = 0.0f;
      }
    }

    tg_gw[lid.y][lid.x] = gw_k;
    tg_gb[lid.y][lid.x] = gb_k;
    tg_ga[lid.y][lid.x] = ga_k;
    tg_gg[lid.y][lid.x] = gg_k;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y == 0u && h < a.H) {
      float s_gw = tg_gw[0][lid.x] + tg_gw[1][lid.x] + tg_gw[2][lid.x] + tg_gw[3][lid.x];
      float s_gb = tg_gb[0][lid.x] + tg_gb[1][lid.x] + tg_gb[2][lid.x] + tg_gb[3][lid.x];
      float s_ga = tg_ga[0][lid.x] + tg_ga[1][lid.x] + tg_ga[2][lid.x] + tg_ga[3][lid.x];
      float s_gg = tg_gg[0][lid.x] + tg_gg[1][lid.x] + tg_gg[2][lid.x] + tg_gg[3][lid.x];
      uint p_idx = (k * n_b_tiles + tile) * a.H + h;
      part_gw[p_idx] = s_gw;
      part_gb[p_idx] = s_gb;
      if (a.use_param_act > 0u) part_ga[p_idx] = s_ga;
      if (a.use_glu > 0u) part_gg[p_idx] = s_gg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (h < a.H) {
    if (v0) {
      dCtx_out[b_0 * (2u * a.H) + h] = dg0;
      dCtx_out[b_0 * (2u * a.H) + a.H + h] = db0;
    }
    if (v1) {
      dCtx_out[b_1 * (2u * a.H) + h] = dg1;
      dCtx_out[b_1 * (2u * a.H) + a.H + h] = db1;
    }
  }
}

// Multiclass (out_dim > 1) last-layer backward (recomputes sig/s_val from A_last)
kernel void k_silu_last_mc_bwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* Gamma_b [[buffer(3)]],
    const device float* A_last [[buffer(4)]],
    device float* dH_last [[buffer(5)]],
    device float* dA_last [[buffer(6)]],
    device float* dCtx_out [[buffer(7)]],
    device float* part_ga [[buffer(8)]],
    const device float* G_last [[buffer(9)]],
    device float* dG_last [[buffer(10)]],
    device float* part_gg [[buffer(11)]],
    uint tid [[thread_position_in_grid]]) {
  uint tot = a.B * a.H_pad;
  if (tid >= tot) return;
  uint b = tid / a.H_pad;
  uint h = tid % a.H_pad;
  if (h >= a.H) {
    for (uint k = 0; k < a.K; ++k) {
      uint idx = (k * a.B + b) * a.H_pad + h;
      dA_last[idx] = 0.0f;
      if (a.use_glu > 0u) dG_last[idx] = 0.0f;
    }
    return;
  }
  int r = row_ids[a.st + b];
  float gv = (a.use_film > 0u) ? Gamma_b[b * a.H + h] : 0.0f;
  float dg_acc = 0.0f;
  float db_acc = 0.0f;
  float ga_acc = 0.0f;
  float gg_acc = 0.0f;
  uint off_B = (a.n_layers >= 3u) ? a.off_B3 : a.off_B2;
  uint off_al = (a.n_layers >= 3u) ? a.off_alpha3 : a.off_alpha2;
  uint off_Bg = (a.n_layers >= 3u) ? a.off_B3_g : a.off_B2_g;
  uint off_gb = (a.n_layers >= 3u) ? a.off_glu_beta3 : a.off_glu_beta2;
  float al_h = (a.use_param_act > 0u) ? params[off_al + h] : 1.0f;
  float mu = (a.use_glu > 0u)
                 ? (1.0f / (1.0f + exp(-clamp(params[off_gb + h], -10.0f, 10.0f))))
                 : 0.0f;
  float om_mu = 1.0f - mu;
  float dmu = mu * om_mu;
  ulong dtag = (a.n_layers >= 3u) ? 4UL : 3UL;

  for (uint k = 0; k < a.K; ++k) {
    uint idx = (k * a.B + b) * a.H_pad + h;
    float dhv = dH_last[idx];
    if (a.hid_thresh_u24 > 0u) {
      dhv *= det_drop_scale_dev(a.batch_salt, r, dtag, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid);
      dH_last[idx] = dhv;
    }
    float z = A_last[idx] + params[off_B + k * a.H + h];
    float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
    float a_v = param_act_fwd(z, sig, al_h);
    float s_val = a_v;
    float dphi = param_act_bwd_dphi(z, sig, al_h);
    float g = 0.0f, sig_g = 0.0f, silu_g = 0.0f;
    if (a.use_glu > 0u) {
      g = G_last[idx] + params[off_Bg + k * a.H + h];
      sig_g = 1.0f / (1.0f + exp(-clamp(g, -20.0f, 20.0f)));
      silu_g = g * sig_g;
      s_val = om_mu * a_v + mu * (silu_g * z);
    }
    float ds_act = dhv;
    if (a.use_film > 0u) {
      dg_acc = fma(dhv * s_val, (1.0f - gv * gv), dg_acc);
      db_acc += dhv;
      ds_act = dhv * (1.0f + gv);
    }
    if (a.use_glu > 0u) {
      dA_last[idx] = ds_act * (om_mu * dphi + mu * silu_g);
      float dsilu_g = sig_g + silu_g * (1.0f - sig_g);
      dG_last[idx] = ds_act * mu * z * dsilu_g;
      ga_acc = fma(ds_act * om_mu, z * (sig - 1.0f), ga_acc);
      gg_acc = fma(ds_act, (silu_g * z - a_v) * dmu, gg_acc);
    } else {
      dA_last[idx] = ds_act * dphi;
      ga_acc = fma(ds_act, z * (sig - 1.0f), ga_acc);
    }
  }
  if (a.use_param_act > 0u) {
    part_ga[b * a.H + h] = ga_acc;
  }
  if (a.use_glu > 0u) {
    part_gg[b * a.H + h] = gg_acc;
  }
  if (a.use_film > 0u) {
    dCtx_out[b * (2u * a.H) + h] = dg_acc;
    dCtx_out[b * (2u * a.H) + a.H + h] = db_acc;
  }
}

// Coalesced 2D bias reduction into grad[off_B_dst + k * H + h]
kernel void k_reduce_b_last_2d(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* dMat [[buffer(1)]],
    device float* grad [[buffer(2)]],
    constant uint& off_B_dst [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]) {
  uint h = tg_id.x * 32u + lid.x;
  uint k = tg_id.y;
  float s = 0.0f;
  if (h < a.H && k < a.K) {
    for (uint b = lid.y; b < a.B; b += 4u) {
      s += dMat[(k * a.B + b) * a.H_pad + h];
    }
  }
  threadgroup float tg_s[4][32];
  tg_s[lid.y][lid.x] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid.y == 0u && h < a.H && k < a.K) {
    grad[off_B_dst + k * a.H + h] = tg_s[0][lid.x] + tg_s[1][lid.x] + tg_s[2][lid.x] + tg_s[3][lid.x];
  }
}

// ---------- M1: Split-K Batched GEMM Reductions ----------

kernel void k_splitk_reduce_sq(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint4& dims [[buffer(2)]], // x=H, y=H_pad, z=split_k, w=dst_offset
    uint2 gid [[thread_position_in_grid]]) {
  uint c = gid.x;
  uint r = gid.y;
  uint H = dims.x;
  uint H_pad = dims.y;
  uint sk = dims.z;
  if (c >= H || r >= H) return;
  uint mat_stride = H_pad * H_pad;
  uint base = r * H_pad + c;
  float acc = 0.0f;
  for (uint s = 0; s < sk; ++s) {
    acc += src[s * mat_stride + base];
  }
  dst[dims.w + r * H + c] = acc;
}

kernel void k_splitk_reduce_rect4(
    const device float4* src [[buffer(0)]],
    device float4* dst [[buffer(1)]],
    constant uint4& dims [[buffer(2)]], // x=d_in, y=d_in_pad, z=KH_pad_div4, w=split_k
    uint2 gid [[thread_position_in_grid]]) {
  uint c4 = gid.x;
  uint r = gid.y;
  uint d_in = dims.x;
  uint d_in_pad = dims.y;
  uint kh4 = dims.z;
  uint sk = dims.w;
  if (c4 >= kh4 || r >= d_in) return;
  uint mat_stride4 = d_in_pad * kh4;
  uint base4 = r * kh4 + c4;
  float4 acc = float4(0.0f);
  for (uint s = 0; s < sk; ++s) {
    acc += src[s * mat_stride4 + base4];
  }
  dst[base4] = acc;
}

// ---------- M3: Fused Tiled RMSNorm + Adapter + SiLU Backward + In-Register Partial Reduction ----------

kernel void k_rmsnorm_r3_bwd_fused_p1(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* dH2_norm [[buffer(3)]],
    const device float* H2 [[buffer(4)]],
    const device float* A2 [[buffer(5)]],
    const device float* rms_inv2 [[buffer(6)]],
    const device float* dEta [[buffer(7)]],
    const device float* dH3 [[buffer(8)]],
    device float* dA2 [[buffer(9)]],
    device float* dH2 [[buffer(10)]],
    device float* part_r [[buffer(11)]],
    device float* part_b [[buffer(12)]],
    device float* part_ga [[buffer(13)]],
    const device float* G2 [[buffer(14)]],
    device float* dG2 [[buffer(15)]],
    device float* part_gg [[buffer(16)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint lid = lid2.x;
  uint tg_size = tg_size2.x;
  uint tile = tg_id.x;
  uint k = tg_id.y;
  uint b_tile = a.b_tile_rms;
  uint n_b_tiles = (a.B + b_tile - 1u) / b_tile;
  uint b0 = tile * b_tile;
  uint b_end = min(b0 + b_tile, a.B);
  uint n_sg = (tg_size + 31u) / 32u;
  threadgroup float tg_ms[16];

  uint h = lid;
  bool active = (h < a.H);
  float r3_v = active ? params[a.off_R3 + k * a.H + h] : 0.0f;
  float b2_v = active ? params[a.off_B2 + k * a.H + h] : 0.0f;
  float al2_v = (active && a.use_param_act > 0u) ? params[a.off_alpha2 + h] : 1.0f;
  float b2g_v = (active && a.use_glu > 0u) ? params[a.off_B2_g + k * a.H + h] : 0.0f;
  float mu2 = (active && a.use_glu > 0u)
                  ? (1.0f / (1.0f + exp(-clamp(params[a.off_glu_beta2 + h], -10.0f, 10.0f))))
                  : 0.0f;
  float om_mu2 = 1.0f - mu2;
  float dmu2 = mu2 * om_mu2;
  float wout_v = (active && a.out_dim == 1u && a.task_type != 2u) ? params[a.off_W_out + k * a.H + h] : 0.0f;

  float gr3_acc = 0.0f;
  float gb2_acc = 0.0f;
  float ga2_acc = 0.0f;
  float gg2_acc = 0.0f;

  for (uint b = b0; b < b_end; ++b) {
    uint kb = k * a.B + b;
    uint idx = kb * a.H_pad + h;
    int r = row_ids[a.st + b];
    float inv_r = rms_inv2[kb];
    float h2n = 0.0f;
    float g_yn = 0.0f;
    if (active) {
      float h2v = H2[idx];
      h2n = h2v * inv_r;
      float dh2n = dH2_norm[idx];
      float ds3 = (a.hid_thresh_u24 > 0u)
                      ? det_drop_scale_dev(a.batch_salt, r, 3UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                      : 1.0f;
      g_yn = dh2n * r3_v * ds3;
      gr3_acc = fma(dh2n * h2n, ds3, gr3_acc);
    } else if (h < a.H_pad) {
      dA2[idx] = 0.0f;
      dH2[idx] = 0.0f;
      if (a.use_glu > 0u) dG2[idx] = 0.0f;
    }

    float s_ms = simd_sum(g_yn * h2n);
    if (simd_lane == 0u) tg_ms[simd_id] = s_ms;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
      float v = (simd_lane < n_sg) ? tg_ms[simd_lane] : 0.0f;
      float tot = simd_sum(v);
      if (simd_lane == 0u) tg_ms[0] = tot * a.inv_H_f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ms_val = tg_ms[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      float dnorm = inv_r * (g_yn - h2n * ms_val);
      float dh3;
      if (a.out_dim == 1u && a.task_type != 2u) {
        float ds4 = (a.hid_thresh_u24 > 0u)
                        ? det_drop_scale_dev(a.batch_salt, r, 4UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                        : 1.0f;
        dh3 = dEta[kb] * a.inv_sqrt_H * wout_v * ds4;
      } else {
        dh3 = dH3[idx];
      }
      float dh2 = dnorm + 0.5f * dh3;
      dH2[idx] = dh2;
      float z2 = A2[idx] + b2_v;
      float sig2 = 1.0f / (1.0f + exp(-clamp(z2, -20.0f, 20.0f)));
      float dphi2 = param_act_bwd_dphi(z2, sig2, al2_v);
      if (a.use_glu > 0u) {
        float a_v2 = param_act_fwd(z2, sig2, al2_v);
        float g2 = G2[idx] + b2g_v;
        float sig_g2 = 1.0f / (1.0f + exp(-clamp(g2, -20.0f, 20.0f)));
        float silu_g2 = g2 * sig_g2;
        float dsilu_g2 = sig_g2 + silu_g2 * (1.0f - sig_g2);
        float da2 = dh2 * (om_mu2 * dphi2 + mu2 * silu_g2);
        dA2[idx] = da2;
        dG2[idx] = dh2 * mu2 * z2 * dsilu_g2;
        gb2_acc += da2;
        ga2_acc = fma(dh2 * om_mu2, z2 * (sig2 - 1.0f), ga2_acc);
        gg2_acc = fma(dh2, (silu_g2 * z2 - a_v2) * dmu2, gg2_acc);
      } else {
        float da2 = dh2 * dphi2;
        dA2[idx] = da2;
        gb2_acc += da2;
        ga2_acc = fma(dh2, z2 * (sig2 - 1.0f), ga2_acc);
      }
    }
  }

  if (active) {
    uint p_idx = (k * n_b_tiles + tile) * a.H + h;
    part_r[p_idx] = gr3_acc;
    part_b[p_idx] = gb2_acc;
    if (a.use_param_act > 0u) part_ga[p_idx] = ga2_acc;
    if (a.use_glu > 0u) part_gg[p_idx] = gg2_acc;
  }
}

kernel void k_rmsnorm_r3_bwd_fused_p1_large(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* dH2_norm [[buffer(3)]],
    const device float* H2 [[buffer(4)]],
    const device float* A2 [[buffer(5)]],
    const device float* rms_inv2 [[buffer(6)]],
    const device float* dEta [[buffer(7)]],
    const device float* dH3 [[buffer(8)]],
    device float* dA2 [[buffer(9)]],
    device float* dH2 [[buffer(10)]],
    device float* part_r [[buffer(11)]],
    device float* part_b [[buffer(12)]],
    device float* part_ga [[buffer(13)]],
    const device float* G2 [[buffer(14)]],
    device float* dG2 [[buffer(15)]],
    device float* part_gg [[buffer(16)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint lid = lid2.x;
  uint tg_size = tg_size2.x;
  uint tile = tg_id.x;
  uint k = tg_id.y;
  uint b_tile = a.b_tile_rms;
  uint n_b_tiles = (a.B + b_tile - 1u) / b_tile;
  uint b0 = tile * b_tile;
  uint b_end = min(b0 + b_tile, a.B);
  uint n_sg = (tg_size + 31u) / 32u;
  threadgroup float tg_ms[16];

  float gr3_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float gb2_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float ga2_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float gg2_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (uint b = b0; b < b_end; ++b) {
    uint kb = k * a.B + b;
    uint kbh_base = kb * a.H_pad;
    int r = row_ids[a.st + b];
    float inv_r = rms_inv2[kb];
    float ms_part = 0.0f;
    float g_yn_arr[8];
    float h2n_arr[8];

    uint slot = 0u;
    for (uint h = lid; h < a.H_pad; h += tg_size, ++slot) {
      if (h < a.H) {
        float h2n = H2[kbh_base + h] * inv_r;
        float dh2n = dH2_norm[kbh_base + h];
        float ds3 = (a.hid_thresh_u24 > 0u)
                        ? det_drop_scale_dev(a.batch_salt, r, 3UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                        : 1.0f;
        float g_yn = dh2n * params[a.off_R3 + k * a.H + h] * ds3;
        ms_part = fma(g_yn, h2n, ms_part);
        if (slot < 8u) {
          g_yn_arr[slot] = g_yn;
          h2n_arr[slot] = h2n;
          gr3_acc[slot] = fma(dh2n * h2n, ds3, gr3_acc[slot]);
        }
      } else {
        dA2[kbh_base + h] = 0.0f;
        dH2[kbh_base + h] = 0.0f;
        if (a.use_glu > 0u) dG2[kbh_base + h] = 0.0f;
      }
    }

    float s_ms = simd_sum(ms_part);
    if (simd_lane == 0u) tg_ms[simd_id] = s_ms;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
      float v = (simd_lane < n_sg) ? tg_ms[simd_lane] : 0.0f;
      float tot = simd_sum(v);
      if (simd_lane == 0u) tg_ms[0] = tot * a.inv_H_f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ms_val = tg_ms[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    slot = 0u;
    for (uint h = lid; h < a.H; h += tg_size, ++slot) {
      float g_yn = g_yn_arr[slot];
      float h2n = h2n_arr[slot];
      float dnorm = inv_r * (g_yn - h2n * ms_val);
      float dh3;
      if (a.out_dim == 1u && a.task_type != 2u) {
        float ds4 = (a.hid_thresh_u24 > 0u)
                        ? det_drop_scale_dev(a.batch_salt, r, 4UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                        : 1.0f;
        dh3 = dEta[kb] * a.inv_sqrt_H * params[a.off_W_out + k * a.H + h] * ds4;
      } else {
        dh3 = dH3[kbh_base + h];
      }
      float dh2 = dnorm + 0.5f * dh3;
      dH2[kbh_base + h] = dh2;
      float z2 = A2[kbh_base + h] + params[a.off_B2 + k * a.H + h];
      float sig2 = 1.0f / (1.0f + exp(-clamp(z2, -20.0f, 20.0f)));
      float al2_v = (a.use_param_act > 0u) ? params[a.off_alpha2 + h] : 1.0f;
      float dphi2 = param_act_bwd_dphi(z2, sig2, al2_v);
      if (a.use_glu > 0u) {
        float a_v2 = param_act_fwd(z2, sig2, al2_v);
        float g2 = G2[kbh_base + h] + params[a.off_B2_g + k * a.H + h];
        float sig_g2 = 1.0f / (1.0f + exp(-clamp(g2, -20.0f, 20.0f)));
        float silu_g2 = g2 * sig_g2;
        float dsilu_g2 = sig_g2 + silu_g2 * (1.0f - sig_g2);
        float mu2 = 1.0f / (1.0f + exp(-clamp(params[a.off_glu_beta2 + h], -10.0f, 10.0f)));
        float om_mu2 = 1.0f - mu2;
        float da2 = dh2 * (om_mu2 * dphi2 + mu2 * silu_g2);
        dA2[kbh_base + h] = da2;
        dG2[kbh_base + h] = dh2 * mu2 * z2 * dsilu_g2;
        if (slot < 8u) {
          gb2_acc[slot] += da2;
          ga2_acc[slot] = fma(dh2 * om_mu2, z2 * (sig2 - 1.0f), ga2_acc[slot]);
          gg2_acc[slot] = fma(dh2, (silu_g2 * z2 - a_v2) * (mu2 * om_mu2), gg2_acc[slot]);
        }
      } else {
        float da2 = dh2 * dphi2;
        dA2[kbh_base + h] = da2;
        if (slot < 8u) {
          gb2_acc[slot] += da2;
          ga2_acc[slot] = fma(dh2, z2 * (sig2 - 1.0f), ga2_acc[slot]);
        }
      }
    }
  }

  uint slot = 0u;
  for (uint h = lid; h < a.H; h += tg_size, ++slot) {
    if (slot < 8u) {
      uint p_idx = (k * n_b_tiles + tile) * a.H + h;
      part_r[p_idx] = gr3_acc[slot];
      part_b[p_idx] = gb2_acc[slot];
      if (a.use_param_act > 0u) part_ga[p_idx] = ga2_acc[slot];
      if (a.use_glu > 0u) part_gg[p_idx] = gg2_acc[slot];
    }
  }
}

kernel void k_rmsnorm_r2_bwd_fused_p1(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* dH1_norm [[buffer(3)]],
    const device float* H1 [[buffer(4)]],
    const device float* A1 [[buffer(5)]],
    const device float* rms_inv1 [[buffer(6)]],
    const device float* dEta [[buffer(7)]],
    const device float* dH2 [[buffer(8)]],
    device float* dA1 [[buffer(9)]],
    device float* part_r [[buffer(10)]],
    device float* part_b [[buffer(11)]],
    device float* part_ga [[buffer(12)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint lid = lid2.x;
  uint tg_size = tg_size2.x;
  uint tile = tg_id.x;
  uint k = tg_id.y;
  uint b_tile = a.b_tile_rms;
  uint n_b_tiles = (a.B + b_tile - 1u) / b_tile;
  uint b0 = tile * b_tile;
  uint b_end = min(b0 + b_tile, a.B);
  uint n_sg = (tg_size + 31u) / 32u;
  threadgroup float tg_ms[16];

  uint h = lid;
  bool active = (h < a.H);
  float r2_v = active ? params[a.off_R2 + k * a.H + h] : 0.0f;
  float b1_v = active ? params[a.off_B1 + k * a.H + h] : 0.0f;
  float al1_v = (active && a.use_param_act > 0u) ? params[a.off_alpha1 + h] : 1.0f;
  bool recomp_dh2 = (a.n_layers < 3u && a.out_dim == 1u && a.task_type != 2u);
  float wout_v = (active && recomp_dh2) ? params[a.off_W_out + k * a.H + h] : 0.0f;

  float gr2_acc = 0.0f;
  float gb1_acc = 0.0f;
  float ga1_acc = 0.0f;

  for (uint b = b0; b < b_end; ++b) {
    uint kb = k * a.B + b;
    uint kbh_idx = kb * a.H_pad + h;
    uint a1_idx = (b * a.K + k) * a.H_pad + h;
    int r = row_ids[a.st + b];
    float inv_r = rms_inv1[kb];
    float h1v = 0.0f;
    float h1n = 0.0f;
    float g_yn = 0.0f;

    if (active) {
      h1v = H1[kbh_idx];
      h1n = h1v * inv_r;
      float dh1n = dH1_norm[kbh_idx];
      float ds2 = (a.hid_thresh_u24 > 0u)
                      ? det_drop_scale_dev(a.batch_salt, r, 2UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                      : 1.0f;
      g_yn = dh1n * r2_v * ds2;
      gr2_acc = fma(dh1n * h1n, ds2, gr2_acc);
    } else if (h < a.H_pad) {
      dA1[a1_idx] = 0.0f;
    }

    float s_ms = simd_sum(g_yn * h1n);
    if (simd_lane == 0u) tg_ms[simd_id] = s_ms;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
      float v = (simd_lane < n_sg) ? tg_ms[simd_lane] : 0.0f;
      float tot = simd_sum(v);
      if (simd_lane == 0u) tg_ms[0] = tot * a.inv_H_f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ms_val = tg_ms[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      float dnorm = inv_r * (g_yn - h1n * ms_val);
      float dh2;
      if (recomp_dh2) {
        float ds3 = (a.hid_thresh_u24 > 0u)
                        ? det_drop_scale_dev(a.batch_salt, r, 3UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                        : 1.0f;
        dh2 = dEta[kb] * a.inv_sqrt_H * wout_v * ds3;
      } else {
        dh2 = dH2[kbh_idx];
      }
      float dh1 = dnorm + 0.5f * dh2;
      float z1 = A1[a1_idx] + b1_v;
      float sig1 = 1.0f / (1.0f + exp(-clamp(z1, -20.0f, 20.0f)));
      float da1 = dh1 * param_act_bwd_dphi(z1, sig1, al1_v);
      dA1[a1_idx] = da1;
      gb1_acc += da1;
      ga1_acc = fma(dh1, z1 * (sig1 - 1.0f), ga1_acc);
    }
  }

  if (active) {
    uint p_idx = (k * n_b_tiles + tile) * a.H + h;
    part_r[p_idx] = gr2_acc;
    part_b[p_idx] = gb1_acc;
    if (a.use_param_act > 0u) part_ga[p_idx] = ga1_acc;
  }
}

kernel void k_rmsnorm_r2_bwd_fused_p1_large(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* dH1_norm [[buffer(3)]],
    const device float* H1 [[buffer(4)]],
    const device float* A1 [[buffer(5)]],
    const device float* rms_inv1 [[buffer(6)]],
    const device float* dEta [[buffer(7)]],
    const device float* dH2 [[buffer(8)]],
    device float* dA1 [[buffer(9)]],
    device float* part_r [[buffer(10)]],
    device float* part_b [[buffer(11)]],
    device float* part_ga [[buffer(12)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint lid = lid2.x;
  uint tg_size = tg_size2.x;
  uint tile = tg_id.x;
  uint k = tg_id.y;
  uint b_tile = a.b_tile_rms;
  uint n_b_tiles = (a.B + b_tile - 1u) / b_tile;
  uint b0 = tile * b_tile;
  uint b_end = min(b0 + b_tile, a.B);
  uint n_sg = (tg_size + 31u) / 32u;
  threadgroup float tg_ms[16];
  bool recomp_dh2 = (a.n_layers < 3u && a.out_dim == 1u && a.task_type != 2u);

  float gr2_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float gb1_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float ga1_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (uint b = b0; b < b_end; ++b) {
    uint kb = k * a.B + b;
    uint kbh_base = kb * a.H_pad;
    uint a1_base = (b * a.K + k) * a.H_pad;
    int r = row_ids[a.st + b];
    float inv_r = rms_inv1[kb];
    float ms_part = 0.0f;
    float g_yn_arr[8];
    float h1n_arr[8];

    uint slot = 0u;
    for (uint h = lid; h < a.H_pad; h += tg_size, ++slot) {
      if (h < a.H) {
        float h1v = H1[kbh_base + h];
        float h1n = h1v * inv_r;
        float dh1n = dH1_norm[kbh_base + h];
        float ds2 = (a.hid_thresh_u24 > 0u)
                        ? det_drop_scale_dev(a.batch_salt, r, 2UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                        : 1.0f;
        float g_yn = dh1n * params[a.off_R2 + k * a.H + h] * ds2;
        ms_part = fma(g_yn, h1n, ms_part);
        if (slot < 8u) {
          g_yn_arr[slot] = g_yn;
          h1n_arr[slot] = h1n;
          gr2_acc[slot] = fma(dh1n * h1n, ds2, gr2_acc[slot]);
        }
      } else {
        dA1[a1_base + h] = 0.0f;
      }
    }

    float s_ms = simd_sum(ms_part);
    if (simd_lane == 0u) tg_ms[simd_id] = s_ms;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
      float v = (simd_lane < n_sg) ? tg_ms[simd_lane] : 0.0f;
      float tot = simd_sum(v);
      if (simd_lane == 0u) tg_ms[0] = tot * a.inv_H_f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ms_val = tg_ms[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    slot = 0u;
    for (uint h = lid; h < a.H; h += tg_size, ++slot) {
      float g_yn = g_yn_arr[slot];
      float h1n = h1n_arr[slot];
      float dnorm = inv_r * (g_yn - h1n * ms_val);
      float dh2;
      if (recomp_dh2) {
        float ds3 = (a.hid_thresh_u24 > 0u)
                        ? det_drop_scale_dev(a.batch_salt, r, 3UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                        : 1.0f;
        dh2 = dEta[kb] * a.inv_sqrt_H * params[a.off_W_out + k * a.H + h] * ds3;
      } else {
        dh2 = dH2[kbh_base + h];
      }
      float dh1 = dnorm + 0.5f * dh2;
      float z1 = A1[a1_base + h] + params[a.off_B1 + k * a.H + h];
      float sig1 = 1.0f / (1.0f + exp(-clamp(z1, -20.0f, 20.0f)));
      float al1_v = (a.use_param_act > 0u) ? params[a.off_alpha1 + h] : 1.0f;
      float da1 = dh1 * param_act_bwd_dphi(z1, sig1, al1_v);
      dA1[a1_base + h] = da1;
      if (slot < 8u) {
        gb1_acc[slot] += da1;
        ga1_acc[slot] = fma(dh1, z1 * (sig1 - 1.0f), ga1_acc[slot]);
      }
    }
  }

  uint slot = 0u;
  for (uint h = lid; h < a.H; h += tg_size, ++slot) {
    if (slot < 8u) {
      uint p_idx = (k * n_b_tiles + tile) * a.H + h;
      part_r[p_idx] = gr2_acc[slot];
      part_b[p_idx] = gb1_acc[slot];
      if (a.use_param_act > 0u) part_ga[p_idx] = ga1_acc[slot];
    }
  }
}

// Phase-2 coalesced reduction for (grad_W_out/grad_B_last), (grad_R3/grad_B2), (grad_R2/grad_B1)
kernel void k_reduce_pair_p2(
    const device float* part_a [[buffer(0)]],
    const device float* part_b [[buffer(1)]],
    device float* grad [[buffer(2)]],
    constant uint4& p0 [[buffer(3)]], // x=K, y=H, z=n_tiles, w=off_a
    constant uint& off_b [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  uint h = gid.x;
  uint k = gid.y;
  uint K = p0.x;
  uint H = p0.y;
  uint n_tiles = p0.z;
  if (h >= H || k >= K) return;
  float sa = 0.0f;
  float sb = 0.0f;
  uint base = k * n_tiles * H + h;
  for (uint t = 0; t < n_tiles; ++t) {
    uint idx = base + t * H;
    sa += part_a[idx];
    sb += part_b[idx];
  }
  uint kh = k * H + h;
  grad[p0.w + kh] = sa;
  grad[off_b + kh] = sb;
}

// Deterministic reduction for grad_alpha across k=0..K-1 and t=0..n_tiles-1
kernel void k_reduce_alpha_p2(
    const device float* part_ga [[buffer(0)]],
    device float* grad [[buffer(1)]],
    constant uint4& p0 [[buffer(2)]], // x=K, y=H, z=n_tiles, w=off_alpha
    uint h [[thread_position_in_grid]]) {
  uint K = p0.x;
  uint H = p0.y;
  uint n_tiles = p0.z;
  if (h >= H) return;
  float s = 0.0f;
  for (uint k = 0; k < K; ++k) {
    uint base = k * n_tiles * H + h;
    for (uint t = 0; t < n_tiles; ++t) {
      s += part_ga[base + t * H];
    }
  }
  grad[p0.w + h] = s;
}

// Deterministic reduction for multiclass last-layer grad_alpha across b=0..B-1
kernel void k_reduce_alpha_mc(
    const device float* part_ga [[buffer(0)]],
    device float* grad [[buffer(1)]],
    constant uint4& p0 [[buffer(2)]], // x=B, y=H, z=off_alpha, w=0
    uint h [[thread_position_in_grid]]) {
  uint B = p0.x;
  uint H = p0.y;
  if (h >= H) return;
  float s = 0.0f;
  for (uint b = 0; b < B; ++b) {
    s += part_ga[b * H + h];
  }
  grad[p0.z + h] = s;
}

// ---------- M4.3: Custom Coalesced 2D FiLM Backward ----------

kernel void k_film_bwd_custom(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* C_b [[buffer(1)]],
    const device float* dCtx_out [[buffer(2)]],
    device float* grad [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]]) {
  uint col = tg_id.x * 32u + lid.x;
  uint dc = tg_id.y;
  uint two_H = 2u * a.H;
  float acc = 0.0f;
  if (col < two_H && dc < a.d_ctx) {
    for (uint b = lid.y; b < a.B; b += 8u) {
      acc = fma(C_b[b * a.d_ctx + dc], dCtx_out[b * two_H + col], acc);
    }
  }
  threadgroup float tg_acc[8][32];
  tg_acc[lid.y][lid.x] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid.y == 0u && col < two_H && dc < a.d_ctx) {
    float s = tg_acc[0][lid.x] + tg_acc[1][lid.x] + tg_acc[2][lid.x] + tg_acc[3][lid.x]
            + tg_acc[4][lid.x] + tg_acc[5][lid.x] + tg_acc[6][lid.x] + tg_acc[7][lid.x];
    grad[a.off_W_ctx_pack + dc * two_H + col] = s * a.inv_sqrt_dctx;
  }
}

// ---------- L1 Weight / Adapter Reductions (M2 padded grad_W1_eff) ----------

kernel void k_reduce_w1(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* params [[buffer(1)]],
    const device float* grad_W1_eff [[buffer(2)]],
    device float* grad [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  uint tot = a.d_in * a.H;
  if (tid >= tot) return;
  uint c = tid / a.H;
  uint h = tid % a.H;
  uint KH_pad = a.K * a.H_pad;
  uint ge_base = c * KH_pad + h;
  uint r_base = a.off_R_in + c * a.K;
  float sv = (a.use_input_scaling > 0u) ? params[a.off_s_in + c] : 1.0f;
  float acc = 0.0f;
  for (uint k = 0; k < a.K; ++k) {
    acc = fma(grad_W1_eff[ge_base + k * a.H_pad], params[r_base + k], acc);
  }
  grad[a.off_W1 + tid] = acc * sv;
}

kernel void k_reduce_rin(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* params [[buffer(1)]],
    const device float* grad_W1_eff [[buffer(2)]],
    device float* grad [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  uint ck = tg_id;
  if (ck >= a.d_in * a.K) return;
  uint c = ck / a.K;
  uint k = ck % a.K;
  uint KH_pad = a.K * a.H_pad;
  uint ge_base = c * KH_pad + k * a.H_pad;
  uint w1_base = a.off_W1 + c * a.H;
  float sv = (a.use_input_scaling > 0u) ? params[a.off_s_in + c] : 1.0f;
  float acc = 0.0f;
  for (uint h = simd_lane; h < a.H; h += 32u) {
    acc = fma(grad_W1_eff[ge_base + h], params[w1_base + h], acc);
  }
  acc = simd_sum(acc);
  if (simd_lane == 0u) grad[a.off_R_in + ck] = acc * sv;
}

kernel void k_reduce_sin(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* params [[buffer(1)]],
    const device float* grad_W1_eff [[buffer(2)]],
    device float* grad [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  uint c = tg_id;
  if (c >= a.d_in) return;
  uint KH_pad = a.K * a.H_pad;
  uint ge_row = c * KH_pad;
  uint w1_base = a.off_W1 + c * a.H;
  uint r_base = a.off_R_in + c * a.K;
  uint tot_kh = a.K * a.H;
  float acc = 0.0f;
  for (uint kh = simd_lane; kh < tot_kh; kh += 32u) {
    uint k = kh / a.H;
    uint h = kh % a.H;
    acc = fma(grad_W1_eff[ge_row + k * a.H_pad + h], params[w1_base + h] * params[r_base + k], acc);
  }
  acc = simd_sum(acc);
  if (simd_lane == 0u) grad[a.off_s_in + c] = acc;
}

// ---------- Trainable Input Embeddings Backward (M4.4 + M5.2) ----------

kernel void k_input_drop_bwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    device float* dX_tr [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  uint tot = a.B * a.d_train;
  if (tid >= tot) return;
  uint bi = tid / a.d_train;
  uint c = tid % a.d_train;
  int r = row_ids[a.st + bi];
  dX_tr[bi * a.d_train_pad + c] *= det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(a.d_static + c), a.in_thresh_u24, a.inv_keep_in);
}

// M5.2: Single-pass threadgroup-histogram PLE backward + fused dz + reverse suffix sum (ple_bins <= 64)
kernel void k_ple_bwd_fused(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device uchar* ple_m_rm [[buffer(2)]],
    const device float* ple_f_rm [[buffer(3)]],
    const device float* ple_mean [[buffer(4)]],
    const device float* ple_mult [[buffer(5)]],
    const device float* X_b [[buffer(6)]],
    const device float* X_ple_sig [[buffer(7)]],
    const device float* dX_tr [[buffer(8)]],
    device float* grad [[buffer(9)]],
    uint pc [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint ple_cols = a.n_ple * 3u;
  if (pc >= ple_cols) return;
  uint p = pc / 3u;
  uint c = pc % 3u;

  threadgroup uchar tg_ms[128];
  threadgroup float tg_dz[128];
  threadgroup float tg_dzf[128];
  threadgroup float tg_p0[64];
  threadgroup float tg_f0[64];
  threadgroup float tg_p1[64];
  threadgroup float tg_f1[64];
  threadgroup float tg_gb[4];

  uint sub = lid >> 6u;
  uint mb = lid & 63u;
  float acc_p = 0.0f;
  float acc_f = 0.0f;
  float gb_reg = 0.0f;

  for (uint b0 = 0; b0 < a.B; b0 += 128u) {
    uint bt = min(128u, a.B - b0);
    if (lid < bt) {
      uint bi = b0 + lid;
      int r = row_ids[a.st + bi];
      float ds = (a.in_thresh_u24 > 0u)
                     ? det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(a.d_static + pc), a.in_thresh_u24, a.inv_keep_in)
                     : 1.0f;
      float out_y = X_b[bi * a.d_in_pad + a.d_static + pc];
      float clean_y = (ds > 0.0f) ? (out_y / ds) : 0.0f;
      float sig = X_ple_sig[bi * ple_cols + pc];
      float dz = dX_tr[bi * a.d_train_pad + pc] * (sig + clean_y * (1.0f - sig));
      gb_reg += dz;
      tg_ms[lid] = ple_m_rm[uint(r) * a.n_ple + p];
      tg_dz[lid] = dz;
      tg_dzf[lid] = dz * ple_f_rm[uint(r) * a.n_ple + p];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (mb < a.ple_bins) {
      uint t_start = sub * 64u;
      uint t_end = min(bt, t_start + 64u);
      for (uint t = t_start; t < t_end; ++t) {
        if (uint(tg_ms[t]) == mb) {
          acc_p += tg_dz[t];
          acc_f += tg_dzf[t];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float sg_gb = simd_sum(gb_reg);
  if (simd_lane == 0u) tg_gb[simd_id] = sg_gb;
  if (sub == 1u && mb < a.ple_bins) {
    tg_p1[mb] = acc_p;
    tg_f1[mb] = acc_f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sub == 0u && mb < a.ple_bins) {
    tg_p0[mb] = acc_p + tg_p1[mb];
    tg_f0[mb] = acc_f + tg_f1[mb];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lid == 0u) {
    float gb = tg_gb[0] + tg_gb[1] + tg_gb[2] + tg_gb[3];
    grad[a.off_ple_bias + pc] = gb;
    float suf = 0.0f;
    for (int mb_i = int(a.ple_bins) - 1; mb_i >= 0; --mb_i) {
      uint idx = p * a.ple_bins + uint(mb_i);
      float g_m = suf + tg_f0[mb_i] - ple_mean[idx] * gb;
      grad[a.off_ple_W + idx * 3u + c] = g_m * ple_mult[idx];
      suf += tg_p0[mb_i];
    }
  }
}

// M4.4: All-in-one fused Periodic backward (replaces dpre + 2x batched MPS GEMMs + bias_om)
// Supports arbitrary k_freq <= 32 and d_proj <= 16.
kernel void k_periodic_bwd_all_fused(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* X_per_rm [[buffer(2)]],
    const device float* params [[buffer(3)]],
    const device float* dX_tr [[buffer(4)]],
    device float* grad [[buffer(5)]],
    uint u [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  if (u >= a.n_per) return;
  uint kf = a.k_freq;
  uint dp = a.d_proj;
  uint two_kf = 2u * kf;
  uint nw = two_kf * dp;
  uint per_col0 = a.n_ple * 3u;

  threadgroup float tg_omega[32];
  threadgroup float tg_bias[16];
  threadgroup float tg_W[64 * 16];
  threadgroup float tg_cs[64 * 64];
  threadgroup float tg_dpre[64 * 16];
  threadgroup float tg_x[64];

  if (lid < kf) tg_omega[lid] = params[a.off_per_omega + u * kf + lid];
  if (lid < dp) tg_bias[lid] = params[a.off_per_bias + u * dp + lid];
  uint w_base = a.off_per_W + u * nw;
  for (uint i = lid; i < nw; i += 128u) {
    tg_W[i] = params[w_base + i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float gw_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float gb_reg = 0.0f;
  float gom_reg = 0.0f;

  for (uint b0 = 0; b0 < a.B; b0 += 64u) {
    uint bt = min(64u, a.B - b0);
    if (lid < bt) {
      uint bi = b0 + lid;
      int r = row_ids[a.st + bi];
      float x = X_per_rm[uint(r) * a.n_per + u];
      tg_x[lid] = x;

      float z[16];
      for (uint c = 0; c < dp; ++c) z[c] = tg_bias[c];
      uint cs_off = lid * two_kf;
      for (uint f = 0; f < kf; ++f) {
        float th = 6.28318530717958647692f * tg_omega[f] * x;
        float cv;
        float sv = sincos(th, cv);
        tg_cs[cs_off + f] = cv;
        tg_cs[cs_off + kf + f] = sv;
        uint r_cos = f * dp;
        uint r_sin = (kf + f) * dp;
        for (uint c = 0; c < dp; ++c) {
          z[c] = fma(cv, tg_W[r_cos + c], z[c]);
          z[c] = fma(sv, tg_W[r_sin + c], z[c]);
        }
      }
      uint dp_off = lid * dp;
      uint dx_base = bi * a.d_train_pad + per_col0 + u * dp;
      for (uint c = 0; c < dp; ++c) {
        float zv = z[c];
        float sig = 1.0f / (1.0f + exp(-clamp(zv, -20.0f, 20.0f)));
        float clean_y = zv * sig;
        float dsilu = sig + clean_y * (1.0f - sig);
        tg_dpre[dp_off + c] = dX_tr[dx_base + c] * dsilu;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint slot = 0u;
    for (uint idx = lid; idx < nw; idx += 128u, ++slot) {
      uint j = idx / dp;
      uint c = idx % dp;
      float acc = gw_reg[slot];
      for (uint t = 0; t < bt; ++t) {
        acc = fma(tg_cs[t * two_kf + j], tg_dpre[t * dp + c], acc);
      }
      gw_reg[slot] = acc;
    }
    if (lid < dp) {
      for (uint t = 0; t < bt; ++t) {
        gb_reg += tg_dpre[t * dp + lid];
      }
    }
    if (lid < kf) {
      uint f = lid;
      for (uint t = 0; t < bt; ++t) {
        float g_cos = 0.0f;
        float g_sin = 0.0f;
        uint dp_off = t * dp;
        for (uint c = 0; c < dp; ++c) {
          float dpc = tg_dpre[dp_off + c];
          g_cos = fma(dpc, tg_W[f * dp + c], g_cos);
          g_sin = fma(dpc, tg_W[(kf + f) * dp + c], g_sin);
        }
        uint cs_off = t * two_kf;
        gom_reg = fma(tg_x[t], g_sin * tg_cs[cs_off + f] - g_cos * tg_cs[cs_off + kf + f], gom_reg);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint slot = 0u;
  for (uint idx = lid; idx < nw; idx += 128u, ++slot) {
    grad[w_base + idx] = gw_reg[slot];
  }
  if (lid < dp) {
    grad[a.off_per_bias + u * dp + lid] = gb_reg;
  }
  if (lid < kf) {
    grad[a.off_per_omega + u * kf + lid] = 6.28318530717958647692f * gom_reg;
  }
}

kernel void k_cat_bwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device ushort* cat_b_rm [[buffer(2)]],
    const device CatSlotMeta* slots [[buffer(3)]],
    const device float* dX_tr [[buffer(4)]],
    device float* grad [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  if (tg_id >= a.n_cat_slots) return;
  CatSlotMeta m = slots[tg_id];
  uint cat_col = uint(m.col);
  uint tgt_slot = uint(m.slot);
  uint dm = uint(m.dim);
  uint max_slot = uint(m.card - 1);
  uint base_col = m.emb_col_offset;
  uint g_base = a.off_cat_E + m.grad_base_offset + tgt_slot * dm;

  for (uint u0 = 0; u0 < dm; u0 += 8u) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint u_end = min(8u, dm - u0);
    for (uint bi = simd_lane; bi < a.B; bi += 32u) {
      int r = row_ids[a.st + bi];
      uint slot = min(uint(cat_b_rm[uint(r) * a.n_cat + cat_col]), max_slot);
      if (slot == tgt_slot) {
        const device float* dx = dX_tr + bi * a.d_train_pad + base_col + u0;
        for (uint k = 0; k < u_end; ++k) acc[k] += dx[k];
      }
    }
    for (uint k = 0; k < u_end; ++k) {
      float tot = simd_sum(acc[k]);
      if (simd_lane == 0u) grad[g_base + u0 + k] = tot;
    }
  }
}

// ---------- Gradient Norm + Clip + AdamW + EMA ----------

kernel void k_grad_norm_part(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* grad [[buffer(1)]],
    device float* partial_sq [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]],
    uint n_tgs [[threadgroups_per_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint stride = n_tgs * tg_size;
  float s = 0.0f;
  for (uint i = gid; i < a.total_params; i += stride) {
    float g = grad[i];
    s = fma(g, g, s);
  }
  threadgroup float tg_buf[16];
  float s_sg = simd_sum(s);
  if (simd_lane == 0u) tg_buf[simd_id] = s_sg;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n_sg = (tg_size + 31u) / 32u;
  if (simd_id == 0u) {
    float v = (simd_lane < n_sg) ? tg_buf[simd_lane] : 0.0f;
    float tot = simd_sum(v);
    if (simd_lane == 0u) partial_sq[tg_id] = tot;
  }
}

kernel void k_grad_norm_final(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* partial_sq [[buffer(1)]],
    device float* clip_out [[buffer(2)]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  float v = (lid < a.n_norm_groups) ? partial_sq[lid] : 0.0f;
  float tot = simd_sum(v);
  if (simd_lane == 0u) {
    float tn = sqrt(tot);
    clip_out[0] = (tn > 2.0f && isfinite(tn)) ? (2.0f / tn) : 1.0f;
  }
}

kernel void k_adamw_ema_step(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* clip_buf [[buffer(1)]],
    const device float* grad [[buffer(2)]],
    const device float* slot_lr_mult [[buffer(3)]],
    const device float* slot_wd_mult [[buffer(4)]],
    device float* theta [[buffer(5)]],
    device float* m_buf [[buffer(6)]],
    device float* v_buf [[buffer(7)]],
    device float* ema_buf [[buffer(8)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid >= a.total_params) return;
  float clip_sc = clip_buf[0];
  float g = grad[tid] * clip_sc;
  float lrm = slot_lr_mult[tid];
  float wdm = slot_wd_mult[tid];
  float alpha = a.alpha_adam * lrm;
  float wd_step = min(0.5f, a.lr * lrm * a.wd_eff * wdm);

  float mv = a.beta1 * m_buf[tid] + a.omb1 * g;
  float vv = a.beta2 * v_buf[tid] + a.omb2 * g * g;
  m_buf[tid] = mv;
  v_buf[tid] = vv;

  float step = alpha * mv / (sqrt(max(0.0f, vv)) + a.eps_scaled);
  float tv = theta[tid] * (1.0f - wd_step) - step;
  if (a.use_param_act > 0u && tid >= a.off_alpha1 && tid < a.off_alpha_end) {
    tv = clamp(tv, -0.25f, 1.5f);
  }
  if (a.use_glu > 0u && tid >= a.off_glu_beta2 && tid < a.off_glu_beta_end) {
    tv = clamp(tv, -6.0f, 6.0f);
  }
  theta[tid] = tv;
  ema_buf[tid] = a.ema_decay * ema_buf[tid] + (1.0f - a.ema_decay) * tv;
}
)METAL";

struct MetalSingleton {
  std::once_flag init_once;
  std::mutex mps_init_mu;
  bool available = false;
  std::string device_name_str;
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;

  id<MTLComputePipelineState> p_build_w1_eff = nil;
  id<MTLComputePipelineState> p_pad_square_mat = nil;
  id<MTLComputePipelineState> p_build_ple_prefix = nil;
  id<MTLComputePipelineState> p_gather_static = nil;
  id<MTLComputePipelineState> p_gather_ctx = nil;
  id<MTLComputePipelineState> p_film_tanh = nil;
  id<MTLComputePipelineState> p_ple_fwd = nil;
  id<MTLComputePipelineState> p_ple_fwd_eval = nil;
  id<MTLComputePipelineState> p_periodic_fwd = nil;
  id<MTLComputePipelineState> p_cat_fwd = nil;
  id<MTLComputePipelineState> p_silu1_fwd = nil;
  id<MTLComputePipelineState> p_silu1_eval = nil;
  id<MTLComputePipelineState> p_silu2_rms_fwd = nil;
  id<MTLComputePipelineState> p_silu2_rms_eval = nil;
  id<MTLComputePipelineState> p_silu_last_fused_head_loss = nil;
  id<MTLComputePipelineState> p_silu_last_mc_fwd = nil;
  id<MTLComputePipelineState> p_head_loss_bwd = nil;
  id<MTLComputePipelineState> p_eval_silu_last_head_1d = nil;
  id<MTLComputePipelineState> p_eval_silu_last_mc = nil;
  id<MTLComputePipelineState> p_eval_head_avg_ext = nil;
  id<MTLComputePipelineState> p_eval_h_mean = nil;
  id<MTLComputePipelineState> p_head_bwd_b_out = nil;
  id<MTLComputePipelineState> p_head_silu_last_bwd_nofilm_p1 = nil;
  id<MTLComputePipelineState> p_head_silu_last_bwd_film_p1 = nil;
  id<MTLComputePipelineState> p_silu_last_mc_bwd = nil;
  id<MTLComputePipelineState> p_reduce_b_last_2d = nil;
  id<MTLComputePipelineState> p_splitk_reduce_sq = nil;
  id<MTLComputePipelineState> p_splitk_reduce_rect4 = nil;
  id<MTLComputePipelineState> p_rmsnorm_r3_bwd_p1 = nil;
  id<MTLComputePipelineState> p_rmsnorm_r3_bwd_p1_large = nil;
  id<MTLComputePipelineState> p_rmsnorm_r2_bwd_p1 = nil;
  id<MTLComputePipelineState> p_rmsnorm_r2_bwd_p1_large = nil;
  id<MTLComputePipelineState> p_reduce_pair_p2 = nil;
  id<MTLComputePipelineState> p_reduce_alpha_p2 = nil;
  id<MTLComputePipelineState> p_reduce_alpha_mc = nil;
  id<MTLComputePipelineState> p_film_bwd_custom = nil;
  id<MTLComputePipelineState> p_reduce_w1 = nil;
  id<MTLComputePipelineState> p_reduce_rin = nil;
  id<MTLComputePipelineState> p_reduce_sin = nil;
  id<MTLComputePipelineState> p_input_drop_bwd = nil;
  id<MTLComputePipelineState> p_ple_bwd_fused = nil;
  id<MTLComputePipelineState> p_per_bwd_all_fused = nil;
  id<MTLComputePipelineState> p_cat_bwd = nil;
  id<MTLComputePipelineState> p_grad_norm_part = nil;
  id<MTLComputePipelineState> p_grad_norm_final = nil;
  id<MTLComputePipelineState> p_adamw_ema = nil;

  static MetalSingleton& get() {
    static MetalSingleton inst;
    inst.ensure_init();
    return inst;
  }

  void ensure_init() {
    std::call_once(init_once, [this]() {
      @autoreleasepool {
        device = MTLCreateSystemDefaultDevice();
        if (!device || !MPSSupportsMTLDevice(device)) {
          available = false;
          return;
        }
        device_name_str = device.name ? device.name.UTF8String : "Apple GPU";
        queue = [device newCommandQueue];
        if (!queue) {
          available = false;
          return;
        }
        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:kMetalShaderSource];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        library = [device newLibraryWithSource:src options:opts error:&err];
        if (!library) {
          std::fprintf(stderr, "[TabWeave Metal] Shader compile error: %s\n",
                       err ? err.localizedDescription.UTF8String : "unknown");
          available = false;
          return;
        }

        auto make_pso = [&](const char* name) -> id<MTLComputePipelineState> {
          id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
          if (!fn) {
            std::fprintf(stderr, "[TabWeave Metal] Missing kernel function: %s\n", name);
            return nil;
          }
          NSError* p_err = nil;
          id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&p_err];
          if (!pso) {
            std::fprintf(stderr, "[TabWeave Metal] PSO error (%s): %s\n", name,
                         p_err ? p_err.localizedDescription.UTF8String : "unknown");
          }
          return pso;
        };

        p_build_w1_eff = make_pso("k_build_w1_eff");
        p_pad_square_mat = make_pso("k_pad_square_mat");
        p_build_ple_prefix = make_pso("k_build_ple_prefix");
        p_gather_static = make_pso("k_gather_static");
        p_gather_ctx = make_pso("k_gather_ctx");
        p_film_tanh = make_pso("k_film_tanh");
        p_ple_fwd = make_pso("k_ple_fwd");
        p_ple_fwd_eval = make_pso("k_ple_fwd_eval");
        p_periodic_fwd = make_pso("k_periodic_fwd");
        p_cat_fwd = make_pso("k_cat_fwd");
        p_silu1_fwd = make_pso("k_silu1_rmsnorm_r2_fwd");
        p_silu1_eval = make_pso("k_silu1_rmsnorm_r2_eval");
        p_silu2_rms_fwd = make_pso("k_silu2_rmsnorm_r3_fwd");
        p_silu2_rms_eval = make_pso("k_silu2_rmsnorm_r3_eval");
        p_silu_last_fused_head_loss = make_pso("k_silu_last_fused_head_loss");
        p_silu_last_mc_fwd = make_pso("k_silu_last_mc_fwd");
        p_head_loss_bwd = make_pso("k_head_fwd_loss_bwd");
        p_eval_silu_last_head_1d = make_pso("k_eval_silu_last_head_1d");
        p_eval_silu_last_mc = make_pso("k_eval_silu_last_mc");
        p_eval_head_avg_ext = make_pso("k_eval_head_avg_ext");
        p_eval_h_mean = make_pso("k_eval_h_mean");
        p_head_bwd_b_out = make_pso("k_head_bwd_b_out");
        p_head_silu_last_bwd_nofilm_p1 = make_pso("k_head_silu_last_bwd_nofilm_p1");
        p_head_silu_last_bwd_film_p1 = make_pso("k_head_silu_last_bwd_film_p1");
        p_silu_last_mc_bwd = make_pso("k_silu_last_mc_bwd");
        p_reduce_b_last_2d = make_pso("k_reduce_b_last_2d");
        p_splitk_reduce_sq = make_pso("k_splitk_reduce_sq");
        p_splitk_reduce_rect4 = make_pso("k_splitk_reduce_rect4");
        p_rmsnorm_r3_bwd_p1 = make_pso("k_rmsnorm_r3_bwd_fused_p1");
        p_rmsnorm_r3_bwd_p1_large = make_pso("k_rmsnorm_r3_bwd_fused_p1_large");
        p_rmsnorm_r2_bwd_p1 = make_pso("k_rmsnorm_r2_bwd_fused_p1");
        p_rmsnorm_r2_bwd_p1_large = make_pso("k_rmsnorm_r2_bwd_fused_p1_large");
        p_reduce_pair_p2 = make_pso("k_reduce_pair_p2");
        p_reduce_alpha_p2 = make_pso("k_reduce_alpha_p2");
        p_reduce_alpha_mc = make_pso("k_reduce_alpha_mc");
        p_film_bwd_custom = make_pso("k_film_bwd_custom");
        p_reduce_w1 = make_pso("k_reduce_w1");
        p_reduce_rin = make_pso("k_reduce_rin");
        p_reduce_sin = make_pso("k_reduce_sin");
        p_input_drop_bwd = make_pso("k_input_drop_bwd");
        p_ple_bwd_fused = make_pso("k_ple_bwd_fused");
        p_per_bwd_all_fused = make_pso("k_periodic_bwd_all_fused");
        p_cat_bwd = make_pso("k_cat_bwd");
        p_grad_norm_part = make_pso("k_grad_norm_part");
        p_grad_norm_final = make_pso("k_grad_norm_final");
        p_adamw_ema = make_pso("k_adamw_ema_step");

        available = p_build_w1_eff && p_pad_square_mat && p_build_ple_prefix &&
                    p_gather_static && p_gather_ctx && p_film_tanh &&
                    p_ple_fwd && p_ple_fwd_eval && p_periodic_fwd && p_cat_fwd &&
                    p_silu1_fwd && p_silu1_eval && p_silu2_rms_fwd && p_silu2_rms_eval &&
                    p_silu_last_fused_head_loss && p_silu_last_mc_fwd && p_head_loss_bwd &&
                    p_eval_silu_last_head_1d && p_eval_silu_last_mc && p_eval_head_avg_ext && p_eval_h_mean &&
                    p_head_bwd_b_out && p_head_silu_last_bwd_nofilm_p1 && p_head_silu_last_bwd_film_p1 &&
                    p_silu_last_mc_bwd && p_reduce_b_last_2d &&
                    p_splitk_reduce_sq && p_splitk_reduce_rect4 &&
                    p_rmsnorm_r3_bwd_p1 && p_rmsnorm_r3_bwd_p1_large &&
                    p_rmsnorm_r2_bwd_p1 && p_rmsnorm_r2_bwd_p1_large &&
                    p_reduce_pair_p2 && p_reduce_alpha_p2 && p_reduce_alpha_mc && p_film_bwd_custom &&
                    p_reduce_w1 && p_reduce_rin && p_reduce_sin && p_input_drop_bwd &&
                    p_ple_bwd_fused && p_per_bwd_all_fused && p_cat_bwd &&
                    p_grad_norm_part && p_grad_norm_final && p_adamw_ema;
      }
    });
  }
};

struct CachedMPSGemm {
  bool transA = false;
  bool transB = false;
  uint32_t M = 0;
  uint32_t N = 0;
  uint32_t K = 0;
  uint32_t batch_size = 1;
  double alpha = 1.0;
  double beta = 0.0;
  MPSMatrixMultiplication* op = nil;
};

struct CachedMPSMatrix {
  const void* buf_ptr = nullptr;
  size_t elem_offset = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t row_stride = 0;
  uint32_t n_mats = 0;
  MPSMatrix* mat = nil;
};

static inline id<MTLBuffer> alloc_shared_buf(id<MTLDevice> dev, size_t bytes) {
  size_t alloc = std::max<size_t>(16u, bytes);
  return [dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
}

static inline id<MTLBuffer> copy_to_shared_buf(id<MTLDevice> dev, const void* src, size_t bytes) {
  id<MTLBuffer> b = alloc_shared_buf(dev, bytes);
  if (b && src && bytes > 0) std::memcpy(b.contents, src, bytes);
  return b;
}

} // namespace

int metal_env_mode() {
  const char* v = std::getenv("TABWEAVE_METAL");
  if (!v || !*v) return 1; // auto
  std::string s(v);
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (s == "0" || s == "off" || s == "false" || s == "no" || s == "cpu") return 0;
  if (s == "1" || s == "on" || s == "true" || s == "force" || s == "yes") return 2;
  return 1;
}

bool metal_is_available() {
  if (metal_env_mode() == 0) return false;
  return MetalSingleton::get().available;
}

const char* metal_device_name() {
  return MetalSingleton::get().device_name_str.c_str();
}

bool metal_should_use_trunk(int n_tr, int K, int H, int d_in, int n_layers) {
  int mode = metal_env_mode();
  if (mode == 0) return false;
  if (!MetalSingleton::get().available) return false;
  if (mode == 2) return (n_tr >= 8);
  // Empirically calibrated M2 Max CPU vs Metal crossover (with cached MPSMatrix descriptors):
  int extra_h2 = std::max(1, n_layers - 1);
  int64_t work_per_row = static_cast<int64_t>(K) * static_cast<int64_t>(H) *
                         static_cast<int64_t>(d_in + extra_h2 * H);
  int64_t ops = static_cast<int64_t>(n_tr) * work_per_row;
  return (n_tr >= 800 && work_per_row >= 550000LL && ops >= 45000000LL);
}

// ---------- MetalDatasetHandle (Shared Immutable GPU Dataset) ----------

struct MetalDatasetHandle::Impl {
  bool valid = false;
  int n_rows_total = 0;
  uint32_t n_cat_slots = 0;
  bool has_weights = false;

  id<MTLBuffer> buf_X_st = nil;
  id<MTLBuffer> buf_ple_m = nil;
  id<MTLBuffer> buf_ple_f = nil;
  id<MTLBuffer> buf_X_per = nil;
  id<MTLBuffer> buf_cat_b = nil;
  id<MTLBuffer> buf_C_ctx = nil;
  id<MTLBuffer> buf_ple_mean = nil;
  id<MTLBuffer> buf_ple_mult = nil;
  id<MTLBuffer> buf_y_work = nil;
  id<MTLBuffer> buf_base_work = nil;
  id<MTLBuffer> buf_sw = nil;
  id<MTLBuffer> buf_cat_lookup = nil;
  id<MTLBuffer> buf_cat_slots = nil;

  Impl(const MetalTrunkSpec& spec, const MetalDatasetHostView& data) {
    @autoreleasepool {
      MetalSingleton& ms = MetalSingleton::get();
      if (!ms.available || spec.n_rows_total <= 0) return;
      id<MTLDevice> dev = ms.device;
      n_rows_total = spec.n_rows_total;
      const size_t N = static_cast<size_t>(spec.n_rows_total);

      if (spec.d_static > 0 && data.X_st_rm) {
        buf_X_st = copy_to_shared_buf(dev, data.X_st_rm, N * spec.d_static * sizeof(float));
      } else {
        buf_X_st = alloc_shared_buf(dev, 16);
      }

      if (spec.n_ple > 0 && data.ple_m_rm && data.ple_f_rm) {
        buf_ple_m = copy_to_shared_buf(dev, data.ple_m_rm, N * spec.n_ple * sizeof(uint8_t));
        buf_ple_f = copy_to_shared_buf(dev, data.ple_f_rm, N * spec.n_ple * sizeof(float));
        buf_ple_mean = copy_to_shared_buf(dev, data.ple_mean, static_cast<size_t>(spec.n_ple) * spec.ple_bins * sizeof(float));
        buf_ple_mult = copy_to_shared_buf(dev, data.ple_mult, static_cast<size_t>(spec.n_ple) * spec.ple_bins * sizeof(float));
      } else {
        buf_ple_m = alloc_shared_buf(dev, 16);
        buf_ple_f = alloc_shared_buf(dev, 16);
        buf_ple_mean = alloc_shared_buf(dev, 16);
        buf_ple_mult = alloc_shared_buf(dev, 16);
      }

      if (spec.n_per > 0 && data.X_per_rm) {
        buf_X_per = copy_to_shared_buf(dev, data.X_per_rm, N * spec.n_per * sizeof(float));
      } else {
        buf_X_per = alloc_shared_buf(dev, 16);
      }

      if (spec.n_cat > 0 && data.cat_b_rm) {
        buf_cat_b = copy_to_shared_buf(dev, data.cat_b_rm, N * spec.n_cat * sizeof(uint16_t));
        std::vector<CatDimLookup> lu;
        std::vector<CatSlotMeta> smeta;
        for (int c = 0; c < spec.n_cat; ++c) {
          const auto& cs = spec.cat_cols[c];
          for (int u = 0; u < cs.dim; ++u) {
            lu.push_back({static_cast<uint16_t>(c), static_cast<uint16_t>(u),
                          static_cast<uint16_t>(cs.card), static_cast<uint16_t>(cs.dim),
                          static_cast<uint32_t>(cs.grad_offset)});
          }
          for (int s = 0; s < cs.card; ++s) {
            smeta.push_back({static_cast<uint16_t>(c), static_cast<uint16_t>(s),
                             static_cast<uint16_t>(cs.dim), static_cast<uint16_t>(cs.card),
                             static_cast<uint32_t>(cs.emb_col_offset),
                             static_cast<uint32_t>(cs.grad_offset)});
          }
        }
        n_cat_slots = static_cast<uint32_t>(smeta.size());
        buf_cat_lookup = copy_to_shared_buf(dev, lu.data(), lu.size() * sizeof(CatDimLookup));
        buf_cat_slots = copy_to_shared_buf(dev, smeta.data(), smeta.size() * sizeof(CatSlotMeta));
      } else {
        n_cat_slots = 0;
        buf_cat_b = alloc_shared_buf(dev, 16);
        buf_cat_lookup = alloc_shared_buf(dev, 16);
        buf_cat_slots = alloc_shared_buf(dev, 16);
      }

      if (spec.d_ctx > 0 && data.C_ctx_rm) {
        buf_C_ctx = copy_to_shared_buf(dev, data.C_ctx_rm, N * spec.d_ctx * sizeof(float));
      } else {
        buf_C_ctx = alloc_shared_buf(dev, 16);
      }

      if (data.y_work) {
        buf_y_work = alloc_shared_buf(dev, N * sizeof(float));
        if (buf_y_work) {
          float* dst_y = static_cast<float*>(buf_y_work.contents);
          for (size_t i = 0; i < N; ++i) dst_y[i] = static_cast<float>(data.y_work[i]);
        }
      } else {
        buf_y_work = alloc_shared_buf(dev, 16);
      }

      if (data.base_work_cm) {
        buf_base_work = alloc_shared_buf(dev, N * spec.out_dim * sizeof(float));
        if (buf_base_work) {
          float* dst_b = static_cast<float*>(buf_base_work.contents);
          for (size_t i = 0; i < N; ++i) {
            for (int oc = 0; oc < spec.out_dim; ++oc) {
              dst_b[i * spec.out_dim + oc] = static_cast<float>(data.base_work_cm[static_cast<size_t>(oc) * N + i]);
            }
          }
        }
      } else {
        buf_base_work = alloc_shared_buf(dev, 16);
      }

      has_weights = (data.sample_weight != nullptr);
      if (has_weights) {
        buf_sw = alloc_shared_buf(dev, N * sizeof(float));
        if (buf_sw) {
          float* dst_sw = static_cast<float*>(buf_sw.contents);
          for (size_t i = 0; i < N; ++i) dst_sw[i] = static_cast<float>(data.sample_weight[i]);
        }
      } else {
        buf_sw = alloc_shared_buf(dev, 16);
      }

      valid = buf_X_st && buf_ple_m && buf_ple_f && buf_X_per && buf_cat_b &&
              buf_C_ctx && buf_y_work && buf_base_work && buf_sw;
    }
  }
};

MetalDatasetHandle::MetalDatasetHandle(const MetalTrunkSpec& spec, const MetalDatasetHostView& data)
    : impl_(std::make_shared<Impl>(spec, data)) {}

MetalDatasetHandle::~MetalDatasetHandle() = default;
MetalDatasetHandle::MetalDatasetHandle(MetalDatasetHandle&& other) noexcept = default;
MetalDatasetHandle& MetalDatasetHandle::operator=(MetalDatasetHandle&& other) noexcept = default;

bool MetalDatasetHandle::is_valid() const noexcept {
  return impl_ && impl_->valid;
}

int MetalDatasetHandle::n_rows_total() const noexcept {
  return impl_ ? impl_->n_rows_total : 0;
}

// ---------- MetalTrunkRunner::Impl ----------

struct MetalTrunkRunner::Impl {
  MetalTrunkSpec spec;
  MetalParamLayout layout;
  std::shared_ptr<MetalDatasetHandle::Impl> dataset;
  bool valid = false;
  bool eval_only = false;

  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  std::mutex run_mu;

  // Aligned padded dimensions (M2)
  uint32_t H_pad = 32;
  uint32_t d_in_pad = 32;
  uint32_t d_train_pad = 0;
  uint32_t w1_eff_rows = 32;
  uint32_t max_ws_B = 1;
  uint32_t max_tr_B = 1;
  uint32_t max_sk_w = 1;
  uint32_t max_sk_l1 = 1;

  // Parameter + Optimizer buffers
  id<MTLBuffer> buf_theta = nil;
  id<MTLBuffer> buf_ema = nil;
  id<MTLBuffer> buf_m = nil;
  id<MTLBuffer> buf_v = nil;
  id<MTLBuffer> buf_grad = nil;
  id<MTLBuffer> buf_lr_mult = nil;
  id<MTLBuffer> buf_wd_mult = nil;
  id<MTLBuffer> buf_partial_sq = nil;
  id<MTLBuffer> buf_clip = nil;
  id<MTLBuffer> buf_dummy = nil;
  id<MTLBuffer> buf_bma_prior = nil;
  bool bma_active = false;
  float bma_beta = 1.0f;

  // Row-index & eval output buffers
  id<MTLBuffer> buf_train_row_ids = nil;
  size_t cap_train_row_ids = 0;
  id<MTLBuffer> buf_eval_row_ids = nil;
  size_t cap_eval_row_ids = 0;
  id<MTLBuffer> buf_eval_out = nil;
  size_t cap_eval_out = 0;
  id<MTLBuffer> buf_eval_sigma = nil;
  size_t cap_eval_sigma = 0;
  id<MTLBuffer> buf_eval_h_raw = nil;
  size_t cap_eval_h_raw = 0;

  // Forward workspace buffers (sized for max_ws_B)
  id<MTLBuffer> buf_W1_eff = nil;
  id<MTLBuffer> buf_W2_pad = nil;
  id<MTLBuffer> buf_W3_pad = nil;
  id<MTLBuffer> buf_W2g_pad = nil;
  id<MTLBuffer> buf_W3g_pad = nil;
  id<MTLBuffer> buf_ple_pref = nil;
  id<MTLBuffer> buf_ple_beff = nil;
  id<MTLBuffer> buf_X_b = nil;
  id<MTLBuffer> buf_X_ple_sig = nil;
  id<MTLBuffer> buf_C_b = nil;
  id<MTLBuffer> buf_Ctx_out = nil;
  id<MTLBuffer> buf_Gamma_b = nil;
  id<MTLBuffer> buf_A1 = nil;
  id<MTLBuffer> buf_H1 = nil;
  id<MTLBuffer> buf_H1_drop = nil;
  id<MTLBuffer> buf_rms_inv1 = nil;
  id<MTLBuffer> buf_A2 = nil;
  id<MTLBuffer> buf_G2 = nil;
  id<MTLBuffer> buf_H2 = nil;
  id<MTLBuffer> buf_H2_r3_drop = nil;
  id<MTLBuffer> buf_rms_inv2 = nil;
  id<MTLBuffer> buf_A3 = nil;
  id<MTLBuffer> buf_G3 = nil;
  id<MTLBuffer> buf_H_last_drop = nil; // only used when out_dim > 1
  id<MTLBuffer> buf_Eta = nil;         // only used when out_dim > 1

  // Backward workspace buffers (allocated ONLY when !eval_only, sized for max_tr_B)
  id<MTLBuffer> buf_grad_W1_eff = nil;
  id<MTLBuffer> buf_dX_tr = nil;
  id<MTLBuffer> buf_dCtx_out = nil;
  id<MTLBuffer> buf_dEta = nil;
  id<MTLBuffer> buf_dH3 = nil;
  id<MTLBuffer> buf_dA3 = nil;
  id<MTLBuffer> buf_dG3 = nil;
  id<MTLBuffer> buf_dH2_norm = nil;
  id<MTLBuffer> buf_dH2 = nil;
  id<MTLBuffer> buf_dA2 = nil;
  id<MTLBuffer> buf_dG2 = nil;
  id<MTLBuffer> buf_dH1_norm = nil;
  id<MTLBuffer> buf_dA1 = nil;
  id<MTLBuffer> buf_part_a = nil;
  id<MTLBuffer> buf_part_b = nil;
  id<MTLBuffer> buf_part_ga = nil;
  id<MTLBuffer> buf_part_gg = nil;
  id<MTLBuffer> buf_splitk_scratch = nil;

  uint32_t n_norm_groups = 16;

  std::vector<CachedMPSGemm> gemm_cache;
  std::vector<CachedMPSMatrix> mat_cache;

  MPSMatrixMultiplication* get_gemm(bool tA, bool tB, uint32_t M, uint32_t N, uint32_t K_dim,
                                    uint32_t batch_size, double alpha, double beta = 0.0) {
    for (const auto& c : gemm_cache) {
      if (c.transA == tA && c.transB == tB && c.M == M && c.N == N &&
          c.K == K_dim && c.batch_size == batch_size &&
          std::abs(c.alpha - alpha) <= 1e-12 && std::abs(c.beta - beta) <= 1e-12) {
        return c.op;
      }
    }
    MetalSingleton& ms = MetalSingleton::get();
    MPSMatrixMultiplication* op = nil;
    {
      std::lock_guard<std::mutex> lk(ms.mps_init_mu);
      op = [[MPSMatrixMultiplication alloc]
          initWithDevice:dev
           transposeLeft:tA ? YES : NO
          transposeRight:tB ? YES : NO
              resultRows:M
           resultColumns:N
         interiorColumns:K_dim
                   alpha:alpha
                    beta:beta];
      if (batch_size > 1) {
        op.batchSize = batch_size;
        op.batchStart = 0;
      }
    }
    gemm_cache.push_back({tA, tB, M, N, K_dim, batch_size, alpha, beta, op});
    return op;
  }

  id<MTLBuffer> new_shared_buf(size_t bytes) {
    return alloc_shared_buf(dev, bytes);
  }

  id<MTLBuffer> copy_shared_buf(const void* src, size_t bytes) {
    return copy_to_shared_buf(dev, src, bytes);
  }

  Impl(const MetalTrunkSpec& sp, const MetalParamLayout& lay,
       std::shared_ptr<MetalDatasetHandle::Impl> ds)
      : spec(sp), layout(lay), dataset(std::move(ds)), eval_only(sp.eval_only) {
    @autoreleasepool {
      MetalSingleton& ms = MetalSingleton::get();
      if (!ms.available || !dataset || !dataset->valid ||
          spec.n_rows_total <= 0 || layout.total_params == 0 ||
          spec.K <= 0 || spec.H <= 0 || spec.d_in <= 0) {
        return;
      }
      if (!eval_only && spec.n_ple > 0 && spec.ple_bins > 64) {
        // Guard threadgroup histogram bound (ple_bins <= 64)
        return;
      }
      if (!eval_only && spec.n_per > 0 && (spec.k_freq > 32 || spec.d_proj > 16)) {
        return;
      }

      dev = ms.device;
      queue = spec.dedicated_queue ? [dev newCommandQueue] : ms.queue;
      if (!queue) return;

      H_pad = align_mps_dim(static_cast<uint32_t>(spec.H));
      d_in_pad = align_mps_dim(static_cast<uint32_t>(spec.d_in));
      d_train_pad = (spec.d_train > 0) ? align_mps_dim(static_cast<uint32_t>(spec.d_train)) : 0u;
      w1_eff_rows = std::max<uint32_t>(d_in_pad, static_cast<uint32_t>(spec.d_static) + d_train_pad);

      buf_dummy = new_shared_buf(16);

      size_t p_bytes = layout.total_params * sizeof(float);
      buf_theta = new_shared_buf(p_bytes);

      if (!eval_only) {
        buf_ema = new_shared_buf(p_bytes);
        buf_m = new_shared_buf(p_bytes);
        buf_v = new_shared_buf(p_bytes);
        buf_grad = new_shared_buf(p_bytes);
        buf_lr_mult = copy_shared_buf(layout.lr_mult_per_param.data(), p_bytes);
        buf_wd_mult = copy_shared_buf(layout.wd_mult_per_param.data(), p_bytes);
        n_norm_groups = 16;
        buf_partial_sq = new_shared_buf(n_norm_groups * sizeof(float));
        buf_clip = new_shared_buf(sizeof(float));
        if (buf_m) std::memset(buf_m.contents, 0, p_bytes);
        if (buf_v) std::memset(buf_v.contents, 0, p_bytes);
      }

      if (spec.n_ple > 0) {
        buf_ple_pref = new_shared_buf(static_cast<size_t>(spec.n_ple) * (spec.ple_bins + 1) * spec.k_ple_emb * sizeof(float));
        buf_ple_beff = new_shared_buf(static_cast<size_t>(spec.n_ple) * spec.k_ple_emb * sizeof(float));
      } else {
        buf_ple_pref = buf_dummy;
        buf_ple_beff = buf_dummy;
      }

      max_tr_B = static_cast<uint32_t>(std::max(1, spec.max_batch));
      max_ws_B = eval_only
                     ? static_cast<uint32_t>(std::max(1, spec.max_eval_chunk))
                     : static_cast<uint32_t>(std::max({1, spec.max_batch, spec.max_eval_chunk}));

      const size_t MB = max_ws_B;
      const size_t MTR = max_tr_B;
      const size_t KH_pad = static_cast<size_t>(spec.K) * H_pad;
      const size_t MKBH_pad = static_cast<size_t>(spec.K) * MB * H_pad;
      const size_t MTR_KBH_pad = static_cast<size_t>(spec.K) * MTR * H_pad;
      const bool need_pad_w = (H_pad > static_cast<uint32_t>(spec.H));
      const bool is_mc = (spec.out_dim > 1);

      buf_W1_eff = new_shared_buf(static_cast<size_t>(w1_eff_rows) * KH_pad * sizeof(float));
      if (need_pad_w) {
        buf_W2_pad = new_shared_buf(static_cast<size_t>(H_pad) * H_pad * sizeof(float));
        buf_W3_pad = (spec.n_layers >= 3)
                         ? new_shared_buf(static_cast<size_t>(H_pad) * H_pad * sizeof(float))
                         : buf_dummy;
        buf_W2g_pad = spec.use_glu
                          ? new_shared_buf(static_cast<size_t>(H_pad) * H_pad * sizeof(float))
                          : buf_dummy;
        buf_W3g_pad = (spec.use_glu && spec.n_layers >= 3)
                          ? new_shared_buf(static_cast<size_t>(H_pad) * H_pad * sizeof(float))
                          : buf_dummy;
      } else {
        buf_W2_pad = buf_dummy;
        buf_W3_pad = buf_dummy;
        buf_W2g_pad = buf_dummy;
        buf_W3g_pad = buf_dummy;
      }

      buf_X_b = new_shared_buf(MB * d_in_pad * sizeof(float));

      if (spec.use_film) {
        buf_C_b = new_shared_buf(MB * spec.d_ctx * sizeof(float));
        buf_Ctx_out = new_shared_buf(MB * 2u * spec.H * sizeof(float));
        buf_Gamma_b = new_shared_buf(MB * spec.H * sizeof(float));
      } else {
        buf_C_b = buf_dummy;
        buf_Ctx_out = buf_dummy;
        buf_Gamma_b = buf_dummy;
      }

      buf_A1 = new_shared_buf(MKBH_pad * sizeof(float));
      buf_H1 = new_shared_buf(MKBH_pad * sizeof(float));
      buf_H1_drop = new_shared_buf(MKBH_pad * sizeof(float));

      if (eval_only) {
        // Slim eval-only buffer aliasing: A2/A3 alias A1; H2_r3_drop & H_last_drop alias H1_drop!
        buf_A2 = buf_A1;
        buf_G2 = spec.use_glu ? new_shared_buf(MKBH_pad * sizeof(float)) : buf_dummy;
        if (spec.n_layers >= 3) {
          buf_H2 = new_shared_buf(MKBH_pad * sizeof(float));
          buf_H2_r3_drop = buf_H1_drop;
          buf_A3 = buf_A1;
          buf_G3 = spec.use_glu ? buf_G2 : buf_dummy;
        } else {
          buf_H2 = buf_dummy;
          buf_H2_r3_drop = buf_dummy;
          buf_A3 = buf_dummy;
          buf_G3 = buf_dummy;
        }
        buf_H_last_drop = is_mc ? buf_H1_drop : buf_dummy;
        buf_Eta = is_mc ? new_shared_buf(static_cast<size_t>(spec.K) * MB * spec.out_dim * sizeof(float)) : buf_dummy;
        buf_X_ple_sig = buf_dummy;
        buf_rms_inv1 = buf_dummy;
        buf_rms_inv2 = buf_dummy;
      } else {
        buf_X_ple_sig = (spec.n_ple > 0)
                            ? new_shared_buf(MTR * static_cast<size_t>(spec.n_ple * spec.k_ple_emb) * sizeof(float))
                            : buf_dummy;
        buf_rms_inv1 = new_shared_buf(static_cast<size_t>(spec.K) * MTR * sizeof(float));
        buf_A2 = new_shared_buf(MKBH_pad * sizeof(float));
        buf_G2 = spec.use_glu ? new_shared_buf(MKBH_pad * sizeof(float)) : buf_dummy;

        if (spec.n_layers >= 3) {
          buf_H2 = new_shared_buf(MKBH_pad * sizeof(float));
          buf_H2_r3_drop = new_shared_buf(MKBH_pad * sizeof(float));
          buf_rms_inv2 = new_shared_buf(static_cast<size_t>(spec.K) * MTR * sizeof(float));
          buf_A3 = new_shared_buf(MKBH_pad * sizeof(float));
          buf_G3 = spec.use_glu ? new_shared_buf(MKBH_pad * sizeof(float)) : buf_dummy;
        } else {
          buf_H2 = buf_dummy;
          buf_H2_r3_drop = buf_dummy;
          buf_rms_inv2 = buf_dummy;
          buf_A3 = buf_dummy;
          buf_G3 = buf_dummy;
        }

        buf_H_last_drop = is_mc ? new_shared_buf(MKBH_pad * sizeof(float)) : buf_dummy;
        buf_Eta = is_mc ? new_shared_buf(static_cast<size_t>(spec.K) * MB * spec.out_dim * sizeof(float)) : buf_dummy;

        // Backward buffers sized strictly for max_tr_B (never inflated by large max_eval_chunk!)
        buf_dEta = new_shared_buf(static_cast<size_t>(spec.K) * MTR * spec.out_dim * sizeof(float));
        buf_grad_W1_eff = new_shared_buf(static_cast<size_t>(d_in_pad) * KH_pad * sizeof(float));
        buf_dX_tr = (spec.d_train > 0) ? new_shared_buf(MTR * d_train_pad * sizeof(float)) : buf_dummy;
        buf_dCtx_out = spec.use_film ? new_shared_buf(MTR * 2u * spec.H * sizeof(float)) : buf_dummy;

        if (spec.n_layers >= 3) {
          buf_dA3 = new_shared_buf(MTR_KBH_pad * sizeof(float));
          buf_dG3 = spec.use_glu ? new_shared_buf(MTR_KBH_pad * sizeof(float)) : buf_dummy;
          buf_dH3 = is_mc ? new_shared_buf(MTR_KBH_pad * sizeof(float)) : buf_dummy;
          buf_dH2_norm = new_shared_buf(MTR_KBH_pad * sizeof(float));
          buf_dH2 = new_shared_buf(MTR_KBH_pad * sizeof(float));
        } else {
          buf_dA3 = buf_dummy;
          buf_dG3 = buf_dummy;
          buf_dH3 = buf_dummy;
          buf_dH2_norm = buf_dummy;
          buf_dH2 = is_mc ? new_shared_buf(MTR_KBH_pad * sizeof(float)) : buf_dummy;
        }
        buf_dA2 = new_shared_buf(MTR_KBH_pad * sizeof(float));
        buf_dG2 = spec.use_glu ? new_shared_buf(MTR_KBH_pad * sizeof(float)) : buf_dummy;
        buf_dH1_norm = new_shared_buf(MTR_KBH_pad * sizeof(float));
        buf_dA1 = new_shared_buf(MTR_KBH_pad * sizeof(float));

        const uint32_t max_b_tiles = std::max<uint32_t>(32u, (max_tr_B + 7u) / 8u);
        const size_t part_bytes = static_cast<size_t>(spec.K) * max_b_tiles * spec.H * sizeof(float);
        const size_t part_ga_bytes = std::max(part_bytes, static_cast<size_t>(max_tr_B) * spec.H * sizeof(float));
        buf_part_a = new_shared_buf(part_bytes);
        buf_part_b = new_shared_buf(part_bytes);
        buf_part_ga = new_shared_buf(part_ga_bytes);
        buf_part_gg = spec.use_glu ? new_shared_buf(part_ga_bytes) : buf_dummy;

        // Shared Split-K scratch buffer (capped cleanly <= 32 MiB)
        constexpr size_t kMaxSplitKBytes = 32u * 1024u * 1024u;
        const size_t w_mat_bytes = static_cast<size_t>(H_pad) * H_pad * sizeof(float);
        max_sk_w = 32u;
        while (max_sk_w > 1u && static_cast<size_t>(max_sk_w) * w_mat_bytes > kMaxSplitKBytes) {
          max_sk_w >>= 1u;
        }
        const size_t l1_mat_bytes = static_cast<size_t>(d_in_pad) * KH_pad * sizeof(float);
        // Adaptive L1 Split-K: target ~256 64x64 output tiles (avoids unnecessary 32 MiB scratch when output is already huge)
        const uint32_t l1_out_tiles = ((d_in_pad + 63u) / 64u) * ((static_cast<uint32_t>(KH_pad) + 63u) / 64u);
        max_sk_l1 = (l1_out_tiles >= 256u) ? 1u : ((l1_out_tiles >= 128u) ? 2u : ((l1_out_tiles >= 64u) ? 4u : 8u));
        while (max_sk_l1 > 1u && static_cast<size_t>(max_sk_l1) * l1_mat_bytes > kMaxSplitKBytes) {
          max_sk_l1 >>= 1u;
        }
        const size_t sk_bytes = std::max(static_cast<size_t>(max_sk_w) * w_mat_bytes,
                                         static_cast<size_t>(max_sk_l1) * l1_mat_bytes);
        buf_splitk_scratch = new_shared_buf(sk_bytes);

        const size_t N = static_cast<size_t>(spec.n_rows_total);
        cap_train_row_ids = N;
        buf_train_row_ids = new_shared_buf(N * sizeof(int));
      }

      if (eval_only) {
        valid = buf_theta && buf_W1_eff && buf_X_b && buf_A1 && buf_H1 && buf_H1_drop &&
                (spec.n_layers < 3 || buf_H2) && (!is_mc || buf_Eta) &&
                (!spec.use_glu || (buf_G2 && (spec.n_layers < 3 || buf_G3)));
      } else {
        valid = buf_theta && buf_ema && buf_m && buf_v && buf_grad &&
                buf_W1_eff && buf_X_b && buf_A1 && buf_H1 && buf_H1_drop && buf_A2 &&
                buf_dEta && buf_dA2 && buf_dH1_norm && buf_dA1 &&
                buf_part_a && buf_part_b && buf_part_ga && buf_splitk_scratch &&
                (spec.n_layers < 3 || (buf_H2 && buf_H2_r3_drop && buf_A3 && buf_dA3 && buf_dH2_norm && buf_dH2)) &&
                (!spec.use_glu || (buf_G2 && buf_dG2 && buf_part_gg && (spec.n_layers < 3 || (buf_G3 && buf_dG3)))) &&
                (!is_mc || (buf_H_last_drop && buf_Eta));
      }
    }
  }

  MetalBatchArgs make_base_args() const {
    MetalBatchArgs a{};
    a.K = static_cast<uint32_t>(spec.K);
    a.H = static_cast<uint32_t>(spec.H);
    a.H_pad = H_pad;
    a.d_static = static_cast<uint32_t>(spec.d_static);
    a.d_train = static_cast<uint32_t>(spec.d_train);
    a.d_train_pad = d_train_pad;
    a.d_in = static_cast<uint32_t>(spec.d_in);
    a.d_in_pad = d_in_pad;
    a.w1_eff_rows = w1_eff_rows;
    a.d_ctx = static_cast<uint32_t>(spec.d_ctx);
    a.out_dim = static_cast<uint32_t>(spec.out_dim);
    a.n_ple = static_cast<uint32_t>(spec.n_ple);
    a.ple_bins = static_cast<uint32_t>(spec.ple_bins);
    a.n_per = static_cast<uint32_t>(spec.n_per);
    a.k_freq = static_cast<uint32_t>(spec.k_freq);
    a.d_proj = static_cast<uint32_t>(spec.d_proj);
    a.n_cat = static_cast<uint32_t>(spec.n_cat);
    a.use_film = spec.use_film ? 1u : 0u;
    a.task_type = (spec.task == TaskType::Regression) ? 0u : ((spec.task == TaskType::Binary) ? 1u : 2u);
    a.use_weights = dataset->has_weights ? 1u : 0u;
    a.use_row_ids = 1u;
    a.total_params = static_cast<uint32_t>(layout.total_params);
    a.n_cat_slots = dataset->n_cat_slots;
    a.n_norm_groups = n_norm_groups;
    a.n_layers = static_cast<uint32_t>(std::max(2, spec.n_layers));
    a.b_tile_rms = 16u;
    a.b_tile_head = 16u;
    a.eval_flags = 0u;
    a.bma_beta = 1.0f;
    a.bma_pad0 = 0u;
    a.bma_pad1 = 0u;
    a.bma_pad2 = 0u;
    a.use_glu = spec.use_glu ? 1u : 0u;
    a.off_W2_g = static_cast<uint32_t>(layout.off_W2_g);
    a.off_B2_g = static_cast<uint32_t>(layout.off_B2_g);
    a.off_W3_g = static_cast<uint32_t>(layout.off_W3_g);
    a.off_B3_g = static_cast<uint32_t>(layout.off_B3_g);
    a.off_glu_beta2 = static_cast<uint32_t>(layout.off_glu_beta2);
    a.off_glu_beta3 = static_cast<uint32_t>(layout.off_glu_beta3);
    a.off_glu_beta_end = static_cast<uint32_t>(layout.off_glu_beta_end);

    a.off_W1 = static_cast<uint32_t>(layout.off_W1);
    a.off_R_in = static_cast<uint32_t>(layout.off_R_in);
    a.use_input_scaling = spec.use_input_scaling ? 1u : 0u;
    a.off_s_in = static_cast<uint32_t>(layout.off_s_in);
    a.label_smooth = 0.0f;
    a.use_param_act = spec.use_param_act ? 1u : 0u;
    a.off_alpha1 = static_cast<uint32_t>(layout.off_alpha1);
    a.off_alpha2 = static_cast<uint32_t>(layout.off_alpha2);
    a.off_alpha3 = static_cast<uint32_t>(layout.off_alpha3);
    a.off_alpha_end = static_cast<uint32_t>(layout.off_alpha_end);
    a.off_B1 = static_cast<uint32_t>(layout.off_B1);
    a.off_R2 = static_cast<uint32_t>(layout.off_R2);
    a.off_W2 = static_cast<uint32_t>(layout.off_W2);
    a.off_B2 = static_cast<uint32_t>(layout.off_B2);
    a.off_R3 = static_cast<uint32_t>(layout.off_R3);
    a.off_W3 = static_cast<uint32_t>(layout.off_W3);
    a.off_B3 = static_cast<uint32_t>(layout.off_B3);
    a.off_W_out = static_cast<uint32_t>(layout.off_W_out);
    a.off_b_out = static_cast<uint32_t>(layout.off_b_out);
    a.off_W_ctx_pack = static_cast<uint32_t>(layout.off_W_ctx_pack);
    a.off_ple_bias = static_cast<uint32_t>(layout.off_ple_bias);
    a.off_ple_W = static_cast<uint32_t>(layout.off_ple_W);
    a.off_per_bias = static_cast<uint32_t>(layout.off_per_bias);
    a.off_per_omega = static_cast<uint32_t>(layout.off_per_omega);
    a.off_per_W = static_cast<uint32_t>(layout.off_per_W);
    a.off_cat_E = static_cast<uint32_t>(layout.off_cat_E);

    a.inv_sqrt_din = 1.0f / std::sqrt(static_cast<float>(std::max(1, spec.d_in)));
    a.inv_sqrt_dctx = 1.0f / std::sqrt(static_cast<float>(std::max(1, spec.d_ctx)));
    a.inv_sqrt_H = 1.0f / std::sqrt(static_cast<float>(std::max(1, spec.H)));
    a.w1_scale = 1.55f * a.inv_sqrt_din;
    a.w2_scale = 1.60f * a.inv_sqrt_H;
    a.inv_H_f = 1.0f / static_cast<float>(std::max(1, spec.H));
    a.inv_K = 1.0f / static_cast<float>(std::max(1, spec.K));
    return a;
  }

  static inline void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, size_t n_threads) {
    if (n_threads == 0) return;
    NSUInteger max_tg = std::min<NSUInteger>(256u, pso.maxTotalThreadsPerThreadgroup);
    NSUInteger tg = std::min<NSUInteger>(max_tg, n_threads);
    [enc setComputePipelineState:pso];
    [enc dispatchThreads:MTLSizeMake(n_threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
  }

  static inline void dispatch_2d_threads(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                         size_t w, size_t h, NSUInteger tg_w, NSUInteger tg_h) {
    if (w == 0 || h == 0) return;
    NSUInteger tw = std::min<NSUInteger>(tg_w, w);
    NSUInteger th = std::min<NSUInteger>(tg_h, h);
    [enc setComputePipelineState:pso];
    [enc dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(tw, th, 1)];
  }

  static inline void dispatch_tgs(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                  size_t n_tgs, NSUInteger tg_threads) {
    if (n_tgs == 0) return;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
  }

  static inline void dispatch_tgs_2d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                     size_t gx, size_t gy, NSUInteger tx, NSUInteger ty) {
    if (gx == 0 || gy == 0) return;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
  }

  static inline void dispatch_tgs_3d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                     size_t gx, size_t gy, size_t gz, NSUInteger tx, NSUInteger ty, NSUInteger tz) {
    if (gx == 0 || gy == 0 || gz == 0) return;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz) threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
  }

  MPSMatrix* wrap_mat(id<MTLBuffer> buf, size_t elem_offset, uint32_t rows, uint32_t cols) {
    const void* bp = (__bridge const void*)buf;
    for (const auto& c : mat_cache) {
      if (c.n_mats == 0u && c.buf_ptr == bp && c.elem_offset == elem_offset &&
          c.rows == rows && c.cols == cols && c.row_stride == cols) {
        return c.mat;
      }
    }
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                   columns:cols
                                                                  rowBytes:cols * sizeof(float)
                                                                  dataType:MPSDataTypeFloat32];
    MPSMatrix* m = [[MPSMatrix alloc] initWithBuffer:buf offset:elem_offset * sizeof(float) descriptor:d];
    mat_cache.push_back({bp, elem_offset, rows, cols, cols, 0u, m});
    return m;
  }

  MPSMatrix* wrap_batched_strided(id<MTLBuffer> buf, size_t elem_offset,
                                  uint32_t rows, uint32_t cols, uint32_t row_stride, uint32_t n_mats) {
    const void* bp = (__bridge const void*)buf;
    for (const auto& c : mat_cache) {
      if (c.n_mats == n_mats && c.buf_ptr == bp && c.elem_offset == elem_offset &&
          c.rows == rows && c.cols == cols && c.row_stride == row_stride) {
        return c.mat;
      }
    }
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                   columns:cols
                                                                  matrices:n_mats
                                                                  rowBytes:row_stride * sizeof(float)
                                                               matrixBytes:static_cast<size_t>(rows) * row_stride * sizeof(float)
                                                                  dataType:MPSDataTypeFloat32];
    MPSMatrix* m = [[MPSMatrix alloc] initWithBuffer:buf offset:elem_offset * sizeof(float) descriptor:d];
    mat_cache.push_back({bp, elem_offset, rows, cols, row_stride, n_mats, m});
    return m;
  }

  MPSMatrix* wrap_batched(id<MTLBuffer> buf, size_t elem_offset, uint32_t rows, uint32_t cols, uint32_t n_mats) {
    return wrap_batched_strided(buf, elem_offset, rows, cols, cols, n_mats);
  }

  MPSMatrix* wrap_weight_square(id<MTLBuffer> buf_params, uint32_t off_W, id<MTLBuffer> buf_W_pad) {
    if (H_pad > static_cast<uint32_t>(spec.H)) {
      return wrap_mat(buf_W_pad, 0, H_pad, H_pad);
    }
    return wrap_mat(buf_params, off_W, H_pad, H_pad);
  }

  // Encode Split-K weight-gradient GEMM for L2 or L3: dst[off_W] = alpha * left^T @ right
  void encode_splitk_square_gw(id<MTLCommandBuffer> cb, id<MTLBuffer> buf_left, id<MTLBuffer> buf_right,
                               uint32_t KB, double alpha, uint32_t off_W_dst) {
    MetalSingleton& ms = MetalSingleton::get();
    const bool need_unpad = (H_pad > static_cast<uint32_t>(spec.H));
    const uint32_t sk = choose_split_k(KB, max_sk_w, 64u);

    if (sk == 1u && !need_unpad) {
      MPSMatrix* mL = wrap_mat(buf_left, 0, KB, H_pad);
      MPSMatrix* mR = wrap_mat(buf_right, 0, KB, H_pad);
      MPSMatrix* mG = wrap_mat(buf_grad, off_W_dst, H_pad, H_pad);
      MPSMatrixMultiplication* op = get_gemm(true, false, H_pad, H_pad, KB, 1, alpha);
      [op encodeToCommandBuffer:cb leftMatrix:mL rightMatrix:mR resultMatrix:mG];
      return;
    }

    const uint32_t slice_k = KB / sk;
    if (sk == 1u) {
      MPSMatrix* mL = wrap_mat(buf_left, 0, KB, H_pad);
      MPSMatrix* mR = wrap_mat(buf_right, 0, KB, H_pad);
      MPSMatrix* mS = wrap_mat(buf_splitk_scratch, 0, H_pad, H_pad);
      MPSMatrixMultiplication* op = get_gemm(true, false, H_pad, H_pad, KB, 1, alpha);
      [op encodeToCommandBuffer:cb leftMatrix:mL rightMatrix:mR resultMatrix:mS];
    } else {
      MPSMatrix* mL = wrap_batched(buf_left, 0, slice_k, H_pad, sk);
      MPSMatrix* mR = wrap_batched(buf_right, 0, slice_k, H_pad, sk);
      MPSMatrix* mS = wrap_batched(buf_splitk_scratch, 0, H_pad, H_pad, sk);
      MPSMatrixMultiplication* op = get_gemm(true, false, H_pad, H_pad, slice_k, sk, alpha);
      [op encodeToCommandBuffer:cb leftMatrix:mL rightMatrix:mR resultMatrix:mS];
    }

    struct { uint32_t x, y, z, w; } dims = {static_cast<uint32_t>(spec.H), H_pad, sk, off_W_dst};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setBuffer:buf_splitk_scratch offset:0 atIndex:0];
    [enc setBuffer:buf_grad offset:0 atIndex:1];
    [enc setBytes:&dims length:sizeof(dims) atIndex:2];
    dispatch_2d_threads(enc, ms.p_splitk_reduce_sq, spec.H, spec.H, 32u, 8u);
    [enc endEncoding];
  }

  // Encode precomp + inputs + FiLM + L1 + L2 (+ L3 if 3L) up to pre-activation A_last
  void encode_forward_to_A_last(id<MTLCommandBuffer> cb, const MetalBatchArgs& args,
                                id<MTLBuffer> buf_params, id<MTLBuffer> buf_rids,
                                bool build_precomp, bool is_eval) {
    MetalSingleton& ms = MetalSingleton::get();
    const uint32_t B = args.B;
    const uint32_t KH_pad = args.K * H_pad;
    const uint32_t KB = args.K * B;
    const bool need_pad_w = (H_pad > args.H);
    const NSUInteger h_tg = (H_pad <= 256u) ? static_cast<NSUInteger>(H_pad) : 256u;

    {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      if (build_precomp) {
        [enc setBuffer:buf_params offset:0 atIndex:1];
        [enc setBuffer:buf_W1_eff offset:0 atIndex:2];
        dispatch_1d(enc, ms.p_build_w1_eff, static_cast<size_t>(w1_eff_rows) * KH_pad);

        if (need_pad_w) {
          struct { uint32_t x, y, z, w; } d2 = {args.H, H_pad, args.off_W2, 0u};
          [enc setBuffer:buf_params offset:0 atIndex:0];
          [enc setBuffer:buf_W2_pad offset:0 atIndex:1];
          [enc setBytes:&d2 length:sizeof(d2) atIndex:2];
          dispatch_2d_threads(enc, ms.p_pad_square_mat, H_pad, H_pad, 16u, 16u);
          if (args.use_glu > 0u) {
            struct { uint32_t x, y, z, w; } d2g = {args.H, H_pad, args.off_W2_g, 0u};
            [enc setBuffer:buf_params offset:0 atIndex:0];
            [enc setBuffer:buf_W2g_pad offset:0 atIndex:1];
            [enc setBytes:&d2g length:sizeof(d2g) atIndex:2];
            dispatch_2d_threads(enc, ms.p_pad_square_mat, H_pad, H_pad, 16u, 16u);
          }
          if (args.n_layers >= 3u) {
            struct { uint32_t x, y, z, w; } d3 = {args.H, H_pad, args.off_W3, 0u};
            [enc setBuffer:buf_params offset:0 atIndex:0];
            [enc setBuffer:buf_W3_pad offset:0 atIndex:1];
            [enc setBytes:&d3 length:sizeof(d3) atIndex:2];
            dispatch_2d_threads(enc, ms.p_pad_square_mat, H_pad, H_pad, 16u, 16u);
            if (args.use_glu > 0u) {
              struct { uint32_t x, y, z, w; } d3g = {args.H, H_pad, args.off_W3_g, 0u};
              [enc setBuffer:buf_params offset:0 atIndex:0];
              [enc setBuffer:buf_W3g_pad offset:0 atIndex:1];
              [enc setBytes:&d3g length:sizeof(d3g) atIndex:2];
              dispatch_2d_threads(enc, ms.p_pad_square_mat, H_pad, H_pad, 16u, 16u);
            }
          }
          [enc setBytes:&args length:sizeof(args) atIndex:0];
        }

        if (args.n_ple > 0u) {
          [enc setBuffer:buf_params offset:0 atIndex:1];
          [enc setBuffer:dataset->buf_ple_mean offset:0 atIndex:2];
          [enc setBuffer:dataset->buf_ple_mult offset:0 atIndex:3];
          [enc setBuffer:buf_ple_pref offset:0 atIndex:4];
          [enc setBuffer:buf_ple_beff offset:0 atIndex:5];
          dispatch_1d(enc, ms.p_build_ple_prefix, static_cast<size_t>(args.n_ple) * 3u);
        }
      }

      const uint32_t static_plus_pad = args.d_static + (d_in_pad - args.d_in);
      if (static_plus_pad > 0u) {
        [enc setBuffer:buf_rids offset:0 atIndex:1];
        [enc setBuffer:dataset->buf_X_st offset:0 atIndex:2];
        [enc setBuffer:buf_X_b offset:0 atIndex:3];
        dispatch_1d(enc, ms.p_gather_static, static_cast<size_t>(B) * static_plus_pad);
      }
      if (args.use_film > 0u) {
        [enc setBuffer:buf_rids offset:0 atIndex:1];
        [enc setBuffer:dataset->buf_C_ctx offset:0 atIndex:2];
        [enc setBuffer:buf_C_b offset:0 atIndex:3];
        dispatch_1d(enc, ms.p_gather_ctx, static_cast<size_t>(B) * args.d_ctx);
      }
      if (args.n_ple > 0u) {
        [enc setBuffer:buf_rids offset:0 atIndex:1];
        [enc setBuffer:dataset->buf_ple_m offset:0 atIndex:2];
        [enc setBuffer:dataset->buf_ple_f offset:0 atIndex:3];
        [enc setBuffer:dataset->buf_ple_mult offset:0 atIndex:4];
        [enc setBuffer:buf_params offset:0 atIndex:5];
        [enc setBuffer:buf_ple_pref offset:0 atIndex:6];
        [enc setBuffer:buf_ple_beff offset:0 atIndex:7];
        if (is_eval) {
          [enc setBuffer:buf_X_b offset:0 atIndex:8];
          dispatch_1d(enc, ms.p_ple_fwd_eval, static_cast<size_t>(B) * args.n_ple * 3u);
        } else {
          [enc setBuffer:buf_X_ple_sig offset:0 atIndex:8];
          [enc setBuffer:buf_X_b offset:0 atIndex:9];
          dispatch_1d(enc, ms.p_ple_fwd, static_cast<size_t>(B) * args.n_ple * 3u);
        }
      }
      if (args.n_per > 0u) {
        [enc setBuffer:buf_rids offset:0 atIndex:1];
        [enc setBuffer:dataset->buf_X_per offset:0 atIndex:2];
        [enc setBuffer:buf_params offset:0 atIndex:3];
        [enc setBuffer:buf_X_b offset:0 atIndex:4];
        dispatch_tgs_2d(enc, ms.p_periodic_fwd, (B + 63u) / 64u, args.n_per, 64u, 1u);
      }
      if (args.n_cat > 0u) {
        uint32_t d_cat_emb = args.d_train - (args.n_ple * 3u + args.n_per * args.d_proj);
        if (d_cat_emb > 0u) {
          [enc setBuffer:buf_rids offset:0 atIndex:1];
          [enc setBuffer:dataset->buf_cat_b offset:0 atIndex:2];
          [enc setBuffer:dataset->buf_cat_lookup offset:0 atIndex:3];
          [enc setBuffer:buf_params offset:0 atIndex:4];
          [enc setBuffer:buf_X_b offset:0 atIndex:5];
          dispatch_1d(enc, ms.p_cat_fwd, static_cast<size_t>(B) * d_cat_emb);
        }
      }
      [enc endEncoding];
    }

    if (args.use_film > 0u) {
      MPSMatrix* mC = wrap_mat(buf_C_b, 0, B, args.d_ctx);
      MPSMatrix* mWc = wrap_mat(buf_params, args.off_W_ctx_pack, args.d_ctx, 2u * args.H);
      MPSMatrix* mCo = wrap_mat(buf_Ctx_out, 0, B, 2u * args.H);
      MPSMatrixMultiplication* op = get_gemm(false, false, B, 2u * args.H, args.d_ctx, 1, args.inv_sqrt_dctx);
      [op encodeToCommandBuffer:cb leftMatrix:mC rightMatrix:mWc resultMatrix:mCo];

      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      [enc setBuffer:buf_Ctx_out offset:0 atIndex:1];
      [enc setBuffer:buf_Gamma_b offset:0 atIndex:2];
      dispatch_1d(enc, ms.p_film_tanh, static_cast<size_t>(B) * args.H);
      [enc endEncoding];
    }

    // L1 GEMM: (B x d_in_pad) @ (d_in_pad x KH_pad) -> A1 (B x KH_pad)
    {
      MPSMatrix* mX = wrap_mat(buf_X_b, 0, B, d_in_pad);
      MPSMatrix* mW1e = wrap_mat(buf_W1_eff, 0, d_in_pad, KH_pad);
      MPSMatrix* mA1 = wrap_mat(buf_A1, 0, B, KH_pad);
      MPSMatrixMultiplication* op = get_gemm(false, false, B, KH_pad, d_in_pad, 1, args.w1_scale);
      [op encodeToCommandBuffer:cb leftMatrix:mX rightMatrix:mW1e resultMatrix:mA1];
    }

    // SiLU1 + RMSNorm + R2
    {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      if (is_eval) {
        [enc setBuffer:buf_params offset:0 atIndex:1];
        [enc setBuffer:buf_A1 offset:0 atIndex:2];
        [enc setBuffer:buf_H1 offset:0 atIndex:3];
        [enc setBuffer:buf_H1_drop offset:0 atIndex:4];
        dispatch_tgs(enc, ms.p_silu1_eval, KB, h_tg);
      } else {
        [enc setBuffer:buf_rids offset:0 atIndex:1];
        [enc setBuffer:buf_params offset:0 atIndex:2];
        [enc setBuffer:buf_A1 offset:0 atIndex:3];
        [enc setBuffer:buf_H1 offset:0 atIndex:4];
        [enc setBuffer:buf_H1_drop offset:0 atIndex:5];
        [enc setBuffer:buf_rms_inv1 offset:0 atIndex:6];
        dispatch_tgs(enc, ms.p_silu1_fwd, KB, h_tg);
      }
      [enc endEncoding];
    }

    // L2 GEMM: (KB x H_pad) @ (H_pad x H_pad) -> A2 (KB x H_pad) [+ G2 if use_glu]
    {
      MPSMatrix* mH1d = wrap_mat(buf_H1_drop, 0, KB, H_pad);
      MPSMatrix* mW2 = wrap_weight_square(buf_params, args.off_W2, buf_W2_pad);
      MPSMatrix* mA2 = wrap_mat(buf_A2, 0, KB, H_pad);
      MPSMatrixMultiplication* op = get_gemm(false, false, KB, H_pad, H_pad, 1, args.w2_scale);
      [op encodeToCommandBuffer:cb leftMatrix:mH1d rightMatrix:mW2 resultMatrix:mA2];
      if (args.use_glu > 0u) {
        MPSMatrix* mW2g = wrap_weight_square(buf_params, args.off_W2_g, buf_W2g_pad);
        MPSMatrix* mG2 = wrap_mat(buf_G2, 0, KB, H_pad);
        [op encodeToCommandBuffer:cb leftMatrix:mH1d rightMatrix:mW2g resultMatrix:mG2];
      }
    }

    if (args.n_layers >= 3u) {
      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        if (is_eval) {
          [enc setBuffer:buf_params offset:0 atIndex:1];
          [enc setBuffer:buf_H1 offset:0 atIndex:2];
          [enc setBuffer:buf_A2 offset:0 atIndex:3];
          [enc setBuffer:buf_H2 offset:0 atIndex:4];
          [enc setBuffer:buf_H2_r3_drop offset:0 atIndex:5];
          [enc setBuffer:buf_G2 offset:0 atIndex:6];
          dispatch_tgs(enc, ms.p_silu2_rms_eval, KB, h_tg);
        } else {
          [enc setBuffer:buf_rids offset:0 atIndex:1];
          [enc setBuffer:buf_params offset:0 atIndex:2];
          [enc setBuffer:buf_H1 offset:0 atIndex:3];
          [enc setBuffer:buf_A2 offset:0 atIndex:4];
          [enc setBuffer:buf_H2 offset:0 atIndex:5];
          [enc setBuffer:buf_H2_r3_drop offset:0 atIndex:6];
          [enc setBuffer:buf_rms_inv2 offset:0 atIndex:7];
          [enc setBuffer:buf_G2 offset:0 atIndex:8];
          dispatch_tgs(enc, ms.p_silu2_rms_fwd, KB, h_tg);
        }
        [enc endEncoding];
      }

      // L3 GEMM: (KB x H_pad) @ (H_pad x H_pad) -> A3 (KB x H_pad) [+ G3 if use_glu]
      {
        MPSMatrix* mH2r = wrap_mat(buf_H2_r3_drop, 0, KB, H_pad);
        MPSMatrix* mW3 = wrap_weight_square(buf_params, args.off_W3, buf_W3_pad);
        MPSMatrix* mA3 = wrap_mat(buf_A3, 0, KB, H_pad);
        MPSMatrixMultiplication* op = get_gemm(false, false, KB, H_pad, H_pad, 1, args.w2_scale);
        [op encodeToCommandBuffer:cb leftMatrix:mH2r rightMatrix:mW3 resultMatrix:mA3];
        if (args.use_glu > 0u) {
          MPSMatrix* mW3g = wrap_weight_square(buf_params, args.off_W3_g, buf_W3g_pad);
          MPSMatrix* mG3 = wrap_mat(buf_G3, 0, KB, H_pad);
          [op encodeToCommandBuffer:cb leftMatrix:mH2r rightMatrix:mW3g resultMatrix:mG3];
        }
      }
    }
  }

  void encode_train_batch(id<MTLCommandBuffer> cb, MetalBatchArgs args) {
    MetalSingleton& ms = MetalSingleton::get();
    const uint32_t B = args.B;
    const uint32_t KH_pad = args.K * H_pad;
    const uint32_t KB = args.K * B;
    const bool is_3l = (args.n_layers >= 3u);
    const bool fast_1d_head = (args.out_dim == 1u && args.task_type != 2u);
    const NSUInteger h_tg = (H_pad <= 256u) ? static_cast<NSUInteger>(H_pad) : 256u;

    // Choose adaptive tile sizes for fused backward reductions
    args.b_tile_rms = (B >= 512u) ? 16u : ((B >= 128u) ? 8u : 4u);
    args.b_tile_head = (B >= 512u) ? 16u : ((B >= 128u) ? 8u : 4u);
    const uint32_t n_tiles_rms = (B + args.b_tile_rms - 1u) / args.b_tile_rms;

    // Forward up to A_last (A3 if 3L, A2 if 2L)
    encode_forward_to_A_last(cb, args, buf_theta, buf_train_row_ids, true, false);

    id<MTLBuffer> buf_A_last = is_3l ? buf_A3 : buf_A2;
    id<MTLBuffer> buf_G_last = is_3l ? buf_G3 : buf_G2;
    id<MTLBuffer> buf_H_prev = is_3l ? buf_H2 : buf_H1;
    id<MTLBuffer> buf_dA_last = is_3l ? buf_dA3 : buf_dA2;
    id<MTLBuffer> buf_dG_last = is_3l ? buf_dG3 : buf_dG2;
    id<MTLBuffer> buf_dH_last = is_3l ? buf_dH3 : buf_dH2;
    const uint32_t off_B_last = is_3l ? args.off_B3 : args.off_B2;
    const uint32_t off_Bg_last = is_3l ? args.off_B3_g : args.off_B2_g;
    const uint32_t off_gb_last = is_3l ? args.off_glu_beta3 : args.off_glu_beta2;

    if (fast_1d_head) {
      // M4.1: Fused SiLU_last + FiLM + skip + Head + Loss -> dEta (ZERO H_last_drop/A_sig/S_last/Eta writes!)
      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
        [enc setBuffer:buf_theta offset:0 atIndex:2];
        [enc setBuffer:buf_Gamma_b offset:0 atIndex:3];
        [enc setBuffer:buf_Ctx_out offset:0 atIndex:4];
        [enc setBuffer:buf_H_prev offset:0 atIndex:5];
        [enc setBuffer:buf_A_last offset:0 atIndex:6];
        [enc setBuffer:dataset->buf_y_work offset:0 atIndex:7];
        [enc setBuffer:dataset->buf_base_work offset:0 atIndex:8];
        [enc setBuffer:dataset->buf_sw offset:0 atIndex:9];
        [enc setBuffer:buf_dEta offset:0 atIndex:10];
        [enc setBuffer:buf_G_last offset:0 atIndex:11];
        dispatch_tgs(enc, ms.p_silu_last_fused_head_loss, KB, h_tg);

        // M4.2: grad_b_out + fused head & last-layer backward -> dA_last, grad_W_out, grad_B_last (+ dCtx_out)
        [enc setBuffer:buf_dEta offset:0 atIndex:1];
        [enc setBuffer:buf_grad offset:0 atIndex:2];
        dispatch_tgs(enc, ms.p_head_bwd_b_out, args.K, 32u);

        const uint32_t n_h_tiles = (H_pad + 31u) / 32u;
        uint32_t n_tiles_head = 1u;
        if (args.use_film > 0u) {
          n_tiles_head = (B + 7u) / 8u;
          [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
          [enc setBuffer:buf_theta offset:0 atIndex:2];
          [enc setBuffer:buf_Gamma_b offset:0 atIndex:3];
          [enc setBuffer:buf_Ctx_out offset:0 atIndex:4];
          [enc setBuffer:buf_H_prev offset:0 atIndex:5];
          [enc setBuffer:buf_A_last offset:0 atIndex:6];
          [enc setBuffer:buf_dEta offset:0 atIndex:7];
          [enc setBuffer:buf_dA_last offset:0 atIndex:8];
          [enc setBuffer:buf_dCtx_out offset:0 atIndex:9];
          [enc setBuffer:buf_part_a offset:0 atIndex:10];
          [enc setBuffer:buf_part_b offset:0 atIndex:11];
          [enc setBuffer:buf_part_ga offset:0 atIndex:12];
          [enc setBuffer:buf_G_last offset:0 atIndex:13];
          [enc setBuffer:buf_dG_last offset:0 atIndex:14];
          [enc setBuffer:buf_part_gg offset:0 atIndex:15];
          dispatch_tgs_2d(enc, ms.p_head_silu_last_bwd_film_p1, n_h_tiles, n_tiles_head, 32u, 4u);
        } else {
          n_tiles_head = (B + args.b_tile_head - 1u) / args.b_tile_head;
          [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
          [enc setBuffer:buf_theta offset:0 atIndex:2];
          [enc setBuffer:buf_H_prev offset:0 atIndex:3];
          [enc setBuffer:buf_A_last offset:0 atIndex:4];
          [enc setBuffer:buf_dEta offset:0 atIndex:5];
          [enc setBuffer:buf_dA_last offset:0 atIndex:6];
          [enc setBuffer:buf_part_a offset:0 atIndex:7];
          [enc setBuffer:buf_part_b offset:0 atIndex:8];
          [enc setBuffer:buf_part_ga offset:0 atIndex:9];
          [enc setBuffer:buf_G_last offset:0 atIndex:10];
          [enc setBuffer:buf_dG_last offset:0 atIndex:11];
          [enc setBuffer:buf_part_gg offset:0 atIndex:12];
          dispatch_tgs_3d(enc, ms.p_head_silu_last_bwd_nofilm_p1, n_h_tiles, n_tiles_head, args.K, 32u, 4u, 1u);
        }

        struct { uint32_t x, y, z, w; } p0 = {args.K, args.H, n_tiles_head, args.off_W_out};
        uint32_t off_b = off_B_last;
        [enc setBuffer:buf_part_a offset:0 atIndex:0];
        [enc setBuffer:buf_part_b offset:0 atIndex:1];
        [enc setBuffer:buf_grad offset:0 atIndex:2];
        [enc setBytes:&p0 length:sizeof(p0) atIndex:3];
        [enc setBytes:&off_b length:sizeof(off_b) atIndex:4];
        dispatch_2d_threads(enc, ms.p_reduce_pair_p2, args.H, args.K, 32u, 4u);
        if (args.use_param_act > 0u) {
          struct { uint32_t x, y, z, w; } pa = {args.K, args.H, n_tiles_head, is_3l ? args.off_alpha3 : args.off_alpha2};
          [enc setBuffer:buf_part_ga offset:0 atIndex:0];
          [enc setBuffer:buf_grad offset:0 atIndex:1];
          [enc setBytes:&pa length:sizeof(pa) atIndex:2];
          dispatch_1d(enc, ms.p_reduce_alpha_p2, args.H);
        }
        if (args.use_glu > 0u) {
          uint32_t off_bg = off_Bg_last;
          [enc setBytes:&args length:sizeof(args) atIndex:0];
          [enc setBuffer:buf_dG_last offset:0 atIndex:1];
          [enc setBuffer:buf_grad offset:0 atIndex:2];
          [enc setBytes:&off_bg length:sizeof(off_bg) atIndex:3];
          dispatch_tgs_2d(enc, ms.p_reduce_b_last_2d, (args.H + 31u) / 32u, args.K, 32u, 4u);

          struct { uint32_t x, y, z, w; } pg = {args.K, args.H, n_tiles_head, off_gb_last};
          [enc setBuffer:buf_part_gg offset:0 atIndex:0];
          [enc setBuffer:buf_grad offset:0 atIndex:1];
          [enc setBytes:&pg length:sizeof(pg) atIndex:2];
          dispatch_1d(enc, ms.p_reduce_alpha_p2, args.H);
        }
        [enc endEncoding];
      }
    } else {
      // Multiclass (out_dim > 1) path using batched MPS Head GEMMs
      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
        [enc setBuffer:buf_theta offset:0 atIndex:2];
        [enc setBuffer:buf_Gamma_b offset:0 atIndex:3];
        [enc setBuffer:buf_Ctx_out offset:0 atIndex:4];
        [enc setBuffer:buf_H_prev offset:0 atIndex:5];
        [enc setBuffer:buf_A_last offset:0 atIndex:6];
        [enc setBuffer:buf_H_last_drop offset:0 atIndex:7];
        [enc setBuffer:buf_G_last offset:0 atIndex:8];
        dispatch_1d(enc, ms.p_silu_last_mc_fwd, static_cast<size_t>(KB) * H_pad);
        [enc endEncoding];
      }
      {
        MPSMatrix* mHld = wrap_batched_strided(buf_H_last_drop, 0, B, args.H, H_pad, args.K);
        MPSMatrix* mWout = wrap_batched(buf_theta, args.off_W_out, args.H, args.out_dim, args.K);
        MPSMatrix* mEta = wrap_batched(buf_Eta, 0, B, args.out_dim, args.K);
        MPSMatrixMultiplication* op = get_gemm(false, false, B, args.out_dim, args.H, args.K, args.inv_sqrt_H);
        [op encodeToCommandBuffer:cb leftMatrix:mHld rightMatrix:mWout resultMatrix:mEta];
      }
      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
        [enc setBuffer:dataset->buf_y_work offset:0 atIndex:2];
        [enc setBuffer:dataset->buf_base_work offset:0 atIndex:3];
        [enc setBuffer:dataset->buf_sw offset:0 atIndex:4];
        [enc setBuffer:buf_theta offset:0 atIndex:5];
        [enc setBuffer:buf_Eta offset:0 atIndex:6];
        [enc setBuffer:buf_dEta offset:0 atIndex:7];
        dispatch_1d(enc, ms.p_head_loss_bwd, KB);
        [enc endEncoding];
      }
      {
        MPSMatrix* mHld = wrap_batched_strided(buf_H_last_drop, 0, B, args.H, H_pad, args.K);
        MPSMatrix* mDEta = wrap_batched(buf_dEta, 0, B, args.out_dim, args.K);
        MPSMatrix* mGWout = wrap_batched(buf_grad, args.off_W_out, args.H, args.out_dim, args.K);
        MPSMatrixMultiplication* op_gw = get_gemm(true, false, args.H, args.out_dim, B, args.K, args.inv_sqrt_H);
        [op_gw encodeToCommandBuffer:cb leftMatrix:mHld rightMatrix:mDEta resultMatrix:mGWout];

        MPSMatrix* mWout = wrap_batched(buf_theta, args.off_W_out, args.H, args.out_dim, args.K);
        MPSMatrix* mDHl = wrap_batched_strided(buf_dH_last, 0, B, args.H, H_pad, args.K);
        MPSMatrixMultiplication* op_dh = get_gemm(false, true, B, args.H, args.out_dim, args.K, args.inv_sqrt_H);
        [op_dh encodeToCommandBuffer:cb leftMatrix:mDEta rightMatrix:mWout resultMatrix:mDHl];
      }
      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_dEta offset:0 atIndex:1];
        [enc setBuffer:buf_grad offset:0 atIndex:2];
        dispatch_tgs(enc, ms.p_head_bwd_b_out, static_cast<size_t>(args.K) * args.out_dim, 32u);

        [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
        [enc setBuffer:buf_theta offset:0 atIndex:2];
        [enc setBuffer:buf_Gamma_b offset:0 atIndex:3];
        [enc setBuffer:buf_A_last offset:0 atIndex:4];
        [enc setBuffer:buf_dH_last offset:0 atIndex:5];
        [enc setBuffer:buf_dA_last offset:0 atIndex:6];
        [enc setBuffer:buf_dCtx_out offset:0 atIndex:7];
        [enc setBuffer:buf_part_ga offset:0 atIndex:8];
        [enc setBuffer:buf_G_last offset:0 atIndex:9];
        [enc setBuffer:buf_dG_last offset:0 atIndex:10];
        [enc setBuffer:buf_part_gg offset:0 atIndex:11];
        dispatch_1d(enc, ms.p_silu_last_mc_bwd, static_cast<size_t>(B) * H_pad);

        uint32_t off_b = off_B_last;
        [enc setBuffer:buf_dA_last offset:0 atIndex:1];
        [enc setBuffer:buf_grad offset:0 atIndex:2];
        [enc setBytes:&off_b length:sizeof(off_b) atIndex:3];
        dispatch_tgs_2d(enc, ms.p_reduce_b_last_2d, (args.H + 31u) / 32u, args.K, 32u, 4u);
        if (args.use_glu > 0u) {
          uint32_t off_bg = off_Bg_last;
          [enc setBuffer:buf_dG_last offset:0 atIndex:1];
          [enc setBuffer:buf_grad offset:0 atIndex:2];
          [enc setBytes:&off_bg length:sizeof(off_bg) atIndex:3];
          dispatch_tgs_2d(enc, ms.p_reduce_b_last_2d, (args.H + 31u) / 32u, args.K, 32u, 4u);
        }
        if (args.use_param_act > 0u) {
          struct { uint32_t x, y, z, w; } pa = {B, args.H, is_3l ? args.off_alpha3 : args.off_alpha2, 0u};
          [enc setBuffer:buf_part_ga offset:0 atIndex:0];
          [enc setBuffer:buf_grad offset:0 atIndex:1];
          [enc setBytes:&pa length:sizeof(pa) atIndex:2];
          dispatch_1d(enc, ms.p_reduce_alpha_mc, args.H);
        }
        if (args.use_glu > 0u) {
          struct { uint32_t x, y, z, w; } pg = {B, args.H, off_gb_last, 0u};
          [enc setBuffer:buf_part_gg offset:0 atIndex:0];
          [enc setBuffer:buf_grad offset:0 atIndex:1];
          [enc setBytes:&pg length:sizeof(pg) atIndex:2];
          dispatch_1d(enc, ms.p_reduce_alpha_mc, args.H);
        }
        [enc endEncoding];
      }
    }

    // Layer 3 backward (if 3L): Split-K grad_W3 (+ grad_W3_g), dH2_norm, fused RMSNorm2+R3+SiLU2 backward
    if (is_3l) {
      encode_splitk_square_gw(cb, buf_H2_r3_drop, buf_dA3, KB, args.w2_scale, args.off_W3);
      if (args.use_glu > 0u) {
        encode_splitk_square_gw(cb, buf_H2_r3_drop, buf_dG3, KB, args.w2_scale, args.off_W3_g);
      }

      {
        MPSMatrix* mDA3 = wrap_mat(buf_dA3, 0, KB, H_pad);
        MPSMatrix* mW3 = wrap_weight_square(buf_theta, args.off_W3, buf_W3_pad);
        MPSMatrix* mDH2n = wrap_mat(buf_dH2_norm, 0, KB, H_pad);
        MPSMatrixMultiplication* op_dh2 = get_gemm(false, true, KB, H_pad, H_pad, 1, args.w2_scale);
        [op_dh2 encodeToCommandBuffer:cb leftMatrix:mDA3 rightMatrix:mW3 resultMatrix:mDH2n];
        if (args.use_glu > 0u) {
          MPSMatrix* mDG3 = wrap_mat(buf_dG3, 0, KB, H_pad);
          MPSMatrix* mW3g = wrap_weight_square(buf_theta, args.off_W3_g, buf_W3g_pad);
          MPSMatrixMultiplication* op_dh2_g = get_gemm(false, true, KB, H_pad, H_pad, 1, args.w2_scale, 1.0);
          [op_dh2_g encodeToCommandBuffer:cb leftMatrix:mDG3 rightMatrix:mW3g resultMatrix:mDH2n];
        }
      }

      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
        [enc setBuffer:buf_theta offset:0 atIndex:2];
        [enc setBuffer:buf_dH2_norm offset:0 atIndex:3];
        [enc setBuffer:buf_H2 offset:0 atIndex:4];
        [enc setBuffer:buf_A2 offset:0 atIndex:5];
        [enc setBuffer:buf_rms_inv2 offset:0 atIndex:6];
        [enc setBuffer:buf_dEta offset:0 atIndex:7];
        [enc setBuffer:buf_dH3 offset:0 atIndex:8];
        [enc setBuffer:buf_dA2 offset:0 atIndex:9];
        [enc setBuffer:buf_dH2 offset:0 atIndex:10];
        [enc setBuffer:buf_part_a offset:0 atIndex:11];
        [enc setBuffer:buf_part_b offset:0 atIndex:12];
        [enc setBuffer:buf_part_ga offset:0 atIndex:13];
        [enc setBuffer:buf_G2 offset:0 atIndex:14];
        [enc setBuffer:buf_dG2 offset:0 atIndex:15];
        [enc setBuffer:buf_part_gg offset:0 atIndex:16];
        id<MTLComputePipelineState> p_r3 = (H_pad <= 256u) ? ms.p_rmsnorm_r3_bwd_p1 : ms.p_rmsnorm_r3_bwd_p1_large;
        dispatch_tgs_2d(enc, p_r3, n_tiles_rms, args.K, h_tg, 1u);

        struct { uint32_t x, y, z, w; } p0 = {args.K, args.H, n_tiles_rms, args.off_R3};
        uint32_t off_b = args.off_B2;
        [enc setBuffer:buf_part_a offset:0 atIndex:0];
        [enc setBuffer:buf_part_b offset:0 atIndex:1];
        [enc setBuffer:buf_grad offset:0 atIndex:2];
        [enc setBytes:&p0 length:sizeof(p0) atIndex:3];
        [enc setBytes:&off_b length:sizeof(off_b) atIndex:4];
        dispatch_2d_threads(enc, ms.p_reduce_pair_p2, args.H, args.K, 32u, 4u);
        if (args.use_param_act > 0u) {
          struct { uint32_t x, y, z, w; } pa = {args.K, args.H, n_tiles_rms, args.off_alpha2};
          [enc setBuffer:buf_part_ga offset:0 atIndex:0];
          [enc setBuffer:buf_grad offset:0 atIndex:1];
          [enc setBytes:&pa length:sizeof(pa) atIndex:2];
          dispatch_1d(enc, ms.p_reduce_alpha_p2, args.H);
        }
        if (args.use_glu > 0u) {
          uint32_t off_bg = args.off_B2_g;
          [enc setBytes:&args length:sizeof(args) atIndex:0];
          [enc setBuffer:buf_dG2 offset:0 atIndex:1];
          [enc setBuffer:buf_grad offset:0 atIndex:2];
          [enc setBytes:&off_bg length:sizeof(off_bg) atIndex:3];
          dispatch_tgs_2d(enc, ms.p_reduce_b_last_2d, (args.H + 31u) / 32u, args.K, 32u, 4u);

          struct { uint32_t x, y, z, w; } pg = {args.K, args.H, n_tiles_rms, args.off_glu_beta2};
          [enc setBuffer:buf_part_gg offset:0 atIndex:0];
          [enc setBuffer:buf_grad offset:0 atIndex:1];
          [enc setBytes:&pg length:sizeof(pg) atIndex:2];
          dispatch_1d(enc, ms.p_reduce_alpha_p2, args.H);
        }
        [enc endEncoding];
      }
    }

    // Layer 2 backward: Split-K grad_W2 (+ grad_W2_g), dH1_norm
    encode_splitk_square_gw(cb, buf_H1_drop, buf_dA2, KB, args.w2_scale, args.off_W2);
    if (args.use_glu > 0u) {
      encode_splitk_square_gw(cb, buf_H1_drop, buf_dG2, KB, args.w2_scale, args.off_W2_g);
    }

    {
      MPSMatrix* mDA2 = wrap_mat(buf_dA2, 0, KB, H_pad);
      MPSMatrix* mW2 = wrap_weight_square(buf_theta, args.off_W2, buf_W2_pad);
      MPSMatrix* mDH1n = wrap_mat(buf_dH1_norm, 0, KB, H_pad);
      MPSMatrixMultiplication* op_dh1 = get_gemm(false, true, KB, H_pad, H_pad, 1, args.w2_scale);
      [op_dh1 encodeToCommandBuffer:cb leftMatrix:mDA2 rightMatrix:mW2 resultMatrix:mDH1n];
      if (args.use_glu > 0u) {
        MPSMatrix* mDG2 = wrap_mat(buf_dG2, 0, KB, H_pad);
        MPSMatrix* mW2g = wrap_weight_square(buf_theta, args.off_W2_g, buf_W2g_pad);
        MPSMatrixMultiplication* op_dh1_g = get_gemm(false, true, KB, H_pad, H_pad, 1, args.w2_scale, 1.0);
        [op_dh1_g encodeToCommandBuffer:cb leftMatrix:mDG2 rightMatrix:mW2g resultMatrix:mDH1n];
      }
    }

    // Fused RMSNorm1 + R2 + SiLU1 backward -> dA1, grad_R2, grad_B1 (+ M4.3 custom FiLM bwd in same encoder!)
    {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
      [enc setBuffer:buf_theta offset:0 atIndex:2];
      [enc setBuffer:buf_dH1_norm offset:0 atIndex:3];
      [enc setBuffer:buf_H1 offset:0 atIndex:4];
      [enc setBuffer:buf_A1 offset:0 atIndex:5];
      [enc setBuffer:buf_rms_inv1 offset:0 atIndex:6];
      [enc setBuffer:buf_dEta offset:0 atIndex:7];
      [enc setBuffer:buf_dH2 offset:0 atIndex:8];
      [enc setBuffer:buf_dA1 offset:0 atIndex:9];
      [enc setBuffer:buf_part_a offset:0 atIndex:10];
      [enc setBuffer:buf_part_b offset:0 atIndex:11];
      [enc setBuffer:buf_part_ga offset:0 atIndex:12];
      id<MTLComputePipelineState> p_r2 = (H_pad <= 256u) ? ms.p_rmsnorm_r2_bwd_p1 : ms.p_rmsnorm_r2_bwd_p1_large;
      dispatch_tgs_2d(enc, p_r2, n_tiles_rms, args.K, h_tg, 1u);

      struct { uint32_t x, y, z, w; } p0 = {args.K, args.H, n_tiles_rms, args.off_R2};
      uint32_t off_b = args.off_B1;
      [enc setBuffer:buf_part_a offset:0 atIndex:0];
      [enc setBuffer:buf_part_b offset:0 atIndex:1];
      [enc setBuffer:buf_grad offset:0 atIndex:2];
      [enc setBytes:&p0 length:sizeof(p0) atIndex:3];
      [enc setBytes:&off_b length:sizeof(off_b) atIndex:4];
      dispatch_2d_threads(enc, ms.p_reduce_pair_p2, args.H, args.K, 32u, 4u);
      if (args.use_param_act > 0u) {
        struct { uint32_t x, y, z, w; } pa = {args.K, args.H, n_tiles_rms, args.off_alpha1};
        [enc setBuffer:buf_part_ga offset:0 atIndex:0];
        [enc setBuffer:buf_grad offset:0 atIndex:1];
        [enc setBytes:&pa length:sizeof(pa) atIndex:2];
        dispatch_1d(enc, ms.p_reduce_alpha_p2, args.H);
      }

      if (args.use_film > 0u) {
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_C_b offset:0 atIndex:1];
        [enc setBuffer:buf_dCtx_out offset:0 atIndex:2];
        [enc setBuffer:buf_grad offset:0 atIndex:3];
        dispatch_tgs_2d(enc, ms.p_film_bwd_custom, (2u * args.H + 31u) / 32u, args.d_ctx, 32u, 8u);
      }
      [enc endEncoding];
    }

    // Layer 1 backward: Split-K grad_W1_eff & dX_tr
    {
      const uint32_t sk_l1 = choose_split_k(B, max_sk_l1, 64u);
      if (sk_l1 == 1u) {
        MPSMatrix* mXb = wrap_mat(buf_X_b, 0, B, d_in_pad);
        MPSMatrix* mDA1 = wrap_mat(buf_dA1, 0, B, KH_pad);
        MPSMatrix* mGWe = wrap_mat(buf_grad_W1_eff, 0, d_in_pad, KH_pad);
        MPSMatrixMultiplication* op_gw1 = get_gemm(true, false, d_in_pad, KH_pad, B, 1, args.w1_scale);
        [op_gw1 encodeToCommandBuffer:cb leftMatrix:mXb rightMatrix:mDA1 resultMatrix:mGWe];
      } else {
        const uint32_t slice_b = B / sk_l1;
        MPSMatrix* mXb = wrap_batched(buf_X_b, 0, slice_b, d_in_pad, sk_l1);
        MPSMatrix* mDA1 = wrap_batched(buf_dA1, 0, slice_b, KH_pad, sk_l1);
        MPSMatrix* mSk = wrap_batched(buf_splitk_scratch, 0, d_in_pad, KH_pad, sk_l1);
        MPSMatrixMultiplication* op_gw1 = get_gemm(true, false, d_in_pad, KH_pad, slice_b, sk_l1, args.w1_scale);
        [op_gw1 encodeToCommandBuffer:cb leftMatrix:mXb rightMatrix:mDA1 resultMatrix:mSk];

        struct { uint32_t x, y, z, w; } d1 = {args.d_in, d_in_pad, KH_pad / 4u, sk_l1};
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:buf_splitk_scratch offset:0 atIndex:0];
        [enc setBuffer:buf_grad_W1_eff offset:0 atIndex:1];
        [enc setBytes:&d1 length:sizeof(d1) atIndex:2];
        dispatch_2d_threads(enc, ms.p_splitk_reduce_rect4, KH_pad / 4u, args.d_in, 32u, 4u);
        [enc endEncoding];
      }

      if (args.d_train > 0u) {
        MPSMatrix* mDA1 = wrap_mat(buf_dA1, 0, B, KH_pad);
        MPSMatrix* mWeTr = wrap_mat(buf_W1_eff, static_cast<size_t>(args.d_static) * KH_pad, d_train_pad, KH_pad);
        MPSMatrix* mDXtr = wrap_mat(buf_dX_tr, 0, B, d_train_pad);
        MPSMatrixMultiplication* op_dx = get_gemm(false, true, B, d_train_pad, KH_pad, 1, args.w1_scale);
        [op_dx encodeToCommandBuffer:cb leftMatrix:mDA1 rightMatrix:mWeTr resultMatrix:mDXtr];
      }
    }

    // L1 reductions + Trainable input embeddings backward (M4.4 + M5.2) + Global Grad Norm + AdamW + EMA
    // All fused in a single compute command encoder (zero MPS roundtrips left!)
    {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      [enc setBuffer:buf_theta offset:0 atIndex:1];
      [enc setBuffer:buf_grad_W1_eff offset:0 atIndex:2];
      [enc setBuffer:buf_grad offset:0 atIndex:3];
      dispatch_1d(enc, ms.p_reduce_w1, static_cast<size_t>(args.d_in) * args.H);
      dispatch_tgs(enc, ms.p_reduce_rin, static_cast<size_t>(args.d_in) * args.K, 32u);
      if (args.use_input_scaling > 0u) {
        dispatch_tgs(enc, ms.p_reduce_sin, static_cast<size_t>(args.d_in), 32u);
      }

      if (args.d_train > 0u) {
        if (args.in_thresh_u24 > 0u) {
          [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
          [enc setBuffer:buf_dX_tr offset:0 atIndex:2];
          dispatch_1d(enc, ms.p_input_drop_bwd, static_cast<size_t>(B) * args.d_train);
        }
        if (args.n_ple > 0u) {
          [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
          [enc setBuffer:dataset->buf_ple_m offset:0 atIndex:2];
          [enc setBuffer:dataset->buf_ple_f offset:0 atIndex:3];
          [enc setBuffer:dataset->buf_ple_mean offset:0 atIndex:4];
          [enc setBuffer:dataset->buf_ple_mult offset:0 atIndex:5];
          [enc setBuffer:buf_X_b offset:0 atIndex:6];
          [enc setBuffer:buf_X_ple_sig offset:0 atIndex:7];
          [enc setBuffer:buf_dX_tr offset:0 atIndex:8];
          [enc setBuffer:buf_grad offset:0 atIndex:9];
          dispatch_tgs(enc, ms.p_ple_bwd_fused, static_cast<size_t>(args.n_ple) * 3u, 128u);
        }
        if (args.n_per > 0u) {
          [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
          [enc setBuffer:dataset->buf_X_per offset:0 atIndex:2];
          [enc setBuffer:buf_theta offset:0 atIndex:3];
          [enc setBuffer:buf_dX_tr offset:0 atIndex:4];
          [enc setBuffer:buf_grad offset:0 atIndex:5];
          dispatch_tgs(enc, ms.p_per_bwd_all_fused, args.n_per, 128u);
        }
        if (args.n_cat > 0u && args.n_cat_slots > 0u) {
          [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
          [enc setBuffer:dataset->buf_cat_b offset:0 atIndex:2];
          [enc setBuffer:dataset->buf_cat_slots offset:0 atIndex:3];
          [enc setBuffer:buf_dX_tr offset:0 atIndex:4];
          [enc setBuffer:buf_grad offset:0 atIndex:5];
          dispatch_tgs(enc, ms.p_cat_bwd, args.n_cat_slots, 32u);
        }
      }

      // Global gradient norm + clip + AdamW + EMA update
      [enc setBuffer:buf_grad offset:0 atIndex:1];
      [enc setBuffer:buf_partial_sq offset:0 atIndex:2];
      dispatch_tgs(enc, ms.p_grad_norm_part, args.n_norm_groups, 256u);

      [enc setBuffer:buf_partial_sq offset:0 atIndex:1];
      [enc setBuffer:buf_clip offset:0 atIndex:2];
      dispatch_tgs(enc, ms.p_grad_norm_final, 1, 32u);

      [enc setBuffer:buf_clip offset:0 atIndex:1];
      [enc setBuffer:buf_grad offset:0 atIndex:2];
      [enc setBuffer:buf_lr_mult offset:0 atIndex:3];
      [enc setBuffer:buf_wd_mult offset:0 atIndex:4];
      [enc setBuffer:buf_theta offset:0 atIndex:5];
      [enc setBuffer:buf_m offset:0 atIndex:6];
      [enc setBuffer:buf_v offset:0 atIndex:7];
      [enc setBuffer:buf_ema offset:0 atIndex:8];
      dispatch_1d(enc, ms.p_adamw_ema, args.total_params);
      [enc endEncoding];
    }
  }

  void encode_eval_chunk(id<MTLCommandBuffer> cb, const MetalBatchArgs& args,
                         id<MTLBuffer> buf_params, id<MTLBuffer> buf_rids,
                         bool build_precomp, uint32_t st_out) {
    MetalSingleton& ms = MetalSingleton::get();
    const uint32_t B = args.B;
    const uint32_t KB = args.K * B;
    const bool is_3l = (args.n_layers >= 3u);
    const NSUInteger h_tg = (H_pad <= 256u) ? static_cast<NSUInteger>(H_pad) : 256u;

    encode_forward_to_A_last(cb, args, buf_params, buf_rids, build_precomp, true);

    id<MTLBuffer> buf_A_last = is_3l ? buf_A3 : buf_A2;
    id<MTLBuffer> buf_G_last = is_3l ? buf_G3 : buf_G2;
    id<MTLBuffer> buf_H_prev = is_3l ? buf_H2 : buf_H1;
    id<MTLBuffer> buf_sigma_bind = buf_eval_sigma ? buf_eval_sigma : buf_dummy;
    id<MTLBuffer> buf_hraw_bind = buf_eval_h_raw ? buf_eval_h_raw : buf_dummy;

    if (args.out_dim == 1u) {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      [enc setBuffer:buf_params offset:0 atIndex:1];
      [enc setBuffer:buf_Gamma_b offset:0 atIndex:2];
      [enc setBuffer:buf_Ctx_out offset:0 atIndex:3];
      [enc setBuffer:buf_H_prev offset:0 atIndex:4];
      [enc setBuffer:buf_A_last offset:0 atIndex:5];
      [enc setBuffer:buf_eval_out offset:0 atIndex:6];
      [enc setBuffer:buf_sigma_bind offset:0 atIndex:7];
      [enc setBuffer:buf_hraw_bind offset:0 atIndex:8];
      [enc setBytes:&st_out length:sizeof(uint32_t) atIndex:9];
      [enc setBuffer:(buf_bma_prior ? buf_bma_prior : buf_dummy) offset:0 atIndex:10];
      [enc setBuffer:buf_G_last offset:0 atIndex:11];
      dispatch_tgs(enc, ms.p_eval_silu_last_head_1d, B, h_tg);
      [enc endEncoding];
    } else {
      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_params offset:0 atIndex:1];
        [enc setBuffer:buf_Gamma_b offset:0 atIndex:2];
        [enc setBuffer:buf_Ctx_out offset:0 atIndex:3];
        [enc setBuffer:buf_H_prev offset:0 atIndex:4];
        [enc setBuffer:buf_A_last offset:0 atIndex:5];
        [enc setBuffer:buf_H_last_drop offset:0 atIndex:6];
        [enc setBuffer:buf_G_last offset:0 atIndex:7];
        dispatch_1d(enc, ms.p_eval_silu_last_mc, static_cast<size_t>(KB) * H_pad);
        [enc endEncoding];
      }
      {
        MPSMatrix* mHl = wrap_batched_strided(buf_H_last_drop, 0, B, args.H, H_pad, args.K);
        MPSMatrix* mWout = wrap_batched(buf_params, args.off_W_out, args.H, args.out_dim, args.K);
        MPSMatrix* mEta = wrap_batched(buf_Eta, 0, B, args.out_dim, args.K);
        MPSMatrixMultiplication* op = get_gemm(false, false, B, args.out_dim, args.H, args.K, args.inv_sqrt_H);
        [op encodeToCommandBuffer:cb leftMatrix:mHl rightMatrix:mWout resultMatrix:mEta];
      }
      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_params offset:0 atIndex:1];
        [enc setBuffer:buf_Eta offset:0 atIndex:2];
        [enc setBuffer:buf_eval_out offset:0 atIndex:3];
        [enc setBuffer:buf_sigma_bind offset:0 atIndex:4];
        [enc setBytes:&st_out length:sizeof(uint32_t) atIndex:5];
        [enc setBuffer:(buf_bma_prior ? buf_bma_prior : buf_dummy) offset:0 atIndex:6];
        dispatch_1d(enc, ms.p_eval_head_avg_ext, B);

        if ((args.eval_flags & 2u) != 0u) {
          [enc setBuffer:buf_H_last_drop offset:0 atIndex:1];
          [enc setBuffer:buf_hraw_bind offset:0 atIndex:2];
          dispatch_2d_threads(enc, ms.p_eval_h_mean, args.H, B, 32u, 4u);
        }
        [enc endEncoding];
      }
    }
  }
};

// ---------- MetalTrunkRunner Public Methods ----------

MetalTrunkRunner::MetalTrunkRunner(const MetalTrunkSpec& spec,
                                   const MetalParamLayout& layout,
                                   const MetalDatasetHostView& data)
    : impl_(new Impl(spec, layout, std::make_shared<MetalDatasetHandle::Impl>(spec, data))) {}

MetalTrunkRunner::MetalTrunkRunner(const MetalTrunkSpec& spec,
                                   const MetalParamLayout& layout,
                                   const MetalDatasetHandle& shared_data)
    : impl_(new Impl(spec, layout, shared_data.impl_)) {}

MetalTrunkRunner::~MetalTrunkRunner() {
  delete impl_;
  impl_ = nullptr;
}

bool MetalTrunkRunner::is_valid() const noexcept {
  return impl_ && impl_->valid;
}

void MetalTrunkRunner::set_theta_and_init_ema(const float* flat_theta) {
  if (!is_valid() || !flat_theta) return;
  size_t bytes = impl_->layout.total_params * sizeof(float);
  std::memcpy(impl_->buf_theta.contents, flat_theta, bytes);
  if (impl_->buf_ema) {
    std::memcpy(impl_->buf_ema.contents, flat_theta, bytes);
  }
}

void MetalTrunkRunner::set_theta(const float* flat_theta) {
  if (!is_valid() || !flat_theta) return;
  size_t bytes = impl_->layout.total_params * sizeof(float);
  std::memcpy(impl_->buf_theta.contents, flat_theta, bytes);
}

void MetalTrunkRunner::set_bma(bool active, double beta, const std::vector<float>& prior) {
  if (!is_valid()) return;
  if (!active || static_cast<int>(prior.size()) < impl_->spec.out_dim) {
    impl_->bma_active = false;
    impl_->bma_beta = 1.0f;
    return;
  }
  size_t n_floats = static_cast<size_t>(std::max(1, impl_->spec.out_dim));
  size_t bytes = n_floats * sizeof(float);
  if (!impl_->buf_bma_prior || impl_->buf_bma_prior.length < bytes) {
    impl_->buf_bma_prior = impl_->new_shared_buf(std::max<size_t>(16u, bytes));
  }
  if (!impl_->buf_bma_prior) {
    impl_->bma_active = false;
    return;
  }
  std::memcpy(impl_->buf_bma_prior.contents, prior.data(), bytes);
  impl_->bma_beta = static_cast<float>(beta);
  impl_->bma_active = true;
}

void MetalTrunkRunner::get_theta(float* flat_theta) const {
  if (!is_valid() || !flat_theta) return;
  size_t bytes = impl_->layout.total_params * sizeof(float);
  std::memcpy(flat_theta, impl_->buf_theta.contents, bytes);
}

void MetalTrunkRunner::get_ema(float* flat_ema) const {
  if (!is_valid() || !flat_ema) return;
  size_t bytes = impl_->layout.total_params * sizeof(float);
  id<MTLBuffer> src = impl_->buf_ema ? impl_->buf_ema : impl_->buf_theta;
  std::memcpy(flat_ema, src.contents, bytes);
}

void MetalTrunkRunner::reset_first_moments() {
  if (!is_valid() || !impl_->buf_m) return;
  size_t bytes = impl_->layout.total_params * sizeof(float);
  std::memset(impl_->buf_m.contents, 0, bytes);
}

void MetalTrunkRunner::run_epoch(const int* perm_rows, int n_tr,
                                 const std::vector<MetalEpochBatchSchedule>& batches,
                                 double eff_wd, double huber_delta,
                                 uint32_t in_thresh_u24, float inv_keep_in,
                                 uint32_t hid_thresh_u24, float inv_keep_hid,
                                 double beta1, double beta2, double eps,
                                 double label_smooth) {
  if (!is_valid() || impl_->eval_only || !perm_rows || n_tr <= 0 || batches.empty()) return;
  std::lock_guard<std::mutex> lk(impl_->run_mu);
  @autoreleasepool {
    if (static_cast<size_t>(n_tr) > impl_->cap_train_row_ids) {
      impl_->cap_train_row_ids = static_cast<size_t>(n_tr);
      impl_->buf_train_row_ids = impl_->new_shared_buf(impl_->cap_train_row_ids * sizeof(int));
    }
    std::memcpy(impl_->buf_train_row_ids.contents, perm_rows, static_cast<size_t>(n_tr) * sizeof(int));

    MetalBatchArgs base = impl_->make_base_args();
    base.use_row_ids = 1u;
    base.huber_delta = static_cast<float>(huber_delta);
    base.in_thresh_u24 = in_thresh_u24;
    base.inv_keep_in = inv_keep_in;
    base.hid_thresh_u24 = hid_thresh_u24;
    base.inv_keep_hid = inv_keep_hid;
    base.beta1 = static_cast<float>(beta1);
    base.omb1 = static_cast<float>(1.0 - beta1);
    base.beta2 = static_cast<float>(beta2);
    base.omb2 = static_cast<float>(1.0 - beta2);
    base.wd_eff = static_cast<float>(eff_wd);
    base.label_smooth = static_cast<float>(std::clamp(label_smooth, 0.0, 0.25));

    // Encode up to 16 batches per command buffer to balance GPU utilization & watchdog safety
    constexpr size_t kBatchesPerCmdBuf = 16;
    id<MTLCommandBuffer> cb = nil;
    for (size_t bi = 0; bi < batches.size(); ++bi) {
      if (!cb) cb = [impl_->queue commandBuffer];
      const auto& b = batches[bi];
      MetalBatchArgs args = base;
      args.st = static_cast<uint32_t>(b.st);
      args.B = static_cast<uint32_t>(b.B);
      args.inv_b = b.inv_b;
      args.batch_salt = b.batch_salt;
      args.lr = static_cast<float>(b.cur_lr);
      args.alpha_adam = static_cast<float>(b.cur_lr * std::sqrt(b.b2c) / std::max(1e-12, b.b1c));
      args.eps_scaled = static_cast<float>(eps * std::sqrt(b.b2c));
      args.ema_decay = b.ema_decay;
      impl_->encode_train_batch(cb, args);

      bool is_flush = ((bi + 1) % kBatchesPerCmdBuf == 0) || (bi + 1 == batches.size());
      if (is_flush) {
        [cb commit];
        if (bi + 1 == batches.size()) {
          [cb waitUntilCompleted];
        }
        cb = nil;
      }
    }
  }
}

void MetalTrunkRunner::eval_rows(const int* rows, int n_eval, bool use_ema,
                                 double* out_delta_cm, int out_delta_ld) const {
  eval_rows_ext(rows, n_eval, use_ema, out_delta_cm, out_delta_ld,
                nullptr, nullptr, 0, nullptr, nullptr, nullptr, 0, 0);
}

void MetalTrunkRunner::eval_rows_ext(const int* rows, int n_eval, bool use_ema,
                                     double* out_delta_cm, int out_delta_ld,
                                     double* out_sigma_nn,
                                     double* out_h_raw_cm, int out_h_raw_ld,
                                     const double* P_nn_cm, const double* h_mean,
                                     double* out_z_nn_cm, int out_z_nn_ld, int q_nn) const {
  if (!is_valid() || n_eval <= 0) return;
  if (!rows && n_eval > impl_->dataset->n_rows_total) {
    n_eval = impl_->dataset->n_rows_total;
  }
  const int O = impl_->spec.out_dim;
  const int H = impl_->spec.H;
  const bool want_sigma = (out_sigma_nn != nullptr);
  const bool want_z = (out_z_nn_cm != nullptr && P_nn_cm != nullptr && h_mean != nullptr && q_nn > 0);
  const bool want_hraw = (out_h_raw_cm != nullptr);
  const bool need_h_mean = want_hraw || want_z;
  const int d_ld = (out_delta_ld > 0) ? out_delta_ld : n_eval;
  const int h_ld = (out_h_raw_ld > 0) ? out_h_raw_ld : n_eval;
  const int z_ld = (out_z_nn_ld > 0) ? out_z_nn_ld : n_eval;

  std::lock_guard<std::mutex> lk(impl_->run_mu);
  @autoreleasepool {
    id<MTLBuffer> buf_rids = impl_->buf_dummy;
    if (rows != nullptr) {
      if (static_cast<size_t>(n_eval) > impl_->cap_eval_row_ids) {
        impl_->cap_eval_row_ids = static_cast<size_t>(n_eval);
        impl_->buf_eval_row_ids = impl_->new_shared_buf(impl_->cap_eval_row_ids * sizeof(int));
      }
      std::memcpy(impl_->buf_eval_row_ids.contents, rows, static_cast<size_t>(n_eval) * sizeof(int));
      buf_rids = impl_->buf_eval_row_ids;
    }

    const uint32_t chunk = std::max<uint32_t>(1u, impl_->max_ws_B);
    const size_t out_rows_alloc = need_h_mean ? static_cast<size_t>(std::min<uint32_t>(chunk, static_cast<uint32_t>(n_eval)))
                                              : static_cast<size_t>(n_eval);
    const size_t need_out = out_rows_alloc * static_cast<size_t>(O);
    if (need_out > impl_->cap_eval_out) {
      impl_->cap_eval_out = need_out;
      impl_->buf_eval_out = impl_->new_shared_buf(need_out * sizeof(float));
    }
    if (want_sigma && out_rows_alloc > impl_->cap_eval_sigma) {
      impl_->cap_eval_sigma = out_rows_alloc;
      impl_->buf_eval_sigma = impl_->new_shared_buf(out_rows_alloc * sizeof(float));
    }
    if (need_h_mean) {
      const size_t need_hraw_elems = static_cast<size_t>(std::min<uint32_t>(chunk, static_cast<uint32_t>(n_eval))) * static_cast<size_t>(H);
      if (need_hraw_elems > impl_->cap_eval_h_raw) {
        impl_->cap_eval_h_raw = need_hraw_elems;
        impl_->buf_eval_h_raw = impl_->new_shared_buf(need_hraw_elems * sizeof(float));
      }
    }

    MetalBatchArgs base = impl_->make_base_args();
    base.use_row_ids = (rows != nullptr) ? 1u : 0u;
    base.in_thresh_u24 = 0u;
    base.inv_keep_in = 1.0f;
    base.hid_thresh_u24 = 0u;
    base.inv_keep_hid = 1.0f;
    const bool use_bma = impl_->bma_active && (impl_->buf_bma_prior != nil);
    base.eval_flags = (want_sigma ? 1u : 0u) | (need_h_mean ? 2u : 0u) | (use_bma ? 4u : 0u);
    base.bma_beta = use_bma ? impl_->bma_beta : 1.0f;

    id<MTLBuffer> buf_params = (use_ema && impl_->buf_ema) ? impl_->buf_ema : impl_->buf_theta;

    if (!need_h_mean) {
      // Fast batched path: encode chunks into command buffers with zero intermediate CPU sync
      constexpr uint32_t kChunksPerCmdBuf = 8u;
      id<MTLCommandBuffer> cb = nil;
      uint32_t ch_in_cb = 0u;
      for (uint32_t st = 0; st < static_cast<uint32_t>(n_eval); st += chunk) {
        if (!cb) cb = [impl_->queue commandBuffer];
        uint32_t B = std::min<uint32_t>(chunk, static_cast<uint32_t>(n_eval) - st);
        MetalBatchArgs args = base;
        args.st = st;
        args.B = B;
        args.inv_b = 1.0f / static_cast<float>(B);
        impl_->encode_eval_chunk(cb, args, buf_params, buf_rids, (st == 0u), st);
        ++ch_in_cb;
        const bool is_last = (st + B >= static_cast<uint32_t>(n_eval));
        if (ch_in_cb >= kChunksPerCmdBuf || is_last) {
          [cb commit];
          if (is_last) {
            [cb waitUntilCompleted];
          }
          cb = nil;
          ch_in_cb = 0u;
        }
      }

      if (out_delta_cm) {
        const float* src = static_cast<const float*>(impl_->buf_eval_out.contents);
        if (O == 1) {
          for (int i = 0; i < n_eval; ++i) out_delta_cm[i] = static_cast<double>(src[i]);
        } else {
          for (int oc = 0; oc < O; ++oc) {
            double* dst_col = out_delta_cm + static_cast<size_t>(oc) * d_ld;
            for (int i = 0; i < n_eval; ++i) {
              dst_col[i] = static_cast<double>(src[static_cast<size_t>(i) * O + oc]);
            }
          }
        }
      }
      if (want_sigma) {
        const float* s_src = static_cast<const float*>(impl_->buf_eval_sigma.contents);
        for (int i = 0; i < n_eval; ++i) out_sigma_nn[i] = static_cast<double>(s_src[i]);
      }
    } else {
      // Chunk-wise path for out_h_raw_cm and/or out_z_nn_cm (NEVER allocates full N x H matrix!)
      std::vector<double> P_rm;
      if (want_z) {
        P_rm.resize(static_cast<size_t>(H) * static_cast<size_t>(q_nn));
        for (int c = 0; c < H; ++c) {
          for (int m = 0; m < q_nn; ++m) {
            P_rm[static_cast<size_t>(c) * q_nn + m] = P_nn_cm[static_cast<size_t>(m) * H + c];
          }
        }
      }
      std::vector<double> z_acc(want_z ? static_cast<size_t>(q_nn) : 0u, 0.0);

      for (uint32_t st = 0; st < static_cast<uint32_t>(n_eval); st += chunk) {
        uint32_t B = std::min<uint32_t>(chunk, static_cast<uint32_t>(n_eval) - st);
        MetalBatchArgs args = base;
        args.st = st;
        args.B = B;
        args.inv_b = 1.0f / static_cast<float>(B);

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        impl_->encode_eval_chunk(cb, args, buf_params, buf_rids, (st == 0u), 0u);
        [cb commit];
        [cb waitUntilCompleted];

        if (out_delta_cm) {
          const float* src = static_cast<const float*>(impl_->buf_eval_out.contents);
          if (O == 1) {
            double* dst = out_delta_cm + st;
            for (uint32_t bi = 0; bi < B; ++bi) dst[bi] = static_cast<double>(src[bi]);
          } else {
            for (int oc = 0; oc < O; ++oc) {
              double* dst_col = out_delta_cm + static_cast<size_t>(oc) * d_ld + st;
              for (uint32_t bi = 0; bi < B; ++bi) {
                dst_col[bi] = static_cast<double>(src[static_cast<size_t>(bi) * O + oc]);
              }
            }
          }
        }
        if (want_sigma) {
          const float* s_src = static_cast<const float*>(impl_->buf_eval_sigma.contents);
          for (uint32_t bi = 0; bi < B; ++bi) out_sigma_nn[st + bi] = static_cast<double>(s_src[bi]);
        }

        const float* h_src = static_cast<const float*>(impl_->buf_eval_h_raw.contents);
        if (want_hraw) {
          for (int c = 0; c < H; ++c) {
            double* dst_col = out_h_raw_cm + static_cast<size_t>(c) * h_ld + st;
            for (uint32_t bi = 0; bi < B; ++bi) {
              dst_col[bi] = static_cast<double>(h_src[static_cast<size_t>(bi) * H + c]);
            }
          }
        }
        if (want_z) {
          if (q_nn == 4) {
            double* z0 = out_z_nn_cm + 0 * static_cast<size_t>(z_ld) + st;
            double* z1 = out_z_nn_cm + 1 * static_cast<size_t>(z_ld) + st;
            double* z2 = out_z_nn_cm + 2 * static_cast<size_t>(z_ld) + st;
            double* z3 = out_z_nn_cm + 3 * static_cast<size_t>(z_ld) + st;
            for (uint32_t bi = 0; bi < B; ++bi) {
              const float* hr = h_src + static_cast<size_t>(bi) * H;
              double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
              for (int c = 0; c < H; ++c) {
                double hc = static_cast<double>(hr[c]) - h_mean[c];
                const double* pr = P_rm.data() + static_cast<size_t>(c) * 4u;
                a0 += hc * pr[0];
                a1 += hc * pr[1];
                a2 += hc * pr[2];
                a3 += hc * pr[3];
              }
              z0[bi] = a0;
              z1[bi] = a1;
              z2[bi] = a2;
              z3[bi] = a3;
            }
          } else {
            for (uint32_t bi = 0; bi < B; ++bi) {
              const float* hr = h_src + static_cast<size_t>(bi) * H;
              std::fill(z_acc.begin(), z_acc.end(), 0.0);
              for (int c = 0; c < H; ++c) {
                double hc = static_cast<double>(hr[c]) - h_mean[c];
                const double* pr = P_rm.data() + static_cast<size_t>(c) * q_nn;
                for (int m = 0; m < q_nn; ++m) z_acc[m] += hc * pr[m];
              }
              for (int m = 0; m < q_nn; ++m) {
                out_z_nn_cm[static_cast<size_t>(m) * z_ld + st + bi] = z_acc[m];
              }
            }
          }
        }
      }
    }
  }
}

} // namespace metal_backend
} // namespace tabweave

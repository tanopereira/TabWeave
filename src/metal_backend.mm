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

struct alignas(16) MetalBatchArgs {
  uint64_t batch_salt;
  uint32_t st;
  uint32_t B;
  uint32_t K;
  uint32_t H;
  uint32_t d_static;
  uint32_t d_train;
  uint32_t d_in;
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
  uint32_t in_thresh_u24;
  uint32_t hid_thresh_u24;
  uint32_t total_params;
  uint32_t n_cat_slots;
  uint32_t n_norm_groups;
  uint32_t n_layers;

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
  uint16_t pad;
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
  uint d_static;
  uint d_train;
  uint d_in;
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
  uint in_thresh_u24;
  uint hid_thresh_u24;
  uint total_params;
  uint n_cat_slots;
  uint n_norm_groups;
  uint n_layers;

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
  ushort pad;
  uint emb_col_offset;
  uint grad_base_offset;
};

inline ulong splitmix64_dev(ulong x) {
  x += 0x9e3779b97f4a7c15UL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9UL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebUL;
  return x ^ (x >> 31);
}

inline float det_drop_scale_dev(ulong batch_salt, int row_id, ulong layer_tag,
                                ulong coord, uint thresh_u24, float inv_keep) {
  if (thresh_u24 == 0u) return 1.0f;
  ulong h = splitmix64_dev(batch_salt ^
                           (ulong(row_id) * 0x9e3779b97f4a7c15UL) ^
                           (layer_tag << 48) ^ coord);
  uint r24 = uint(h >> 40);
  return (r24 < thresh_u24) ? 0.0f : inv_keep;
}

kernel void k_build_w1_eff(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* params [[buffer(1)]],
    device float* W1_eff [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  uint KH = a.K * a.H;
  uint tot = a.d_in * KH;
  if (tid >= tot) return;
  uint c = tid / KH;
  uint kh = tid % KH;
  uint k = kh / a.H;
  uint h = kh % a.H;
  W1_eff[tid] = params[a.off_W1 + c * a.H + h] * params[a.off_R_in + c * a.K + k];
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

kernel void k_gather_static(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* X_st_rm [[buffer(2)]],
    device float* X_b [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  uint tot = a.B * a.d_static;
  if (tid >= tot) return;
  uint bi = tid / a.d_static;
  uint c = tid % a.d_static;
  int r = row_ids[a.st + bi];
  float v = X_st_rm[uint(r) * a.d_static + c];
  if (a.in_thresh_u24 > 0u) {
    v *= det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(c), a.in_thresh_u24, a.inv_keep_in);
  }
  X_b[bi * a.d_in + c] = v;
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
  int r = row_ids[a.st + bi];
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
  int r = row_ids[a.st + bi];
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
  X_b[bi * a.d_in + a.d_static + col] = y;
}

kernel void k_periodic_fwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* X_per_rm [[buffer(2)]],
    const device float* params [[buffer(3)]],
    device float* CS [[buffer(4)]],
    device float* Ps [[buffer(5)]],
    device float* X_b [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
  uint tot = a.B * a.n_per;
  if (tid >= tot) return;
  uint bi = tid / a.n_per;
  uint u = tid % a.n_per;
  int r = row_ids[a.st + bi];
  float x = X_per_rm[uint(r) * a.n_per + u];
  uint kf = a.k_freq;
  uint two_kf = 2u * kf;
  uint cs_base = (u * a.B + bi) * two_kf;
  for (uint f = 0; f < kf; ++f) {
    float th = 6.28318530717958647692f * params[a.off_per_omega + u * kf + f] * x;
    CS[cs_base + f] = cos(th);
    CS[cs_base + kf + f] = sin(th);
  }
  uint per_col0 = a.n_ple * 3u;
  uint w_base = a.off_per_W + u * two_kf * a.d_proj;
  uint ps_base = (u * a.B + bi) * a.d_proj;
  for (uint c = 0; c < a.d_proj; ++c) {
    float z = params[a.off_per_bias + u * a.d_proj + c];
    for (uint f = 0; f < two_kf; ++f) {
      z += CS[cs_base + f] * params[w_base + f * a.d_proj + c];
    }
    float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
    Ps[ps_base + c] = sig;
    float y = z * sig;
    uint train_col = per_col0 + u * a.d_proj + c;
    if (a.in_thresh_u24 > 0u) {
      y *= det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(a.d_static + train_col), a.in_thresh_u24, a.inv_keep_in);
    }
    X_b[bi * a.d_in + a.d_static + train_col] = y;
  }
}

kernel void k_cat_fwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device uchar* cat_b_rm [[buffer(2)]],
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
  int r = row_ids[a.st + bi];
  uint slot = min(uint(cat_b_rm[uint(r) * a.n_cat + lu.col]), uint(lu.card - 1));
  float y = params[a.off_cat_E + lu.grad_offset + slot * uint(lu.dim) + uint(lu.u_dim)];
  uint train_col = a.n_ple * 3u + a.n_per * a.d_proj + ei;
  if (a.in_thresh_u24 > 0u) {
    y *= det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(a.d_static + train_col), a.in_thresh_u24, a.inv_keep_in);
  }
  X_b[bi * a.d_in + a.d_static + train_col] = y;
}

kernel void k_silu1_rmsnorm_r2_fwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* A1 [[buffer(3)]],
    device float* A1_sig [[buffer(4)]],
    device float* H1 [[buffer(5)]],
    device float* H1_norm [[buffer(6)]],
    device float* H1_drop [[buffer(7)]],
    device float* rms_inv1 [[buffer(8)]],
    uint kb_tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint k = kb_tg / a.B;
  uint b = kb_tg % a.B;
  int r = row_ids[a.st + b];
  uint a1_base = (b * a.K + k) * a.H;
  uint kbh_base = kb_tg * a.H;
  uint b1_base = a.off_B1 + k * a.H;
  uint r2_base = a.off_R2 + k * a.H;

  float sq = 0.0f;
  for (uint h = lid; h < a.H; h += tg_size) {
    float z = A1[a1_base + h] + params[b1_base + h];
    float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
    float h1v = z * sig;
    A1_sig[kbh_base + h] = sig;
    H1[kbh_base + h] = h1v;
    sq += h1v * h1v;
  }

  threadgroup float tg_sq[16];
  float s_sq = simd_sum(sq);
  if (simd_lane == 0u) tg_sq[simd_id] = s_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n_sg = (tg_size + 31u) / 32u;
  if (simd_id == 0u) {
    float v = (simd_lane < n_sg) ? tg_sq[simd_lane] : 0.0f;
    float tot_sq = simd_sum(v);
    if (simd_lane == 0u) tg_sq[0] = rsqrt(tot_sq * a.inv_H_f + 1e-5f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv_r = tg_sq[0];
  if (lid == 0u) rms_inv1[kb_tg] = inv_r;

  for (uint h = lid; h < a.H; h += tg_size) {
    float yn = H1[kbh_base + h] * inv_r;
    H1_norm[kbh_base + h] = yn;
    float ds = (a.hid_thresh_u24 > 0u)
                   ? det_drop_scale_dev(a.batch_salt, r, 2UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                   : 1.0f;
    H1_drop[kbh_base + h] = yn * ds * params[r2_base + h];
  }
}

kernel void k_silu2_rmsnorm_r3_fwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* H1 [[buffer(3)]],
    const device float* A2 [[buffer(4)]],
    device float* A2_sig [[buffer(5)]],
    device float* S2 [[buffer(6)]],
    device float* H2 [[buffer(7)]],
    device float* H2_norm [[buffer(8)]],
    device float* H2_r3_drop [[buffer(9)]],
    device float* rms_inv2 [[buffer(10)]],
    uint kb_tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint k = kb_tg / a.B;
  uint b = kb_tg % a.B;
  int r = row_ids[a.st + b];
  uint kbh_base = kb_tg * a.H;
  uint b2_base = a.off_B2 + k * a.H;
  uint r3_base = a.off_R3 + k * a.H;

  float sq = 0.0f;
  for (uint h = lid; h < a.H; h += tg_size) {
    float z = A2[kbh_base + h] + params[b2_base + h];
    float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
    float s2v = z * sig;
    float h2v = s2v + 0.5f * H1[kbh_base + h];
    A2_sig[kbh_base + h] = sig;
    S2[kbh_base + h] = s2v;
    H2[kbh_base + h] = h2v;
    sq += h2v * h2v;
  }

  threadgroup float tg_sq[16];
  float s_sq = simd_sum(sq);
  if (simd_lane == 0u) tg_sq[simd_id] = s_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n_sg = (tg_size + 31u) / 32u;
  if (simd_id == 0u) {
    float v = (simd_lane < n_sg) ? tg_sq[simd_lane] : 0.0f;
    float tot_sq = simd_sum(v);
    if (simd_lane == 0u) tg_sq[0] = rsqrt(tot_sq * a.inv_H_f + 1e-5f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv_r = tg_sq[0];
  if (lid == 0u) rms_inv2[kb_tg] = inv_r;

  for (uint h = lid; h < a.H; h += tg_size) {
    float yn = H2[kbh_base + h] * inv_r;
    H2_norm[kbh_base + h] = yn;
    float ds = (a.hid_thresh_u24 > 0u)
                   ? det_drop_scale_dev(a.batch_salt, r, 3UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                   : 1.0f;
    H2_r3_drop[kbh_base + h] = yn * ds * params[r3_base + h];
  }
}

kernel void k_silu2_film_skip_fwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* Gamma_b [[buffer(3)]],
    const device float* Ctx_out [[buffer(4)]],
    const device float* H_prev [[buffer(5)]],
    const device float* A_cur [[buffer(6)]],
    device float* A_cur_sig [[buffer(7)]],
    device float* S_cur [[buffer(8)]],
    device float* H_drop [[buffer(9)]],
    uint tid [[thread_position_in_grid]]) {
  uint KB = a.K * a.B;
  uint tot = KB * a.H;
  if (tid >= tot) return;
  uint kb = tid / a.H;
  uint h = tid % a.H;
  uint k = kb / a.B;
  uint b = kb % a.B;
  int r = row_ids[a.st + b];

  uint off_B = (a.n_layers >= 3u) ? a.off_B3 : a.off_B2;
  ulong dtag = (a.n_layers >= 3u) ? 4UL : 3UL;

  float z = A_cur[tid] + params[off_B + k * a.H + h];
  float sig = 1.0f / (1.0f + exp(-clamp(z, -20.0f, 20.0f)));
  float s_val = z * sig;
  A_cur_sig[tid] = sig;
  S_cur[tid] = s_val;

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
  int r = row_ids[a.st + b];
  float wi = (a.use_weights > 0u) ? sample_weight[r] : 1.0f;
  float sc = wi * a.inv_b * a.inv_K;

  if (a.task_type == 0u) {
    float err = base_work_rm[r] + (Eta[tid] + params[a.off_b_out + k]) - y_work[r];
    float ratio = err / a.huber_delta;
    dEta[tid] = (err * rsqrt(1.0f + ratio * ratio)) * sc;
  } else if (a.task_type == 1u) {
    float eta = clamp(base_work_rm[r] + (Eta[tid] + params[a.off_b_out + k]), -30.0f, 30.0f);
    float p = 1.0f / (1.0f + exp(-eta));
    dEta[tid] = (p - y_work[r]) * sc;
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
    for (uint oc = 0; oc < O; ++oc) {
      float ev = base_work_rm[r_off + oc] + (Eta[e_off + oc] + params[b_off + oc]);
      float ep = exp(clamp(ev - max_e, -60.0f, 0.0f)) * inv_se;
      float target = (int(oc) == cls) ? 1.0f : 0.0f;
      dEta[e_off + oc] = (ep - target) * sc;
    }
  }
}

kernel void k_eval_head_avg(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* params [[buffer(1)]],
    const device float* Eta [[buffer(2)]],
    device float* out_delta_rm [[buffer(3)]],
    constant uint& st_out [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  uint O = a.out_dim;
  uint tot = a.B * O;
  if (tid >= tot) return;
  uint bi = tid / O;
  uint oc = tid % O;
  float acc = 0.0f;
  for (uint k = 0; k < a.K; ++k) {
    acc += Eta[(k * a.B + bi) * O + oc] + params[a.off_b_out + k * O + oc];
  }
  out_delta_rm[(st_out + bi) * O + oc] = acc * a.inv_K;
}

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

kernel void k_silu2_film_bwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* Gamma_b [[buffer(2)]],
    const device float* S2 [[buffer(3)]],
    const device float* A2_sig [[buffer(4)]],
    device float* dH2 [[buffer(5)]],
    device float* dA2 [[buffer(6)]],
    device float* dCtx_out [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  uint tot = a.B * a.H;
  if (tid >= tot) return;
  uint b = tid / a.H;
  uint h = tid % a.H;
  int r = row_ids[a.st + b];

  float gv = (a.use_film > 0u) ? Gamma_b[b * a.H + h] : 0.0f;
  float dg_acc = 0.0f;
  float db_acc = 0.0f;
  ulong dtag = (a.n_layers >= 3u) ? 4UL : 3UL;
  for (uint k = 0; k < a.K; ++k) {
    uint idx = (k * a.B + b) * a.H + h;
    float dh2v = dH2[idx];
    if (a.hid_thresh_u24 > 0u) {
      dh2v *= det_drop_scale_dev(a.batch_salt, r, dtag, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid);
      dH2[idx] = dh2v;
    }
    float s2v = S2[idx];
    float sig = A2_sig[idx];
    float dsilu = sig + s2v * (1.0f - sig);
    if (a.use_film > 0u) {
      dg_acc += dh2v * s2v * (1.0f - gv * gv);
      db_acc += dh2v;
      dA2[idx] = dh2v * (1.0f + gv) * dsilu;
    } else {
      dA2[idx] = dh2v * dsilu;
    }
  }
  if (a.use_film > 0u) {
    dCtx_out[b * (2u * a.H) + h] = dg_acc;
    dCtx_out[b * (2u * a.H) + a.H + h] = db_acc;
  }
}

kernel void k_reduce_b2(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* dA_cur [[buffer(1)]],
    device float* grad [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  uint kh = tg_id;
  if (kh >= a.K * a.H) return;
  uint k = kh / a.H;
  uint h = kh % a.H;
  float s = 0.0f;
  for (uint b = simd_lane; b < a.B; b += 32u) {
    s += dA_cur[(k * a.B + b) * a.H + h];
  }
  s = simd_sum(s);
  uint off_B = (a.n_layers >= 3u) ? a.off_B3 : a.off_B2;
  if (simd_lane == 0u) grad[off_B + kh] = s;
}

kernel void k_rmsnorm_r3_silu2_bwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* dH2_norm [[buffer(3)]],
    const device float* H2_norm [[buffer(4)]],
    const device float* dH3 [[buffer(5)]],
    const device float* A2_sig [[buffer(6)]],
    const device float* S2 [[buffer(7)]],
    const device float* rms_inv2 [[buffer(8)]],
    device float* scratch_gyn [[buffer(9)]],
    device float* dA2 [[buffer(10)]],
    device float* dH2 [[buffer(11)]],
    uint kb_tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint k = kb_tg / a.B;
  uint b = kb_tg % a.B;
  int r = row_ids[a.st + b];
  uint kbh_base = kb_tg * a.H;
  uint r3_base = a.off_R3 + k * a.H;

  float ms_acc = 0.0f;
  for (uint h = lid; h < a.H; h += tg_size) {
    float ds = (a.hid_thresh_u24 > 0u)
                   ? det_drop_scale_dev(a.batch_salt, r, 3UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                   : 1.0f;
    float g_yn = dH2_norm[kbh_base + h] * params[r3_base + h] * ds;
    scratch_gyn[kbh_base + h] = g_yn;
    ms_acc += g_yn * H2_norm[kbh_base + h];
  }

  threadgroup float tg_ms[16];
  float s_ms = simd_sum(ms_acc);
  if (simd_lane == 0u) tg_ms[simd_id] = s_ms;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n_sg = (tg_size + 31u) / 32u;
  if (simd_id == 0u) {
    float v = (simd_lane < n_sg) ? tg_ms[simd_lane] : 0.0f;
    float tot_ms = simd_sum(v);
    if (simd_lane == 0u) tg_ms[0] = tot_ms * a.inv_H_f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ms_val = tg_ms[0];
  float inv_r = rms_inv2[kb_tg];

  for (uint h = lid; h < a.H; h += tg_size) {
    float dnorm = inv_r * (scratch_gyn[kbh_base + h] - H2_norm[kbh_base + h] * ms_val);
    float dh2 = dnorm + 0.5f * dH3[kbh_base + h];
    dH2[kbh_base + h] = dh2;
    float sig = A2_sig[kbh_base + h];
    float s2v = S2[kbh_base + h];
    dA2[kbh_base + h] = dh2 * (sig + s2v * (1.0f - sig));
  }
}

kernel void k_reduce_r3_b2(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* dH2_norm [[buffer(2)]],
    const device float* H2_norm [[buffer(3)]],
    const device float* dA2 [[buffer(4)]],
    device float* grad [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  uint kh = tg_id;
  if (kh >= a.K * a.H) return;
  uint k = kh / a.H;
  uint h = kh % a.H;
  float gr3 = 0.0f;
  float gb2 = 0.0f;
  for (uint b = simd_lane; b < a.B; b += 32u) {
    uint kb_idx = (k * a.B + b) * a.H + h;
    float ds = (a.hid_thresh_u24 > 0u)
                   ? det_drop_scale_dev(a.batch_salt, row_ids[a.st + b], 3UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                   : 1.0f;
    gr3 += dH2_norm[kb_idx] * H2_norm[kb_idx] * ds;
    gb2 += dA2[kb_idx];
  }
  gr3 = simd_sum(gr3);
  gb2 = simd_sum(gb2);
  if (simd_lane == 0u) {
    grad[a.off_R3 + kh] = gr3;
    grad[a.off_B2 + kh] = gb2;
  }
}

kernel void k_rmsnorm_r2_silu1_bwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* params [[buffer(2)]],
    const device float* dH1_norm [[buffer(3)]],
    const device float* H1_norm [[buffer(4)]],
    const device float* dH2 [[buffer(5)]],
    const device float* A1_sig [[buffer(6)]],
    const device float* H1 [[buffer(7)]],
    const device float* rms_inv1 [[buffer(8)]],
    device float* scratch_gyn [[buffer(9)]],
    device float* dA1 [[buffer(10)]],
    uint kb_tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  uint k = kb_tg / a.B;
  uint b = kb_tg % a.B;
  int r = row_ids[a.st + b];
  uint kbh_base = kb_tg * a.H;
  uint da1_base = (b * a.K + k) * a.H;
  uint r2_base = a.off_R2 + k * a.H;

  float ms_acc = 0.0f;
  for (uint h = lid; h < a.H; h += tg_size) {
    float ds = (a.hid_thresh_u24 > 0u)
                   ? det_drop_scale_dev(a.batch_salt, r, 2UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                   : 1.0f;
    float g_yn = dH1_norm[kbh_base + h] * params[r2_base + h] * ds;
    scratch_gyn[kbh_base + h] = g_yn;
    ms_acc += g_yn * H1_norm[kbh_base + h];
  }

  threadgroup float tg_ms[16];
  float s_ms = simd_sum(ms_acc);
  if (simd_lane == 0u) tg_ms[simd_id] = s_ms;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint n_sg = (tg_size + 31u) / 32u;
  if (simd_id == 0u) {
    float v = (simd_lane < n_sg) ? tg_ms[simd_lane] : 0.0f;
    float tot_ms = simd_sum(v);
    if (simd_lane == 0u) tg_ms[0] = tot_ms * a.inv_H_f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ms_val = tg_ms[0];
  float inv_r = rms_inv1[kb_tg];

  for (uint h = lid; h < a.H; h += tg_size) {
    float dnorm = inv_r * (scratch_gyn[kbh_base + h] - H1_norm[kbh_base + h] * ms_val);
    float dh1 = dnorm + 0.5f * dH2[kbh_base + h];
    float sig = A1_sig[kbh_base + h];
    float h1v = H1[kbh_base + h];
    dA1[da1_base + h] = dh1 * (sig + h1v * (1.0f - sig));
  }
}

kernel void k_reduce_r2_b1(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* dH1_norm [[buffer(2)]],
    const device float* H1_norm [[buffer(3)]],
    const device float* dA1 [[buffer(4)]],
    device float* grad [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  uint kh = tg_id;
  if (kh >= a.K * a.H) return;
  uint k = kh / a.H;
  uint h = kh % a.H;
  float gr2 = 0.0f;
  float gb1 = 0.0f;
  for (uint b = simd_lane; b < a.B; b += 32u) {
    uint kb_idx = (k * a.B + b) * a.H + h;
    float ds = (a.hid_thresh_u24 > 0u)
                   ? det_drop_scale_dev(a.batch_salt, row_ids[a.st + b], 2UL, ulong(k) * 1024UL + ulong(h), a.hid_thresh_u24, a.inv_keep_hid)
                   : 1.0f;
    gr2 += dH1_norm[kb_idx] * H1_norm[kb_idx] * ds;
    gb1 += dA1[(b * a.K + k) * a.H + h];
  }
  gr2 = simd_sum(gr2);
  gb1 = simd_sum(gb1);
  if (simd_lane == 0u) {
    grad[a.off_R2 + kh] = gr2;
    grad[a.off_B1 + kh] = gb1;
  }
}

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
  uint KH = a.K * a.H;
  uint ge_base = c * KH + h;
  uint r_base = a.off_R_in + c * a.K;
  float acc = 0.0f;
  for (uint k = 0; k < a.K; ++k) {
    acc += grad_W1_eff[ge_base + k * a.H] * params[r_base + k];
  }
  grad[a.off_W1 + tid] = acc;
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
  uint KH = a.K * a.H;
  uint ge_base = c * KH + k * a.H;
  uint w1_base = a.off_W1 + c * a.H;
  float acc = 0.0f;
  for (uint h = simd_lane; h < a.H; h += 32u) {
    acc += grad_W1_eff[ge_base + h] * params[w1_base + h];
  }
  acc = simd_sum(acc);
  if (simd_lane == 0u) grad[a.off_R_in + ck] = acc;
}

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
  dX_tr[tid] *= det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(a.d_static + c), a.in_thresh_u24, a.inv_keep_in);
}

kernel void k_ple_bwd_dz(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* X_b [[buffer(2)]],
    const device float* X_ple_sig [[buffer(3)]],
    device float* dX_tr [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  uint ple_cols = a.n_ple * 3u;
  uint tot = a.B * ple_cols;
  if (tid >= tot) return;
  uint bi = tid / ple_cols;
  uint col = tid % ple_cols;
  int r = row_ids[a.st + bi];
  float ds = (a.in_thresh_u24 > 0u)
                 ? det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(a.d_static + col), a.in_thresh_u24, a.inv_keep_in)
                 : 1.0f;
  float out_y = X_b[bi * a.d_in + a.d_static + col];
  float clean_y = (ds > 0.0f) ? (out_y / ds) : 0.0f;
  float sig = X_ple_sig[tid];
  float dz = dX_tr[bi * a.d_train + col] * (sig + clean_y * (1.0f - sig));
  dX_tr[bi * a.d_train + col] = dz;
}

kernel void k_ple_bwd_bins(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device uchar* ple_m_rm [[buffer(2)]],
    const device float* ple_f_rm [[buffer(3)]],
    const device float* dX_tr [[buffer(4)]],
    device float* ple_acc [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  uint n_tasks = a.n_ple * 3u * a.ple_bins;
  if (tg_id >= n_tasks) return;
  uint mb = tg_id % a.ple_bins;
  uint pc = tg_id / a.ple_bins;
  uint p = pc / 3u;

  float acc_p = 0.0f;
  float acc_f = 0.0f;
  float acc_gb = 0.0f;
  for (uint bi = simd_lane; bi < a.B; bi += 32u) {
    int r = row_ids[a.st + bi];
    float dz = dX_tr[bi * a.d_train + pc];
    if (mb == 0u) acc_gb += dz;
    uint ms = uint(ple_m_rm[uint(r) * a.n_ple + p]);
    if (ms == mb) {
      acc_p += dz;
      acc_f += dz * ple_f_rm[uint(r) * a.n_ple + p];
    }
  }
  acc_p = simd_sum(acc_p);
  acc_f = simd_sum(acc_f);
  acc_gb = simd_sum(acc_gb);
  if (simd_lane == 0u) {
    ple_acc[tg_id * 3u + 0u] = acc_p;
    ple_acc[tg_id * 3u + 1u] = acc_f;
    if (mb == 0u) ple_acc[tg_id * 3u + 2u] = acc_gb;
  }
}

kernel void k_ple_bwd_suffix(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device float* ple_mean [[buffer(1)]],
    const device float* ple_mult [[buffer(2)]],
    const device float* ple_acc [[buffer(3)]],
    device float* grad [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  uint tot = a.n_ple * 3u;
  if (tid >= tot) return;
  uint p = tid / 3u;
  uint c = tid % 3u;
  uint base_acc = tid * a.ple_bins;
  float gb = ple_acc[base_acc * 3u + 2u];
  grad[a.off_ple_bias + tid] = gb;
  float suf = 0.0f;
  for (int mb = int(a.ple_bins) - 1; mb >= 0; --mb) {
    uint idx = p * a.ple_bins + uint(mb);
    uint a_idx = (base_acc + uint(mb)) * 3u;
    float g_m = suf + ple_acc[a_idx + 1u] - ple_mean[idx] * gb;
    grad[a.off_ple_W + idx * 3u + c] = g_m * ple_mult[idx];
    suf += ple_acc[a_idx + 0u];
  }
}

kernel void k_periodic_bwd_dpre(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* X_b [[buffer(2)]],
    const device float* Ps [[buffer(3)]],
    const device float* dX_tr [[buffer(4)]],
    device float* per_pre [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  uint tot = a.B * a.n_per;
  if (tid >= tot) return;
  uint bi = tid / a.n_per;
  uint u = tid % a.n_per;
  int r = row_ids[a.st + bi];
  uint per_col0 = a.n_ple * 3u;
  uint ps_base = (u * a.B + bi) * a.d_proj;
  for (uint c = 0; c < a.d_proj; ++c) {
    uint train_col = per_col0 + u * a.d_proj + c;
    float ds = (a.in_thresh_u24 > 0u)
                   ? det_drop_scale_dev(a.batch_salt, r, 1UL, ulong(a.d_static + train_col), a.in_thresh_u24, a.inv_keep_in)
                   : 1.0f;
    float out_y = X_b[bi * a.d_in + a.d_static + train_col];
    float clean_y = (ds > 0.0f) ? (out_y / ds) : 0.0f;
    float sig = Ps[ps_base + c];
    float d = dX_tr[bi * a.d_train + train_col] * (sig + clean_y * (1.0f - sig));
    per_pre[ps_base + c] = d;
  }
}

kernel void k_periodic_bwd_bias_om(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device float* X_per_rm [[buffer(2)]],
    const device float* per_pre [[buffer(3)]],
    const device float* CS [[buffer(4)]],
    const device float* grad_CS [[buffer(5)]],
    device float* grad [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  uint items_per_u = a.d_proj + a.k_freq;
  if (tg_id >= a.n_per * items_per_u) return;
  uint u = tg_id / items_per_u;
  uint item = tg_id % items_per_u;
  if (item < a.d_proj) {
    uint c = item;
    float gb = 0.0f;
    for (uint bi = simd_lane; bi < a.B; bi += 32u) {
      gb += per_pre[(u * a.B + bi) * a.d_proj + c];
    }
    gb = simd_sum(gb);
    if (simd_lane == 0u) grad[a.off_per_bias + u * a.d_proj + c] = gb;
  } else {
    uint f = item - a.d_proj;
    uint two_kf = 2u * a.k_freq;
    float sum_om = 0.0f;
    for (uint bi = simd_lane; bi < a.B; bi += 32u) {
      int r = row_ids[a.st + bi];
      float x = X_per_rm[uint(r) * a.n_per + u];
      uint cs_base = (u * a.B + bi) * two_kf;
      float g_cos = grad_CS[cs_base + f];
      float g_sin = grad_CS[cs_base + a.k_freq + f];
      float v_cos = CS[cs_base + f];
      float v_sin = CS[cs_base + a.k_freq + f];
      sum_om += x * (g_sin * v_cos - g_cos * v_sin);
    }
    sum_om = simd_sum(sum_om);
    if (simd_lane == 0u) grad[a.off_per_omega + u * a.k_freq + f] = 6.28318530717958647692f * sum_om;
  }
}

kernel void k_cat_bwd(
    constant MetalBatchArgs& a [[buffer(0)]],
    const device int* row_ids [[buffer(1)]],
    const device uchar* cat_b_rm [[buffer(2)]],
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
  uint base_col = m.emb_col_offset;
  uint g_base = a.off_cat_E + m.grad_base_offset + tgt_slot * dm;

  for (uint u0 = 0; u0 < dm; u0 += 8u) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint u_end = min(8u, dm - u0);
    for (uint bi = simd_lane; bi < a.B; bi += 32u) {
      int r = row_ids[a.st + bi];
      if (uint(cat_b_rm[uint(r) * a.n_cat + cat_col]) == tgt_slot) {
        const device float* dx = dX_tr + bi * a.d_train + base_col + u0;
        for (uint k = 0; k < u_end; ++k) acc[k] += dx[k];
      }
    }
    for (uint k = 0; k < u_end; ++k) {
      float tot = simd_sum(acc[k]);
      if (simd_lane == 0u) grad[g_base + u0 + k] = tot;
    }
  }
}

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
    s += g * g;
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
  // Assume n_norm_groups <= 32 so 1 simdgroup suffices cleanly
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
  theta[tid] = tv;
  ema_buf[tid] = a.ema_decay * ema_buf[tid] + (1.0f - a.ema_decay) * tv;
}
)METAL";

struct MetalSingleton {
  std::mutex init_mu;
  bool initialized = false;
  bool available = false;
  std::string device_name_str;
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;

  id<MTLComputePipelineState> p_build_w1_eff = nil;
  id<MTLComputePipelineState> p_build_ple_prefix = nil;
  id<MTLComputePipelineState> p_gather_static = nil;
  id<MTLComputePipelineState> p_gather_ctx = nil;
  id<MTLComputePipelineState> p_film_tanh = nil;
  id<MTLComputePipelineState> p_ple_fwd = nil;
  id<MTLComputePipelineState> p_periodic_fwd = nil;
  id<MTLComputePipelineState> p_cat_fwd = nil;
  id<MTLComputePipelineState> p_silu1_fwd = nil;
  id<MTLComputePipelineState> p_silu2_rms_fwd = nil;
  id<MTLComputePipelineState> p_silu2_fwd = nil;
  id<MTLComputePipelineState> p_head_loss_bwd = nil;
  id<MTLComputePipelineState> p_eval_head_avg = nil;
  id<MTLComputePipelineState> p_head_bwd_b_out = nil;
  id<MTLComputePipelineState> p_silu2_bwd = nil;
  id<MTLComputePipelineState> p_reduce_b2 = nil;
  id<MTLComputePipelineState> p_rmsnorm_r3_bwd = nil;
  id<MTLComputePipelineState> p_reduce_r3_b2 = nil;
  id<MTLComputePipelineState> p_rmsnorm_bwd = nil;
  id<MTLComputePipelineState> p_reduce_r2_b1 = nil;
  id<MTLComputePipelineState> p_reduce_w1 = nil;
  id<MTLComputePipelineState> p_reduce_rin = nil;
  id<MTLComputePipelineState> p_input_drop_bwd = nil;
  id<MTLComputePipelineState> p_ple_bwd_dz = nil;
  id<MTLComputePipelineState> p_ple_bwd_bins = nil;
  id<MTLComputePipelineState> p_ple_bwd_suffix = nil;
  id<MTLComputePipelineState> p_per_bwd_dpre = nil;
  id<MTLComputePipelineState> p_per_bwd_bias_om = nil;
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
    std::lock_guard<std::mutex> lk(init_mu);
    if (initialized) return;
    initialized = true;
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
      p_build_ple_prefix = make_pso("k_build_ple_prefix");
      p_gather_static = make_pso("k_gather_static");
      p_gather_ctx = make_pso("k_gather_ctx");
      p_film_tanh = make_pso("k_film_tanh");
      p_ple_fwd = make_pso("k_ple_fwd");
      p_periodic_fwd = make_pso("k_periodic_fwd");
      p_cat_fwd = make_pso("k_cat_fwd");
      p_silu1_fwd = make_pso("k_silu1_rmsnorm_r2_fwd");
      p_silu2_rms_fwd = make_pso("k_silu2_rmsnorm_r3_fwd");
      p_silu2_fwd = make_pso("k_silu2_film_skip_fwd");
      p_head_loss_bwd = make_pso("k_head_fwd_loss_bwd");
      p_eval_head_avg = make_pso("k_eval_head_avg");
      p_head_bwd_b_out = make_pso("k_head_bwd_b_out");
      p_silu2_bwd = make_pso("k_silu2_film_bwd");
      p_reduce_b2 = make_pso("k_reduce_b2");
      p_rmsnorm_r3_bwd = make_pso("k_rmsnorm_r3_silu2_bwd");
      p_reduce_r3_b2 = make_pso("k_reduce_r3_b2");
      p_rmsnorm_bwd = make_pso("k_rmsnorm_r2_silu1_bwd");
      p_reduce_r2_b1 = make_pso("k_reduce_r2_b1");
      p_reduce_w1 = make_pso("k_reduce_w1");
      p_reduce_rin = make_pso("k_reduce_rin");
      p_input_drop_bwd = make_pso("k_input_drop_bwd");
      p_ple_bwd_dz = make_pso("k_ple_bwd_dz");
      p_ple_bwd_bins = make_pso("k_ple_bwd_bins");
      p_ple_bwd_suffix = make_pso("k_ple_bwd_suffix");
      p_per_bwd_dpre = make_pso("k_periodic_bwd_dpre");
      p_per_bwd_bias_om = make_pso("k_periodic_bwd_bias_om");
      p_cat_bwd = make_pso("k_cat_bwd");
      p_grad_norm_part = make_pso("k_grad_norm_part");
      p_grad_norm_final = make_pso("k_grad_norm_final");
      p_adamw_ema = make_pso("k_adamw_ema_step");

      available = p_build_w1_eff && p_build_ple_prefix && p_gather_static && p_gather_ctx &&
                  p_film_tanh && p_ple_fwd && p_periodic_fwd && p_cat_fwd && p_silu1_fwd &&
                  p_silu2_rms_fwd && p_silu2_fwd && p_head_loss_bwd && p_eval_head_avg && p_head_bwd_b_out &&
                  p_silu2_bwd && p_reduce_b2 && p_rmsnorm_r3_bwd && p_reduce_r3_b2 &&
                  p_rmsnorm_bwd && p_reduce_r2_b1 &&
                  p_reduce_w1 && p_reduce_rin && p_input_drop_bwd && p_ple_bwd_dz &&
                  p_ple_bwd_bins && p_ple_bwd_suffix && p_per_bwd_dpre && p_per_bwd_bias_om &&
                  p_cat_bwd && p_grad_norm_part && p_grad_norm_final && p_adamw_ema;
    }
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
  MPSMatrixMultiplication* op = nil;
};

struct CachedMPSMatrix {
  const void* buf_ptr = nullptr;
  size_t elem_offset = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t n_mats = 0;
  MPSMatrix* mat = nil;
};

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

struct MetalTrunkRunner::Impl {
  MetalTrunkSpec spec;
  MetalParamLayout layout;
  bool valid = false;

  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  std::mutex run_mu;

  // Parameter + Optimizer buffers (MTLResourceStorageModeShared)
  id<MTLBuffer> buf_theta = nil;
  id<MTLBuffer> buf_ema = nil;
  id<MTLBuffer> buf_m = nil;
  id<MTLBuffer> buf_v = nil;
  id<MTLBuffer> buf_grad = nil;
  id<MTLBuffer> buf_lr_mult = nil;
  id<MTLBuffer> buf_wd_mult = nil;
  id<MTLBuffer> buf_partial_sq = nil;
  id<MTLBuffer> buf_clip = nil;

  // Immutable dataset buffers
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

  // Row-index buffers
  id<MTLBuffer> buf_train_row_ids = nil;
  size_t cap_train_row_ids = 0;
  id<MTLBuffer> buf_eval_row_ids = nil;
  size_t cap_eval_row_ids = 0;
  id<MTLBuffer> buf_eval_out = nil;
  size_t cap_eval_out = 0;

  // Workspace activation / backward buffers sized for max_B = max(max_batch, max_eval_chunk)
  uint32_t max_ws_B = 1;
  id<MTLBuffer> buf_W1_eff = nil;
  id<MTLBuffer> buf_grad_W1_eff = nil;
  id<MTLBuffer> buf_W_ctx_pack_eval = nil;
  id<MTLBuffer> buf_ple_pref = nil;
  id<MTLBuffer> buf_ple_beff = nil;
  id<MTLBuffer> buf_ple_acc = nil;
  id<MTLBuffer> buf_X_b = nil;
  id<MTLBuffer> buf_dX_tr = nil;
  id<MTLBuffer> buf_X_ple_sig = nil;
  id<MTLBuffer> buf_CS = nil;
  id<MTLBuffer> buf_grad_CS = nil;
  id<MTLBuffer> buf_Ps = nil;
  id<MTLBuffer> buf_per_pre = nil;
  id<MTLBuffer> buf_C_b = nil;
  id<MTLBuffer> buf_Ctx_out = nil;
  id<MTLBuffer> buf_Gamma_b = nil;
  id<MTLBuffer> buf_dCtx_out = nil;
  id<MTLBuffer> buf_A1 = nil;
  id<MTLBuffer> buf_A1_sig = nil;
  id<MTLBuffer> buf_H1 = nil;
  id<MTLBuffer> buf_H1_norm = nil;
  id<MTLBuffer> buf_H1_drop = nil;
  id<MTLBuffer> buf_rms_inv1 = nil;
  id<MTLBuffer> buf_A2 = nil;
  id<MTLBuffer> buf_A2_sig = nil;
  id<MTLBuffer> buf_S2 = nil;
  id<MTLBuffer> buf_H2 = nil;
  id<MTLBuffer> buf_H2_norm = nil;
  id<MTLBuffer> buf_H2_r3_drop = nil;
  id<MTLBuffer> buf_rms_inv2 = nil;
  id<MTLBuffer> buf_A3 = nil;
  id<MTLBuffer> buf_A3_sig = nil;
  id<MTLBuffer> buf_S3 = nil;
  id<MTLBuffer> buf_H2_drop = nil;
  id<MTLBuffer> buf_H3_drop = nil;
  id<MTLBuffer> buf_Eta = nil;
  id<MTLBuffer> buf_dEta = nil;
  id<MTLBuffer> buf_dH3 = nil;
  id<MTLBuffer> buf_dA3 = nil;
  id<MTLBuffer> buf_dH2_norm = nil;
  id<MTLBuffer> buf_dH2 = nil;
  id<MTLBuffer> buf_dA2 = nil;
  id<MTLBuffer> buf_dH1_norm = nil;
  id<MTLBuffer> buf_dA1 = nil;
  id<MTLBuffer> buf_scratch_gyn = nil;

  uint32_t n_cat_slots = 0;
  uint32_t n_norm_groups = 16;
  bool has_weights = false;

  std::vector<CachedMPSGemm> gemm_cache;
  std::vector<CachedMPSMatrix> mat_cache;

  MPSMatrixMultiplication* get_gemm(bool tA, bool tB, uint32_t M, uint32_t N, uint32_t K_dim,
                                    uint32_t batch_size, double alpha) {
    for (const auto& c : gemm_cache) {
      if (c.transA == tA && c.transB == tB && c.M == M && c.N == N &&
          c.K == K_dim && c.batch_size == batch_size && std::abs(c.alpha - alpha) <= 1e-12) {
        return c.op;
      }
    }
    MPSMatrixMultiplication* op = [[MPSMatrixMultiplication alloc]
        initWithDevice:dev
         transposeLeft:tA ? YES : NO
        transposeRight:tB ? YES : NO
            resultRows:M
         resultColumns:N
       interiorColumns:K_dim
                 alpha:alpha
                  beta:0.0];
    if (batch_size > 1) {
      op.batchSize = batch_size;
      op.batchStart = 0;
    }
    gemm_cache.push_back({tA, tB, M, N, K_dim, batch_size, alpha, op});
    return op;
  }

  id<MTLBuffer> new_shared_buf(size_t bytes) {
    size_t alloc = std::max<size_t>(16u, bytes);
    return [dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
  }

  id<MTLBuffer> copy_shared_buf(const void* src, size_t bytes) {
    id<MTLBuffer> b = new_shared_buf(bytes);
    if (b && src && bytes > 0) std::memcpy(b.contents, src, bytes);
    return b;
  }

  Impl(const MetalTrunkSpec& sp, const MetalParamLayout& lay, const MetalDatasetHostView& data)
      : spec(sp), layout(lay) {
    @autoreleasepool {
      MetalSingleton& ms = MetalSingleton::get();
      if (!ms.available || spec.n_rows_total <= 0 || layout.total_params == 0) return;
      dev = ms.device;
      queue = ms.queue;

      size_t p_bytes = layout.total_params * sizeof(float);
      buf_theta = new_shared_buf(p_bytes);
      buf_ema = new_shared_buf(p_bytes);
      buf_m = new_shared_buf(p_bytes);
      buf_v = new_shared_buf(p_bytes);
      buf_grad = new_shared_buf(p_bytes);
      buf_lr_mult = copy_shared_buf(layout.lr_mult_per_param.data(), p_bytes);
      buf_wd_mult = copy_shared_buf(layout.wd_mult_per_param.data(), p_bytes);
      n_norm_groups = 16;
      buf_partial_sq = new_shared_buf(n_norm_groups * sizeof(float));
      buf_clip = new_shared_buf(sizeof(float));
      std::memset(buf_m.contents, 0, p_bytes);
      std::memset(buf_v.contents, 0, p_bytes);

      const size_t N = static_cast<size_t>(spec.n_rows_total);
      if (spec.d_static > 0 && data.X_st_rm) {
        buf_X_st = copy_shared_buf(data.X_st_rm, N * spec.d_static * sizeof(float));
      } else {
        buf_X_st = new_shared_buf(16);
      }
      if (spec.n_ple > 0 && data.ple_m_rm && data.ple_f_rm) {
        buf_ple_m = copy_shared_buf(data.ple_m_rm, N * spec.n_ple * sizeof(uint8_t));
        buf_ple_f = copy_shared_buf(data.ple_f_rm, N * spec.n_ple * sizeof(float));
        buf_ple_mean = copy_shared_buf(data.ple_mean, static_cast<size_t>(spec.n_ple) * spec.ple_bins * sizeof(float));
        buf_ple_mult = copy_shared_buf(data.ple_mult, static_cast<size_t>(spec.n_ple) * spec.ple_bins * sizeof(float));
        buf_ple_pref = new_shared_buf(static_cast<size_t>(spec.n_ple) * (spec.ple_bins + 1) * spec.k_ple_emb * sizeof(float));
        buf_ple_beff = new_shared_buf(static_cast<size_t>(spec.n_ple) * spec.k_ple_emb * sizeof(float));
        buf_ple_acc = new_shared_buf(static_cast<size_t>(spec.n_ple) * spec.k_ple_emb * spec.ple_bins * 3u * sizeof(float));
      } else {
        buf_ple_m = new_shared_buf(16);
        buf_ple_f = new_shared_buf(16);
        buf_ple_mean = new_shared_buf(16);
        buf_ple_mult = new_shared_buf(16);
        buf_ple_pref = new_shared_buf(16);
        buf_ple_beff = new_shared_buf(16);
        buf_ple_acc = new_shared_buf(16);
      }

      if (spec.n_per > 0 && data.X_per_rm) {
        buf_X_per = copy_shared_buf(data.X_per_rm, N * spec.n_per * sizeof(float));
      } else {
        buf_X_per = new_shared_buf(16);
      }

      if (spec.n_cat > 0 && data.cat_b_rm) {
        buf_cat_b = copy_shared_buf(data.cat_b_rm, N * spec.n_cat * sizeof(uint8_t));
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
                             static_cast<uint16_t>(cs.dim), 0,
                             static_cast<uint32_t>(cs.emb_col_offset),
                             static_cast<uint32_t>(cs.grad_offset)});
          }
        }
        n_cat_slots = static_cast<uint32_t>(smeta.size());
        buf_cat_lookup = copy_shared_buf(lu.data(), lu.size() * sizeof(CatDimLookup));
        buf_cat_slots = copy_shared_buf(smeta.data(), smeta.size() * sizeof(CatSlotMeta));
      } else {
        n_cat_slots = 0;
        buf_cat_b = new_shared_buf(16);
        buf_cat_lookup = new_shared_buf(16);
        buf_cat_slots = new_shared_buf(16);
      }

      if (spec.use_film && data.C_ctx_rm) {
        buf_C_ctx = copy_shared_buf(data.C_ctx_rm, N * spec.d_ctx * sizeof(float));
      } else {
        buf_C_ctx = new_shared_buf(16);
      }

      // Convert y_work, base_work (col-major double -> row-major float), and sample_weight
      buf_y_work = new_shared_buf(N * sizeof(float));
      if (buf_y_work && data.y_work) {
        float* dst_y = static_cast<float*>(buf_y_work.contents);
        for (size_t i = 0; i < N; ++i) dst_y[i] = static_cast<float>(data.y_work[i]);
      }
      buf_base_work = new_shared_buf(N * spec.out_dim * sizeof(float));
      if (buf_base_work && data.base_work_cm) {
        float* dst_b = static_cast<float*>(buf_base_work.contents);
        for (size_t i = 0; i < N; ++i) {
          for (int oc = 0; oc < spec.out_dim; ++oc) {
            dst_b[i * spec.out_dim + oc] = static_cast<float>(data.base_work_cm[static_cast<size_t>(oc) * N + i]);
          }
        }
      }
      has_weights = (data.sample_weight != nullptr);
      if (has_weights) {
        buf_sw = new_shared_buf(N * sizeof(float));
        float* dst_sw = static_cast<float*>(buf_sw.contents);
        for (size_t i = 0; i < N; ++i) dst_sw[i] = static_cast<float>(data.sample_weight[i]);
      } else {
        buf_sw = new_shared_buf(16);
      }

      max_ws_B = static_cast<uint32_t>(std::max({1, spec.max_batch, spec.max_eval_chunk}));
      const size_t MB = max_ws_B;
      const size_t KH = static_cast<size_t>(spec.K) * spec.H;
      const size_t MKBH = static_cast<size_t>(spec.K) * MB * spec.H;
      const size_t MKBO = static_cast<size_t>(spec.K) * MB * spec.out_dim;

      buf_W1_eff = new_shared_buf(static_cast<size_t>(spec.d_in) * KH * sizeof(float));
      buf_grad_W1_eff = new_shared_buf(static_cast<size_t>(spec.d_in) * KH * sizeof(float));
      buf_X_b = new_shared_buf(MB * spec.d_in * sizeof(float));
      buf_dX_tr = new_shared_buf(MB * std::max(1, spec.d_train) * sizeof(float));
      buf_X_ple_sig = new_shared_buf(MB * std::max(1, spec.n_ple * spec.k_ple_emb) * sizeof(float));
      buf_CS = new_shared_buf(static_cast<size_t>(std::max(1, spec.n_per)) * MB * 2u * std::max(1, spec.k_freq) * sizeof(float));
      buf_grad_CS = new_shared_buf(static_cast<size_t>(std::max(1, spec.n_per)) * MB * 2u * std::max(1, spec.k_freq) * sizeof(float));
      buf_Ps = new_shared_buf(static_cast<size_t>(std::max(1, spec.n_per)) * MB * std::max(1, spec.d_proj) * sizeof(float));
      buf_per_pre = new_shared_buf(static_cast<size_t>(std::max(1, spec.n_per)) * MB * std::max(1, spec.d_proj) * sizeof(float));

      if (spec.use_film) {
        buf_C_b = new_shared_buf(MB * spec.d_ctx * sizeof(float));
        buf_Ctx_out = new_shared_buf(MB * 2u * spec.H * sizeof(float));
        buf_Gamma_b = new_shared_buf(MB * spec.H * sizeof(float));
        buf_dCtx_out = new_shared_buf(MB * 2u * spec.H * sizeof(float));
      } else {
        buf_C_b = new_shared_buf(16);
        buf_Ctx_out = new_shared_buf(16);
        buf_Gamma_b = new_shared_buf(16);
        buf_dCtx_out = new_shared_buf(16);
      }

      buf_A1 = new_shared_buf(MKBH * sizeof(float));
      buf_A1_sig = new_shared_buf(MKBH * sizeof(float));
      buf_H1 = new_shared_buf(MKBH * sizeof(float));
      buf_H1_norm = new_shared_buf(MKBH * sizeof(float));
      buf_H1_drop = new_shared_buf(MKBH * sizeof(float));
      buf_rms_inv1 = new_shared_buf(static_cast<size_t>(spec.K) * MB * sizeof(float));
      buf_A2 = new_shared_buf(MKBH * sizeof(float));
      buf_A2_sig = new_shared_buf(MKBH * sizeof(float));
      buf_S2 = new_shared_buf(MKBH * sizeof(float));
      buf_H2_drop = new_shared_buf(MKBH * sizeof(float));
      if (spec.n_layers >= 3) {
        buf_H2 = new_shared_buf(MKBH * sizeof(float));
        buf_H2_norm = new_shared_buf(MKBH * sizeof(float));
        buf_H2_r3_drop = new_shared_buf(MKBH * sizeof(float));
        buf_rms_inv2 = new_shared_buf(static_cast<size_t>(spec.K) * MB * sizeof(float));
        buf_A3 = new_shared_buf(MKBH * sizeof(float));
        buf_A3_sig = new_shared_buf(MKBH * sizeof(float));
        buf_S3 = new_shared_buf(MKBH * sizeof(float));
        buf_H3_drop = new_shared_buf(MKBH * sizeof(float));
        buf_dH3 = new_shared_buf(MKBH * sizeof(float));
        buf_dA3 = new_shared_buf(MKBH * sizeof(float));
        buf_dH2_norm = new_shared_buf(MKBH * sizeof(float));
      } else {
        buf_H2 = new_shared_buf(16);
        buf_H2_norm = new_shared_buf(16);
        buf_H2_r3_drop = new_shared_buf(16);
        buf_rms_inv2 = new_shared_buf(16);
        buf_A3 = new_shared_buf(16);
        buf_A3_sig = new_shared_buf(16);
        buf_S3 = new_shared_buf(16);
        buf_H3_drop = new_shared_buf(16);
        buf_dH3 = new_shared_buf(16);
        buf_dA3 = new_shared_buf(16);
        buf_dH2_norm = new_shared_buf(16);
      }
      buf_Eta = new_shared_buf(MKBO * sizeof(float));
      buf_dEta = new_shared_buf(MKBO * sizeof(float));
      buf_dH2 = new_shared_buf(MKBH * sizeof(float));
      buf_dA2 = new_shared_buf(MKBH * sizeof(float));
      buf_dH1_norm = new_shared_buf(MKBH * sizeof(float));
      buf_dA1 = new_shared_buf(MKBH * sizeof(float));
      buf_scratch_gyn = new_shared_buf(MKBH * sizeof(float));

      cap_train_row_ids = N;
      buf_train_row_ids = new_shared_buf(N * sizeof(int));
      cap_eval_row_ids = N;
      buf_eval_row_ids = new_shared_buf(N * sizeof(int));
      cap_eval_out = N * spec.out_dim;
      buf_eval_out = new_shared_buf(cap_eval_out * sizeof(float));

      valid = buf_theta && buf_ema && buf_m && buf_v && buf_grad && buf_A1 && buf_dA1 &&
              buf_Eta && buf_dEta && buf_scratch_gyn &&
              (spec.n_layers < 3 || (buf_A3 && buf_dH3 && buf_dA3 && buf_H2_r3_drop));
    }
  }

  MetalBatchArgs make_base_args() const {
    MetalBatchArgs a{};
    a.K = static_cast<uint32_t>(spec.K);
    a.H = static_cast<uint32_t>(spec.H);
    a.d_static = static_cast<uint32_t>(spec.d_static);
    a.d_train = static_cast<uint32_t>(spec.d_train);
    a.d_in = static_cast<uint32_t>(spec.d_in);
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
    a.use_weights = has_weights ? 1u : 0u;
    a.total_params = static_cast<uint32_t>(layout.total_params);
    a.n_cat_slots = n_cat_slots;
    a.n_norm_groups = n_norm_groups;
    a.n_layers = static_cast<uint32_t>(std::max(2, spec.n_layers));

    a.off_W1 = static_cast<uint32_t>(layout.off_W1);
    a.off_R_in = static_cast<uint32_t>(layout.off_R_in);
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

  static inline void dispatch_tgs(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                  size_t n_tgs, NSUInteger tg_threads) {
    if (n_tgs == 0) return;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
  }

  MPSMatrix* wrap_mat(id<MTLBuffer> buf, size_t elem_offset, uint32_t rows, uint32_t cols) {
    const void* bp = (__bridge const void*)buf;
    for (const auto& c : mat_cache) {
      if (c.n_mats == 0u && c.buf_ptr == bp && c.elem_offset == elem_offset && c.rows == rows && c.cols == cols) {
        return c.mat;
      }
    }
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                   columns:cols
                                                                  rowBytes:cols * sizeof(float)
                                                                  dataType:MPSDataTypeFloat32];
    MPSMatrix* m = [[MPSMatrix alloc] initWithBuffer:buf offset:elem_offset * sizeof(float) descriptor:d];
    mat_cache.push_back({bp, elem_offset, rows, cols, 0u, m});
    return m;
  }

  MPSMatrix* wrap_batched(id<MTLBuffer> buf, size_t elem_offset, uint32_t rows, uint32_t cols, uint32_t n_mats) {
    const void* bp = (__bridge const void*)buf;
    for (const auto& c : mat_cache) {
      if (c.n_mats == n_mats && c.buf_ptr == bp && c.elem_offset == elem_offset && c.rows == rows && c.cols == cols) {
        return c.mat;
      }
    }
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                   columns:cols
                                                                  matrices:n_mats
                                                                  rowBytes:cols * sizeof(float)
                                                               matrixBytes:static_cast<size_t>(rows) * cols * sizeof(float)
                                                                  dataType:MPSDataTypeFloat32];
    MPSMatrix* m = [[MPSMatrix alloc] initWithBuffer:buf offset:elem_offset * sizeof(float) descriptor:d];
    mat_cache.push_back({bp, elem_offset, rows, cols, n_mats, m});
    return m;
  }

  void encode_forward_inputs_and_trunk(id<MTLCommandBuffer> cb, const MetalBatchArgs& args,
                                       id<MTLBuffer> buf_params, id<MTLBuffer> buf_rids,
                                       bool build_precomp) {
    MetalSingleton& ms = MetalSingleton::get();
    const uint32_t B = args.B;
    const uint32_t KH = args.K * args.H;
    const uint32_t KB = args.K * B;

    {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      if (build_precomp) {
        [enc setBuffer:buf_params offset:0 atIndex:1];
        [enc setBuffer:buf_W1_eff offset:0 atIndex:2];
        dispatch_1d(enc, ms.p_build_w1_eff, static_cast<size_t>(args.d_in) * KH);

        if (args.n_ple > 0u) {
          [enc setBuffer:buf_params offset:0 atIndex:1];
          [enc setBuffer:buf_ple_mean offset:0 atIndex:2];
          [enc setBuffer:buf_ple_mult offset:0 atIndex:3];
          [enc setBuffer:buf_ple_pref offset:0 atIndex:4];
          [enc setBuffer:buf_ple_beff offset:0 atIndex:5];
          dispatch_1d(enc, ms.p_build_ple_prefix, static_cast<size_t>(args.n_ple) * 3u);
        }
      }

      if (args.d_static > 0u) {
        [enc setBuffer:buf_rids offset:0 atIndex:1];
        [enc setBuffer:buf_X_st offset:0 atIndex:2];
        [enc setBuffer:buf_X_b offset:0 atIndex:3];
        dispatch_1d(enc, ms.p_gather_static, static_cast<size_t>(B) * args.d_static);
      }
      if (args.use_film > 0u) {
        [enc setBuffer:buf_rids offset:0 atIndex:1];
        [enc setBuffer:buf_C_ctx offset:0 atIndex:2];
        [enc setBuffer:buf_C_b offset:0 atIndex:3];
        dispatch_1d(enc, ms.p_gather_ctx, static_cast<size_t>(B) * args.d_ctx);
      }
      if (args.n_ple > 0u) {
        [enc setBuffer:buf_rids offset:0 atIndex:1];
        [enc setBuffer:buf_ple_m offset:0 atIndex:2];
        [enc setBuffer:buf_ple_f offset:0 atIndex:3];
        [enc setBuffer:buf_ple_mult offset:0 atIndex:4];
        [enc setBuffer:buf_params offset:0 atIndex:5];
        [enc setBuffer:buf_ple_pref offset:0 atIndex:6];
        [enc setBuffer:buf_ple_beff offset:0 atIndex:7];
        [enc setBuffer:buf_X_ple_sig offset:0 atIndex:8];
        [enc setBuffer:buf_X_b offset:0 atIndex:9];
        dispatch_1d(enc, ms.p_ple_fwd, static_cast<size_t>(B) * args.n_ple * 3u);
      }
      if (args.n_per > 0u) {
        [enc setBuffer:buf_rids offset:0 atIndex:1];
        [enc setBuffer:buf_X_per offset:0 atIndex:2];
        [enc setBuffer:buf_params offset:0 atIndex:3];
        [enc setBuffer:buf_CS offset:0 atIndex:4];
        [enc setBuffer:buf_Ps offset:0 atIndex:5];
        [enc setBuffer:buf_X_b offset:0 atIndex:6];
        dispatch_1d(enc, ms.p_periodic_fwd, static_cast<size_t>(B) * args.n_per);
      }
      if (args.n_cat > 0u) {
        uint32_t d_cat_emb = args.d_train - (args.n_ple * 3u + args.n_per * args.d_proj);
        if (d_cat_emb > 0u) {
          [enc setBuffer:buf_rids offset:0 atIndex:1];
          [enc setBuffer:buf_cat_b offset:0 atIndex:2];
          [enc setBuffer:buf_cat_lookup offset:0 atIndex:3];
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

    {
      MPSMatrix* mX = wrap_mat(buf_X_b, 0, B, args.d_in);
      MPSMatrix* mW1e = wrap_mat(buf_W1_eff, 0, args.d_in, KH);
      MPSMatrix* mA1 = wrap_mat(buf_A1, 0, B, KH);
      MPSMatrixMultiplication* op = get_gemm(false, false, B, KH, args.d_in, 1, args.w1_scale);
      [op encodeToCommandBuffer:cb leftMatrix:mX rightMatrix:mW1e resultMatrix:mA1];
    }

    {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      [enc setBuffer:buf_rids offset:0 atIndex:1];
      [enc setBuffer:buf_params offset:0 atIndex:2];
      [enc setBuffer:buf_A1 offset:0 atIndex:3];
      [enc setBuffer:buf_A1_sig offset:0 atIndex:4];
      [enc setBuffer:buf_H1 offset:0 atIndex:5];
      [enc setBuffer:buf_H1_norm offset:0 atIndex:6];
      [enc setBuffer:buf_H1_drop offset:0 atIndex:7];
      [enc setBuffer:buf_rms_inv1 offset:0 atIndex:8];
      NSUInteger tg_sz = (args.H <= 64u) ? 64u : ((args.H <= 128u) ? 128u : 256u);
      tg_sz = std::min<NSUInteger>(tg_sz, ms.p_silu1_fwd.maxTotalThreadsPerThreadgroup);
      dispatch_tgs(enc, ms.p_silu1_fwd, KB, tg_sz);
      [enc endEncoding];
    }

    {
      MPSMatrix* mH1d = wrap_mat(buf_H1_drop, 0, KB, args.H);
      MPSMatrix* mW2 = wrap_mat(buf_params, args.off_W2, args.H, args.H);
      MPSMatrix* mA2 = wrap_mat(buf_A2, 0, KB, args.H);
      MPSMatrixMultiplication* op = get_gemm(false, false, KB, args.H, args.H, 1, args.w2_scale);
      [op encodeToCommandBuffer:cb leftMatrix:mH1d rightMatrix:mW2 resultMatrix:mA2];
    }

    if (args.n_layers >= 3u) {
      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_rids offset:0 atIndex:1];
        [enc setBuffer:buf_params offset:0 atIndex:2];
        [enc setBuffer:buf_H1 offset:0 atIndex:3];
        [enc setBuffer:buf_A2 offset:0 atIndex:4];
        [enc setBuffer:buf_A2_sig offset:0 atIndex:5];
        [enc setBuffer:buf_S2 offset:0 atIndex:6];
        [enc setBuffer:buf_H2 offset:0 atIndex:7];
        [enc setBuffer:buf_H2_norm offset:0 atIndex:8];
        [enc setBuffer:buf_H2_r3_drop offset:0 atIndex:9];
        [enc setBuffer:buf_rms_inv2 offset:0 atIndex:10];
        NSUInteger tg_sz = (args.H <= 64u) ? 64u : ((args.H <= 128u) ? 128u : 256u);
        tg_sz = std::min<NSUInteger>(tg_sz, ms.p_silu2_rms_fwd.maxTotalThreadsPerThreadgroup);
        dispatch_tgs(enc, ms.p_silu2_rms_fwd, KB, tg_sz);
        [enc endEncoding];
      }

      {
        MPSMatrix* mH2r = wrap_mat(buf_H2_r3_drop, 0, KB, args.H);
        MPSMatrix* mW3 = wrap_mat(buf_params, args.off_W3, args.H, args.H);
        MPSMatrix* mA3 = wrap_mat(buf_A3, 0, KB, args.H);
        MPSMatrixMultiplication* op = get_gemm(false, false, KB, args.H, args.H, 1, args.w2_scale);
        [op encodeToCommandBuffer:cb leftMatrix:mH2r rightMatrix:mW3 resultMatrix:mA3];
      }

      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_rids offset:0 atIndex:1];
        [enc setBuffer:buf_params offset:0 atIndex:2];
        [enc setBuffer:buf_Gamma_b offset:0 atIndex:3];
        [enc setBuffer:buf_Ctx_out offset:0 atIndex:4];
        [enc setBuffer:buf_H2 offset:0 atIndex:5];
        [enc setBuffer:buf_A3 offset:0 atIndex:6];
        [enc setBuffer:buf_A3_sig offset:0 atIndex:7];
        [enc setBuffer:buf_S3 offset:0 atIndex:8];
        [enc setBuffer:buf_H3_drop offset:0 atIndex:9];
        dispatch_1d(enc, ms.p_silu2_fwd, static_cast<size_t>(KB) * args.H);
        [enc endEncoding];
      }

      {
        MPSMatrix* mH3d = wrap_batched(buf_H3_drop, 0, B, args.H, args.K);
        MPSMatrix* mWout = wrap_batched(buf_params, args.off_W_out, args.H, args.out_dim, args.K);
        MPSMatrix* mEta = wrap_batched(buf_Eta, 0, B, args.out_dim, args.K);
        MPSMatrixMultiplication* op = get_gemm(false, false, B, args.out_dim, args.H, args.K, args.inv_sqrt_H);
        [op encodeToCommandBuffer:cb leftMatrix:mH3d rightMatrix:mWout resultMatrix:mEta];
      }
    } else {
      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_rids offset:0 atIndex:1];
        [enc setBuffer:buf_params offset:0 atIndex:2];
        [enc setBuffer:buf_Gamma_b offset:0 atIndex:3];
        [enc setBuffer:buf_Ctx_out offset:0 atIndex:4];
        [enc setBuffer:buf_H1 offset:0 atIndex:5];
        [enc setBuffer:buf_A2 offset:0 atIndex:6];
        [enc setBuffer:buf_A2_sig offset:0 atIndex:7];
        [enc setBuffer:buf_S2 offset:0 atIndex:8];
        [enc setBuffer:buf_H2_drop offset:0 atIndex:9];
        dispatch_1d(enc, ms.p_silu2_fwd, static_cast<size_t>(KB) * args.H);
        [enc endEncoding];
      }

      {
        MPSMatrix* mH2d = wrap_batched(buf_H2_drop, 0, B, args.H, args.K);
        MPSMatrix* mWout = wrap_batched(buf_params, args.off_W_out, args.H, args.out_dim, args.K);
        MPSMatrix* mEta = wrap_batched(buf_Eta, 0, B, args.out_dim, args.K);
        MPSMatrixMultiplication* op = get_gemm(false, false, B, args.out_dim, args.H, args.K, args.inv_sqrt_H);
        [op encodeToCommandBuffer:cb leftMatrix:mH2d rightMatrix:mWout resultMatrix:mEta];
      }
    }
  }

  void encode_train_batch(id<MTLCommandBuffer> cb, const MetalBatchArgs& args) {
    MetalSingleton& ms = MetalSingleton::get();
    const uint32_t B = args.B;
    const uint32_t KH = args.K * args.H;
    const uint32_t KB = args.K * B;

    encode_forward_inputs_and_trunk(cb, args, buf_theta, buf_train_row_ids, true);

    // Output loss + dEta
    {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
      [enc setBuffer:buf_y_work offset:0 atIndex:2];
      [enc setBuffer:buf_base_work offset:0 atIndex:3];
      [enc setBuffer:buf_sw offset:0 atIndex:4];
      [enc setBuffer:buf_theta offset:0 atIndex:5];
      [enc setBuffer:buf_Eta offset:0 atIndex:6];
      [enc setBuffer:buf_dEta offset:0 atIndex:7];
      dispatch_1d(enc, ms.p_head_loss_bwd, KB);
      [enc endEncoding];
    }

    // Head backward: grad_W_out, dH_last, grad_b_out
    if (args.n_layers >= 3u) {
      {
        MPSMatrix* mH3d = wrap_batched(buf_H3_drop, 0, B, args.H, args.K);
        MPSMatrix* mDEta = wrap_batched(buf_dEta, 0, B, args.out_dim, args.K);
        MPSMatrix* mGWout = wrap_batched(buf_grad, args.off_W_out, args.H, args.out_dim, args.K);
        MPSMatrixMultiplication* op_gw = get_gemm(true, false, args.H, args.out_dim, B, args.K, args.inv_sqrt_H);
        [op_gw encodeToCommandBuffer:cb leftMatrix:mH3d rightMatrix:mDEta resultMatrix:mGWout];

        MPSMatrix* mWout = wrap_batched(buf_theta, args.off_W_out, args.H, args.out_dim, args.K);
        MPSMatrix* mDH3 = wrap_batched(buf_dH3, 0, B, args.H, args.K);
        MPSMatrixMultiplication* op_dh = get_gemm(false, true, B, args.H, args.out_dim, args.K, args.inv_sqrt_H);
        [op_dh encodeToCommandBuffer:cb leftMatrix:mDEta rightMatrix:mWout resultMatrix:mDH3];
      }

      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_dEta offset:0 atIndex:1];
        [enc setBuffer:buf_grad offset:0 atIndex:2];
        dispatch_tgs(enc, ms.p_head_bwd_b_out, static_cast<size_t>(args.K) * args.out_dim, 32u);

        [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
        [enc setBuffer:buf_Gamma_b offset:0 atIndex:2];
        [enc setBuffer:buf_S3 offset:0 atIndex:3];
        [enc setBuffer:buf_A3_sig offset:0 atIndex:4];
        [enc setBuffer:buf_dH3 offset:0 atIndex:5];
        [enc setBuffer:buf_dA3 offset:0 atIndex:6];
        [enc setBuffer:buf_dCtx_out offset:0 atIndex:7];
        dispatch_1d(enc, ms.p_silu2_bwd, static_cast<size_t>(B) * args.H);

        [enc setBuffer:buf_dA3 offset:0 atIndex:1];
        [enc setBuffer:buf_grad offset:0 atIndex:2];
        dispatch_tgs(enc, ms.p_reduce_b2, KH, 32u);
        [enc endEncoding];
      }

      // Layer 3 backward: grad_W3, dH2_norm
      {
        MPSMatrix* mH2r = wrap_mat(buf_H2_r3_drop, 0, KB, args.H);
        MPSMatrix* mDA3 = wrap_mat(buf_dA3, 0, KB, args.H);
        MPSMatrix* mGW3 = wrap_mat(buf_grad, args.off_W3, args.H, args.H);
        MPSMatrixMultiplication* op_gw3 = get_gemm(true, false, args.H, args.H, KB, 1, args.w2_scale);
        [op_gw3 encodeToCommandBuffer:cb leftMatrix:mH2r rightMatrix:mDA3 resultMatrix:mGW3];

        MPSMatrix* mW3 = wrap_mat(buf_theta, args.off_W3, args.H, args.H);
        MPSMatrix* mDH2n = wrap_mat(buf_dH2_norm, 0, KB, args.H);
        MPSMatrixMultiplication* op_dh2 = get_gemm(false, true, KB, args.H, args.H, 1, args.w2_scale);
        [op_dh2 encodeToCommandBuffer:cb leftMatrix:mDA3 rightMatrix:mW3 resultMatrix:mDH2n];
      }

      // RMSNorm2 + R3 + SiLU2 backward -> dA2, dH2; reduce grad_R3, grad_B2
      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
        [enc setBuffer:buf_theta offset:0 atIndex:2];
        [enc setBuffer:buf_dH2_norm offset:0 atIndex:3];
        [enc setBuffer:buf_H2_norm offset:0 atIndex:4];
        [enc setBuffer:buf_dH3 offset:0 atIndex:5];
        [enc setBuffer:buf_A2_sig offset:0 atIndex:6];
        [enc setBuffer:buf_S2 offset:0 atIndex:7];
        [enc setBuffer:buf_rms_inv2 offset:0 atIndex:8];
        [enc setBuffer:buf_scratch_gyn offset:0 atIndex:9];
        [enc setBuffer:buf_dA2 offset:0 atIndex:10];
        [enc setBuffer:buf_dH2 offset:0 atIndex:11];
        NSUInteger tg_sz = (args.H <= 64u) ? 64u : ((args.H <= 128u) ? 128u : 256u);
        tg_sz = std::min<NSUInteger>(tg_sz, ms.p_rmsnorm_r3_bwd.maxTotalThreadsPerThreadgroup);
        dispatch_tgs(enc, ms.p_rmsnorm_r3_bwd, KB, tg_sz);

        [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
        [enc setBuffer:buf_dH2_norm offset:0 atIndex:2];
        [enc setBuffer:buf_H2_norm offset:0 atIndex:3];
        [enc setBuffer:buf_dA2 offset:0 atIndex:4];
        [enc setBuffer:buf_grad offset:0 atIndex:5];
        dispatch_tgs(enc, ms.p_reduce_r3_b2, KH, 32u);
        [enc endEncoding];
      }
    } else {
      {
        MPSMatrix* mH2d = wrap_batched(buf_H2_drop, 0, B, args.H, args.K);
        MPSMatrix* mDEta = wrap_batched(buf_dEta, 0, B, args.out_dim, args.K);
        MPSMatrix* mGWout = wrap_batched(buf_grad, args.off_W_out, args.H, args.out_dim, args.K);
        MPSMatrixMultiplication* op_gw = get_gemm(true, false, args.H, args.out_dim, B, args.K, args.inv_sqrt_H);
        [op_gw encodeToCommandBuffer:cb leftMatrix:mH2d rightMatrix:mDEta resultMatrix:mGWout];

        MPSMatrix* mWout = wrap_batched(buf_theta, args.off_W_out, args.H, args.out_dim, args.K);
        MPSMatrix* mDH2 = wrap_batched(buf_dH2, 0, B, args.H, args.K);
        MPSMatrixMultiplication* op_dh = get_gemm(false, true, B, args.H, args.out_dim, args.K, args.inv_sqrt_H);
        [op_dh encodeToCommandBuffer:cb leftMatrix:mDEta rightMatrix:mWout resultMatrix:mDH2];
      }

      {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:buf_dEta offset:0 atIndex:1];
        [enc setBuffer:buf_grad offset:0 atIndex:2];
        dispatch_tgs(enc, ms.p_head_bwd_b_out, static_cast<size_t>(args.K) * args.out_dim, 32u);

        [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
        [enc setBuffer:buf_Gamma_b offset:0 atIndex:2];
        [enc setBuffer:buf_S2 offset:0 atIndex:3];
        [enc setBuffer:buf_A2_sig offset:0 atIndex:4];
        [enc setBuffer:buf_dH2 offset:0 atIndex:5];
        [enc setBuffer:buf_dA2 offset:0 atIndex:6];
        [enc setBuffer:buf_dCtx_out offset:0 atIndex:7];
        dispatch_1d(enc, ms.p_silu2_bwd, static_cast<size_t>(B) * args.H);

        [enc setBuffer:buf_dA2 offset:0 atIndex:1];
        [enc setBuffer:buf_grad offset:0 atIndex:2];
        dispatch_tgs(enc, ms.p_reduce_b2, KH, 32u);
        [enc endEncoding];
      }
    }

    // Layer 2 backward: grad_W2, dH1_norm
    {
      MPSMatrix* mH1d = wrap_mat(buf_H1_drop, 0, KB, args.H);
      MPSMatrix* mDA2 = wrap_mat(buf_dA2, 0, KB, args.H);
      MPSMatrix* mGW2 = wrap_mat(buf_grad, args.off_W2, args.H, args.H);
      MPSMatrixMultiplication* op_gw2 = get_gemm(true, false, args.H, args.H, KB, 1, args.w2_scale);
      [op_gw2 encodeToCommandBuffer:cb leftMatrix:mH1d rightMatrix:mDA2 resultMatrix:mGW2];

      MPSMatrix* mW2 = wrap_mat(buf_theta, args.off_W2, args.H, args.H);
      MPSMatrix* mDH1n = wrap_mat(buf_dH1_norm, 0, KB, args.H);
      MPSMatrixMultiplication* op_dh1 = get_gemm(false, true, KB, args.H, args.H, 1, args.w2_scale);
      [op_dh1 encodeToCommandBuffer:cb leftMatrix:mDA2 rightMatrix:mW2 resultMatrix:mDH1n];
    }

    // RMSNorm + R2 + SiLU1 backward & reduce grad_R2, grad_B1
    {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
      [enc setBuffer:buf_theta offset:0 atIndex:2];
      [enc setBuffer:buf_dH1_norm offset:0 atIndex:3];
      [enc setBuffer:buf_H1_norm offset:0 atIndex:4];
      [enc setBuffer:buf_dH2 offset:0 atIndex:5];
      [enc setBuffer:buf_A1_sig offset:0 atIndex:6];
      [enc setBuffer:buf_H1 offset:0 atIndex:7];
      [enc setBuffer:buf_rms_inv1 offset:0 atIndex:8];
      [enc setBuffer:buf_scratch_gyn offset:0 atIndex:9];
      [enc setBuffer:buf_dA1 offset:0 atIndex:10];
      NSUInteger tg_sz = (args.H <= 64u) ? 64u : ((args.H <= 128u) ? 128u : 256u);
      tg_sz = std::min<NSUInteger>(tg_sz, ms.p_rmsnorm_bwd.maxTotalThreadsPerThreadgroup);
      dispatch_tgs(enc, ms.p_rmsnorm_bwd, KB, tg_sz);

      [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
      [enc setBuffer:buf_dH1_norm offset:0 atIndex:2];
      [enc setBuffer:buf_H1_norm offset:0 atIndex:3];
      [enc setBuffer:buf_dA1 offset:0 atIndex:4];
      [enc setBuffer:buf_grad offset:0 atIndex:5];
      dispatch_tgs(enc, ms.p_reduce_r2_b1, KH, 32u);
      [enc endEncoding];
    }

    if (args.use_film > 0u) {
      MPSMatrix* mCb = wrap_mat(buf_C_b, 0, B, args.d_ctx);
      MPSMatrix* mDC = wrap_mat(buf_dCtx_out, 0, B, 2u * args.H);
      MPSMatrix* mGWc = wrap_mat(buf_grad, args.off_W_ctx_pack, args.d_ctx, 2u * args.H);
      MPSMatrixMultiplication* op = get_gemm(true, false, args.d_ctx, 2u * args.H, B, 1, args.inv_sqrt_dctx);
      [op encodeToCommandBuffer:cb leftMatrix:mCb rightMatrix:mDC resultMatrix:mGWc];
    }

    // Layer 1 backward: grad_W1_eff & dX_tr
    {
      MPSMatrix* mXb = wrap_mat(buf_X_b, 0, B, args.d_in);
      MPSMatrix* mDA1 = wrap_mat(buf_dA1, 0, B, KH);
      MPSMatrix* mGWe = wrap_mat(buf_grad_W1_eff, 0, args.d_in, KH);
      MPSMatrixMultiplication* op_gw1 = get_gemm(true, false, args.d_in, KH, B, 1, args.w1_scale);
      [op_gw1 encodeToCommandBuffer:cb leftMatrix:mXb rightMatrix:mDA1 resultMatrix:mGWe];

      if (args.d_train > 0u) {
        MPSMatrix* mWeTr = wrap_mat(buf_W1_eff, static_cast<size_t>(args.d_static) * KH, args.d_train, KH);
        MPSMatrix* mDXtr = wrap_mat(buf_dX_tr, 0, B, args.d_train);
        MPSMatrixMultiplication* op_dx = get_gemm(false, true, B, args.d_train, KH, 1, args.w1_scale);
        [op_dx encodeToCommandBuffer:cb leftMatrix:mDA1 rightMatrix:mWeTr resultMatrix:mDXtr];
      }
    }

    {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      [enc setBuffer:buf_theta offset:0 atIndex:1];
      [enc setBuffer:buf_grad_W1_eff offset:0 atIndex:2];
      [enc setBuffer:buf_grad offset:0 atIndex:3];
      dispatch_1d(enc, ms.p_reduce_w1, static_cast<size_t>(args.d_in) * args.H);
      dispatch_tgs(enc, ms.p_reduce_rin, static_cast<size_t>(args.d_in) * args.K, 32u);

      if (args.d_train > 0u) {
        if (args.in_thresh_u24 > 0u) {
          [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
          [enc setBuffer:buf_dX_tr offset:0 atIndex:2];
          dispatch_1d(enc, ms.p_input_drop_bwd, static_cast<size_t>(B) * args.d_train);
        }
        if (args.n_ple > 0u) {
          [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
          [enc setBuffer:buf_X_b offset:0 atIndex:2];
          [enc setBuffer:buf_X_ple_sig offset:0 atIndex:3];
          [enc setBuffer:buf_dX_tr offset:0 atIndex:4];
          dispatch_1d(enc, ms.p_ple_bwd_dz, static_cast<size_t>(B) * args.n_ple * 3u);

          [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
          [enc setBuffer:buf_ple_m offset:0 atIndex:2];
          [enc setBuffer:buf_ple_f offset:0 atIndex:3];
          [enc setBuffer:buf_dX_tr offset:0 atIndex:4];
          [enc setBuffer:buf_ple_acc offset:0 atIndex:5];
          dispatch_tgs(enc, ms.p_ple_bwd_bins, static_cast<size_t>(args.n_ple) * 3u * args.ple_bins, 32u);

          [enc setBuffer:buf_ple_mean offset:0 atIndex:1];
          [enc setBuffer:buf_ple_mult offset:0 atIndex:2];
          [enc setBuffer:buf_ple_acc offset:0 atIndex:3];
          [enc setBuffer:buf_grad offset:0 atIndex:4];
          dispatch_1d(enc, ms.p_ple_bwd_suffix, static_cast<size_t>(args.n_ple) * 3u);
        }
        if (args.n_per > 0u) {
          [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
          [enc setBuffer:buf_X_b offset:0 atIndex:2];
          [enc setBuffer:buf_Ps offset:0 atIndex:3];
          [enc setBuffer:buf_dX_tr offset:0 atIndex:4];
          [enc setBuffer:buf_per_pre offset:0 atIndex:5];
          dispatch_1d(enc, ms.p_per_bwd_dpre, static_cast<size_t>(B) * args.n_per);
        }
        if (args.n_cat > 0u && args.n_cat_slots > 0u) {
          [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
          [enc setBuffer:buf_cat_b offset:0 atIndex:2];
          [enc setBuffer:buf_cat_slots offset:0 atIndex:3];
          [enc setBuffer:buf_dX_tr offset:0 atIndex:4];
          [enc setBuffer:buf_grad offset:0 atIndex:5];
          dispatch_tgs(enc, ms.p_cat_bwd, args.n_cat_slots, 32u);
        }
      }
      [enc endEncoding];
    }

    if (args.d_train > 0u && args.n_per > 0u) {
      uint32_t two_kf = 2u * args.k_freq;
      MPSMatrix* mCS = wrap_batched(buf_CS, 0, B, two_kf, args.n_per);
      MPSMatrix* mPre = wrap_batched(buf_per_pre, 0, B, args.d_proj, args.n_per);
      MPSMatrix* mGpW = wrap_batched(buf_grad, args.off_per_W, two_kf, args.d_proj, args.n_per);
      MPSMatrixMultiplication* op_gw = get_gemm(true, false, two_kf, args.d_proj, B, args.n_per, 1.0);
      [op_gw encodeToCommandBuffer:cb leftMatrix:mCS rightMatrix:mPre resultMatrix:mGpW];

      MPSMatrix* mPW = wrap_batched(buf_theta, args.off_per_W, two_kf, args.d_proj, args.n_per);
      MPSMatrix* mGCS = wrap_batched(buf_grad_CS, 0, B, two_kf, args.n_per);
      MPSMatrixMultiplication* op_gcs = get_gemm(false, true, B, two_kf, args.d_proj, args.n_per, 1.0);
      [op_gcs encodeToCommandBuffer:cb leftMatrix:mPre rightMatrix:mPW resultMatrix:mGCS];

      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      [enc setBuffer:buf_train_row_ids offset:0 atIndex:1];
      [enc setBuffer:buf_X_per offset:0 atIndex:2];
      [enc setBuffer:buf_per_pre offset:0 atIndex:3];
      [enc setBuffer:buf_CS offset:0 atIndex:4];
      [enc setBuffer:buf_grad_CS offset:0 atIndex:5];
      [enc setBuffer:buf_grad offset:0 atIndex:6];
      dispatch_tgs(enc, ms.p_per_bwd_bias_om, static_cast<size_t>(args.n_per) * (args.d_proj + args.k_freq), 32u);
      [enc endEncoding];
    }

    // Global gradient norm + clip + AdamW + EMA update
    {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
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
};

MetalTrunkRunner::MetalTrunkRunner(const MetalTrunkSpec& spec,
                                   const MetalParamLayout& layout,
                                   const MetalDatasetHostView& data)
    : impl_(new Impl(spec, layout, data)) {}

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
  std::memcpy(impl_->buf_ema.contents, flat_theta, bytes);
}

void MetalTrunkRunner::set_theta(const float* flat_theta) {
  if (!is_valid() || !flat_theta) return;
  size_t bytes = impl_->layout.total_params * sizeof(float);
  std::memcpy(impl_->buf_theta.contents, flat_theta, bytes);
}

void MetalTrunkRunner::get_theta(float* flat_theta) const {
  if (!is_valid() || !flat_theta) return;
  size_t bytes = impl_->layout.total_params * sizeof(float);
  std::memcpy(flat_theta, impl_->buf_theta.contents, bytes);
}

void MetalTrunkRunner::get_ema(float* flat_ema) const {
  if (!is_valid() || !flat_ema) return;
  size_t bytes = impl_->layout.total_params * sizeof(float);
  std::memcpy(flat_ema, impl_->buf_ema.contents, bytes);
}

void MetalTrunkRunner::reset_first_moments() {
  if (!is_valid()) return;
  size_t bytes = impl_->layout.total_params * sizeof(float);
  std::memset(impl_->buf_m.contents, 0, bytes);
}

void MetalTrunkRunner::run_epoch(const int* perm_rows, int n_tr,
                                 const std::vector<MetalEpochBatchSchedule>& batches,
                                 double eff_wd, double huber_delta,
                                 uint32_t in_thresh_u24, float inv_keep_in,
                                 uint32_t hid_thresh_u24, float inv_keep_hid,
                                 double beta1, double beta2, double eps) {
  if (!is_valid() || !perm_rows || n_tr <= 0 || batches.empty()) return;
  std::lock_guard<std::mutex> lk(impl_->run_mu);
  @autoreleasepool {
    if (static_cast<size_t>(n_tr) > impl_->cap_train_row_ids) {
      impl_->cap_train_row_ids = static_cast<size_t>(n_tr);
      impl_->buf_train_row_ids = impl_->new_shared_buf(impl_->cap_train_row_ids * sizeof(int));
    }
    std::memcpy(impl_->buf_train_row_ids.contents, perm_rows, static_cast<size_t>(n_tr) * sizeof(int));

    MetalBatchArgs base = impl_->make_base_args();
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
  if (!is_valid() || n_eval <= 0 || !out_delta_cm) return;
  std::lock_guard<std::mutex> lk(impl_->run_mu);
  @autoreleasepool {
    if (static_cast<size_t>(n_eval) > impl_->cap_eval_row_ids) {
      impl_->cap_eval_row_ids = static_cast<size_t>(n_eval);
      impl_->buf_eval_row_ids = impl_->new_shared_buf(impl_->cap_eval_row_ids * sizeof(int));
    }
    int* dst_rids = static_cast<int*>(impl_->buf_eval_row_ids.contents);
    if (rows) {
      std::memcpy(dst_rids, rows, static_cast<size_t>(n_eval) * sizeof(int));
    } else {
      for (int i = 0; i < n_eval; ++i) dst_rids[i] = i;
    }

    size_t need_out = static_cast<size_t>(n_eval) * static_cast<size_t>(impl_->spec.out_dim);
    if (need_out > impl_->cap_eval_out) {
      impl_->cap_eval_out = need_out;
      impl_->buf_eval_out = impl_->new_shared_buf(need_out * sizeof(float));
    }

    MetalBatchArgs base = impl_->make_base_args();
    base.in_thresh_u24 = 0u;
    base.inv_keep_in = 1.0f;
    base.hid_thresh_u24 = 0u;
    base.inv_keep_hid = 1.0f;

    id<MTLBuffer> buf_params = use_ema ? impl_->buf_ema : impl_->buf_theta;
    MetalSingleton& ms = MetalSingleton::get();
    const uint32_t chunk = std::max<uint32_t>(1u, impl_->max_ws_B);

    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    for (uint32_t st = 0; st < static_cast<uint32_t>(n_eval); st += chunk) {
      uint32_t B = std::min<uint32_t>(chunk, static_cast<uint32_t>(n_eval) - st);
      MetalBatchArgs args = base;
      args.st = st;
      args.B = B;
      args.inv_b = 1.0f / static_cast<float>(B);

      impl_->encode_forward_inputs_and_trunk(cb, args, buf_params, impl_->buf_eval_row_ids, (st == 0u));

      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      [enc setBuffer:buf_params offset:0 atIndex:1];
      [enc setBuffer:impl_->buf_Eta offset:0 atIndex:2];
      [enc setBuffer:impl_->buf_eval_out offset:0 atIndex:3];
      [enc setBytes:&st length:sizeof(uint32_t) atIndex:4];
      Impl::dispatch_1d(enc, ms.p_eval_head_avg, static_cast<size_t>(B) * args.out_dim);
      [enc endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];

    const float* src = static_cast<const float*>(impl_->buf_eval_out.contents);
    const int O = impl_->spec.out_dim;
    for (int i = 0; i < n_eval; ++i) {
      for (int oc = 0; oc < O; ++oc) {
        out_delta_cm[static_cast<size_t>(oc) * out_delta_ld + i] = static_cast<double>(src[static_cast<size_t>(i) * O + oc]);
      }
    }
  }
}

struct CachedMPSMatrix {
  const void* buf_ptr = nullptr;
  size_t elem_offset = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t n_mats = 0;
  MPSMatrix* mat = nil;
};

} // namespace metal_backend
struct CachedMPSMatrix {
  const void* buf_ptr = nullptr;
  size_t elem_offset = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t n_mats = 0;
  MPSMatrix* mat = nil;
};

} // namespace tabweave

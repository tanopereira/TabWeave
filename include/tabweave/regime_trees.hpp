#ifndef TABWEAVE_REGIME_TREES_HPP
#define TABWEAVE_REGIME_TREES_HPP

#include "math_primitives.hpp"
#include "quantized_grid.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define TABWEAVE_HAS_NEON 1
#endif

namespace tabweave {

struct RegimeTreeConfig {
  int max_depth = 5;
  int max_leaves = 18;
  int n_rounds = 95;
  int k_oob_folds = 5;
  int active_folds = -1;
  const std::vector<int>* shared_fold_of = nullptr;
  double learning_rate = 0.075;
  double slope_lr = 0.055;
  double lambda_level = 3.0;
  double lambda_l1 = 0.0;
  double lambda_slope = 10.0;
  double min_child_hess = 3.0;
  double min_split_t2 = 1.25;      // scale-free split penalty
  double regime_alpha = 0.40;      // weight of slope-aware regime gain
  double colsample = 0.85;
  double colsample_bynode = 1.0;   // per-node feature subsampling fraction
  double subsample = 0.80;
  int max_subsample_rows = 0;      // <= 0 = uncapped (use full subsample fraction)
  bool enable_cat_splits = true;   // Fisher target-ordered subset splits on discrete columns
  bool enable_regime_gain = true;  // false for v0.2 plain trees, true for v0.3/v0.5 slope trees
  bool oblivious = false;          // false = adaptive leaf-wise tree, true = symmetric decision table
  bool allow_dual_stream = false;  // true in Step 2: combine residual & direct trees via OOB Newton
  bool use_ts_refinement = true;   // true: use TS-Refinement for classification OOB early stopping & blend selection
  double lr_decay_floor = 1.0;     // 1.0 = constant lr (Step 2); < 1.0 = cosine decay to floor * lr (Step 4)
  bool enable_cooldown = false;    // true: two-stage plateau LR cooldown (0.35x LR refinement)
  int fold_perm_seed = 0;          // 0 = sequential i % k_folds; nonzero = deterministic permuted folds
  int min_child_cnt = -1;          // <= 0 = scale-adaptive default
  bool compute_u_oob = true;       // false skips unused train_u_oob work
  bool compute_tree_std = true;    // false skips unused post-fit train_tree_std re-scoring
  int patience = 10;
  int verbose = 0;
  math::LogFn log_fn = nullptr;
  const char* log_label = "SlopeTrees";
  bool has_deadline = false;
  std::chrono::steady_clock::time_point deadline{};
};

struct RegimeNode {
  uint64_t cat_left_mask = 0ULL;
  int32_t feature = -1;
  int32_t left_child = -1;
  int32_t right_child = -1;
  float delta_b = 0.0f;
  float delta_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float psi_mu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float psi_rad[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  uint8_t bin_thr = 0;
  uint8_t flags = 5u; // bit0=is_leaf, bit1=is_cat_split, bit2=missing_go_left, bit3=is_hi_cat

  inline bool is_leaf() const noexcept { return (flags & 1u) != 0u; }
  inline bool is_cat_split() const noexcept { return (flags & 2u) != 0u; }
  inline bool missing_go_left() const noexcept { return (flags & 4u) != 0u; }
  inline bool is_hi_cat() const noexcept { return (flags & 8u) != 0u; }
  inline void set_leaf(bool v) noexcept { flags = v ? (flags | 1u) : (flags & ~1u); }
  inline void set_cat_split(bool v) noexcept { flags = v ? (flags | 2u) : (flags & ~2u); }
  inline void set_missing_go_left(bool v) noexcept { flags = v ? (flags | 4u) : (flags & ~4u); }
  inline void set_hi_cat(bool v) noexcept { flags = v ? (flags | 8u) : (flags & ~8u); }
};

struct RegimeTree {
  bool oblivious = false;
  int depth = 0;
  int q_dim = 0;
  int fold_id = 0;
  int target_col = 0;

  std::vector<RegimeNode> nodes;
  std::vector<std::array<uint64_t, 4>> hi_cat_masks;

  std::vector<int> obv_feature;
  std::vector<uint8_t> obv_bin_thr;
  std::vector<bool> obv_miss_left;
  std::vector<uint64_t> obv_cat_mask;
  std::vector<uint8_t> obv_is_cat;
  std::vector<double> obv_leaf_b;
  std::vector<double> obv_leaf_u; // flattened (n_leaves * q_dim)
  std::vector<float> obv_leaf_mu;
  std::vector<float> obv_leaf_rad;

  inline double predict_row(const EncodedGrid& grid, int row, const double* psi_row,
                            double* u_out, int q_out_cap) const noexcept {
    const size_t N = static_cast<size_t>(grid.n_rows);
    const uint8_t* bins = grid.bins.data();
    if (oblivious) {
      if (obv_leaf_b.empty()) return 0.0;
      int leaf = 0;
      const int n_cat_flags = static_cast<int>(obv_is_cat.size());
      for (int d = 0; d < depth; ++d) {
        uint8_t b = bins[static_cast<size_t>(obv_feature[d]) * N + row];
        bool is_c = (d < n_cat_flags) && (obv_is_cat[d] != 0u);
        bool go_left = (b == kMissingBin) ? obv_miss_left[d]
                                          : (is_c ? (b < 64 && (((obv_cat_mask[d] >> b) & 1ULL) != 0ULL))
                                                  : (b <= obv_bin_thr[d]));
        leaf = (leaf << 1) | (go_left ? 0 : 1);
      }
      double val = obv_leaf_b[leaf];
      const double* lu = obv_leaf_u.data() + static_cast<size_t>(leaf) * static_cast<size_t>(q_dim);
      if (psi_row) {
        if (!obv_leaf_rad.empty()) {
          const float* mu = obv_leaf_mu.data() + static_cast<size_t>(leaf) * static_cast<size_t>(q_dim);
          const float* rad = obv_leaf_rad.data() + static_cast<size_t>(leaf) * static_cast<size_t>(q_dim);
          for (int m = 0; m < q_dim; ++m) {
            double dv = psi_row[m] - static_cast<double>(mu[m]);
            double r = static_cast<double>(rad[m]);
            val += lu[m] * std::clamp(dv, -r, r);
          }
        } else {
          for (int m = 0; m < q_dim; ++m) val += lu[m] * psi_row[m];
        }
      }
      if (u_out) {
        int q_use = std::min(q_dim, q_out_cap);
        for (int m = 0; m < q_use; ++m) u_out[m] += lu[m];
      }
      return val;
    }

    if (nodes.empty()) return 0.0;
    const RegimeNode* nds = nodes.data();
    int nid = 0;
    while (!nds[nid].is_leaf()) {
      const RegimeNode& nd = nds[nid];
      uint8_t b = bins[static_cast<size_t>(nd.feature) * N + row];
      bool go_left;
      if (b == kMissingBin) {
        go_left = nd.missing_go_left();
      } else if (nd.is_cat_split()) {
        if (nd.is_hi_cat()) {
          const auto& hm = hi_cat_masks[static_cast<size_t>(nd.cat_left_mask)];
          go_left = (b < 254) ? (((hm[b >> 6] >> (b & 63)) & 1ULL) != 0ULL) : false;
        } else {
          go_left = (b < 64) ? (((nd.cat_left_mask >> b) & 1ULL) != 0ULL) : false;
        }
      } else {
        go_left = (b <= nd.bin_thr);
      }
      nid = go_left ? nd.left_child : nd.right_child;
    }
    const RegimeNode& leaf = nds[nid];
    double val = static_cast<double>(leaf.delta_b);
    if (psi_row) {
      for (int m = 0; m < q_dim; ++m) {
        double dv = psi_row[m] - static_cast<double>(leaf.psi_mu[m]);
        double rad = static_cast<double>(leaf.psi_rad[m]);
        val += static_cast<double>(leaf.delta_u[m]) * std::clamp(dv, -rad, rad);
      }
    }
    if (u_out) {
      int q_use = std::min(q_dim, q_out_cap);
      for (int m = 0; m < q_use; ++m) u_out[m] += static_cast<double>(leaf.delta_u[m]);
    }
    return val;
  }

  inline bool is_numeric_only_adaptive() const noexcept {
    if (!hi_cat_masks.empty()) return false;
    for (const auto& nd : nodes) {
      if (!nd.is_leaf() && nd.is_cat_split()) return false;
    }
    return true;
  }

  inline int traverse_adaptive_numeric(const uint8_t* bins, size_t N, int row) const noexcept {
    const RegimeNode* nds = nodes.data();
    int nid = 0;
    while (!nds[nid].is_leaf()) {
      const RegimeNode& nd = nds[nid];
      uint8_t b = bins[static_cast<size_t>(nd.feature) * N + row];
      // Branch-free: kMissingBin == 255 > bin_thr (<= 253)
      bool go_left = (b <= nd.bin_thr) | ((b == kMissingBin) & nd.missing_go_left());
      nid = go_left ? nd.left_child : nd.right_child;
    }
    return nid;
  }

  inline int traverse_adaptive_general(const uint8_t* bins, size_t N, int row) const noexcept {
    const RegimeNode* nds = nodes.data();
    int nid = 0;
    while (!nds[nid].is_leaf()) {
      const RegimeNode& nd = nds[nid];
      uint8_t b = bins[static_cast<size_t>(nd.feature) * N + row];
      bool go_left;
      if (b == kMissingBin) {
        go_left = nd.missing_go_left();
      } else if (nd.is_cat_split()) {
        if (nd.is_hi_cat()) {
          const auto& hm = hi_cat_masks[static_cast<size_t>(nd.cat_left_mask)];
          go_left = (b < 254) ? (((hm[b >> 6] >> (b & 63)) & 1ULL) != 0ULL) : false;
        } else {
          go_left = (b < 64) ? (((nd.cat_left_mask >> b) & 1ULL) != 0ULL) : false;
        }
      } else {
        go_left = (b <= nd.bin_thr);
      }
      nid = go_left ? nd.left_child : nd.right_child;
    }
    return nid;
  }

  // Fast batched prediction for contiguous rows [i0, i0 + t_len):
  // writes out_vals[ii] (len t_len) and optionally accumulates u_tile[ii * u_stride + m].
  inline void predict_contig_batch(const EncodedGrid& grid, int i0, int t_len,
                                   const double* psi_tile, int psi_stride,
                                   double* out_vals,
                                   double* u_tile = nullptr, int u_stride = 0) const noexcept {
    if (t_len <= 0) return;
    const size_t N = static_cast<size_t>(grid.n_rows);
    const uint8_t* bins = grid.bins.data();
    const bool use_psi = (psi_tile != nullptr && q_dim > 0);
    const bool want_u = (u_tile != nullptr && q_dim > 0);

    if (oblivious) {
      if (obv_leaf_b.empty()) {
        std::fill(out_vals, out_vals + t_len, 0.0);
        return;
      }
      const int d_eff = std::min(depth, 6);
      const uint8_t* col_ptrs[6] = {};
      uint8_t thrs[6] = {};
      uint8_t miss_l[6] = {};
      uint8_t is_c[6] = {};
      uint64_t masks[6] = {};
      bool any_cat = false;
      const int n_cat_flags = static_cast<int>(obv_is_cat.size());
      for (int d = 0; d < d_eff; ++d) {
        col_ptrs[d] = bins + static_cast<size_t>(obv_feature[d]) * N + i0;
        thrs[d] = obv_bin_thr[d];
        miss_l[d] = obv_miss_left[d] ? 1u : 0u;
        is_c[d] = (d < n_cat_flags && obv_is_cat[d] != 0u) ? 1u : 0u;
        masks[d] = obv_cat_mask[d];
        if (is_c[d]) any_cat = true;
      }
      const double* lb = obv_leaf_b.data();
      const bool simple_leaf = (!use_psi && !want_u);

      auto eval_leaf = [&](int ii, int leaf) noexcept {
        double val = lb[leaf];
        if (!simple_leaf) {
          const double* lu = obv_leaf_u.data() + static_cast<size_t>(leaf) * static_cast<size_t>(q_dim);
          if (use_psi) {
            const double* pr = psi_tile + static_cast<size_t>(ii) * psi_stride;
            if (!obv_leaf_rad.empty()) {
              const float* mu = obv_leaf_mu.data() + static_cast<size_t>(leaf) * static_cast<size_t>(q_dim);
              const float* rad = obv_leaf_rad.data() + static_cast<size_t>(leaf) * static_cast<size_t>(q_dim);
              for (int m = 0; m < q_dim; ++m) {
                double dv = pr[m] - static_cast<double>(mu[m]);
                double r = static_cast<double>(rad[m]);
                val += lu[m] * std::clamp(dv, -r, r);
              }
            } else {
              for (int m = 0; m < q_dim; ++m) val += lu[m] * pr[m];
            }
          }
          if (want_u) {
            double* ur = u_tile + static_cast<size_t>(ii) * u_stride;
            for (int m = 0; m < q_dim; ++m) ur[m] += lu[m];
          }
        }
        out_vals[ii] = val;
      };

      int ii = 0;
      if (!any_cat) {
        // 8-row batched branch-free numeric oblivious traversal
        for (; ii + 8 <= t_len; ii += 8) {
          int lf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          for (int d = 0; d < d_eff; ++d) {
            const uint8_t* cp = col_ptrs[d] + ii;
            const uint8_t thr = thrs[d];
            if (miss_l[d]) {
              for (int k = 0; k < 8; ++k) {
                uint8_t b = cp[k];
                int gr = static_cast<int>((b > thr) & (b != kMissingBin));
                lf[k] = (lf[k] << 1) | gr;
              }
            } else {
              for (int k = 0; k < 8; ++k) {
                int gr = static_cast<int>(cp[k] > thr);
                lf[k] = (lf[k] << 1) | gr;
              }
            }
          }
          if (simple_leaf) {
            for (int k = 0; k < 8; ++k) out_vals[ii + k] = lb[lf[k]];
          } else {
            for (int k = 0; k < 8; ++k) eval_leaf(ii + k, lf[k]);
          }
        }
        for (; ii < t_len; ++ii) {
          int lf = 0;
          for (int d = 0; d < d_eff; ++d) {
            uint8_t b = col_ptrs[d][ii];
            int gr = miss_l[d] ? static_cast<int>((b > thrs[d]) & (b != kMissingBin))
                               : static_cast<int>(b > thrs[d]);
            lf = (lf << 1) | gr;
          }
          if (simple_leaf) out_vals[ii] = lb[lf];
          else eval_leaf(ii, lf);
        }
      } else {
        // 8-row batched mixed numeric + categorical oblivious traversal
        for (; ii + 8 <= t_len; ii += 8) {
          int lf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          for (int d = 0; d < d_eff; ++d) {
            const uint8_t* cp = col_ptrs[d] + ii;
            if (!is_c[d]) {
              const uint8_t thr = thrs[d];
              if (miss_l[d]) {
                for (int k = 0; k < 8; ++k) {
                  uint8_t b = cp[k];
                  lf[k] = (lf[k] << 1) | static_cast<int>((b > thr) & (b != kMissingBin));
                }
              } else {
                for (int k = 0; k < 8; ++k) {
                  lf[k] = (lf[k] << 1) | static_cast<int>(cp[k] > thr);
                }
              }
            } else {
              const uint64_t mk = masks[d];
              const bool ml = (miss_l[d] != 0u);
              for (int k = 0; k < 8; ++k) {
                uint8_t b = cp[k];
                bool gl = (b == kMissingBin) ? ml : (b < 64 && (((mk >> b) & 1ULL) != 0ULL));
                lf[k] = (lf[k] << 1) | (gl ? 0 : 1);
              }
            }
          }
          if (simple_leaf) {
            for (int k = 0; k < 8; ++k) out_vals[ii + k] = lb[lf[k]];
          } else {
            for (int k = 0; k < 8; ++k) eval_leaf(ii + k, lf[k]);
          }
        }
        for (; ii < t_len; ++ii) {
          int lf = 0;
          for (int d = 0; d < d_eff; ++d) {
            uint8_t b = col_ptrs[d][ii];
            bool gl;
            if (!is_c[d]) gl = (b <= thrs[d]) | ((b == kMissingBin) & (miss_l[d] != 0u));
            else gl = (b == kMissingBin) ? (miss_l[d] != 0u) : (b < 64 && (((masks[d] >> b) & 1ULL) != 0ULL));
            lf = (lf << 1) | (gl ? 0 : 1);
          }
          if (simple_leaf) out_vals[ii] = lb[lf];
          else eval_leaf(ii, lf);
        }
      }
      return;
    }

    if (nodes.empty()) {
      std::fill(out_vals, out_vals + t_len, 0.0);
      return;
    }
    const RegimeNode* nds = nodes.data();
    const bool num_only = is_numeric_only_adaptive();
    auto eval_adaptive_leaf = [&](int ii, int nid) noexcept {
      const RegimeNode& leaf = nds[nid];
      double val = static_cast<double>(leaf.delta_b);
      if (use_psi) {
        const double* pr = psi_tile + static_cast<size_t>(ii) * psi_stride;
        for (int m = 0; m < q_dim; ++m) {
          double dv = pr[m] - static_cast<double>(leaf.psi_mu[m]);
          double rad = static_cast<double>(leaf.psi_rad[m]);
          val += static_cast<double>(leaf.delta_u[m]) * std::clamp(dv, -rad, rad);
        }
      }
      if (want_u) {
        double* ur = u_tile + static_cast<size_t>(ii) * u_stride;
        for (int m = 0; m < q_dim; ++m) ur[m] += static_cast<double>(leaf.delta_u[m]);
      }
      out_vals[ii] = val;
    };

    if (num_only) {
      if (!use_psi && !want_u) {
        for (int ii = 0; ii < t_len; ++ii) {
          out_vals[ii] = static_cast<double>(nds[traverse_adaptive_numeric(bins, N, i0 + ii)].delta_b);
        }
      } else {
        for (int ii = 0; ii < t_len; ++ii) {
          eval_adaptive_leaf(ii, traverse_adaptive_numeric(bins, N, i0 + ii));
        }
      }
    } else {
      if (!use_psi && !want_u) {
        for (int ii = 0; ii < t_len; ++ii) {
          out_vals[ii] = static_cast<double>(nds[traverse_adaptive_general(bins, N, i0 + ii)].delta_b);
        }
      } else {
        for (int ii = 0; ii < t_len; ++ii) {
          eval_adaptive_leaf(ii, traverse_adaptive_general(bins, N, i0 + ii));
        }
      }
    }
  }

  // Fast batched prediction for indexed rows rows[0..t_len-1]
  inline void predict_indexed_batch(const EncodedGrid& grid, const int* rows, int t_len,
                                    const double* psi_tile, int psi_stride,
                                    double* out_vals,
                                    double* u_tile = nullptr, int u_stride = 0) const noexcept {
    if (t_len <= 0) return;
    const size_t N = static_cast<size_t>(grid.n_rows);
    const uint8_t* bins = grid.bins.data();
    const bool use_psi = (psi_tile != nullptr && q_dim > 0);
    const bool want_u = (u_tile != nullptr && q_dim > 0);

    if (oblivious) {
      if (obv_leaf_b.empty()) {
        std::fill(out_vals, out_vals + t_len, 0.0);
        return;
      }
      const int d_eff = std::min(depth, 6);
      const uint8_t* col_ptrs[6] = {};
      uint8_t thrs[6] = {};
      uint8_t miss_l[6] = {};
      uint8_t is_c[6] = {};
      uint64_t masks[6] = {};
      bool any_cat = false;
      const int n_cat_flags = static_cast<int>(obv_is_cat.size());
      for (int d = 0; d < d_eff; ++d) {
        col_ptrs[d] = bins + static_cast<size_t>(obv_feature[d]) * N;
        thrs[d] = obv_bin_thr[d];
        miss_l[d] = obv_miss_left[d] ? 1u : 0u;
        is_c[d] = (d < n_cat_flags && obv_is_cat[d] != 0u) ? 1u : 0u;
        masks[d] = obv_cat_mask[d];
        if (is_c[d]) any_cat = true;
      }
      const double* lb = obv_leaf_b.data();
      const bool simple_leaf = (!use_psi && !want_u);
      auto eval_leaf = [&](int ii, int leaf) noexcept {
        double val = lb[leaf];
        if (!simple_leaf) {
          const double* lu = obv_leaf_u.data() + static_cast<size_t>(leaf) * static_cast<size_t>(q_dim);
          if (use_psi) {
            const double* pr = psi_tile + static_cast<size_t>(ii) * psi_stride;
            if (!obv_leaf_rad.empty()) {
              const float* mu = obv_leaf_mu.data() + static_cast<size_t>(leaf) * static_cast<size_t>(q_dim);
              const float* rad = obv_leaf_rad.data() + static_cast<size_t>(leaf) * static_cast<size_t>(q_dim);
              for (int m = 0; m < q_dim; ++m) {
                double dv = pr[m] - static_cast<double>(mu[m]);
                double r = static_cast<double>(rad[m]);
                val += lu[m] * std::clamp(dv, -r, r);
              }
            } else {
              for (int m = 0; m < q_dim; ++m) val += lu[m] * pr[m];
            }
          }
          if (want_u) {
            double* ur = u_tile + static_cast<size_t>(ii) * u_stride;
            for (int m = 0; m < q_dim; ++m) ur[m] += lu[m];
          }
        }
        out_vals[ii] = val;
      };
      int ii = 0;
      if (!any_cat) {
        for (; ii + 8 <= t_len; ii += 8) {
          int lf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          for (int d = 0; d < d_eff; ++d) {
            const uint8_t* cp = col_ptrs[d];
            const uint8_t thr = thrs[d];
            if (miss_l[d]) {
              for (int k = 0; k < 8; ++k) {
                uint8_t b = cp[rows[ii + k]];
                lf[k] = (lf[k] << 1) | static_cast<int>((b > thr) & (b != kMissingBin));
              }
            } else {
              for (int k = 0; k < 8; ++k) {
                lf[k] = (lf[k] << 1) | static_cast<int>(cp[rows[ii + k]] > thr);
              }
            }
          }
          if (simple_leaf) {
            for (int k = 0; k < 8; ++k) out_vals[ii + k] = lb[lf[k]];
          } else {
            for (int k = 0; k < 8; ++k) eval_leaf(ii + k, lf[k]);
          }
        }
      }
      for (; ii < t_len; ++ii) {
        int r = rows[ii];
        int lf = 0;
        for (int d = 0; d < d_eff; ++d) {
          uint8_t b = col_ptrs[d][r];
          bool gl = (!is_c[d])
                        ? ((b <= thrs[d]) | ((b == kMissingBin) & (miss_l[d] != 0u)))
                        : ((b == kMissingBin) ? (miss_l[d] != 0u) : (b < 64 && (((masks[d] >> b) & 1ULL) != 0ULL)));
          lf = (lf << 1) | (gl ? 0 : 1);
        }
        if (simple_leaf) out_vals[ii] = lb[lf];
        else eval_leaf(ii, lf);
      }
      return;
    }

    if (nodes.empty()) {
      std::fill(out_vals, out_vals + t_len, 0.0);
      return;
    }
    const RegimeNode* nds = nodes.data();
    const bool num_only = is_numeric_only_adaptive();
    for (int ii = 0; ii < t_len; ++ii) {
      int nid = num_only ? traverse_adaptive_numeric(bins, N, rows[ii])
                         : traverse_adaptive_general(bins, N, rows[ii]);
      const RegimeNode& leaf = nds[nid];
      double val = static_cast<double>(leaf.delta_b);
      if (use_psi) {
        const double* pr = psi_tile + static_cast<size_t>(ii) * psi_stride;
        for (int m = 0; m < q_dim; ++m) {
          double dv = pr[m] - static_cast<double>(leaf.psi_mu[m]);
          double rad = static_cast<double>(leaf.psi_rad[m]);
          val += static_cast<double>(leaf.delta_u[m]) * std::clamp(dv, -rad, rad);
        }
      }
      if (want_u) {
        double* ur = u_tile + static_cast<size_t>(ii) * u_stride;
        for (int m = 0; m < q_dim; ++m) ur[m] += static_cast<double>(leaf.delta_u[m]);
      }
      out_vals[ii] = val;
    }
  }
};

struct ExternalValData {
  const EncodedGrid* grid = nullptr;
  const double* y_raw = nullptr;
  int n = 0;
  const Eigen::MatrixXd* base_eta_raw = nullptr;  // n x out_dim
  const Eigen::MatrixXd* psi_mat = nullptr;       // n x q_dim (optional)
  bool force_val_es = false;                      // true if upstream step already detected non-IID shift
};

struct ForestFitResult {
  Eigen::MatrixXd train_oob_eta;   // N x out_dim (true cross-fitted OOB prediction)
  Eigen::MatrixXd val_eta;         // n_val x out_dim (populated when ext_val != nullptr)
  Eigen::MatrixXd train_u_oob;     // N x q_dim (OOB slope vectors)
  Eigen::VectorXd train_tree_std;  // N (inter-fold std of tree predictions)
  int best_rounds = 0;
  double best_oob_loss = 0.0;
  double best_val_loss = 0.0;
  bool non_iid_shift_detected = false;
};

class RegimeForest {
public:
  static constexpr int kMaxQ = 4;

  TaskType task = TaskType::Regression;
  int out_dim = 1;
  int q_dim = 0;
  int k_folds = 5;
  double y_mean = 0.0;
  double y_std = 1.0;
  std::vector<double> prior_logits;
  RegimeTreeConfig cfg;

  // Stream A (residual on SmoothBase) and optional Stream B (direct from target prior)
  std::vector<RegimeTree> trees_A;
  std::vector<RegimeTree> trees_B;
  bool dual_stream_active = false;
  double w_base = 1.0;
  double w_A = 1.0;
  double w_B = 0.0;
  double w_bias = 0.0;

  double eval_oob_loss(int N, const double* eta, const double* y_w,
                       math::TSRefContext* ctx = nullptr, double* inout_beta = nullptr,
                       double* out_raw_loss = nullptr,
                       const double* sample_weight = nullptr) const {
    if (cfg.use_ts_refinement && task != TaskType::Regression) {
      return math::compute_ts_refinement(task, N, out_dim, eta, y_w, 1.0, nullptr, ctx, inout_beta, out_raw_loss, sample_weight);
    }
    double rl = math::compute_task_loss_from_eta(task, N, out_dim, eta, y_w, sample_weight);
    if (out_raw_loss) *out_raw_loss = rl;
    return rl;
  }

  ForestFitResult fit(DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                      const double* y_raw, const Eigen::MatrixXd& base_eta_raw,
                      const Eigen::MatrixXd* psi_mat, TaskType task_type,
                      int num_classes, const RegimeTreeConfig& config, int seed = 42,
                      const double* sample_weight = nullptr,
                      const ExternalValData* ext_val = nullptr) {
    task = task_type;
    cfg = config;
    cfg.max_leaves = std::max(2, cfg.max_leaves);
    cfg.patience = std::max(1, cfg.patience);
    out_dim = (task == TaskType::Multiclass) ? std::max(2, num_classes) : 1;
    q_dim = (cfg.enable_regime_gain && psi_mat != nullptr)
                ? std::min(kMaxQ, static_cast<int>(psi_mat->cols()))
                : 0;
    int N = grid.n_rows;
    int D = grid.n_cols;
    int max_k = (N >= 12) ? std::min(10, std::max(2, N / 4)) : std::max(2, N / 2);
    k_folds = std::clamp(cfg.k_oob_folds, 2, max_k);
    y_mean = 0.0;
    y_std = 1.0;
    prior_logits.assign(out_dim, 0.0);
    trees_A.clear();
    trees_B.clear();
    dual_stream_active = false;
    w_base = 1.0;
    w_A = 1.0;
    w_B = 0.0;
    w_bias = 0.0;

    ForestFitResult res;
    res.train_oob_eta = base_eta_raw;
    res.train_u_oob = Eigen::MatrixXd::Zero(N, std::max(1, q_dim));
    res.train_tree_std = Eigen::VectorXd::Zero(N);
    if (N < 8 || D <= 0 || cfg.n_rounds <= 0) return res;

    // Normalize regression target and build prior baseline
    std::vector<double> y_work(N, 0.0);
    Eigen::MatrixXd base_work = base_eta_raw;
    prior_logits.assign(out_dim, 0.0);

    if (sample_weight) {
      double sum_w = 0.0;
      for (int i = 0; i < N; ++i) sum_w += sample_weight[i];
      double tot_w = std::max(1e-12, sum_w);
      if (task == TaskType::Regression) {
        double s = 0.0;
        for (int i = 0; i < N; ++i) s += sample_weight[i] * y_raw[i];
        y_mean = s / tot_w;
        double ss = 0.0;
        for (int i = 0; i < N; ++i) {
          double d = y_raw[i] - y_mean;
          ss += sample_weight[i] * d * d;
        }
        double denom_w = std::max(1.0, tot_w - 1.0);
        y_std = (N > 1) ? std::sqrt(ss / denom_w) : 1.0;
        if (!std::isfinite(y_std) || y_std < 1e-8) y_std = 1.0;
        for (int i = 0; i < N; ++i) {
          y_work[i] = (y_raw[i] - y_mean) / y_std;
          base_work(i, 0) = (base_eta_raw(i, 0) - y_mean) / y_std;
        }
        prior_logits[0] = 0.0;
      } else if (task == TaskType::Binary) {
        y_mean = 0.0;
        y_std = 1.0;
        double pos = 0.0;
        for (int i = 0; i < N; ++i) {
          y_work[i] = (y_raw[i] > 0.5) ? 1.0 : 0.0;
          pos += sample_weight[i] * y_work[i];
        }
        double p0 = std::clamp((pos + 1.0) / (tot_w + 2.0), 1e-4, 1.0 - 1e-4);
        prior_logits[0] = std::log(p0 / (1.0 - p0));
      } else {
        y_mean = 0.0;
        y_std = 1.0;
        std::vector<double> counts(out_dim, 1.0);
        for (int i = 0; i < N; ++i) {
          int c = std::clamp(static_cast<int>(std::llround(y_raw[i])), 0, out_dim - 1);
          y_work[i] = static_cast<double>(c);
          counts[c] += sample_weight[i];
        }
        double tot = tot_w + static_cast<double>(out_dim);
        double mean_l = 0.0;
        for (int c = 0; c < out_dim; ++c) {
          prior_logits[c] = std::log(counts[c] / tot);
          mean_l += prior_logits[c];
        }
        mean_l /= static_cast<double>(out_dim);
        for (int c = 0; c < out_dim; ++c) prior_logits[c] -= mean_l;
      }
    } else if (task == TaskType::Regression) {
      double s = 0.0;
      for (int i = 0; i < N; ++i) s += y_raw[i];
      y_mean = s / static_cast<double>(N);
      double ss = 0.0;
      for (int i = 0; i < N; ++i) {
        double d = y_raw[i] - y_mean;
        ss += d * d;
      }
      y_std = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
      if (!std::isfinite(y_std) || y_std < 1e-8) y_std = 1.0;
      for (int i = 0; i < N; ++i) {
        y_work[i] = (y_raw[i] - y_mean) / y_std;
        base_work(i, 0) = (base_eta_raw(i, 0) - y_mean) / y_std;
      }
      prior_logits[0] = 0.0;
    } else if (task == TaskType::Binary) {
      y_mean = 0.0;
      y_std = 1.0;
      double pos = 0.0;
      for (int i = 0; i < N; ++i) {
        y_work[i] = (y_raw[i] > 0.5) ? 1.0 : 0.0;
        pos += y_work[i];
      }
      double p0 = std::clamp((pos + 1.0) / (static_cast<double>(N) + 2.0), 1e-4, 1.0 - 1e-4);
      prior_logits[0] = std::log(p0 / (1.0 - p0));
    } else {
      y_mean = 0.0;
      y_std = 1.0;
      std::vector<double> counts(out_dim, 1.0);
      for (int i = 0; i < N; ++i) {
        int c = std::clamp(static_cast<int>(std::llround(y_raw[i])), 0, out_dim - 1);
        y_work[i] = static_cast<double>(c);
        counts[c] += 1.0;
      }
      double tot = static_cast<double>(N) + static_cast<double>(out_dim);
      double mean_l = 0.0;
      for (int c = 0; c < out_dim; ++c) {
        prior_logits[c] = std::log(counts[c] / tot);
        mean_l += prior_logits[c];
      }
      mean_l /= static_cast<double>(out_dim);
      for (int c = 0; c < out_dim; ++c) prior_logits[c] -= mean_l;
    }

    Eigen::MatrixXd prior_work(N, out_dim);
    for (int c = 0; c < out_dim; ++c) prior_work.col(c).setConstant(prior_logits[c]);

    const bool has_ext_val = (ext_val != nullptr && ext_val->grid != nullptr && ext_val->y_raw != nullptr &&
                              ext_val->base_eta_raw != nullptr && ext_val->n >= 16);
    const int n_val = has_ext_val ? ext_val->n : 0;
    std::vector<double> y_val_work;
    Eigen::MatrixXd val_base_work;
    Eigen::MatrixXd val_prior_work;
    if (has_ext_val) {
      y_val_work.resize(n_val, 0.0);
      val_base_work = *ext_val->base_eta_raw;
      val_prior_work.resize(n_val, out_dim);
      for (int c = 0; c < out_dim; ++c) val_prior_work.col(c).setConstant(prior_logits[c]);
      if (task == TaskType::Regression) {
        for (int i = 0; i < n_val; ++i) {
          y_val_work[i] = (ext_val->y_raw[i] - y_mean) / y_std;
          val_base_work(i, 0) = (val_base_work(i, 0) - y_mean) / y_std;
        }
      } else if (task == TaskType::Binary) {
        for (int i = 0; i < n_val; ++i) y_val_work[i] = (ext_val->y_raw[i] > 0.5) ? 1.0 : 0.0;
      } else {
        for (int i = 0; i < n_val; ++i) {
          y_val_work[i] = static_cast<double>(std::clamp(static_cast<int>(std::llround(ext_val->y_raw[i])), 0, out_dim - 1));
        }
      }
      res.val_eta = *ext_val->base_eta_raw;
    }

    const int K_act = (cfg.active_folds > 0) ? std::clamp(cfg.active_folds, 1, k_folds) : k_folds;
    std::vector<int> row_fold;
    if (cfg.shared_fold_of && static_cast<int>(cfg.shared_fold_of->size()) == N) {
      row_fold = *cfg.shared_fold_of;
    } else {
      int s0 = seed + (cfg.oblivious ? 733 : 313);
      uint64_t fold_seed = static_cast<uint64_t>(cfg.fold_perm_seed == 0 ? (s0 + 409) : cfg.fold_perm_seed);
      row_fold = math::make_stratified_folds(y_work.data(), task, N, k_folds, fold_seed);
    }
    auto scale_retained_trees = [&](std::vector<RegimeTree>& tv) {
      if (K_act >= k_folds) return;
      const double f_mult = static_cast<double>(k_folds) / static_cast<double>(K_act);
      const float f_mult_f = static_cast<float>(f_mult);
      for (RegimeTree& tr : tv) {
        if (tr.oblivious) {
          for (double& v : tr.obv_leaf_b) v *= f_mult;
          for (double& v : tr.obv_leaf_u) v *= f_mult;
        } else {
          for (RegimeNode& nd : tr.nodes) {
            nd.delta_b *= f_mult_f;
            for (int m = 0; m < 4; ++m) nd.delta_u[m] *= f_mult_f;
          }
        }
      }
    };

    if (!cfg.allow_dual_stream) {
      std::vector<const Eigen::MatrixXd*> bases = {&base_work};
      std::vector<const Eigen::MatrixXd*> val_bases;
      if (has_ext_val) val_bases = {&val_base_work};
      std::vector<int> seeds = {seed + (cfg.oblivious ? 733 : 313)};
      std::vector<std::vector<RegimeTree>*> tree_ptrs = {&trees_A};
      std::vector<const char*> stream_names = {"Residual"};
      std::vector<StreamOut> outs = fit_streams(
          feature_grid, grid, y_work, bases, seeds, psi_mat, tree_ptrs, stream_names, row_fold, K_act, sample_weight,
          has_ext_val ? ext_val : nullptr, has_ext_val ? &y_val_work : nullptr,
          has_ext_val ? &val_bases : nullptr);
      scale_retained_trees(trees_A);
      StreamOut& out_A = outs[0];
      commit_knots(feature_grid, out_A.retained_knots, 1.0);

      res.best_rounds = out_A.best_rounds;
      res.best_oob_loss = out_A.best_oob_loss;
      res.best_val_loss = out_A.best_val_loss;
      res.non_iid_shift_detected = out_A.non_iid_shift_detected;
      res.train_u_oob = std::move(out_A.u_oob);
      res.train_tree_std = std::move(out_A.tree_std);
      if (task == TaskType::Regression) {
        res.train_oob_eta.resize(N, 1);
        for (int i = 0; i < N; ++i) res.train_oob_eta(i, 0) = out_A.oob_eta_work(i, 0) * y_std + y_mean;
        if (has_ext_val) {
          res.val_eta.resize(n_val, 1);
          for (int i = 0; i < n_val; ++i) res.val_eta(i, 0) = out_A.val_eta_work(i, 0) * y_std + y_mean;
        }
      } else {
        res.train_oob_eta = std::move(out_A.oob_eta_work);
        if (has_ext_val) res.val_eta = std::move(out_A.val_eta_work);
      }
      return res;
    }

    // Dual-Stream Lockstep: Residual trees on SmoothBase + Direct trees from target prior
    dual_stream_active = true;
    std::vector<const Eigen::MatrixXd*> bases = {&base_work, &prior_work};
    std::vector<const Eigen::MatrixXd*> val_bases;
    if (has_ext_val) val_bases = {&val_base_work, &val_prior_work};
    std::vector<int> seeds = {seed + (cfg.oblivious ? 733 : 313), seed + 1999};
    std::vector<std::vector<RegimeTree>*> tree_ptrs = {&trees_A, &trees_B};
    std::vector<const char*> stream_names = {"Residual", "Direct"};
    std::vector<StreamOut> outs = fit_streams(
        feature_grid, grid, y_work, bases, seeds, psi_mat, tree_ptrs, stream_names, row_fold, K_act, sample_weight,
        has_ext_val ? ext_val : nullptr, has_ext_val ? &y_val_work : nullptr,
        has_ext_val ? &val_bases : nullptr);
    scale_retained_trees(trees_A);
    scale_retained_trees(trees_B);
    StreamOut& out_A = outs[0];
    StreamOut& out_B = outs[1];
    const bool any_shift = has_ext_val && (out_A.non_iid_shift_detected || out_B.non_iid_shift_detected || ext_val->force_val_es);

    Eigen::MatrixXd delta_A = out_A.oob_eta_work - base_work;
    Eigen::MatrixXd delta_B = out_B.oob_eta_work - prior_work;
    Eigen::MatrixXd delta_base = base_work - prior_work;

    Eigen::MatrixXd dual_oob_work;
    Eigen::MatrixXd dual_val_work;
    if (any_shift) {
      Eigen::MatrixXd v_delta_A = out_A.val_eta_work - val_base_work;
      Eigen::MatrixXd v_delta_B = out_B.val_eta_work - val_prior_work;
      Eigen::MatrixXd v_delta_base = val_base_work - val_prior_work;
      resolve_dual_weights(n_val, y_val_work, val_prior_work, v_delta_base, v_delta_A, v_delta_B, &dual_val_work, nullptr, true);
      dual_oob_work = prior_work + w_base * delta_base + w_A * delta_A + w_B * delta_B;
      if (task != TaskType::Multiclass && std::abs(w_bias) > 1e-12) {
        dual_oob_work.array() += w_bias;
      }
    } else if (K_act < k_folds) {
      std::vector<int> ev_rows;
      ev_rows.reserve(N);
      for (int i = 0; i < N; ++i) if (row_fold[i] < K_act) ev_rows.push_back(i);
      const int N_ev = static_cast<int>(ev_rows.size());
      std::vector<double> y_ev(N_ev), sw_ev;
      if (sample_weight) sw_ev.resize(N_ev);
      Eigen::MatrixXd pr_ev(N_ev, out_dim), db_ev(N_ev, out_dim), dA_ev(N_ev, out_dim), dB_ev(N_ev, out_dim);
      for (int k = 0; k < N_ev; ++k) {
        int r = ev_rows[k];
        y_ev[k] = y_work[r];
        if (sample_weight) sw_ev[k] = sample_weight[r];
        pr_ev.row(k) = prior_work.row(r);
        db_ev.row(k) = delta_base.row(r);
        dA_ev.row(k) = delta_A.row(r);
        dB_ev.row(k) = delta_B.row(r);
      }
      resolve_dual_weights(N_ev, y_ev, pr_ev, db_ev, dA_ev, dB_ev, nullptr, sample_weight ? sw_ev.data() : nullptr);
      dual_oob_work = prior_work + w_base * delta_base + w_A * delta_A + w_B * delta_B;
      if (task != TaskType::Multiclass && std::abs(w_bias) > 1e-12) {
        dual_oob_work.array() += w_bias;
      }
      if (has_ext_val) {
        Eigen::MatrixXd v_delta_A = out_A.val_eta_work - val_base_work;
        Eigen::MatrixXd v_delta_B = out_B.val_eta_work - val_prior_work;
        Eigen::MatrixXd v_delta_base = val_base_work - val_prior_work;
        dual_val_work = val_prior_work + w_base * v_delta_base + w_A * v_delta_A + w_B * v_delta_B;
        if (task != TaskType::Multiclass && std::abs(w_bias) > 1e-12) {
          dual_val_work.array() += w_bias;
        }
      }
    } else {
      // 5-fold CV blend selector over (w_base, w_A, w_B)
      resolve_dual_weights(N, y_work, prior_work, delta_base, delta_A, delta_B, &dual_oob_work, sample_weight);
      if (has_ext_val) {
        Eigen::MatrixXd v_delta_A = out_A.val_eta_work - val_base_work;
        Eigen::MatrixXd v_delta_B = out_B.val_eta_work - val_prior_work;
        Eigen::MatrixXd v_delta_base = val_base_work - val_prior_work;
        dual_val_work = val_prior_work + w_base * v_delta_base + w_A * v_delta_A + w_B * v_delta_B;
        if (task != TaskType::Multiclass && std::abs(w_bias) > 1e-12) {
          dual_val_work.array() += w_bias;
        }
      }
    }

    commit_knots(feature_grid, out_A.retained_knots, w_A);
    commit_knots(feature_grid, out_B.retained_knots, w_B);

    res.best_rounds = std::max(out_A.best_rounds, out_B.best_rounds);
    if (K_act < k_folds && !any_shift) {
      std::vector<int> ev_rows;
      ev_rows.reserve(N);
      for (int i = 0; i < N; ++i) if (row_fold[i] < K_act) ev_rows.push_back(i);
      const int N_ev = static_cast<int>(ev_rows.size());
      std::vector<double> y_ev(N_ev), sw_ev;
      if (sample_weight) sw_ev.resize(N_ev);
      Eigen::MatrixXd eta_ev(N_ev, out_dim);
      for (int k = 0; k < N_ev; ++k) {
        int r = ev_rows[k];
        y_ev[k] = y_work[r];
        if (sample_weight) sw_ev[k] = sample_weight[r];
        eta_ev.row(k) = dual_oob_work.row(r);
      }
      res.best_oob_loss = eval_oob_loss(N_ev, eta_ev.data(), y_ev.data(), nullptr, nullptr, nullptr, sample_weight ? sw_ev.data() : nullptr);
    } else {
      res.best_oob_loss = eval_oob_loss(N, dual_oob_work.data(), y_work.data(), nullptr, nullptr, nullptr, sample_weight);
    }
    res.non_iid_shift_detected = any_shift;
    if (has_ext_val) {
      res.best_val_loss = eval_oob_loss(n_val, dual_val_work.data(), y_val_work.data(), nullptr, nullptr, nullptr, nullptr);
    }
    double sum_w = std::max(1e-6, w_A + w_B);
    res.train_u_oob = (w_A * out_A.u_oob + w_B * out_B.u_oob) / sum_w;
    res.train_tree_std = w_A * out_A.tree_std + w_B * out_B.tree_std;

    if (task == TaskType::Regression) {
      res.train_oob_eta.resize(N, 1);
      for (int i = 0; i < N; ++i) res.train_oob_eta(i, 0) = dual_oob_work(i, 0) * y_std + y_mean;
      if (has_ext_val) {
        res.val_eta.resize(n_val, 1);
        for (int i = 0; i < n_val; ++i) res.val_eta(i, 0) = dual_val_work(i, 0) * y_std + y_mean;
      }
    } else {
      res.train_oob_eta = std::move(dual_oob_work);
      if (has_ext_val) res.val_eta = std::move(dual_val_work);
    }
    return res;
  }

  // Predict delta relative to anchor_eta_opt (if dual_stream_active, adjusts base weight seamlessly)
  void predict_delta(const EncodedGrid& grid, const Eigen::MatrixXd* psi_mat,
                     Eigen::MatrixXd& delta_eta_out,
                     Eigen::MatrixXd* u_pool_out = nullptr,
                     Eigen::VectorXd* tree_std_out = nullptr,
                     const Eigen::MatrixXd* anchor_eta_opt = nullptr) const {
    int N = grid.n_rows;
    delta_eta_out = Eigen::MatrixXd::Zero(N, out_dim);
    if (u_pool_out) *u_pool_out = Eigen::MatrixXd::Zero(N, std::max(1, q_dim));
    if (tree_std_out) *tree_std_out = Eigen::VectorXd::Zero(N);
    if (N <= 0) return;

    Eigen::MatrixXd d_A, u_A;
    Eigen::VectorXd s_A;
    eval_stream_trees(trees_A, grid, psi_mat, d_A, u_pool_out ? &u_A : nullptr, tree_std_out ? &s_A : nullptr);

    if (!dual_stream_active) {
      delta_eta_out = std::move(d_A);
      if (u_pool_out) *u_pool_out = std::move(u_A);
      if (tree_std_out) *tree_std_out = std::move(s_A);
      return;
    }

    Eigen::MatrixXd d_B, u_B;
    Eigen::VectorXd s_B;
    eval_stream_trees(trees_B, grid, psi_mat, d_B, u_pool_out ? &u_B : nullptr, tree_std_out ? &s_B : nullptr);

    delta_eta_out = w_A * d_A + w_B * d_B;
    if (anchor_eta_opt != nullptr && std::abs(w_base - 1.0) > 1e-9) {
      for (int c = 0; c < out_dim; ++c) {
        double pr = (task == TaskType::Regression) ? y_mean : prior_logits[c];
        for (int i = 0; i < N; ++i) {
          delta_eta_out(i, c) += (w_base - 1.0) * ((*anchor_eta_opt)(i, c) - pr);
        }
      }
    }
    if (task == TaskType::Regression) {
      delta_eta_out.array() += w_bias * y_std;
    } else if (task == TaskType::Binary) {
      delta_eta_out.array() += w_bias;
    }

    if (u_pool_out) {
      double sum_w = std::max(1e-6, w_A + w_B);
      *u_pool_out = (w_A * u_A + w_B * u_B) / sum_w;
    }
    if (tree_std_out) {
      *tree_std_out = w_A * s_A + w_B * s_B;
    }
  }

private:
  struct PlainBinAcc {
    double G = 0.0;
    double H = 0.0;
    int64_t count = 0;
  };
  struct alignas(128) SlopeBinAcc {
    double G = 0.0;
    double H = 0.0;
    int64_t count = 0;
    double pad = 0.0;
    double W[kMaxQ] = {0.0, 0.0, 0.0, 0.0};
    double S[kMaxQ] = {0.0, 0.0, 0.0, 0.0};
    double Q[kMaxQ] = {0.0, 0.0, 0.0, 0.0};
  };
  static_assert(sizeof(PlainBinAcc) == 24);
  static_assert(sizeof(SlopeBinAcc) == 128);

  template <typename AccT>
  static inline void reset_acc(AccT& a, int q) noexcept {
    a.G = 0.0;
    a.H = 0.0;
    a.count = 0;
    if constexpr (std::is_same_v<AccT, SlopeBinAcc>) {
      for (int m = 0; m < q; ++m) { a.W[m] = 0.0; a.S[m] = 0.0; a.Q[m] = 0.0; }
    } else {
      (void)q;
    }
  }

  template <typename AccT>
  static inline void add_acc(AccT& dst, const AccT& src, int q) noexcept {
    dst.G += src.G;
    dst.H += src.H;
    dst.count += src.count;
    if constexpr (std::is_same_v<AccT, SlopeBinAcc>) {
      for (int m = 0; m < q; ++m) { dst.W[m] += src.W[m]; dst.S[m] += src.S[m]; dst.Q[m] += src.Q[m]; }
    } else {
      (void)q;
    }
  }

  template <typename AccT>
  static inline void sub_acc_from(AccT& dst, const AccT& parent, const AccT& other, int q) noexcept {
    int64_t rc = std::max<int64_t>(0, parent.count - other.count);
    dst.count = rc;
    if (rc <= 0) {
      dst.G = 0.0;
      dst.H = 0.0;
      if constexpr (std::is_same_v<AccT, SlopeBinAcc>) {
        for (int m = 0; m < q; ++m) { dst.W[m] = 0.0; dst.S[m] = 0.0; dst.Q[m] = 0.0; }
      }
      return;
    }
    dst.G = parent.G - other.G;
    dst.H = std::max(0.0, parent.H - other.H);
    if constexpr (std::is_same_v<AccT, SlopeBinAcc>) {
      for (int m = 0; m < q; ++m) {
        dst.W[m] = parent.W[m] - other.W[m];
        dst.S[m] = parent.S[m] - other.S[m];
        dst.Q[m] = std::max(0.0, parent.Q[m] - other.Q[m]);
      }
    } else {
      (void)q;
    }
  }

  template <typename AccT>
  static inline void sub_acc_inplace(AccT& parent, const AccT& small_acc, int q) noexcept {
    if (small_acc.count == 0) return;
    int64_t rc = std::max<int64_t>(0, parent.count - small_acc.count);
    parent.count = rc;
    if (rc <= 0) {
      parent.G = 0.0;
      parent.H = 0.0;
      if constexpr (std::is_same_v<AccT, SlopeBinAcc>) {
        for (int m = 0; m < q; ++m) { parent.W[m] = 0.0; parent.S[m] = 0.0; parent.Q[m] = 0.0; }
      }
      return;
    }
    parent.G -= small_acc.G;
    parent.H = std::max(0.0, parent.H - small_acc.H);
    if constexpr (std::is_same_v<AccT, SlopeBinAcc>) {
      for (int m = 0; m < q; ++m) {
        parent.W[m] -= small_acc.W[m];
        parent.S[m] -= small_acc.S[m];
        parent.Q[m] = std::max(0.0, parent.Q[m] - small_acc.Q[m]);
      }
    } else {
      (void)q;
    }
  }

  struct SplitEval {
    bool valid = false;
    bool is_cat_split = false;
    bool is_hi_cat = false;
    int feature = -1;
    uint8_t bin_thr = 0;
    uint64_t cat_left_mask = 0ULL;
    std::array<uint64_t, 4> hi_cat_mask = {0ULL, 0ULL, 0ULL, 0ULL};
    bool missing_go_left = true;
    double gain = 0.0;
  };

  struct ColHistLayout {
    std::vector<int> col_nb;
    std::vector<size_t> col_off;
    size_t total_slots = 0;

    void build(const DualFeatureGrid& feature_grid, const std::vector<int>& cols) {
      const int n_c = static_cast<int>(cols.size());
      col_nb.resize(n_c);
      col_off.resize(n_c);
      size_t off = 0;
      for (int ci = 0; ci < n_c; ++ci) {
        int nb = std::min(feature_grid.cols[cols[ci]].n_bins, 254);
        col_nb[ci] = nb;
        col_off[ci] = off;
        off += static_cast<size_t>(nb) + 1u;
      }
      total_slots = off;
    }
  };

  struct NodePrior {
    double b_hat = 0.0;
    double u_hat[kMaxQ] = {0.0};
  };

  struct LocalKnot {
    int col;
    uint8_t bin;
    double gain;
    bool is_cat;
  };

  struct StreamOut {
    Eigen::MatrixXd oob_eta_work;
    Eigen::MatrixXd val_eta_work;
    Eigen::MatrixXd u_oob;
    Eigen::VectorXd tree_std;
    std::vector<LocalKnot> retained_knots;
    int best_rounds = 0;
    double best_oob_loss = 0.0;
    double best_val_loss = 0.0;
    bool non_iid_shift_detected = false;
  };

  static void commit_knots(DualFeatureGrid& feature_grid, const std::vector<LocalKnot>& knots, double weight) {
    if (!(weight > 0.0)) return;
    for (const auto& kn : knots) {
      if (kn.is_cat) {
        feature_grid.mark_feature_gain(kn.col, weight * kn.gain);
      } else {
        feature_grid.mark_split_knot(kn.col, kn.bin, weight * kn.gain);
      }
    }
  }

  void eval_stream_trees(const std::vector<RegimeTree>& trees, const EncodedGrid& grid,
                         const Eigen::MatrixXd* psi_mat,
                         Eigen::MatrixXd& delta_eta_out,
                         Eigen::MatrixXd* u_pool_out,
                         Eigen::VectorXd* tree_std_out) const {
    int N = grid.n_rows;
    delta_eta_out = Eigen::MatrixXd::Zero(N, out_dim);
    if (u_pool_out) *u_pool_out = Eigen::MatrixXd::Zero(N, std::max(1, q_dim));
    if (tree_std_out) *tree_std_out = Eigen::VectorXd::Zero(N);
    if (N <= 0 || trees.empty()) return;

    double fold_scale = 1.0 / static_cast<double>(std::max(1, k_folds));
    double val_scale = (task == TaskType::Regression) ? (y_std * fold_scale) : fold_scale;
    constexpr int kMaxStdFolds = 8;
    std::vector<int> tree_bucket;
    std::vector<std::vector<int>> fold_cls_cnt;
    std::vector<std::vector<std::array<int, 4>>> fold_cls_b_cnt;
    if (tree_std_out) {
      tree_bucket.assign(trees.size(), 0);
      fold_cls_cnt.assign(k_folds, std::vector<int>(out_dim, 0));
      fold_cls_b_cnt.assign(k_folds, std::vector<std::array<int, 4>>(out_dim, std::array<int, 4>{0, 0, 0, 0}));
      for (size_t ti = 0; ti < trees.size(); ++ti) {
        int fd = std::clamp(trees[ti].fold_id, 0, k_folds - 1);
        int col = std::clamp(trees[ti].target_col, 0, out_dim - 1);
        int b = fold_cls_cnt[fd][col] % 4;
        tree_bucket[ti] = b;
        fold_cls_cnt[fd][col]++;
        fold_cls_b_cnt[fd][col][b]++;
      }
    }

    const int kEvalTile = (out_dim > 8) ? 64 : 256;
    const int n_tiles = (N + kEvalTile - 1) / kEvalTile;
    const bool use_psi = (q_dim > 0 && psi_mat != nullptr);
    const size_t n_trees = trees.size();
    const double inv_out_d = 1.0 / static_cast<double>(std::max(1, out_dim));

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_tiles >= 2 && N >= 256)
#endif
    for (int tile = 0; tile < n_tiles; ++tile) {
      int i0 = tile * kEvalTile;
      int i1 = std::min(N, i0 + kEvalTile);
      int t_len = i1 - i0;

      double psi_tile[256][kMaxQ];
      double u_tile[256][kMaxQ];
      if (use_psi) {
        for (int m = 0; m < q_dim; ++m) {
          const double* pm = psi_mat->col(m).data() + i0;
          for (int ii = 0; ii < t_len; ++ii) psi_tile[ii][m] = pm[ii];
        }
      }
      if (u_pool_out && q_dim > 0) {
        for (int ii = 0; ii < t_len; ++ii) {
          for (int m = 0; m < q_dim; ++m) u_tile[ii][m] = 0.0;
        }
      }
      std::vector<double> b_preds;
      const size_t std_stride_row = static_cast<size_t>(kMaxStdFolds) * static_cast<size_t>(out_dim) * 4ULL;
      if (tree_std_out) {
        b_preds.assign(static_cast<size_t>(t_len) * std_stride_row, 0.0);
      }

      double d_buf[256];
      const bool want_u = (u_pool_out && q_dim > 0);
      const bool want_std = (tree_std_out != nullptr);
      const double* psi_ptr = use_psi ? &psi_tile[0][0] : nullptr;
      double* u_ptr = want_u ? &u_tile[0][0] : nullptr;
      for (size_t ti = 0; ti < n_trees; ++ti) {
        const auto& tr = trees[ti];
        double* dst_col = delta_eta_out.col(tr.target_col).data() + i0;
        tr.predict_contig_batch(grid, i0, t_len, psi_ptr, kMaxQ, d_buf, u_ptr, kMaxQ);
        for (int ii = 0; ii < t_len; ++ii) dst_col[ii] += d_buf[ii] * val_scale;
        if (want_std) {
          int fd = std::clamp(tr.fold_id, 0, k_folds - 1);
          if (fd < kMaxStdFolds) {
            int col = std::clamp(tr.target_col, 0, out_dim - 1);
            int tb = tree_bucket[ti];
            const size_t slot_off =
                (static_cast<size_t>(fd) * static_cast<size_t>(out_dim) + static_cast<size_t>(col)) * 4ULL +
                static_cast<size_t>(tb);
            for (int ii = 0; ii < t_len; ++ii) {
              b_preds[static_cast<size_t>(ii) * std_stride_row + slot_off] += d_buf[ii];
            }
          }
        }
      }

      if (u_pool_out && q_dim > 0) {
        double u_sc = fold_scale * inv_out_d;
        for (int m = 0; m < q_dim; ++m) {
          double* um = u_pool_out->col(m).data() + i0;
          for (int ii = 0; ii < t_len; ++ii) um[ii] = u_tile[ii][m] * u_sc;
        }
      }
      if (tree_std_out) {
        for (int ii = 0; ii < t_len; ++ii) {
          double cls_var_sum = 0.0;
          int n_act_cls = 0;
          const size_t base_bp = static_cast<size_t>(ii) * std_stride_row;
          for (int c = 0; c < out_dim; ++c) {
            double sd_sum = 0.0;
            int n_sd_folds = 0;
            for (int fd = 0; fd < k_folds && fd < kMaxStdFolds; ++fd) {
              if (fold_cls_cnt[fd][c] < 2) continue;
              double est[4];
              int nb = 0;
              const size_t base_fc = base_bp +
                  (static_cast<size_t>(fd) * static_cast<size_t>(out_dim) + static_cast<size_t>(c)) * 4ULL;
              for (int b = 0; b < 4; ++b) {
                if (fold_cls_b_cnt[fd][c][b] > 0) {
                  est[nb++] = b_preds[base_fc + b] *
                              (static_cast<double>(fold_cls_cnt[fd][c]) / static_cast<double>(fold_cls_b_cnt[fd][c][b]));
                }
              }
              if (nb >= 2) {
                double mean_b = 0.0;
                for (int b = 0; b < nb; ++b) mean_b += est[b];
                mean_b /= static_cast<double>(nb);
                double ss = 0.0;
                for (int b = 0; b < nb; ++b) {
                  double d = est[b] - mean_b;
                  ss += d * d;
                }
                sd_sum += std::sqrt(ss / static_cast<double>(nb));
                n_sd_folds++;
              }
            }
            if (n_sd_folds > 0) {
              double sd_c = sd_sum / static_cast<double>(n_sd_folds);
              cls_var_sum += sd_c * sd_c;
              n_act_cls++;
            }
          }
          (*tree_std_out)(i0 + ii) = (n_act_cls > 0) ? std::sqrt(cls_var_sum / static_cast<double>(n_act_cls)) : 0.0;
        }
      }
    }
  }

  std::vector<StreamOut> fit_streams(DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                                     const std::vector<double>& y_work,
                                     const std::vector<const Eigen::MatrixXd*>& bases,
                                     const std::vector<int>& seeds,
                                     const Eigen::MatrixXd* psi_mat,
                                     const std::vector<std::vector<RegimeTree>*>& out_trees_ptrs,
                                     const std::vector<const char*>& stream_names,
                                     const std::vector<int>& row_fold,
                                     int K_act,
                                     const double* sample_weight = nullptr,
                                     const ExternalValData* ext_val = nullptr,
                                     const std::vector<double>* y_val_work = nullptr,
                                     const std::vector<const Eigen::MatrixXd*>* val_bases = nullptr) {
    const int n_streams = static_cast<int>(bases.size());
    const int N = grid.n_rows;
    const int D = grid.n_cols;
    const bool has_ext_val = (ext_val != nullptr && ext_val->grid != nullptr &&
                              y_val_work != nullptr && val_bases != nullptr &&
                              static_cast<int>(val_bases->size()) == n_streams && ext_val->n >= 16);
    const int n_val = has_ext_val ? ext_val->n : 0;

    std::vector<std::vector<int>> train_rows_fold(K_act);
    std::vector<int> eval_rows;
    if (K_act < k_folds) eval_rows.reserve(N);
    for (int i = 0; i < N; ++i) {
      int rf = row_fold[i];
      if (K_act < k_folds && rf < K_act) eval_rows.push_back(i);
      for (int fd = 0; fd < K_act; ++fd) {
        if (fd != rf) train_rows_fold[fd].push_back(i);
      }
    }
    const int N_ev = (K_act < k_folds) ? static_cast<int>(eval_rows.size()) : N;
    std::vector<double> y_ev, sw_ev;
    if (K_act < k_folds) {
      y_ev.resize(N_ev);
      if (sample_weight) sw_ev.resize(N_ev);
      for (int k = 0; k < N_ev; ++k) {
        int r = eval_rows[k];
        y_ev[k] = y_work[r];
        if (sample_weight) sw_ev[k] = sample_weight[r];
      }
    }
    const double* y_ev_ptr = (K_act < k_folds) ? y_ev.data() : y_work.data();
    const double* sw_ev_ptr = (K_act < k_folds) ? (sample_weight ? sw_ev.data() : nullptr) : sample_weight;

    std::vector<double> psi_rm;
    std::vector<double> psi_rm_B;
    std::vector<double> val_psi_rm;
    std::vector<double> val_psi_rm_B;
    const bool use_psi = (q_dim > 0 && psi_mat != nullptr);
    const bool use_val_psi = (has_ext_val && use_psi && ext_val->psi_mat != nullptr && ext_val->psi_mat->rows() == n_val);
    if (use_psi) {
      psi_rm.resize(static_cast<size_t>(N) * static_cast<size_t>(q_dim));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 2048)
#endif
      for (int i = 0; i < N; ++i) {
        double* dst = psi_rm.data() + static_cast<size_t>(i) * q_dim;
        for (int m = 0; m < q_dim; ++m) dst[m] = (*psi_mat)(i, m);
      }
      if (dual_stream_active && n_streams >= 2 && q_dim >= 2) {
        psi_rm_B = psi_rm;
        for (int i = 0; i < N; ++i) {
          psi_rm_B[static_cast<size_t>(i) * q_dim] = 0.0;
        }
      }
      if (use_val_psi) {
        val_psi_rm.resize(static_cast<size_t>(n_val) * static_cast<size_t>(q_dim));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_val >= 2048)
#endif
        for (int i = 0; i < n_val; ++i) {
          double* dst = val_psi_rm.data() + static_cast<size_t>(i) * q_dim;
          for (int m = 0; m < q_dim; ++m) dst[m] = (*ext_val->psi_mat)(i, m);
        }
        if (dual_stream_active && n_streams >= 2 && q_dim >= 2) {
          val_psi_rm_B = val_psi_rm;
          for (int i = 0; i < n_val; ++i) {
            val_psi_rm_B[static_cast<size_t>(i) * q_dim] = 0.0;
          }
        }
      }
    }

    int eff_max_depth = cfg.max_depth;
    int eff_max_leaves = std::min(cfg.max_leaves, std::max(4, N / 2));
    double tn_mc = std::clamp((std::log(static_cast<double>(std::max(16, N))) - std::log(300.0)) /
                              (std::log(150000.0) - std::log(300.0)),
                              0.0, 1.0);
    int min_child_cnt = (cfg.min_child_cnt > 0)
                            ? cfg.min_child_cnt
                            : std::clamp(static_cast<int>(std::lround(3.0 * std::pow(7.0, tn_mc * tn_mc))), 2, 24);

    math::TSRefContext ts_ctx;
    math::TSRefContext val_ts_ctx;
    if (cfg.use_ts_refinement && task != TaskType::Regression) {
      ts_ctx.init(task, N_ev, out_dim, y_ev_ptr, 1.0, sw_ev_ptr);
      if (has_ext_val) {
        val_ts_ctx.init(task, n_val, out_dim, y_val_work->data(), 1.0, nullptr);
      }
    }
    auto compact_eta_ev = [&](const Eigen::MatrixXd& mat) -> Eigen::MatrixXd {
      if (K_act == k_folds) return mat;
      Eigen::MatrixXd out(N_ev, out_dim);
      for (int k = 0; k < N_ev; ++k) out.row(k) = mat.row(eval_rows[k]);
      return out;
    };
    auto eval_stream_oob = [&](const Eigen::MatrixXd& eta_full, double* ts_beta, double* raw_loss) -> double {
      if (K_act == k_folds) {
        return eval_oob_loss(N, eta_full.data(), y_work.data(), &ts_ctx, ts_beta, raw_loss, sample_weight);
      }
      Eigen::MatrixXd eta_ev = compact_eta_ev(eta_full);
      return eval_oob_loss(N_ev, eta_ev.data(), y_ev_ptr, &ts_ctx, ts_beta, raw_loss, sw_ev_ptr);
    };

    struct StreamState {
      bool active = true;
      bool in_cooldown = false;
      bool use_ext_val_es = false;
      int cooldown_left = 0;
      double lr_scale = 1.0;
      std::vector<Eigen::MatrixXd> eta_fold;
      Eigen::MatrixXd oob_eta_work;
      Eigen::MatrixXd val_eta_work;
      double best_loss = 0.0;
      double best_raw_loss = 0.0;
      double prev_ts_beta = 1.0;
      int best_round = 0;
      size_t best_tree_count = 0;
      size_t best_knot_count = 0;
      std::vector<LocalKnot> all_knots;
      Eigen::MatrixXd best_oob_work;
      Eigen::MatrixXd best_val_work;
      int stale_rounds = 0;
      // Independent external-val tracker (used to detect non-IID shift & promote val checkpoint)
      double init_oob_loss = 0.0;
      double init_oob_ts_beta = 1.0;
      double init_val_ts_beta = 1.0;
      double val_best_loss = 0.0;
      double val_prev_ts_beta = 1.0;
      double val_best_ts_beta = 1.0;
      double oob_at_val_best_loss = 0.0;
      double oob_at_val_best_ts_beta = 1.0;
      int val_best_round = 0;
      size_t val_best_tree_count = 0;
      size_t val_best_knot_count = 0;
      Eigen::MatrixXd val_best_oob_work;
      Eigen::MatrixXd val_best_eta_work;
      int val_stale_rounds = 0;
      int diverge_hits = 0;
      int stall_hits = 0;
      int transfer_hits = 0;
      std::vector<std::vector<int>> fold_col_cand;
      std::vector<std::vector<int>> fold_pool;
      std::vector<std::vector<int>> fold_sub_idx;
      std::vector<Eigen::MatrixXd> grad_sub;
      std::vector<Eigen::MatrixXd> hes_sub;
    };

    std::vector<StreamState> S(n_streams);
    for (int s = 0; s < n_streams; ++s) {
      out_trees_ptrs[s]->clear();
      S[s].active = true;
      S[s].use_ext_val_es = has_ext_val && ext_val->force_val_es;
      S[s].eta_fold.assign(K_act, *bases[s]);
      S[s].oob_eta_work = *bases[s];
      S[s].prev_ts_beta = 1.0;
      double init_oob_loss = eval_stream_oob(S[s].oob_eta_work, &S[s].prev_ts_beta, &S[s].best_raw_loss);
      S[s].init_oob_loss = init_oob_loss;
      S[s].init_oob_ts_beta = S[s].prev_ts_beta;
      S[s].best_oob_work = S[s].oob_eta_work;
      if (has_ext_val) {
        S[s].val_eta_work = *(*val_bases)[s];
        S[s].best_val_work = S[s].val_eta_work;
        S[s].val_prev_ts_beta = 1.0;
        S[s].val_best_loss = eval_oob_loss(n_val, S[s].val_eta_work.data(), y_val_work->data(),
                                           &val_ts_ctx, &S[s].val_prev_ts_beta, nullptr, nullptr);
        S[s].init_val_ts_beta = S[s].val_prev_ts_beta;
        S[s].val_best_ts_beta = S[s].val_prev_ts_beta;
        S[s].oob_at_val_best_loss = init_oob_loss;
        S[s].oob_at_val_best_ts_beta = S[s].prev_ts_beta;
        S[s].val_best_oob_work = S[s].oob_eta_work;
        S[s].val_best_eta_work = S[s].val_eta_work;
        S[s].diverge_hits = 0;
        S[s].stall_hits = 0;
        S[s].transfer_hits = 0;
      }
      S[s].best_loss = S[s].use_ext_val_es ? S[s].val_best_loss : init_oob_loss;
      S[s].fold_col_cand.resize(K_act);
      S[s].fold_pool = train_rows_fold;
      S[s].fold_sub_idx.resize(K_act);
      S[s].grad_sub.resize(K_act);
      S[s].hes_sub.resize(K_act);
    }

    auto to_raw_metric = [&](double l) -> double {
      return (task == TaskType::Regression) ? (std::sqrt(std::max(0.0, 2.0 * l)) * y_std) : l;
    };
    const bool use_ts = (cfg.use_ts_refinement && task != TaskType::Regression);
    const char* metric_lbl = math::loss_metric_name(task, use_ts);

    struct TreeWork { int s; int f; int c; int take; };
    const bool has_row_cap = (cfg.max_subsample_rows > 0);
    const int cap_sub = has_row_cap ? std::max(16, cfg.max_subsample_rows) : std::numeric_limits<int>::max();
    std::vector<TreeFitScratch> tree_scratches(static_cast<size_t>(n_streams) * K_act * out_dim);

    const int cooldown_cap = cfg.enable_cooldown
                                 ? ((N >= 250000) ? 80 : std::min(200, std::max(30, cfg.n_rounds / 5)))
                                 : 0;
    const int total_max_rnd = cfg.n_rounds + cooldown_cap;
    for (int rnd = 0; rnd < total_max_rnd; ++rnd) {
      if (cfg.has_deadline && rnd > 0 && std::chrono::steady_clock::now() >= cfg.deadline) break;
      double round_lr_scale = 1.0;
      if (cfg.lr_decay_floor < 0.999 && cfg.n_rounds > 1) {
        if (rnd >= cfg.n_rounds) {
          round_lr_scale = cfg.lr_decay_floor;
        } else {
          double prog = static_cast<double>(rnd) / static_cast<double>(cfg.n_rounds - 1);
          round_lr_scale = cfg.lr_decay_floor + (1.0 - cfg.lr_decay_floor) * 0.5 * (1.0 + std::cos(math::kPi * prog));
        }
      }
      bool any_active = false;
      std::vector<TreeWork> gh_jobs;
      std::vector<TreeWork> tree_jobs;
      int m_try = std::max(1, static_cast<int>(std::ceil(cfg.colsample * D)));
      if (D > 1024) {
        int wide_cap = std::max(512, std::min(1024, static_cast<int>(std::ceil(12.0 * std::sqrt(static_cast<double>(D))))));
        m_try = std::min(m_try, wide_cap);
      }

      for (int s = 0; s < n_streams; ++s) {
        if (!S[s].active) continue;
        any_active = true;

        for (int fd = 0; fd < K_act; ++fd) {
          if (m_try < D) {
            std::vector<int> all_cols(D);
            std::iota(all_cols.begin(), all_cols.end(), 0);
            uint64_t col_seed = math::splitmix64(
                (static_cast<uint64_t>(static_cast<uint32_t>(seeds[s])) << 32) ^
                (static_cast<uint64_t>(rnd) << 12) ^ (static_cast<uint64_t>(fd) * 2654435761ULL) ^
                0xa5a5a5a5a5a5a5a5ULL);
            for (int u = 0; u < m_try; ++u) {
              col_seed = math::splitmix64(col_seed);
              int pick = u + static_cast<int>(math::lemire_range(col_seed, static_cast<uint32_t>(D - u)));
              std::swap(all_cols[u], all_cols[pick]);
            }
            S[s].fold_col_cand[fd].assign(all_cols.begin(), all_cols.begin() + m_try);
          } else {
            S[s].fold_col_cand[fd].resize(D);
            std::iota(S[s].fold_col_cand[fd].begin(), S[s].fold_col_cand[fd].end(), 0);
          }

          const auto& pool = S[s].fold_pool[fd];
          const int pool_n = static_cast<int>(pool.size());
          int take = pool_n;
          if ((cfg.subsample < 0.999 && pool_n > 32) || (has_row_cap && pool_n > cap_sub)) {
            take = std::max(16, static_cast<int>(std::ceil(cfg.subsample * pool_n)));
            take = std::min({take, cap_sub, pool_n});
          }
          if (pool_n > 0 && take > 0) {
            gh_jobs.push_back(TreeWork{s, fd, 0, take});
            for (int c = 0; c < out_dim; ++c) {
              tree_jobs.push_back(TreeWork{s, fd, c, take});
            }
          } else {
            S[s].fold_sub_idx[fd].clear();
          }
        }
      }
      if (!any_active) break;

      const int n_gh = static_cast<int>(gh_jobs.size());
      int max_sub_rows = 0;
      for (int gi = 0; gi < n_gh; ++gi) {
        if (gh_jobs[gi].take > max_sub_rows) max_sub_rows = gh_jobs[gi].take;
      }
      const int n_jobs = static_cast<int>(tree_jobs.size());
#ifdef _OPENMP
      const int max_thr = omp_get_max_threads();
      // Keep 2-level task pool strictly within P-core budget (<= 8 threads on Apple Silicon)
      // to avoid E-core stragglers stalling #pragma omp taskwait barriers while keeping all folds concurrent.
      const int p_cap = (max_thr > 8) ? 8 : max_thr;
      const int inner_threads =
          (N >= 200 && p_cap >= 2 && max_sub_rows >= 8192 && n_jobs <= 4 && p_cap >= 2 * std::max(1, n_jobs))
              ? std::min(2, p_cap / std::max(1, n_jobs))
              : 1;
      const bool use_task_pool = (inner_threads > 1);
      const int pool_thr = use_task_pool ? std::min(p_cap, n_jobs * inner_threads) : max_thr;
#else
      const bool use_task_pool = false;
      const int inner_threads = 1;
      const int pool_thr = 1;
#endif

      // Parallel Floyd O(min(take, drop)) bitset subsampling (sorted ascending with zero std::sort!)
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_gh >= 2 && N >= 200)
#endif
      for (int gi = 0; gi < n_gh; ++gi) {
        int s = gh_jobs[gi].s;
        int f = gh_jobs[gi].f;
        int take = gh_jobs[gi].take;
        const auto& pool = S[s].fold_pool[f];
        const int pool_n = static_cast<int>(pool.size());
        auto& sub_idx = S[s].fold_sub_idx[f];
        if (take >= pool_n) {
          sub_idx = pool;
        } else {
          sub_idx.resize(take);
          const int drop = pool_n - take;
          const bool sample_drop = (drop < take);
          const int k_pick = sample_drop ? drop : take;
          const int n_words = (pool_n + 63) >> 6;
          std::vector<uint64_t> bits(n_words, 0ULL);
          uint64_t rng_st = math::splitmix64(
              (static_cast<uint64_t>(static_cast<uint32_t>(seeds[s])) << 32) ^
              (static_cast<uint64_t>(rnd) << 8) ^ static_cast<uint64_t>(f) ^ 0x9e3779b97f4a7c15ULL);
          for (int j = pool_n - k_pick; j < pool_n; ++j) {
            rng_st = math::splitmix64(rng_st);
            uint32_t pos = math::lemire_range(rng_st, static_cast<uint32_t>(j + 1));
            int pick = ((bits[pos >> 6] >> (pos & 63)) & 1ULL) ? j : static_cast<int>(pos);
            bits[pick >> 6] |= (1ULL << (pick & 63));
          }
          int out_k = 0;
          if (sample_drop) {
            for (int wi = 0; wi < n_words; ++wi) {
              int base_i = wi << 6;
              int rem = std::min(64, pool_n - base_i);
              uint64_t valid_mask = (rem == 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
              uint64_t w = (~bits[wi]) & valid_mask;
              while (w != 0ULL) {
                int bit = std::countr_zero(w);
                sub_idx[out_k++] = pool[base_i + bit];
                w &= (w - 1ULL);
              }
            }
          } else {
            for (int wi = 0; wi < n_words; ++wi) {
              int base_i = wi << 6;
              uint64_t w = bits[wi];
              while (w != 0ULL) {
                int bit = std::countr_zero(w);
                sub_idx[out_k++] = pool[base_i + bit];
                w &= (w - 1ULL);
              }
            }
          }
        }
        S[s].grad_sub[f].resize(take, out_dim);
        S[s].hes_sub[f].resize(take, out_dim);
      }

      // Chunk-parallel vectorized gradient/hessian pass saturating all threads
      constexpr int kGhChunk = 4096;
      std::vector<std::pair<int, int>> gh_chunks;
      for (int gi = 0; gi < n_gh; ++gi) {
        int m = gh_jobs[gi].take;
        for (int off = 0; off < m; off += kGhChunk) {
          gh_chunks.emplace_back(gi, off);
        }
      }
      const int n_gh_chunks = static_cast<int>(gh_chunks.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_gh_chunks >= 2 && N >= 512)
#endif
      for (int ci_gh = 0; ci_gh < n_gh_chunks; ++ci_gh) {
        int gi = gh_chunks[ci_gh].first;
        int off = gh_chunks[ci_gh].second;
        int s = gh_jobs[gi].s;
        int f = gh_jobs[gi].f;
        int m = gh_jobs[gi].take;
        math::compute_gradients_hessians_indexed_range(
            task, N, out_dim, S[s].fold_sub_idx[f], off, std::min(m, off + kGhChunk),
            S[s].eta_fold[f].data(), y_work.data(),
            S[s].grad_sub[f].data(), S[s].hes_sub[f].data(), 0.0, sample_weight);
      }

      std::vector<RegimeTree> job_trees(n_jobs);
      std::vector<std::vector<LocalKnot>> job_knots(n_jobs);
      const bool has_sw = (sample_weight != nullptr);

      // Phase 1: Fit all active folds/streams concurrently via 2-level OpenMP task pool
      // (never serializes folds; spare threads cooperatively split large-node histograms >= 16k rows)
      auto run_tree_job = [&](int ji) {
        int s = tree_jobs[ji].s;
        int fd = tree_jobs[ji].f;
        int c = tree_jobs[ji].c;
        const auto& sub_idx = S[s].fold_sub_idx[fd];
        const auto& col_cand = S[s].fold_col_cand[fd];
        const double* gc = S[s].grad_sub[fd].col(c).data();
        const double* hc = S[s].hes_sub[fd].col(c).data();
        const double* psi_s = use_psi ? ((s == 1 && !psi_rm_B.empty()) ? psi_rm_B.data() : psi_rm.data()) : nullptr;

        RegimeTree& tree = job_trees[ji];
        tree.oblivious = cfg.oblivious;
        tree.q_dim = q_dim;
        tree.fold_id = fd;
        tree.target_col = c;

        std::vector<SplitKnot> raw_knots;
        double eff_lr_scale = round_lr_scale * S[s].lr_scale *
                              ((task == TaskType::Multiclass && out_dim >= 2)
                                   ? (static_cast<double>(out_dim - 1) / static_cast<double>(out_dim))
                                   : 1.0);
        uint64_t tree_seed = (static_cast<uint64_t>(static_cast<uint32_t>(seeds[s])) << 32) ^
                             (static_cast<uint64_t>(rnd) << 12) ^
                             (static_cast<uint64_t>(fd) << 4) ^
                             static_cast<uint64_t>(c);
        if (cfg.oblivious) {
          fit_oblivious_tree(feature_grid, grid, sub_idx, col_cand, gc, hc, psi_s,
                             eff_max_depth, min_child_cnt, tree, raw_knots, eff_lr_scale,
                             inner_threads, &tree_scratches[ji], has_sw);
        } else {
          fit_adaptive_tree(feature_grid, grid, sub_idx, col_cand, gc, hc, psi_s,
                            eff_max_depth, eff_max_leaves, min_child_cnt, tree, raw_knots, eff_lr_scale,
                            inner_threads, &tree_scratches[ji], has_sw, tree_seed);
        }
        job_knots[ji].reserve(raw_knots.size());
        for (const auto& kn : raw_knots) {
          job_knots[ji].push_back(LocalKnot{kn.col, kn.bin, kn.gain_score, kn.is_cat});
        }
      };

      if (use_task_pool) {
#ifdef _OPENMP
#pragma omp parallel num_threads(pool_thr)
        {
#pragma omp single
          {
            for (int ji = 0; ji < n_jobs; ++ji) {
#pragma omp task firstprivate(ji) shared(run_tree_job) if (n_jobs >= 2)
              {
                run_tree_job(ji);
              }
            }
#pragma omp taskwait
          }
        }
#endif
      } else {
        (void)pool_thr;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_jobs >= 2 && N >= 200)
#endif
        for (int ji = 0; ji < n_jobs; ++ji) {
          run_tree_job(ji);
        }
      }

      // Phase 2: Score all fitted trees grouped by (s, c) across row chunks (zero false sharing on oob_eta_work)
      struct SCGroup {
        int s = 0;
        int c = 0;
        std::vector<int> jis;
      };
      std::vector<SCGroup> sc_groups;
      sc_groups.reserve(static_cast<size_t>(n_streams * out_dim));
      for (int ji = 0; ji < n_jobs; ++ji) {
        int s = tree_jobs[ji].s;
        int c = tree_jobs[ji].c;
        int g_idx = -1;
        for (int g = 0; g < static_cast<int>(sc_groups.size()); ++g) {
          if (sc_groups[g].s == s && sc_groups[g].c == c) {
            g_idx = g;
            break;
          }
        }
        if (g_idx < 0) {
          g_idx = static_cast<int>(sc_groups.size());
          sc_groups.push_back(SCGroup{s, c, {}});
        }
        sc_groups[g_idx].jis.push_back(ji);
      }
      constexpr int kPredChunk = 4096;
      const int n_chunks = std::max(1, (N + kPredChunk - 1) / kPredChunk);
      const int n_groups = static_cast<int>(sc_groups.size());
      const int n_pred_tasks = n_groups * n_chunks;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2) if (n_pred_tasks >= 2 && N >= 200)
#endif
      for (int pt = 0; pt < n_pred_tasks; ++pt) {
        int gi = pt / n_chunks;
        int ch = pt % n_chunks;
        int i0 = ch * kPredChunk;
        int i1 = std::min(N, i0 + kPredChunk);
        const SCGroup& grp = sc_groups[gi];
        int s = grp.s;
        int c = grp.c;
        double* oob_c = S[s].oob_eta_work.col(c).data();
        const double* psi_s = use_psi ? ((s == 1 && !psi_rm_B.empty()) ? psi_rm_B.data() : psi_rm.data()) : nullptr;

        double d_buf[256];
        for (int ji : grp.jis) {
          int fd = tree_jobs[ji].f;
          const RegimeTree& tree = job_trees[ji];
          double* eta_c = S[s].eta_fold[fd].col(c).data();
          for (int b0 = i0; b0 < i1; b0 += 256) {
            int blen = std::min(256, i1 - b0);
            const double* psi_b = psi_s ? (psi_s + static_cast<size_t>(b0) * q_dim) : nullptr;
            tree.predict_contig_batch(grid, b0, blen, psi_b, q_dim, d_buf);
            for (int k = 0; k < blen; ++k) {
              int i = b0 + k;
              double dval = d_buf[k];
              eta_c[i] += dval;
              if (row_fold[i] == fd) {
                oob_c[i] += dval;
              }
            }
          }
        }
      }

      if (has_ext_val) {
        const double inv_kf = 1.0 / static_cast<double>(K_act);
        const int n_vchunks = std::max(1, (n_val + kPredChunk - 1) / kPredChunk);
        const int n_vtasks = n_groups * n_vchunks;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2) if (n_vtasks >= 2 && n_val >= 200)
#endif
        for (int pt = 0; pt < n_vtasks; ++pt) {
          int gi = pt / n_vchunks;
          int ch = pt % n_vchunks;
          int i0 = ch * kPredChunk;
          int i1 = std::min(n_val, i0 + kPredChunk);
          const SCGroup& grp = sc_groups[gi];
          int s = grp.s;
          int c = grp.c;
          double* val_c = S[s].val_eta_work.col(c).data();
          const double* vpsi_s = use_val_psi ? ((s == 1 && !val_psi_rm_B.empty()) ? val_psi_rm_B.data() : val_psi_rm.data()) : nullptr;
          double d_buf[256];
          for (int ji : grp.jis) {
            const RegimeTree& tree = job_trees[ji];
            for (int b0 = i0; b0 < i1; b0 += 256) {
              int blen = std::min(256, i1 - b0);
              const double* psi_b = vpsi_s ? (vpsi_s + static_cast<size_t>(b0) * q_dim) : nullptr;
              tree.predict_contig_batch(*ext_val->grid, b0, blen, psi_b, q_dim, d_buf);
              for (int k = 0; k < blen; ++k) {
                val_c[b0 + k] += inv_kf * d_buf[k];
              }
            }
          }
        }
      }

      for (int ji = 0; ji < n_jobs; ++ji) {
        int s = tree_jobs[ji].s;
        for (const auto& kn : job_knots[ji]) {
          S[s].all_knots.push_back(kn);
        }
        out_trees_ptrs[s]->push_back(std::move(job_trees[ji]));
      }

      for (int s = 0; s < n_streams; ++s) {
        if (!S[s].active) continue;
        const char* s_lbl = (s < static_cast<int>(stream_names.size())) ? stream_names[s] : "Residual";
        int cur_rnd = rnd + 1;
        bool is_single_refine = (n_streams == 1 && !dual_stream_active);
        int eff_patience = (is_single_refine && S[s].best_round == 0)
                               ? std::min(cfg.patience, 6)
                               : cfg.patience;

        double raw_loss = 0.0;
        double oob_loss = eval_stream_oob(S[s].oob_eta_work, &S[s].prev_ts_beta, &raw_loss);
        double val_loss = oob_loss;
        if (has_ext_val) {
          val_loss = eval_oob_loss(n_val, S[s].val_eta_work.data(), y_val_work->data(),
                                   &val_ts_ctx, &S[s].val_prev_ts_beta, nullptr, nullptr);
          double veps = std::max(1e-12, 1e-6 * std::abs(S[s].val_best_loss));
          if (std::isfinite(val_loss) && (val_loss < S[s].val_best_loss - veps)) {
            S[s].val_best_loss = val_loss;
            S[s].val_best_ts_beta = S[s].val_prev_ts_beta;
            S[s].oob_at_val_best_loss = oob_loss;
            S[s].oob_at_val_best_ts_beta = S[s].prev_ts_beta;
            S[s].val_best_round = static_cast<int>(out_trees_ptrs[s]->size()) / std::max(1, K_act * out_dim);
            S[s].val_best_tree_count = out_trees_ptrs[s]->size();
            S[s].val_best_knot_count = S[s].all_knots.size();
            S[s].val_best_oob_work = S[s].oob_eta_work;
            S[s].val_best_eta_work = S[s].val_eta_work;
            S[s].val_stale_rounds = 0;
            S[s].diverge_hits = 0;
            S[s].stall_hits = 0;
            S[s].transfer_hits = 0;
          } else {
            S[s].val_stale_rounds++;
          }
          // Auto-detect non-IID group/temporal leakage via paired-t divergence, OOB-vs-ExtVal stall, and transfer-gap test
          if (!S[s].use_ext_val_es && cur_rnd >= 20 && n_val >= 48) {
            double oob_d = to_raw_metric(oob_loss);
            double val_d = to_raw_metric(val_loss);
            double val_best_d = to_raw_metric(S[s].val_best_loss);
            double oob_at_vb_d = to_raw_metric(S[s].oob_at_val_best_loss);

            double t_val_worse = 0.0;
            double t_oob_better = 0.0;
            double z_transfer = 0.0;
            bool diverge_now = false;
            bool stall_now = false;
            bool transfer_now = false;
            // Guard against OOB pessimism (e.g. grouped spatial CV where ExtVal is strictly better than OOB)
            const bool oob_not_pessimistic = std::isfinite(oob_d) && std::isfinite(val_d) &&
                                             (val_d > 1e-12) && (oob_d <= val_d * 1.05);
            int min_stale = std::max(4, eff_patience / 3);
            if (oob_not_pessimistic && S[s].val_stale_rounds >= min_stale && std::isfinite(val_best_d)) {
              Eigen::MatrixXd vbo_ev = compact_eta_ev(S[s].val_best_oob_work);
              Eigen::MatrixXd cur_ev = compact_eta_ev(S[s].oob_eta_work);
              math::PairedOOFResult pr_oob = math::eval_paired_oof_improvement(
                  task, N_ev, out_dim, vbo_ev.data(), cur_ev.data(),
                  y_ev_ptr, S[s].oob_at_val_best_ts_beta, S[s].prev_ts_beta, sw_ev_ptr);
              t_oob_better = pr_oob.t_stat;

              if (std::isfinite(t_oob_better) && pr_oob.mean_d > 0.0 && t_oob_better >= 2.0) {
                math::PairedOOFResult pr_val = math::eval_paired_oof_improvement(
                    task, n_val, out_dim, S[s].val_best_eta_work.data(), S[s].val_eta_work.data(),
                    y_val_work->data(), S[s].val_best_ts_beta, S[s].val_prev_ts_beta, nullptr);
                t_val_worse = -pr_val.t_stat;

                // Trigger 1: ExtVal gets statistically significantly worse while OOB improves
                // (sequential-testing adjusted t thresholds and >=1.5% relative degradation)
                double t_val_thr = (n_val < 128) ? 3.8 : ((n_val < 300) ? 3.4 : ((n_val < 1000) ? 3.0 : 2.7));
                diverge_now = (val_best_d > 1e-9) && (val_d > val_best_d * 1.015) &&
                              std::isfinite(t_val_worse) && (pr_val.mean_d < 0.0) && (t_val_worse >= t_val_thr);

                // Trigger 2: OOB keeps dropping substantially while ExtVal stalls/degrades
                const double stall_oob_ratio = (n_val < 200) ? 0.88 : 0.94;
                const double stall_t_oob = (n_val < 200) ? 4.5 : 3.5;
                if (n_val >= 128 && S[s].val_stale_rounds >= std::max(6, eff_patience / 2) &&
                    S[s].stale_rounds < std::max(3, eff_patience / 2) &&
                    oob_at_vb_d > 1e-9 && oob_d < stall_oob_ratio * oob_at_vb_d && t_oob_better >= stall_t_oob) {
                  const bool strong_stall_div = (oob_d < 0.88 * oob_at_vb_d && t_oob_better >= 5.0 &&
                                                 std::isfinite(t_val_worse) && pr_val.mean_d < 0.0 && t_val_worse >= 1.65);
                  const bool val_degrading = (std::isfinite(t_val_worse) && pr_val.mean_d < 0.0 && t_val_worse >= 1.5);
                  stall_now = (strong_stall_div || val_degrading);
                }
              }
            }
            // Trigger 3: Cumulative transfer-gap since round 0 (outlier-invariant & immune to val_best tick resets)
            const double tr_oob_ratio = (n_val < 128) ? 0.80 : 0.85;
            const double tr_z_thr = (n_val < 128) ? 3.8 : ((n_val < 200) ? 3.4 : 3.0);
            if (oob_not_pessimistic && n_val >= 48 && S[s].val_stale_rounds >= std::max(3, eff_patience / 4) &&
                S[s].init_oob_loss > 1e-12 && std::isfinite(oob_loss) &&
                oob_loss < tr_oob_ratio * S[s].init_oob_loss) {
              Eigen::MatrixXd base_ev = compact_eta_ev(*bases[s]);
              Eigen::MatrixXd cur_ev = compact_eta_ev(S[s].oob_eta_work);
              math::PairedOOFResult pr_oob_init = math::eval_paired_oof_improvement(
                  task, N_ev, out_dim, base_ev.data(), cur_ev.data(),
                  y_ev_ptr, S[s].init_oob_ts_beta, S[s].prev_ts_beta, sw_ev_ptr);
              if (std::isfinite(pr_oob_init.t_stat) && pr_oob_init.mean_d > 0.0 && pr_oob_init.t_stat >= 4.0) {
                math::PairedOOFResult pr_val_init = math::eval_paired_oof_improvement(
                    task, n_val, out_dim, (*val_bases)[s]->data(), S[s].val_eta_work.data(),
                    y_val_work->data(), S[s].init_val_ts_beta, S[s].val_prev_ts_beta, nullptr);
                double se_diff = std::hypot(pr_oob_init.raw_se, pr_val_init.raw_se);
                z_transfer = (se_diff > 1e-12) ? ((pr_oob_init.mean_d - pr_val_init.mean_d) / se_diff) : 0.0;
                transfer_now = std::isfinite(pr_val_init.mean_d) && std::isfinite(z_transfer) &&
                               (pr_val_init.mean_d < 0.40 * pr_oob_init.mean_d) &&
                               (z_transfer >= tr_z_thr);
              }
            }
            S[s].diverge_hits = diverge_now ? (S[s].diverge_hits + 1) : 0;
            S[s].stall_hits = stall_now ? (S[s].stall_hits + 1) : 0;
            S[s].transfer_hits = transfer_now ? (S[s].transfer_hits + 1) : 0;
            bool diverge_shift = (S[s].diverge_hits >= 3);
            bool stall_shift = (S[s].stall_hits >= 3);
            bool transfer_shift = (S[s].transfer_hits >= 2);

            if (diverge_shift || stall_shift || transfer_shift) {
              S[s].use_ext_val_es = true;
              S[s].best_loss = S[s].val_best_loss;
              S[s].best_round = S[s].val_best_round;
              S[s].best_tree_count = S[s].val_best_tree_count;
              S[s].best_knot_count = S[s].val_best_knot_count;
              S[s].best_oob_work = S[s].val_best_oob_work;
              S[s].best_val_work = S[s].val_best_eta_work;
              S[s].stale_rounds = S[s].val_stale_rounds;
              if (cfg.verbose >= 1) {
                const char* reason = diverge_shift ? "diverge" : (stall_shift ? "oob-stall" : "transfer-gap");
                math::log_line(cfg.log_fn,
                               "      [%s | %s] Non-IID shift (%s) at rnd %d (OOB %s=%.6f vs %.6f@best, ExtVal=%.6f, t_val=%+.2f, t_oob=%+.2f, z_tr=%.2f) -> switching ES to ExtVal (best_rnd=%d)\n",
                               cfg.log_label, s_lbl, reason, cur_rnd, metric_lbl,
                               oob_d, oob_at_vb_d, val_d, t_val_worse, t_oob_better, z_transfer, S[s].best_round);
              }
              if (n_streams > 1) {
                for (int os = 0; os < n_streams; ++os) {
                  if (os != s && S[os].active && !S[os].use_ext_val_es && !S[os].in_cooldown) {
                    S[os].use_ext_val_es = true;
                    S[os].best_loss = S[os].val_best_loss;
                    S[os].best_round = S[os].val_best_round;
                    S[os].best_tree_count = S[os].val_best_tree_count;
                    S[os].best_knot_count = S[os].val_best_knot_count;
                    S[os].best_oob_work = S[os].val_best_oob_work;
                    S[os].best_val_work = S[os].val_best_eta_work;
                    S[os].stale_rounds = S[os].val_stale_rounds;
                    if (cfg.verbose >= 1) {
                      const char* os_lbl = (os < static_cast<int>(stream_names.size())) ? stream_names[os] : "Direct";
                      math::log_line(cfg.log_fn,
                                     "      [%s | %s] Syncing ES to ExtVal with sibling stream (best_rnd=%d)\n",
                                     cfg.log_label, os_lbl, S[os].best_round);
                    }
                  }
                }
              }
            }
          }
        }

        double tracked_loss = S[s].use_ext_val_es ? val_loss : oob_loss;
        double eval_eps = std::max(1e-12, 1e-6 * std::abs(S[s].best_loss));
        bool improved = std::isfinite(tracked_loss) && (tracked_loss < S[s].best_loss - eval_eps);
        if (S[s].use_ext_val_es) {
          improved = (S[s].val_stale_rounds == 0);
          S[s].best_loss = S[s].val_best_loss;
          S[s].best_round = S[s].val_best_round;
          S[s].best_tree_count = S[s].val_best_tree_count;
          S[s].best_knot_count = S[s].val_best_knot_count;
          S[s].best_oob_work = S[s].val_best_oob_work;
          S[s].best_val_work = S[s].val_best_eta_work;
          S[s].stale_rounds = S[s].val_stale_rounds;
        } else if (improved) {
          S[s].best_loss = oob_loss;
          S[s].best_raw_loss = raw_loss;
          S[s].best_round = static_cast<int>(out_trees_ptrs[s]->size()) / std::max(1, K_act * out_dim);
          S[s].best_tree_count = out_trees_ptrs[s]->size();
          S[s].best_knot_count = S[s].all_knots.size();
          S[s].best_oob_work = S[s].oob_eta_work;
          if (has_ext_val) S[s].best_val_work = S[s].val_eta_work;
          S[s].stale_rounds = 0;
        } else {
          S[s].stale_rounds++;
        }

        int disp_max_rnd = S[s].in_cooldown ? total_max_rnd : cfg.n_rounds;
        bool log_now = (cfg.verbose >= 3 && (cur_rnd == 1 || cur_rnd % 10 == 0 || cur_rnd == disp_max_rnd));
        if (log_now) {
          math::log_line(cfg.log_fn, "      [%s | %s] Round %3d/%d | %s %s: %.6f (best: %.6f%s)\n",
                         cfg.log_label, s_lbl, cur_rnd, disp_max_rnd,
                         S[s].use_ext_val_es ? "ExtVal" : "OOB", metric_lbl,
                         to_raw_metric(tracked_loss), to_raw_metric(S[s].best_loss), improved ? "*" : "");
        }
        if (!S[s].in_cooldown) {
          if (S[s].stale_rounds >= eff_patience || (rnd + 1 >= cfg.n_rounds)) {
            if (cfg.enable_cooldown && S[s].best_round > 0 && cooldown_cap > 0) {
              const size_t cur_tc = out_trees_ptrs[s]->size();
              if (S[s].best_tree_count < cur_tc) {
                constexpr int kRollbackChunk = 4096;
                const double* psi_rb = use_psi ? ((s == 1 && !psi_rm_B.empty()) ? psi_rm_B.data() : psi_rm.data()) : nullptr;
                const int n_fc = K_act * out_dim;
                const int n_rc = std::max(1, (N + kRollbackChunk - 1) / kRollbackChunk);
                const int n_sub_tasks = n_fc * n_rc;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2) if (n_sub_tasks >= 2 && N >= 200)
#endif
                for (int st = 0; st < n_sub_tasks; ++st) {
                  int fc = st / n_rc;
                  int ch = st % n_rc;
                  int fd = fc / out_dim;
                  int c = fc % out_dim;
                  int i0 = ch * kRollbackChunk;
                  int i1 = std::min(N, i0 + kRollbackChunk);
                  double* eta_c = S[s].eta_fold[fd].col(c).data();
                  for (size_t ti = S[s].best_tree_count; ti < cur_tc; ++ti) {
                    const RegimeTree& tr = (*out_trees_ptrs[s])[ti];
                    if (tr.fold_id != fd || tr.target_col != c) continue;
                    if (psi_rb) {
                      for (int i = i0; i < i1; ++i) {
                        eta_c[i] -= tr.predict_row(grid, i, psi_rb + static_cast<size_t>(i) * q_dim, nullptr, q_dim);
                      }
                    } else {
                      for (int i = i0; i < i1; ++i) {
                        eta_c[i] -= tr.predict_row(grid, i, nullptr, nullptr, 0);
                      }
                    }
                  }
                }
              }
              S[s].oob_eta_work = S[s].best_oob_work;
              if (has_ext_val) {
                S[s].val_eta_work = S[s].best_val_work;
                S[s].val_stale_rounds = 0;
              }
              out_trees_ptrs[s]->resize(S[s].best_tree_count);
              S[s].all_knots.resize(S[s].best_knot_count);
              S[s].in_cooldown = true;
              S[s].cooldown_left = cooldown_cap;
              S[s].lr_scale = 0.35;
              S[s].stale_rounds = 0;
              if (cfg.verbose >= 2) {
                math::log_line(cfg.log_fn,
                               "      [%s | %s] Plateau at rnd %d -> 0.35x LR cooldown from best_rnd=%d (OOB %s=%.6f)\n",
                               cfg.log_label, s_lbl, cur_rnd, S[s].best_round, metric_lbl,
                               to_raw_metric(S[s].best_loss));
              }
            } else {
              S[s].active = false;
              if (cfg.verbose >= 2) {
                math::log_line(cfg.log_fn, "      [%s | %s] Early stop at round %d (best round=%d, OOB %s=%.6f)\n",
                               cfg.log_label, s_lbl, cur_rnd, S[s].best_round, metric_lbl,
                               to_raw_metric(S[s].best_loss));
              }
            }
          }
        } else {
          S[s].cooldown_left--;
          if (S[s].stale_rounds >= 10 || S[s].cooldown_left <= 0) {
            S[s].active = false;
            if (cfg.verbose >= 2) {
              math::log_line(cfg.log_fn, "      [%s | %s] Cooldown stop at round %d (best round=%d, OOB %s=%.6f)\n",
                             cfg.log_label, s_lbl, cur_rnd, S[s].best_round, metric_lbl,
                             to_raw_metric(S[s].best_loss));
            }
          }
        }
      }
    }

    if (has_ext_val && n_val >= 64) {
      bool triggered_post = false;
      int trig_s = -1;
      double trig_oob_raw = 0.0, trig_val_raw = 0.0, trig_ratio = 1.0, trig_z = 0.0;
      const double ratio_thr = (n_val < 128) ? 1.50 : 1.35;
      const double z_loss_thr = (n_val < 128) ? 4.0 : 3.5;
      const double z_abs_thr = (n_val < 128) ? 4.5 : 4.0;

      auto row_stats = [&](const Eigen::MatrixXd& eta, const double* y_ptr, int nrows, double ts_beta,
                           const double* sw_ptr, double& mean_l, double& var_l,
                           double& mean_a, double& var_a) {
        double sum_w = 0.0, sum_l = 0.0, sum_l2 = 0.0, sum_a = 0.0, sum_a2 = 0.0;
        for (int i = 0; i < nrows; ++i) {
          double wi = sw_ptr ? std::max(0.0, sw_ptr[i]) : 1.0;
          if (!(wi > 0.0)) continue;
          double li = 0.0, ai = 0.0;
          if (task == TaskType::Regression) {
            double r = y_ptr[i] - eta(i, 0);
            li = 0.5 * r * r;
            ai = std::abs(r);
          } else if (task == TaskType::Binary) {
            double e = std::clamp(ts_beta * eta(i, 0), -30.0, 30.0);
            double yi = (y_ptr[i] > 0.5) ? 1.0 : 0.0;
            li = std::log1p(std::exp(e)) - yi * e;
          } else {
            int cls = std::clamp(static_cast<int>(std::llround(y_ptr[i])), 0, out_dim - 1);
            double max_e = -std::numeric_limits<double>::infinity();
            for (int c = 0; c < out_dim; ++c) {
              double v = ts_beta * eta(i, c);
              if (v > max_e) max_e = v;
            }
            double se = 0.0;
            for (int c = 0; c < out_dim; ++c) {
              se += std::exp(std::clamp(ts_beta * eta(i, c) - max_e, -60.0, 0.0));
            }
            double ec = ts_beta * eta(i, cls);
            li = (max_e + std::log(std::max(1e-30, se))) - ec;
          }
          sum_w += wi;
          sum_l += wi * li;
          sum_l2 += wi * li * li;
          sum_a += wi * ai;
          sum_a2 += wi * ai * ai;
        }
        if (sum_w <= 1e-12) {
          mean_l = 0.0; var_l = 0.0; mean_a = 0.0; var_a = 0.0;
          return;
        }
        mean_l = sum_l / sum_w;
        var_l = std::max(0.0, sum_l2 / sum_w - mean_l * mean_l);
        mean_a = sum_a / sum_w;
        var_a = std::max(0.0, sum_a2 / sum_w - mean_a * mean_a);
      };

      for (int s = 0; s < n_streams; ++s) {
        if (S[s].use_ext_val_es || S[s].best_round < 10) continue;
        if (S[s].best_val_work.rows() != n_val || S[s].best_oob_work.rows() != N) continue;

        double oob_beta = 1.0, val_beta = 1.0;
        double oob_l = eval_stream_oob(S[s].best_oob_work, &oob_beta, nullptr);
        double val_l = eval_oob_loss(n_val, S[s].best_val_work.data(), y_val_work->data(), &val_ts_ctx, &val_beta, nullptr, nullptr);
        double oob_raw = to_raw_metric(oob_l);
        double val_raw = to_raw_metric(val_l);
        double ratio = val_raw / std::max(1e-12, oob_raw);
        if (!std::isfinite(ratio) || ratio < ratio_thr) continue;

        double m_oob = 0.0, v_oob = 0.0, ma_oob = 0.0, va_oob = 0.0;
        double m_val = 0.0, v_val = 0.0, ma_val = 0.0, va_val = 0.0;
        Eigen::MatrixXd best_oob_ev = compact_eta_ev(S[s].best_oob_work);
        row_stats(best_oob_ev, y_ev_ptr, N_ev, oob_beta, sw_ev_ptr, m_oob, v_oob, ma_oob, va_oob);
        row_stats(S[s].best_val_work, y_val_work->data(), n_val, val_beta, nullptr, m_val, v_val, ma_val, va_val);

        double se_l = std::sqrt(v_val / static_cast<double>(n_val) + v_oob / static_cast<double>(N_ev));
        double z_loss = (se_l > 1e-12) ? ((m_val - m_oob) / se_l) : 0.0;
        double z_abs = 0.0;
        if (task == TaskType::Regression) {
          double se_a = std::sqrt(va_val / static_cast<double>(n_val) + va_oob / static_cast<double>(N_ev));
          z_abs = (se_a > 1e-12) ? ((ma_val - ma_oob) / se_a) : 0.0;
        }
        if (std::isfinite(z_loss) && z_loss >= z_loss_thr &&
            (task != TaskType::Regression || (std::isfinite(z_abs) && z_abs >= z_abs_thr))) {
          triggered_post = true;
          trig_s = s;
          trig_oob_raw = oob_raw;
          trig_val_raw = val_raw;
          trig_ratio = ratio;
          trig_z = z_loss;
          break;
        }
      }

      if (triggered_post) {
        for (int os = 0; os < n_streams; ++os) {
          if (!S[os].use_ext_val_es) {
            S[os].use_ext_val_es = true;
            S[os].best_loss = S[os].val_best_loss;
            S[os].best_round = S[os].val_best_round;
            S[os].best_tree_count = S[os].val_best_tree_count;
            S[os].best_knot_count = S[os].val_best_knot_count;
            S[os].best_oob_work = S[os].val_best_oob_work;
            S[os].best_val_work = S[os].val_best_eta_work;
          }
        }
        if (cfg.verbose >= 1 && trig_s >= 0) {
          const char* s_lbl = (trig_s < static_cast<int>(stream_names.size())) ? stream_names[trig_s] : "Residual";
          math::log_line(cfg.log_fn,
                         "      [%s | %s] Non-IID shift (post-fit-gap) (OOB %s=%.6f, ExtVal=%.6f, ratio=%.2fx, z=%.2f) -> switching to ExtVal (best_rnd=%d)\n",
                         cfg.log_label, s_lbl, metric_lbl, trig_oob_raw, trig_val_raw, trig_ratio, trig_z, S[trig_s].best_round);
        }
      }
    }

    if (n_streams == 1 && !dual_stream_active && S[0].best_round > 0) {
      double beta_init = 1.0, beta_cand = 1.0;
      const bool gate_on_val = (has_ext_val && S[0].use_ext_val_es);
      const int gN = gate_on_val ? n_val : N_ev;
      const double* g_y = gate_on_val ? y_val_work->data() : y_ev_ptr;
      Eigen::MatrixXd g_base_ev, g_cand_ev;
      const double* g_base = nullptr;
      const double* g_cand = nullptr;
      if (gate_on_val) {
        g_base = (*val_bases)[0]->data();
        g_cand = S[0].best_val_work.data();
      } else {
        g_base_ev = compact_eta_ev(*bases[0]);
        g_cand_ev = compact_eta_ev(S[0].best_oob_work);
        g_base = g_base_ev.data();
        g_cand = g_cand_ev.data();
      }
      const double* g_sw = gate_on_val ? nullptr : sw_ev_ptr;
      math::TSRefContext* g_ts = gate_on_val ? &val_ts_ctx : &ts_ctx;
      if (use_ts) {
        math::compute_ts_refinement(task, gN, out_dim, g_base, g_y, 1.0, &beta_init, g_ts, nullptr, nullptr, g_sw);
        math::compute_ts_refinement(task, gN, out_dim, g_cand, g_y, 1.0, &beta_cand, g_ts, nullptr, nullptr, g_sw);
      }
      math::PairedOOFResult pr = math::eval_paired_oof_improvement(
          task, gN, out_dim, g_base, g_cand, g_y,
          beta_init, beta_cand, g_sw);
      const double req_t_gate = (gate_on_val || K_act == k_folds)
                                    ? 1.28
                                    : (1.28 * std::sqrt(static_cast<double>(K_act) / static_cast<double>(k_folds)));
      bool ok = std::isfinite(pr.cand_loss) && (pr.mean_d > 0.0) && (pr.t_stat > req_t_gate);
      if (!ok) {
        S[0].best_round = 0;
        S[0].best_tree_count = 0;
        S[0].best_knot_count = 0;
        S[0].prev_ts_beta = 1.0;
        S[0].best_loss = eval_oob_loss(gN, g_base, g_y, g_ts, &S[0].prev_ts_beta, nullptr, g_sw);
        S[0].best_oob_work = *bases[0];
        if (has_ext_val) S[0].best_val_work = *(*val_bases)[0];
        if (cfg.verbose >= 2) {
          math::log_line(cfg.log_fn,
                         "      [%s | Residual] Rejected by paired-t %s gate (mean_d=%.2e, t=%.2f <= 1.28; reset to round 0)\n",
                         cfg.log_label, gate_on_val ? "ExtVal" : "OOB", pr.mean_d, pr.t_stat);
        }
      }
    }

    std::vector<StreamOut> outs(n_streams);
    for (int s = 0; s < n_streams; ++s) {
      if (S[s].best_tree_count < out_trees_ptrs[s]->size()) {
        out_trees_ptrs[s]->resize(S[s].best_tree_count);
      }
      if (S[s].best_knot_count < S[s].all_knots.size()) {
        S[s].all_knots.resize(S[s].best_knot_count);
      }
      outs[s].best_rounds = S[s].best_round;
      outs[s].best_oob_loss = S[s].best_loss;
      outs[s].best_val_loss = has_ext_val ? S[s].val_best_loss : 0.0;
      outs[s].non_iid_shift_detected = S[s].use_ext_val_es;
      outs[s].oob_eta_work = std::move(S[s].best_oob_work);
      if (has_ext_val) outs[s].val_eta_work = std::move(S[s].best_val_work);
      outs[s].u_oob = Eigen::MatrixXd::Zero(N, std::max(1, q_dim));
      outs[s].retained_knots = std::move(S[s].all_knots);
      outs[s].tree_std = Eigen::VectorXd::Zero(N);

      const auto& tr_vec = *out_trees_ptrs[s];
      const bool need_u = (cfg.compute_u_oob && q_dim > 0 && !tr_vec.empty());
      const bool need_std = (cfg.compute_tree_std && !tr_vec.empty());
      if (need_u || need_std) {
        std::vector<std::vector<size_t>> fold_trees(k_folds);
        std::vector<int> tree_bucket(tr_vec.size(), 0);
        std::vector<std::vector<int>> fold_cls_cnt(k_folds, std::vector<int>(out_dim, 0));
        std::vector<std::vector<std::array<int, 4>>> fold_cls_b_cnt(
            k_folds, std::vector<std::array<int, 4>>(out_dim, std::array<int, 4>{0, 0, 0, 0}));
        for (size_t ti = 0; ti < tr_vec.size(); ++ti) {
          int fd = std::clamp(tr_vec[ti].fold_id, 0, k_folds - 1);
          int col = std::clamp(tr_vec[ti].target_col, 0, out_dim - 1);
          int b = fold_cls_cnt[fd][col] % 4;
          tree_bucket[ti] = b;
          fold_cls_cnt[fd][col]++;
          fold_cls_b_cnt[fd][col][b]++;
          fold_trees[fd].push_back(ti);
        }
        const double* psi_s = use_psi ? ((s == 1 && !psi_rm_B.empty()) ? psi_rm_B.data() : psi_rm.data()) : nullptr;
        const double inv_out_d = 1.0 / static_cast<double>(std::max(1, out_dim));
        // Block-tile OOB rows grouped by fold in 256-row chunks (tree-outer for L1 tree locality, zero per-row atomics)
        std::vector<std::vector<int>> fold_va_rows(k_folds);
        for (int fd = 0; fd < k_folds; ++fd) fold_va_rows[fd].reserve(N / std::max(1, k_folds) + 8);
        for (int i = 0; i < N; ++i) {
          int rf = row_fold[i];
          if (rf >= 0 && rf < k_folds && !fold_trees[rf].empty()) {
            fold_va_rows[rf].push_back(i);
          }
        }
        constexpr int kOobTile = 256;
        struct OobTile { int fd; int start; int len; };
        std::vector<OobTile> oob_tiles;
        oob_tiles.reserve((N + kOobTile - 1) / kOobTile + k_folds);
        for (int fd = 0; fd < k_folds; ++fd) {
          int nr = static_cast<int>(fold_va_rows[fd].size());
          for (int pos = 0; pos < nr; pos += kOobTile) {
            oob_tiles.push_back(OobTile{fd, pos, std::min(kOobTile, nr - pos)});
          }
        }
        const int n_oob_tiles = static_cast<int>(oob_tiles.size());
#ifdef _OPENMP
#pragma omp parallel if (n_oob_tiles >= 2 && N >= 256)
#endif
        {
          double psi_tile[kOobTile][kMaxQ];
          double u_tile[kOobTile][kMaxQ];
          double d_buf[kOobTile];
          const size_t std_stride = static_cast<size_t>(out_dim) * 4ULL;
          std::vector<double> b_preds(need_std ? (static_cast<size_t>(kOobTile) * std_stride) : 0ULL, 0.0);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
          for (int ti_tile = 0; ti_tile < n_oob_tiles; ++ti_tile) {
            const OobTile ot = oob_tiles[ti_tile];
            const int rf = ot.fd;
            const int t_len = ot.len;
            const int* rows = fold_va_rows[rf].data() + ot.start;
            const auto& ft = fold_trees[rf];

            if (psi_s) {
              for (int ii = 0; ii < t_len; ++ii) {
                const double* pr = psi_s + static_cast<size_t>(rows[ii]) * q_dim;
                for (int m = 0; m < q_dim; ++m) psi_tile[ii][m] = pr[m];
              }
            }
            if (need_u) {
              for (int ii = 0; ii < t_len; ++ii) {
                for (int m = 0; m < q_dim; ++m) u_tile[ii][m] = 0.0;
              }
            }
            if (need_std) {
              std::fill(b_preds.begin(), b_preds.begin() + static_cast<size_t>(t_len) * std_stride, 0.0);
            }

            const double* psi_ptr = psi_s ? &psi_tile[0][0] : nullptr;
            double* u_ptr = need_u ? &u_tile[0][0] : nullptr;
            for (size_t ti : ft) {
              tr_vec[ti].predict_indexed_batch(grid, rows, t_len, psi_ptr, kMaxQ, d_buf, u_ptr, kMaxQ);
              if (need_std) {
                int col = std::clamp(tr_vec[ti].target_col, 0, out_dim - 1);
                size_t off_cb = static_cast<size_t>(col) * 4ULL + static_cast<size_t>(tree_bucket[ti]);
                for (int ii = 0; ii < t_len; ++ii) {
                  b_preds[static_cast<size_t>(ii) * std_stride + off_cb] += d_buf[ii];
                }
              }
            }

            if (need_u) {
              for (int m = 0; m < q_dim; ++m) {
                double* u_col = outs[s].u_oob.col(m).data();
                for (int ii = 0; ii < t_len; ++ii) u_col[rows[ii]] = u_tile[ii][m] * inv_out_d;
              }
            }
            if (need_std) {
              double* std_ptr = outs[s].tree_std.data();
              for (int ii = 0; ii < t_len; ++ii) {
                double cls_var_sum = 0.0;
                int n_act_cls = 0;
                const double* bp_row = b_preds.data() + static_cast<size_t>(ii) * std_stride;
                for (int c = 0; c < out_dim; ++c) {
                  if (fold_cls_cnt[rf][c] < 2) continue;
                  double est[4];
                  int nb = 0;
                  const size_t base_c = static_cast<size_t>(c) * 4ULL;
                  for (int b = 0; b < 4; ++b) {
                    if (fold_cls_b_cnt[rf][c][b] > 0) {
                      est[nb++] = bp_row[base_c + b] *
                                  (static_cast<double>(fold_cls_cnt[rf][c]) / static_cast<double>(fold_cls_b_cnt[rf][c][b]));
                    }
                  }
                  if (nb >= 2) {
                    double mean_b = 0.0;
                    for (int b = 0; b < nb; ++b) mean_b += est[b];
                    mean_b /= static_cast<double>(nb);
                    double ss = 0.0;
                    for (int b = 0; b < nb; ++b) {
                      double d = est[b] - mean_b;
                      ss += d * d;
                    }
                    cls_var_sum += ss / static_cast<double>(nb);
                    n_act_cls++;
                  }
                }
                std_ptr[rows[ii]] = (n_act_cls > 0) ? std::sqrt(cls_var_sum / static_cast<double>(n_act_cls)) : 0.0;
              }
            }
          }
        }
      }
    }
    return outs;
  }

  void resolve_dual_weights(int N, const std::vector<double>& y_work,
                            const Eigen::MatrixXd& prior_work,
                            const Eigen::MatrixXd& delta_base,
                            const Eigen::MatrixXd& delta_A,
                            const Eigen::MatrixXd& delta_B,
                            Eigen::MatrixXd* out_cv_oof = nullptr,
                            const double* sample_weight = nullptr,
                            bool conservative_ext_val = false) {
    Eigen::MatrixXd eta_A = prior_work + delta_base + delta_A;
    Eigen::MatrixXd eta_B = prior_work + delta_B;
    double loss_A = eval_oob_loss(N, eta_A.data(), y_work.data(), nullptr, nullptr, nullptr, sample_weight);
    double loss_B = eval_oob_loss(N, eta_B.data(), y_work.data(), nullptr, nullptr, nullptr, sample_weight);

    double best_cv_loss = loss_A;
    w_base = 1.0; w_A = 1.0; w_B = 0.0; w_bias = 0.0;
    if (loss_B < best_cv_loss - std::max(1e-12, 1e-6 * std::abs(best_cv_loss))) {
      best_cv_loss = loss_B;
      w_base = 0.0; w_A = 0.0; w_B = 1.0;
    }
    if (out_cv_oof) *out_cv_oof = (w_B > 0.5 && w_A == 0.0) ? eta_B : eta_A;

    const bool b_better = (loss_B < loss_A);
    const double w_anchor[4] = {0.0, b_better ? 0.0 : 1.0, b_better ? 0.0 : 1.0, b_better ? 1.0 : 0.0};

    auto solve_fold = [&](const std::vector<int>& rows, double pen_rel,
                          double& ob, double& ow_base, double& ow_a, double& ow_b) {
      double w[4] = {w_anchor[0], w_anchor[1], w_anchor[2], w_anchor[3]};
      const bool no_bias = (task == TaskType::Multiclass) || conservative_ext_val;
      const double w_cap = conservative_ext_val ? 1.0 : 1.25;
      const double lo[4] = {no_bias ? 0.0 : -1.0, 0.0, 0.0, 0.0};
      const double hi[4] = {no_bias ? 0.0 : 1.0, w_cap, w_cap, w_cap};
      std::vector<double> e_row(out_dim), p_row(out_dim);
      for (int it = 0; it < 5; ++it) {
        Eigen::Matrix4d H_mat = Eigen::Matrix4d::Zero();
        Eigen::Vector4d g_vec = Eigen::Vector4d::Zero();
        double sum_h = 0.0;

        for (int idx : rows) {
          double wi = sample_weight ? sample_weight[idx] : 1.0;
          if (task == TaskType::Multiclass) {
            double max_e = -std::numeric_limits<double>::infinity();
            for (int c = 0; c < out_dim; ++c) {
              double ev = prior_work(idx, c) + w[1] * delta_base(idx, c) + w[2] * delta_A(idx, c) + w[3] * delta_B(idx, c);
              e_row[c] = ev;
              if (ev > max_e) max_e = ev;
            }
            double se = 0.0;
            for (int c = 0; c < out_dim; ++c) {
              p_row[c] = std::exp(std::clamp(e_row[c] - max_e, -60.0, 0.0));
              se += p_row[c];
            }
            int cls = std::clamp(static_cast<int>(std::llround(y_work[idx])), 0, out_dim - 1);
            double p_dot[4] = {0.0, 0.0, 0.0, 0.0};
            for (int c = 0; c < out_dim; ++c) {
              double pc = p_row[c] / std::max(1e-30, se);
              p_row[c] = pc;
              sum_h += wi * std::max(pc * (1.0 - pc), 1e-4);
              p_dot[1] += pc * delta_base(idx, c);
              p_dot[2] += pc * delta_A(idx, c);
              p_dot[3] += pc * delta_B(idx, c);
            }
            for (int c = 0; c < out_dim; ++c) {
              double pc = p_row[c];
              double gc = wi * (pc - ((c == cls) ? 1.0 : 0.0));
              double feat[4] = {0.0, delta_base(idx, c), delta_A(idx, c), delta_B(idx, c)};
              for (int a = 1; a < 4; ++a) {
                g_vec(a) += gc * feat[a];
                double fa_c = feat[a] - p_dot[a];
                for (int b = a; b < 4; ++b) {
                  double hv = wi * pc * fa_c * (feat[b] - p_dot[b]);
                  H_mat(a, b) += hv;
                  if (a != b) H_mat(b, a) += hv;
                }
              }
            }
          } else {
            double feat[4] = {1.0, delta_base(idx, 0), delta_A(idx, 0), delta_B(idx, 0)};
            double eta = prior_work(idx, 0);
            for (int a = 0; a < 4; ++a) eta += w[a] * feat[a];
            double gi, hi_val;
            if (task == TaskType::Regression) {
              gi = wi * (eta - y_work[idx]);
              hi_val = wi;
            } else {
              double p = 1.0 / (1.0 + std::exp(-std::clamp(eta, -25.0, 25.0)));
              gi = wi * (p - y_work[idx]);
              hi_val = wi * std::max(p * (1.0 - p), 1e-4);
            }
            sum_h += hi_val;
            for (int a = 0; a < 4; ++a) {
              g_vec(a) += gi * feat[a];
              for (int b = a; b < 4; ++b) {
                double hv = hi_val * feat[a] * feat[b];
                H_mat(a, b) += hv;
                if (a != b) H_mat(b, a) += hv;
              }
            }
          }
        }
        double lam = pen_rel * std::max(1.0, sum_h);
        if (task == TaskType::Multiclass) H_mat(0, 0) += 1.0;
        else { H_mat(0, 0) += 0.2 * lam; g_vec(0) += 0.2 * lam * w[0]; }
        for (int a = 1; a < 4; ++a) {
          H_mat(a, a) += lam;
          g_vec(a) += lam * (w[a] - w_anchor[a]);
        }
        double w_new[4];
        math::solve_box_qp(4, H_mat.data(), g_vec.data(), w, lo, hi, w_new, 24);
        double step_sq = 0.0;
        for (int a = 0; a < 4; ++a) {
          double d = w_new[a] - w[a];
          step_sq += d * d;
          w[a] = w_new[a];
        }
        if (step_sq < 1e-8) break;
      }
      ob = w[0]; ow_base = w[1]; ow_a = w[2]; ow_b = w[3];
    };

    const double pen_grid[4] = {
        conservative_ext_val ? 0.10 : 0.01,
        conservative_ext_val ? 0.40 : 0.05,
        conservative_ext_val ? 1.5 : 0.25,
        conservative_ext_val ? 6.0 : 1.0};
    std::vector<int> dual_fold;
    if (cfg.shared_fold_of && static_cast<int>(cfg.shared_fold_of->size()) == N && k_folds >= 2) {
      bool ok_df = true;
      std::vector<int> fcnt(k_folds, 0);
      for (int i = 0; i < N; ++i) {
        int fi = (*cfg.shared_fold_of)[i];
        if (fi < 0 || fi >= k_folds) { ok_df = false; break; }
        fcnt[fi]++;
      }
      for (int f = 0; f < k_folds && ok_df; ++f) {
        if (fcnt[f] < 1) ok_df = false;
      }
      if (ok_df) dual_fold = *cfg.shared_fold_of;
    }
    if (dual_fold.empty()) {
      dual_fold = math::make_stratified_folds(
          y_work.data(), task, N, k_folds, static_cast<uint64_t>(cfg.fold_perm_seed + 1307));
    }
    std::vector<std::vector<int>> tr_r(k_folds), va_r(k_folds);
    for (int i = 0; i < N; ++i) {
      int fd = dual_fold[i];
      va_r[fd].push_back(i);
      for (int g = 0; g < k_folds; ++g) {
        if (g != fd) tr_r[g].push_back(i);
      }
    }
    std::vector<Eigen::MatrixXd> cv_etas(4, Eigen::MatrixXd(N, out_dim));
    const int total_cv = 4 * k_folds;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (total_cv >= 4 && N >= 256)
#endif
    for (int pf = 0; pf < total_cv; ++pf) {
      int pi = pf / k_folds;
      int fd = pf % k_folds;
      double fb = 0.0, fbase = 1.0, fa = 1.0, fb_w = 0.0;
      solve_fold(tr_r[fd], pen_grid[pi], fb, fbase, fa, fb_w);
      for (int idx : va_r[fd]) {
        for (int c = 0; c < out_dim; ++c) {
          double ev = prior_work(idx, c) + fbase * delta_base(idx, c) + fa * delta_A(idx, c) + fb_w * delta_B(idx, c);
          if (task != TaskType::Multiclass) ev += fb;
          cv_etas[pi](idx, c) = ev;
        }
      }
    }

    int best_pi = -1;
    double best_pen = -1.0;
    for (int pi = 0; pi < 4; ++pi) {
      double cv_loss = eval_oob_loss(N, cv_etas[pi].data(), y_work.data(), nullptr, nullptr, nullptr, sample_weight);
      if (std::isfinite(cv_loss) && cv_loss < best_cv_loss - std::max(1e-12, 1e-5 * std::abs(best_cv_loss))) {
        best_cv_loss = cv_loss;
        best_pen = pen_grid[pi];
        best_pi = pi;
      }
    }
    if (best_pen > 0.0) {
      std::vector<int> all_rows(N);
      std::iota(all_rows.begin(), all_rows.end(), 0);
      solve_fold(all_rows, best_pen, w_bias, w_base, w_A, w_B);
      if (out_cv_oof && best_pi >= 0) *out_cv_oof = std::move(cv_etas[best_pi]);
    }
  }

  struct TreeRowData {
    int row_idx = 0;
    int pad = 0;
    double g = 0.0;
    double h = 0.0;
    double psi[kMaxQ] = {0.0, 0.0, 0.0, 0.0};
  };

  struct alignas(64) SlopeRowData {
    int32_t row_idx = 0;
    int32_t pad = 0;
    double g = 0.0;
    double h = 0.0;
    double W[kMaxQ] = {0.0, 0.0, 0.0, 0.0};
    double S[kMaxQ] = {0.0, 0.0, 0.0, 0.0};
    double Q[kMaxQ] = {0.0, 0.0, 0.0, 0.0};
  };
  static_assert(sizeof(SlopeRowData) == 128);

  struct NodeStats {
    double G = 0.0;
    double H = 0.0;
    double H2 = 0.0;
    double g2_over_h = 0.0;
    int count = 0;
    double W[kMaxQ] = {0.0};
    double S[kMaxQ] = {0.0};
    double Q[kMaxQ] = {0.0};
  };

  void build_tree_row_data_and_root(const std::vector<int>& sub_idx,
                                    const double* g_sub, const double* h_sub,
                                    const double* psi_rm, int inner_threads,
                                    std::vector<TreeRowData>& rdata,
                                    std::vector<SlopeRowData>& slope_rows,
                                    std::vector<double>& row_g2,
                                    NodeStats& root_stats,
                                    bool has_weights = false) const {
    const int m = static_cast<int>(sub_idx.size());
    rdata.resize(m);
    const bool use_psi = (q_dim > 0 && psi_rm != nullptr);
    slope_rows.clear(); // Keep 56B 1-cache-line TreeRowData gather + L1d-resident kTile=128 SlopeRowData tile
    const bool is_reg = (task == TaskType::Regression);
    if (is_reg) row_g2.resize(m);
    else row_g2.clear();

    constexpr int kBlk = 8192;
    const int n_blk = (m >= 2 * kBlk) ? ((m + kBlk - 1) / kBlk) : 1;
    const int blk_sz = (n_blk == 1) ? m : kBlk;
    std::vector<NodeStats> partials(n_blk);

    const int* sub_p = sub_idx.data();
    TreeRowData* rdata_p = rdata.data();
    double* g2_p = is_reg ? row_g2.data() : nullptr;
    NodeStats* part_p = partials.data();
    const int q_d = q_dim;

    auto run_blk = [sub_p, g_sub, h_sub, psi_rm, rdata_p, g2_p, part_p,
                    use_psi, is_reg, has_weights, q_d](int blk, int r0, int r1) noexcept {
      NodeStats ns;
      ns.count = r1 - r0;
      for (int li = r0; li < r1; ++li) {
        TreeRowData& rd = rdata_p[li];
        int row_i = sub_p[li];
        double gi = g_sub[li];
        double hi = h_sub[li];
        rd.row_idx = row_i;
        rd.g = gi;
        rd.h = hi;
        ns.G += gi;
        ns.H += hi;
        ns.H2 += hi * hi;
        if (is_reg) {
          double g2v = has_weights ? ((hi > 1e-12) ? ((gi * gi) / hi) : 0.0) : (gi * gi);
          g2_p[li] = g2v;
          ns.g2_over_h += g2v;
        }
        if (use_psi) {
          const double* pr = psi_rm + static_cast<size_t>(row_i) * q_d;
          for (int q = 0; q < q_d; ++q) {
            double pq = pr[q];
            rd.psi[q] = pq;
            double hp = hi * pq;
            ns.W[q] += hp;
            ns.S[q] += gi * pq;
            ns.Q[q] += hp * pq;
          }
        }
      }
      part_p[blk] = ns;
    };

    if (n_blk >= 2 && inner_threads > 1) {
      const int n_t = std::min(std::max(2, inner_threads * 2), n_blk);
      const int b_step = (n_blk + n_t - 1) / n_t;
      for (int b0 = 0; b0 < n_blk; b0 += b_step) {
        int b1 = std::min(n_blk, b0 + b_step);
#ifdef _OPENMP
#pragma omp task firstprivate(b0, b1, blk_sz, m) shared(run_blk)
#endif
        {
          for (int blk = b0; blk < b1; ++blk) {
            int r0 = blk * blk_sz;
            int r1 = std::min(m, r0 + blk_sz);
            run_blk(blk, r0, r1);
          }
        }
      }
#ifdef _OPENMP
#pragma omp taskwait
#endif
    } else if (n_blk >= 2) {
      for (int blk = 0; blk < n_blk; ++blk) {
        int r0 = blk * blk_sz;
        int r1 = std::min(m, r0 + blk_sz);
        run_blk(blk, r0, r1);
      }
    } else {
      run_blk(0, 0, m);
    }

    root_stats = NodeStats{};
    for (int blk = 0; blk < n_blk; ++blk) {
      const NodeStats& p = partials[blk];
      root_stats.G += p.G;
      root_stats.H += p.H;
      root_stats.H2 += p.H2;
      root_stats.g2_over_h += p.g2_over_h;
      root_stats.count += p.count;
      for (int m_q = 0; m_q < q_dim; ++m_q) {
        root_stats.W[m_q] += p.W[m_q];
        root_stats.S[m_q] += p.S[m_q];
        root_stats.Q[m_q] += p.Q[m_q];
      }
    }
    if (!is_reg) root_stats.g2_over_h = static_cast<double>(m);
  }

  NodeStats compute_node_stats(const int* rows_ptr, int n_r,
                               const std::vector<TreeRowData>& rdata,
                               const SlopeRowData* slope_rows_ptr,
                               const double* row_g2_ptr,
                               int inner_threads) const {
    if (n_r <= 0) return NodeStats{};
    const TreeRowData* rdata_p = rdata.data();
    const int q_d = q_dim;

    auto accum_stats = [rows_ptr, rdata_p, slope_rows_ptr, row_g2_ptr, q_d](int r0, int r1) noexcept -> NodeStats {
      NodeStats ns;
      ns.count = r1 - r0;
      const bool is_reg = (row_g2_ptr != nullptr);
      if (q_d > 0 && slope_rows_ptr != nullptr) {
        if (q_d == 4) {
          for (int idx = r0; idx < r1; ++idx) {
            int li = rows_ptr[idx];
            const SlopeRowData& sr = slope_rows_ptr[li];
            ns.G += sr.g;
            ns.H += sr.h;
            ns.H2 += sr.h * sr.h;
            if (is_reg) ns.g2_over_h += row_g2_ptr[li];
            for (int m = 0; m < 4; ++m) {
              ns.W[m] += sr.W[m];
              ns.S[m] += sr.S[m];
              ns.Q[m] += sr.Q[m];
            }
          }
        } else {
          for (int idx = r0; idx < r1; ++idx) {
            int li = rows_ptr[idx];
            const SlopeRowData& sr = slope_rows_ptr[li];
            ns.G += sr.g;
            ns.H += sr.h;
            ns.H2 += sr.h * sr.h;
            if (is_reg) ns.g2_over_h += row_g2_ptr[li];
            for (int m = 0; m < q_d; ++m) {
              ns.W[m] += sr.W[m];
              ns.S[m] += sr.S[m];
              ns.Q[m] += sr.Q[m];
            }
          }
        }
      } else if (q_d > 0) {
        for (int idx = r0; idx < r1; ++idx) {
          int li = rows_ptr[idx];
          const TreeRowData& rd = rdata_p[li];
          double g = rd.g, h = rd.h;
          ns.G += g;
          ns.H += h;
          ns.H2 += h * h;
          if (is_reg) ns.g2_over_h += row_g2_ptr[li];
          for (int m = 0; m < q_d; ++m) {
            double pm = rd.psi[m];
            double hp = h * pm;
            ns.W[m] += hp;
            ns.S[m] += g * pm;
            ns.Q[m] += hp * pm;
          }
        }
      } else {
        for (int idx = r0; idx < r1; ++idx) {
          int li = rows_ptr[idx];
          const TreeRowData& rd = rdata_p[li];
          double h = rd.h;
          ns.G += rd.g;
          ns.H += h;
          ns.H2 += h * h;
          if (is_reg) ns.g2_over_h += row_g2_ptr[li];
        }
      }
      return ns;
    };

    constexpr int kStatBlock = 8192;
    if (n_r < 2 * kStatBlock) {
      NodeStats ns = accum_stats(0, n_r);
      if (row_g2_ptr == nullptr) ns.g2_over_h = static_cast<double>(n_r);
      return ns;
    }

    const int n_blk = (n_r + kStatBlock - 1) / kStatBlock;
    std::vector<NodeStats> partials(n_blk);
    NodeStats* part_p = partials.data();
    if (inner_threads > 1) {
      const int n_t = std::min(std::max(2, inner_threads * 2), n_blk);
      const int b_step = (n_blk + n_t - 1) / n_t;
      for (int b0 = 0; b0 < n_blk; b0 += b_step) {
        int b1 = std::min(n_blk, b0 + b_step);
#ifdef _OPENMP
#pragma omp task firstprivate(b0, b1, n_r, part_p) shared(accum_stats)
#endif
        {
          for (int blk = b0; blk < b1; ++blk) {
            int r0 = blk * kStatBlock;
            int r1 = std::min(n_r, r0 + kStatBlock);
            part_p[blk] = accum_stats(r0, r1);
          }
        }
      }
#ifdef _OPENMP
#pragma omp taskwait
#endif
    } else {
      for (int blk = 0; blk < n_blk; ++blk) {
        int r0 = blk * kStatBlock;
        int r1 = std::min(n_r, r0 + kStatBlock);
        part_p[blk] = accum_stats(r0, r1);
      }
    }

    NodeStats tot;
    for (int blk = 0; blk < n_blk; ++blk) {
      const NodeStats& p = partials[blk];
      tot.G += p.G;
      tot.H += p.H;
      tot.H2 += p.H2;
      tot.g2_over_h += p.g2_over_h;
      tot.count += p.count;
      for (int m = 0; m < q_dim; ++m) {
        tot.W[m] += p.W[m];
        tot.S[m] += p.S[m];
        tot.Q[m] += p.Q[m];
      }
    }
    if (row_g2_ptr == nullptr) tot.g2_over_h = static_cast<double>(n_r);
    return tot;
  }

  template <typename AccT>
  NodeStats node_stats_from_hist_t(const AccT* hist, int nb0, double g2_over_h, double h2_est) const noexcept {
    NodeStats ns;
    ns.g2_over_h = g2_over_h;
    ns.H2 = h2_est;
    for (int s = 0; s <= nb0; ++s) {
      const AccT& b = hist[s];
      ns.G += b.G;
      ns.H += b.H;
      ns.count += static_cast<int>(b.count);
      if constexpr (std::is_same_v<AccT, SlopeBinAcc>) {
        for (int m = 0; m < q_dim; ++m) {
          ns.W[m] += b.W[m];
          ns.S[m] += b.S[m];
          ns.Q[m] += b.Q[m];
        }
      }
    }
    return ns;
  }

  static inline double soft_thresh(double g, double alpha1) noexcept {
    if (alpha1 <= 0.0) return g;
    if (g > alpha1) return g - alpha1;
    if (g < -alpha1) return g + alpha1;
    return 0.0;
  }

  void finalize_leaf_params(const int* rows_ptr, int n_rows,
                            const std::vector<TreeRowData>& rdata,
                            const NodeStats& st, double parent_b_hat,
                            double eff_lam_l, double eff_lam_s, double tau0,
                            double sigma2_leaf, double round_lr_scale,
                            double& out_db, double* out_du,
                            float* out_mu, float* out_rad,
                            double eff_lam_l1 = 0.0) const {
    double g_eff = soft_thresh(-st.G + tau0 * parent_b_hat, eff_lam_l1);
    double b_hat = std::clamp(g_eff / (st.H + eff_lam_l + tau0), -5.0, 5.0);
    out_db = round_lr_scale * cfg.learning_rate * b_hat;
    for (int m = 0; m < kMaxQ; ++m) {
      if (out_du) out_du[m] = 0.0;
      if (out_mu) out_mu[m] = 0.0f;
      if (out_rad) out_rad[m] = 0.0f;
    }
    if (q_dim <= 0 || n_rows < 4 || st.H <= 1e-12) return;

    double inv_H = 1.0 / std::max(1e-12, st.H);
    double mu[kMaxQ] = {0.0};
    for (int m = 0; m < q_dim; ++m) {
      mu[m] = st.W[m] * inv_H;
      if (out_mu) out_mu[m] = static_cast<float>(mu[m]);
    }

    Eigen::Matrix4d Q_mat = Eigen::Matrix4d::Zero();
    Eigen::Vector4d S_vec = Eigen::Vector4d::Zero();
    double max_dev[kMaxQ] = {0.0};
    for (int idx = 0; idx < n_rows; ++idx) {
      const TreeRowData& rd = rdata[rows_ptr[idx]];
      double g = rd.g;
      double h = rd.h;
      double dp[kMaxQ];
      for (int a = 0; a < q_dim; ++a) {
        double da = rd.psi[a] - mu[a];
        dp[a] = da;
        double ad = std::abs(da);
        if (ad > max_dev[a]) max_dev[a] = ad;
        S_vec(a) += g * da;
      }
      for (int a = 0; a < q_dim; ++a) {
        double hda = h * dp[a];
        for (int b = a; b < q_dim; ++b) {
          Q_mat(a, b) += hda * dp[b];
        }
      }
    }

    int q_act = 0;
    for (int a = 0; a < q_dim; ++a) {
      S_vec(a) += b_hat * (st.W[a] - mu[a] * st.H);
      if (Q_mat(a, a) > 1e-12) q_act++;
      Q_mat(a, a) += eff_lam_s + 1e-8;
      for (int b = a + 1; b < q_dim; ++b) Q_mat(b, a) = Q_mat(a, b);
    }
    for (int a = q_dim; a < 4; ++a) Q_mat(a, a) = 1.0;
    if (q_act == 0) return;

    Eigen::LLT<Eigen::Matrix4d> llt(Q_mat);
    if (llt.info() != Eigen::Success) return;
    Eigen::Vector4d u_raw = llt.solve(-S_vec);
    double quad_s = u_raw.head(q_dim).dot(-S_vec.head(q_dim));
    double dof_thr = std::min(2.5, static_cast<double>(q_act)) * sigma2_leaf;
    double shrink = (quad_s > dof_thr && quad_s > 1e-12) ? (1.0 - dof_thr / quad_s) : 0.0;
    for (int m = 0; m < q_dim; ++m) {
      double u_hat = std::clamp(shrink * u_raw(m), -1.5, 1.5);
      if (out_du) out_du[m] = round_lr_scale * cfg.slope_lr * u_hat;
      double var_m = std::max(0.0, (Q_mat(m, m) - eff_lam_s - 1e-8) * inv_H);
      double std_m = std::sqrt(var_m);
      if (out_rad) out_rad[m] = static_cast<float>(std::clamp(2.5 * std_m, 0.0, max_dev[m]));
    }
  }

  template <typename AccT>
  struct HistTileRow;

  template <typename AccT>
  void build_histograms_ptr_t(const EncodedGrid& grid,
                              const int* rows_ptr, int n_r,
                              const std::vector<int>& cols,
                              const ColHistLayout& layout,
                              const std::vector<TreeRowData>& rdata,
                              const SlopeRowData* slope_rows_ptr,
                              AccT* hist_out,
                              std::vector<AccT>& part_scratch,
                              int inner_threads) const {
    (void)slope_rows_ptr;
    (void)part_scratch;
    constexpr bool HasSlope = std::is_same_v<AccT, SlopeBinAcc>;
    const int n_c = static_cast<int>(cols.size());
    if (n_c == 0) return;

    struct PlainTile { int32_t row_idx; double g, h; };
    using TileT = std::conditional_t<HasSlope, SlopeRowData, PlainTile>;

    const int* cols_p = cols.data();
    const int* col_nb_p = layout.col_nb.data();
    const size_t* col_off_p = layout.col_off.data();
    const TreeRowData* rdata_p = rdata.data();
    const uint8_t* bins_base = grid.bins.data();
    const size_t N_grid = static_cast<size_t>(grid.n_rows);
    const int q_d = q_dim;

    // Zero-copy feature-parallel histogram builder:
    // - Disjoint column ranges => ZERO partial histogram copies, ZERO reductions, 0.000e+00 1T==NT exactness!
    // - Reads 56B 1-cache-line TreeRowData, computes W/S/Q once per L1d-resident kTile=128 (16 KB) tile.
    auto accum_col_range = [rows_ptr, n_r, cols_p, col_nb_p, col_off_p, rdata_p,
                            bins_base, N_grid, hist_out, q_d](int c0, int c1) noexcept {
      constexpr int kTile = HasSlope ? 128 : 256;
      for (int ci = c0; ci < c1; ++ci) {
        const int nb = col_nb_p[ci];
        AccT* col_h = hist_out + col_off_p[ci];
        for (int s = 0; s <= nb; ++s) reset_acc(col_h[s], q_d);
      }
      TileT tile[kTile];
      for (int t0 = 0; t0 < n_r; t0 += kTile) {
        const int tlen = (n_r - t0 < kTile) ? (n_r - t0) : kTile;
        if constexpr (HasSlope) {
          for (int ti = 0; ti < tlen; ++ti) {
            const TreeRowData& rd = rdata_p[rows_ptr[t0 + ti]];
            tile[ti].row_idx = rd.row_idx;
            tile[ti].g = rd.g;
            tile[ti].h = rd.h;
            for (int m = 0; m < q_d; ++m) {
              double pm = rd.psi[m];
              double hp = rd.h * pm;
              tile[ti].W[m] = hp;
              tile[ti].S[m] = rd.g * pm;
              tile[ti].Q[m] = hp * pm;
            }
          }
        } else {
          for (int ti = 0; ti < tlen; ++ti) {
            const TreeRowData& rd = rdata_p[rows_ptr[t0 + ti]];
            tile[ti].row_idx = rd.row_idx;
            tile[ti].g = rd.g;
            tile[ti].h = rd.h;
          }
        }
        for (int ci = c0; ci < c1; ++ci) {
          const int nb = col_nb_p[ci];
          AccT* col_h = hist_out + col_off_p[ci];
          const uint8_t* bcol = bins_base + static_cast<size_t>(cols_p[ci]) * N_grid;
          const uint32_t u_nb = static_cast<uint32_t>(nb);
          for (int ti = 0; ti < tlen; ++ti) {
            const TileT& tr = tile[ti];
            uint8_t raw = bcol[tr.row_idx];
            uint32_t slot = (raw == kMissingBin) ? u_nb : ((static_cast<uint32_t>(raw) < u_nb) ? static_cast<uint32_t>(raw) : (u_nb - 1u));
            AccT& acc = col_h[slot];
            acc.G += tr.g;
            acc.H += tr.h;
            acc.count += 1;
            if constexpr (HasSlope) {
#ifdef TABWEAVE_HAS_NEON
              if (q_d == 4) {
                vst1q_f64(acc.W, vaddq_f64(vld1q_f64(acc.W), vld1q_f64(tr.W)));
                vst1q_f64(acc.W + 2, vaddq_f64(vld1q_f64(acc.W + 2), vld1q_f64(tr.W + 2)));
                vst1q_f64(acc.S, vaddq_f64(vld1q_f64(acc.S), vld1q_f64(tr.S)));
                vst1q_f64(acc.S + 2, vaddq_f64(vld1q_f64(acc.S + 2), vld1q_f64(tr.S + 2)));
                vst1q_f64(acc.Q, vaddq_f64(vld1q_f64(acc.Q), vld1q_f64(tr.Q)));
                vst1q_f64(acc.Q + 2, vaddq_f64(vld1q_f64(acc.Q + 2), vld1q_f64(tr.Q + 2)));
                continue;
              }
#endif
              for (int m = 0; m < q_d; ++m) {
                acc.W[m] += tr.W[m];
                acc.S[m] += tr.S[m];
                acc.Q[m] += tr.Q[m];
              }
            }
          }
        }
      }
    };

    if (inner_threads <= 1 || n_r < 8192 || n_c < 4) {
      accum_col_range(0, n_c);
      return;
    }

    const int n_ct = std::min(inner_threads, n_c / 2);
    const int c_step = (n_c + n_ct - 1) / n_ct;
    for (int c0 = 0; c0 < n_c; c0 += c_step) {
      int c1 = std::min(n_c, c0 + c_step);
#ifdef _OPENMP
#pragma omp task firstprivate(c0, c1) shared(accum_col_range)
#endif
      {
        accum_col_range(c0, c1);
      }
    }
#ifdef _OPENMP
#pragma omp taskwait
#endif
  }

  template <typename AccT>
  void build_histograms_t(const EncodedGrid& grid,
                          const int* rows_ptr, int n_r,
                          const std::vector<int>& cols,
                          const ColHistLayout& layout,
                          const std::vector<TreeRowData>& rdata,
                          const SlopeRowData* slope_rows_ptr,
                          std::vector<AccT>& hist,
                          std::vector<AccT>& part_scratch,
                          int inner_threads) const {
    hist.resize(layout.total_slots);
    build_histograms_ptr_t(grid, rows_ptr, n_r, cols, layout, rdata, slope_rows_ptr,
                           hist.data(), part_scratch, inner_threads);
  }

  template <typename AccT>
  double eval_side_score_t(const AccT& side, const double* mu_p,
                           double eff_lam_l, double eff_lam_s, double eff_min_hess,
                           int min_cnt) const noexcept {
    if (side.H < eff_min_hess || side.count < min_cnt) return -1e18;
    double inv_H_side = 1.0 / (side.H + eff_lam_l);
    double db_hat = side.G * inv_H_side;
    double score_l = side.G * db_hat;
    if constexpr (!std::is_same_v<AccT, SlopeBinAcc>) {
      (void)mu_p;
      (void)eff_lam_s;
      return score_l;
    } else {
      if (q_dim <= 0) return score_l;
      double score_r = 0.0;
      for (int m = 0; m < q_dim; ++m) {
        double W_tilde = side.W[m] - mu_p[m] * side.H;
        double S_tilde = (side.S[m] - mu_p[m] * side.G) - db_hat * W_tilde;
        double Q_tilde = std::max(0.0, side.Q[m] - 2.0 * mu_p[m] * side.W[m] + mu_p[m] * mu_p[m] * side.H);
        double Q_schur = std::max(0.0, Q_tilde - (W_tilde * W_tilde) * inv_H_side);
        score_r += (S_tilde * S_tilde) / (Q_schur + eff_lam_s);
      }
      return score_l + cfg.regime_alpha * score_r;
    }
  }

  template <typename AccT>
  SplitEval find_best_split_t(const DualFeatureGrid& feature_grid, const std::vector<int>& cols,
                              const ColHistLayout& layout, const std::vector<AccT>& hist,
                              const NodeStats& node_stats, int depth,
                              double h_bar, double h_ref, double sigma2_root, int min_cnt,
                              int inner_threads, uint64_t node_seed = 0ULL) const {
    constexpr bool HasSlope = std::is_same_v<AccT, SlopeBinAcc>;
    SplitEval best;
    if (node_stats.count < 2 * min_cnt || cols.empty()) return best;

    AccT parent;
    parent.G = node_stats.G;
    parent.H = node_stats.H;
    parent.count = node_stats.count;
    if constexpr (HasSlope) {
      for (int m = 0; m < q_dim; ++m) {
        parent.W[m] = node_stats.W[m];
        parent.S[m] = node_stats.S[m];
        parent.Q[m] = node_stats.Q[m];
      }
    }

    double eff_min_hess = cfg.min_child_hess * std::max(h_bar, 0.25 * h_ref);
    if (parent.H < 2.0 * eff_min_hess) return best;

    double sigma2 = (task == TaskType::Regression)
                        ? std::max({1e-10, 0.02 * sigma2_root,
                                    node_stats.g2_over_h / static_cast<double>(std::max(1, node_stats.count))})
                        : 1.0;

    double eff_lam_l = cfg.lambda_level * h_bar * (1.0 + 0.15 * depth);
    double eff_lam_s = cfg.lambda_slope * h_ref * (1.0 + 0.35 * depth);
    const double eff_lam_l1 = (cfg.lambda_l1 > 0.0) ? (cfg.lambda_l1 * std::sqrt(std::max(1e-12, sigma2 * h_bar))) : 0.0;

    double mu_p[kMaxQ] = {0.0};
    double mu_p2[kMaxQ] = {0.0};
    double two_mu_p[kMaxQ] = {0.0};
    double Sp_c[kMaxQ] = {0.0};
    double Qp_tilde[kMaxQ] = {0.0};
    double sr_P[kMaxQ] = {0.0};
    if constexpr (HasSlope) {
      double inv_Hp = 1.0 / std::max(1e-12, parent.H);
      for (int m = 0; m < q_dim; ++m) {
        double mu = parent.W[m] * inv_Hp;
        mu_p[m] = mu;
        mu_p2[m] = mu * mu;
        two_mu_p[m] = 2.0 * mu;
        Sp_c[m] = parent.S[m] - mu * parent.G;
        Qp_tilde[m] = std::max(0.0, parent.Q[m] - two_mu_p[m] * parent.W[m] + mu_p2[m] * parent.H);
        sr_P[m] = (Sp_c[m] * Sp_c[m]) / (Qp_tilde[m] + eff_lam_s);
      }
    }

    const double p_G_st = soft_thresh(parent.G, eff_lam_l1);
    const double sl_P = p_G_st * (p_G_st / (parent.H + eff_lam_l));
    const double gamma_pen = ((task == TaskType::Regression) ? cfg.min_split_t2 : (0.55 * cfg.min_split_t2)) * sigma2;
    const double reg_alpha = cfg.regime_alpha;
    const double dof_floor = ((task == TaskType::Regression) ? 2.0 : 1.0) * sigma2;
    const int p_count = static_cast<int>(parent.count);
    const double p_G = parent.G;
    const double p_H = parent.H;

    auto compute_split_gain = [&](const AccT& left) noexcept -> double {
      double r_G = p_G - left.G;
      double r_H = std::max(0.0, p_H - left.H);
      double inv_Hl = 1.0 / (left.H + eff_lam_l);
      double inv_Hr = 1.0 / (r_H + eff_lam_l);
      double l_G_st = soft_thresh(left.G, eff_lam_l1);
      double r_G_st = soft_thresh(r_G, eff_lam_l1);
      double dbl = l_G_st * inv_Hl;
      double dbr = r_G_st * inv_Hr;
      double gain_l = (l_G_st * dbl + r_G_st * dbr) - sl_P;
      if constexpr (!HasSlope) {
        return gain_l - gamma_pen;
      } else {
        if (q_dim <= 0) return gain_l - gamma_pen;
        double gain_r = 0.0;
#ifdef TABWEAVE_HAS_NEON
        if (q_dim == 4) {
          const float64x2_t v_zero = vdupq_n_f64(0.0);
          const float64x2_t v_lG = vdupq_n_f64(left.G);
          const float64x2_t v_lH = vdupq_n_f64(left.H);
          const float64x2_t v_dbl = vdupq_n_f64(dbl);
          const float64x2_t v_dbr = vdupq_n_f64(dbr);
          const float64x2_t v_invHl = vdupq_n_f64(inv_Hl);
          const float64x2_t v_invHr = vdupq_n_f64(inv_Hr);
          const float64x2_t v_lamS = vdupq_n_f64(eff_lam_s);
          const float64x2_t v_dof = vdupq_n_f64(dof_floor);

          auto eval_2 = [&](int idx) noexcept -> float64x2_t {
            float64x2_t v_mu = vld1q_f64(mu_p + idx);
            float64x2_t v_mu2 = vld1q_f64(mu_p2 + idx);
            float64x2_t v_2mu = vld1q_f64(two_mu_p + idx);
            float64x2_t v_Sp = vld1q_f64(Sp_c + idx);
            float64x2_t v_Qp = vld1q_f64(Qp_tilde + idx);
            float64x2_t v_srP = vld1q_f64(sr_P + idx);
            float64x2_t v_W = vld1q_f64(left.W + idx);
            float64x2_t v_S = vld1q_f64(left.S + idx);
            float64x2_t v_Q = vld1q_f64(left.Q + idx);

            float64x2_t Wt = vfmsq_f64(v_W, v_mu, v_lH);
            float64x2_t SLc = vfmsq_f64(v_S, v_mu, v_lG);
            float64x2_t SRc = vsubq_f64(v_Sp, SLc);

            float64x2_t St_l = vfmsq_f64(SLc, v_dbl, Wt);
            float64x2_t St_r = vfmaq_f64(SRc, v_dbr, Wt);

            float64x2_t Q_t1 = vfmsq_f64(v_Q, v_2mu, v_W);
            float64x2_t QL_t = vmaxq_f64(v_zero, vfmaq_f64(Q_t1, v_mu2, v_lH));
            float64x2_t QR_t = vmaxq_f64(v_zero, vsubq_f64(v_Qp, QL_t));

            float64x2_t Wt2 = vmulq_f64(Wt, Wt);
            float64x2_t Qs_l = vmaxq_f64(v_zero, vfmsq_f64(QL_t, Wt2, v_invHl));
            float64x2_t Qs_r = vmaxq_f64(v_zero, vfmsq_f64(QR_t, Wt2, v_invHr));

            float64x2_t term_l = vdivq_f64(vmulq_f64(St_l, St_l), vaddq_f64(Qs_l, v_lamS));
            float64x2_t term_r = vdivq_f64(vmulq_f64(St_r, St_r), vaddq_f64(Qs_r, v_lamS));
            float64x2_t excess = vsubq_f64(vsubq_f64(vaddq_f64(term_l, term_r), v_srP), v_dof);
            return vmaxq_f64(v_zero, excess);
          };
          float64x2_t g_tot = vaddq_f64(eval_2(0), eval_2(2));
          gain_r = vgetq_lane_f64(g_tot, 0) + vgetq_lane_f64(g_tot, 1);
          return (gain_l + reg_alpha * gain_r) - gamma_pen;
        }
#endif
        for (int m = 0; m < q_dim; ++m) {
          double W_t = left.W[m] - mu_p[m] * left.H;
          double SL_c = left.S[m] - mu_p[m] * left.G;
          double SR_c = Sp_c[m] - SL_c;
          double St_l = SL_c - dbl * W_t;
          double St_r = SR_c + dbr * W_t;
          double QL_t = std::max(0.0, left.Q[m] - two_mu_p[m] * left.W[m] + mu_p2[m] * left.H);
          double QR_t = std::max(0.0, Qp_tilde[m] - QL_t);
          double Wt2 = W_t * W_t;
          double Qs_l = std::max(0.0, QL_t - Wt2 * inv_Hl);
          double Qs_r = std::max(0.0, QR_t - Wt2 * inv_Hr);
          double sr_sum = (St_l * St_l) / (Qs_l + eff_lam_s) + (St_r * St_r) / (Qs_r + eff_lam_s);
          gain_r += std::max(0.0, (sr_sum - sr_P[m]) - dof_floor);
        }
        return (gain_l + reg_alpha * gain_r) - gamma_pen;
      }
    };

    const int n_c = static_cast<int>(cols.size());
    std::vector<int> active_ci;
    int n_eval_c = n_c;
    if (cfg.colsample_bynode < 0.999 && n_c >= 6) {
      int m_node = std::max(2, static_cast<int>(std::ceil(cfg.colsample_bynode * n_c)));
      if (m_node < n_c) {
        active_ci.resize(n_c);
        std::iota(active_ci.begin(), active_ci.end(), 0);
        uint64_t st_s = math::splitmix64(node_seed ^ 0x517cc1b727220a95ULL);
        for (int u = 0; u < m_node; ++u) {
          st_s = math::splitmix64(st_s);
          int pick = u + static_cast<int>(math::lemire_range(st_s, static_cast<uint32_t>(n_c - u)));
          std::swap(active_ci[u], active_ci[pick]);
        }
        std::sort(active_ci.begin(), active_ci.begin() + m_node);
        n_eval_c = m_node;
      }
    }
    std::vector<SplitEval> col_best(n_c);
    auto eval_col_range = [&](int a0, int a1) {
      for (int ai = a0; ai < a1; ++ai) {
        int ci = active_ci.empty() ? ai : active_ci[ai];
        int j = cols[ci];
        if (feature_grid.cols[j].is_constant && !feature_grid.cols[j].has_missing) continue;
        int nb = layout.col_nb[ci];
        const AccT* col_h = hist.data() + layout.col_off[ci];
        const AccT& miss_acc = col_h[nb];
        if (nb <= 1 && miss_acc.count == 0) continue;

        SplitEval& cb = col_best[ci];
        int max_dir = (miss_acc.count > 0) ? 2 : 1;
        const bool is_nom_cat_f = cfg.enable_cat_splits && feature_grid.cols[j].is_categorical && nb >= 3 && nb <= 254;
        if (!is_nom_cat_f) {
          for (int dir = 0; dir < max_dir; ++dir) {
            bool miss_left = (dir == 0);
            AccT left;
            reset_acc(left, q_dim);
            if (miss_left) add_acc(left, miss_acc, q_dim);

            int max_b_split = (miss_acc.count > 0) ? (nb - 1) : (nb - 2);
            for (int b = 0; b <= max_b_split; ++b) {
              if (col_h[b].count == 0 && (b > 0 || !miss_left || miss_acc.count == 0)) continue;
              if (col_h[b].count > 0) add_acc(left, col_h[b], q_dim);
              int r_cnt = p_count - static_cast<int>(left.count);
              double r_H = p_H - left.H;
              if (r_cnt < min_cnt || r_H < eff_min_hess) break;
              if (left.count < min_cnt || left.H < eff_min_hess) continue;

              double gain = compute_split_gain(left);
              if (gain > cb.gain) {
                cb.valid = true;
                cb.is_cat_split = false;
                cb.is_hi_cat = false;
                cb.feature = j;
                cb.bin_thr = static_cast<uint8_t>(b);
                cb.cat_left_mask = 0ULL;
                cb.missing_go_left = miss_left;
                cb.gain = gain;
              }
            }
          }
        }

        if (cfg.enable_cat_splits && feature_grid.cols[j].is_discrete && nb >= 3 && nb <= 254) {
          uint8_t ord[256];
          int k_act = 0;
          std::array<uint64_t, 4> empty_mask4 = {0ULL, 0ULL, 0ULL, 0ULL};
          for (int b = 0; b < nb; ++b) {
            if (col_h[b].count > 0) {
              ord[k_act++] = static_cast<uint8_t>(b);
            } else {
              empty_mask4[b >> 6] |= (1ULL << (b & 63));
            }
          }
          if (k_act >= 2 && node_stats.count >= std::max(4 * min_cnt, 4 * k_act)) {
            double lam_cat = eff_lam_l + 15.0 * h_bar;
            double key[256];
            for (int p = 0; p < k_act; ++p) {
              uint8_t bv = ord[p];
              key[bv] = col_h[bv].G / (col_h[bv].H + lam_cat);
            }
            std::sort(ord, ord + k_act, [&](uint8_t a, uint8_t b) {
              return (key[a] != key[b]) ? (key[a] < key[b]) : (a < b);
            });
            double cat_pen = (0.5 * static_cast<double>(std::max(0, k_act - 2)) +
                              0.25 * std::log2(static_cast<double>(k_act))) * sigma2;
            const bool use_hi_cat = (nb > 64);
            for (int dir = 0; dir < max_dir; ++dir) {
              bool miss_left = (dir == 0);
              AccT left;
              reset_acc(left, q_dim);
              if (miss_left) add_acc(left, miss_acc, q_dim);
              std::array<uint64_t, 4> mask4 = {0ULL, 0ULL, 0ULL, 0ULL};
              for (int p = 0; p < k_act - 1; ++p) {
                uint8_t bv = ord[p];
                mask4[bv >> 6] |= (1ULL << (bv & 63));
                add_acc(left, col_h[bv], q_dim);
                int r_cnt = p_count - static_cast<int>(left.count);
                double r_H = p_H - left.H;
                if (r_cnt < min_cnt || r_H < eff_min_hess) break;
                if (left.count < min_cnt || left.H < eff_min_hess) continue;

                double gain = compute_split_gain(left) - cat_pen;
                if (gain > cb.gain) {
                  cb.valid = true;
                  cb.is_cat_split = true;
                  cb.is_hi_cat = use_hi_cat;
                  cb.feature = j;
                  cb.bin_thr = 0;
                  cb.missing_go_left = miss_left;
                  cb.gain = gain;
                  if (!use_hi_cat) {
                    cb.cat_left_mask = (left.count > r_cnt) ? (mask4[0] | empty_mask4[0]) : mask4[0];
                  } else {
                    for (int w = 0; w < 4; ++w) {
                      cb.hi_cat_mask[w] = (left.count > r_cnt) ? (mask4[w] | empty_mask4[w]) : mask4[w];
                    }
                  }
                }
              }
            }
          }
        }
      }
    };

    if (inner_threads > 1 && n_eval_c >= 8 && layout.total_slots >= 2048) {
      const int n_ct = std::min(inner_threads, n_eval_c);
      const int step_c = (n_eval_c + n_ct - 1) / n_ct;
      for (int a0 = 0; a0 < n_eval_c; a0 += step_c) {
        int a1 = std::min(n_eval_c, a0 + step_c);
#ifdef _OPENMP
#pragma omp task firstprivate(a0, a1) shared(eval_col_range)
#endif
        {
          eval_col_range(a0, a1);
        }
      }
#ifdef _OPENMP
#pragma omp taskwait
#endif
    } else {
      eval_col_range(0, n_eval_c);
    }

    for (int ci = 0; ci < n_c; ++ci) {
      if (col_best[ci].valid && col_best[ci].gain > best.gain) {
        best = col_best[ci];
      }
    }
    return best;
  }

  template <typename AccT>
  struct PendingNode {
    int node_id = 0;
    int depth = 0;
    int hist_slot = -1;
    int buf_id = 0;
    int begin = 0;
    int end = 0;
    double parent_b_hat = 0.0;
    NodeStats stats;
    SplitEval split;
  };

  struct LeafFinalizeTask {
    int node_id = 0;
    int depth = 0;
    int buf_id = 0;
    int begin = 0;
    int end = 0;
    double parent_b_hat = 0.0;
    NodeStats stats;
  };

  struct TreeFitScratch {
    std::vector<TreeRowData> rdata;
    std::vector<SlopeRowData> slope_rows;
    std::vector<double> row_g2;
    std::vector<int> buf[2];
    std::vector<uint8_t> part_flags;
    std::vector<std::vector<SlopeBinAcc>> slope_slabs;
    std::vector<std::vector<PlainBinAcc>> plain_slabs;
    std::vector<SlopeBinAcc> slope_part;
    std::vector<PlainBinAcc> plain_part;
    // Hoisted ObliviousScratch buffers (eliminates per-tree heap allocations in fit_oblivious_tree_t)
    ColHistLayout obv_layout;
    std::vector<int> obv_leaf_of;
    std::vector<int> obv_row_order;
    std::vector<SlopeBinAcc> obv_slope_hists_a;
    std::vector<SlopeBinAcc> obv_slope_hists_b;
    std::vector<PlainBinAcc> obv_plain_hists_a;
    std::vector<PlainBinAcc> obv_plain_hists_b;
  };

  template <typename AccT>
  static std::vector<std::vector<AccT>>& scratch_slabs(TreeFitScratch& sc) {
    if constexpr (std::is_same_v<AccT, SlopeBinAcc>) return sc.slope_slabs;
    else return sc.plain_slabs;
  }

  template <typename AccT>
  static std::vector<AccT>& scratch_part(TreeFitScratch& sc) {
    if constexpr (std::is_same_v<AccT, SlopeBinAcc>) return sc.slope_part;
    else return sc.plain_part;
  }

  template <typename AccT>
  static std::vector<AccT>& scratch_obv_a(TreeFitScratch& sc) {
    if constexpr (std::is_same_v<AccT, SlopeBinAcc>) return sc.obv_slope_hists_a;
    else return sc.obv_plain_hists_a;
  }

  template <typename AccT>
  static std::vector<AccT>& scratch_obv_b(TreeFitScratch& sc) {
    if constexpr (std::is_same_v<AccT, SlopeBinAcc>) return sc.obv_slope_hists_b;
    else return sc.obv_plain_hists_b;
  }

  template <typename AccT>
  void fit_adaptive_tree_t(const DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                           std::vector<TreeRowData>& rdata, std::vector<double>& row_g2,
                           const NodeStats& root_stats, const std::vector<int>& cols,
                           int m_rows, int max_depth, int max_leaves, int min_cnt,
                           RegimeTree& tree, std::vector<SplitKnot>& out_knots,
                           double round_lr_scale, int inner_threads,
                           TreeFitScratch& sc, uint64_t tree_seed = 0ULL) const {
    const SlopeRowData* slope_rows_ptr = sc.slope_rows.empty() ? nullptr : sc.slope_rows.data();
    const double h_bar = std::max(1e-4, root_stats.H / std::max(1.0, static_cast<double>(m_rows)));
    const double h_ref = (task == TaskType::Regression)
                             ? h_bar
                             : std::sqrt(h_bar * std::max(h_bar, root_stats.H2 / std::max(1e-12, root_stats.H)));
    const double sigma2_root = (task == TaskType::Regression)
                                   ? std::max(1e-10, root_stats.g2_over_h / std::max(1.0, static_cast<double>(m_rows)))
                                   : 1.0;
    const double eff_lam_l = cfg.lambda_level * h_bar;
    const double eff_lam_s = cfg.lambda_slope * h_ref;
    const double tau0 = ((m_rows >= 10000) ? 1.5 : 2.0) * h_bar;

    RegimeNode root_node;
    tree.nodes.push_back(root_node);

    ColHistLayout layout;
    layout.build(feature_grid, cols);
    std::vector<AccT>& part_scratch = scratch_part<AccT>(sc);

    std::vector<int>* buf = sc.buf;
    if (static_cast<int>(buf[0].size()) < m_rows) buf[0].resize(m_rows);
    if (static_cast<int>(buf[1].size()) < m_rows) buf[1].resize(m_rows);
    std::iota(buf[0].begin(), buf[0].begin() + m_rows, 0);
    if (static_cast<int>(sc.part_flags.size()) < m_rows) sc.part_flags.resize(m_rows, 0);
    std::vector<uint8_t>& part_flags = sc.part_flags;

    std::vector<std::vector<AccT>>& hist_slabs = scratch_slabs<AccT>(sc);
    std::vector<int> free_slabs;
    size_t next_new_slab = 0;
    auto alloc_slab = [&]() -> int {
      if (!free_slabs.empty()) {
        int s = free_slabs.back();
        free_slabs.pop_back();
        return s;
      }
      int s = static_cast<int>(next_new_slab++);
      if (next_new_slab > hist_slabs.size()) hist_slabs.emplace_back();
      return s;
    };
    auto release_slab = [&](int s) {
      if (s >= 0) free_slabs.push_back(s);
    };

    std::vector<PendingNode<AccT>> pool;
    std::vector<LeafFinalizeTask> final_leaves;

    PendingNode<AccT> p0;
    p0.node_id = 0;
    p0.depth = 0;
    p0.hist_slot = alloc_slab();
    p0.buf_id = 0;
    p0.begin = 0;
    p0.end = m_rows;
    p0.parent_b_hat = 0.0;
    p0.stats = root_stats;
    build_histograms_t(grid, buf[0].data(), m_rows, cols, layout, rdata, slope_rows_ptr,
                       hist_slabs[p0.hist_slot], part_scratch, inner_threads);
    p0.split = find_best_split_t(feature_grid, cols, layout, hist_slabs[p0.hist_slot], p0.stats, 0, h_bar, h_ref,
                                 sigma2_root, min_cnt, inner_threads, tree_seed ^ 0x9e3779b97f4a7c15ULL);
    if (max_leaves > 1 && p0.depth < max_depth && p0.split.valid) {
      pool.push_back(std::move(p0));
    } else {
      release_slab(p0.hist_slot);
      final_leaves.push_back(LeafFinalizeTask{0, 0, 0, 0, m_rows, 0.0, root_stats});
    }

    int num_leaves = 1;
    while (num_leaves < max_leaves && !pool.empty()) {
      int best_idx = -1;
      double best_g = 0.0;
      for (int k = 0; k < static_cast<int>(pool.size()); ++k) {
        if (pool[k].depth < max_depth && pool[k].split.valid && pool[k].split.gain > best_g) {
          best_g = pool[k].split.gain;
          best_idx = k;
        }
      }
      if (best_idx < 0) break;

      PendingNode<AccT> cur = pool[best_idx];
      pool.erase(pool.begin() + best_idx);

      const SplitEval& sp = cur.split;
      out_knots.push_back(SplitKnot{sp.feature, sp.bin_thr, 0.0f, sp.gain, sp.is_cat_split});

      const int cur_len = cur.end - cur.begin;
      const int src_b = cur.buf_id;
      const int dst_b = src_b ^ 1;
      const int* src_ptr = buf[src_b].data() + cur.begin;
      int* dst_ptr = buf[dst_b].data() + cur.begin;
      uint8_t* pf_ptr = part_flags.data() + cur.begin;
      const uint8_t* bcol = grid.bin_col(sp.feature);
      const bool is_reg = !row_g2.empty();
      const double* g2_ptr = is_reg ? row_g2.data() : nullptr;
      const TreeRowData* rdata_p = rdata.data();

      constexpr int kPartBlk = 8192;
      const int n_pblk = (inner_threads <= 1 || cur_len < 2 * kPartBlk)
                             ? 1
                             : std::min(std::max(2, inner_threads * 2), (cur_len + kPartBlk - 1) / kPartBlk);
      const int pblk_sz = (n_pblk == 1) ? cur_len : ((cur_len + n_pblk - 1) / n_pblk);
      std::vector<int> blk_nl(n_pblk, 0);
      std::vector<double> blk_lg2(n_pblk, 0.0), blk_rg2(n_pblk, 0.0);
      int* blk_nl_p = blk_nl.data();
      double* blk_lg2_p = blk_lg2.data();
      double* blk_rg2_p = blk_rg2.data();

      auto part_count_blk = [src_ptr, pf_ptr, bcol, rdata_p, g2_ptr, is_reg, sp,
                             blk_nl_p, blk_lg2_p, blk_rg2_p](int blk, int r0, int r1) noexcept {
        int cnt_l = 0;
        double lg2 = 0.0, rg2 = 0.0;
        if (sp.is_cat_split) {
          const bool miss_l = sp.missing_go_left;
          if (sp.is_hi_cat) {
            const auto& hm = sp.hi_cat_mask;
            for (int i = r0; i < r1; ++i) {
              int li = src_ptr[i];
              uint8_t bv = bcol[rdata_p[li].row_idx];
              bool gl = (bv == kMissingBin) ? miss_l : ((bv < 254) ? (((hm[bv >> 6] >> (bv & 63)) & 1ULL) != 0ULL) : false);
              pf_ptr[i] = gl ? 1 : 0;
              cnt_l += gl ? 1 : 0;
              if (is_reg) { if (gl) lg2 += g2_ptr[li]; else rg2 += g2_ptr[li]; }
            }
          } else {
            const uint64_t mask = sp.cat_left_mask;
            for (int i = r0; i < r1; ++i) {
              int li = src_ptr[i];
              uint8_t bv = bcol[rdata_p[li].row_idx];
              bool gl = (bv == kMissingBin) ? miss_l : ((bv < 64) ? (((mask >> bv) & 1ULL) != 0ULL) : false);
              pf_ptr[i] = gl ? 1 : 0;
              cnt_l += gl ? 1 : 0;
              if (is_reg) { if (gl) lg2 += g2_ptr[li]; else rg2 += g2_ptr[li]; }
            }
          }
        } else {
          const uint8_t thr = sp.bin_thr;
          const bool miss_l = sp.missing_go_left;
          for (int i = r0; i < r1; ++i) {
            int li = src_ptr[i];
            uint8_t bv = bcol[rdata_p[li].row_idx];
            bool gl = (bv <= thr) | ((bv == kMissingBin) & miss_l);
            pf_ptr[i] = gl ? 1 : 0;
            cnt_l += gl ? 1 : 0;
            if (is_reg) { if (gl) lg2 += g2_ptr[li]; else rg2 += g2_ptr[li]; }
          }
        }
        blk_nl_p[blk] = cnt_l;
        blk_lg2_p[blk] = lg2;
        blk_rg2_p[blk] = rg2;
      };

      if (n_pblk >= 2) {
        for (int blk = 0; blk < n_pblk; ++blk) {
          int r0 = blk * pblk_sz;
          int r1 = std::min(cur_len, r0 + pblk_sz);
          if (r0 >= r1) { blk_nl_p[blk] = 0; blk_lg2_p[blk] = 0.0; blk_rg2_p[blk] = 0.0; continue; }
#ifdef _OPENMP
#pragma omp task firstprivate(blk, r0, r1) shared(part_count_blk)
#endif
          {
            part_count_blk(blk, r0, r1);
          }
        }
#ifdef _OPENMP
#pragma omp taskwait
#endif
      } else {
        part_count_blk(0, 0, cur_len);
      }

      int nL = 0;
      double l_g2 = 0.0, r_g2 = 0.0;
      std::vector<int> off_l(n_pblk, 0), off_r(n_pblk, 0);
      for (int blk = 0; blk < n_pblk; ++blk) {
        int r0 = (n_pblk == 1) ? 0 : (blk * pblk_sz);
        int r1 = (n_pblk == 1) ? cur_len : std::min(cur_len, r0 + pblk_sz);
        if (r0 >= r1) { off_l[blk] = nL; off_r[blk] = cur_len - nL; continue; }
        int bl = blk_nl[blk];
        off_l[blk] = nL;
        off_r[blk] = r0 - nL;
        nL += bl;
        l_g2 += blk_lg2[blk];
        r_g2 += blk_rg2[blk];
      }
      const int nR = cur_len - nL;

      if (n_pblk >= 2) {
        for (int blk = 0; blk < n_pblk; ++blk) {
          int r0 = blk * pblk_sz;
          int r1 = std::min(cur_len, r0 + pblk_sz);
          if (r0 >= r1) continue;
          int wl = off_l[blk];
          int wr = nL + off_r[blk];
#ifdef _OPENMP
#pragma omp task firstprivate(r0, r1, wl, wr, src_ptr, pf_ptr, dst_ptr)
#endif
          {
            for (int i = r0; i < r1; ++i) {
              int li = src_ptr[i];
              if (pf_ptr[i]) dst_ptr[wl++] = li;
              else dst_ptr[wr++] = li;
            }
          }
        }
#ifdef _OPENMP
#pragma omp taskwait
#endif
      } else {
        int wl = 0, wr = nL;
        for (int i = 0; i < cur_len; ++i) {
          int li = src_ptr[i];
          if (pf_ptr[i]) dst_ptr[wl++] = li;
          else dst_ptr[wr++] = li;
        }
      }

      const int l_begin = cur.begin;
      const int l_end = cur.begin + nL;
      const int r_begin = l_end;
      const int r_end = cur.end;

      int l_id = static_cast<int>(tree.nodes.size());
      int r_id = l_id + 1;
      RegimeNode& pnd = tree.nodes[cur.node_id];
      pnd.set_leaf(false);
      pnd.set_cat_split(sp.is_cat_split);
      pnd.set_hi_cat(sp.is_cat_split && sp.is_hi_cat);
      pnd.set_missing_go_left(sp.missing_go_left);
      pnd.feature = sp.feature;
      pnd.bin_thr = sp.bin_thr;
      pnd.left_child = l_id;
      pnd.right_child = r_id;
      if (sp.is_cat_split && sp.is_hi_cat) {
        uint64_t midx = static_cast<uint64_t>(tree.hi_cat_masks.size());
        tree.hi_cat_masks.push_back(sp.hi_cat_mask);
        pnd.cat_left_mask = midx;
      } else {
        pnd.cat_left_mask = sp.cat_left_mask;
      }
      pnd.delta_b = 0.0f;
      for (int m = 0; m < kMaxQ; ++m) {
        pnd.delta_u[m] = 0.0f;
        pnd.psi_mu[m] = 0.0f;
        pnd.psi_rad[m] = 0.0f;
      }

      RegimeNode ln, rn;
      tree.nodes.push_back(ln);
      tree.nodes.push_back(rn);
      num_leaves += 1;

      double cur_lam_l = eff_lam_l * (1.0 + 0.15 * cur.depth);
      double cur_b_hat = std::clamp((-cur.stats.G + tau0 * cur.parent_b_hat) / (cur.stats.H + cur_lam_l + tau0),
                                    -5.0, 5.0);

      int next_d = cur.depth + 1;
      bool will_expand = !cols.empty() && next_d < max_depth && (num_leaves) < max_leaves &&
                         (nL >= 2 * min_cnt || nR >= 2 * min_cnt);
      if (will_expand) {
        bool left_smaller = (nL <= nR);
        int small_slab = alloc_slab();
        int large_slab = cur.hist_slot; // Reuse parent's slab in-place via sub_inplace!
        const int* small_rows_ptr = buf[dst_b].data() + (left_smaller ? l_begin : r_begin);
        const int small_n = left_smaller ? nL : nR;
        build_histograms_t(grid, small_rows_ptr, small_n, cols, layout, rdata, slope_rows_ptr,
                           hist_slabs[small_slab], part_scratch, inner_threads);
        AccT* l_ptr = hist_slabs[large_slab].data();
        const AccT* s_ptr = hist_slabs[small_slab].data();
        for (size_t sl = 0; sl < layout.total_slots; ++sl) {
          sub_acc_inplace(l_ptr[sl], s_ptr[sl], q_dim);
        }

        int l_slab = left_smaller ? small_slab : large_slab;
        int r_slab = left_smaller ? large_slab : small_slab;
        const int nb0 = layout.col_nb[0];
        NodeStats l_stats = node_stats_from_hist_t(hist_slabs[l_slab].data(), nb0, l_g2, cur.stats.H2 * (static_cast<double>(nL) / std::max(1, cur_len)));
        NodeStats r_stats = node_stats_from_hist_t(hist_slabs[r_slab].data(), nb0, r_g2, cur.stats.H2 * (static_cast<double>(nR) / std::max(1, cur_len)));

        if (nL >= 2 * min_cnt) {
          PendingNode<AccT> pl;
          pl.node_id = l_id; pl.depth = next_d; pl.hist_slot = l_slab;
          pl.buf_id = dst_b; pl.begin = l_begin; pl.end = l_end;
          pl.parent_b_hat = cur_b_hat; pl.stats = l_stats;
          pl.split = find_best_split_t(feature_grid, cols, layout, hist_slabs[l_slab], l_stats, next_d,
                                       h_bar, h_ref, sigma2_root, min_cnt, inner_threads,
                                       tree_seed ^ (static_cast<uint64_t>(l_id + 1) * 0x9e3779b97f4a7c15ULL));
          if (pl.split.valid) {
            pool.push_back(std::move(pl));
          } else {
            release_slab(l_slab);
            final_leaves.push_back(LeafFinalizeTask{l_id, next_d, dst_b, l_begin, l_end, cur_b_hat, l_stats});
          }
        } else {
          release_slab(l_slab);
          final_leaves.push_back(LeafFinalizeTask{l_id, next_d, dst_b, l_begin, l_end, cur_b_hat, l_stats});
        }

        if (nR >= 2 * min_cnt) {
          PendingNode<AccT> pr;
          pr.node_id = r_id; pr.depth = next_d; pr.hist_slot = r_slab;
          pr.buf_id = dst_b; pr.begin = r_begin; pr.end = r_end;
          pr.parent_b_hat = cur_b_hat; pr.stats = r_stats;
          pr.split = find_best_split_t(feature_grid, cols, layout, hist_slabs[r_slab], r_stats, next_d,
                                       h_bar, h_ref, sigma2_root, min_cnt, inner_threads,
                                       tree_seed ^ (static_cast<uint64_t>(r_id + 1) * 0x9e3779b97f4a7c15ULL));
          if (pr.split.valid) {
            pool.push_back(std::move(pr));
          } else {
            release_slab(r_slab);
            final_leaves.push_back(LeafFinalizeTask{r_id, next_d, dst_b, r_begin, r_end, cur_b_hat, r_stats});
          }
        } else {
          release_slab(r_slab);
          final_leaves.push_back(LeafFinalizeTask{r_id, next_d, dst_b, r_begin, r_end, cur_b_hat, r_stats});
        }
      } else {
        release_slab(cur.hist_slot);
        NodeStats l_stats = compute_node_stats(buf[dst_b].data() + l_begin, nL, rdata, slope_rows_ptr, g2_ptr, inner_threads);
        NodeStats r_stats = compute_node_stats(buf[dst_b].data() + r_begin, nR, rdata, slope_rows_ptr, g2_ptr, inner_threads);
        final_leaves.push_back(LeafFinalizeTask{l_id, next_d, dst_b, l_begin, l_end, cur_b_hat, l_stats});
        final_leaves.push_back(LeafFinalizeTask{r_id, next_d, dst_b, r_begin, r_end, cur_b_hat, r_stats});
      }
    }

    for (auto& rem : pool) {
      release_slab(rem.hist_slot);
      final_leaves.push_back(LeafFinalizeTask{rem.node_id, rem.depth, rem.buf_id, rem.begin, rem.end,
                                              rem.parent_b_hat, rem.stats});
    }

    const int n_final = static_cast<int>(final_leaves.size());
    auto finish_leaf_range = [&](int f0, int f1) {
      for (int fi = f0; fi < f1; ++fi) {
        const auto& lf = final_leaves[fi];
        RegimeNode& nd = tree.nodes[lf.node_id];
        double sigma2_leaf = (task == TaskType::Regression)
                                 ? std::max({1e-10, 0.02 * sigma2_root,
                                             lf.stats.g2_over_h / static_cast<double>(std::max(1, lf.stats.count))})
                                 : 1.0;
        double lam_l_d = eff_lam_l * (1.0 + 0.15 * lf.depth);
        double lam_s_d = eff_lam_s * (1.0 + 0.35 * lf.depth);
        double eff_lam_l1 = (cfg.lambda_l1 > 0.0) ? (cfg.lambda_l1 * std::sqrt(std::max(1e-12, sigma2_leaf * h_bar))) : 0.0;
        double db = 0.0;
        double du[kMaxQ] = {0.0};
        float mu[kMaxQ] = {0.0f};
        float rad[kMaxQ] = {0.0f};
        finalize_leaf_params(buf[lf.buf_id].data() + lf.begin, lf.end - lf.begin, rdata, lf.stats,
                             lf.parent_b_hat, lam_l_d, lam_s_d, tau0, sigma2_leaf, round_lr_scale,
                             db, du, mu, rad, eff_lam_l1);
        nd.delta_b = static_cast<float>(db);
        for (int m = 0; m < kMaxQ; ++m) {
          nd.delta_u[m] = static_cast<float>(du[m]);
          nd.psi_mu[m] = mu[m];
          nd.psi_rad[m] = rad[m];
        }
      }
    };

    if (inner_threads > 1 && n_final >= 4 && m_rows >= 8192) {
      const int n_lt = std::min(inner_threads, n_final);
      const int step_l = (n_final + n_lt - 1) / n_lt;
      for (int f0 = 0; f0 < n_final; f0 += step_l) {
        int f1 = std::min(n_final, f0 + step_l);
#ifdef _OPENMP
#pragma omp task firstprivate(f0, f1) shared(finish_leaf_range)
#endif
        {
          finish_leaf_range(f0, f1);
        }
      }
#ifdef _OPENMP
#pragma omp taskwait
#endif
    } else {
      finish_leaf_range(0, n_final);
    }
  }

  void fit_adaptive_tree(const DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                         const std::vector<int>& sub_idx, const std::vector<int>& cols,
                         const double* g_sub, const double* h_sub, const double* psi_rm,
                         int max_depth, int max_leaves, int min_cnt,
                         RegimeTree& tree, std::vector<SplitKnot>& out_knots,
                         double round_lr_scale = 1.0, int inner_threads = 1,
                         TreeFitScratch* ext_scratch = nullptr,
                         bool has_weights = false, uint64_t tree_seed = 0ULL) const {
    tree.nodes.clear();
    tree.hi_cat_masks.clear();
    tree.nodes.reserve(max_leaves * 2 + 1);
    const int m_rows = static_cast<int>(sub_idx.size());
    if (m_rows <= 0) return;

    TreeFitScratch local_sc;
    TreeFitScratch& sc = ext_scratch ? *ext_scratch : local_sc;
    NodeStats root_stats;
    build_tree_row_data_and_root(sub_idx, g_sub, h_sub, psi_rm, inner_threads, sc.rdata, sc.slope_rows, sc.row_g2, root_stats, has_weights);
    if (!sc.row_g2.empty()) {
      double sigma2_r = std::max(1e-10, root_stats.g2_over_h / std::max(1.0, static_cast<double>(m_rows)));
      const double g2_cap = 25.0 * sigma2_r;
      for (int li = 0; li < m_rows; ++li) {
        if (sc.row_g2[li] > g2_cap) sc.row_g2[li] = g2_cap;
      }
    }

    if (q_dim > 0) {
      fit_adaptive_tree_t<SlopeBinAcc>(feature_grid, grid, sc.rdata, sc.row_g2, root_stats, cols,
                                       m_rows, max_depth, max_leaves, min_cnt, tree, out_knots,
                                       round_lr_scale, inner_threads, sc, tree_seed);
    } else {
      fit_adaptive_tree_t<PlainBinAcc>(feature_grid, grid, sc.rdata, sc.row_g2, root_stats, cols,
                                       m_rows, max_depth, max_leaves, min_cnt, tree, out_knots,
                                       round_lr_scale, inner_threads, sc, tree_seed);
    }
  }

  template <typename AccT>
  void fit_oblivious_tree_t(const DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                            const std::vector<TreeRowData>& rdata, const std::vector<double>& row_g2,
                            const NodeStats& root_stats, const std::vector<int>& cols,
                            int m_rows, int max_depth, int min_cnt,
                            RegimeTree& tree, std::vector<SplitKnot>& out_knots,
                            double round_lr_scale, int inner_threads,
                            TreeFitScratch& sc) const {
    const SlopeRowData* slope_rows_ptr = sc.slope_rows.empty() ? nullptr : sc.slope_rows.data();
    const double h_bar = std::max(1e-4, root_stats.H / std::max(1.0, static_cast<double>(m_rows)));
    const double h_ref = (task == TaskType::Regression)
                             ? h_bar
                             : std::sqrt(h_bar * std::max(h_bar, root_stats.H2 / std::max(1e-12, root_stats.H)));
    const double sigma2_root = (task == TaskType::Regression)
                                   ? std::max(1e-10, root_stats.g2_over_h / std::max(1.0, static_cast<double>(m_rows)))
                                   : 1.0;
    const double eff_min_hess = cfg.min_child_hess * std::max(h_bar, 0.25 * h_ref);
    const double eff_lam_l = cfg.lambda_level * h_bar;
    const double eff_lam_s = cfg.lambda_slope * h_ref;
    const double tau0 = ((m_rows >= 10000) ? 1.5 : 2.0) * h_bar;

    ColHistLayout& layout = sc.obv_layout;
    layout.build(feature_grid, cols);
    std::vector<AccT>& part_scratch = scratch_part<AccT>(sc);

    const int eff_d = std::clamp(max_depth, 1, 6);
    const size_t slot_stride = layout.total_slots;
    const int max_obv_leaves = 1 << eff_d;
    std::vector<int>& leaf_of = sc.obv_leaf_of;
    if (static_cast<int>(leaf_of.size()) < m_rows) leaf_of.resize(m_rows);
    std::fill(leaf_of.begin(), leaf_of.begin() + m_rows, 0);

    std::vector<int>& row_order = sc.obv_row_order;
    if (static_cast<int>(row_order.size()) < m_rows) row_order.resize(m_rows);

    std::vector<AccT>& hists_a = scratch_obv_a<AccT>(sc);
    std::vector<AccT>& hists_b = scratch_obv_b<AccT>(sc);
    const size_t max_hist_elems = static_cast<size_t>(max_obv_leaves) * slot_stride;
    if (hists_a.size() < max_hist_elems) hists_a.resize(max_hist_elems);
    if (hists_b.size() < max_hist_elems) hists_b.resize(max_hist_elems);
    AccT* cur_hists = hists_a.data();
    AccT* prev_hists = hists_b.data();

    int n_leaves = 1;
    const int n_c = static_cast<int>(cols.size());
    int leaf_cnt[64];
    int leaf_off[65];
    int leaf_cur[64];

    for (int d = 0; d < eff_d; ++d) {
      if (d == 0) {
        leaf_cnt[0] = m_rows;
        leaf_off[0] = 0;
        leaf_off[1] = m_rows;
        std::iota(row_order.begin(), row_order.begin() + m_rows, 0);
        build_histograms_ptr_t(grid, row_order.data(), m_rows, cols, layout, rdata, slope_rows_ptr,
                               cur_hists, part_scratch, inner_threads);
      } else {
        std::fill(leaf_cnt, leaf_cnt + n_leaves, 0);
        for (int k = 0; k < m_rows; ++k) leaf_cnt[leaf_of[k]]++;
        leaf_off[0] = 0;
        for (int l = 0; l < n_leaves; ++l) {
          leaf_off[l + 1] = leaf_off[l] + leaf_cnt[l];
          leaf_cur[l] = leaf_off[l];
        }
        for (int k = 0; k < m_rows; ++k) row_order[leaf_cur[leaf_of[k]]++] = k;

        const int prev_leaves = n_leaves >> 1;
        if (prev_leaves == 1) {
          bool left_smaller = (leaf_cnt[0] <= leaf_cnt[1]);
          int small_ch = left_smaller ? 0 : 1;
          int large_ch = left_smaller ? 1 : 0;
          AccT* small_dst = cur_hists + static_cast<size_t>(small_ch) * slot_stride;
          AccT* large_dst = cur_hists + static_cast<size_t>(large_ch) * slot_stride;
          build_histograms_ptr_t(grid, row_order.data() + leaf_off[small_ch], leaf_cnt[small_ch],
                                 cols, layout, rdata, slope_rows_ptr, small_dst, part_scratch, inner_threads);
          for (size_t s = 0; s < slot_stride; ++s) {
            sub_acc_from(large_dst[s], prev_hists[s], small_dst[s], q_dim);
          }
        } else {
          auto build_pair = [&](int pl) {
            int l_ch = 2 * pl;
            int r_ch = 2 * pl + 1;
            bool left_smaller = (leaf_cnt[l_ch] <= leaf_cnt[r_ch]);
            int small_ch = left_smaller ? l_ch : r_ch;
            int large_ch = left_smaller ? r_ch : l_ch;
            AccT* small_dst = cur_hists + static_cast<size_t>(small_ch) * slot_stride;
            AccT* large_dst = cur_hists + static_cast<size_t>(large_ch) * slot_stride;
            const AccT* prev_src = prev_hists + static_cast<size_t>(pl) * slot_stride;
            std::vector<AccT> dummy_scratch;
            build_histograms_ptr_t(grid, row_order.data() + leaf_off[small_ch], leaf_cnt[small_ch],
                                   cols, layout, rdata, slope_rows_ptr, small_dst, dummy_scratch, 1);
            for (size_t s = 0; s < slot_stride; ++s) {
              sub_acc_from(large_dst[s], prev_src[s], small_dst[s], q_dim);
            }
          };

          if (inner_threads > 1 && m_rows >= 8192) {
            for (int pl = 0; pl < prev_leaves; ++pl) {
#ifdef _OPENMP
#pragma omp task firstprivate(pl) shared(build_pair)
#endif
              {
                build_pair(pl);
              }
            }
#ifdef _OPENMP
#pragma omp taskwait
#endif
          } else {
            for (int pl = 0; pl < prev_leaves; ++pl) build_pair(pl);
          }
        }
      }

      double lam_l_d = eff_lam_l * (1.0 + 0.15 * d);
      double lam_s_d = eff_lam_s * (1.0 + 0.35 * d);
      double gamma_pen = cfg.min_split_t2 * sigma2_root;

      AccT parents[64];
      double p_mu[64 * kMaxQ] = {};
      double parent_scores[64];
      for (int l = 0; l < n_leaves; ++l) {
        reset_acc(parents[l], q_dim);
        if (n_c > 0) {
          const AccT* lh = cur_hists + static_cast<size_t>(l) * slot_stride;
          int nb0 = layout.col_nb[0];
          for (int s = 0; s <= nb0; ++s) add_acc(parents[l], lh[s], q_dim);
        }
        double inv_Hp = 1.0 / std::max(1e-12, parents[l].H);
        double* mu_l = p_mu + static_cast<size_t>(l) * kMaxQ;
        if constexpr (std::is_same_v<AccT, SlopeBinAcc>) {
          for (int m = 0; m < q_dim; ++m) mu_l[m] = parents[l].W[m] * inv_Hp;
        }
        parent_scores[l] = eval_side_score_t(parents[l], mu_l, lam_l_d, lam_s_d, eff_min_hess, min_cnt);
      }

      struct ObvSplitCand {
        bool valid = false;
        bool is_cat = false;
        int feature = -1;
        uint8_t thr = 0;
        uint64_t cat_mask = 0ULL;
        bool miss_left = true;
        double gain = 0.0;
      };
      std::vector<ObvSplitCand> col_best(n_c);
      auto eval_obv_cols = [&](int c0, int c1) {
        AccT lefts[64];
        for (int ci = c0; ci < c1; ++ci) {
          int j = cols[ci];
          if (feature_grid.cols[j].is_constant && !feature_grid.cols[j].has_missing) continue;
          int nb = layout.col_nb[ci];
          size_t col_off_ci = layout.col_off[ci];
          size_t col_miss_idx = col_off_ci + static_cast<size_t>(nb);
          bool has_miss = false;
          for (int l = 0; l < n_leaves; ++l) {
            if (cur_hists[static_cast<size_t>(l) * slot_stride + col_miss_idx].count > 0) {
              has_miss = true;
              break;
            }
          }
          if (nb <= 1 && !has_miss) continue;

          ObvSplitCand& cb = col_best[ci];
          int max_dir = has_miss ? 2 : 1;
          int max_b_split = has_miss ? (nb - 1) : (nb - 2);
          const bool is_nom_cat_obv = cfg.enable_cat_splits && feature_grid.cols[j].is_categorical && nb >= 3 && nb <= 64;
          if (!is_nom_cat_obv) {
            for (int dir = 0; dir < max_dir; ++dir) {
              bool miss_left = (dir == 0);
              for (int l = 0; l < n_leaves; ++l) {
                reset_acc(lefts[l], q_dim);
                if (miss_left) add_acc(lefts[l], cur_hists[static_cast<size_t>(l) * slot_stride + col_miss_idx], q_dim);
              }

              for (int b = 0; b <= max_b_split; ++b) {
                double raw_gain = 0.0;
                int n_split = 0;
                for (int l = 0; l < n_leaves; ++l) {
                  const AccT* col_h = cur_hists + static_cast<size_t>(l) * slot_stride + col_off_ci;
                  if (col_h[b].count > 0) add_acc(lefts[l], col_h[b], q_dim);
                  int r_cnt = static_cast<int>(parents[l].count - lefts[l].count);
                  double r_H = parents[l].H - lefts[l].H;
                  if (lefts[l].count < min_cnt || r_cnt < min_cnt ||
                      lefts[l].H < eff_min_hess || r_H < eff_min_hess) continue;
                  AccT right;
                  sub_acc_from(right, parents[l], lefts[l], q_dim);
                  const double* mu_l = p_mu + static_cast<size_t>(l) * kMaxQ;
                  double sl = eval_side_score_t(lefts[l], mu_l, lam_l_d, lam_s_d, eff_min_hess, min_cnt);
                  double sr = eval_side_score_t(right, mu_l, lam_l_d, lam_s_d, eff_min_hess, min_cnt);
                  raw_gain += (sl + sr - parent_scores[l]);
                  n_split++;
                }
                double level_pen = gamma_pen * (0.65 * static_cast<double>(n_split) + 0.35);
                double total_gain = raw_gain - level_pen;
                if (n_split > 0 && total_gain > cb.gain) {
                  cb.valid = true;
                  cb.is_cat = false;
                  cb.feature = j;
                  cb.thr = static_cast<uint8_t>(b);
                  cb.cat_mask = 0ULL;
                  cb.miss_left = miss_left;
                  cb.gain = total_gain;
                }
              }
            }
          }

          if (cfg.enable_cat_splits && feature_grid.cols[j].is_discrete && nb >= 3 && nb <= 64) {
            uint8_t ord[64];
            int k_act = 0;
            uint64_t empty_mask = 0ULL;
            double sum_G_b[64] = {};
            double sum_H_b[64] = {};
            int sum_c_b[64] = {};
            for (int b = 0; b < nb; ++b) {
              for (int l = 0; l < n_leaves; ++l) {
                const AccT& acc_lb = cur_hists[static_cast<size_t>(l) * slot_stride + col_off_ci + static_cast<size_t>(b)];
                sum_G_b[b] += acc_lb.G;
                sum_H_b[b] += acc_lb.H;
                sum_c_b[b] += static_cast<int>(acc_lb.count);
              }
              if (sum_c_b[b] > 0) ord[k_act++] = static_cast<uint8_t>(b);
              else empty_mask |= (1ULL << b);
            }
            if (k_act >= 2 && m_rows >= std::max(4 * min_cnt, 4 * k_act)) {
              double key_b[64] = {};
              for (int p = 0; p < k_act; ++p) {
                uint8_t bv = ord[p];
                key_b[bv] = sum_G_b[bv] / (sum_H_b[bv] + lam_l_d + 15.0 * h_bar);
              }
              std::sort(ord, ord + k_act, [&](uint8_t a, uint8_t b) {
                return (key_b[a] != key_b[b]) ? (key_b[a] < key_b[b]) : (a < b);
              });
              double cat_pen = (0.4 * static_cast<double>(std::max(0, k_act - 2)) +
                                0.25 * std::log2(static_cast<double>(k_act))) * sigma2_root;
              for (int dir = 0; dir < max_dir; ++dir) {
                bool miss_left = (dir == 0);
                for (int l = 0; l < n_leaves; ++l) {
                  reset_acc(lefts[l], q_dim);
                  if (miss_left) add_acc(lefts[l], cur_hists[static_cast<size_t>(l) * slot_stride + col_miss_idx], q_dim);
                }
                uint64_t mask = 0ULL;
                for (int p = 0; p < k_act - 1; ++p) {
                  uint8_t bv = ord[p];
                  mask |= (1ULL << bv);
                  double raw_gain = 0.0;
                  int n_split = 0;
                  for (int l = 0; l < n_leaves; ++l) {
                    const AccT* col_h = cur_hists + static_cast<size_t>(l) * slot_stride + col_off_ci;
                    if (col_h[bv].count > 0) add_acc(lefts[l], col_h[bv], q_dim);
                    int r_cnt = static_cast<int>(parents[l].count - lefts[l].count);
                    double r_H = parents[l].H - lefts[l].H;
                    if (lefts[l].count < min_cnt || r_cnt < min_cnt ||
                        lefts[l].H < eff_min_hess || r_H < eff_min_hess) continue;
                    AccT right;
                    sub_acc_from(right, parents[l], lefts[l], q_dim);
                    const double* mu_l = p_mu + static_cast<size_t>(l) * kMaxQ;
                    double sl = eval_side_score_t(lefts[l], mu_l, lam_l_d, lam_s_d, eff_min_hess, min_cnt);
                    double sr = eval_side_score_t(right, mu_l, lam_l_d, lam_s_d, eff_min_hess, min_cnt);
                    raw_gain += (sl + sr - parent_scores[l]);
                    n_split++;
                  }
                  double level_pen = gamma_pen * (0.65 * static_cast<double>(n_split) + 0.35) + cat_pen;
                  double total_gain = raw_gain - level_pen;
                  if (n_split > 0 && total_gain > cb.gain) {
                    cb.valid = true;
                    cb.is_cat = true;
                    cb.feature = j;
                    cb.thr = 0;
                    cb.cat_mask = mask | (miss_left ? empty_mask : 0ULL);
                    cb.miss_left = miss_left;
                    cb.gain = total_gain;
                  }
                }
              }
            }
          }
        }
      };

      if (inner_threads > 1 && n_c >= 8 && m_rows >= 2048) {
        const int n_ct = std::min(inner_threads, n_c);
        const int step_c = (n_c + n_ct - 1) / n_ct;
        for (int c0 = 0; c0 < n_c; c0 += step_c) {
          int c1 = std::min(n_c, c0 + step_c);
#ifdef _OPENMP
#pragma omp task firstprivate(c0, c1) shared(eval_obv_cols)
#endif
          {
            eval_obv_cols(c0, c1);
          }
        }
#ifdef _OPENMP
#pragma omp taskwait
#endif
      } else {
        eval_obv_cols(0, n_c);
      }

      int best_f = -1;
      uint8_t best_b = 0;
      uint64_t best_mask = 0ULL;
      bool best_is_cat = false;
      bool best_ml = true;
      double best_gain = 0.0;
      for (int ci = 0; ci < n_c; ++ci) {
        if (col_best[ci].valid && col_best[ci].gain > best_gain) {
          best_gain = col_best[ci].gain;
          best_f = col_best[ci].feature;
          best_b = col_best[ci].thr;
          best_mask = col_best[ci].cat_mask;
          best_is_cat = col_best[ci].is_cat;
          best_ml = col_best[ci].miss_left;
        }
      }

      if (best_f < 0) break;
      out_knots.push_back(SplitKnot{best_f, best_b, 0.0f, best_gain, best_is_cat});
      tree.obv_feature.push_back(best_f);
      tree.obv_bin_thr.push_back(best_b);
      tree.obv_miss_left.push_back(best_ml);
      tree.obv_cat_mask.push_back(best_mask);
      tree.obv_is_cat.push_back(best_is_cat ? 1u : 0u);

      const uint8_t* bcol = grid.bin_col(best_f);
      const TreeRowData* rdata_p = rdata.data();
      int* leaf_of_p = leaf_of.data();
      auto update_leaf_range = [bcol, rdata_p, leaf_of_p, best_ml, best_is_cat, best_mask, best_b](int r0, int r1) noexcept {
        if (!best_is_cat) {
          for (int k = r0; k < r1; ++k) {
            uint8_t b = bcol[rdata_p[k].row_idx];
            bool go_left = (b <= best_b) | ((b == kMissingBin) & best_ml);
            leaf_of_p[k] = (leaf_of_p[k] << 1) | (go_left ? 0 : 1);
          }
        } else {
          for (int k = r0; k < r1; ++k) {
            uint8_t b = bcol[rdata_p[k].row_idx];
            bool go_left = (b == kMissingBin) ? best_ml : (b < 64 && (((best_mask >> b) & 1ULL) != 0ULL));
            leaf_of_p[k] = (leaf_of_p[k] << 1) | (go_left ? 0 : 1);
          }
        }
      };

      if (inner_threads > 1 && m_rows >= 16384) {
        const int n_ut = std::min(inner_threads * 2, (m_rows + 8191) / 8192);
        const int u_step = (m_rows + n_ut - 1) / n_ut;
        for (int r0 = 0; r0 < m_rows; r0 += u_step) {
          int r1 = std::min(m_rows, r0 + u_step);
#ifdef _OPENMP
#pragma omp task firstprivate(r0, r1) shared(update_leaf_range)
#endif
          {
            update_leaf_range(r0, r1);
          }
        }
#ifdef _OPENMP
#pragma omp taskwait
#endif
      } else {
        update_leaf_range(0, m_rows);
      }

      std::swap(cur_hists, prev_hists);
      n_leaves <<= 1;
    }

    tree.depth = static_cast<int>(tree.obv_feature.size());
    int final_leaves = 1 << tree.depth;
    tree.obv_leaf_b.assign(final_leaves, 0.0);
    tree.obv_leaf_u.assign(static_cast<size_t>(final_leaves) * std::max(1, q_dim), 0.0);
    if (q_dim > 0) {
      tree.obv_leaf_mu.assign(static_cast<size_t>(final_leaves) * q_dim, 0.0f);
      tree.obv_leaf_rad.assign(static_cast<size_t>(final_leaves) * q_dim, 0.0f);
    }

    std::fill(leaf_cnt, leaf_cnt + final_leaves, 0);
    for (int k = 0; k < m_rows; ++k) leaf_cnt[leaf_of[k]]++;
    leaf_off[0] = 0;
    for (int l = 0; l < final_leaves; ++l) {
      leaf_off[l + 1] = leaf_off[l] + leaf_cnt[l];
      leaf_cur[l] = leaf_off[l];
    }
    for (int k = 0; k < m_rows; ++k) row_order[leaf_cur[leaf_of[k]]++] = k;

    double root_b_hat = std::clamp((-root_stats.G) / (root_stats.H + eff_lam_l + tau0), -5.0, 5.0);
    const double* g2_ptr = row_g2.empty() ? nullptr : row_g2.data();
    const double lam_l_leaf = eff_lam_l * (1.0 + 0.15 * tree.depth);
    const double lam_s_leaf = eff_lam_s * (1.0 + 0.35 * tree.depth);

    auto finish_obv_leaves = [&](int l0, int l1) {
      for (int l = l0; l < l1; ++l) {
        if (leaf_cnt[l] <= 0) continue;
        const int* l_rows = row_order.data() + leaf_off[l];
        NodeStats leaf_st = compute_node_stats(l_rows, leaf_cnt[l], rdata, slope_rows_ptr, g2_ptr, 1);
        double sigma2_leaf = (task == TaskType::Regression)
                                 ? std::max({1e-10, 0.1 * sigma2_root,
                                             leaf_st.g2_over_h / static_cast<double>(std::max(1, leaf_st.count))})
                                 : 1.0;
        double db = 0.0;
        double du[kMaxQ] = {0.0};
        float mu[kMaxQ] = {0.0f};
        float rad[kMaxQ] = {0.0f};
        double tiny_pen = (leaf_st.count < min_cnt)
                              ? (eff_lam_l * static_cast<double>(min_cnt) / static_cast<double>(std::max(1, leaf_st.count)))
                              : 0.0;
        finalize_leaf_params(l_rows, leaf_cnt[l], rdata,
                             leaf_st, root_b_hat, lam_l_leaf + tiny_pen, lam_s_leaf + 3.0 * tiny_pen,
                             tau0, sigma2_leaf, round_lr_scale, db, du, mu, rad);
        tree.obv_leaf_b[l] = db;
        for (int m = 0; m < q_dim; ++m) {
          size_t off = static_cast<size_t>(l) * q_dim + m;
          tree.obv_leaf_u[off] = du[m];
          tree.obv_leaf_mu[off] = mu[m];
          tree.obv_leaf_rad[off] = rad[m];
        }
      }
    };

    if (inner_threads > 1 && final_leaves >= 4 && m_rows >= 4096) {
      const int n_lt = std::min(inner_threads, final_leaves);
      const int step_l = (final_leaves + n_lt - 1) / n_lt;
      for (int l0 = 0; l0 < final_leaves; l0 += step_l) {
        int l1 = std::min(final_leaves, l0 + step_l);
#ifdef _OPENMP
#pragma omp task firstprivate(l0, l1) shared(finish_obv_leaves)
#endif
        {
          finish_obv_leaves(l0, l1);
        }
      }
#ifdef _OPENMP
#pragma omp taskwait
#endif
    } else {
      finish_obv_leaves(0, final_leaves);
    }
  }

  void fit_oblivious_tree(const DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                          const std::vector<int>& sub_idx, const std::vector<int>& cols,
                          const double* g_sub, const double* h_sub, const double* psi_rm,
                          int max_depth, int min_cnt,
                          RegimeTree& tree, std::vector<SplitKnot>& out_knots,
                          double round_lr_scale = 1.0, int inner_threads = 1,
                          TreeFitScratch* ext_scratch = nullptr,
                          bool has_weights = false) const {
    const int m_rows = static_cast<int>(sub_idx.size());
    tree.obv_feature.clear();
    tree.obv_bin_thr.clear();
    tree.obv_miss_left.clear();
    tree.obv_cat_mask.clear();
    tree.obv_is_cat.clear();
    tree.obv_leaf_mu.clear();
    tree.obv_leaf_rad.clear();
    if (m_rows <= 0) {
      tree.depth = 0;
      tree.obv_leaf_b.assign(1, 0.0);
      tree.obv_leaf_u.assign(std::max(1, q_dim), 0.0);
      return;
    }

    TreeFitScratch local_sc;
    TreeFitScratch& sc = ext_scratch ? *ext_scratch : local_sc;
    NodeStats root_stats;
    build_tree_row_data_and_root(sub_idx, g_sub, h_sub, psi_rm, inner_threads, sc.rdata, sc.slope_rows, sc.row_g2, root_stats, has_weights);
    if (!sc.row_g2.empty()) {
      double sigma2_r = std::max(1e-10, root_stats.g2_over_h / std::max(1.0, static_cast<double>(m_rows)));
      const double g2_cap = 25.0 * sigma2_r;
      for (int li = 0; li < m_rows; ++li) {
        if (sc.row_g2[li] > g2_cap) sc.row_g2[li] = g2_cap;
      }
    }

    if (q_dim > 0) {
      fit_oblivious_tree_t<SlopeBinAcc>(feature_grid, grid, sc.rdata, sc.row_g2, root_stats, cols,
                                        m_rows, max_depth, min_cnt, tree, out_knots,
                                        round_lr_scale, inner_threads, sc);
    } else {
      fit_oblivious_tree_t<PlainBinAcc>(feature_grid, grid, sc.rdata, sc.row_g2, root_stats, cols,
                                        m_rows, max_depth, min_cnt, tree, out_knots,
                                        round_lr_scale, inner_threads, sc);
    }
  }
};

} // namespace tabweave

#endif // TABWEAVE_REGIME_TREES_HPP

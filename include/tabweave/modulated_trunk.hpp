#ifndef TABWEAVE_MODULATED_TRUNK_HPP
#define TABWEAVE_MODULATED_TRUNK_HPP

#include "math_primitives.hpp"
#include "quantized_grid.hpp"
#include "spectral_anchor.hpp"
#ifdef TABWEAVE_USE_METAL
#include "metal_backend.hpp"
#include <memory>
#endif
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace tabweave {

using RowMatXf = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using RowMatU8 = Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

inline RowMatXf transpose_to_rowmajor(const Eigen::MatrixXf& src) {
  const int R = static_cast<int>(src.rows());
  const int C = static_cast<int>(src.cols());
  RowMatXf dst(R, C);
  if (R <= 0 || C <= 0) return dst;
  constexpr int kRowBlk = 64;
  const int n_rb = (R + kRowBlk - 1) / kRowBlk;
#ifdef _OPENMP
  const bool par = (n_rb >= 2) && (static_cast<size_t>(R) * static_cast<size_t>(C) >= 32768u) && !omp_in_parallel();
#pragma omp parallel for schedule(static) if (par)
#endif
  for (int rb = 0; rb < n_rb; ++rb) {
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
  }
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
  const char* log_label = "ResidualMLP";
  int verbose = 0;
  math::LogFn log_fn = nullptr;
  bool has_deadline = false;
  std::chrono::steady_clock::time_point deadline{};
  bool two_cycle_cosine = false; // Intact Cycle-1 cosine + conditional Cycle-2 warm-cosine polish + SWA-2 for DirectTabM
  bool allow_cycle2 = true;
  int cycle1_epochs_cfg = 0;     // Primary cosine cycle length (if 0, uses max_epochs)
  double ref_s2_loss = -1.0;     // Step-2 SlopeTrees active-metric work loss for Cycle-2 & Fold-0 attention gates
};

struct TrunkFitResult {
  Eigen::MatrixXd train_oob_eta;   // N x out_dim (strictly out-of-fold prediction)
  Eigen::MatrixXd train_psi_nn;    // N x q_nn (out-of-fold neural latent coordinates for Step 4)
  Eigen::VectorXd train_sigma_nn;  // N (OOF pathway epistemic std)
  double best_oob_loss = 0.0;
  int active_folds = 0;
  int avg_best_epoch = 0;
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
  bool active = false;
  bool used_metal_fit = false;
  int best_epoch = 0;
  double best_alpha = 0.0;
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

  math::AdamParam R_in;        // d_in x K
  math::AdamParam W1;          // d_in x H
  math::AdamParam B1;          // H x K
  math::AdamParam R2;          // H x K (Layer-2 TabM Rademacher adapter)
  math::AdamParam W2;          // H x H
  math::AdamParam B2;          // H x K
  math::AdamParam R3;          // H x K (Layer-3 TabM Rademacher adapter when n_layers >= 3)
  math::AdamParam W3;          // H x H (when n_layers >= 3)
  math::AdamParam B3;          // H x K (when n_layers >= 3)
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
    Eigen::MatrixXf R_in, W1, B1, R2, W2, B2, R3, W3, B3, Gamma_film, Beta_film, b_out;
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
  }
#endif

  void init_weights(int k_path, int h_dim, int d_st, int n_ple_arg, int pb_arg,
                    int n_periodic, int kf, int dp,
                    int n_cat_arg, const std::vector<int>& cat_card_arg, const std::vector<int>& cat_dims_arg,
                    int d_context, int out_d, bool use_film_arg, std::mt19937& rng,
                    int n_layers_arg = 2) {
    use_film = use_film_arg;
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
    used_metal_fit = false;
    best_alpha = 0.0;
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

    // Log-spaced periodic frequencies across [0.15, 3.0] with [cos, sin] pairs (F4)
    double wp_bound = 1.0 / std::sqrt(static_cast<double>(std::max(1, 2 * k_freq)));
    std::uniform_real_distribution<double> uni_wp(-wp_bound, wp_bound);
    for (int u = 0; u < n_per; ++u) {
      for (int f = 0; f < k_freq; ++f) {
        double frac = (k_freq > 1) ? (static_cast<double>(f) / static_cast<double>(k_freq - 1)) : 0.5;
        per_omega.val(u, f) = static_cast<float>(0.15 * std::pow(20.0, frac));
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

    R_in.init(d_in, K, 1.0f);
    R2.init(H, K, 1.0f);
    {
      std::uniform_int_distribution<int> rad_d(0, 1);
      for (int c = 0; c < d_in; ++c) {
        for (int k = 0; k < K; ++k) R_in.val(c, k) = rad_d(rng) ? 1.0f : -1.0f;
      }
      for (int c = 0; c < H; ++c) {
        for (int k = 0; k < K; ++k) R2.val(c, k) = rad_d(rng) ? 1.0f : -1.0f;
      }
    }

    std::normal_distribution<double> norm_w(0.0, 1.0);
    std::normal_distribution<double> norm_b(0.0, 0.06);
    W1.init(d_in, H);
    for (int i = 0; i < W1.val.size(); ++i) W1.val.data()[i] = static_cast<float>(norm_w(rng));
    B1.init(H, K);
    for (int i = 0; i < B1.val.size(); ++i) B1.val.data()[i] = static_cast<float>(norm_b(rng));

    W2.init(H, H);
    for (int i = 0; i < W2.val.size(); ++i) W2.val.data()[i] = static_cast<float>(norm_w(rng));
    B2.init(H, K);
    for (int i = 0; i < B2.val.size(); ++i) B2.val.data()[i] = static_cast<float>(norm_b(rng));

    if (n_layers >= 3) {
      R3.init(H, K, 1.0f);
      std::uniform_int_distribution<int> rad_d3(0, 1);
      for (int c = 0; c < H; ++c) {
        for (int k = 0; k < K; ++k) R3.val(c, k) = rad_d3(rng) ? 1.0f : -1.0f;
      }
      W3.init(H, H);
      for (int i = 0; i < W3.val.size(); ++i) W3.val.data()[i] = static_cast<float>(norm_w(rng));
      B3.init(H, K);
      for (int i = 0; i < B3.val.size(); ++i) B3.val.data()[i] = static_cast<float>(norm_b(rng));
    }

    Gamma_film.init(d_ctx, H, 0.0f);
    Beta_film.init(d_ctx, H, 0.0f);
    W_out.resize(K);
    for (int k = 0; k < K; ++k) {
      W_out[k].init(H, out_dim, 0.0f);
    }
    if (K >= 2) {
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
      for (int k = 0; k < m.K; ++k) {
        for (int h = 0; h < m.H; ++h) {
          float* dst = W1_eff.col(k * m.H + h).data();
          const float* w1_h = m.W1.val.col(h).data();
          const float* rk = m.R_in.val.col(k).data();
          for (int c = 0; c < m.d_in; ++c) dst[c] = w1_h[c] * rk[c];
        }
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
    Eigen::MatrixXf A1_all, H1_all, H1_norm, H1_drop;
    Eigen::MatrixXf A2_all, S2_all, H2_all, H2_drop;
    Eigen::MatrixXf H2_norm, H2_r3_drop, A3_all, S3_all, H3_all, H3_drop;
    Eigen::MatrixXf dH3_all, dA3_all, dH2_norm, dH2_all, dA2_all, dH1_norm, dH1_all, dA1_all;
    std::vector<float> rms_inv1, rms_inv2, ms_buf;   // k * max_rows, max_rows
    std::vector<Eigen::MatrixXf> Eta_k, dEta_k;
    Eigen::MatrixXf grad_W1_eff, grad_ctx_pack;
    Eigen::MatrixXf grad_CS, per_pre;
    std::vector<float> acc_pref, acc_frac, grad_ple_b;
    std::vector<double> e_tmp;

    void allocate(int max_b, int k_arg, int h_arg, int d_in_arg, int d_train_arg,
                  int d_ctx_arg, int out_dim_arg, int n_ple_arg, int pb_arg,
                  int n_per_arg, int k_freq_arg, int d_proj_arg, bool use_film_arg,
                  int n_layers_arg = 2) {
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
      H1_all.resize(k_max, h_arg);
      H1_norm.resize(k_max, h_arg);
      H1_drop.resize(k_max, h_arg);
      A2_all.resize(k_max, h_arg);
      S2_all.resize(k_max, h_arg);
      H2_all.resize(k_max, h_arg);
      H2_drop.resize(k_max, h_arg);
      if (n_layers_arg >= 3) {
        H2_norm.resize(k_max, h_arg);
        H2_r3_drop.resize(k_max, h_arg);
        A3_all.resize(k_max, h_arg);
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
    Eigen::MatrixXf grad_R_in, grad_W1, grad_B1, grad_R2, grad_W2, grad_B2, grad_R3, grad_W3, grad_B3, grad_Gamma, grad_Beta;
    Eigen::MatrixXf grad_b_out;
    std::vector<Eigen::MatrixXf> grad_W_out;

    void allocate(int k_arg, int h_arg, int d_in_arg, int d_ctx_arg, int out_dim_arg,
                  int n_ple_arg, int pb_arg, int n_per_arg, int k_freq_arg, int d_proj_arg,
                  int n_cat_arg, const std::vector<int>& cat_card_arg, const std::vector<int>& cat_dims_arg,
                  bool use_film_arg, int n_layers_arg = 2) {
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
    Eigen::MatrixXf ema;
    std::vector<Eigen::MatrixXf*> s_grad;
    double norm2 = 0.0;
  };

  static inline float det_drop_scale(uint64_t batch_salt, int row_id, uint64_t layer_tag,
                                     uint64_t coord, uint32_t thresh_u24, float inv_keep) noexcept {
    if (thresh_u24 == 0u) return 1.0f;
    uint64_t h = math::splitmix64(batch_salt ^
                                  (static_cast<uint64_t>(row_id) * 0x9e3779b97f4a7c15ULL) ^
                                  (layer_tag << 48) ^ coord);
    uint32_t r24 = static_cast<uint32_t>(h >> 40);
    return (r24 < thresh_u24) ? 0.0f : inv_keep;
  }

  void compute_slice_grads(const RowMatXf& X_st_rm, const RowMatU8& ple_m_rm, const RowMatXf& ple_f_rm,
                           const RowMatXf& X_per_rm, const RowMatU8& cat_b_rm, const RowMatXf& C_ctx_rm,
                           const std::vector<float>& ple_mean, const std::vector<float>& ple_mult,
                           const BatchPrecomp& bp, const std::vector<double>& y_work,
                           const Eigen::MatrixXd& base_work, const int* row_ids, int B,
                           float inv_b, TaskType task, double huber_delta,
                           uint64_t batch_salt, uint32_t in_thresh_u24, float inv_keep_in,
                           uint32_t hid_thresh_u24, float inv_keep_hid,
                           SliceWork& sw, SliceGrad& sg,
                           const double* sample_weight = nullptr) const {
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

    // SiLU(A1 + B1) — layout of A1_all is B x (K * H) with col k*H + c having stride B!
    // Wait: contiguous KB layout maps (bi, k*H + c) with k-outer or c-outer: notice W1_eff has col k*H + c!
    // So row r = bi within column k*H + c of stride B gives element A1(bi, k*H + c) at offset (k*H + c)*B + bi!
    const int n_act = KB * H;
    float* a1_base = sw.A1_all.data();
    float* neg_buf = sw.dA1_all.data();
    float* h1_base = sw.H1_all.data();
    for (int k = 0; k < K; ++k) {
      for (int c = 0; c < H; ++c) {
        size_t off = static_cast<size_t>(k * H + c) * B;
        float* a_col = a1_base + off;
        float* n_col = neg_buf + off;
        float bk = B1.val(c, k);
        for (int bi = 0; bi < B; ++bi) {
          float z = a_col[bi] + bk;
          a_col[bi] = z;
          n_col[bi] = std::clamp(-z, -20.0f, 20.0f);
        }
      }
    }
    math::vexp_f32(n_act, neg_buf, h1_base);
    for (int i = 0; i < n_act; ++i) {
      float sig = 1.0f / (1.0f + h1_base[i]);
      h1_base[i] = a1_base[i] * sig;
      a1_base[i] = sig;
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
    math::gemm_f32_raw(false, false, KB, H, H,
                       sw.H1_drop.data(), KB, W2.val.data(), H,
                       sw.A2_all.data(), KB, w2_scale, 0.0f);
    float* a2_base_all = sw.A2_all.data();
    float* neg2_buf = sw.dA2_all.data();
    float* s2_base_all = sw.S2_all.data();
    for (int c = 0; c < H; ++c) {
      float* a2_cbase = a2_base_all + static_cast<size_t>(c) * KB;
      float* n2_cbase = neg2_buf + static_cast<size_t>(c) * KB;
      for (int k = 0; k < K; ++k) {
        float bk = B2.val(c, k);
        size_t off = static_cast<size_t>(k) * B;
        float* a2_col = a2_cbase + off;
        float* n2_col = n2_cbase + off;
        for (int bi = 0; bi < B; ++bi) {
          float z = a2_col[bi] + bk;
          a2_col[bi] = z;
          n2_col[bi] = std::clamp(-z, -20.0f, 20.0f);
        }
      }
    }
    math::vexp_f32(n_act, neg2_buf, s2_base_all);
    if (n_layers >= 3) {
      for (int c = 0; c < H; ++c) {
        float* a2_cbase = a2_base_all + static_cast<size_t>(c) * KB;
        float* s2_cbase = s2_base_all + static_cast<size_t>(c) * KB;
        float* h2_cbase = sw.H2_all.data() + static_cast<size_t>(c) * KB;
        for (int k = 0; k < K; ++k) {
          size_t off = static_cast<size_t>(k) * B;
          size_t off_h1 = static_cast<size_t>(k * H + c) * B;
          float* a2_col = a2_cbase + off;
          float* s2_col = s2_cbase + off;
          float* h2_col = h2_cbase + off;
          const float* h1_col = h1_base + off_h1;
          for (int bi = 0; bi < B; ++bi) {
            float sig = 1.0f / (1.0f + s2_col[bi]);
            float s2 = a2_col[bi] * sig;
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

      // Layer 3 GEMM + SiLU + FiLM + Skip(0.5*H2) + Drop(tag=4UL)
      math::gemm_f32_raw(false, false, KB, H, H,
                         sw.H2_r3_drop.data(), KB, W3.val.data(), H,
                         sw.A3_all.data(), KB, w2_scale, 0.0f);
      float* a3_base_all = sw.A3_all.data();
      float* neg3_buf = sw.dA3_all.data();
      float* s3_base_all = sw.S3_all.data();
      for (int c = 0; c < H; ++c) {
        float* a3_cbase = a3_base_all + static_cast<size_t>(c) * KB;
        float* n3_cbase = neg3_buf + static_cast<size_t>(c) * KB;
        for (int k = 0; k < K; ++k) {
          float bk = B3.val(c, k);
          size_t off = static_cast<size_t>(k) * B;
          float* a3_col = a3_cbase + off;
          float* n3_col = n3_cbase + off;
          for (int bi = 0; bi < B; ++bi) {
            float z = a3_col[bi] + bk;
            a3_col[bi] = z;
            n3_col[bi] = std::clamp(-z, -20.0f, 20.0f);
          }
        }
      }
      math::vexp_f32(n_act, neg3_buf, s3_base_all);
      for (int c = 0; c < H; ++c) {
        const float* g_col = use_film ? (sw.Gamma_b.data() + static_cast<size_t>(c) * B) : nullptr;
        const float* b_col = use_film ? (sw.Ctx_out.data() + static_cast<size_t>(H + c) * B) : nullptr;
        float* a3_cbase = a3_base_all + static_cast<size_t>(c) * KB;
        float* s3_cbase = s3_base_all + static_cast<size_t>(c) * KB;
        const float* h2_cbase = sw.H2_all.data() + static_cast<size_t>(c) * KB;
        float* h3_cbase = sw.H3_all.data() + static_cast<size_t>(c) * KB;
        float* hd3_cbase = sw.H3_drop.data() + static_cast<size_t>(c) * KB;
        for (int k = 0; k < K; ++k) {
          size_t off = static_cast<size_t>(k) * B;
          float* a3_col = a3_cbase + off;
          float* s3_col = s3_cbase + off;
          const float* h2_col = h2_cbase + off;
          float* h3_col = h3_cbase + off;
          float* hd3_col = hd3_cbase + off;
          if (hid_thresh_u24 == 0u) {
            if (use_film) {
              for (int bi = 0; bi < B; ++bi) {
                float sig = 1.0f / (1.0f + s3_col[bi]);
                float s3 = a3_col[bi] * sig;
                a3_col[bi] = sig;
                s3_col[bi] = s3;
                float h3v = s3 * (1.0f + g_col[bi]) + b_col[bi] + 0.5f * h2_col[bi];
                h3_col[bi] = h3v;
                hd3_col[bi] = h3v;
              }
            } else {
              for (int bi = 0; bi < B; ++bi) {
                float sig = 1.0f / (1.0f + s3_col[bi]);
                float s3 = a3_col[bi] * sig;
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
              float sig = 1.0f / (1.0f + s3_col[bi]);
              float s3 = a3_col[bi] * sig;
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
        const float* g_col = use_film ? (sw.Gamma_b.data() + static_cast<size_t>(c) * B) : nullptr;
        const float* b_col = use_film ? (sw.Ctx_out.data() + static_cast<size_t>(H + c) * B) : nullptr;
        float* a2_cbase = a2_base_all + static_cast<size_t>(c) * KB;
        float* s2_cbase = s2_base_all + static_cast<size_t>(c) * KB;
        float* h2_cbase = sw.H2_all.data() + static_cast<size_t>(c) * KB;
        float* hd_cbase = sw.H2_drop.data() + static_cast<size_t>(c) * KB;
        for (int k = 0; k < K; ++k) {
          size_t off = static_cast<size_t>(k) * B;
          size_t off_h1 = static_cast<size_t>(k * H + c) * B;
          float* a2_col = a2_cbase + off;
          float* s2_col = s2_cbase + off;
          float* h2_col = h2_cbase + off;
          float* hd_col = hd_cbase + off;
          const float* h1_col = h1_base + off_h1;
          if (hid_thresh_u24 == 0u) {
            if (use_film) {
              for (int bi = 0; bi < B; ++bi) {
                float sig = 1.0f / (1.0f + s2_col[bi]);
                float s2 = a2_col[bi] * sig;
                a2_col[bi] = sig;
                s2_col[bi] = s2;
                float h2v = s2 * (1.0f + g_col[bi]) + b_col[bi] + 0.5f * h1_col[bi];
                h2_col[bi] = h2v;
                hd_col[bi] = h2v;
              }
            } else {
              for (int bi = 0; bi < B; ++bi) {
                float sig = 1.0f / (1.0f + s2_col[bi]);
                float s2 = a2_col[bi] * sig;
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
              float sig = 1.0f / (1.0f + s2_col[bi]);
              float s2 = a2_col[bi] * sig;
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
            sw.dEta_k[k].data()[bi] = static_cast<float>(wi * (p - y_work[r]) * inv_b * inv_K);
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
            for (int oc = 0; oc < out_dim; ++oc) {
              sw.dEta_k[k].data()[static_cast<size_t>(oc) * B + bi] =
                  static_cast<float>(wi * (e_tmp[oc] * inv_se - ((oc == cls) ? 1.0 : 0.0)) * inv_b * inv_K);
            }
          }
        }
      }
    }

    // 3. Backward through heads, FiLM, R2 adapter, Stride-1 RMSNorm & Dropout
    if (use_film) {
      std::memset(sw.dCtx_out.data(), 0, static_cast<size_t>(2 * H) * B * sizeof(float));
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
          size_t col_off = static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
          const float* dh3_c = sw.dH3_all.data() + col_off;
          const float* s3_c = sw.S3_all.data() + col_off;
          const float* a3_c = sw.A3_all.data() + col_off;
          float* da3_c = sw.dA3_all.data() + col_off;
          if (use_film) {
            const float* g_c = sw.Gamma_b.data() + static_cast<size_t>(c) * B;
            float* dg_c = sw.dCtx_out.data() + static_cast<size_t>(c) * B;
            float* db_c = sw.dCtx_out.data() + static_cast<size_t>(H + c) * B;
            for (int bi = 0; bi < B; ++bi) {
              float dh3v = dh3_c[bi];
              float gv = g_c[bi];
              float s3v = s3_c[bi];
              float sig = a3_c[bi];
              dg_c[bi] += dh3v * s3v * (1.0f - gv * gv);
              db_c[bi] += dh3v;
              float ds3 = dh3v * (1.0f + gv);
              float dsilu = sig + s3v * (1.0f - sig);
              float da3 = ds3 * dsilu;
              da3_c[bi] = da3;
              gb3 += da3;
            }
          } else {
            for (int bi = 0; bi < B; ++bi) {
              float dh3v = dh3_c[bi];
              float s3v = s3_c[bi];
              float sig = a3_c[bi];
              float da3 = dh3v * (sig + s3v * (1.0f - sig));
              da3_c[bi] = da3;
              gb3 += da3;
            }
          }
          sg.grad_B3(c, k) = gb3;
        }
      }

      math::gemm_f32_raw(true, false, H, H, KB,
                         sw.H2_r3_drop.data(), KB, sw.dA3_all.data(), KB,
                         sg.grad_W3.data(), H, w2_scale, 0.0f);
      math::gemm_f32_raw(false, true, KB, H, H,
                         sw.dA3_all.data(), KB, W3.val.data(), H,
                         sw.dH2_norm.data(), KB, w2_scale, 0.0f);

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
          const float* s2_c = sw.S2_all.data() + col_l2;
          float* dh2_c = sw.dH2_all.data() + col_l2;
          float* da2_c = sw.dA2_all.data() + col_l2;
          float gb2 = 0.0f;
          for (int bi = 0; bi < B; ++bi) {
            float dnorm = inv_r2_k[bi] * (dhn_c[bi] - hn_c[bi] * ms[bi]);
            float dh2 = dnorm + 0.5f * dh3_c[bi];
            dh2_c[bi] = dh2;
            float sig = sig2_c[bi];
            float da2 = dh2 * (sig + s2_c[bi] * (1.0f - sig));
            da2_c[bi] = da2;
            gb2 += da2;
          }
          sg.grad_B2(c, k) = gb2;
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
          size_t col_off = static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
          const float* dh2_c = sw.dH2_all.data() + col_off;
          const float* s2_c = sw.S2_all.data() + col_off;
          const float* a2_c = sw.A2_all.data() + col_off;
          float* da2_c = sw.dA2_all.data() + col_off;
          if (use_film) {
            const float* g_c = sw.Gamma_b.data() + static_cast<size_t>(c) * B;
            float* dg_c = sw.dCtx_out.data() + static_cast<size_t>(c) * B;
            float* db_c = sw.dCtx_out.data() + static_cast<size_t>(H + c) * B;
            for (int bi = 0; bi < B; ++bi) {
              float dh2v = dh2_c[bi];
              float gv = g_c[bi];
              float s2v = s2_c[bi];
              float sig = a2_c[bi];
              dg_c[bi] += dh2v * s2v * (1.0f - gv * gv);
              db_c[bi] += dh2v;
              float ds2 = dh2v * (1.0f + gv);
              float dsilu = sig + s2v * (1.0f - sig);
              float da2 = ds2 * dsilu;
              da2_c[bi] = da2;
              gb2 += da2;
            }
          } else {
            for (int bi = 0; bi < B; ++bi) {
              float dh2v = dh2_c[bi];
              float s2v = s2_c[bi];
              float sig = a2_c[bi];
              float da2 = dh2v * (sig + s2v * (1.0f - sig));
              da2_c[bi] = da2;
              gb2 += da2;
            }
          }
          sg.grad_B2(c, k) = gb2;
        }
      }
    }

    math::gemm_f32_raw(true, false, H, H, KB,
                       sw.H1_drop.data(), KB, sw.dA2_all.data(), KB,
                       sg.grad_W2.data(), H, w2_scale, 0.0f);
    math::gemm_f32_raw(false, true, KB, H, H,
                       sw.dA2_all.data(), KB, W2.val.data(), H,
                       sw.dH1_norm.data(), KB, w2_scale, 0.0f);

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
        const float* h1_c = sw.H1_all.data() + col_in;
        float* da1_c = sw.dA1_all.data() + col_in;
        float gb1 = 0.0f;
        for (int bi = 0; bi < B; ++bi) {
          float dnorm = inv_r_k[bi] * (dhn_c[bi] - hn_c[bi] * ms[bi]);
          float dh1 = dnorm + 0.5f * dh2_c[bi];
          float sig = sig_c[bi];
          float da1 = dh1 * (sig + h1_c[bi] * (1.0f - sig));
          da1_c[bi] = da1;
          gb1 += da1;
        }
        sg.grad_B1(c, k) = gb1;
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
    for (int k = 0; k < K; ++k) {
      const float* rk = R_in.val.col(k).data();
      float* grk = sg.grad_R_in.col(k).data();
      for (int h = 0; h < H; ++h) {
        const float* ge = sw.grad_W1_eff.col(k * H + h).data();
        float* gw1 = sg.grad_W1.col(h).data();
        const float* w1h = W1.val.col(h).data();
        for (int c = 0; c < d_in; ++c) {
          float g_val = ge[c];
          gw1[c] += g_val * rk[c];
          grk[c] += g_val * w1h[c];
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

  // Evaluate rows; optionally projects hidden state directly into out_z_nn(n_eval, q_nn) in 512-row chunks (P11)
  void eval_rows(const RowMatXf& X_st_rm, const RowMatU8& ple_m_rm, const RowMatXf& ple_f_rm,
                 const RowMatXf& X_per_rm, const RowMatU8& cat_b_rm, const RowMatXf& C_ctx_rm,
                 const std::vector<float>& ple_mean, const std::vector<float>& ple_mult,
                 const std::vector<int>& rows,
                 Eigen::MatrixXd& out_delta,
                 const Eigen::MatrixXd* P_nn_f, const Eigen::VectorXd* h_mean_f,
                 Eigen::MatrixXd* out_z_nn, Eigen::MatrixXd* out_h_raw = nullptr,
                 Eigen::VectorXd* out_sigma_nn = nullptr) const {
    int n_eval = rows.empty() ? static_cast<int>(X_st_rm.rows()) : static_cast<int>(rows.size());
    if (n_eval <= 0) return;

    BatchPrecomp bp;
    bp.build(*this, ple_mean, ple_mult);

    constexpr int kEvalChunk = 512;
    const int chunk = std::min(n_eval, kEvalChunk);
    const int n_chunks = (n_eval + chunk - 1) / chunk;
    const int* row_ids = rows.empty() ? nullptr : rows.data();
    const int KH = K * H;
    const int ctx_pack_cols = use_film ? 2 * H : 0;
    const float inv_sqrt_din = 1.0f / std::sqrt(static_cast<float>(std::max(1, d_in)));
    const float inv_sqrt_dctx = 1.0f / std::sqrt(static_cast<float>(std::max(1, d_ctx)));
    const float inv_sqrt_H = 1.0f / std::sqrt(static_cast<float>(std::max(1, H)));
    const float w1_scale = 1.55f * inv_sqrt_din;
    const float w2_scale = 1.60f * inv_sqrt_H;
    const float inv_H_f = 1.0f / static_cast<float>(std::max(1, H));
    constexpr float kTwoPi = static_cast<float>(2.0 * math::kPi);
    const int q_nn_use = (out_z_nn && P_nn_f && h_mean_f && P_nn_f->rows() == H && h_mean_f->size() == H)
                             ? static_cast<int>(P_nn_f->cols())
                             : 0;

#ifdef _OPENMP
    const bool par = (omp_in_parallel() == 0) && (n_chunks >= 2) && (n_eval >= 2048);
#pragma omp parallel if (par)
#endif
    {
#ifdef _OPENMP
      if (par) {
#  if defined(TABWEAVE_HAS_ACCELERATE_THREAD_API)
        if (__builtin_available(macOS 15.0, *)) {
          BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        }
#  endif
      }
#endif
      std::vector<float> tmp_xst_rm, tmp_ctx_rm, tmp_per_rm;
      std::vector<float> ple_sig_buf(chunk), ms_buf(chunk), inv_r_buf(chunk);
      Eigen::MatrixXf X_tr_c(chunk, std::max(1, d_train));
      Eigen::MatrixXf X_per_c(chunk, std::max(1, n_per));
      Eigen::MatrixXf th_buf(chunk, 1);
      Eigen::MatrixXf CS_buf(chunk, 2 * std::max(1, k_freq));
      Eigen::MatrixXf per_pre_c(chunk, std::max(1, d_proj));
      Eigen::MatrixXf Ctx_out(use_film ? chunk : 0, use_film ? 2 * H : 0);
      Eigen::MatrixXf Gamma_c(use_film ? chunk : 0, use_film ? H : 0);
      Eigen::MatrixXf A1_all(K * chunk, H), H1_all(K * chunk, H), H1_norm(K * chunk, H);
      Eigen::MatrixXf A2_all(K * chunk, H), H2_all(K * chunk, H);
      Eigen::MatrixXf H2_norm, A3_all, H3_all;
      if (n_layers >= 3) {
        H2_norm.resize(K * chunk, H);
        A3_all.resize(K * chunk, H);
        H3_all.resize(K * chunk, H);
      }
      std::vector<Eigen::MatrixXf> Eta_all(K, Eigen::MatrixXf(chunk, out_dim));
      Eigen::MatrixXd Hc_chunk;
      Eigen::MatrixXd Z_chunk;
      if (q_nn_use > 0) {
        Hc_chunk.resize(chunk, H);
        Z_chunk.resize(chunk, q_nn_use);
      }

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 2)
#endif
      for (int ch = 0; ch < n_chunks; ++ch) {
        int st = ch * chunk;
        int B = std::min(chunk, n_eval - st);
        int KB = K * B;

        const float* X_st_ptr = nullptr;
        if (d_static > 0) {
          X_st_ptr = gather_rows_rowmajor_view(X_st_rm, row_ids, st, B, d_static, tmp_xst_rm);
        }
        if (ctx_pack_cols > 0) {
          const float* C_rm_ptr = gather_rows_rowmajor_view(C_ctx_rm, row_ids, st, B, d_ctx, tmp_ctx_rm);
          math::gemm_f32_raw(true, false, B, ctx_pack_cols, d_ctx,
                             C_rm_ptr, d_ctx, bp.W_ctx_pack.data(), d_ctx,
                             Ctx_out.data(), B, inv_sqrt_dctx, 0.0f);
          if (use_film) {
            math::vtanh_f32(B * H, Ctx_out.data(), Gamma_c.data());
          }
        }

        if (n_ple > 0) {
          const int stride_p = (ple_bins + 1) * kPleEmb;
          for (int p = 0; p < n_ple; ++p) {
            const float* pr = bp.ple_pref.data() + static_cast<size_t>(p) * stride_p;
            const float* wm_p = ple_W[p].val.data();
            for (int c = 0; c < kPleEmb; ++c) {
              float be = bp.ple_beff[p * kPleEmb + c];
              float* dst = X_tr_c.data() + static_cast<size_t>(p * kPleEmb + c) * B;
              const float* wm_c = wm_p + static_cast<size_t>(c) * ple_bins;
              const float* pm_c = ple_mult.data() + p * ple_bins;
              for (int bi = 0; bi < B; ++bi) {
                int r = row_ids ? row_ids[st + bi] : (st + bi);
                uint8_t ms = ple_m_rm(r, p);
                float f = ple_f_rm(r, p);
                float z = (ms >= ple_bins)
                              ? be
                              : (be + pr[ms * kPleEmb + c] + f * pm_c[ms] * wm_c[ms]);
                dst[bi] = z;
                ple_sig_buf[bi] = -std::clamp(z, -20.0f, 20.0f);
              }
              math::vexp_f32(B, ple_sig_buf.data(), ple_sig_buf.data());
              for (int bi = 0; bi < B; ++bi) {
                dst[bi] *= 1.0f / (1.0f + ple_sig_buf[bi]);
              }
            }
          }
        }
        if (n_per > 0) {
          gather_rows_to_colmajor(X_per_rm, row_ids, st, B, n_per, X_per_c.data(), B, tmp_per_rm);
          const int per_col0 = n_ple * kPleEmb;
          for (int u = 0; u < n_per; ++u) {
            const float* xp = X_per_c.data() + static_cast<size_t>(u) * B;
            for (int f = 0; f < k_freq; ++f) {
              float w = kTwoPi * per_omega.val(u, f);
              for (int bi = 0; bi < B; ++bi) th_buf.data()[bi] = w * xp[bi];
              math::vsincos_f32(B, th_buf.data(),
                                CS_buf.data() + static_cast<size_t>(k_freq + f) * B,
                                CS_buf.data() + static_cast<size_t>(f) * B);
            }
            math::gemm_f32_raw(false, false, B, d_proj, 2 * k_freq,
                               CS_buf.data(), B, per_W[u].val.data(), 2 * k_freq,
                               per_pre_c.data(), B, 1.0f, 0.0f);
            for (int c = 0; c < d_proj; ++c) {
              float bv = per_bias.val(u, c);
              const float* pre_c = per_pre_c.data() + static_cast<size_t>(c) * B;
              float* out_c = X_tr_c.data() + static_cast<size_t>(per_col0 + u * d_proj + c) * B;
              for (int bi = 0; bi < B; ++bi) {
                float z = pre_c[bi] + bv;
                float sig = 1.0f / (1.0f + std::exp(-std::clamp(z, -20.0f, 20.0f)));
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
              float* dst = X_tr_c.data() + static_cast<size_t>(cat_off + u) * B;
              for (int bi = 0; bi < B; ++bi) {
                int r = row_ids ? row_ids[st + bi] : (st + bi);
                int slot = std::min(static_cast<int>(cat_b_rm(r, c)), crd - 1);
                dst[bi] = e_col[slot];
              }
            }
            cat_off += dm;
          }
        }

        if (d_static > 0) {
          math::gemm_f32_raw(true, false, B, KH, d_static,
                             X_st_ptr, d_static, bp.W1_eff.data(), d_in,
                             A1_all.data(), B, w1_scale, 0.0f);
        }
        if (d_train > 0) {
          math::gemm_f32_raw(false, false, B, KH, d_train,
                             X_tr_c.data(), B, bp.W1_eff.data() + d_static, d_in,
                             A1_all.data(), B, w1_scale, (d_static > 0) ? 1.0f : 0.0f);
        }
        const int n_act = KB * H;
        float* a1_base = A1_all.data();
        float* neg1_buf = H1_all.data();
        float* exp1_buf = A2_all.data();
        for (int k = 0; k < K; ++k) {
          for (int c = 0; c < H; ++c) {
            size_t off = static_cast<size_t>(k * H + c) * B;
            float* a_col = a1_base + off;
            float* n_col = neg1_buf + off;
            float bk = B1.val(c, k);
            for (int bi = 0; bi < B; ++bi) {
              float z = a_col[bi] + bk;
              a_col[bi] = z;
              n_col[bi] = std::clamp(-z, -20.0f, 20.0f);
            }
          }
        }
        math::vexp_f32(n_act, neg1_buf, exp1_buf);
        for (int i = 0; i < n_act; ++i) {
          neg1_buf[i] = a1_base[i] / (1.0f + exp1_buf[i]);
        }

        // Stride-1 Contiguous Pre-Layer-2 RMSNorm + R2 adapter
        for (int k = 0; k < K; ++k) {
          std::memset(ms_buf.data(), 0, static_cast<size_t>(B) * sizeof(float));
          for (int c = 0; c < H; ++c) {
            const float* h1_c = neg1_buf + static_cast<size_t>(k * H + c) * B;
            for (int bi = 0; bi < B; ++bi) ms_buf[bi] += h1_c[bi] * h1_c[bi];
          }
          for (int bi = 0; bi < B; ++bi) inv_r_buf[bi] = 1.0f / std::sqrt(ms_buf[bi] * inv_H_f + 1e-5f);
          for (int c = 0; c < H; ++c) {
            const float* h1_c = neg1_buf + static_cast<size_t>(k * H + c) * B;
            float* hn_c = H1_norm.data() + static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
            float r2v = R2.val(c, k);
            for (int bi = 0; bi < B; ++bi) hn_c[bi] = h1_c[bi] * inv_r_buf[bi] * r2v;
          }
        }

        math::gemm_f32_raw(false, false, KB, H, H,
                           H1_norm.data(), KB, W2.val.data(), H,
                           A2_all.data(), KB, w2_scale, 0.0f);
        float* a2_base = A2_all.data();
        float* neg2_buf = A1_all.data();
        float* exp2_buf = H2_all.data();
        for (int c = 0; c < H; ++c) {
          float* a2_cbase = a2_base + static_cast<size_t>(c) * KB;
          float* n2_cbase = neg2_buf + static_cast<size_t>(c) * KB;
          for (int k = 0; k < K; ++k) {
            float bk = B2.val(c, k);
            size_t off = static_cast<size_t>(k) * B;
            float* a2_col = a2_cbase + off;
            float* n2_col = n2_cbase + off;
            for (int bi = 0; bi < B; ++bi) {
              float z = a2_col[bi] + bk;
              a2_col[bi] = z;
              n2_col[bi] = std::clamp(-z, -20.0f, 20.0f);
            }
          }
        }
        math::vexp_f32(n_act, neg2_buf, exp2_buf);
        const Eigen::MatrixXf* H_last = &H2_all;
        if (n_layers >= 3) {
          for (int c = 0; c < H; ++c) {
            const float* a2_cbase = a2_base + static_cast<size_t>(c) * KB;
            float* h2_cbase = exp2_buf + static_cast<size_t>(c) * KB;
            for (int k = 0; k < K; ++k) {
              size_t off = static_cast<size_t>(k) * B;
              const float* a2_col = a2_cbase + off;
              const float* h1_col = neg1_buf + static_cast<size_t>(k * H + c) * B;
              float* h2_col = h2_cbase + off;
              for (int bi = 0; bi < B; ++bi) {
                float s2 = a2_col[bi] / (1.0f + h2_col[bi]);
                h2_col[bi] = s2 + 0.5f * h1_col[bi];
              }
            }
          }
          for (int k = 0; k < K; ++k) {
            std::memset(ms_buf.data(), 0, static_cast<size_t>(B) * sizeof(float));
            for (int c = 0; c < H; ++c) {
              const float* h2_c = H2_all.data() + static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
              for (int bi = 0; bi < B; ++bi) ms_buf[bi] += h2_c[bi] * h2_c[bi];
            }
            for (int bi = 0; bi < B; ++bi) inv_r_buf[bi] = 1.0f / std::sqrt(ms_buf[bi] * inv_H_f + 1e-5f);
            for (int c = 0; c < H; ++c) {
              const float* h2_c = H2_all.data() + static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
              float* hn2_c = H2_norm.data() + static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
              float r3v = R3.val(c, k);
              for (int bi = 0; bi < B; ++bi) hn2_c[bi] = h2_c[bi] * inv_r_buf[bi] * r3v;
            }
          }
          math::gemm_f32_raw(false, false, KB, H, H,
                             H2_norm.data(), KB, W3.val.data(), H,
                             A3_all.data(), KB, w2_scale, 0.0f);
          float* a3_base = A3_all.data();
          float* neg3_buf = A1_all.data();
          float* exp3_buf = H3_all.data();
          for (int c = 0; c < H; ++c) {
            float* a3_cbase = a3_base + static_cast<size_t>(c) * KB;
            float* n3_cbase = neg3_buf + static_cast<size_t>(c) * KB;
            for (int k = 0; k < K; ++k) {
              float bk = B3.val(c, k);
              size_t off = static_cast<size_t>(k) * B;
              float* a3_col = a3_cbase + off;
              float* n3_col = n3_cbase + off;
              for (int bi = 0; bi < B; ++bi) {
                float z = a3_col[bi] + bk;
                a3_col[bi] = z;
                n3_col[bi] = std::clamp(-z, -20.0f, 20.0f);
              }
            }
          }
          math::vexp_f32(n_act, neg3_buf, exp3_buf);
          for (int c = 0; c < H; ++c) {
            const float* g_col = use_film ? (Gamma_c.data() + static_cast<size_t>(c) * B) : nullptr;
            const float* b_col = use_film ? (Ctx_out.data() + static_cast<size_t>(H + c) * B) : nullptr;
            const float* a3_cbase = a3_base + static_cast<size_t>(c) * KB;
            const float* h2_cbase = H2_all.data() + static_cast<size_t>(c) * KB;
            float* h3_cbase = exp3_buf + static_cast<size_t>(c) * KB;
            for (int k = 0; k < K; ++k) {
              size_t off = static_cast<size_t>(k) * B;
              const float* a3_col = a3_cbase + off;
              const float* h2_col = h2_cbase + off;
              float* h3_col = h3_cbase + off;
              if (use_film) {
                for (int bi = 0; bi < B; ++bi) {
                  float s3 = a3_col[bi] / (1.0f + h3_col[bi]);
                  h3_col[bi] = s3 * (1.0f + g_col[bi]) + b_col[bi] + 0.5f * h2_col[bi];
                }
              } else {
                for (int bi = 0; bi < B; ++bi) {
                  float s3 = a3_col[bi] / (1.0f + h3_col[bi]);
                  h3_col[bi] = s3 + 0.5f * h2_col[bi];
                }
              }
            }
          }
          H_last = &H3_all;
        } else {
          for (int c = 0; c < H; ++c) {
            const float* g_col = use_film ? (Gamma_c.data() + static_cast<size_t>(c) * B) : nullptr;
            const float* b_col = use_film ? (Ctx_out.data() + static_cast<size_t>(H + c) * B) : nullptr;
            const float* a2_cbase = a2_base + static_cast<size_t>(c) * KB;
            float* h2_cbase = exp2_buf + static_cast<size_t>(c) * KB;
            for (int k = 0; k < K; ++k) {
              size_t off = static_cast<size_t>(k) * B;
              const float* a2_col = a2_cbase + off;
              const float* h1_col = neg1_buf + static_cast<size_t>(k * H + c) * B;
              float* h2_col = h2_cbase + off;
              if (use_film) {
                for (int bi = 0; bi < B; ++bi) {
                  float s2 = a2_col[bi] / (1.0f + h2_col[bi]);
                  h2_col[bi] = s2 * (1.0f + g_col[bi]) + b_col[bi] + 0.5f * h1_col[bi];
                }
              } else {
                for (int bi = 0; bi < B; ++bi) {
                  float s2 = a2_col[bi] / (1.0f + h2_col[bi]);
                  h2_col[bi] = s2 + 0.5f * h1_col[bi];
                }
              }
            }
          }
        }
        for (int k = 0; k < K; ++k) {
          const float* h_k = H_last->data() + static_cast<size_t>(k) * B;
          math::gemm_f32_raw(false, false, B, out_dim, H,
                             h_k, KB, W_out[k].val.data(), H,
                             Eta_all[k].data(), B, inv_sqrt_H, 0.0f);
        }

        const double inv_K = 1.0 / static_cast<double>(K);
        const double inv_out_d = 1.0 / static_cast<double>(out_dim);
        for (int bi = 0; bi < B; ++bi) {
          double var_acc = 0.0;
          for (int oc = 0; oc < out_dim; ++oc) {
            double dv = 0.0;
            for (int k = 0; k < K; ++k) {
              dv += static_cast<double>(Eta_all[k].data()[static_cast<size_t>(oc) * B + bi] + b_out.val(oc, k));
            }
            dv *= inv_K;
            out_delta(st + bi, oc) = dv;
            if (out_sigma_nn) {
              for (int k = 0; k < K; ++k) {
                double ek = static_cast<double>(Eta_all[k].data()[static_cast<size_t>(oc) * B + bi] + b_out.val(oc, k));
                double diff = ek - dv;
                var_acc += inv_K * diff * diff;
              }
            }
          }
          if (out_sigma_nn) {
            (*out_sigma_nn)(st + bi) = std::sqrt(std::max(0.0, var_acc * inv_out_d));
          }
          if (out_h_raw || q_nn_use > 0) {
            for (int c = 0; c < H; ++c) {
              double hv = 0.0;
              const float* h_col = H_last->data() + static_cast<size_t>(c) * KB + bi;
              for (int k = 0; k < K; ++k) {
                hv += static_cast<double>(h_col[static_cast<size_t>(k) * B]);
              }
              hv *= inv_K;
              if (out_h_raw) (*out_h_raw)(st + bi, c) = hv;
              if (q_nn_use > 0) Hc_chunk(bi, c) = hv - (*h_mean_f)(c);
            }
          }
        }
        if (q_nn_use > 0) {
          math::gemm_f64_raw(false, false, B, q_nn_use, H,
                             Hc_chunk.data(), chunk, P_nn_f->data(), H,
                             Z_chunk.data(), chunk, 1.0, 0.0);
          for (int m = 0; m < q_nn_use; ++m) {
            std::memcpy(out_z_nn->col(m).data() + st, Z_chunk.col(m).data(),
                        static_cast<size_t>(B) * sizeof(double));
          }
        }
      }
    }
  }

  void train_fold(const RowMatXf& X_st_rm, const RowMatU8& ple_m_rm, const RowMatXf& ple_f_rm,
                  const RowMatXf& X_per_rm, const RowMatU8& cat_b_rm, const RowMatXf& C_ctx_rm,
                  const std::vector<float>& ple_mean, const std::vector<float>& ple_mult,
                  const std::vector<double>& y_work, const Eigen::MatrixXd& base_work,
                  const std::vector<int>& tr_rows, const std::vector<int>& va_rows,
                  TaskType task, const TrunkConfig& cfg, double eff_wd, double huber_delta,
                  double out_lr_scale, int seed, int fold_idx = 0, double y_scale = 1.0,
                  bool parallel_slices = false, const double* sample_weight = nullptr,
                  int n_raw_cols = -1, bool use_metal = false) {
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
    Snapshot best_snap, c1_snap, live_snap;
    best_snap.capture(*this);
    Eigen::MatrixXd best_va_delta = Eigen::MatrixXd::Zero(n_va, out_dim);
    int c1_best_epoch = 0;
    best_epoch = 0;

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
    double beta1 = 0.9, beta2 = 0.99, eps = 1e-7;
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

    // Active-metric damped validation helper (F3: drops redundant raw pass & uses 2/3 alphas on small/large)
    auto eval_damped_va = [&](const Eigen::MatrixXd& delta_mat,
                              double& out_val_loss, double& out_alpha) {
      if (!use_film) {
        va_eta.noalias() = base_va + delta_mat;
        out_val_loss = eval_val(va_eta);
        out_alpha = 1.0;
        return;
      }
      const double ep_alphas_tiny[2] = {0.25, 0.70};
      const double ep_alphas_small[5] = {0.05, 0.15, 0.35, 0.65, 1.00};
      const double ep_alphas_large[3] = {0.25, 0.60, 1.00};
      const double* alphas = (n_va < 200) ? ep_alphas_tiny : ((n_va >= 30000) ? ep_alphas_large : ep_alphas_small);
      const int n_a = (n_va < 200) ? 2 : ((n_va >= 30000) ? 3 : 5);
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
    const int dir_min_es_epoch = (!use_film && cfg.two_cycle_cosine)
                                     ? std::max(8, (dir_c1_epochs * 3) / 5)
                                     : ((n_va < 200) ? std::max(8, cfg.max_epochs / 5) : std::max(4, cfg.max_epochs / 6));

    bool use_metal_ok = false;
#ifdef TABWEAVE_USE_METAL
    if (use_metal && metal_backend::metal_is_available()) {
      const int n_rows_tot = static_cast<int>(y_work.size());
      const int eval_chunk = std::min(n_va, std::max(512, eff_batch));
      metal_backend::MetalTrunkSpec mspec = build_metal_spec(task, n_rows_tot, eff_batch, eval_chunk);
      metal_backend::MetalParamLayout mlay = metal_backend::MetalParamLayout::build(mspec, out_lr_scale);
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

      metal_backend::MetalTrunkRunner mrunner(mspec, mlay, mview);
      if (mrunner.is_valid()) {
        use_metal_ok = true;
        used_metal_fit = true;
        std::vector<float> flat_best, flat_c1;
        pack_to_metal_flat(mlay, flat_best);
        mrunner.set_theta_and_init_ema(flat_best.data());

        const int n_batches = (n_tr + eff_batch - 1) / eff_batch;
        std::vector<metal_backend::MetalEpochBatchSchedule> batches(n_batches);
        for (int ep = 0; ep < cfg.max_epochs; ++ep) {
          if (cfg.has_deadline && ep > 0 && std::chrono::steady_clock::now() >= cfg.deadline) break;
          std::shuffle(perm.begin(), perm.end(), rng);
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
            bs.cur_lr = cfg.lr * compute_lr_mult(ep, global_step);
            bs.b1c = 1.0 - std::pow(beta1, adam_step);
            bs.b2c = 1.0 - std::pow(beta2, global_step);
            bs.ema_decay = use_film ? kEmaDecay
                                    : std::min(kDirEmaMax, static_cast<float>(global_step) /
                                                               static_cast<float>(global_step + 10));
          }
          mrunner.run_epoch(perm.data(), n_tr, batches, eff_wd, huber_delta,
                            in_thresh_u24, inv_keep_in, hid_thresh_u24, inv_keep_hid,
                            beta1, beta2, eps);

          const bool small_val = (n_va < 200);
          double val_loss = best_val_loss, ep_alpha = 1.0;
          bool improved = false;
          bool checked_val = false;
          if (!small_val) {
            mrunner.eval_rows(va_rows.data(), n_va, false, va_delta.data(), static_cast<int>(va_delta.rows()));
            eval_damped_va(va_delta, val_loss, ep_alpha);
            checked_val = true;
            double eps_eval = std::max(1e-12, 1e-6 * std::abs(best_val_loss));
            if (std::isfinite(val_loss) && (val_loss < best_val_loss - eps_eval)) {
              best_val_loss = val_loss;
              best_epoch = ep + 1;
              mrunner.get_theta(flat_best.data());
              best_va_delta = va_delta;
              improved = true;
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
            mrunner.eval_rows(va_rows.data(), n_va, true, va_delta.data(), static_cast<int>(va_delta.rows()));
            double vl_ema = 0.0, al_ema = 1.0;
            eval_damped_va(va_delta, vl_ema, al_ema);
            checked_val = true;
            if (small_val) {
              val_loss = vl_ema;
              ep_alpha = al_ema;
            }
            double eps_ema = std::max(1e-12, 1e-6 * std::abs(best_val_loss));
            if (std::isfinite(vl_ema) && (vl_ema < best_val_loss - eps_ema)) {
              best_val_loss = vl_ema;
              best_epoch = ep + 1;
              mrunner.get_ema(flat_best.data());
              best_va_delta = va_delta;
              val_loss = vl_ema;
              ep_alpha = al_ema;
              improved = true;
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
                          "      [%s Fold %d] Epoch %2d/%d (a=%.2f) | Val %s: %.4f (best: %.4f%s)\n",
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
              mrunner.set_theta_and_init_ema(flat_best.data());
              mrunner.reset_first_moments();
              if (cfg.verbose >= 2) {
                double b_disp = (task == TaskType::Regression)
                                    ? (std::sqrt(std::max(0.0, 2.0 * best_val_loss)) * y_scale)
                                    : best_val_loss;
                math::log_line(cfg.log_fn,
                               "      [%s Fold %d] Cycle 1 done (best_ep=%d, Val=%.4f) -> starting Cycle 2 polish (%d ep)\n",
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
            if (ep < cycle1_epochs - 1 && ep >= 5 && best_epoch == 0 && checked_val &&
                (!std::isfinite(val_loss) || val_loss >= base_val_loss * 1.001)) {
              break;
            }
            if (ep == cycle1_epochs - 1) {
              if (best_epoch > 0) {
                flat_c1 = flat_best;
                c1_best_epoch = best_epoch;
                mrunner.set_theta(flat_best.data());
                mrunner.reset_first_moments();
                adam_step = 0;
              } else {
                double raw_val_loss = use_ts ? eval_raw_val(base_va + ep_alpha * va_delta) : val_loss;
                if (!std::isfinite(raw_val_loss) || raw_val_loss > raw_base_val_loss * 1.015) break;
                mrunner.reset_first_moments();
                adam_step = 0;
              }
              no_imp_c2 = 0;
            } else if (ep >= cycle1_epochs && no_imp_c2 >= std::max(2, cfg.patience)) {
              break;
            }
          }
        }

        const int eff_c1_ep_mtl = use_film ? cycle1_epochs : dir_c1_epochs;
        if ((use_film ? (n_va >= 200) : (dir_two_cyc && n_va >= 120)) &&
            best_epoch > eff_c1_ep_mtl && c1_best_epoch > 0 && !flat_c1.empty()) {
          std::vector<float> flat_c2 = flat_best;
          std::vector<float> flat_blend(mlay.total_params);
          const float swa_lambdas[2] = {0.5f, 0.7f};
          for (float lam_b : swa_lambdas) {
            float lam_a = 1.0f - lam_b;
            for (size_t i = 0; i < mlay.total_params; ++i) {
              flat_blend[i] = lam_a * flat_c1[i] + lam_b * flat_c2[i];
            }
            mrunner.set_theta(flat_blend.data());
            mrunner.eval_rows(va_rows.data(), n_va, false, va_delta.data(), static_cast<int>(va_delta.rows()));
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
      }
    }
#else
    (void)use_metal;
#endif

    if (!use_metal_ok) {
    // Pre-allocate deterministic slice-parallel workspaces (P8: slice_sz=128 when eff_batch>=512, hoisted)
    const int kTrainSlice = (eff_batch >= 512) ? 128 : 64;
    const int max_slice = parallel_slices ? std::min(eff_batch, kTrainSlice) : eff_batch;
    const int max_slices = (eff_batch + max_slice - 1) / max_slice;
    std::vector<SliceGrad> slice_grads(max_slices);
    for (int si = 0; si < max_slices; ++si) {
      slice_grads[si].allocate(K, H, d_in, d_ctx, out_dim, n_ple, ple_bins, n_per, k_freq, d_proj,
                               n_cat, cat_card, cat_dims, use_film, n_layers);
    }

    // Build flat descriptor table for parallel SliceGrad reduce + global clip + AdamW + EMA
    std::vector<ParamSlot> slots;
    auto push_slot = [&](math::AdamParam* p, auto get_grad, float lrm, float wdm) {
      ParamSlot s;
      s.param = p;
      s.lr_mult = lrm;
      s.wd_mult = wdm;
      s.ema = p->val;
      s.s_grad.resize(max_slices);
      for (int si = 0; si < max_slices; ++si) s.s_grad[si] = get_grad(slice_grads[si]);
      slots.push_back(std::move(s));
    };
    push_slot(&W1, [](SliceGrad& sg) { return &sg.grad_W1; }, 1.0f, 1.0f);
    push_slot(&B1, [](SliceGrad& sg) { return &sg.grad_B1; }, 1.0f, 0.0f);
    push_slot(&R2, [](SliceGrad& sg) { return &sg.grad_R2; }, 1.0f, use_film ? 0.15f : 0.0f);
    push_slot(&W2, [](SliceGrad& sg) { return &sg.grad_W2; }, 1.0f, 1.0f);
    push_slot(&B2, [](SliceGrad& sg) { return &sg.grad_B2; }, 1.0f, 0.0f);
    if (n_layers >= 3) {
      push_slot(&R3, [](SliceGrad& sg) { return &sg.grad_R3; }, 1.0f, use_film ? 0.15f : 0.0f);
      push_slot(&W3, [](SliceGrad& sg) { return &sg.grad_W3; }, 1.0f, 1.0f);
      push_slot(&B3, [](SliceGrad& sg) { return &sg.grad_B3; }, 1.0f, 0.0f);
    }
    push_slot(&R_in, [](SliceGrad& sg) { return &sg.grad_R_in; }, use_film ? 0.5f : 1.0f, use_film ? 0.5f : 0.0f);
    if (use_film) {
      push_slot(&Gamma_film, [](SliceGrad& sg) { return &sg.grad_Gamma; }, 0.5f, 1.0f);
      push_slot(&Beta_film, [](SliceGrad& sg) { return &sg.grad_Beta; }, 0.5f, 1.0f);
    }
    push_slot(&b_out, [](SliceGrad& sg) { return &sg.grad_b_out; },
              use_film ? static_cast<float>(0.40 * out_lr_scale) : 1.0f, 0.0f);
    for (int k = 0; k < K; ++k) {
      push_slot(&W_out[k], [k](SliceGrad& sg) { return &sg.grad_W_out[k]; },
                use_film ? static_cast<float>(0.65 * out_lr_scale) : 1.0f,
                use_film ? 1.5f : 0.5f);
    }
    if (n_ple > 0) {
      push_slot(&ple_bias, [](SliceGrad& sg) { return &sg.grad_ple_bias; }, 1.0f, 0.0f);
      for (int p = 0; p < n_ple; ++p) {
        push_slot(&ple_W[p], [p](SliceGrad& sg) { return &sg.grad_ple_W[p]; }, 1.0f, 1.0f);
      }
    }
    if (n_per > 0) {
      push_slot(&per_bias, [](SliceGrad& sg) { return &sg.grad_per_bias; }, 1.0f, 0.0f);
      push_slot(&per_omega, [](SliceGrad& sg) { return &sg.grad_per_om; },
                use_film ? 0.5f : 0.75f, use_film ? 1.0f : 0.0f);
      for (int u = 0; u < n_per; ++u) {
        push_slot(&per_W[u], [u](SliceGrad& sg) { return &sg.grad_per_W[u]; }, 1.0f, 1.0f);
      }
    }
    if (n_cat > 0) {
      for (int c = 0; c < n_cat; ++c) {
        push_slot(&cat_E[c], [c](SliceGrad& sg) { return &sg.grad_cat_E[c]; }, 1.0f, 0.5f);
      }
    }
    const int n_slots = static_cast<int>(slots.size());

    int n_thr_pool = 1;
#ifdef _OPENMP
    if (parallel_slices) n_thr_pool = std::max(1, omp_get_max_threads());
#endif
    std::vector<SliceWork> sw_pool(parallel_slices ? n_thr_pool : 1);
    for (auto& sw_i : sw_pool) {
      sw_i.allocate(max_slice, K, H, d_in, d_train, d_ctx, out_dim, n_ple, ple_bins, n_per, k_freq, d_proj, use_film, n_layers);
    }
    BatchPrecomp bp_shared;

    auto apply_ema_to_model = [&]() {
      for (int ti = 0; ti < n_slots; ++ti) slots[ti].param->val = slots[ti].ema;
    };

    for (int ep = 0; ep < cfg.max_epochs; ++ep) {
      if (cfg.has_deadline && ep > 0 && std::chrono::steady_clock::now() >= cfg.deadline) break;
      std::shuffle(perm.begin(), perm.end(), rng);
      if (!parallel_slices) {
        const int n_batches = (n_tr + eff_batch - 1) / eff_batch;
        for (int b_idx = 0; b_idx < n_batches; ++b_idx) {
          const int st = b_idx * eff_batch;
          const int B = std::min(eff_batch, n_tr - st);
          const float inv_b = 1.0f / static_cast<float>(B);
          uint64_t b_salt = math::splitmix64(static_cast<uint64_t>(seed) ^
                                             (static_cast<uint64_t>(fold_idx) << 32) ^
                                             (static_cast<uint64_t>(ep) << 16) ^
                                             static_cast<uint64_t>(b_idx));
          bp_shared.build(*this, ple_mean, ple_mult);
          compute_slice_grads(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm, ple_mean, ple_mult,
                              bp_shared, y_work, base_work, &perm[st], B, inv_b, task, huber_delta,
                              b_salt, in_thresh_u24, inv_keep_in, hid_thresh_u24, inv_keep_hid,
                              sw_pool[0], slice_grads[0], sample_weight);
          ++global_step;
          ++adam_step;
          double tot_n2 = 0.0;
          for (int ti = 0; ti < n_slots; ++ti) tot_n2 += slots[ti].s_grad[0]->squaredNorm();
          double tot_n = std::sqrt(tot_n2);
          float clip_sc = (tot_n > 2.0 && std::isfinite(tot_n)) ? static_cast<float>(2.0 / tot_n) : 1.0f;
          double cur_lr = cfg.lr * compute_lr_mult(ep, global_step);
          double b1c = 1.0 - std::pow(beta1, adam_step);
          double b2c = 1.0 - std::pow(beta2, global_step);
          float cur_ema_decay = use_film ? kEmaDecay
                                         : std::min(kDirEmaMax, static_cast<float>(global_step) /
                                                                    static_cast<float>(global_step + 10));
          for (int ti = 0; ti < n_slots; ++ti) {
            Eigen::MatrixXf& g0 = *slots[ti].s_grad[0];
            if (clip_sc < 1.0f) g0 *= clip_sc;
            slots[ti].param->update(g0, cur_lr * slots[ti].lr_mult, beta1, beta2, eps,
                                    b1c, b2c, eff_wd * slots[ti].wd_mult);
            slots[ti].ema.noalias() = cur_ema_decay * slots[ti].ema + (1.0f - cur_ema_decay) * slots[ti].param->val;
          }
        }
      } else {
        const int n_batches = (n_tr + eff_batch - 1) / eff_batch;
        const int base_step = global_step;
        const int base_adam = adam_step;
        float shared_clip_sc = 1.0f;
        double shared_cur_lr = cfg.lr;
        double shared_b1c = 1.0, shared_b2c = 1.0;
        float shared_ema_decay = kEmaDecay;

#ifdef _OPENMP
#pragma omp parallel
#endif
        {
          int tid = 0;
#ifdef _OPENMP
          tid = std::min(n_thr_pool - 1, omp_get_thread_num());
#  if defined(TABWEAVE_HAS_ACCELERATE_THREAD_API)
          if (__builtin_available(macOS 15.0, *)) {
            BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
          }
#  endif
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
                                  sw_local, slice_grads[si], sample_weight);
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
              Eigen::MatrixXf& g0 = *slots[ti].s_grad[0];
              if (shared_clip_sc < 1.0f) g0 *= shared_clip_sc;
              slots[ti].param->update(g0, shared_cur_lr * slots[ti].lr_mult, beta1, beta2, eps,
                                      shared_b1c, shared_b2c, eff_wd * slots[ti].wd_mult);
              slots[ti].ema.noalias() = shared_ema_decay * slots[ti].ema + (1.0f - shared_ema_decay) * slots[ti].param->val;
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
          best_val_loss = val_loss;
          best_epoch = ep + 1;
          best_snap.capture(*this);
          best_va_delta = va_delta;
          improved = true;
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
          best_val_loss = vl_ema;
          best_epoch = ep + 1;
          best_snap.capture(*this);
          best_va_delta = va_delta;
          val_loss = vl_ema;
          ep_alpha = al_ema;
          improved = true;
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
                      "      [%s Fold %d] Epoch %2d/%d (a=%.2f) | Val %s: %.4f (best: %.4f%s)\n",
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
                           "      [%s Fold %d] Cycle 1 done (best_ep=%d, Val=%.4f) -> starting Cycle 2 polish (%d ep)\n",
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
        if (ep < cycle1_epochs - 1 && ep >= 5 && best_epoch == 0 && checked_val &&
            (!std::isfinite(val_loss) || val_loss >= base_val_loss * 1.001)) {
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

    // Weight-Space Snapshot Averaging (SWA-2) across Cycle 1 & Cycle 2 best checkpoints
    const int eff_c1_ep_cpu = use_film ? cycle1_epochs : dir_c1_epochs;
    if ((use_film ? (n_va >= 200) : (dir_two_cyc && n_va >= 120)) &&
        best_epoch > eff_c1_ep_cpu && c1_best_epoch > 0) {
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
          double t_req = tiny_va_res ? 1.05 : 0.75;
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
  int d_cat_emb = 0;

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

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_raw_in >= 4 && (N >= 256 || static_cast<int64_t>(n_raw_in) * N >= 65536))
#endif
    for (int u = 0; u < n_raw_in; ++u) {
      int j = raw_cols.empty() ? u : raw_cols[u];
      float g = static_cast<float>(eb_gate(j));
      float* dst = X_st.col(u).data();
      if (has_qnorm && qnorm_col_nbins[j] > 0) {
        for (int i = 0; i < N; ++i) dst[i] = eval_qnorm_col(grid, j, i) * g;
      } else {
        const float* zc = grid.z_soft.col(j).data();
        for (int i = 0; i < N; ++i) dst[i] = zc[i] * g;
      }
    }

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

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_knots >= 4 && N >= 256)
#endif
    for (int k = 0; k < n_knots; ++k) {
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
    }

    int c = knot_off + 2 * n_knots;
    while (c < d_static) X_st.col(c++).setZero();
    return X_st;
  }

  RowMatU8 build_cat_bins(const EncodedGrid& grid) const {
    const int N = grid.n_rows;
    const int n_cat = static_cast<int>(cat_cols.size());
    RowMatU8 out(N, n_cat);
    if (N <= 0 || n_cat <= 0) return out;
    for (int i = 0; i < N; ++i) {
      uint8_t* dst = out.row(i).data();
      for (int c = 0; c < n_cat; ++c) {
        int j = cat_cols[c];
        int max_valid = std::max(1, cat_card[c] - 1);
        uint8_t b = (j >= 0 && j < grid.n_cols) ? grid.bin_col(j)[i] : kMissingBin;
        dst[c] = (b == kMissingBin || static_cast<int>(b) >= max_valid)
                     ? static_cast<uint8_t>(max_valid)
                     : b;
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
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_ple >= 2 && N >= 512)
#endif
    for (int i = 0; i < N; ++i) {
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
    }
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
    std::vector<int> qnorm_col_nbins;
    Eigen::VectorXd qnorm_mean;
    Eigen::VectorXd qnorm_inv_std;
    std::vector<float> ple_mean;
    std::vector<float> ple_mult;

    RowMatXf X_st_rm;
    RowMatU8 ple_m_rm;
    RowMatXf ple_f_rm;
    RowMatXf X_per_rm;
    RowMatU8 cat_b_rm;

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

      for (int u = 0; u < b.n_cols; ++u) {
        int j = order[u];
        if (is_nom_cat(j) && feature_grid.cols[j].n_bins <= 254) {
          int nb = std::max(2, feature_grid.cols[j].n_bins);
          int dm = std::clamp((nb + 1) / 2, 2, 6);
          b.cat_cols.push_back(j);
          b.cat_card.push_back(nb + 1);
          b.cat_dims.push_back(dm);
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
      int per_lim = std::max(0, std::min({b.n_cols, std::max(0, cfg.max_periodic_cols),
                                          rem_per_cap / b.d_proj, std::max(2, N / 25)}));
      for (int u = 0; u < b.n_cols && static_cast<int>(b.per_cols.size()) < per_lim; ++u) {
        int j = order[u];
        if (j < static_cast<int>(feature_grid.cols.size()) &&
            !feature_grid.cols[j].is_constant &&
            !is_nom_cat(j)) {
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

      const int n_raw_in = b.raw_cols.empty() ? b.n_cols : static_cast<int>(b.raw_cols.size());
      int n_knot_cols = 2 * static_cast<int>(b.knots.size());
      b.d_static = std::max(1, n_raw_in + b.n_miss_cols + b.n_te_cols + n_knot_cols);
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
      spec.d_cat_emb = b.d_cat_emb;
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
    d_cat_emb = bundle.d_cat_emb;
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
      st.huber_delta = std::max(0.5, 3.0 * r_std);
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

    std::vector<int> fold_of_row =
        (cfg.shared_fold_of && static_cast<int>(cfg.shared_fold_of->size()) == N)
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
                                  d_ctx, out_dim, use_film_cfg, rng_f, n_layers);
    }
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

    RowMatU8 cat_b_v = build_cat_bins(val_grid);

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
        RowMatU8 merged(N_tot, cols);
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

  TrunkFitResult finalize_fit(const InputBundle& bundle, const FitState& st,
                              bool parallel_within_fold,
                              const Eigen::MatrixXd* psi0_anchor = nullptr) {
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

    Eigen::MatrixXd final_delta_oob = Eigen::MatrixXd::Zero(N, out_dim);
    Eigen::VectorXd final_sigma_nn = Eigen::VectorXd::Zero(N);
    std::vector<Eigen::MatrixXd> fh_va(k_folds);
    if (n_active * 2 >= K_act) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!parallel_within_fold && k_folds >= 2 && N >= 200)
#endif
      for (int f = 0; f < K_act; ++f) {
        if (!fold_trunks[f].active) continue;
        int nv = static_cast<int>(st.va_rows[f].size());
        if (nv > 0) {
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
        for (int f = 0; f < K_act; ++f) {
          if (!fold_trunks[f].active) continue;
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
                                        ? ((n_ext < 1200) ? 2.15 : ((n_ext < 4000) ? 1.55 : 1.28))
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
                                  ? ((N < 1200) ? 2.15 : ((N < 4000) ? 1.55 : 1.28))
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
        for (int f = 0; f < K_act; ++f) {
          if (!fold_trunks[f].active) continue;
          Eigen::MatrixXd fd(n_rest, out_dim);
          Eigen::VectorXd fs(n_rest);
          fold_trunks[f].eval_rows(bundle.X_st_rm, bundle.ple_m_rm, bundle.ple_f_rm, bundle.X_per_rm, bundle.cat_b_rm,
                                   st.C_ctx_rm, ple_mean, ple_mult, rest_rows, fd,
                                   nullptr, nullptr, nullptr, nullptr, &fs);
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
    bool any_metal = false;
    auto to_raw_metric = [&](double l) -> double {
      return (task == TaskType::Regression) ? (std::sqrt(std::max(0.0, 2.0 * l)) * y_std) : l;
    };
    const char* metric_lbl = math::loss_metric_name(task, use_ts);
    for (int f = 0; f < k_folds; ++f) {
      if (fold_trunks[f].used_metal_fit) any_metal = true;
      if (fold_trunks[f].active) sum_ep += fold_trunks[f].best_epoch;
      if (cfg.verbose >= 3) {
        for (const auto& line : fold_trunks[f].epoch_logs) {
          math::log_line(cfg.log_fn, "%s", line.c_str());
        }
      }
      if (cfg.verbose >= 2) {
        const char* status_str = fold_trunks[f].active ? "active"
                                                       : (orig_active[f] ? "rejected-global" : "damped=0");
        math::log_line(cfg.log_fn,
                       "      [%s Fold %d/%d] best_ep=%2d | alpha=%.2f | Val %s=%.4f -> %.4f (%s)\n",
                       cfg.log_label ? cfg.log_label : "ResidualMLP",
                       f + 1, k_folds, orig_ep[f], orig_alpha[f],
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
      res.train_psi_nn = fit_and_project_neural_latent(
          bundle.X_st_rm, bundle.ple_m_rm, bundle.ple_f_rm, bundle.X_per_rm, bundle.cat_b_rm, st.C_ctx_rm,
          st.va_rows, fh_va, parallel_within_fold, psi0_anchor);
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
                       const ExternalTrunkVal* ext_val = nullptr) {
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

    auto apply_f0_ucb_probe = [&](const ModulatedTrunk& tr, const InputBundle& bnd_tr,
                                  const FitState& st_tr, TrunkConfig& dyn_cfg, bool& skip_rest) {
      skip_rest = false;
      if (st_tr.k_act <= 1) return;
      const auto& va_use0 = st_tr.es_va_rows.empty() ? st_tr.va_rows[0] : st_tr.es_va_rows;
      const int nv0 = static_cast<int>(va_use0.size());
      if (nv0 < 16 || st_res.base_work.rows() != st_tr.base_work.rows()) return;

      if (tr.use_film_cfg && !tr.fold_trunks[0].active && nv0 >= 250) {
        skip_rest = true;
        if (dyn_cfg.verbose >= 2) {
          math::log_line(dyn_cfg.log_fn,
                         "      [%s Fold-0 UCB] fold 0 inactive (nv0=%d) -> skipping remaining folds\n",
                         dyn_cfg.log_label ? dyn_cfg.log_label : "ResidualMLP", nv0);
        }
        return;
      }

      Eigen::MatrixXd fd0(nv0, tr.out_dim);
      if (tr.fold_trunks[0].active) {
        tr.fold_trunks[0].eval_rows(bnd_tr.X_st_rm, bnd_tr.ple_m_rm, bnd_tr.ple_f_rm,
                                    bnd_tr.X_per_rm, bnd_tr.cat_b_rm, st_tr.C_ctx_rm,
                                    tr.ple_mean, tr.ple_mult, va_use0, fd0,
                                    nullptr, nullptr, nullptr, nullptr, nullptr);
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
        if (!std::isfinite(pr.se)) return;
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

    auto run_seq = [&](ModulatedTrunk& tr, const InputBundle& bnd, const FitState& st,
                       bool par_slices, bool use_mtl) {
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
                                     st.sample_weight, tr.n_cols, use_mtl);
        if (st.cfg.verbose >= 2) {
          double f_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_f0).count();
          double f_val = (tr.task == TaskType::Regression)
                             ? (std::sqrt(std::max(0.0, 2.0 * tr.fold_trunks[f].fold_best_val_loss)) * tr.y_std)
                             : tr.fold_trunks[f].fold_best_val_loss;
          math::log_line(st.cfg.log_fn,
                         "      [%s Fold %d/%d] live done (%.1fs) | best_ep=%d | active=%d | Val=%.4f\n",
                         st.cfg.log_label ? st.cfg.log_label : "ResidualMLP",
                         f + 1, tr.k_folds, f_sec, tr.fold_trunks[f].best_epoch,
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

    if (use_metal_res || parallel_within_fold) {
      run_seq(res_trunk, bundle_res, st_res, parallel_within_fold && !use_metal_res, use_metal_res);
    }
    if (has_dir && (use_metal_dir || parallel_within_fold) &&
        !(dir_cfg->has_deadline && std::chrono::steady_clock::now() >= dir_cfg->deadline)) {
      run_seq(*dir_trunk, bundle_dir, st_dir, parallel_within_fold && !use_metal_dir, use_metal_dir);
    }

    if (!parallel_within_fold && (!use_metal_res || (has_dir && !use_metal_dir))) {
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
        const bool par = (omp_in_parallel() == 0) && (n_tasks >= 2) && (N >= 200);
#pragma omp parallel if (par)
#endif
        {
#ifdef _OPENMP
          if (par) {
#  if defined(TABWEAVE_HAS_ACCELERATE_THREAD_API)
            if (__builtin_available(macOS 15.0, *)) {
              BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
            }
#  endif
          }
#endif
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

      std::vector<FoldTask> stage_a;
      if (!use_metal_res) {
        if (st_res.k_act >= 1) stage_a.push_back({&res_trunk, &bundle_res, &st_res, &st_res.cfg, 0});
        if (N < 1000 && st_res.k_act >= 2 && res_trunk.use_film_cfg && has_dir) {
          stage_a.push_back({&res_trunk, &bundle_res, &st_res, &st_res.cfg, 1});
        }
      }
      if (has_dir && !use_metal_dir && st_dir.k_act >= 1) {
        stage_a.push_back({dir_trunk, &bundle_dir, &st_dir, &st_dir.cfg, 0});
      }
      run_cpu_tasks(stage_a);

      TrunkConfig dyn_cfg_res = st_res.cfg;
      bool skip_res_rest = false;
      if (!use_metal_res && st_res.k_act >= 1) {
        if (N < 1000 && res_trunk.use_film_cfg && has_dir && st_res.k_act >= 2 &&
            !res_trunk.fold_trunks[0].active && !res_trunk.fold_trunks[1].active) {
          skip_res_rest = true;
        } else {
          apply_f0_ucb_probe(res_trunk, bundle_res, st_res, dyn_cfg_res, skip_res_rest);
        }
      }
      TrunkConfig dyn_cfg_dir = st_dir.cfg;
      bool skip_dir_rest = false;
      if (has_dir && !use_metal_dir && st_dir.k_act >= 1) {
        apply_f0_ucb_probe(*dir_trunk, bundle_dir, st_dir, dyn_cfg_dir, skip_dir_rest);
      }

      std::vector<FoldTask> stage_b;
      if (!use_metal_res && !skip_res_rest) {
        int start_f = (N < 1000 && st_res.k_act >= 2 && res_trunk.use_film_cfg && has_dir) ? 2 : 1;
        for (int f = start_f; f < st_res.k_act; ++f) {
          stage_b.push_back({&res_trunk, &bundle_res, &st_res, &dyn_cfg_res, f});
        }
      }
      if (has_dir && !use_metal_dir && !skip_dir_rest) {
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
    RowMatU8 cat_b_rm = build_cat_bins(grid);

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

    const bool parallel_within_fold = (N >= 12000);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!parallel_within_fold && k_folds >= 2 && N >= 200)
#endif
    for (int f = 0; f < k_folds; ++f) {
      if (fold_trunks[f].active) {
        fold_trunks[f].eval_rows(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm,
                                 ple_mean, ple_mult, empty_rows, fd_folds[f],
                                 need_z ? &fold_P_nn[f] : nullptr,
                                 need_z ? &fold_h_mean[f] : nullptr,
                                 need_z ? &z_folds[f] : nullptr,
                                 nullptr,
                                 need_s ? &s_folds[f] : nullptr);
      }
    }

    const double inv_act = 1.0 / static_cast<double>(n_act);
    Eigen::MatrixXd Z_sum;
    if (need_z) Z_sum = Eigen::MatrixXd::Zero(N, q_nn);
    for (int f = 0; f < k_folds; ++f) {
      if (!fold_trunks[f].active) continue;
      delta_eta_out.noalias() += inv_act * fd_folds[f];
      if (need_z) Z_sum.noalias() += inv_act * z_folds[f];
      if (need_s) sigma_nn_out->noalias() += inv_act * s_folds[f];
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
                                                const RowMatU8& cat_b_rm,
                                                const RowMatXf& C_ctx_rm,
                                                const std::vector<std::vector<int>>& va_rows,
                                                const std::vector<Eigen::MatrixXd>& fh_va,
                                                bool parallel_within_fold,
                                                const Eigen::MatrixXd* psi0_anchor = nullptr) {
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

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!parallel_within_fold && k_folds >= 2 && N_s >= 200)
#endif
    for (int f = 0; f < k_folds; ++f) {
      if (!fold_trunks[f].active) continue;
      fold_trunks[f].eval_rows(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm,
                               ple_mean, ple_mult, align_rows, fd_align[f],
                               nullptr, nullptr, nullptr, &fh_align[f]);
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
    std::vector<int> inactive_rows;
    for (int f = 0; f < k_folds; ++f) {
      if (!fold_trunks[f].active) {
        inactive_rows.insert(inactive_rows.end(), va_rows[f].begin(), va_rows[f].end());
      }
    }
    if (!inactive_rows.empty()) {
      std::sort(inactive_rows.begin(), inactive_rows.end());
      int n_act_tr = 0;
      for (int f = 0; f < k_folds; ++f) if (fold_trunks[f].active) n_act_tr++;
      if (n_act_tr > 0) {
        const int n_inact = static_cast<int>(inactive_rows.size());
        Eigen::MatrixXd z_acc = Eigen::MatrixXd::Zero(n_inact, q_nn);
        const double inv_act = 1.0 / static_cast<double>(n_act_tr);
        for (int fa = 0; fa < k_folds; ++fa) {
          if (!fold_trunks[fa].active) continue;
          Eigen::MatrixXd fd_tmp(n_inact, out_dim), z_tmp(n_inact, q_nn);
          fold_trunks[fa].eval_rows(X_st_rm, ple_m_rm, ple_f_rm, X_per_rm, cat_b_rm, C_ctx_rm,
                                    ple_mean, ple_mult, inactive_rows, fd_tmp,
                                    &fold_P_nn[fa], &fold_h_mean[fa], &z_tmp, nullptr, nullptr);
          z_acc.noalias() += inv_act * z_tmp;
        }
        for (int k = 0; k < n_inact; ++k) {
          int r = inactive_rows[k];
          for (int m = 0; m < q_nn; ++m) {
            Z_oob(r, m) = math::soft_clip((z_acc(k, m) - psi_nn_mean(m)) * psi_nn_inv_std(m), 6.0);
          }
        }
      }
    }
    return Z_oob;
  }
};

} // namespace tabweave

#endif // TABWEAVE_MODULATED_TRUNK_HPP

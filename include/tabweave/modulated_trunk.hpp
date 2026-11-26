#ifndef TABWEAVE_MODULATED_TRUNK_HPP
#define TABWEAVE_MODULATED_TRUNK_HPP

#include "math_primitives.hpp"
#include "quantized_grid.hpp"
#include "spectral_anchor.hpp"
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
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

inline void gather_rows_to_colmajor(const RowMatXf& src_rm, const int* row_ids, int row_offset,
                                    int B, int cols, float* dst_cm, int ld_dst,
                                    std::vector<float>& tmp_rm) {
  if (B <= 0 || cols <= 0) return;
  const int n_src_cols = static_cast<int>(src_rm.cols());
  const float* rm_ptr = nullptr;
  if (row_ids == nullptr && n_src_cols == cols) {
    rm_ptr = src_rm.data() + static_cast<size_t>(row_offset) * static_cast<size_t>(n_src_cols);
  } else {
    const size_t need = static_cast<size_t>(B) * static_cast<size_t>(cols);
    if (tmp_rm.size() < need) tmp_rm.resize(need);
    const size_t row_bytes = static_cast<size_t>(cols) * sizeof(float);
    for (int bi = 0; bi < B; ++bi) {
      int r = row_ids ? row_ids[row_offset + bi] : (row_offset + bi);
      std::memcpy(tmp_rm.data() + static_cast<size_t>(bi) * static_cast<size_t>(cols),
                  src_rm.data() + static_cast<size_t>(r) * static_cast<size_t>(n_src_cols),
                  row_bytes);
    }
    rm_ptr = tmp_rm.data();
  }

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
  int k_pathways = 4;
  int hidden_dim = 48;
  int max_epochs = 16;
  int batch_size = 128;
  int patience = 5;
  double lr = 4e-3;
  double weight_decay = 2e-3;
  int max_tree_knots = 24;
  int max_ple_cols = 16;
  int ple_bins = 12;
  int max_periodic_cols = 16;
  int periodic_k_freq = 8;
  int periodic_d_proj = 2;
  bool use_ts_refinement = true;
  int verbose = 0;
  math::LogFn log_fn = nullptr;
};

struct TrunkFitResult {
  Eigen::MatrixXd train_oob_eta;   // N x out_dim (strictly out-of-fold prediction)
  Eigen::MatrixXd train_psi_nn;    // N x q_nn (out-of-fold neural latent coordinates for Step 4)
  double best_oob_loss = 0.0;
  int active_folds = 0;
  int avg_best_epoch = 0;
  bool improved = false;
};

struct SubTrunk {
  int K = 4;
  int H = 48;
  int d_static = 1;
  int d_in = 1;
  int d_ctx = 1;
  int out_dim = 1;
  int n_per = 0;
  int k_freq = 8;
  int d_proj = 2;
  bool active = false;
  int best_epoch = 0;
  double best_alpha = 0.0;
  double fold_base_val_loss = 0.0;
  double fold_best_val_loss = 0.0;
  std::vector<std::string> epoch_logs;

  math::AdamParam per_omega;   // n_per x k_freq
  math::AdamParam per_phase;   // n_per x k_freq
  std::vector<math::AdamParam> per_W; // n_per x (k_freq x d_proj)
  math::AdamParam per_bias;    // n_per x d_proj

  math::AdamParam R_in;        // d_in x K
  math::AdamParam W1;          // d_in x H
  math::AdamParam B1;          // H x K
  math::AdamParam W2;          // H x H
  math::AdamParam B2;          // H x K
  math::AdamParam Gamma_film;  // d_ctx x H
  math::AdamParam Beta_film;   // d_ctx x H
  std::vector<math::AdamParam> W_out;  // K x (H x out_dim)
  math::AdamParam b_out;       // out_dim x K

  math::AdamParam W_attn_ctx;  // d_ctx x K (Tree-Query Pathway Attention query projection)
  math::AdamParam W_attn_h;    // H x K (pathway key projection)
  math::AdamParam b_attn;      // 1 x K (pathway prior logit bias)

  void reset_first_moments() {
    per_omega.reset_first_moment();
    per_phase.reset_first_moment();
    for (auto& pw : per_W) pw.reset_first_moment();
    per_bias.reset_first_moment();
    R_in.reset_first_moment();
    W1.reset_first_moment();
    B1.reset_first_moment();
    W2.reset_first_moment();
    B2.reset_first_moment();
    Gamma_film.reset_first_moment();
    Beta_film.reset_first_moment();
    for (auto& wo : W_out) wo.reset_first_moment();
    b_out.reset_first_moment();
    W_attn_ctx.reset_first_moment();
    W_attn_h.reset_first_moment();
    b_attn.reset_first_moment();
  }

  struct Snapshot {
    Eigen::MatrixXf per_omega, per_phase, per_bias;
    std::vector<Eigen::MatrixXf> per_W;
    Eigen::MatrixXf R_in, W1, B1, W2, B2, Gamma_film, Beta_film, b_out;
    Eigen::MatrixXf W_attn_ctx, W_attn_h, b_attn;
    std::vector<Eigen::MatrixXf> W_out;

    void capture(const SubTrunk& m) {
      per_omega = m.per_omega.val;
      per_phase = m.per_phase.val;
      per_bias = m.per_bias.val;
      per_W.resize(m.per_W.size());
      for (size_t i = 0; i < m.per_W.size(); ++i) per_W[i] = m.per_W[i].val;
      R_in = m.R_in.val;
      W1 = m.W1.val;
      B1 = m.B1.val;
      W2 = m.W2.val;
      B2 = m.B2.val;
      Gamma_film = m.Gamma_film.val;
      Beta_film = m.Beta_film.val;
      b_out = m.b_out.val;
      W_attn_ctx = m.W_attn_ctx.val;
      W_attn_h = m.W_attn_h.val;
      b_attn = m.b_attn.val;
      W_out.resize(m.W_out.size());
      for (size_t k = 0; k < m.W_out.size(); ++k) W_out[k] = m.W_out[k].val;
    }

    void restore(SubTrunk& m) const {
      m.per_omega.val = per_omega;
      m.per_phase.val = per_phase;
      m.per_bias.val = per_bias;
      for (size_t i = 0; i < per_W.size(); ++i) m.per_W[i].val = per_W[i];
      m.R_in.val = R_in;
      m.W1.val = W1;
      m.B1.val = B1;
      m.W2.val = W2;
      m.B2.val = B2;
      m.Gamma_film.val = Gamma_film;
      m.Beta_film.val = Beta_film;
      m.b_out.val = b_out;
      m.W_attn_ctx.val = W_attn_ctx;
      m.W_attn_h.val = W_attn_h;
      m.b_attn.val = b_attn;
      for (size_t k = 0; k < W_out.size(); ++k) m.W_out[k].val = W_out[k];
    }

    static void blend_from(const Snapshot& a, const Snapshot& b, float lam_b, SubTrunk& m) {
      float lam_a = 1.0f - lam_b;
      m.per_omega.val.noalias() = lam_a * a.per_omega + lam_b * b.per_omega;
      m.per_phase.val.noalias() = lam_a * a.per_phase + lam_b * b.per_phase;
      m.per_bias.val.noalias() = lam_a * a.per_bias + lam_b * b.per_bias;
      for (size_t i = 0; i < a.per_W.size(); ++i) m.per_W[i].val.noalias() = lam_a * a.per_W[i] + lam_b * b.per_W[i];
      m.R_in.val.noalias() = lam_a * a.R_in + lam_b * b.R_in;
      m.W1.val.noalias() = lam_a * a.W1 + lam_b * b.W1;
      m.B1.val.noalias() = lam_a * a.B1 + lam_b * b.B1;
      m.W2.val.noalias() = lam_a * a.W2 + lam_b * b.W2;
      m.B2.val.noalias() = lam_a * a.B2 + lam_b * b.B2;
      m.Gamma_film.val.noalias() = lam_a * a.Gamma_film + lam_b * b.Gamma_film;
      m.Beta_film.val.noalias() = lam_a * a.Beta_film + lam_b * b.Beta_film;
      m.b_out.val.noalias() = lam_a * a.b_out + lam_b * b.b_out;
      m.W_attn_ctx.val.noalias() = lam_a * a.W_attn_ctx + lam_b * b.W_attn_ctx;
      m.W_attn_h.val.noalias() = lam_a * a.W_attn_h + lam_b * b.W_attn_h;
      m.b_attn.val.noalias() = lam_a * a.b_attn + lam_b * b.b_attn;
      for (size_t k = 0; k < a.W_out.size(); ++k) m.W_out[k].val.noalias() = lam_a * a.W_out[k] + lam_b * b.W_out[k];
    }
  };

  void init_weights(int k_path, int h_dim, int d_st, int d_input, int d_context, int out_d,
                    int n_periodic, int kf, int dp, std::mt19937& rng) {
    K = std::clamp(k_path, 1, 4);
    H = h_dim;
    d_static = d_st;
    d_in = d_input;
    d_ctx = d_context;
    out_dim = out_d;
    n_per = n_periodic;
    k_freq = kf;
    d_proj = dp;
    active = false;
    best_epoch = 0;
    best_alpha = 0.0;
    fold_base_val_loss = 0.0;
    fold_best_val_loss = 0.0;
    epoch_logs.clear();

    per_omega.init(n_per, k_freq);
    per_phase.init(n_per, k_freq);
    per_bias.init(n_per, d_proj);
    per_W.resize(n_per);

    std::normal_distribution<double> norm_om(0.0, 0.15);
    std::uniform_real_distribution<double> uni_ph(-math::kPi, math::kPi);
    double wp_bound = 1.0 / std::sqrt(static_cast<double>(std::max(1, k_freq)));
    std::uniform_real_distribution<double> uni_wp(-wp_bound, wp_bound);
    for (int u = 0; u < n_per; ++u) {
      for (int f = 0; f < k_freq; ++f) {
        per_omega.val(u, f) = static_cast<float>(norm_om(rng));
        per_phase.val(u, f) = static_cast<float>(uni_ph(rng));
      }
      per_W[u].init(k_freq, d_proj);
      for (int f = 0; f < k_freq; ++f) {
        for (int c = 0; c < d_proj; ++c) per_W[u].val(f, c) = static_cast<float>(uni_wp(rng));
      }
    }

    R_in.init(d_in, K, 1.0f);
    std::normal_distribution<double> norm_r(0.0, 0.12);
    for (int c = 0; c < d_in; ++c) {
      for (int k = 0; k < K; ++k) R_in.val(c, k) = static_cast<float>(1.0 + norm_r(rng));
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

    // Zero-init context modulators; initialize W_out with small zero-sum pathway-diverse weights
    // so initial ensemble output ~0 while providing non-zero backprop & attention routing from Step 1
    Gamma_film.init(d_ctx, H, 0.0f);
    Beta_film.init(d_ctx, H, 0.0f);
    W_out.resize(K);
    for (int k = 0; k < K; ++k) {
      W_out[k].init(H, out_dim, 0.0f);
    }
    if (K >= 2) {
      std::normal_distribution<double> norm_out(0.0, 0.02);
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
    W_attn_ctx.init(d_ctx, K, 0.0f);
    W_attn_h.init(H, K, 0.0f);
    b_attn.init(1, K, 0.0f);
  }

  void forward_periodic(const Eigen::MatrixXf& X_per_b, int B, Eigen::MatrixXf& X_in_b, int col_offset,
                        std::vector<Eigen::MatrixXf>& cache_Theta,
                        std::vector<Eigen::MatrixXf>& cache_Z, bool save_cache) const {
    constexpr float kTwoPi = static_cast<float>(2.0 * math::kPi);
    for (int u = 0; u < n_per; ++u) {
      const float* xp = X_per_b.col(u).data();
      int out_start = col_offset + u * d_proj;
      Eigen::MatrixXf& Z_mat = save_cache ? cache_Z[u] : cache_Z[0];
      Eigen::MatrixXf& Th_mat = save_cache ? cache_Theta[u] : cache_Theta[0];
      for (int f = 0; f < k_freq; ++f) {
        float w = kTwoPi * per_omega.val(u, f);
        float ph = per_phase.val(u, f);
        float* th_c = Th_mat.col(f).data();
        float* z_c = Z_mat.col(f).data();
        for (int bi = 0; bi < B; ++bi) th_c[bi] = w * xp[bi] + ph;
        math::vcos_f32(B, th_c, z_c);
      }
      for (int c = 0; c < d_proj; ++c) {
        float bv = per_bias.val(u, c);
        float* dst = X_in_b.col(out_start + c).data();
        std::fill(dst, dst + B, bv);
        for (int f = 0; f < k_freq; ++f) {
          float wv = per_W[u].val(f, c);
          const float* z_c = Z_mat.col(f).data();
          for (int bi = 0; bi < B; ++bi) dst[bi] += wv * z_c[bi];
        }
      }
    }
  }

  struct SliceWork {
    int max_rows = 0;
    std::vector<float> tmp_rm;
    Eigen::MatrixXf X_in_b, X_per_b, C_b;
    std::vector<Eigen::MatrixXf> cache_Theta, cache_Z;
    Eigen::MatrixXf G_raw_b, B_raw_b, Gamma_b;
    Eigen::MatrixXf Xk_all, A1_all, H1_all, A2_all, S2_all, H2_all;
    Eigen::MatrixXf dH2_all, dA2_all, dH1_all, dA1_all, dXk_all;
    std::vector<Eigen::MatrixXf> Eta_k, dEta_k;
    Eigen::MatrixXf dX_in, dGamma_raw, dBeta_raw;
    Eigen::MatrixXf Attn_ctx_b, Attn_h_b, dA_attn;
    Eigen::MatrixXf grad_Z_p, grad_Th_p;
    std::vector<double> ens_d, g_ens, e_tmp, gk;

    void allocate(int max_b, int k_arg, int h_arg, int d_in_arg, int d_ctx_arg, int out_dim_arg, int n_per_arg, int k_freq_arg) {
      max_rows = std::max(1, max_b);
      int k_max = k_arg * max_rows;
      X_in_b.resize(max_rows, d_in_arg);
      X_per_b.resize(max_rows, std::max(1, n_per_arg));
      C_b.resize(max_rows, d_ctx_arg);
      cache_Theta.assign(n_per_arg, Eigen::MatrixXf(max_rows, std::max(1, k_freq_arg)));
      cache_Z.assign(n_per_arg, Eigen::MatrixXf(max_rows, std::max(1, k_freq_arg)));
      G_raw_b.resize(max_rows, h_arg);
      B_raw_b.resize(max_rows, h_arg);
      Gamma_b.resize(max_rows, h_arg);
      Xk_all.resize(k_max, d_in_arg);
      A1_all.resize(k_max, h_arg);
      H1_all.resize(k_max, h_arg);
      A2_all.resize(k_max, h_arg);
      S2_all.resize(k_max, h_arg);
      H2_all.resize(k_max, h_arg);
      dH2_all.resize(k_max, h_arg);
      dA2_all.resize(k_max, h_arg);
      dH1_all.resize(k_max, h_arg);
      dA1_all.resize(k_max, h_arg);
      dXk_all.resize(k_max, d_in_arg);
      Eta_k.assign(k_arg, Eigen::MatrixXf(max_rows, out_dim_arg));
      dEta_k.assign(k_arg, Eigen::MatrixXf(max_rows, out_dim_arg));
      dX_in.resize(max_rows, d_in_arg);
      dGamma_raw.resize(max_rows, h_arg);
      dBeta_raw.resize(max_rows, h_arg);
      Attn_ctx_b.resize(max_rows, k_arg);
      Attn_h_b.resize(max_rows, k_arg);
      dA_attn.resize(max_rows, k_arg);
      grad_Z_p.resize(max_rows, std::max(1, k_freq_arg));
      grad_Th_p.resize(max_rows, std::max(1, k_freq_arg));
      ens_d.resize(out_dim_arg);
      g_ens.resize(out_dim_arg);
      e_tmp.resize(out_dim_arg);
      gk.resize(out_dim_arg);
    }
  };

  struct SliceGrad {
    Eigen::MatrixXf grad_R_in, grad_W1, grad_B1, grad_W2, grad_B2, grad_Gamma, grad_Beta;
    Eigen::MatrixXf grad_b_out, grad_W_attn_ctx, grad_W_attn_h, grad_b_attn;
    std::vector<Eigen::MatrixXf> grad_W_out;
    Eigen::MatrixXf grad_per_om, grad_per_ph, grad_per_bias;
    std::vector<Eigen::MatrixXf> grad_per_W;

    void allocate(int k_arg, int h_arg, int d_in_arg, int d_ctx_arg, int out_dim_arg, int n_per_arg, int k_freq_arg, int d_proj_arg) {
      grad_R_in.resize(d_in_arg, k_arg);
      grad_W1.resize(d_in_arg, h_arg);
      grad_B1.resize(h_arg, k_arg);
      grad_W2.resize(h_arg, h_arg);
      grad_B2.resize(h_arg, k_arg);
      grad_Gamma.resize(d_ctx_arg, h_arg);
      grad_Beta.resize(d_ctx_arg, h_arg);
      grad_b_out.resize(out_dim_arg, k_arg);
      grad_W_attn_ctx.resize(d_ctx_arg, k_arg);
      grad_W_attn_h.resize(h_arg, k_arg);
      grad_b_attn.resize(1, k_arg);
      grad_W_out.assign(k_arg, Eigen::MatrixXf(h_arg, out_dim_arg));
      grad_per_om.resize(n_per_arg, k_freq_arg);
      grad_per_ph.resize(n_per_arg, k_freq_arg);
      grad_per_bias.resize(n_per_arg, d_proj_arg);
      grad_per_W.assign(n_per_arg, Eigen::MatrixXf(k_freq_arg, d_proj_arg));
    }

    void add_from(const SliceGrad& o) {
      grad_R_in.noalias() += o.grad_R_in;
      grad_W1.noalias() += o.grad_W1;
      grad_B1.noalias() += o.grad_B1;
      grad_W2.noalias() += o.grad_W2;
      grad_B2.noalias() += o.grad_B2;
      grad_Gamma.noalias() += o.grad_Gamma;
      grad_Beta.noalias() += o.grad_Beta;
      grad_b_out.noalias() += o.grad_b_out;
      grad_W_attn_ctx.noalias() += o.grad_W_attn_ctx;
      grad_W_attn_h.noalias() += o.grad_W_attn_h;
      grad_b_attn.noalias() += o.grad_b_attn;
      for (size_t k = 0; k < grad_W_out.size(); ++k) {
        grad_W_out[k].noalias() += o.grad_W_out[k];
      }
      if (grad_per_om.size() > 0) {
        grad_per_om.noalias() += o.grad_per_om;
        grad_per_ph.noalias() += o.grad_per_ph;
        grad_per_bias.noalias() += o.grad_per_bias;
        for (size_t u = 0; u < grad_per_W.size(); ++u) {
          grad_per_W[u].noalias() += o.grad_per_W[u];
        }
      }
    }
  };

  void compute_slice_grads(const RowMatXf& X_st_rm, const RowMatXf& X_per_rm, const RowMatXf& C_ctx_rm,
                           const std::vector<double>& y_work, const Eigen::MatrixXd& base_work,
                           const int* row_ids, int B, float inv_b, TaskType task,
                           SliceWork& sw, SliceGrad& sg) const {
    const int ld_b = sw.max_rows;
    const int KB = K * B;
    const float inv_sqrt_din = 1.0f / std::sqrt(static_cast<float>(std::max(1, d_in)));
    const float inv_sqrt_dctx = 1.0f / std::sqrt(static_cast<float>(std::max(1, d_ctx)));
    const float inv_sqrt_H = 1.0f / std::sqrt(static_cast<float>(std::max(1, H)));
    const float w1_scale = 1.55f * inv_sqrt_din;
    const float w2_scale = 1.60f * inv_sqrt_H;
    constexpr float kTwoPi = static_cast<float>(2.0 * math::kPi);
    const float w_attn_loss = 0.75f;
    const float w_aux_loss = 0.25f / static_cast<float>(K);

    gather_rows_to_colmajor(X_st_rm, row_ids, 0, B, d_static, sw.X_in_b.data(), ld_b, sw.tmp_rm);
    if (n_per > 0) {
      gather_rows_to_colmajor(X_per_rm, row_ids, 0, B, n_per, sw.X_per_b.data(), ld_b, sw.tmp_rm);
      forward_periodic(sw.X_per_b, B, sw.X_in_b, d_static, sw.cache_Theta, sw.cache_Z, true);
    }
    gather_rows_to_colmajor(C_ctx_rm, row_ids, 0, B, d_ctx, sw.C_b.data(), ld_b, sw.tmp_rm);

    math::gemm_f32_raw(false, false, B, H, d_ctx,
                       sw.C_b.data(), ld_b, Gamma_film.val.data(), d_ctx,
                       sw.G_raw_b.data(), ld_b, inv_sqrt_dctx, 0.0f);
    math::gemm_f32_raw(false, false, B, H, d_ctx,
                       sw.C_b.data(), ld_b, Beta_film.val.data(), d_ctx,
                       sw.B_raw_b.data(), ld_b, inv_sqrt_dctx, 0.0f);
    math::gemm_f32_raw(false, false, B, K, d_ctx,
                       sw.C_b.data(), ld_b, W_attn_ctx.val.data(), d_ctx,
                       sw.Attn_ctx_b.data(), ld_b, inv_sqrt_dctx, 0.0f);
    if (B == ld_b) {
      math::vtanh_f32(B * H, sw.G_raw_b.data(), sw.Gamma_b.data());
    } else {
      for (int c = 0; c < H; ++c) {
        math::vtanh_f32(B, sw.G_raw_b.col(c).data(), sw.Gamma_b.col(c).data());
      }
    }

    // 1. Stacked forward pass across all K pathways
    for (int c = 0; c < d_in; ++c) {
      const float* src = sw.X_in_b.col(c).data();
      float* dst_col = sw.Xk_all.data() + static_cast<size_t>(c) * KB;
      for (int k = 0; k < K; ++k) {
        float rk = R_in.val(c, k);
        float* dst = dst_col + static_cast<size_t>(k) * B;
        for (int bi = 0; bi < B; ++bi) dst[bi] = src[bi] * rk;
      }
    }
    math::gemm_f32_raw(false, false, KB, H, d_in,
                       sw.Xk_all.data(), KB, W1.val.data(), d_in,
                       sw.A1_all.data(), KB, w1_scale, 0.0f);
    const int n_act = KB * H;
    float* a1_base = sw.A1_all.data();
    float* neg_buf = sw.dA1_all.data();
    float* h1_base = sw.H1_all.data();
    for (int c = 0; c < H; ++c) {
      float* a_col_base = a1_base + static_cast<size_t>(c) * KB;
      float* n_col_base = neg_buf + static_cast<size_t>(c) * KB;
      for (int k = 0; k < K; ++k) {
        float bk = B1.val(c, k);
        size_t off = static_cast<size_t>(k) * B;
        float* a_col = a_col_base + off;
        float* n_col = n_col_base + off;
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

    math::gemm_f32_raw(false, false, KB, H, H,
                       sw.H1_all.data(), KB, W2.val.data(), H,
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
    for (int c = 0; c < H; ++c) {
      const float* g_col = sw.Gamma_b.col(c).data();
      const float* b_col = sw.B_raw_b.col(c).data();
      float* a2_cbase = a2_base_all + static_cast<size_t>(c) * KB;
      float* s2_cbase = s2_base_all + static_cast<size_t>(c) * KB;
      float* h2_cbase = sw.H2_all.data() + static_cast<size_t>(c) * KB;
      const float* h1_cbase = sw.H1_all.data() + static_cast<size_t>(c) * KB;
      for (int k = 0; k < K; ++k) {
        size_t off = static_cast<size_t>(k) * B;
        float* a2_col = a2_cbase + off;
        float* s2_col = s2_cbase + off;
        float* h2_col = h2_cbase + off;
        const float* h1_col = h1_cbase + off;
        for (int bi = 0; bi < B; ++bi) {
          float sig = 1.0f / (1.0f + s2_col[bi]);
          float s2 = a2_col[bi] * sig;
          a2_col[bi] = sig;
          s2_col[bi] = s2;
          h2_col[bi] = s2 * (1.0f + g_col[bi]) + b_col[bi] + 0.5f * h1_col[bi];
        }
      }
    }
    for (int k = 0; k < K; ++k) {
      const float* h2_k = sw.H2_all.data() + static_cast<size_t>(k) * B;
      math::gemm_f32_raw(false, false, B, 1, H,
                         h2_k, KB, W_attn_h.val.col(k).data(), H,
                         sw.Attn_h_b.col(k).data(), ld_b, inv_sqrt_H, 0.0f);
      math::gemm_f32_raw(false, false, B, out_dim, H,
                         h2_k, KB, W_out[k].val.data(), H,
                         sw.Eta_k[k].data(), ld_b, inv_sqrt_H, 0.0f);
    }

    // 2. Tree-Query Softmax Attention over pathways + hybrid output & gate gradients
    double* ens_d = sw.ens_d.data();
    double* g_ens = sw.g_ens.data();
    double* e_tmp = sw.e_tmp.data();
    double* gk = sw.gk.data();
    for (int bi = 0; bi < B; ++bi) {
      int r = row_ids[bi];
      double a_log[4] = {0.0, 0.0, 0.0, 0.0};
      double max_a = -std::numeric_limits<double>::infinity();
      for (int k = 0; k < K; ++k) {
        double av = static_cast<double>(sw.Attn_ctx_b(bi, k) + sw.Attn_h_b(bi, k) + b_attn.val(0, k));
        a_log[k] = av;
        if (av > max_a) max_a = av;
      }
      double sum_pi = 0.0;
      double pi_w[4] = {0.0, 0.0, 0.0, 0.0};
      for (int k = 0; k < K; ++k) {
        double ev = std::exp(std::max(-30.0, a_log[k] - max_a));
        pi_w[k] = ev;
        sum_pi += ev;
      }
      double inv_spi = (sum_pi > 0.0) ? (1.0 / sum_pi) : (1.0 / static_cast<double>(K));
      for (int k = 0; k < K; ++k) {
        pi_w[k] *= inv_spi;
      }

      for (int oc = 0; oc < out_dim; ++oc) {
        double dv = 0.0;
        for (int k = 0; k < K; ++k) {
          dv += pi_w[k] * static_cast<double>(sw.Eta_k[k](bi, oc) + b_out.val(oc, k));
        }
        ens_d[oc] = dv;
      }

      if (task == TaskType::Regression) {
        g_ens[0] = (base_work(r, 0) + ens_d[0] - y_work[r]) * inv_b;
      } else if (task == TaskType::Binary) {
        double eta = std::clamp(base_work(r, 0) + ens_d[0], -30.0, 30.0);
        double p = 1.0 / (1.0 + std::exp(-eta));
        g_ens[0] = (p - y_work[r]) * inv_b;
      } else {
        double max_e = -std::numeric_limits<double>::infinity();
        int cls = std::clamp(static_cast<int>(std::llround(y_work[r])), 0, out_dim - 1);
        for (int oc = 0; oc < out_dim; ++oc) {
          double ev = base_work(r, oc) + ens_d[oc];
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
          g_ens[oc] = (e_tmp[oc] * inv_se - ((oc == cls) ? 1.0 : 0.0)) * inv_b;
        }
      }

      for (int k = 0; k < K; ++k) {
        if (task == TaskType::Regression) {
          double pred = base_work(r, 0) + static_cast<double>(sw.Eta_k[k](bi, 0) + b_out.val(0, k));
          gk[0] = (pred - y_work[r]) * inv_b;
        } else if (task == TaskType::Binary) {
          double eta = std::clamp(base_work(r, 0) + static_cast<double>(sw.Eta_k[k](bi, 0) + b_out.val(0, k)), -30.0, 30.0);
          double p = 1.0 / (1.0 + std::exp(-eta));
          gk[0] = (p - y_work[r]) * inv_b;
        } else {
          double max_e = -std::numeric_limits<double>::infinity();
          int cls = std::clamp(static_cast<int>(std::llround(y_work[r])), 0, out_dim - 1);
          for (int oc = 0; oc < out_dim; ++oc) {
            double ev = base_work(r, oc) + static_cast<double>(sw.Eta_k[k](bi, oc) + b_out.val(oc, k));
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
            gk[oc] = (e_tmp[oc] * inv_se - ((oc == cls) ? 1.0 : 0.0)) * inv_b;
          }
        }

        double d_score = 0.0;
        for (int oc = 0; oc < out_dim; ++oc) {
          double ek = static_cast<double>(sw.Eta_k[k](bi, oc) + b_out.val(oc, k));
          d_score += g_ens[oc] * (ek - ens_d[oc]);
          sw.dEta_k[k](bi, oc) = static_cast<float>(w_attn_loss * pi_w[k] * g_ens[oc] + w_aux_loss * gk[oc]);
        }
        sw.dA_attn(bi, k) = static_cast<float>(w_attn_loss * pi_w[k] * d_score);
      }
    }

    math::gemm_f32_raw(true, false, d_ctx, K, B,
                       sw.C_b.data(), ld_b, sw.dA_attn.data(), ld_b,
                       sg.grad_W_attn_ctx.data(), d_ctx, inv_sqrt_dctx, 0.0f);
    for (int k = 0; k < K; ++k) {
      float sb = 0.0f;
      const float* da_col = sw.dA_attn.col(k).data();
      for (int bi = 0; bi < B; ++bi) sb += da_col[bi];
      sg.grad_b_attn(0, k) = sb;
    }

    // 3. Stacked backward pass across all K pathways
    sw.dGamma_raw.topRows(B).setZero();
    sw.dBeta_raw.topRows(B).setZero();

    for (int k = 0; k < K; ++k) {
      const float* h2_k = sw.H2_all.data() + static_cast<size_t>(k) * B;
      float* dh2_k = sw.dH2_all.data() + static_cast<size_t>(k) * B;

      math::gemm_f32_raw(true, false, H, out_dim, B,
                         h2_k, KB, sw.dEta_k[k].data(), ld_b,
                         sg.grad_W_out[k].data(), H, inv_sqrt_H, 0.0f);
      for (int oc = 0; oc < out_dim; ++oc) {
        float s = 0.0f;
        const float* de = sw.dEta_k[k].col(oc).data();
        for (int bi = 0; bi < B; ++bi) s += de[bi];
        sg.grad_b_out(oc, k) = s;
      }
      math::gemm_f32_raw(false, true, B, H, out_dim,
                         sw.dEta_k[k].data(), ld_b, W_out[k].val.data(), H,
                         dh2_k, KB, inv_sqrt_H, 0.0f);
      math::gemm_f32_raw(true, false, H, 1, B,
                         h2_k, KB, sw.dA_attn.col(k).data(), ld_b,
                         sg.grad_W_attn_h.col(k).data(), H, inv_sqrt_H, 0.0f);
      {
        const float* da_col = sw.dA_attn.col(k).data();
        for (int c = 0; c < H; ++c) {
          float wh_inv = W_attn_h.val(c, k) * inv_sqrt_H;
          if (wh_inv != 0.0f) {
            float* dh2_c = dh2_k + static_cast<size_t>(c) * KB;
            for (int bi = 0; bi < B; ++bi) dh2_c[bi] += da_col[bi] * wh_inv;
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
        const float* g_c = sw.Gamma_b.col(c).data();
        float* dg_c = sw.dGamma_raw.col(c).data();
        float* db_c = sw.dBeta_raw.col(c).data();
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
        sg.grad_B2(c, k) = gb2;
      }
    }

    math::gemm_f32_raw(true, false, H, H, KB,
                       sw.H1_all.data(), KB, sw.dA2_all.data(), KB,
                       sg.grad_W2.data(), H, w2_scale, 0.0f);
    math::gemm_f32_raw(false, true, KB, H, H,
                       sw.dA2_all.data(), KB, W2.val.data(), H,
                       sw.dH1_all.data(), KB, w2_scale, 0.0f);

    for (int k = 0; k < K; ++k) {
      for (int c = 0; c < H; ++c) {
        float gb1 = 0.0f;
        size_t col_off = static_cast<size_t>(c) * KB + static_cast<size_t>(k) * B;
        const float* dh2_c = sw.dH2_all.data() + col_off;
        const float* a1_c = sw.A1_all.data() + col_off;
        const float* h1_c = sw.H1_all.data() + col_off;
        const float* dh1_c = sw.dH1_all.data() + col_off;
        float* da1_c = sw.dA1_all.data() + col_off;
        for (int bi = 0; bi < B; ++bi) {
          float dh1v = dh1_c[bi] + 0.5f * dh2_c[bi];
          float sig = a1_c[bi];
          float dsilu = sig + h1_c[bi] * (1.0f - sig);
          float da1 = dh1v * dsilu;
          da1_c[bi] = da1;
          gb1 += da1;
        }
        sg.grad_B1(c, k) = gb1;
      }
    }

    math::gemm_f32_raw(true, false, d_in, H, KB,
                       sw.Xk_all.data(), KB, sw.dA1_all.data(), KB,
                       sg.grad_W1.data(), d_in, w1_scale, 0.0f);
    math::gemm_f32_raw(false, true, KB, d_in, H,
                       sw.dA1_all.data(), KB, W1.val.data(), d_in,
                       sw.dXk_all.data(), KB, w1_scale, 0.0f);

    for (int c = 0; c < d_static; ++c) {
      const float* x_col = sw.X_in_b.col(c).data();
      const float* dxk_col_base = sw.dXk_all.data() + static_cast<size_t>(c) * KB;
      for (int k = 0; k < K; ++k) {
        const float* dxk_col = dxk_col_base + static_cast<size_t>(k) * B;
        float gr = 0.0f;
        for (int bi = 0; bi < B; ++bi) gr += x_col[bi] * dxk_col[bi];
        sg.grad_R_in(c, k) = gr;
      }
    }
    for (int c = d_static; c < d_in; ++c) {
      const float* x_col = sw.X_in_b.col(c).data();
      float* dx_col = sw.dX_in.col(c).data();
      const float* dxk_col_base = sw.dXk_all.data() + static_cast<size_t>(c) * KB;
      {
        float rk0 = R_in.val(c, 0);
        const float* dxk0 = dxk_col_base;
        float gr0 = 0.0f;
        for (int bi = 0; bi < B; ++bi) {
          gr0 += x_col[bi] * dxk0[bi];
          dx_col[bi] = dxk0[bi] * rk0;
        }
        sg.grad_R_in(c, 0) = gr0;
      }
      for (int k = 1; k < K; ++k) {
        float rk = R_in.val(c, k);
        const float* dxk_col = dxk_col_base + static_cast<size_t>(k) * B;
        float gr = 0.0f;
        for (int bi = 0; bi < B; ++bi) {
          gr += x_col[bi] * dxk_col[bi];
          dx_col[bi] += dxk_col[bi] * rk;
        }
        sg.grad_R_in(c, k) = gr;
      }
    }

    math::gemm_f32_raw(true, false, d_ctx, H, B,
                       sw.C_b.data(), ld_b, sw.dGamma_raw.data(), ld_b,
                       sg.grad_Gamma.data(), d_ctx, inv_sqrt_dctx, 0.0f);
    math::gemm_f32_raw(true, false, d_ctx, H, B,
                       sw.C_b.data(), ld_b, sw.dBeta_raw.data(), ld_b,
                       sg.grad_Beta.data(), d_ctx, inv_sqrt_dctx, 0.0f);

    for (int u = 0; u < n_per; ++u) {
      int out_start = d_static + u * d_proj;
      for (int c = 0; c < d_proj; ++c) {
        const float* u_col = sw.dX_in.col(out_start + c).data();
        float s = 0.0f;
        for (int bi = 0; bi < B; ++bi) s += u_col[bi];
        sg.grad_per_bias(u, c) = s;
        for (int f = 0; f < k_freq; ++f) {
          const float* z_col = sw.cache_Z[u].col(f).data();
          float dot = 0.0f;
          for (int bi = 0; bi < B; ++bi) dot += z_col[bi] * u_col[bi];
          sg.grad_per_W[u](f, c) = dot;
        }
      }
      for (int f = 0; f < k_freq; ++f) {
        float* gz_col = sw.grad_Z_p.col(f).data();
        std::fill(gz_col, gz_col + B, 0.0f);
        for (int c = 0; c < d_proj; ++c) {
          float wv = per_W[u].val(f, c);
          const float* u_col = sw.dX_in.col(out_start + c).data();
          for (int bi = 0; bi < B; ++bi) gz_col[bi] += wv * u_col[bi];
        }
      }

      const float* xp_col = sw.X_per_b.col(u).data();
      for (int f = 0; f < k_freq; ++f) {
        const float* gz_col = sw.grad_Z_p.col(f).data();
        const float* th_col = sw.cache_Theta[u].col(f).data();
        float* gth_col = sw.grad_Th_p.col(f).data();
        math::vsin_f32(B, th_col, gth_col);
        float sum_ph = 0.0f, sum_om = 0.0f;
        for (int bi = 0; bi < B; ++bi) {
          float gth = -gz_col[bi] * gth_col[bi];
          sum_ph += gth;
          sum_om += xp_col[bi] * gth;
        }
        sg.grad_per_ph(u, f) = sum_ph;
        sg.grad_per_om(u, f) = kTwoPi * sum_om;
      }
    }
  }

  void eval_rows(const RowMatXf& X_st_rm, const RowMatXf& X_per_rm,
                 const RowMatXf& C_ctx_rm, const std::vector<int>& rows,
                 Eigen::MatrixXd& out_delta, Eigen::MatrixXd* out_h_penult) const {
    int n_eval = rows.empty() ? static_cast<int>(X_st_rm.rows()) : static_cast<int>(rows.size());
    if (n_eval <= 0) return;

    constexpr int kEvalChunk = 512;
    const int chunk = std::min(n_eval, kEvalChunk);
    const int n_chunks = (n_eval + chunk - 1) / chunk;
    const int* row_ids = rows.empty() ? nullptr : rows.data();
    const float inv_sqrt_din = 1.0f / std::sqrt(static_cast<float>(std::max(1, d_in)));
    const float inv_sqrt_dctx = 1.0f / std::sqrt(static_cast<float>(std::max(1, d_ctx)));
    const float inv_sqrt_H = 1.0f / std::sqrt(static_cast<float>(std::max(1, H)));
    const float w1_scale = 1.55f * inv_sqrt_din;
    const float w2_scale = 1.60f * inv_sqrt_H;

#ifdef _OPENMP
    const bool par = (omp_in_parallel() == 0) && (n_chunks >= 2) && (n_eval >= 2048);
#pragma omp parallel if (par)
#endif
    {
      std::vector<float> tmp_rm;
      Eigen::MatrixXf X_in_c(chunk, d_in);
      Eigen::MatrixXf X_per_c(chunk, std::max(1, n_per));
      Eigen::MatrixXf C_c(chunk, d_ctx);
      std::vector<Eigen::MatrixXf> tmp_Th(1, Eigen::MatrixXf(chunk, std::max(1, k_freq)));
      std::vector<Eigen::MatrixXf> tmp_Z(1, Eigen::MatrixXf(chunk, std::max(1, k_freq)));
      Eigen::MatrixXf G_raw(chunk, H), B_raw(chunk, H), Gamma_c(chunk, H);
      Eigen::MatrixXf Xk_all(K * chunk, d_in), A1_all(K * chunk, H), H1_all(K * chunk, H);
      Eigen::MatrixXf A2_all(K * chunk, H), H2_all(K * chunk, H);
      std::vector<Eigen::MatrixXf> Eta_all(K, Eigen::MatrixXf(chunk, out_dim));
      Eigen::MatrixXf Attn_ctx(chunk, K), Attn_h(chunk, K);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 2)
#endif
      for (int ch = 0; ch < n_chunks; ++ch) {
        int st = ch * chunk;
        int B = std::min(chunk, n_eval - st);
        int KB = K * B;

        gather_rows_to_colmajor(X_st_rm, row_ids, st, B, d_static, X_in_c.data(), chunk, tmp_rm);
        if (n_per > 0) {
          gather_rows_to_colmajor(X_per_rm, row_ids, st, B, n_per, X_per_c.data(), chunk, tmp_rm);
          forward_periodic(X_per_c, B, X_in_c, d_static, tmp_Th, tmp_Z, false);
        }
        gather_rows_to_colmajor(C_ctx_rm, row_ids, st, B, d_ctx, C_c.data(), chunk, tmp_rm);

        math::gemm_f32_raw(false, false, B, H, d_ctx,
                           C_c.data(), chunk, Gamma_film.val.data(), d_ctx,
                           G_raw.data(), chunk, inv_sqrt_dctx, 0.0f);
        math::gemm_f32_raw(false, false, B, H, d_ctx,
                           C_c.data(), chunk, Beta_film.val.data(), d_ctx,
                           B_raw.data(), chunk, inv_sqrt_dctx, 0.0f);
        math::gemm_f32_raw(false, false, B, K, d_ctx,
                           C_c.data(), chunk, W_attn_ctx.val.data(), d_ctx,
                           Attn_ctx.data(), chunk, inv_sqrt_dctx, 0.0f);
        if (B == chunk) {
          math::vtanh_f32(B * H, G_raw.data(), Gamma_c.data());
        } else {
          for (int c = 0; c < H; ++c) {
            math::vtanh_f32(B, G_raw.col(c).data(), Gamma_c.col(c).data());
          }
        }

        for (int c = 0; c < d_in; ++c) {
          const float* src = X_in_c.col(c).data();
          float* dst_col = Xk_all.data() + static_cast<size_t>(c) * KB;
          for (int k = 0; k < K; ++k) {
            float rk = R_in.val(c, k);
            float* dst = dst_col + static_cast<size_t>(k) * B;
            for (int bi = 0; bi < B; ++bi) dst[bi] = src[bi] * rk;
          }
        }
        math::gemm_f32_raw(false, false, KB, H, d_in,
                           Xk_all.data(), KB, W1.val.data(), d_in,
                           A1_all.data(), KB, w1_scale, 0.0f);
        const int n_act = KB * H;
        float* a1_base = A1_all.data();
        float* neg1_buf = H1_all.data();
        float* exp1_buf = A2_all.data();
        for (int c = 0; c < H; ++c) {
          float* a_cbase = a1_base + static_cast<size_t>(c) * KB;
          float* n_cbase = neg1_buf + static_cast<size_t>(c) * KB;
          for (int k = 0; k < K; ++k) {
            float bk = B1.val(c, k);
            size_t off = static_cast<size_t>(k) * B;
            float* a_col = a_cbase + off;
            float* n_col = n_cbase + off;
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

        math::gemm_f32_raw(false, false, KB, H, H,
                           H1_all.data(), KB, W2.val.data(), H,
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
        for (int c = 0; c < H; ++c) {
          const float* g_col = Gamma_c.col(c).data();
          const float* b_col = B_raw.col(c).data();
          const float* a2_cbase = a2_base + static_cast<size_t>(c) * KB;
          const float* h1_cbase = H1_all.data() + static_cast<size_t>(c) * KB;
          float* h2_cbase = exp2_buf + static_cast<size_t>(c) * KB;
          for (int k = 0; k < K; ++k) {
            size_t off = static_cast<size_t>(k) * B;
            const float* a2_col = a2_cbase + off;
            const float* h1_col = h1_cbase + off;
            float* h2_col = h2_cbase + off;
            for (int bi = 0; bi < B; ++bi) {
              float s2 = a2_col[bi] / (1.0f + h2_col[bi]);
              h2_col[bi] = s2 * (1.0f + g_col[bi]) + b_col[bi] + 0.5f * h1_col[bi];
            }
          }
        }
        for (int k = 0; k < K; ++k) {
          const float* h2_k = H2_all.data() + static_cast<size_t>(k) * B;
          math::gemm_f32_raw(false, false, B, 1, H,
                             h2_k, KB, W_attn_h.val.col(k).data(), H,
                             Attn_h.col(k).data(), chunk, inv_sqrt_H, 0.0f);
          math::gemm_f32_raw(false, false, B, out_dim, H,
                             h2_k, KB, W_out[k].val.data(), H,
                             Eta_all[k].data(), chunk, inv_sqrt_H, 0.0f);
        }

        for (int bi = 0; bi < B; ++bi) {
          double logits_a[4] = {0.0, 0.0, 0.0, 0.0};
          double max_a = -std::numeric_limits<double>::infinity();
          for (int k = 0; k < K; ++k) {
            double av = static_cast<double>(Attn_ctx(bi, k) + Attn_h(bi, k) + b_attn.val(0, k));
            logits_a[k] = av;
            if (av > max_a) max_a = av;
          }
          double sum_pi = 0.0;
          double pi_w[4] = {0.0, 0.0, 0.0, 0.0};
          for (int k = 0; k < K; ++k) {
            double ev = std::exp(std::max(-30.0, logits_a[k] - max_a));
            pi_w[k] = ev;
            sum_pi += ev;
          }
          double inv_spi = (sum_pi > 0.0) ? (1.0 / sum_pi) : (1.0 / static_cast<double>(K));
          for (int k = 0; k < K; ++k) pi_w[k] *= inv_spi;

          for (int oc = 0; oc < out_dim; ++oc) {
            double dv = 0.0;
            for (int k = 0; k < K; ++k) {
              dv += pi_w[k] * static_cast<double>(Eta_all[k](bi, oc) + b_out.val(oc, k));
            }
            out_delta(st + bi, oc) = dv;
          }
          if (out_h_penult) {
            for (int c = 0; c < H; ++c) {
              double hv = 0.0;
              const float* h2_col = H2_all.data() + static_cast<size_t>(c) * KB + bi;
              for (int k = 0; k < K; ++k) {
                hv += pi_w[k] * static_cast<double>(h2_col[static_cast<size_t>(k) * B]);
              }
              (*out_h_penult)(st + bi, c) = hv;
            }
          }
        }
      }
    }
  }

  void train_fold(const RowMatXf& X_st_rm, const RowMatXf& X_per_rm,
                  const RowMatXf& C_ctx_rm, const std::vector<double>& y_work,
                  const Eigen::MatrixXd& base_work, const std::vector<int>& tr_rows,
                  const std::vector<int>& va_rows, TaskType task, const TrunkConfig& cfg,
                  int seed, int fold_idx = 0, double y_scale = 1.0,
                  bool parallel_slices = false) {
    int n_tr = static_cast<int>(tr_rows.size());
    int n_va = static_cast<int>(va_rows.size());
    if (n_tr < 8 || n_va < 2) return;

    std::mt19937 rng(static_cast<uint32_t>(seed));
    int eff_batch = std::min(n_tr, std::max(24, cfg.batch_size));
    if (n_tr <= 400) eff_batch = std::min(n_tr, 48);

    std::vector<double> y_va(n_va);
    Eigen::MatrixXd base_va(n_va, out_dim);
    for (int i = 0; i < n_va; ++i) {
      int r = va_rows[i];
      y_va[i] = y_work[r];
      for (int oc = 0; oc < out_dim; ++oc) base_va(i, oc) = base_work(r, oc);
    }

    const bool use_ts = (cfg.use_ts_refinement && task != TaskType::Regression);
    auto eval_val = [&](const Eigen::MatrixXd& eta_va) -> double {
      if (use_ts) {
        return math::compute_ts_refinement(task, n_va, out_dim, eta_va.data(), y_va.data());
      }
      return math::compute_task_loss_from_eta(task, n_va, out_dim, eta_va.data(), y_va.data());
    };
    auto eval_raw_val = [&](const Eigen::MatrixXd& eta_va) -> double {
      return math::compute_task_loss_from_eta(task, n_va, out_dim, eta_va.data(), y_va.data());
    };

    double base_val_loss = eval_val(base_va);
    double best_val_loss = base_val_loss;
    double raw_base_val_loss = eval_raw_val(base_va);
    double best_raw_val_loss = raw_base_val_loss;
    fold_base_val_loss = base_val_loss;
    fold_best_val_loss = base_val_loss;
    epoch_logs.clear();
    Snapshot best_snap, c1_snap;
    best_snap.capture(*this);
    Eigen::MatrixXd best_va_delta = Eigen::MatrixXd::Zero(n_va, out_dim);
    int c1_best_epoch = 0;
    best_epoch = 0;

    // Pre-allocate deterministic slice-parallel workspaces
    constexpr int kTrainSlice = 64;
    const int max_slice = parallel_slices ? std::min(eff_batch, kTrainSlice) : eff_batch;
    const int max_slices = (eff_batch + max_slice - 1) / max_slice;
    std::vector<SliceGrad> slice_grads(max_slices);
    for (int si = 0; si < max_slices; ++si) {
      slice_grads[si].allocate(K, H, d_in, d_ctx, out_dim, n_per, k_freq, d_proj);
    }
    SliceWork serial_sw;
    if (!parallel_slices) {
      serial_sw.allocate(max_slice, K, H, d_in, d_ctx, out_dim, n_per, k_freq);
    }

    Eigen::MatrixXd va_delta(n_va, out_dim), va_eta(n_va, out_dim);
    std::vector<int> perm = tr_rows;

    int global_step = 0;
    int adam_step = 0;
    int steps_per_epoch = std::max(1, (n_tr + eff_batch - 1) / eff_batch);
    int cycle1_epochs = std::max(4, cfg.max_epochs / 2);
    int cycle2_epochs = std::max(1, cfg.max_epochs - cycle1_epochs);
    int c1_steps = cycle1_epochs * steps_per_epoch;
    int c2_steps = cycle2_epochs * steps_per_epoch;
    int warmup_steps = std::max(1, steps_per_epoch);
    double beta1 = 0.9, beta2 = 0.99, eps = 1e-7;
    const char* metric_lbl = math::loss_metric_name(task, use_ts);

    auto eval_damped_va = [&](const Eigen::MatrixXd& delta_mat,
                              double& out_val_loss, double& out_raw_loss,
                              double& out_alpha) {
      const double ep_alphas[5] = {0.05, 0.15, 0.35, 0.65, 1.00};
      if (!use_ts) {
        double best_r = std::numeric_limits<double>::infinity();
        double best_a = 1.0;
        for (double a : ep_alphas) {
          va_eta.noalias() = base_va + a * delta_mat;
          double rvl = eval_raw_val(va_eta);
          if (std::isfinite(rvl) && rvl < best_r) {
            best_r = rvl;
            best_a = a;
          }
        }
        out_raw_loss = best_r;
        out_val_loss = best_r;
        out_alpha = best_a;
      } else {
        double best_v = std::numeric_limits<double>::infinity();
        double best_r = std::numeric_limits<double>::infinity();
        double best_a = 1.0;
        for (double a : ep_alphas) {
          va_eta.noalias() = base_va + a * delta_mat;
          double rvl = eval_raw_val(va_eta);
          double vl = eval_val(va_eta);
          if (std::isfinite(vl) && std::isfinite(rvl) && vl < best_v) {
            best_v = vl;
            best_r = rvl;
            best_a = a;
          }
        }
        out_val_loss = best_v;
        out_raw_loss = best_r;
        out_alpha = best_a;
      }
    };

    auto apply_adamw_step = [&](int ep, int step_idx, int m_step) {
      double lr_mult = 1.0;
      if (ep < cycle1_epochs) {
        if (step_idx <= warmup_steps) {
          double w_prog = static_cast<double>(step_idx) / static_cast<double>(warmup_steps);
          lr_mult = 0.20 + 0.80 * w_prog;
        } else {
          double c_prog = static_cast<double>(step_idx - warmup_steps) /
                          static_cast<double>(std::max(1, c1_steps - warmup_steps));
          lr_mult = 0.03 + 0.97 * 0.5 * (1.0 + std::cos(math::kPi * std::min(1.0, c_prog)));
        }
      } else {
        int c2_warmup = std::max(1, warmup_steps / 2);
        int step_in_c2 = std::max(1, step_idx - c1_steps);
        if (step_in_c2 <= c2_warmup) {
          double w_prog = static_cast<double>(step_in_c2) / static_cast<double>(c2_warmup);
          lr_mult = 0.15 + 0.45 * w_prog;
        } else {
          double c2_prog = static_cast<double>(step_in_c2 - c2_warmup) /
                           static_cast<double>(std::max(1, c2_steps - c2_warmup));
          lr_mult = 0.03 + 0.57 * 0.5 * (1.0 + std::cos(math::kPi * std::min(1.0, c2_prog)));
        }
      }
      double cur_lr = cfg.lr * lr_mult;
      double b1_corr = 1.0 - std::pow(beta1, m_step);
      double b2_corr = 1.0 - std::pow(beta2, step_idx);

      const SliceGrad& g_use = slice_grads[0];
      W1.update(g_use.grad_W1, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, cfg.weight_decay);
      B1.update(g_use.grad_B1, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, 0.0);
      W2.update(g_use.grad_W2, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, cfg.weight_decay);
      B2.update(g_use.grad_B2, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, 0.0);
      R_in.update(g_use.grad_R_in, cur_lr * 0.5, beta1, beta2, eps, b1_corr, b2_corr, cfg.weight_decay * 0.5);
      Gamma_film.update(g_use.grad_Gamma, cur_lr * 0.5, beta1, beta2, eps, b1_corr, b2_corr, cfg.weight_decay);
      Beta_film.update(g_use.grad_Beta, cur_lr * 0.5, beta1, beta2, eps, b1_corr, b2_corr, cfg.weight_decay);
      b_out.update(g_use.grad_b_out, cur_lr * 0.40, beta1, beta2, eps, b1_corr, b2_corr, 0.0);
      W_attn_ctx.update(g_use.grad_W_attn_ctx, cur_lr * 0.5, beta1, beta2, eps, b1_corr, b2_corr, cfg.weight_decay);
      W_attn_h.update(g_use.grad_W_attn_h, cur_lr * 0.5, beta1, beta2, eps, b1_corr, b2_corr, cfg.weight_decay);
      b_attn.update(g_use.grad_b_attn, cur_lr * 0.5, beta1, beta2, eps, b1_corr, b2_corr, 0.0);
      for (int k = 0; k < K; ++k) {
        W_out[k].update(g_use.grad_W_out[k], cur_lr * 0.65, beta1, beta2, eps, b1_corr, b2_corr, cfg.weight_decay * 1.5);
      }
      if (n_per > 0) {
        for (int u = 0; u < n_per; ++u) {
          per_W[u].update(g_use.grad_per_W[u], cur_lr, beta1, beta2, eps, b1_corr, b2_corr, cfg.weight_decay);
        }
        per_bias.update(g_use.grad_per_bias, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, 0.0);
        per_phase.update(g_use.grad_per_ph, cur_lr, beta1, beta2, eps, b1_corr, b2_corr, 0.0);
        per_omega.update(g_use.grad_per_om, cur_lr * 0.5, beta1, beta2, eps, b1_corr, b2_corr, cfg.weight_decay);
      }
    };

    int no_imp_c2 = 0;
    for (int ep = 0; ep < cfg.max_epochs; ++ep) {
      std::shuffle(perm.begin(), perm.end(), rng);
      if (!parallel_slices) {
        for (int st = 0; st < n_tr; st += eff_batch) {
          int B = std::min(eff_batch, n_tr - st);
          const float inv_b = 1.0f / static_cast<float>(B);
          compute_slice_grads(X_st_rm, X_per_rm, C_ctx_rm, y_work, base_work,
                              &perm[st], B, inv_b, task, serial_sw, slice_grads[0]);
          apply_adamw_step(ep, ++global_step, ++adam_step);
        }
      } else {
        const int n_batches = (n_tr + eff_batch - 1) / eff_batch;
        const int base_step = global_step;
        const int base_adam = adam_step;
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
          SliceWork sw_local;
          sw_local.allocate(max_slice, K, H, d_in, d_ctx, out_dim, n_per, k_freq);
          for (int b_idx = 0; b_idx < n_batches; ++b_idx) {
            const int st = b_idx * eff_batch;
            const int B = std::min(eff_batch, n_tr - st);
            const int n_slices = (B + max_slice - 1) / max_slice;
            const float inv_b = 1.0f / static_cast<float>(B);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (int si = 0; si < n_slices; ++si) {
              int s_off = si * max_slice;
              int Bs = std::min(max_slice, B - s_off);
              compute_slice_grads(X_st_rm, X_per_rm, C_ctx_rm, y_work, base_work,
                                  &perm[st + s_off], Bs, inv_b, task, sw_local, slice_grads[si]);
            }
#ifdef _OPENMP
#pragma omp single
#endif
            {
              for (int si = 1; si < n_slices; ++si) slice_grads[0].add_from(slice_grads[si]);
              apply_adamw_step(ep, base_step + b_idx + 1, base_adam + b_idx + 1);
            }
          }
        }
        global_step += n_batches;
        adam_step += n_batches;
      }

      // Strictly held-out damped fold evaluation
      eval_rows(X_st_rm, X_per_rm, C_ctx_rm, va_rows, va_delta, nullptr);
      double val_loss = 0.0, raw_val_loss = 0.0, ep_alpha = 1.0;
      eval_damped_va(va_delta, val_loss, raw_val_loss, ep_alpha);
      bool improved = false;
      double eps_eval = std::max(1e-12, 1e-6 * std::abs(best_val_loss));
      double eps_raw = std::max(1e-12, 1e-6 * std::abs(best_raw_val_loss));
      if (std::isfinite(val_loss) && std::isfinite(raw_val_loss) &&
          (val_loss < best_val_loss - eps_eval) &&
          (raw_val_loss < best_raw_val_loss - eps_raw)) {
        best_val_loss = val_loss;
        best_raw_val_loss = raw_val_loss;
        best_epoch = ep + 1;
        best_snap.capture(*this);
        best_va_delta = va_delta;
        improved = true;
      }

      if (ep >= cycle1_epochs) {
        if (improved) no_imp_c2 = 0;
        else no_imp_c2++;
      }

      if (cfg.verbose >= 3 && (ep == 0 || (ep + 1) % 8 == 0 || ep + 1 == cycle1_epochs || ep + 1 == cfg.max_epochs || improved)) {
        double v_disp = (task == TaskType::Regression) ? (std::sqrt(std::max(0.0, 2.0 * val_loss)) * y_scale) : val_loss;
        double b_disp = (task == TaskType::Regression) ? (std::sqrt(std::max(0.0, 2.0 * best_val_loss)) * y_scale) : best_val_loss;
        char lbuf[256];
        std::snprintf(lbuf, sizeof(lbuf),
                      "      [ResidualMLP Fold %d] Epoch %2d/%d (a=%.2f) | Val %s: %.4f (best: %.4f%s)\n",
                      fold_idx + 1, ep + 1, cfg.max_epochs, ep_alpha, metric_lbl,
                      v_disp, b_disp, improved ? "*" : "");
        epoch_logs.emplace_back(lbuf);
      }

      if (ep < cycle1_epochs - 1 && ep >= 5 && best_epoch == 0 &&
          (!std::isfinite(raw_val_loss) || raw_val_loss > raw_base_val_loss * 1.08)) {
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
          if (!std::isfinite(raw_val_loss) || raw_val_loss > raw_base_val_loss * 1.015) break;
          reset_first_moments();
          adam_step = 0;
        }
        no_imp_c2 = 0;
      } else if (ep >= cycle1_epochs && no_imp_c2 >= std::max(2, cfg.patience)) {
        break;
      }
    }

    // Weight-Space Snapshot Averaging (SWA-2) across Cycle 1 & Cycle 2 best checkpoints
    if (best_epoch > cycle1_epochs && c1_best_epoch > 0) {
      Snapshot c2_snap = best_snap;
      const float swa_lambdas[2] = {0.5f, 0.7f};
      for (float lam_b : swa_lambdas) {
        Snapshot::blend_from(c1_snap, c2_snap, lam_b, *this);
        eval_rows(X_st_rm, X_per_rm, C_ctx_rm, va_rows, va_delta, nullptr);
        double vl = 0.0, rvl = 0.0, lam_a = 1.0;
        eval_damped_va(va_delta, vl, rvl, lam_a);
        double eps_eval = std::max(1e-12, 1e-6 * std::abs(best_val_loss));
        double eps_raw = std::max(1e-12, 1e-6 * std::abs(best_raw_val_loss));
        if (std::isfinite(vl) && std::isfinite(rvl) &&
            (vl < best_val_loss - eps_eval) &&
            (rvl < best_raw_val_loss - eps_raw)) {
          best_val_loss = vl;
          best_raw_val_loss = rvl;
          best_snap.capture(*this);
          best_va_delta = va_delta;
        }
      }
    }

    best_snap.restore(*this);
    fold_best_val_loss = best_val_loss;

    // Optimal held-out damping alpha_f on non-amplifying grid with selection-DOF-aware gate & two-half raw agreement
    if (best_epoch > 0) {
      va_delta = best_va_delta;
      const bool check_halves = (n_va >= 40);
      int n_A = (n_va + 1) / 2;
      int n_B = n_va / 2;
      std::vector<double> y_va_A, y_va_B;
      Eigen::MatrixXd eta_A, eta_B;
      double raw_base_A = 0.0, raw_base_B = 0.0;
      auto eval_raw_sub = [&](const Eigen::MatrixXd& e_sub, const std::vector<double>& y_sub) -> double {
        int ns = static_cast<int>(y_sub.size());
        return math::compute_task_loss_from_eta(task, ns, out_dim, e_sub.data(), y_sub.data());
      };
      if (check_halves) {
        y_va_A.resize(n_A); y_va_B.resize(n_B);
        eta_A.resize(n_A, out_dim); eta_B.resize(n_B, out_dim);
        int ia = 0, ib = 0;
        for (int i = 0; i < n_va; ++i) {
          if ((i & 1) == 0) {
            y_va_A[ia] = y_va[i];
            for (int oc = 0; oc < out_dim; ++oc) eta_A(ia, oc) = base_va(i, oc);
            ia++;
          } else {
            y_va_B[ib] = y_va[i];
            for (int oc = 0; oc < out_dim; ++oc) eta_B(ib, oc) = base_va(i, oc);
            ib++;
          }
        }
        raw_base_A = eval_raw_sub(eta_A, y_va_A);
        raw_base_B = eval_raw_sub(eta_B, y_va_B);
      }

      const double alpha_grid[11] = {0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 0.90, 1.00};
      const double rel_thresh = std::max(0.85 / static_cast<double>(std::max(10, n_va)),
                                         0.0008 / std::sqrt(std::max(1.0, static_cast<double>(n_va) / 250.0)));
      double min_rel_imp = std::max(1e-12, rel_thresh * std::abs(raw_base_val_loss));
      double min_eval_imp = std::max(1e-12, rel_thresh * std::abs(base_val_loss));
      double best_damped_loss = base_val_loss;
      double best_raw_damped_loss = raw_base_val_loss;
      double chosen_alpha = 0.0;
      for (double a : alpha_grid) {
        va_eta.noalias() = base_va + a * va_delta;
        double dl = eval_val(va_eta);
        double raw_dl = eval_raw_val(va_eta);
        double step_eval_eps = std::max(1e-12, 1e-5 * std::abs(best_damped_loss));
        double step_raw_eps = std::max(1e-12, 1e-5 * std::abs(best_raw_damped_loss));
        if (std::isfinite(dl) && std::isfinite(raw_dl) &&
            (dl < best_damped_loss - step_eval_eps) && (dl < base_val_loss - min_eval_imp) &&
            (raw_dl < best_raw_damped_loss - step_raw_eps) && (raw_dl < raw_base_val_loss - min_rel_imp)) {
          bool ok_halves = true;
          if (check_halves) {
            int ia = 0, ib = 0;
            for (int i = 0; i < n_va; ++i) {
              if ((i & 1) == 0) {
                for (int oc = 0; oc < out_dim; ++oc) eta_A(ia, oc) = va_eta(i, oc);
                ia++;
              } else {
                for (int oc = 0; oc < out_dim; ++oc) eta_B(ib, oc) = va_eta(i, oc);
                ib++;
              }
            }
            double raw_dl_A = eval_raw_sub(eta_A, y_va_A);
            double raw_dl_B = eval_raw_sub(eta_B, y_va_B);
            ok_halves = std::isfinite(raw_dl_A) && std::isfinite(raw_dl_B) &&
                        (raw_dl_A < raw_base_A) &&
                        (raw_dl_B < raw_base_B);
          }
          if (ok_halves) {
            best_damped_loss = dl;
            best_raw_damped_loss = raw_dl;
            chosen_alpha = a;
          }
        }
      }
      if (chosen_alpha > 0.0) {
        chosen_alpha *= 0.85;
        best_alpha = chosen_alpha;
        fold_best_val_loss = eval_val(base_va + chosen_alpha * va_delta);
        active = true;
        float af = static_cast<float>(chosen_alpha);
        for (int k = 0; k < K; ++k) {
          W_out[k].val *= af;
        }
        b_out.val *= af;
      } else {
        best_alpha = 0.0;
        fold_best_val_loss = base_val_loss;
        active = false;
        best_epoch = 0;
        for (int k = 0; k < K; ++k) {
          W_out[k].val.setZero();
        }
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
  int n_miss_cols = 0;
  int n_te_cols = 0;
  int out_dim = 1;
  int k_folds = 5;
  int K = 4;
  int H = 48;
  int d_ctx = 1;
  int d_static = 1;
  int d_per_out = 0;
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
  Eigen::VectorXd ple_mean;
  Eigen::VectorXd ple_inv_std;

  std::vector<int> per_cols;
  int k_freq = 8;
  int d_proj = 2;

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

  Eigen::MatrixXf build_static_inputs(const EncodedGrid& grid,
                                      bool apply_std = true, bool use_train_oof = false) const {
    int N = grid.n_rows;
    Eigen::MatrixXf X_st(N, d_static);
    if (N <= 0) return X_st;

    const int n_knots = static_cast<int>(knots.size());
    const int n_ple = static_cast<int>(ple_cols.size());
    const int miss_off = n_cols;
    const int te_off = miss_off + n_miss_cols;
    const int knot_off = te_off + n_te_cols;
    const int ple_off = knot_off + 2 * n_knots;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_cols >= 4 && N >= 256)
#endif
    for (int j = 0; j < n_cols; ++j) {
      float g = static_cast<float>(eb_gate(j));
      const float* zc = grid.z_soft.col(j).data();
      float* dst = X_st.col(j).data();
      for (int i = 0; i < N; ++i) dst[i] = zc[i] * g;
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

    // Per-feature Quantile Piecewise-Linear Encoding (Q-PLE) from DualFeatureGrid
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_ple >= 2 && N >= 256)
#endif
    for (int p = 0; p < n_ple; ++p) {
      int j = ple_cols[p];
      int nb = std::max(1, ple_col_nbins[p]);
      float inv_nb = 1.0f / static_cast<float>(nb);
      float g_scale = 0.75f * std::sqrt(static_cast<float>(eb_gate(j)));
      const uint8_t* bcol = grid.bin_col(j);
      const float* fcol = grid.fracs.col(j).data();

      for (int m = 0; m < ple_bins; ++m) {
        int p_flat = p * ple_bins + m;
        int col_idx = ple_off + p_flat;
        float* dst = X_st.col(col_idx).data();
        float mf = static_cast<float>(m);
        for (int i = 0; i < N; ++i) {
          uint8_t b = bcol[i];
          if (b == kMissingBin) {
            dst[i] = 0.0f;
          } else {
            float u = std::clamp((static_cast<float>(b) + fcol[i]) * inv_nb, 0.0f, 1.0f);
            float s = u * static_cast<float>(ple_bins);
            dst[i] = std::clamp(s - mf, 0.0f, 1.0f);
          }
        }
        if (apply_std && ple_mean.size() > p_flat) {
          float mp = static_cast<float>(ple_mean(p_flat));
          float sp = static_cast<float>(ple_inv_std(p_flat));
          float mult = sp * g_scale;
          for (int i = 0; i < N; ++i) {
            dst[i] = (dst[i] - mp) * mult;
          }
        }
      }
    }

    int c = ple_off + n_ple * ple_bins;
    while (c < d_static) {
      X_st.col(c++).setZero();
    }
    return X_st;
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

  TrunkFitResult fit(const DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                     const SpectralAnchor& anchor, const double* y_raw,
                     const Eigen::MatrixXd& base_oob_eta,
                     const Eigen::MatrixXd& u_oob,
                     const Eigen::MatrixXd& tree_delta_oob,
                     const Eigen::VectorXd& tree_std,
                     TaskType task_type, int num_classes,
                     const TrunkConfig& cfg, int seed = 42) {
    task = task_type;
    n_cols = grid.n_cols;
    n_miss_cols = grid.n_miss_cols;
    out_dim = (task == TaskType::Multiclass) ? std::max(2, num_classes) : 1;
    int N = grid.n_rows;
    active_model = false;
    fold_trunks.clear();
    if (N < 10 || n_cols <= 0) {
      q_nn = 0;
      fold_P_nn.clear();
      fold_h_mean.clear();
      psi_nn_mean = Eigen::VectorXd::Zero(0);
      psi_nn_inv_std = Eigen::VectorXd::Ones(0);
      TrunkFitResult res;
      res.train_oob_eta = base_oob_eta;
      res.train_psi_nn = Eigen::MatrixXd(std::max(0, N), 0);
      res.active_folds = 0;
      res.avg_best_epoch = 0;
      res.best_oob_loss = 0.0;
      res.improved = false;
      return res;
    }

    k_folds = std::clamp(cfg.k_folds, 2, std::max(2, std::min(5, N / 8)));
    K = std::clamp(cfg.k_pathways, 2, 4);
    H = std::max(8, cfg.hidden_dim);

    eb_gate = anchor.eb_gate;
    disc_te = anchor.disc_te;
    n_te_cols = disc_te.n_te_cols;
    int knot_cap = std::max(0, std::min(cfg.max_tree_knots, std::max(4, N / 30)));
    knots = feature_grid.top_knots(knot_cap);

    std::vector<int> order(n_cols);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      if (anchor.feat_scores[a] != anchor.feat_scores[b]) return anchor.feat_scores[a] > anchor.feat_scores[b];
      return a < b;
    });

    ple_cols.clear();
    ple_col_nbins.clear();
    ple_bins = (N >= 1000) ? std::max(4, cfg.ple_bins)
                           : std::min(cfg.ple_bins, std::max(4, N / 60));
    int max_ple = std::max(0, (N >= 1000) ? std::min(n_cols, cfg.max_ple_cols)
                                          : std::min({n_cols, cfg.max_ple_cols, std::max(2, N / 40)}));
    for (int u = 0; u < n_cols && static_cast<int>(ple_cols.size()) < max_ple; ++u) {
      int j = order[u];
      if (j < static_cast<int>(feature_grid.cols.size()) &&
          !feature_grid.cols[j].is_constant &&
          feature_grid.cols[j].n_bins > 2) {
        ple_cols.push_back(j);
        ple_col_nbins.push_back(feature_grid.cols[j].n_bins);
      }
    }

    int n_per = std::max(0, std::min({n_cols, std::max(0, cfg.max_periodic_cols), std::max(2, N / 25)}));
    per_cols.assign(order.begin(), order.begin() + n_per);
    k_freq = std::max(1, cfg.periodic_k_freq);
    d_proj = std::max(1, cfg.periodic_d_proj);
    d_per_out = n_per * d_proj;

    std::vector<double> y_work(N, 0.0);
    Eigen::MatrixXd base_work = base_oob_eta;
    if (task == TaskType::Regression) {
      double s = 0.0;
      for (int i = 0; i < N; ++i) s += y_raw[i];
      y_mean = (N > 0) ? (s / static_cast<double>(N)) : 0.0;
      double ss = 0.0;
      for (int i = 0; i < N; ++i) { double d = y_raw[i] - y_mean; ss += d * d; }
      y_std = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
      if (!std::isfinite(y_std) || y_std < 1e-8) y_std = 1.0;
      for (int i = 0; i < N; ++i) {
        y_work[i] = (y_raw[i] - y_mean) / y_std;
        base_work(i, 0) = (base_oob_eta(i, 0) - y_mean) / y_std;
      }
    } else {
      y_mean = 0.0;
      y_std = 1.0;
      for (int i = 0; i < N; ++i) y_work[i] = y_raw[i];
    }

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

    int n_knot_cols = 2 * static_cast<int>(knots.size());
    int n_ple_total = static_cast<int>(ple_cols.size()) * ple_bins;
    d_static = std::max(1, n_cols + n_miss_cols + n_te_cols + n_knot_cols + n_ple_total);
    d_in = std::max(1, d_static + d_per_out);

    Eigen::MatrixXf X_st_raw = build_static_inputs(grid, false, true);
    knot_mean = Eigen::VectorXd::Zero(n_knot_cols);
    knot_inv_std = Eigen::VectorXd::Ones(n_knot_cols);
    int knot_offset = n_cols + n_miss_cols + n_te_cols;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_knot_cols >= 4 && N >= 256)
#endif
    for (int k = 0; k < n_knot_cols; ++k) {
      double m = X_st_raw.col(knot_offset + k).cast<double>().mean();
      double ss = (X_st_raw.col(knot_offset + k).cast<double>().array() - m).square().sum();
      double sd = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
      knot_mean(k) = m;
      knot_inv_std(k) = (sd > 1e-6 && std::isfinite(sd)) ? (1.0 / sd) : 1.0;
      float mf = static_cast<float>(m);
      float inv_sf = static_cast<float>(knot_inv_std(k));
      for (int i = 0; i < N; ++i) {
        X_st_raw(i, knot_offset + k) = (X_st_raw(i, knot_offset + k) - mf) * inv_sf;
      }
    }

    ple_mean = Eigen::VectorXd::Zero(n_ple_total);
    ple_inv_std = Eigen::VectorXd::Ones(n_ple_total);
    int ple_offset = knot_offset + n_knot_cols;
    const int n_ple = static_cast<int>(ple_cols.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_ple >= 2 && N >= 256)
#endif
    for (int p = 0; p < n_ple; ++p) {
      int j = ple_cols[p];
      float g_scale = 0.75f * std::sqrt(static_cast<float>(eb_gate(j)));
      for (int m = 0; m < ple_bins; ++m) {
        int p_flat = p * ple_bins + m;
        int col_idx = ple_offset + p_flat;
        double mu = X_st_raw.col(col_idx).cast<double>().mean();
        double ss = (X_st_raw.col(col_idx).cast<double>().array() - mu).square().sum();
        double sd = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
        ple_mean(p_flat) = mu;
        ple_inv_std(p_flat) = (sd > 1e-6 && std::isfinite(sd)) ? (1.0 / sd) : 1.0;
        float mult = static_cast<float>(ple_inv_std(p_flat)) * g_scale;
        float muf = static_cast<float>(mu);
        for (int i = 0; i < N; ++i) {
          X_st_raw(i, col_idx) = (X_st_raw(i, col_idx) - muf) * mult;
        }
      }
    }

    Eigen::MatrixXf X_per(N, std::max(1, n_per));
    if (n_per == 0) {
      X_per.setZero();
    } else {
      for (int u = 0; u < n_per; ++u) {
        const float* zc = grid.z_soft.col(per_cols[u]).data();
        std::memcpy(X_per.col(u).data(), zc, static_cast<size_t>(N) * sizeof(float));
      }
    }

    RowMatXf X_st_rm = transpose_to_rowmajor(X_st_raw);
    X_st_raw.resize(0, 0);
    RowMatXf C_ctx_rm = transpose_to_rowmajor(C_ctx);
    C_ctx.resize(0, 0);
    RowMatXf X_per_rm = (n_per > 0) ? transpose_to_rowmajor(X_per) : RowMatXf(N, 0);
    X_per.resize(0, 0);

    std::vector<int> fold_of_row(N);
    for (int i = 0; i < N; ++i) fold_of_row[i] = i % k_folds;
    {
      std::mt19937 frng(static_cast<uint32_t>(seed + 503));
      std::shuffle(fold_of_row.begin(), fold_of_row.end(), frng);
    }
    std::vector<std::vector<int>> tr_rows(k_folds), va_rows(k_folds);
    for (int i = 0; i < N; ++i) {
      int rf = fold_of_row[i];
      va_rows[rf].push_back(i);
      for (int f = 0; f < k_folds; ++f) {
        if (f != rf) tr_rows[f].push_back(i);
      }
    }

    fold_trunks.resize(k_folds);
    for (int f = 0; f < k_folds; ++f) {
      std::mt19937 rng_f(static_cast<uint32_t>(seed + 907 + f * 131));
      fold_trunks[f].init_weights(K, H, d_static, d_in, d_ctx, out_dim, n_per, k_freq, d_proj, rng_f);
    }

    const bool parallel_within_fold = (N >= 40000);
    if (parallel_within_fold) {
      int n_act_so_far = 0;
      for (int f = 0; f < k_folds; ++f) {
        fold_trunks[f].train_fold(X_st_rm, X_per_rm, C_ctx_rm, y_work, base_work,
                                  tr_rows[f], va_rows[f], task, cfg,
                                  seed + 1777 + f * 313, f, y_std, true);
        if (fold_trunks[f].active) n_act_so_far++;
        int max_possible = n_act_so_far + (k_folds - 1 - f);
        if (max_possible * 2 < k_folds) {
          break;
        }
      }
    } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (k_folds >= 2 && N >= 200)
#endif
      for (int f = 0; f < k_folds; ++f) {
        fold_trunks[f].train_fold(X_st_rm, X_per_rm, C_ctx_rm, y_work, base_work,
                                  tr_rows[f], va_rows[f], task, cfg,
                                  seed + 1777 + f * 313, f, y_std, false);
      }
    }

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
    std::vector<Eigen::MatrixXd> fh_va(k_folds);
    if (n_active * 2 >= k_folds) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!parallel_within_fold && k_folds >= 2 && N >= 200)
#endif
      for (int f = 0; f < k_folds; ++f) {
        if (!fold_trunks[f].active) continue;
        int nv = static_cast<int>(va_rows[f].size());
        if (nv > 0) {
          Eigen::MatrixXd fd(nv, out_dim);
          fh_va[f].resize(nv, H);
          fold_trunks[f].eval_rows(X_st_rm, X_per_rm, C_ctx_rm, va_rows[f], fd, &fh_va[f]);
          for (int vi = 0; vi < nv; ++vi) {
            int r = va_rows[f][vi];
            for (int oc = 0; oc < out_dim; ++oc) {
              final_delta_oob(r, oc) = fd(vi, oc);
            }
          }
        }
      }
    }

    const bool use_ts = (cfg.use_ts_refinement && task != TaskType::Regression);
    Eigen::MatrixXd oob_eta_work = base_work + final_delta_oob;
    double base_raw_oob = math::compute_task_loss_from_eta(task, N, out_dim, base_work.data(), y_work.data());
    double new_raw_oob = (n_active * 2 >= k_folds)
                             ? math::compute_task_loss_from_eta(task, N, out_dim, oob_eta_work.data(), y_work.data())
                             : base_raw_oob;
    double base_eval_oob = use_ts ? math::compute_ts_refinement(task, N, out_dim, base_work.data(), y_work.data())
                                  : base_raw_oob;
    double final_oob_loss = (n_active * 2 >= k_folds)
                                ? (use_ts ? math::compute_ts_refinement(task, N, out_dim, oob_eta_work.data(), y_work.data())
                                          : new_raw_oob)
                                : base_eval_oob;
    const double rel_glob = std::max(0.50 / static_cast<double>(std::max(20, N)),
                                     0.0006 / std::sqrt(std::max(1.0, static_cast<double>(N) / 500.0)));
    double global_raw_margin = std::max(1e-12, rel_glob * std::abs(base_raw_oob));
    double global_eval_margin = std::max(1e-12, rel_glob * std::abs(base_eval_oob));
    bool global_ok = (n_active * 2 >= k_folds) && std::isfinite(new_raw_oob) && std::isfinite(final_oob_loss) &&
                     (new_raw_oob < base_raw_oob - global_raw_margin) &&
                     (final_oob_loss < base_eval_oob - global_eval_margin);
    if (global_ok && N >= 60) {
      int n_oob_A = (N + 1) / 2;
      int n_oob_B = N / 2;
      std::vector<double> y_oob_A(n_oob_A), y_oob_B(n_oob_B);
      Eigen::MatrixXd base_oob_A(n_oob_A, out_dim), base_oob_B(n_oob_B, out_dim);
      Eigen::MatrixXd eta_oob_A(n_oob_A, out_dim), eta_oob_B(n_oob_B, out_dim);
      int ia = 0, ib = 0;
      for (int i = 0; i < N; ++i) {
        if ((i & 1) == 0) {
          y_oob_A[ia] = y_work[i];
          for (int oc = 0; oc < out_dim; ++oc) {
            base_oob_A(ia, oc) = base_work(i, oc);
            eta_oob_A(ia, oc) = oob_eta_work(i, oc);
          }
          ia++;
        } else {
          y_oob_B[ib] = y_work[i];
          for (int oc = 0; oc < out_dim; ++oc) {
            base_oob_B(ib, oc) = base_work(i, oc);
            eta_oob_B(ib, oc) = oob_eta_work(i, oc);
          }
          ib++;
        }
      }
      double raw_base_A = math::compute_task_loss_from_eta(task, n_oob_A, out_dim, base_oob_A.data(), y_oob_A.data());
      double raw_base_B = math::compute_task_loss_from_eta(task, n_oob_B, out_dim, base_oob_B.data(), y_oob_B.data());
      double raw_oob_A = math::compute_task_loss_from_eta(task, n_oob_A, out_dim, eta_oob_A.data(), y_oob_A.data());
      double raw_oob_B = math::compute_task_loss_from_eta(task, n_oob_B, out_dim, eta_oob_B.data(), y_oob_B.data());
      global_ok = std::isfinite(raw_oob_A) && std::isfinite(raw_oob_B) &&
                  (raw_oob_A < raw_base_A) && (raw_oob_B < raw_base_B);
    }
    if (!global_ok) {
      n_active = 0;
      final_delta_oob.setZero();
      oob_eta_work = base_work;
      final_oob_loss = base_eval_oob;
      for (int f = 0; f < k_folds; ++f) {
        fold_trunks[f].active = false;
        fold_trunks[f].best_alpha = 0.0;
        fold_trunks[f].best_epoch = 0;
      }
    }

    int sum_ep = 0;
    auto to_raw_metric = [&](double l) -> double {
      return (task == TaskType::Regression) ? (std::sqrt(std::max(0.0, 2.0 * l)) * y_std) : l;
    };
    const char* metric_lbl = math::loss_metric_name(task, use_ts);
    for (int f = 0; f < k_folds; ++f) {
      if (fold_trunks[f].active) {
        sum_ep += fold_trunks[f].best_epoch;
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
                       "      [ResidualMLP Fold %d/%d] best_ep=%2d | alpha=%.2f | Val %s=%.4f -> %.4f (%s)\n",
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

    if (task == TaskType::Regression) {
      res.train_oob_eta.resize(N, 1);
      for (int i = 0; i < N; ++i) {
        res.train_oob_eta(i, 0) = oob_eta_work(i, 0) * y_std + y_mean;
      }
    } else {
      res.train_oob_eta = oob_eta_work;
    }

    if (active_model) {
      res.train_psi_nn = fit_and_project_neural_latent(X_st_rm, X_per_rm, C_ctx_rm, va_rows, fh_va, parallel_within_fold);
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

  void predict_delta(const EncodedGrid& grid,
                     const Eigen::MatrixXd& u_pool,
                     const Eigen::MatrixXd& tree_delta_eta,
                     const Eigen::VectorXd& tree_std,
                     Eigen::MatrixXd& delta_eta_out,
                     Eigen::MatrixXd* psi_nn_out = nullptr) const {
    int N = grid.n_rows;
    delta_eta_out = Eigen::MatrixXd::Zero(N, out_dim);
    if (psi_nn_out) *psi_nn_out = Eigen::MatrixXd::Zero(N, q_nn);
    if (N <= 0 || !active_model || fold_trunks.empty()) return;

    int n_act = 0;
    for (int f = 0; f < k_folds; ++f) {
      if (fold_trunks[f].active) n_act++;
    }
    if (n_act <= 0) return;

    Eigen::MatrixXf C_ctx = build_context(u_pool, tree_delta_eta, tree_std, true);
    RowMatXf C_ctx_rm = transpose_to_rowmajor(C_ctx);
    C_ctx.resize(0, 0);
    Eigen::MatrixXf X_st = build_static_inputs(grid, true, false);
    RowMatXf X_st_rm = transpose_to_rowmajor(X_st);
    X_st.resize(0, 0);
    int n_per = static_cast<int>(per_cols.size());
    RowMatXf X_per_rm(N, n_per);
    if (n_per > 0) {
      Eigen::MatrixXf X_per(N, n_per);
      for (int u = 0; u < n_per; ++u) {
        const float* zc = grid.z_soft.col(per_cols[u]).data();
        std::memcpy(X_per.col(u).data(), zc, static_cast<size_t>(N) * sizeof(float));
      }
      X_per_rm = transpose_to_rowmajor(X_per);
    }

    std::vector<int> empty_rows;
    std::vector<Eigen::MatrixXd> fd_folds(k_folds);
    std::vector<Eigen::MatrixXd> fh_folds(k_folds);
    bool need_h = (psi_nn_out != nullptr) &&
                  (static_cast<int>(fold_P_nn.size()) == k_folds) &&
                  (static_cast<int>(fold_h_mean.size()) == k_folds);
    for (int f = 0; f < k_folds; ++f) {
      if (fold_trunks[f].active) {
        fd_folds[f] = Eigen::MatrixXd::Zero(N, out_dim);
        if (need_h) fh_folds[f] = Eigen::MatrixXd::Zero(N, H);
      }
    }

    const bool parallel_within_fold = (N >= 40000);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (!parallel_within_fold && k_folds >= 2 && N >= 200)
#endif
    for (int f = 0; f < k_folds; ++f) {
      if (fold_trunks[f].active) {
        fold_trunks[f].eval_rows(X_st_rm, X_per_rm, C_ctx_rm, empty_rows, fd_folds[f], need_h ? &fh_folds[f] : nullptr);
      }
    }

    const double inv_act = 1.0 / static_cast<double>(n_act);
    Eigen::MatrixXd Z_sum;
    if (need_h) Z_sum = Eigen::MatrixXd::Zero(N, q_nn);
    for (int f = 0; f < k_folds; ++f) {
      if (!fold_trunks[f].active) continue;
      delta_eta_out.noalias() += inv_act * fd_folds[f];
      if (need_h && fold_P_nn[f].rows() == H && fold_P_nn[f].cols() == q_nn && fold_h_mean[f].size() == H) {
        Eigen::MatrixXd Hc_f = fh_folds[f].rowwise() - fold_h_mean[f].transpose();
        Eigen::MatrixXd Z_f(N, q_nn);
        math::gemm_f64_raw(false, false, N, q_nn, H, Hc_f.data(), N, fold_P_nn[f].data(), H, Z_f.data(), N, 1.0, 0.0);
        Z_sum.noalias() += inv_act * Z_f;
      }
    }

    if (task == TaskType::Regression) {
      delta_eta_out *= y_std;
    }
    if (need_h) {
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
                                                const RowMatXf& X_per_rm,
                                                const RowMatXf& C_ctx_rm,
                                                const std::vector<std::vector<int>>& va_rows,
                                                const std::vector<Eigen::MatrixXd>& fh_va,
                                                bool parallel_within_fold) {
    (void)parallel_within_fold;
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
      if (fold_trunks[f].active) {
        f0 = f;
        break;
      }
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
      fold_trunks[f].eval_rows(X_st_rm, X_per_rm, C_ctx_rm, align_rows, fd_align[f], &fh_align[f]);
    }

    std::vector<Eigen::MatrixXd> Hc_align(k_folds);
    for (int f = 0; f < k_folds; ++f) {
      if (!fold_trunks[f].active) continue;
      fold_h_mean[f] = fh_align[f].colwise().mean();
      Hc_align[f] = fh_align[f].rowwise() - fold_h_mean[f].transpose();
    }

    // Reference fold f0 PCA + orthogonalized delta_oob direction
    const double inv_ns1 = 1.0 / static_cast<double>(std::max(1, N_s - 1));
    Eigen::MatrixXd Cov = Eigen::MatrixXd::Zero(H, H);
    math::gemm_f64_raw(true, false, H, H, N_s, Hc_align[f0].data(), N_s, Hc_align[f0].data(), N_s, Cov.data(), H, inv_ns1, 0.0);

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Cov);
    int n_eig = std::min(3, H);
    if (es.info() == Eigen::Success) {
      for (int k = 0; k < n_eig; ++k) {
        fold_P_nn[f0].col(k) = es.eigenvectors().col(H - 1 - k);
      }
    } else {
      for (int k = 0; k < n_eig; ++k) fold_P_nn[f0](k % H, k) = 1.0;
    }

    Eigen::MatrixXd A_r = Cov + 0.1 * Eigen::MatrixXd::Identity(H, H);
    Eigen::VectorXd d0 = fd_align[f0].col(0);
    d0.array() -= d0.mean();
    Eigen::VectorXd rhs(H);
    math::gemv_f64_raw(true, N_s, H, Hc_align[f0].data(), N_s, d0.data(), rhs.data(), inv_ns1, 0.0);
    Eigen::LDLT<Eigen::MatrixXd> ldlt(A_r);
    if (ldlt.info() == Eigen::Success) {
      Eigen::VectorXd w_dir = ldlt.solve(rhs);
      for (int prev = 0; prev < n_eig; ++prev) {
        w_dir -= w_dir.dot(fold_P_nn[f0].col(prev)) * fold_P_nn[f0].col(prev);
      }
      double nrm = w_dir.norm();
      if (nrm > 1e-8) fold_P_nn[f0].col(3) = w_dir / nrm;
      else if (H > 3 && es.info() == Eigen::Success) fold_P_nn[f0].col(3) = es.eigenvectors().col(std::max(0, H - 4));
    }

    Eigen::MatrixXd Z_ref(N_s, q_nn);
    math::gemm_f64_raw(false, false, N_s, q_nn, H, Hc_align[f0].data(), N_s, fold_P_nn[f0].data(), H, Z_ref.data(), N_s, 1.0, 0.0);

    // Ridge-align every other active fold f != f0 onto Z_ref
    const double inv_ns = 1.0 / static_cast<double>(std::max(1, N_s));
    for (int f = 0; f < k_folds; ++f) {
      if (!fold_trunks[f].active || f == f0) continue;
      Eigen::MatrixXd Cov_f = Eigen::MatrixXd::Zero(H, H);
      math::gemm_f64_raw(true, false, H, H, N_s, Hc_align[f].data(), N_s, Hc_align[f].data(), N_s, Cov_f.data(), H, inv_ns, 0.0);
      Cov_f += 1e-2 * Eigen::MatrixXd::Identity(H, H);
      Eigen::MatrixXd C_fz(H, q_nn);
      math::gemm_f64_raw(true, false, H, q_nn, N_s, Hc_align[f].data(), N_s, Z_ref.data(), N_s, C_fz.data(), H, inv_ns, 0.0);
      Eigen::LDLT<Eigen::MatrixXd> ldlt_f(Cov_f);
      if (ldlt_f.info() == Eigen::Success) {
        fold_P_nn[f] = ldlt_f.solve(C_fz);
      }
    }

    // Project strictly OOB held-out hidden activations per active fold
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

    // Standardize across active OOB rows only (leaving inactive fold rows at 0.0)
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
    return Z_oob;
  }
};

} // namespace tabweave

#endif // TABWEAVE_MODULATED_TRUNK_HPP

#ifndef TABWEAVE_WEAVE_ICL_HPP
#define TABWEAVE_WEAVE_ICL_HPP

#include "manifold_graph.hpp"
#include "math_primitives.hpp"
#include "quantized_grid.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace tabweave {

// CLARIS-inspired parameter-free SWS Auto-K and inverse-prevalence MCA categorical embedding.
namespace claris {

// Parameter-free SWS(K) = max(0, Sil(K)) * max(0, norm_LOO_margin(K)) respecting min_cluster_frac.
#ifndef TABWEAVE_CLARIS_SWS_DEFINED
#define TABWEAVE_CLARIS_SWS_DEFINED
inline int select_k_sws_auto(const Eigen::MatrixXf& X_sub,
                             const std::vector<std::vector<int32_t>>& cand_labels,
                             const std::vector<int>& cand_ks) {
  const int N = static_cast<int>(X_sub.rows());
  if (N < 16 || cand_labels.empty() || cand_labels.size() != cand_ks.size()) return 2;
  const int min_c = std::max(3, static_cast<int>(std::ceil(N * std::max(0.01, std::min(0.05, 30.0 / N)))));
  const int D = static_cast<int>(X_sub.cols());
  double best_sws = -1.0;
  int best_k = cand_ks[0];

  for (size_t ci = 0; ci < cand_labels.size(); ++ci) {
    const auto& lab = cand_labels[ci];
    const int K = cand_ks[ci];
    if (K < 2 || static_cast<int>(lab.size()) != N) continue;
    std::vector<int> cnt(K, 0);
    for (int i = 0; i < N; ++i) {
      if (lab[i] >= 0 && lab[i] < K) ++cnt[lab[i]];
    }
    bool size_ok = true;
    for (int k = 0; k < K; ++k) {
      if (cnt[k] < min_c) { size_ok = false; break; }
    }
    if (!size_ok) continue;

    Eigen::MatrixXf cen = Eigen::MatrixXf::Zero(K, D);
    for (int i = 0; i < N; ++i) {
      cen.row(lab[i]) += X_sub.row(i);
    }
    for (int k = 0; k < K; ++k) cen.row(k) /= static_cast<float>(cnt[k]);

    double sil_sum = 0.0, marg_sum = 0.0;
    for (int i = 0; i < N; ++i) {
      const int lk = lab[i];
      float a_d = (X_sub.row(i) - cen.row(lk)).norm();
      float b_d = std::numeric_limits<float>::max();
      for (int k = 0; k < K; ++k) {
        if (k == lk) continue;
        float dk = (X_sub.row(i) - cen.row(k)).norm();
        if (dk < b_d) b_d = dk;
      }
      float denom = std::max(a_d, b_d);
      if (denom > 1e-6f) {
        double sil_i = static_cast<double>(b_d - a_d) / static_cast<double>(denom);
        sil_sum += sil_i;
        marg_sum += std::max(0.0, sil_i);
      }
    }
    double sil_bar = std::max(0.0, sil_sum / N);
    double marg_bar = std::max(0.0, marg_sum / N);
    double sws = sil_bar * marg_bar;
    if (sws > best_sws) {
      best_sws = sws;
      best_k = K;
    }
  }
  return best_k;
}
#endif // TABWEAVE_CLARIS_SWS_DEFINED

// Inductive, sign-deterministic inverse-prevalence categorical MCA projection:
// weight = 1 / sqrt(p_c + 0.01). Fit on train_grid and transform val/test identically.
struct InductiveMCA {
  bool active = false;
  int out_dim = 0;
  int tot_bins = 0;
  std::vector<int> cat_cols;
  std::vector<int> col_nbins;
  std::vector<int> col_offsets;
  std::vector<float> bin_weight;
  std::vector<float> bin_mean;
  Eigen::MatrixXf proj; // tot_bins x out_dim

  void reset() {
    active = false;
    out_dim = 0;
    tot_bins = 0;
    cat_cols.clear();
    col_nbins.clear();
    col_offsets.clear();
    bin_weight.clear();
    bin_mean.clear();
    proj.resize(0, 0);
  }

  Eigen::MatrixXf fit_transform(const DualFeatureGrid& grid_spec,
                                const EncodedGrid& train_grid,
                                int max_dim = 6,
                                float scale = 0.55f) {
    reset();
    const int N = train_grid.n_rows;
    if (N < 16 || max_dim <= 0) return Eigen::MatrixXf(std::max(0, N), 0);

    std::vector<int> cand_cols;
    for (int j = 0; j < grid_spec.n_cols && j < static_cast<int>(grid_spec.cols.size()); ++j) {
      const auto& cs = grid_spec.cols[j];
      if (cs.is_categorical && cs.n_bins >= 2 && cs.n_bins <= 64) {
        cand_cols.push_back(j);
      }
    }
    if (static_cast<int>(cand_cols.size()) < 2) return Eigen::MatrixXf(N, 0);

    constexpr int kColCap = 128;
    int off = 0;
    for (int j : cand_cols) {
      if (off >= kColCap) break;
      int nb = std::min(grid_spec.cols[j].n_bins, kColCap - off);
      if (nb <= 0) continue;
      cat_cols.push_back(j);
      col_nbins.push_back(nb);
      col_offsets.push_back(off);
      off += nb;
    }
    if (static_cast<int>(cat_cols.size()) < 2 || off < 2) {
      reset();
      return Eigen::MatrixXf(N, 0);
    }

    tot_bins = off;
    bin_weight.assign(tot_bins, 0.0f);
    bin_mean.assign(tot_bins, 0.0f);
    Eigen::MatrixXf Z = Eigen::MatrixXf::Zero(N, tot_bins);
    bool any_active_bin = false;
    for (size_t c = 0; c < cat_cols.size(); ++c) {
      const int j = cat_cols[c];
      const int nb = col_nbins[c];
      const int co = col_offsets[c];
      const uint8_t* bcol = train_grid.bin_col(j);
      std::vector<double> cnt(nb, 0.0);
      for (int i = 0; i < N; ++i) {
        if (bcol[i] != kMissingBin && static_cast<int>(bcol[i]) < nb) cnt[bcol[i]] += 1.0;
      }
      for (int b = 0; b < nb; ++b) {
        double p = cnt[b] / static_cast<double>(N);
        if (p <= 1e-6 || p >= 1.0 - 1e-6) continue;
        float w = static_cast<float>(1.0 / std::sqrt(p + 0.01));
        float mu = static_cast<float>(p) * w;
        bin_weight[co + b] = w;
        bin_mean[co + b] = mu;
        any_active_bin = true;
        float* dst = Z.col(co + b).data();
        for (int i = 0; i < N; ++i) {
          dst[i] = ((bcol[i] == static_cast<uint8_t>(b)) ? w : 0.0f) - mu;
        }
      }
    }
    if (!any_active_bin) {
      reset();
      return Eigen::MatrixXf(N, 0);
    }

    const int q = std::min({max_dim, tot_bins, N - 1});
    Eigen::MatrixXf G = (Z.transpose() * Z) * (1.0f / static_cast<float>(N));
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> es(G);
    if (es.info() != Eigen::Success) {
      reset();
      return Eigen::MatrixXf(N, 0);
    }

    out_dim = q;
    proj = Eigen::MatrixXf::Zero(tot_bins, out_dim);
    int n_pos = 0;
    for (int m = 0; m < q; ++m) {
      int idx = tot_bins - 1 - m;
      float ev = std::max(0.0f, es.eigenvalues()(idx));
      if (ev < 1e-6f) continue;
      Eigen::VectorXf v = es.eigenvectors().col(idx);
      int max_i = 0;
      v.cwiseAbs().maxCoeff(&max_i);
      if (v(max_i) < 0.0f) v = -v;
      proj.col(m) = v * (1.0f / std::sqrt(ev));
      ++n_pos;
    }
    if (n_pos == 0) {
      reset();
      return Eigen::MatrixXf(N, 0);
    }
    active = true;
    return transform(train_grid, scale);
  }

  Eigen::MatrixXf transform(const EncodedGrid& grid, float scale = 0.55f) const {
    const int N = grid.n_rows;
    if (!active || N <= 0 || out_dim <= 0 || proj.rows() != tot_bins || proj.cols() != out_dim) {
      return Eigen::MatrixXf(std::max(0, N), 0);
    }
    Eigen::RowVectorXf base = Eigen::RowVectorXf::Zero(out_dim);
    for (int b = 0; b < tot_bins; ++b) {
      if (bin_mean[b] != 0.0f) base.noalias() -= bin_mean[b] * proj.row(b);
    }
    Eigen::MatrixXf out(N, out_dim);
    for (int i = 0; i < N; ++i) {
      Eigen::RowVectorXf r = base;
      for (size_t c = 0; c < cat_cols.size(); ++c) {
        int j = cat_cols[c];
        if (j < 0 || j >= grid.n_cols) continue;
        uint8_t bv = grid.bin_col(j)[i];
        if (bv != kMissingBin && static_cast<int>(bv) < col_nbins[c]) {
          int bi = col_offsets[c] + static_cast<int>(bv);
          float w = bin_weight[bi];
          if (w != 0.0f) r.noalias() += w * proj.row(bi);
        }
      }
      for (int m = 0; m < out_dim; ++m) {
        out(i, m) = math::soft_clip_f(r(m) * scale, 4.5f);
      }
    }
    return out;
  }
};

// Inverse-prevalence categorical MCA co-association embedding: weight = 1 / sqrt(p_c + 0.01).
inline Eigen::MatrixXf build_mca_embedding(const DualFeatureGrid& grid_spec,
                                           const EncodedGrid& grid,
                                           int max_dim = 8) {
  InductiveMCA mca;
  return mca.fit_transform(grid_spec, grid, max_dim, 1.0f);
}

} // namespace claris

// ============================================================================
// WeaveICL: Real Learned Multi-Head Metric Attention + TabR Context-Relative
// Value In-Context Learning Specialist (ModernNCA + TabR, zero-leakage K-fold)
// ============================================================================
// Architecture per fold head f:
//   1. Residual bottleneck key encoder:
//        Z1 = X * W1 + b1,  H = SiLU(Z1)
//        U  = X * W_skip + H * W2 + b2
//        k^{(h)} = g_k^{(h)} * RMSNorm(u^{(h)})   for h = 0..H_a-1
//   2. Strictly masked multi-head squared-L2 attention with learned log-temps:
//        S_{q,s}^{(h)} = -(exp(log_tau_h) / (2 * d_kh)) * ||k_q^{(h)} - k_s^{(h)}||^2
//        A^{(h)} = softmax_s(S^{(h)})
//   3. Exact algebraic TabR context-relative value readout:
//        v_bar_q^{(h)} = sum_s A_{q,s}^{(h)} * V_sup(s, :)
//        k_bar_q^{(h)} = sum_s A_{q,s}^{(h)} * k_s^{(h)}
//        eta_q = b0 + sum_h [ omega_h * v_bar_q^{(h)} + (k_q^{(h)} - k_bar_q^{(h)}) * W_{v,h} ]
//   4. Trained end-to-end (differentiating through BOTH query AND support keys)
//      via deterministic AdamW + cosine decay on strictly fold-isolated train sets,
//      with early stopping on held-out fold validation rows.
struct WeaveICL {
  static constexpr int kMaxHeads = 4;

  struct FoldHead {
    bool active = false;
    double y_mean = 0.0;
    double y_std = 1.0;
    std::vector<float> log_prior; // size out_dim (Multiclass)

    // Learned parameters (all column-major Eigen::MatrixXf / VectorXf)
    Eigen::MatrixXf W1;      // d_in x d_h
    Eigen::VectorXf b1;      // d_h
    Eigen::MatrixXf W2;      // d_h x d_k
    Eigen::VectorXf b2;      // d_k
    Eigen::MatrixXf W_skip;  // d_in x d_k
    Eigen::VectorXf g_k;     // d_k (per-coord learned metric scale after per-head RMSNorm)
    Eigen::VectorXf log_tau; // n_heads (learned log inverse-temperature)
    Eigen::VectorXf gamma;   // n_heads (head mix logits -> softmax omega)
    Eigen::MatrixXf W_v;     // d_k x out_dim (per-head context-relative linear value weights)
    Eigen::VectorXf b0;      // out_dim
    Eigen::VectorXf u_cls;   // Binary: 2 class values; Multiclass: out_dim class scales; Reg: 0
  };

  struct EncoderCache {
    Eigen::MatrixXf Z1;     // N x d_h
    Eigen::MatrixXf H;      // N x d_h
    Eigen::MatrixXf U_hat;  // N x d_k (RMSNorm'd U before g_k)
    Eigen::MatrixXf R_inv;  // N x n_heads (per-head inv RMS)
    Eigen::MatrixXf K;      // N x d_k (final keys)
  };

  struct HeadGrads {
    Eigen::MatrixXf gW1, gW2, gW_skip, gW_v;
    Eigen::VectorXf gb1, gb2, gg_k, glog_tau, ggamma, gb0, gu_cls;

    void zero_like(const FoldHead& fh) {
      gW1 = Eigen::MatrixXf::Zero(fh.W1.rows(), fh.W1.cols());
      gb1 = Eigen::VectorXf::Zero(fh.b1.size());
      gW2 = Eigen::MatrixXf::Zero(fh.W2.rows(), fh.W2.cols());
      gb2 = Eigen::VectorXf::Zero(fh.b2.size());
      gW_skip = Eigen::MatrixXf::Zero(fh.W_skip.rows(), fh.W_skip.cols());
      gg_k = Eigen::VectorXf::Zero(fh.g_k.size());
      glog_tau = Eigen::VectorXf::Zero(fh.log_tau.size());
      ggamma = Eigen::VectorXf::Zero(fh.gamma.size());
      gW_v = Eigen::MatrixXf::Zero(fh.W_v.rows(), fh.W_v.cols());
      gb0 = Eigen::VectorXf::Zero(fh.b0.size());
      gu_cls = Eigen::VectorXf::Zero(fh.u_cls.size());
    }
  };

  struct AdamState {
    Eigen::MatrixXf mW1, vW1, mW2, vW2, mWs, vWs, mWv, vWv;
    Eigen::VectorXf mb1, vb1, mb2, vb2, mgk, vgk, mlt, vlt, mgm, vgm, mb0, vb0, muc, vuc;
    int step_idx = 0;

    void init(const FoldHead& fh) {
      step_idx = 0;
      mW1 = Eigen::MatrixXf::Zero(fh.W1.rows(), fh.W1.cols());
      vW1 = Eigen::MatrixXf::Zero(fh.W1.rows(), fh.W1.cols());
      mb1 = Eigen::VectorXf::Zero(fh.b1.size());
      vb1 = Eigen::VectorXf::Zero(fh.b1.size());
      mW2 = Eigen::MatrixXf::Zero(fh.W2.rows(), fh.W2.cols());
      vW2 = Eigen::MatrixXf::Zero(fh.W2.rows(), fh.W2.cols());
      mb2 = Eigen::VectorXf::Zero(fh.b2.size());
      vb2 = Eigen::VectorXf::Zero(fh.b2.size());
      mWs = Eigen::MatrixXf::Zero(fh.W_skip.rows(), fh.W_skip.cols());
      vWs = Eigen::MatrixXf::Zero(fh.W_skip.rows(), fh.W_skip.cols());
      mgk = Eigen::VectorXf::Zero(fh.g_k.size());
      vgk = Eigen::VectorXf::Zero(fh.g_k.size());
      mlt = Eigen::VectorXf::Zero(fh.log_tau.size());
      vlt = Eigen::VectorXf::Zero(fh.log_tau.size());
      mgm = Eigen::VectorXf::Zero(fh.gamma.size());
      vgm = Eigen::VectorXf::Zero(fh.gamma.size());
      mWv = Eigen::MatrixXf::Zero(fh.W_v.rows(), fh.W_v.cols());
      vWv = Eigen::MatrixXf::Zero(fh.W_v.rows(), fh.W_v.cols());
      mb0 = Eigen::VectorXf::Zero(fh.b0.size());
      vb0 = Eigen::VectorXf::Zero(fh.b0.size());
      muc = Eigen::VectorXf::Zero(fh.u_cls.size());
      vuc = Eigen::VectorXf::Zero(fh.u_cls.size());
    }
  };

  bool active = false;
  bool legacy_residual_mode = false; // true ONLY when deserializing TWV1 v14 legacy blobs
  TaskType task = TaskType::Regression;
  int out_dim = 1;
  int d_in = 0;
  int d_h = 48;
  int d_k = 32;
  int n_heads = 4;
  int d_k_head = 8;
  int n_support = 0;

  // Input modality specification
  int psi_nn_src = 0;
  int n_psi_nn_cols = 0;
  int n_u_oob_cols = 0;
  int n_psi0_cols = 0;
  int n_te_cols = 0;
  bool uses_u_oob = false;
  bool uses_psi0 = false;
  std::vector<int> raw_cols;
  claris::InductiveMCA icl_mca;
  Eigen::VectorXf feat_mean;
  Eigen::VectorXf feat_inv_std;

  // Shared full-training support set (serialized compact float32)
  Eigen::MatrixXf X_sup; // n_support x d_in (already standardized)
  Eigen::VectorXf y_sup; // n_support (raw Regression y, or class index 0..C-1)

  // Fold-specific learned heads (strictly OOF during fit, averaged at predict time)
  std::vector<FoldHead> heads;

  // Legacy v14 fields (kept strictly for backward-compatible TWV1 v14 deserialization)
  int d_desc = 0;
  float neff_tau = 4.0f;
  float temp_w[3] = {0.5f, 0.35f, 0.15f};
  float alpha_scale = 0.0f;
  double v_w[3] = {0.40, 0.35, 0.25};
  int n_raw_cols = 0;
  std::vector<float> raw_weights;
  Eigen::MatrixXf K_sup;
  Eigen::VectorXf sigma_sup;
  Eigen::MatrixXf R_sup;

  void reset() {
    active = false;
    legacy_residual_mode = false;
    task = TaskType::Regression;
    out_dim = 1;
    d_in = 0;
    d_h = 48;
    d_k = 32;
    n_heads = 4;
    d_k_head = 8;
    n_support = 0;
    psi_nn_src = 0;
    n_psi_nn_cols = 0;
    n_u_oob_cols = 0;
    n_psi0_cols = 0;
    n_te_cols = 0;
    uses_u_oob = false;
    uses_psi0 = false;
    raw_cols.clear();
    icl_mca.reset();
    feat_mean.resize(0);
    feat_inv_std.resize(0);
    X_sup.resize(0, 0);
    y_sup.resize(0);
    heads.clear();

    d_desc = 0;
    alpha_scale = 0.0f;
    n_raw_cols = 0;
    raw_weights.clear();
    K_sup.resize(0, 0);
    sigma_sup.resize(0);
    R_sup.resize(0, 0);
  }

  // Build standardized multi-modality feature matrix (N x d_in) for train, val, or test
  Eigen::MatrixXf build_features(const EncodedGrid& grid,
                                 int N,
                                 const DiscreteTargetEncoder* disc_te,
                                 bool is_train_oof,
                                 const Eigen::MatrixXd* psi_nn,
                                 const Eigen::MatrixXd* u_oob,
                                 const Eigen::MatrixXd* psi0,
                                 bool apply_std) const {
    if (N <= 0) return Eigen::MatrixXf(0, 0);
    const int n_raw = static_cast<int>(raw_cols.size());
    const int n_mca = icl_mca.active ? icl_mca.out_dim : 0;
    const int tot_d = n_raw + n_te_cols + n_mca + n_psi_nn_cols + n_u_oob_cols + n_psi0_cols;
    if (tot_d <= 0) return Eigen::MatrixXf(N, 0);

    Eigen::MatrixXf X = Eigen::MatrixXf::Zero(N, tot_d);
    int col = 0;

    // 1. Top supervised numeric columns (z_soft, 0 when missing)
    for (int k = 0; k < n_raw; ++k) {
      int cj = raw_cols[k];
      if (cj >= 0 && cj < grid.n_cols) {
        const uint8_t* bc = grid.bin_col(cj);
        const float* zc = grid.z_soft.col(cj).data();
        float* dst = X.col(col).data();
        for (int i = 0; i < N; ++i) {
          dst[i] = (bc[i] == kMissingBin) ? 0.0f : math::soft_clip_f(zc[i], 5.0f);
        }
      }
      ++col;
    }

    // 2. OOF / test categorical & discrete target encodings (anchor.disc_te)
    if (n_te_cols > 0) {
      if (disc_te && disc_te->n_te_cols > 0) {
        Eigen::MatrixXf TE = disc_te->encode(grid, is_train_oof);
        int nc = std::min(n_te_cols, static_cast<int>(TE.cols()));
        for (int j = 0; j < nc; ++j) {
          const float* src = TE.col(j).data();
          float* dst = X.col(col + j).data();
          for (int i = 0; i < N; ++i) {
            dst[i] = std::isfinite(src[i]) ? math::soft_clip_f(src[i], 5.0f) : 0.0f;
          }
        }
      }
      col += n_te_cols;
    }

    // 3. CLARIS InductiveMCA categorical co-association coordinates
    if (n_mca > 0) {
      Eigen::MatrixXf E_mca = icl_mca.transform(grid, 1.0f);
      int nc = std::min(n_mca, static_cast<int>(E_mca.cols()));
      for (int j = 0; j < nc; ++j) {
        X.col(col + j) = E_mca.col(j);
      }
      col += n_mca;
    }

    // 4. Full-OOF neural latent psi_nn, SlopeTrees u_oob, SmoothBase psi0
    auto copy_mat_d = [&](const Eigen::MatrixXd* M, int n_take) {
      if (n_take <= 0) return;
      if (M && M->rows() == N && M->cols() > 0) {
        int nc = std::min(n_take, static_cast<int>(M->cols()));
        for (int j = 0; j < nc; ++j) {
          const double* src = M->col(j).data();
          float* dst = X.col(col + j).data();
          for (int i = 0; i < N; ++i) {
            dst[i] = std::isfinite(src[i]) ? math::soft_clip_f(static_cast<float>(src[i]), 5.0f) : 0.0f;
          }
        }
      }
      col += n_take;
    };
    copy_mat_d(psi_nn, n_psi_nn_cols);
    copy_mat_d(u_oob, n_u_oob_cols);
    copy_mat_d(psi0, n_psi0_cols);

    if (apply_std && feat_mean.size() == tot_d && feat_inv_std.size() == tot_d) {
      for (int j = 0; j < tot_d; ++j) {
        float mu = feat_mean(j);
        float isd = feat_inv_std(j);
        float* dst = X.col(j).data();
        for (int i = 0; i < N; ++i) {
          dst[i] = math::soft_clip_f((dst[i] - mu) * isd, 5.0f);
        }
      }
    }
    return X;
  }

  static void init_head(FoldHead& fh, TaskType t_type, int o_dim,
                        int din, int dh, int dk, int nh,
                        double ym, double ys, const std::vector<float>& lp,
                        double bin_p1, uint64_t seed) {
    fh.active = true;
    fh.y_mean = ym;
    fh.y_std = (ys > 1e-8 && std::isfinite(ys)) ? ys : 1.0;
    fh.log_prior = lp;

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto fill_mat = [&](Eigen::MatrixXf& M, int r, int c, float sd) {
      M.resize(r, c);
      for (int j = 0; j < c; ++j) {
        for (int i = 0; i < r; ++i) M(i, j) = nd(rng) * sd;
      }
    };

    fill_mat(fh.W1, din, dh, std::sqrt(2.0f / static_cast<float>(std::max(1, din))));
    fh.b1 = Eigen::VectorXf::Zero(dh);
    // Small residual branch W2 init so step-0 keys preserve clean input geometry via W_skip
    fill_mat(fh.W2, dh, dk, 0.25f / std::sqrt(static_cast<float>(std::max(1, dh))));
    fh.b2 = Eigen::VectorXf::Zero(dk);
    fill_mat(fh.W_skip, din, dk, 1.0f / std::sqrt(static_cast<float>(std::max(1, din))));
    fh.g_k = Eigen::VectorXf::Ones(dk);

    fh.log_tau.resize(nh);
    for (int h = 0; h < nh; ++h) {
      // Multi-scale bandwidth prior: head 0 broad, head nh-1 sharp
      float frac = (nh > 1) ? (static_cast<float>(h) / static_cast<float>(nh - 1)) : 0.5f;
      fh.log_tau(h) = -0.5f + 1.6f * frac; // exp in [0.61, 3.00]
    }
    fh.gamma = Eigen::VectorXf::Zero(nh);
    fh.W_v = Eigen::MatrixXf::Zero(dk, o_dim);
    fh.b0 = Eigen::VectorXf::Zero(o_dim);

    if (t_type == TaskType::Binary) {
      double cp = std::clamp(bin_p1, 1e-3, 1.0 - 1e-3);
      float lp1 = static_cast<float>(std::log(cp / (1.0 - cp)));
      fh.u_cls.resize(2);
      fh.u_cls(0) = lp1 - 1.5f;
      fh.u_cls(1) = lp1 + 1.5f;
    } else if (t_type == TaskType::Multiclass) {
      fh.u_cls = Eigen::VectorXf::Constant(o_dim, 2.5f);
    } else {
      fh.u_cls.resize(0);
    }
  }

  // Encode X (N x d_in) -> keys K (N x d_k), optionally caching intermediates for backprop
  static void encode_keys(const FoldHead& fh, const Eigen::MatrixXf& X,
                          int nh, int dkh, Eigen::MatrixXf& K_out,
                          EncoderCache* cache = nullptr) {
    const int N = static_cast<int>(X.rows());
    const int din = static_cast<int>(fh.W1.rows());
    const int dh = static_cast<int>(fh.W1.cols());
    const int dk = static_cast<int>(fh.W2.cols());
    K_out.resize(N, dk);
    if (N <= 0) return;

    // Chunked inference keeps every sgemm < 10M FLOPs (guaranteed bitwise 1T == NT!)
    if (!cache && N > 256) {
      constexpr int kEncBlk = 256;
      for (int off = 0; off < N; off += kEncBlk) {
        int len = std::min(kEncBlk, N - off);
        Eigen::MatrixXf X_b = X.middleRows(off, len);
        Eigen::MatrixXf K_b;
        encode_keys(fh, X_b, nh, dkh, K_b, nullptr);
        K_out.middleRows(off, len) = K_b;
      }
      return;
    }

    Eigen::MatrixXf Z1_loc, H_loc;
    Eigen::MatrixXf& Z1 = cache ? cache->Z1 : Z1_loc;
    Eigen::MatrixXf& H = cache ? cache->H : H_loc;
    Z1.resize(N, dh);
    H.resize(N, dh);

    math::gemm_f32_raw(false, false, N, dh, din,
                       X.data(), N, fh.W1.data(), din,
                       Z1.data(), N, 1.0f, 0.0f);
    for (int j = 0; j < dh; ++j) {
      float bj = fh.b1(j);
      float* zc = Z1.col(j).data();
      float* hc = H.col(j).data();
      for (int i = 0; i < N; ++i) {
        float z = zc[i] + bj;
        zc[i] = z;
        float sig = (z >= 20.0f) ? 1.0f : ((z <= -20.0f) ? 0.0f : (1.0f / (1.0f + std::exp(-z))));
        hc[i] = z * sig;
      }
    }

    Eigen::MatrixXf U(N, dk);
    math::gemm_f32_raw(false, false, N, dk, din,
                       X.data(), N, fh.W_skip.data(), din,
                       U.data(), N, 1.0f, 0.0f);
    math::gemm_f32_raw(false, false, N, dk, dh,
                       H.data(), N, fh.W2.data(), dh,
                       U.data(), N, 1.0f, 1.0f);
    for (int j = 0; j < dk; ++j) {
      float bj = fh.b2(j);
      float* uc = U.col(j).data();
      for (int i = 0; i < N; ++i) uc[i] += bj;
    }

    if (cache) {
      cache->U_hat.resize(N, dk);
      cache->R_inv.resize(N, nh);
    }

    // Per-head RMSNorm + learned per-coordinate scale g_k
    const float inv_dkh = 1.0f / static_cast<float>(dkh);
    constexpr float kEps = 1e-4f;
    for (int h = 0; h < nh; ++h) {
      const int c0 = h * dkh;
      for (int i = 0; i < N; ++i) {
        float ss = 0.0f;
        for (int u = 0; u < dkh; ++u) {
          float v = U(i, c0 + u);
          ss += v * v;
        }
        float r = 1.0f / std::sqrt(ss * inv_dkh + kEps);
        if (cache) cache->R_inv(i, h) = r;
        for (int u = 0; u < dkh; ++u) {
          float uhat = U(i, c0 + u) * r;
          if (cache) cache->U_hat(i, c0 + u) = uhat;
          K_out(i, c0 + u) = uhat * fh.g_k(c0 + u);
        }
      }
    }
    if (cache) cache->K = K_out;
  }

  // Backpropagate dK (N x d_k) through encode_keys into HeadGrads (accumulates!)
  static void backprop_encoder(const FoldHead& fh, const Eigen::MatrixXf& X,
                               const EncoderCache& cache, const Eigen::MatrixXf& dK,
                               int nh, int dkh, HeadGrads& grads) {
    const int N = static_cast<int>(X.rows());
    const int din = static_cast<int>(fh.W1.rows());
    const int dh = static_cast<int>(fh.W1.cols());
    const int dk = static_cast<int>(fh.W2.cols());
    if (N <= 0) return;

    Eigen::MatrixXf dU(N, dk);
    const float inv_dkh = 1.0f / static_cast<float>(dkh);
    for (int h = 0; h < nh; ++h) {
      const int c0 = h * dkh;
      for (int i = 0; i < N; ++i) {
        float r = cache.R_inv(i, h);
        float dot = 0.0f;
        float duhat_loc[16];
        for (int u = 0; u < dkh; ++u) {
          float dkv = dK(i, c0 + u);
          float uhat = cache.U_hat(i, c0 + u);
          grads.gg_k(c0 + u) += dkv * uhat;
          float duhat = dkv * fh.g_k(c0 + u);
          duhat_loc[u] = duhat;
          dot += duhat * uhat;
        }
        float c_mean = dot * inv_dkh;
        for (int u = 0; u < dkh; ++u) {
          dU(i, c0 + u) = r * (duhat_loc[u] - c_mean * cache.U_hat(i, c0 + u));
        }
      }
    }

    // gb2 += sum_i dU(i, :)
    for (int j = 0; j < dk; ++j) {
      const float* duc = dU.col(j).data();
      float s = 0.0f;
      for (int i = 0; i < N; ++i) s += duc[i];
      grads.gb2(j) += s;
    }

    // gW_skip += X^T * dU
    math::gemm_f32_raw(true, false, din, dk, N,
                       X.data(), N, dU.data(), N,
                       grads.gW_skip.data(), din, 1.0f, 1.0f);
    // gW2 += H^T * dU
    math::gemm_f32_raw(true, false, dh, dk, N,
                       cache.H.data(), N, dU.data(), N,
                       grads.gW2.data(), dh, 1.0f, 1.0f);
    // dH = dU * W2^T
    Eigen::MatrixXf dH(N, dh);
    math::gemm_f32_raw(false, true, N, dh, dk,
                       dU.data(), N, fh.W2.data(), dh,
                       dH.data(), N, 1.0f, 0.0f);

    // dZ1 = dH * SiLU'(Z1), gb1 += sum_i dZ1
    for (int j = 0; j < dh; ++j) {
      const float* zc = cache.Z1.col(j).data();
      float* dhc = dH.col(j).data();
      float s = 0.0f;
      for (int i = 0; i < N; ++i) {
        float z = zc[i];
        float sg = (z >= 20.0f) ? 1.0f : ((z <= -20.0f) ? 0.0f : (1.0f / (1.0f + std::exp(-z))));
        float dsilu = (z >= 20.0f) ? 1.0f : ((z <= -20.0f) ? 0.0f : (sg * (1.0f + z * (1.0f - sg))));
        float dz = dhc[i] * dsilu;
        dhc[i] = dz;
        s += dz;
      }
      grads.gb1(j) += s;
    }

    // gW1 += X^T * dZ1
    math::gemm_f32_raw(true, false, din, dh, N,
                       X.data(), N, dH.data(), N,
                       grads.gW1.data(), din, 1.0f, 1.0f);
  }

  // Build support value matrix V_sup (M x out_dim) from raw support targets y_s
  static void build_v_sup(const FoldHead& fh, TaskType t_type, int o_dim,
                          const float* y_s, int M, Eigen::MatrixXf& V_sup) {
    V_sup.resize(M, o_dim);
    if (t_type == TaskType::Regression) {
      const float ym = static_cast<float>(fh.y_mean);
      const float inv_ys = static_cast<float>(1.0 / std::max(1e-8, fh.y_std));
      float* dst = V_sup.col(0).data();
      for (int s = 0; s < M; ++s) dst[s] = (y_s[s] - ym) * inv_ys;
    } else if (t_type == TaskType::Binary) {
      float u0 = fh.u_cls(0), u1 = fh.u_cls(1);
      float* dst = V_sup.col(0).data();
      for (int s = 0; s < M; ++s) dst[s] = (y_s[s] > 0.5f) ? u1 : u0;
    } else {
      const float inv_c = 1.0f / static_cast<float>(o_dim);
      for (int c = 0; c < o_dim; ++c) {
        float lpc = (c < static_cast<int>(fh.log_prior.size())) ? fh.log_prior[c] : 0.0f;
        V_sup.col(c).setConstant(lpc);
      }
      for (int s = 0; s < M; ++s) {
        int cls = std::clamp(static_cast<int>(std::lround(y_s[s])), 0, o_dim - 1);
        float sc = fh.u_cls(cls);
        float off = -sc * inv_c;
        for (int c = 0; c < o_dim; ++c) V_sup(s, c) += off;
        V_sup(s, cls) += sc;
      }
    }
  }

  // Forward + exact analytical backward for one mini-batch (used both in training AND Test26b-1 FD check!)
  // Returns mean weighted batch loss.
  static double forward_backward_batch(const FoldHead& fh, TaskType t_type, int o_dim,
                                       int nh, int dkh, bool use_mae,
                                       const Eigen::MatrixXf& X_q, const float* y_q,
                                       const float* w_q, const int* q_ids,
                                       const Eigen::MatrixXf& X_s, const float* y_s,
                                       const int* s_ids,
                                       HeadGrads* out_grads,
                                       Eigen::MatrixXf* out_pred_work = nullptr) {
    const int B = static_cast<int>(X_q.rows());
    const int M = static_cast<int>(X_s.rows());
    const int dk = nh * dkh;
    if (B <= 0 || M <= 0) return 0.0;

    EncoderCache cache_q, cache_s;
    Eigen::MatrixXf K_q, K_s;
    encode_keys(fh, X_q, nh, dkh, K_q, out_grads ? &cache_q : nullptr);
    encode_keys(fh, X_s, nh, dkh, K_s, out_grads ? &cache_s : nullptr);

    Eigen::MatrixXf V_sup;
    build_v_sup(fh, t_type, o_dim, y_s, M, V_sup);

    // Softmax head weights omega[nh]
    float omega[kMaxHeads] = {};
    {
      float mx = fh.gamma(0);
      for (int h = 1; h < nh; ++h) mx = std::max(mx, fh.gamma(h));
      float se = 0.0f;
      for (int h = 0; h < nh; ++h) {
        omega[h] = std::exp(std::clamp(fh.gamma(h) - mx, -30.0f, 0.0f));
        se += omega[h];
      }
      float inv_se = 1.0f / std::max(1e-12f, se);
      for (int h = 0; h < nh; ++h) omega[h] *= inv_se;
    }

    Eigen::MatrixXf pred(B, o_dim);
    for (int c = 0; c < o_dim; ++c) pred.col(c).setConstant(fh.b0(c));

    // Per-head cached tensors for exact backward
    std::vector<Eigen::MatrixXf> A_h(nh);
    std::vector<Eigen::MatrixXf> D2_h(nh);
    std::vector<Eigen::MatrixXf> vbar_h(nh);
    std::vector<Eigen::MatrixXf> dk_diff_h(nh);
    float s_scale_h[kMaxHeads] = {};

    Eigen::MatrixXf Kq_h(B, dkh), Ks_h(M, dkh), Kbar_h(B, dkh);
    Eigen::VectorXf q_n2(B), s_n2(M);

    for (int h = 0; h < nh; ++h) {
      const int c0 = h * dkh;
      for (int u = 0; u < dkh; ++u) {
        Kq_h.col(u) = K_q.col(c0 + u);
        Ks_h.col(u) = K_s.col(c0 + u);
      }
      q_n2.setZero();
      for (int u = 0; u < dkh; ++u) q_n2.array() += Kq_h.col(u).array().square();
      s_n2.setZero();
      for (int u = 0; u < dkh; ++u) s_n2.array() += Ks_h.col(u).array().square();

      // D2 = q_n2 + s_n2^T - 2 * Kq_h * Ks_h^T
      Eigen::MatrixXf D2(B, M);
      math::gemm_f32_raw(false, true, B, M, dkh,
                         Kq_h.data(), B, Ks_h.data(), M,
                         D2.data(), B, -2.0f, 0.0f);
      float lt = std::clamp(fh.log_tau(h), -3.5f, 2.5f);
      float sh = std::exp(lt);
      s_scale_h[h] = sh;
      const float c_h = -0.5f * sh / static_cast<float>(dkh);

      Eigen::MatrixXf A(B, M);
      // Add norms, apply self-mask, row-wise stable softmax
      for (int s = 0; s < M; ++s) {
        float sn = s_n2(s);
        float* d2c = D2.col(s).data();
        for (int q = 0; q < B; ++q) {
          float v = d2c[q] + q_n2(q) + sn;
          d2c[q] = (v > 0.0f) ? v : 0.0f;
        }
      }
      for (int q = 0; q < B; ++q) {
        int qid = q_ids ? q_ids[q] : -1;
        float mx = -1e30f;
        for (int s = 0; s < M; ++s) {
          if (qid >= 0 && s_ids && s_ids[s] == qid) continue;
          float lg = c_h * D2(q, s);
          if (lg > mx) mx = lg;
        }
        float se = 0.0f;
        for (int s = 0; s < M; ++s) {
          if (qid >= 0 && s_ids && s_ids[s] == qid) {
            A(q, s) = 0.0f;
            continue;
          }
          float lg = c_h * D2(q, s) - mx;
          float ev = (lg > -40.0f) ? std::exp(lg) : 0.0f;
          A(q, s) = ev;
          se += ev;
        }
        float inv_se = (se > 1e-30f) ? (1.0f / se) : 0.0f;
        for (int s = 0; s < M; ++s) A(q, s) *= inv_se;
      }

      // vbar = A * V_sup (B x o_dim)
      Eigen::MatrixXf vbar(B, o_dim);
      math::gemm_f32_raw(false, false, B, o_dim, M,
                         A.data(), B, V_sup.data(), M,
                         vbar.data(), B, 1.0f, 0.0f);
      // Kbar = A * Ks_h (B x dkh)
      math::gemm_f32_raw(false, false, B, dkh, M,
                         A.data(), B, Ks_h.data(), M,
                         Kbar_h.data(), B, 1.0f, 0.0f);
      Eigen::MatrixXf dk_diff = Kq_h - Kbar_h;

      // pred += omega[h] * vbar + dk_diff * W_v[c0..c0+dkh-1, :]
      pred.noalias() += omega[h] * vbar;
      Eigen::MatrixXf Wv_h = fh.W_v.middleRows(c0, dkh);
      math::gemm_f32_raw(false, false, B, o_dim, dkh,
                         dk_diff.data(), B, Wv_h.data(), dkh,
                         pred.data(), B, 1.0f, 1.0f);

      if (out_grads) {
        A_h[h] = std::move(A);
        D2_h[h] = std::move(D2);
        vbar_h[h] = std::move(vbar);
        dk_diff_h[h] = std::move(dk_diff);
      }
    }

    if (out_pred_work) *out_pred_work = pred;

    // Task loss + upstream gradient dPred (B x o_dim)
    double w_sum = 0.0;
    for (int q = 0; q < B; ++q) w_sum += w_q ? std::max(0.0, static_cast<double>(w_q[q])) : 1.0;
    const double inv_ws = 1.0 / std::max(1e-12, w_sum);

    double loss = 0.0;
    Eigen::MatrixXf dPred = Eigen::MatrixXf::Zero(B, o_dim);
    if (t_type == TaskType::Regression) {
      const double ym = fh.y_mean;
      const double inv_ys = 1.0 / std::max(1e-8, fh.y_std);
      const double delta = use_mae ? 0.25 : 3.0;
      const double d2_sc = delta * delta;
      for (int q = 0; q < B; ++q) {
        double wi = (w_q ? std::max(0.0, static_cast<double>(w_q[q])) : 1.0) * inv_ws;
        double yz = (static_cast<double>(y_q[q]) - ym) * inv_ys;
        double e = static_cast<double>(pred(q, 0)) - yz;
        double r = e / delta;
        double sq = std::sqrt(1.0 + r * r);
        loss += wi * d2_sc * (sq - 1.0);
        dPred(q, 0) = static_cast<float>(wi * (e / sq));
      }
    } else if (t_type == TaskType::Binary) {
      for (int q = 0; q < B; ++q) {
        double wi = (w_q ? std::max(0.0, static_cast<double>(w_q[q])) : 1.0) * inv_ws;
        double yi = (y_q[q] > 0.5f) ? 1.0 : 0.0;
        double eta = std::clamp(static_cast<double>(pred(q, 0)), -25.0, 25.0);
        double p = 1.0 / (1.0 + std::exp(-eta));
        loss += wi * (math::softplus_stable(eta) - yi * eta);
        dPred(q, 0) = static_cast<float>(wi * (p - yi));
      }
    } else {
      std::vector<double> pr(o_dim);
      for (int q = 0; q < B; ++q) {
        double wi = (w_q ? std::max(0.0, static_cast<double>(w_q[q])) : 1.0) * inv_ws;
        int cls = std::clamp(static_cast<int>(std::lround(y_q[q])), 0, o_dim - 1);
        double mx = static_cast<double>(pred(q, 0));
        for (int c = 1; c < o_dim; ++c) mx = std::max(mx, static_cast<double>(pred(q, c)));
        double se = 0.0;
        for (int c = 0; c < o_dim; ++c) {
          pr[c] = std::exp(std::clamp(static_cast<double>(pred(q, c)) - mx, -50.0, 0.0));
          se += pr[c];
        }
        double inv_se = 1.0 / std::max(1e-30, se);
        loss += wi * ((mx + std::log(std::max(1e-30, se))) - static_cast<double>(pred(q, cls)));
        for (int c = 0; c < o_dim; ++c) {
          double pc = pr[c] * inv_se;
          dPred(q, c) = static_cast<float>(wi * (pc - ((c == cls) ? 1.0 : 0.0)));
        }
      }
    }

    if (!out_grads) return loss;

    // Exact backward pass into HeadGrads
    out_grads->zero_like(fh);
    for (int c = 0; c < o_dim; ++c) {
      const float* dpc = dPred.col(c).data();
      float s = 0.0f;
      for (int q = 0; q < B; ++q) s += dpc[q];
      out_grads->gb0(c) += s;
    }

    Eigen::MatrixXf dK_q = Eigen::MatrixXf::Zero(B, dk);
    Eigen::MatrixXf dK_s = Eigen::MatrixXf::Zero(M, dk);
    Eigen::MatrixXf dV_sup = Eigen::MatrixXf::Zero(M, o_dim);
    float d_omega[kMaxHeads] = {};

    Eigen::MatrixXf dA(B, M), P_mat(B, M), dKbar(B, dkh), dVbar(B, o_dim), PKs(B, dkh), PtKq(M, dkh);
    Eigen::VectorXf row_sum_P(B), col_sum_P(M);

    for (int h = 0; h < nh; ++h) {
      const int c0 = h * dkh;
      const Eigen::MatrixXf& A = A_h[h];
      const Eigen::MatrixXf& D2 = D2_h[h];
      const Eigen::MatrixXf& vbar = vbar_h[h];
      const Eigen::MatrixXf& dkd = dk_diff_h[h];

      for (int u = 0; u < dkh; ++u) {
        Kq_h.col(u) = K_q.col(c0 + u);
        Ks_h.col(u) = K_s.col(c0 + u);
      }

      // d_omega[h] = <dPred, vbar>
      float dom = 0.0f;
      for (int c = 0; c < o_dim; ++c) {
        const float* a = dPred.col(c).data();
        const float* b = vbar.col(c).data();
        for (int q = 0; q < B; ++q) dom += a[q] * b[q];
      }
      d_omega[h] = dom;

      // dVbar = omega[h] * dPred
      dVbar = omega[h] * dPred;
      // dV_sup += A^T * dVbar
      if (t_type != TaskType::Regression) {
        math::gemm_f32_raw(true, false, M, o_dim, B,
                           A.data(), B, dVbar.data(), B,
                           dV_sup.data(), M, 1.0f, 1.0f);
      }

      // gW_v[c0..c0+dkh-1, :] += dkd^T * dPred
      Eigen::MatrixXf gWv_h = Eigen::MatrixXf::Zero(dkh, o_dim);
      math::gemm_f32_raw(true, false, dkh, o_dim, B,
                         dkd.data(), B, dPred.data(), B,
                         gWv_h.data(), dkh, 1.0f, 0.0f);
      out_grads->gW_v.middleRows(c0, dkh) += gWv_h;

      // d(dk_diff) = dPred * Wv_h^T
      Eigen::MatrixXf Wv_h = fh.W_v.middleRows(c0, dkh);
      math::gemm_f32_raw(false, true, B, dkh, o_dim,
                         dPred.data(), B, Wv_h.data(), dkh,
                         dKbar.data(), B, 1.0f, 0.0f);
      // dk_diff = Kq_h - Kbar_h => dKq_h += d(dk_diff), dKbar_h = -d(dk_diff)
      for (int u = 0; u < dkh; ++u) dK_q.col(c0 + u) += dKbar.col(u);
      dKbar = -dKbar;

      // dK_s[c0..c0+dkh-1] += A^T * dKbar
      Eigen::MatrixXf dKs_v = Eigen::MatrixXf::Zero(M, dkh);
      math::gemm_f32_raw(true, false, M, dkh, B,
                         A.data(), B, dKbar.data(), B,
                         dKs_v.data(), M, 1.0f, 0.0f);
      for (int u = 0; u < dkh; ++u) dK_s.col(c0 + u) += dKs_v.col(u);

      // dA = dVbar * V_sup^T + dKbar * Ks_h^T
      math::gemm_f32_raw(false, true, B, M, o_dim,
                         dVbar.data(), B, V_sup.data(), M,
                         dA.data(), B, 1.0f, 0.0f);
      math::gemm_f32_raw(false, true, B, M, dkh,
                         dKbar.data(), B, Ks_h.data(), M,
                         dA.data(), B, 1.0f, 1.0f);

      // Softmax backward: dS = A * (dA - row_dot), P = -(sh / dkh) * dS
      const float sh = s_scale_h[h];
      const float c_h = -0.5f * sh / static_cast<float>(dkh);
      const float p_mult = -sh / static_cast<float>(dkh);
      const bool lt_in_bounds = (fh.log_tau(h) > -3.5f && fh.log_tau(h) < 2.5f);
      double g_lt = 0.0;
      row_sum_P.setZero();
      col_sum_P.setZero();

      std::vector<float> row_dot(B, 0.0f);
      for (int s = 0; s < M; ++s) {
        const float* ac = A.col(s).data();
        const float* dac = dA.col(s).data();
        for (int q = 0; q < B; ++q) row_dot[q] += ac[q] * dac[q];
      }
      for (int s = 0; s < M; ++s) {
        const float* ac = A.col(s).data();
        const float* dac = dA.col(s).data();
        const float* d2c = D2.col(s).data();
        float* pc = P_mat.col(s).data();
        float cs = 0.0f;
        for (int q = 0; q < B; ++q) {
          float ds = ac[q] * (dac[q] - row_dot[q]);
          if (lt_in_bounds && ac[q] > 0.0f) {
            g_lt += static_cast<double>(ds) * static_cast<double>(c_h * d2c[q]);
          }
          float pv = p_mult * ds;
          pc[q] = pv;
          row_sum_P(q) += pv;
          cs += pv;
        }
        col_sum_P(s) = cs;
      }
      out_grads->glog_tau(h) += static_cast<float>(g_lt);

      // dKq_h += row_sum_P * Kq_h - P * Ks_h
      // dKs_h += col_sum_P * Ks_h - P^T * Kq_h
      math::gemm_f32_raw(false, false, B, dkh, M,
                         P_mat.data(), B, Ks_h.data(), M,
                         PKs.data(), B, 1.0f, 0.0f);
      math::gemm_f32_raw(true, false, M, dkh, B,
                         P_mat.data(), B, Kq_h.data(), B,
                         PtKq.data(), M, 1.0f, 0.0f);
      for (int u = 0; u < dkh; ++u) {
        dK_q.col(c0 + u).array() += row_sum_P.array() * Kq_h.col(u).array() - PKs.col(u).array();
        dK_s.col(c0 + u).array() += col_sum_P.array() * Ks_h.col(u).array() - PtKq.col(u).array();
      }
    }

    // Softmax backward for head mix logits gamma
    float dom_bar = 0.0f;
    for (int h = 0; h < nh; ++h) dom_bar += omega[h] * d_omega[h];
    for (int h = 0; h < nh; ++h) out_grads->ggamma(h) += omega[h] * (d_omega[h] - dom_bar);

    // Target value gradient gu_cls
    if (t_type == TaskType::Binary) {
      float g0 = 0.0f, g1 = 0.0f;
      for (int s = 0; s < M; ++s) {
        if (y_s[s] > 0.5f) g1 += dV_sup(s, 0);
        else g0 += dV_sup(s, 0);
      }
      out_grads->gu_cls(0) += g0;
      out_grads->gu_cls(1) += g1;
    } else if (t_type == TaskType::Multiclass) {
      const float inv_c = 1.0f / static_cast<float>(o_dim);
      for (int s = 0; s < M; ++s) {
        int cls = std::clamp(static_cast<int>(std::lround(y_s[s])), 0, o_dim - 1);
        float row_sum = 0.0f;
        for (int c = 0; c < o_dim; ++c) row_sum += dV_sup(s, c);
        out_grads->gu_cls(cls) += dV_sup(s, cls) - inv_c * row_sum;
      }
    }

    // Backprop BOTH query keys AND support keys through shared encoder f_theta
    backprop_encoder(fh, X_q, cache_q, dK_q, nh, dkh, *out_grads);
    backprop_encoder(fh, X_s, cache_s, dK_s, nh, dkh, *out_grads);
    return loss;
  }

  static void adamw_step(FoldHead& fh, const HeadGrads& g, AdamState& st,
                         float lr, float wd_enc, float wd_wv) {
    ++st.step_idx;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const float bc1 = 1.0f - std::pow(b1, static_cast<float>(st.step_idx));
    const float bc2 = 1.0f - std::pow(b2, static_cast<float>(st.step_idx));
    const float step_sz = lr * std::sqrt(bc2) / std::max(1e-12f, bc1);
    const float eps_s = eps * std::sqrt(bc2);

    // Global gradient norm clipping (max_norm = 5.0)
    double gn2 = 0.0;
    auto acc_n2 = [&](const float* p, Eigen::Index n) {
      for (Eigen::Index i = 0; i < n; ++i) {
        double v = static_cast<double>(p[i]);
        if (std::isfinite(v)) gn2 += v * v;
      }
    };
    acc_n2(g.gW1.data(), g.gW1.size());
    acc_n2(g.gb1.data(), g.gb1.size());
    acc_n2(g.gW2.data(), g.gW2.size());
    acc_n2(g.gb2.data(), g.gb2.size());
    acc_n2(g.gW_skip.data(), g.gW_skip.size());
    acc_n2(g.gg_k.data(), g.gg_k.size());
    acc_n2(g.glog_tau.data(), g.glog_tau.size());
    acc_n2(g.ggamma.data(), g.ggamma.size());
    acc_n2(g.gW_v.data(), g.gW_v.size());
    acc_n2(g.gb0.data(), g.gb0.size());
    acc_n2(g.gu_cls.data(), g.gu_cls.size());
    float g_sc = (gn2 > 25.0) ? static_cast<float>(5.0 / std::sqrt(gn2)) : 1.0f;

    auto upd = [&](float* vp, float* mp, float* wp, const float* gp, Eigen::Index n,
                   float lr_m, float wd) {
      float alpha = step_sz * lr_m;
      float wds = std::min(0.4f, lr * lr_m * wd);
      for (Eigen::Index i = 0; i < n; ++i) {
        float gi = std::isfinite(gp[i]) ? (gp[i] * g_sc) : 0.0f;
        mp[i] = b1 * mp[i] + (1.0f - b1) * gi;
        wp[i] = b2 * wp[i] + (1.0f - b2) * gi * gi;
        float d = alpha * mp[i] / (std::sqrt(std::max(0.0f, wp[i])) + eps_s);
        vp[i] = (wds > 0.0f) ? (vp[i] * (1.0f - wds) - d) : (vp[i] - d);
      }
    };

    upd(fh.W1.data(), st.mW1.data(), st.vW1.data(), g.gW1.data(), fh.W1.size(), 1.0f, wd_enc);
    upd(fh.b1.data(), st.mb1.data(), st.vb1.data(), g.gb1.data(), fh.b1.size(), 1.0f, 0.0f);
    upd(fh.W2.data(), st.mW2.data(), st.vW2.data(), g.gW2.data(), fh.W2.size(), 1.0f, wd_enc);
    upd(fh.b2.data(), st.mb2.data(), st.vb2.data(), g.gb2.data(), fh.b2.size(), 1.0f, 0.0f);
    upd(fh.W_skip.data(), st.mWs.data(), st.vWs.data(), g.gW_skip.data(), fh.W_skip.size(), 1.0f, wd_enc);
    upd(fh.g_k.data(), st.mgk.data(), st.vgk.data(), g.gg_k.data(), fh.g_k.size(), 1.5f, 0.0f);
    upd(fh.log_tau.data(), st.mlt.data(), st.vlt.data(), g.glog_tau.data(), fh.log_tau.size(), 2.0f, 0.0f);
    upd(fh.gamma.data(), st.mgm.data(), st.vgm.data(), g.ggamma.data(), fh.gamma.size(), 1.5f, 0.0f);
    upd(fh.W_v.data(), st.mWv.data(), st.vWv.data(), g.gW_v.data(), fh.W_v.size(), 1.0f, wd_wv);
    upd(fh.b0.data(), st.mb0.data(), st.vb0.data(), g.gb0.data(), fh.b0.size(), 1.0f, 0.0f);
    if (fh.u_cls.size() > 0) {
      upd(fh.u_cls.data(), st.muc.data(), st.vuc.data(), g.gu_cls.data(), fh.u_cls.size(), 1.5f, 0.0f);
    }

    for (Eigen::Index i = 0; i < fh.g_k.size(); ++i) fh.g_k(i) = std::clamp(fh.g_k(i), 0.1f, 4.0f);
    for (Eigen::Index i = 0; i < fh.log_tau.size(); ++i) fh.log_tau(i) = std::clamp(fh.log_tau(i), -3.5f, 2.5f);
    if (fh.u_cls.size() > 0) {
      for (Eigen::Index i = 0; i < fh.u_cls.size(); ++i) fh.u_cls(i) = std::clamp(fh.u_cls(i), -10.0f, 10.0f);
    }
  }

  // Evaluate a single FoldHead on query features X_q against pre-encoded support (K_s, V_sup),
  // outputting raw predictions in original model scale (Regression y / Binary logit / MC logits).
  // Uses fixed 128-row query blocks so every sgemm stays < 10M FLOPs (bitwise 1T == NT!).
  static void eval_head_on_queries(const FoldHead& fh, TaskType t_type, int o_dim,
                                   int nh, int dkh,
                                   const Eigen::MatrixXf& X_q,
                                   const Eigen::MatrixXf& K_s,
                                   const Eigen::MatrixXf& V_sup,
                                   Eigen::MatrixXd& out_eta,
                                   bool allow_parallel) {
    const int Nq = static_cast<int>(X_q.rows());
    const int M = static_cast<int>(K_s.rows());
    out_eta = Eigen::MatrixXd::Zero(Nq, o_dim);
    if (Nq <= 0 || M <= 0 || !fh.active) return;

    float omega[kMaxHeads] = {};
    {
      float mx = fh.gamma(0);
      for (int h = 1; h < nh; ++h) mx = std::max(mx, fh.gamma(h));
      float se = 0.0f;
      for (int h = 0; h < nh; ++h) {
        omega[h] = std::exp(std::clamp(fh.gamma(h) - mx, -30.0f, 0.0f));
        se += omega[h];
      }
      float inv_se = 1.0f / std::max(1e-12f, se);
      for (int h = 0; h < nh; ++h) omega[h] *= inv_se;
    }

    // Pre-slice per-head support keys and squared norms
    std::vector<Eigen::MatrixXf> Ks_h(nh);
    std::vector<Eigen::VectorXf> s_n2(nh);
    std::vector<Eigen::MatrixXf> Wv_h(nh);
    float c_h[kMaxHeads] = {};
    for (int h = 0; h < nh; ++h) {
      const int c0 = h * dkh;
      Ks_h[h].resize(M, dkh);
      s_n2[h] = Eigen::VectorXf::Zero(M);
      for (int u = 0; u < dkh; ++u) {
        Ks_h[h].col(u) = K_s.col(c0 + u);
        s_n2[h].array() += Ks_h[h].col(u).array().square();
      }
      Wv_h[h] = fh.W_v.middleRows(c0, dkh);
      float sh = std::exp(std::clamp(fh.log_tau(h), -3.5f, 2.5f));
      c_h[h] = -0.5f * sh / static_cast<float>(dkh);
    }

    const int kQBlk = std::clamp(96 / std::max(1, (std::max(o_dim, dkh) + 7) / 8), 16, 96);
    const int n_blk = (Nq + kQBlk - 1) / kQBlk;
    math::run_for_static(n_blk, allow_parallel && (n_blk >= 2), [&](int bi) {
      const int q0 = bi * kQBlk;
      const int qn = std::min(kQBlk, Nq - q0);
      Eigen::MatrixXf X_b = X_q.middleRows(q0, qn);
      Eigen::MatrixXf K_b;
      encode_keys(fh, X_b, nh, dkh, K_b, nullptr);

      Eigen::MatrixXf pred_b(qn, o_dim);
      for (int c = 0; c < o_dim; ++c) pred_b.col(c).setConstant(fh.b0(c));

      Eigen::MatrixXf Kq_h(qn, dkh), D2(qn, M), A(qn, M), vbar(qn, o_dim), Kbar(qn, dkh);
      Eigen::VectorXf q_n2(qn);

      for (int h = 0; h < nh; ++h) {
        const int c0 = h * dkh;
        q_n2.setZero();
        for (int u = 0; u < dkh; ++u) {
          Kq_h.col(u) = K_b.col(c0 + u);
          q_n2.array() += Kq_h.col(u).array().square();
        }
        math::gemm_f32_raw(false, true, qn, M, dkh,
                           Kq_h.data(), qn, Ks_h[h].data(), M,
                           D2.data(), qn, -2.0f, 0.0f);
        const float ch = c_h[h];
        const Eigen::VectorXf& sn = s_n2[h];
        for (int s = 0; s < M; ++s) {
          float sn_s = sn(s);
          float* d2c = D2.col(s).data();
          for (int q = 0; q < qn; ++q) {
            float v = d2c[q] + q_n2(q) + sn_s;
            d2c[q] = (v > 0.0f) ? v : 0.0f;
          }
        }
        for (int q = 0; q < qn; ++q) {
          float mx = -1e30f;
          for (int s = 0; s < M; ++s) {
            float lg = ch * D2(q, s);
            if (lg > mx) mx = lg;
          }
          float se = 0.0f;
          for (int s = 0; s < M; ++s) {
            float lg = ch * D2(q, s) - mx;
            float ev = (lg > -40.0f) ? std::exp(lg) : 0.0f;
            A(q, s) = ev;
            se += ev;
          }
          float inv_se = (se > 1e-30f) ? (1.0f / se) : 0.0f;
          for (int s = 0; s < M; ++s) A(q, s) *= inv_se;
        }
        math::gemm_f32_raw(false, false, qn, o_dim, M,
                           A.data(), qn, V_sup.data(), M,
                           vbar.data(), qn, 1.0f, 0.0f);
        math::gemm_f32_raw(false, false, qn, dkh, M,
                           A.data(), qn, Ks_h[h].data(), M,
                           Kbar.data(), qn, 1.0f, 0.0f);
        Eigen::MatrixXf dkd = Kq_h - Kbar;
        pred_b.noalias() += omega[h] * vbar;
        math::gemm_f32_raw(false, false, qn, o_dim, dkh,
                           dkd.data(), qn, Wv_h[h].data(), dkh,
                           pred_b.data(), qn, 1.0f, 1.0f);
      }

      if (t_type == TaskType::Regression) {
        for (int q = 0; q < qn; ++q) {
          double v = fh.y_mean + fh.y_std * static_cast<double>(pred_b(q, 0));
          out_eta(q0 + q, 0) = std::isfinite(v) ? v : fh.y_mean;
        }
      } else {
        for (int c = 0; c < o_dim; ++c) {
          for (int q = 0; q < qn; ++q) {
            double v = static_cast<double>(pred_b(q, c));
            out_eta(q0 + q, c) = std::isfinite(v) ? std::clamp(v, -25.0, 25.0) : 0.0;
          }
        }
      }
    });
  }

  // Fit K_act strictly out-of-fold learned TabR/ModernNCA heads directly to target y_raw.
  // Returns strictly out-of-fold full-target predictions eta_oof (N x out_dim), and optionally val_eta.
  Eigen::MatrixXd fit_specialist(const DualFeatureGrid& grid_spec,
                                 const EncodedGrid& train_grid,
                                 int N,
                                 int out_d,
                                 TaskType t_type,
                                 const double* y_raw,
                                 const DiscreteTargetEncoder* disc_te,
                                 const Eigen::MatrixXd* psi_nn,
                                 const Eigen::MatrixXd* u_oob,
                                 const Eigen::MatrixXd* psi0,
                                 const std::vector<int>& fold_of,
                                 int k_folds,
                                 int k_act,
                                 const std::vector<int>& feat_order,
                                 const double* sample_weight = nullptr,
                                 int max_support = 2048,
                                 bool use_ts = false,
                                 int psi_src_arg = 0,
                                 int eval_metric_code = 0,
                                 uint64_t seed = 1729,
                                 const EncodedGrid* val_grid = nullptr,
                                 const Eigen::MatrixXd* val_psi_nn = nullptr,
                                 const Eigen::MatrixXd* val_u_oob = nullptr,
                                 const Eigen::MatrixXd* val_psi0 = nullptr,
                                 Eigen::MatrixXd* out_val_eta = nullptr) {
    reset();
    task = t_type;
    out_dim = std::max(1, out_d);
    Eigen::MatrixXd eta_oof = Eigen::MatrixXd::Zero(N, out_dim);
    if (out_val_eta && val_grid) *out_val_eta = Eigen::MatrixXd::Zero(val_grid->n_rows, out_dim);
    if (N < 60 || !y_raw || static_cast<int>(fold_of.size()) != N || k_folds < 2) return eta_oof;

    const bool use_mae = (task == TaskType::Regression && eval_metric_code == 4);
    const int k_use = (k_act > 0 && k_act <= k_folds) ? k_act : k_folds;

    // 1. Assemble full-modality feature layout (capped cleanly at <= 64 dims)
    int rem_cap = 64;
    // (a) Top supervised numeric features (up to 24)
    for (int k = 0; k < static_cast<int>(feat_order.size()) && static_cast<int>(raw_cols.size()) < 24; ++k) {
      int cj = feat_order[k];
      if (cj < 0 || cj >= static_cast<int>(grid_spec.cols.size()) || cj >= train_grid.n_cols) continue;
      if (grid_spec.cols[cj].is_constant || grid_spec.cols[cj].is_categorical) continue;
      raw_cols.push_back(cj);
    }
    rem_cap -= static_cast<int>(raw_cols.size());

    // (b) OOF/test categorical target encodings from anchor.disc_te (up to 20)
    if (disc_te && disc_te->n_te_cols > 0 && rem_cap > 0) {
      n_te_cols = std::min({disc_te->n_te_cols, 20, rem_cap});
      rem_cap -= n_te_cols;
    }

    // (c) CLARIS InductiveMCA for categorical co-association geometry (up to 6)
    if (rem_cap >= 2) {
      icl_mca.fit_transform(grid_spec, train_grid, std::min(6, rem_cap), 1.0f);
      if (icl_mca.active) rem_cap -= icl_mca.out_dim;
    }

    // (d) Cross-modal strictly full-OOF embeddings (psi_nn, u_oob, psi0)
    if (psi_nn && psi_nn->rows() == N && psi_nn->cols() > 0 && rem_cap > 0) {
      n_psi_nn_cols = std::min({static_cast<int>(psi_nn->cols()), 12, rem_cap});
      psi_nn_src = psi_src_arg;
      rem_cap -= n_psi_nn_cols;
    }
    if (u_oob && u_oob->rows() == N && u_oob->cols() > 0 && rem_cap > 0) {
      n_u_oob_cols = std::min({static_cast<int>(u_oob->cols()), 8, rem_cap});
      uses_u_oob = (n_u_oob_cols > 0);
      rem_cap -= n_u_oob_cols;
    }
    if (psi0 && psi0->rows() == N && psi0->cols() > 0 && rem_cap > 0) {
      n_psi0_cols = std::min({static_cast<int>(psi0->cols()), 8, rem_cap});
      uses_psi0 = (n_psi0_cols > 0);
      rem_cap -= n_psi0_cols;
    }

    Eigen::MatrixXf X_raw = build_features(train_grid, N, disc_te, true, psi_nn, u_oob, psi0, false);
    d_in = static_cast<int>(X_raw.cols());
    if (d_in < 2) {
      reset();
      return eta_oof;
    }

    // Standardize input coordinates on train_grid
    feat_mean = Eigen::VectorXf::Zero(d_in);
    feat_inv_std = Eigen::VectorXf::Ones(d_in);
    for (int j = 0; j < d_in; ++j) {
      const float* src = X_raw.col(j).data();
      double s = 0.0, ss = 0.0;
      for (int i = 0; i < N; ++i) {
        double v = static_cast<double>(src[i]);
        s += v;
        ss += v * v;
      }
      double mu = s / static_cast<double>(N);
      double var = std::max(0.0, ss / static_cast<double>(N) - mu * mu);
      double sd = std::sqrt(var);
      feat_mean(j) = static_cast<float>(mu);
      feat_inv_std(j) = (sd > 1e-5 && std::isfinite(sd)) ? static_cast<float>(1.0 / sd) : 1.0f;
      float* dst = X_raw.col(j).data();
      float fmu = feat_mean(j), fisd = feat_inv_std(j);
      for (int i = 0; i < N; ++i) dst[i] = math::soft_clip_f((dst[i] - fmu) * fisd, 5.0f);
    }

    // Choose compact smooth encoder dimensions
    n_heads = 4;
    d_k_head = (d_in <= 10) ? 6 : 8;
    d_k = n_heads * d_k_head;
    d_h = std::clamp(((2 * d_in + 7) / 8) * 8, 32, 64);

    // Precompute shared full-training support set for test-time inference
    const int M_full = std::min(N, std::max(64, max_support));
    std::vector<int> full_sup_idx;
    if (M_full == N) {
      full_sup_idx.resize(N);
      std::iota(full_sup_idx.begin(), full_sup_idx.end(), 0);
    } else {
      full_sup_idx = manifold::make_stratified_support_indices(
          N, M_full, fold_of, k_folds, y_raw, task, out_dim, seed + 19ULL);
    }
    n_support = static_cast<int>(full_sup_idx.size());
    X_sup.resize(n_support, d_in);
    y_sup.resize(n_support);
    for (int s = 0; s < n_support; ++s) {
      int r = full_sup_idx[s];
      X_sup.row(s) = X_raw.row(r);
      y_sup(s) = static_cast<float>(y_raw[r]);
    }

    // 2. Train K_act strictly fold-isolated heads in parallel (each fold is 100% deterministic internally!)
    heads.resize(k_use);
    std::vector<std::vector<int>> fold_va_rows(k_use);
    std::vector<Eigen::MatrixXd> fold_va_preds(k_use);
    for (int i = 0; i < N; ++i) {
      int f = fold_of[i];
      if (f >= 0 && f < k_use) fold_va_rows[f].push_back(i);
    }

    math::run_for_static(k_use, k_use >= 2, [&](int f) {
      std::vector<int> tr_rows;
      tr_rows.reserve(N);
      for (int i = 0; i < N; ++i) {
        if (fold_of[i] != f) tr_rows.push_back(i);
      }
      const std::vector<int>& va_rows = fold_va_rows[f];
      const int n_tr = static_cast<int>(tr_rows.size());
      const int n_va = static_cast<int>(va_rows.size());
      if (n_tr < 32 || n_va < 8) {
        heads[f].active = false;
        return;
      }

      // Compute fold-local target statistics (strictly from tr_rows!)
      double ym = 0.0, ys = 1.0, bin_p1 = 0.5;
      std::vector<float> lp;
      double sum_w = 0.0;
      for (int r : tr_rows) sum_w += sample_weight ? std::max(0.0, sample_weight[r]) : 1.0;
      sum_w = std::max(1e-12, sum_w);
      if (task == TaskType::Regression) {
        double s = 0.0;
        for (int r : tr_rows) s += (sample_weight ? sample_weight[r] : 1.0) * y_raw[r];
        ym = s / sum_w;
        double ss = 0.0;
        for (int r : tr_rows) {
          double d = y_raw[r] - ym;
          ss += (sample_weight ? sample_weight[r] : 1.0) * d * d;
        }
        ys = std::sqrt(ss / std::max(1.0, sum_w - 1.0));
        if (!std::isfinite(ys) || ys < 1e-8) ys = 1.0;
      } else if (task == TaskType::Binary) {
        double pos = 0.0;
        for (int r : tr_rows) {
          if (y_raw[r] > 0.5) pos += (sample_weight ? sample_weight[r] : 1.0);
        }
        bin_p1 = (pos + 1.0) / (sum_w + 2.0);
      } else {
        std::vector<double> cnt(out_dim, 1.0);
        for (int r : tr_rows) {
          int c = std::clamp(static_cast<int>(std::llround(y_raw[r])), 0, out_dim - 1);
          cnt[c] += (sample_weight ? sample_weight[r] : 1.0);
        }
        double tot = sum_w + static_cast<double>(out_dim);
        lp.resize(out_dim);
        double ml = 0.0;
        for (int c = 0; c < out_dim; ++c) {
          lp[c] = static_cast<float>(std::log(cnt[c] / tot));
          ml += lp[c];
        }
        ml /= static_cast<double>(out_dim);
        for (int c = 0; c < out_dim; ++c) lp[c] -= static_cast<float>(ml);
      }

      FoldHead fh;
      init_head(fh, task, out_dim, d_in, d_h, d_k, n_heads, ym, ys, lp, bin_p1,
                seed + 7919ULL * static_cast<uint64_t>(f + 1));

      // Build fold-local evaluation support set S_f (subset of tr_rows, size <= max_support)
      const int M_ev = std::min(n_tr, std::max(64, max_support));
      std::vector<int> ev_sup_local;
      if (M_ev == n_tr) {
        ev_sup_local.resize(n_tr);
        std::iota(ev_sup_local.begin(), ev_sup_local.end(), 0);
      } else {
        std::vector<double> y_tr_loc(n_tr);
        std::vector<int> f_tr_loc(n_tr, 0);
        for (int i = 0; i < n_tr; ++i) {
          y_tr_loc[i] = y_raw[tr_rows[i]];
          f_tr_loc[i] = fold_of[tr_rows[i]];
        }
        ev_sup_local = manifold::make_stratified_support_indices(
            n_tr, M_ev, f_tr_loc, k_folds, y_tr_loc.data(), task, out_dim,
            seed + 313ULL * static_cast<uint64_t>(f + 1));
      }
      const int M_f = static_cast<int>(ev_sup_local.size());
      Eigen::MatrixXf X_sup_f(M_f, d_in);
      std::vector<float> y_sup_f(M_f);
      for (int s = 0; s < M_f; ++s) {
        int r = tr_rows[ev_sup_local[s]];
        X_sup_f.row(s) = X_raw.row(r);
        y_sup_f[s] = static_cast<float>(y_raw[r]);
      }

      // Deterministic stratified validation monitor subset (up to 2048 rows for fast early stopping)
      const int n_mon = std::min(n_va, 2048);
      std::vector<int> mon_rows(n_mon);
      for (int i = 0; i < n_mon; ++i) {
        int pos = (n_mon == n_va) ? i : static_cast<int>((static_cast<int64_t>(i) * n_va) / n_mon);
        mon_rows[i] = va_rows[pos];
      }
      Eigen::MatrixXf X_mon(n_mon, d_in);
      std::vector<double> y_mon(n_mon), w_mon;
      if (sample_weight) w_mon.resize(n_mon);
      for (int i = 0; i < n_mon; ++i) {
        int r = mon_rows[i];
        X_mon.row(i) = X_raw.row(r);
        y_mon[i] = y_raw[r];
        if (sample_weight) w_mon[i] = sample_weight[r];
      }
      const double* wm_ptr = sample_weight ? w_mon.data() : nullptr;

      math::TSRefContext mon_ts_ctx;
      if (use_ts && task != TaskType::Regression) {
        mon_ts_ctx.init(task, n_mon, out_dim, y_mon.data(), 1.0, wm_ptr);
      }

      auto eval_mon_loss = [&](const FoldHead& cand_fh) -> double {
        Eigen::MatrixXf Ks_tmp, Vs_tmp;
        encode_keys(cand_fh, X_sup_f, n_heads, d_k_head, Ks_tmp, nullptr);
        build_v_sup(cand_fh, task, out_dim, y_sup_f.data(), M_f, Vs_tmp);
        Eigen::MatrixXd p_mon;
        eval_head_on_queries(cand_fh, task, out_dim, n_heads, d_k_head, X_mon, Ks_tmp, Vs_tmp, p_mon, false);
        if (use_mae) {
          double s = 0.0, ws = 0.0;
          for (int i = 0; i < n_mon; ++i) {
            double wi = wm_ptr ? std::max(0.0, wm_ptr[i]) : 1.0;
            s += wi * std::abs(y_mon[i] - p_mon(i, 0));
            ws += wi;
          }
          return s / std::max(1e-12, ws);
        }
        if (use_ts && task != TaskType::Regression) {
          double beta_o = 1.0;
          return math::compute_ts_refinement(task, n_mon, out_dim, p_mon.data(), y_mon.data(),
                                             1.0, &beta_o, &mon_ts_ctx, nullptr, nullptr, wm_ptr);
        }
        return math::compute_task_loss_from_eta(task, n_mon, out_dim, p_mon.data(), y_mon.data(), wm_ptr);
      };

      // Smoothly adaptive batch, context, and epoch schedule (zero hard cliffs)
      const double u_n = std::clamp(std::log(std::max(64.0, static_cast<double>(n_tr)) / 64.0) /
                                    std::log(100000.0 / 64.0), 0.0, 1.0);
      const int B = std::clamp(((static_cast<int>(std::lround(64.0 + 192.0 * u_n)) + 31) / 32) * 32,
                               32, std::min(256, n_tr));
      const int M_b = std::min(n_tr, std::max(64, std::min(512, 2 * B)));
      const int steps_per_ep = std::clamp((n_tr + B - 1) / B, 4, 24);
      const int max_epochs = static_cast<int>(std::lround(48.0 - 16.0 * u_n)); // 48 small -> 32 large
      const float lr_max = 7.5e-3f;
      const float lr_min = 4.0e-4f;
      const float wd_enc = static_cast<float>(0.02 + 0.04 * (1.0 - u_n));
      const float wd_wv = static_cast<float>(0.06 + 0.08 * (1.0 - u_n));

      FoldHead best_fh = fh;
      double best_val = eval_mon_loss(fh);
      int bad_checks = 0;
      const int patience_checks = 7; // 14 epochs

      AdamState adam;
      adam.init(fh);
      HeadGrads grads;
      std::mt19937_64 rng(seed + 104729ULL * static_cast<uint64_t>(f + 1));

      std::vector<int> q_perm(n_tr), s_perm(n_tr);
      std::iota(q_perm.begin(), q_perm.end(), 0);
      std::iota(s_perm.begin(), s_perm.end(), 0);

      Eigen::MatrixXf X_qb(B, d_in), X_sb(M_b, d_in);
      std::vector<float> y_qb(B), w_qb(B, 1.0f), y_sb(M_b);
      std::vector<int> q_ids(B), s_ids(M_b);

      int q_cursor = n_tr;
      int s_cursor = n_tr;
      const int total_steps = max_epochs * steps_per_ep;
      int cur_step = 0;

      for (int ep = 1; ep <= max_epochs; ++ep) {
        for (int st = 0; st < steps_per_ep; ++st) {
          if (q_cursor + B > n_tr) {
            std::shuffle(q_perm.begin(), q_perm.end(), rng);
            q_cursor = 0;
          }
          if (M_b < n_tr && s_cursor + M_b > n_tr) {
            std::shuffle(s_perm.begin(), s_perm.end(), rng);
            s_cursor = 0;
          }
          for (int q = 0; q < B; ++q) {
            int r = tr_rows[q_perm[q_cursor + q]];
            X_qb.row(q) = X_raw.row(r);
            y_qb[q] = static_cast<float>(y_raw[r]);
            w_qb[q] = sample_weight ? static_cast<float>(sample_weight[r]) : 1.0f;
            q_ids[q] = r;
          }
          q_cursor += B;

          const int s_off = (M_b < n_tr) ? s_cursor : 0;
          for (int s = 0; s < M_b; ++s) {
            int r = tr_rows[(M_b < n_tr) ? s_perm[s_off + s] : s];
            X_sb.row(s) = X_raw.row(r);
            y_sb[s] = static_cast<float>(y_raw[r]);
            s_ids[s] = r;
          }
          if (M_b < n_tr) s_cursor += M_b;

          float prog = static_cast<float>(cur_step) / static_cast<float>(std::max(1, total_steps - 1));
          float lr = lr_min + 0.5f * (lr_max - lr_min) * (1.0f + std::cos(3.1415926535f * prog));
          forward_backward_batch(fh, task, out_dim, n_heads, d_k_head, use_mae,
                                 X_qb, y_qb.data(), sample_weight ? w_qb.data() : nullptr, q_ids.data(),
                                 X_sb, y_sb.data(), s_ids.data(), &grads, nullptr);
          adamw_step(fh, grads, adam, lr, wd_enc, wd_wv);
          ++cur_step;
        }

        if ((ep % 2 == 0) || ep == max_epochs) {
          double vl = eval_mon_loss(fh);
          if (std::isfinite(vl) && vl < best_val - std::max(1e-12, 1e-5 * std::abs(best_val))) {
            best_val = vl;
            best_fh = fh;
            bad_checks = 0;
          } else {
            ++bad_checks;
            if (bad_checks >= patience_checks) break;
          }
        }
      }

      heads[f] = std::move(best_fh);
      // Compute strictly OOF predictions for ALL va_rows of fold f using best checkpoint
      Eigen::MatrixXf X_va_full(n_va, d_in);
      for (int i = 0; i < n_va; ++i) X_va_full.row(i) = X_raw.row(va_rows[i]);
      Eigen::MatrixXf Ks_best, Vs_best;
      encode_keys(heads[f], X_sup_f, n_heads, d_k_head, Ks_best, nullptr);
      build_v_sup(heads[f], task, out_dim, y_sup_f.data(), M_f, Vs_best);
      eval_head_on_queries(heads[f], task, out_dim, n_heads, d_k_head,
                           X_va_full, Ks_best, Vs_best, fold_va_preds[f], false);
    });

    int n_act_heads = 0;
    for (int f = 0; f < k_use; ++f) {
      if (heads[f].active) ++n_act_heads;
    }
    if (n_act_heads == 0) {
      reset();
      return eta_oof;
    }

    active = true;
    for (int f = 0; f < k_use; ++f) {
      if (!heads[f].active) continue;
      const auto& vr = fold_va_rows[f];
      const auto& vp = fold_va_preds[f];
      for (size_t i = 0; i < vr.size(); ++i) {
        eta_oof.row(vr[i]) = vp.row(static_cast<Eigen::Index>(i));
      }
    }

    // Fill inactive-fold rows (when multi-fidelity k_act < k_folds) cleanly
    if (k_use < k_folds) {
      Eigen::MatrixXd full_pred = predict_eta_from_features(X_raw, true);
      for (int i = 0; i < N; ++i) {
        if (fold_of[i] >= k_use || !eta_oof.row(i).allFinite()) {
          eta_oof.row(i) = full_pred.row(i);
        }
      }
    }

    if (out_val_eta && val_grid && val_grid->n_rows > 0) {
      *out_val_eta = predict_eta(*val_grid, val_grid->n_rows, disc_te, val_psi_nn, val_u_oob, val_psi0);
    }
    return eta_oof;
  }

  Eigen::MatrixXd predict_eta_from_features(const Eigen::MatrixXf& X_q, bool allow_par = true) const {
    const int Nq = static_cast<int>(X_q.rows());
    Eigen::MatrixXd out = Eigen::MatrixXd::Zero(Nq, out_dim);
    if (!active || Nq <= 0 || n_support <= 0 || heads.empty()) return out;

    int n_act = 0;
    for (const auto& fh : heads) {
      if (fh.active) ++n_act;
    }
    if (n_act <= 0) return out;

    const double inv_n = 1.0 / static_cast<double>(n_act);
    for (const auto& fh : heads) {
      if (!fh.active) continue;
      Eigen::MatrixXf K_s, V_s;
      encode_keys(fh, X_sup, n_heads, d_k_head, K_s, nullptr);
      build_v_sup(fh, task, out_dim, y_sup.data(), n_support, V_s);
      Eigen::MatrixXd p_f;
      eval_head_on_queries(fh, task, out_dim, n_heads, d_k_head, X_q, K_s, V_s, p_f, allow_par);
      out.noalias() += inv_n * p_f;
    }
    return out;
  }

  Eigen::MatrixXd predict_eta(const EncodedGrid& grid,
                              int N,
                              const DiscreteTargetEncoder* disc_te,
                              const Eigen::MatrixXd* psi_nn,
                              const Eigen::MatrixXd* u_oob,
                              const Eigen::MatrixXd* psi0) const {
    if (!active || N <= 0) return Eigen::MatrixXd::Zero(std::max(0, N), out_dim);
    if (legacy_residual_mode) {
      return predict_delta_legacy(grid, N, psi_nn, u_oob, psi0);
    }
    Eigen::MatrixXf X_q = build_features(grid, N, disc_te, false, psi_nn, u_oob, psi0, true);
    if (X_q.cols() != d_in) return Eigen::MatrixXd::Zero(N, out_dim);
    return predict_eta_from_features(X_q, true);
  }

  // Backward-compatible inference for deserialized TWV1 v14 legacy residual WeaveICL blobs
  Eigen::MatrixXd predict_delta_legacy(const EncodedGrid& grid,
                                       int N,
                                       const Eigen::MatrixXd* psi_nn,
                                       const Eigen::MatrixXd* u_oob,
                                       const Eigen::MatrixXd* psi0) const {
    Eigen::MatrixXd out = Eigen::MatrixXd::Zero(N, out_dim);
    if (!active || !legacy_residual_mode || n_support <= 0 || N <= 0 || alpha_scale <= 0.0f) return out;

    std::vector<Eigen::MatrixXf> blocks;
    auto push_view = [&](const Eigen::MatrixXd* M, int max_c, float wt) {
      if (!M || M->rows() != N || M->cols() <= 0 || wt <= 0.0f) return;
      int nc = std::min(static_cast<int>(M->cols()), max_c);
      Eigen::MatrixXf B(N, nc);
      for (int j = 0; j < nc; ++j) {
        const double* src = M->col(j).data();
        float* dst = B.col(j).data();
        for (int i = 0; i < N; ++i) {
          dst[i] = std::isfinite(src[i]) ? math::soft_clip_f(static_cast<float>(src[i]), 5.0f) : 0.0f;
        }
      }
      for (int i = 0; i < N; ++i) {
        float n2 = B.row(i).squaredNorm();
        float sc = (n2 > 1e-8f) ? (wt / std::sqrt(n2)) : 0.0f;
        B.row(i) *= sc;
      }
      blocks.push_back(std::move(B));
    };
    push_view(psi_nn, 16, static_cast<float>(v_w[0]));
    push_view(u_oob, 16, static_cast<float>(v_w[1]));
    push_view(psi0, 24, static_cast<float>(v_w[2]));
    if (!raw_cols.empty()) {
      int nr = static_cast<int>(raw_cols.size());
      Eigen::MatrixXf R(N, nr);
      for (int k = 0; k < nr; ++k) {
        int cj = raw_cols[k];
        float wk = (k < static_cast<int>(raw_weights.size())) ? raw_weights[k] : 1.0f;
        if (cj >= 0 && cj < grid.n_cols) {
          const uint8_t* bc = grid.bin_col(cj);
          const float* zc = grid.z_soft.col(cj).data();
          float* dst = R.col(k).data();
          for (int i = 0; i < N; ++i) {
            dst[i] = (bc[i] == kMissingBin) ? 0.0f : (wk * math::soft_clip_f(zc[i], 4.5f));
          }
        } else {
          R.col(k).setZero();
        }
      }
      for (int i = 0; i < N; ++i) {
        float n2 = R.row(i).squaredNorm();
        float sc = (n2 > 1e-8f) ? (0.55f / std::sqrt(n2)) : 0.0f;
        R.row(i) *= sc;
      }
      blocks.push_back(std::move(R));
    }
    int dt = 0;
    for (const auto& b : blocks) dt += static_cast<int>(b.cols());
    if (dt != d_desc) return out;
    Eigen::MatrixXf Xq(N, dt);
    int off = 0;
    for (const auto& b : blocks) {
      Xq.middleCols(off, b.cols()) = b;
      off += static_cast<int>(b.cols());
    }
    for (int i = 0; i < N; ++i) {
      float n2 = Xq.row(i).squaredNorm();
      if (n2 > 1e-8f) Xq.row(i) *= (1.0f / std::sqrt(n2));
    }

    const float t_mult[3] = {0.5f, 1.0f, 2.0f};
    const int k_zm = std::min(16, std::max(2, n_support - 1));
    constexpr int kQBlk = 256;
    const int n_qblk = (N + kQBlk - 1) / kQBlk;
    math::run_for_static(n_qblk, n_qblk >= 2, [&](int qb) {
      const int q0 = qb * kQBlk;
      const int qn = std::min(kQBlk, N - q0);
      Eigen::MatrixXf Sq = Xq.middleRows(q0, qn) * K_sup.transpose();
      std::vector<float> qd(n_support), wv(n_support);
      std::vector<double> acc_heap;
      for (int qi = 0; qi < qn; ++qi) {
        const int r = q0 + qi;
        for (int s = 0; s < n_support; ++s) {
          qd[s] = std::sqrt(std::max(0.0f, 2.0f - 2.0f * Sq(qi, s)));
        }
        std::nth_element(qd.begin(), qd.begin() + k_zm, qd.end());
        float sig_q = std::clamp(qd[k_zm], 0.08f, 2.5f);
        double acc_r[64] = {};
        double* acc = (out_dim <= 64) ? acc_r : (acc_heap.assign(out_dim, 0.0), acc_heap.data());
        for (int h = 0; h < 3; ++h) {
          float w_sum = 0.0f, w2_sum = 0.0f;
          for (int s = 0; s < n_support; ++s) {
            float d2 = std::max(0.0f, 2.0f - 2.0f * Sq(qi, s));
            float denom = std::max(1e-4f, t_mult[h] * t_mult[h] * sig_q * sigma_sup(s));
            float e = -0.5f * d2 / denom;
            if (e > -18.0f) {
              float w = std::exp(e);
              wv[s] = w;
              w_sum += w;
              w2_sum += w * w;
            } else {
              wv[s] = 0.0f;
            }
          }
          if (w_sum <= 1e-9f) continue;
          float neff = (w_sum * w_sum) / std::max(1e-18f, w2_sum);
          float shrink = neff / (neff + neff_tau);
          float sc = alpha_scale * temp_w[h] * shrink / w_sum;
          for (int s = 0; s < n_support; ++s) {
            if (wv[s] <= 0.0f) continue;
            float ws = wv[s] * sc;
            for (int c = 0; c < out_dim; ++c) acc[c] += static_cast<double>(ws * R_sup(s, c));
          }
        }
        for (int c = 0; c < out_dim; ++c) out(r, c) = acc[c];
      }
    });
    return out;
  }
};

} // namespace tabweave

#endif // TABWEAVE_WEAVE_ICL_HPP

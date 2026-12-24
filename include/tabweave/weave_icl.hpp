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

    // Centroids (K x D)
    Eigen::MatrixXf cen = Eigen::MatrixXf::Zero(K, D);
    for (int i = 0; i < N; ++i) {
      cen.row(lab[i]) += X_sub.row(i);
    }
    for (int k = 0; k < K; ++k) cen.row(k) /= static_cast<float>(cnt[k]);

    // Fast centroid-based silhouette & normalized LOO margin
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

// WeaveICL: Multi-space Zelnik-Manor self-tuning 3-head fp32 attention residual retrieval.
// Fuses L2-normalized [psi_nn, u_oob, psi0, Sarle-bimodality-weighted z_soft] and retrieves
// fold-masked Step-3 OOF residuals with N_eff density shrinkage.
struct WeaveICL {
  bool active = false;
  int out_dim = 1;
  int d_desc = 0;
  int n_support = 0;
  int psi_nn_src = 0;
  bool uses_u_oob = false;
  bool uses_psi0 = false;
  float neff_tau = 4.0f;
  float temp_w[3] = {0.5f, 0.35f, 0.15f};
  float alpha_scale = 0.0f;
  double v_w[3] = {0.40, 0.35, 0.25}; // [psi_nn, u_oob, psi0/z_soft]
  int n_raw_cols = 0;
  std::vector<int> raw_cols;
  std::vector<float> raw_weights; // CLARIS Sarle bimodality feature weights

  // Serialized compact float32 support index
  Eigen::MatrixXf K_sup;      // n_support x d_desc (L2-normalized)
  Eigen::VectorXf sigma_sup;  // n_support (Zelnik-Manor self-tuning local scale)
  Eigen::MatrixXf R_sup;      // n_support x out_dim (Step-3 residuals)

  void reset() {
    active = false;
    d_desc = 0;
    n_support = 0;
    psi_nn_src = 0;
    uses_u_oob = false;
    uses_psi0 = false;
    alpha_scale = 0.0f;
    raw_cols.clear();
    raw_weights.clear();
    K_sup.resize(0, 0);
    sigma_sup.resize(0);
    R_sup.resize(0, 0);
  }

  Eigen::MatrixXf build_descriptor(const EncodedGrid& grid,
                                   int N,
                                   const Eigen::MatrixXd* psi_nn,
                                   const Eigen::MatrixXd* u_oob,
                                   const Eigen::MatrixXd* psi0) const {
    if (N <= 0) return Eigen::MatrixXf(0, 0);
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
      // L2-normalize each row of the view so every view contributes comparably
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
    if (dt <= 0) return Eigen::MatrixXf(N, 0);
    Eigen::MatrixXf X(N, dt);
    int off = 0;
    for (const auto& b : blocks) {
      X.middleCols(off, b.cols()) = b;
      off += static_cast<int>(b.cols());
    }
    // Global unit-sphere normalization for fp32 sgemm cosine distances
    for (int i = 0; i < N; ++i) {
      float n2 = X.row(i).squaredNorm();
      if (n2 > 1e-8f) X.row(i) *= (1.0f / std::sqrt(n2));
    }
    return X;
  }

  Eigen::MatrixXd fit_and_oof(const DualFeatureGrid& grid_spec,
                              const EncodedGrid& grid,
                              int N,
                              int out_d,
                              TaskType task,
                              const double* y_raw,
                              const Eigen::MatrixXd& base_eta,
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
                              const std::vector<double>* feat_imp = nullptr,
                              uint64_t seed = 1729) {
    reset();
    out_dim = std::max(1, out_d);
    Eigen::MatrixXd delta_oof = Eigen::MatrixXd::Zero(N, out_dim);
    if (N < 80 || !y_raw || base_eta.rows() != N || base_eta.cols() != out_dim) return delta_oof;

    psi_nn_src = (psi_nn && psi_nn->rows() == N && psi_nn->cols() > 0) ? psi_src_arg : 0;
    uses_u_oob = (u_oob && u_oob->rows() == N && u_oob->cols() > 0);
    uses_psi0 = (psi0 && psi0->rows() == N && psi0->cols() > 0);
    const bool use_mae = (task == TaskType::Regression && eval_metric_code == 4);

    // Pick top numeric features weighted by supervised importance * CLARIS Sarle bimodality
    const int k_raw_cap = std::min({static_cast<int>(feat_order.size()), grid.n_cols, 32});
    double max_imp = 0.0;
    if (feat_imp && !feat_imp->empty()) {
      for (int k = 0; k < k_raw_cap; ++k) {
        int cj = feat_order[k];
        if (cj < 0 || cj >= static_cast<int>(grid_spec.cols.size()) || cj >= static_cast<int>(feat_imp->size())) continue;
        if (grid_spec.cols[cj].is_constant || grid_spec.cols[cj].is_categorical) continue;
        max_imp = std::max(max_imp, (*feat_imp)[cj]);
      }
    }
    for (int k = 0; k < k_raw_cap; ++k) {
      int cj = feat_order[k];
      if (cj < 0 || cj >= static_cast<int>(grid_spec.cols.size())) continue;
      if (grid_spec.cols[cj].is_constant || grid_spec.cols[cj].is_categorical) continue;
      const float* zc = grid.z_soft.col(cj).data();
      double m1 = 0.0, m2 = 0.0, m3 = 0.0, m4 = 0.0;
      const int ns = std::min(N, 2048);
      for (int si = 0; si < ns; ++si) {
        int r = (ns == N) ? si : static_cast<int>((static_cast<int64_t>(si) * N) / ns);
        m1 += zc[r];
      }
      m1 /= std::max(1, ns);
      for (int si = 0; si < ns; ++si) {
        int r = (ns == N) ? si : static_cast<int>((static_cast<int64_t>(si) * N) / ns);
        double d = zc[r] - m1;
        double d2 = d * d;
        m2 += d2; m3 += d2 * d; m4 += d2 * d2;
      }
      m2 /= std::max(1, ns);
      double sarle = 0.5;
      if (m2 > 1e-8) {
        double skew = (m3 / ns) / std::pow(m2, 1.5);
        double kurt = (m4 / ns) / (m2 * m2);
        sarle = (skew * skew + 1.0) / std::max(1.2, kurt);
      }
      double rel_imp = (feat_imp && cj < static_cast<int>(feat_imp->size()) && max_imp > 1e-12)
                           ? std::clamp((*feat_imp)[cj] / max_imp, 0.02, 1.0)
                           : (1.0 / (1.0 + 0.55 * static_cast<double>(k)));
      float wt = static_cast<float>(std::sqrt(rel_imp * std::clamp(0.6 + sarle, 0.5, 2.5)));
      raw_cols.push_back(cj);
      raw_weights.push_back(wt);
    }
    n_raw_cols = static_cast<int>(raw_cols.size());

    Eigen::MatrixXf X_all = build_descriptor(grid, N, psi_nn, u_oob, psi0);
    if (X_all.cols() < 2) { reset(); return delta_oof; }
    d_desc = static_cast<int>(X_all.cols());

    // Step-3 working residuals (Newton pseudo-residuals for classification, y - eta for regression)
    Eigen::MatrixXf R_all(N, out_dim);
    double y_std = 1.0;
    if (task == TaskType::Regression) {
      double s2 = 0.0, s_abs = 0.0;
      for (int i = 0; i < N; ++i) {
        double d = y_raw[i] - base_eta(i, 0);
        s2 += d * d;
        s_abs += std::abs(d);
      }
      y_std = std::max(1e-6, std::sqrt(s2 / std::max(1, N)));
      double r_clip = use_mae ? std::max(1e-4, 3.0 * (s_abs / std::max(1, N))) : (1e30);
      for (int i = 0; i < N; ++i) {
        double d = y_raw[i] - base_eta(i, 0);
        if (use_mae) d = std::clamp(d, -r_clip, r_clip);
        R_all(i, 0) = static_cast<float>(d);
      }
    } else if (task == TaskType::Binary) {
      for (int i = 0; i < N; ++i) {
        double p = 1.0 / (1.0 + std::exp(-std::clamp(base_eta(i, 0), -25.0, 25.0)));
        double h = std::max(0.05, p * (1.0 - p));
        double g = ((y_raw[i] > 0.5) ? 1.0 : 0.0) - p;
        R_all(i, 0) = static_cast<float>(std::clamp(g / h, -4.0, 4.0));
      }
    } else {
      std::vector<double> pr(out_dim);
      for (int i = 0; i < N; ++i) {
        int cls = std::clamp(static_cast<int>(std::llround(y_raw[i])), 0, out_dim - 1);
        double mx = base_eta.row(i).maxCoeff();
        double se = 0.0;
        for (int c = 0; c < out_dim; ++c) {
          pr[c] = std::exp(std::clamp(base_eta(i, c) - mx, -50.0, 0.0));
          se += pr[c];
        }
        double inv_se = 1.0 / std::max(1e-30, se);
        for (int c = 0; c < out_dim; ++c) {
          double pc = pr[c] * inv_se;
          double g = ((c == cls) ? 1.0 : 0.0) - pc;
          double h = std::max(0.08, pc * (1.0 - pc));
          R_all(i, c) = static_cast<float>(std::clamp(g / h, -3.5, 3.5));
        }
      }
    }

    // Fold-balanced, target-stratified deterministic support selection (M <= max_support)
    const int M = std::min(N, std::max(64, max_support));
    std::vector<int> sup_idx;
    if (M == N) {
      sup_idx.resize(N);
      std::iota(sup_idx.begin(), sup_idx.end(), 0);
    } else {
      sup_idx = manifold::make_stratified_support_indices(
          N, M, fold_of, std::max(2, k_folds), y_raw, task, out_dim, seed);
    }
    n_support = static_cast<int>(sup_idx.size());
    K_sup.resize(n_support, d_desc);
    R_sup.resize(n_support, out_dim);
    std::vector<int> sup_fold(n_support, 0);
    for (int s = 0; s < n_support; ++s) {
      int r = sup_idx[s];
      K_sup.row(s) = X_all.row(r);
      R_sup.row(s) = R_all.row(r);
      sup_fold[s] = (r < static_cast<int>(fold_of.size())) ? fold_of[r] : 0;
    }

    // Compute Zelnik-Manor self-tuning local scales sigma_s (distance to 16th support neighbor)
    const int k_zm = std::min(16, std::max(2, n_support - 1));
    Eigen::MatrixXf S_ss = K_sup * K_sup.transpose(); // fp32 sgemm!
    sigma_sup.resize(n_support);
    std::vector<float> dists(n_support);
    for (int s = 0; s < n_support; ++s) {
      for (int t = 0; t < n_support; ++t) {
        dists[t] = (t == s) ? 10.0f : std::sqrt(std::max(0.0f, 2.0f - 2.0f * S_ss(s, t)));
      }
      std::nth_element(dists.begin(), dists.begin() + k_zm, dists.end());
      sigma_sup(s) = std::clamp(dists[k_zm], 0.08f, 2.5f);
    }

    // Strictly fold-masked active-fold evaluation rows (query only ev_rows when k_act < k_folds)
    const int k_use = (k_act > 0 && k_act < k_folds) ? k_act : k_folds;
    std::vector<int> ev_rows;
    ev_rows.reserve(N);
    for (int i = 0; i < N; ++i) {
      if (i < static_cast<int>(fold_of.size()) && fold_of[i] < k_use) ev_rows.push_back(i);
    }
    const int Nev = static_cast<int>(ev_rows.size());
    if (Nev < 40) { reset(); return delta_oof; }

    Eigen::MatrixXf X_ev_buf;
    const Eigen::MatrixXf* X_q_ptr = &X_all;
    if (Nev != N) {
      X_ev_buf.resize(Nev, d_desc);
      for (int i = 0; i < Nev; ++i) X_ev_buf.row(i) = X_all.row(ev_rows[i]);
      X_q_ptr = &X_ev_buf;
    }

    // Multi-temperature {0.5, 1.0, 2.0} * sigma fold-masked attention retrieval in parallel deterministic chunks
    const float t_mult[3] = {0.5f, 1.0f, 2.0f};
    Eigen::MatrixXd raw_oof = Eigen::MatrixXd::Zero(N, out_dim);
    constexpr int kQBlk = 512;
    const int n_qblk = (Nev + kQBlk - 1) / kQBlk;
    math::run_for_static(n_qblk, n_qblk >= 2, [&](int qb) {
      const int q0 = qb * kQBlk;
      const int qn = std::min(kQBlk, Nev - q0);
      Eigen::MatrixXf Sq = X_q_ptr->middleRows(q0, qn) * K_sup.transpose();
      std::vector<float> qd;
      qd.reserve(n_support);
      std::vector<float> wv(n_support, 0.0f);
      std::vector<double> acc_heap;
      for (int qi = 0; qi < qn; ++qi) {
        const int r = ev_rows[q0 + qi];
        const int rf = (r < static_cast<int>(fold_of.size())) ? fold_of[r] : -1;
        qd.clear();
        for (int s = 0; s < n_support; ++s) {
          if (sup_fold[s] == rf || sup_idx[s] == r) continue;
          qd.push_back(std::sqrt(std::max(0.0f, 2.0f - 2.0f * Sq(qi, s))));
        }
        if (static_cast<int>(qd.size()) < 4) continue;
        int km = std::min(k_zm, static_cast<int>(qd.size()) - 1);
        std::nth_element(qd.begin(), qd.begin() + km, qd.end());
        float sig_q = std::clamp(qd[km], 0.08f, 2.5f);

        double acc_r[64] = {};
        double* acc = (out_dim <= 64) ? acc_r : (acc_heap.assign(out_dim, 0.0), acc_heap.data());
        for (int h = 0; h < 3; ++h) {
          float w_sum = 0.0f, w2_sum = 0.0f;
          for (int s = 0; s < n_support; ++s) {
            if (sup_fold[s] == rf || sup_idx[s] == r) {
              wv[s] = 0.0f;
              continue;
            }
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
          float sc = temp_w[h] * shrink / w_sum;
          for (int s = 0; s < n_support; ++s) {
            if (wv[s] <= 0.0f) continue;
            float ws = wv[s] * sc;
            for (int c = 0; c < out_dim; ++c) acc[c] += static_cast<double>(ws * R_sup(s, c));
          }
        }
        for (int c = 0; c < out_dim; ++c) raw_oof(r, c) = acc[c];
      }
    });

    // Strictly fold-masked OOF gating over alpha grid

    Eigen::MatrixXd ev_base(Nev, out_dim), ev_d(Nev, out_dim);
    std::vector<double> ev_y(Nev), ev_w;
    for (int i = 0; i < Nev; ++i) {
      int r = ev_rows[i];
      ev_base.row(i) = base_eta.row(r);
      ev_d.row(i) = raw_oof.row(r);
      ev_y[i] = y_raw[r];
    }
    if (sample_weight) {
      ev_w.resize(Nev);
      for (int i = 0; i < Nev; ++i) ev_w[i] = sample_weight[ev_rows[i]];
    }
    const double* ew = sample_weight ? ev_w.data() : nullptr;

    auto eval_mae_loss = [&](const Eigen::MatrixXd& eta_m) -> double {
      double s = 0.0, ws = 0.0;
      for (int i = 0; i < Nev; ++i) {
        double wi = ew ? std::max(0.0, ew[i]) : 1.0;
        s += wi * std::abs(ev_y[i] - eta_m(i, 0));
        ws += wi;
      }
      return (ws > 1e-12) ? (s / ws) : 0.0;
    };

    double b0 = 1.0;
    double l0 = use_mae
                    ? eval_mae_loss(ev_base)
                    : (use_ts ? math::compute_ts_refinement(task, Nev, out_dim, ev_base.data(), ev_y.data(), 1.0, &b0, nullptr, nullptr, nullptr, ew)
                              : math::compute_task_loss_from_eta(task, Nev, out_dim, ev_base.data(), ev_y.data(), ew));
    double best_l = l0;
    double best_a = 0.0;
    const double t_req = (Nev < 1000) ? 1.85 : 1.50;
    const double a_grid[7] = {0.06, 0.12, 0.22, 0.35, 0.50, 0.72, 0.92};
    for (double a : a_grid) {
      Eigen::MatrixXd cand = ev_base + a * ev_d;
      double bc = 1.0;
      double lc = use_mae
                      ? eval_mae_loss(cand)
                      : (use_ts ? math::compute_ts_refinement(task, Nev, out_dim, cand.data(), ev_y.data(), 1.0, &bc, nullptr, nullptr, nullptr, ew)
                                : math::compute_task_loss_from_eta(task, Nev, out_dim, cand.data(), ev_y.data(), ew));
      if (!std::isfinite(lc) || lc >= best_l - std::max(1e-12, 1e-6 * std::abs(l0))) continue;
      if (use_mae) {
        double sw = 0.0, sd = 0.0, sd2 = 0.0;
        for (int i = 0; i < Nev; ++i) {
          double wi = ew ? std::max(0.0, ew[i]) : 1.0;
          double di = std::abs(ev_y[i] - ev_base(i, 0)) - std::abs(ev_y[i] - cand(i, 0));
          sw += wi; sd += wi * di; sd2 += wi * di * di;
        }
        double md = (sw > 1e-12) ? (sd / sw) : 0.0;
        double vd = std::max(0.0, (sw > 1e-12 ? (sd2 / sw) : 0.0) - md * md);
        double se = std::sqrt(vd / static_cast<double>(std::max(1, Nev)));
        double ts = (se > 1e-18) ? (md / se) : 0.0;
        if (md > 0.0 && ts >= t_req) {
          best_l = lc;
          best_a = a;
        }
      } else {
        auto pr = math::eval_paired_oof_improvement(task, Nev, out_dim, ev_base.data(), cand.data(), ev_y.data(), b0, bc, ew);
        if (pr.mean_d > 0.0 && pr.t_stat >= t_req) {
          best_l = lc;
          best_a = a;
        }
      }
    }
    (void)y_std;
    if (best_a > 0.0) {
      const double damp = (Nev < 400) ? 0.88 : ((Nev < 1000) ? 0.94 : 1.0);
      const double a_fin = best_a * damp;
      active = true;
      alpha_scale = static_cast<float>(a_fin);
      delta_oof = a_fin * raw_oof;
    } else {
      reset();
    }
    return delta_oof;
  }

  Eigen::MatrixXd predict_delta(const EncodedGrid& grid,
                                int N,
                                const Eigen::MatrixXd* psi_nn,
                                const Eigen::MatrixXd* u_oob,
                                const Eigen::MatrixXd* psi0) const {
    Eigen::MatrixXd out = Eigen::MatrixXd::Zero(N, out_dim);
    if (!active || n_support <= 0 || N <= 0 || alpha_scale <= 0.0f) return out;
    Eigen::MatrixXf Xq = build_descriptor(grid, N, psi_nn, u_oob, psi0);
    if (Xq.cols() != d_desc) return out;

    const int k_zm = std::min(16, std::max(2, n_support - 1));
    const float t_mult[3] = {0.5f, 1.0f, 2.0f};
    constexpr int kQBlk = 512;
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

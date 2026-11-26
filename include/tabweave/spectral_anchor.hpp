#ifndef TABWEAVE_SPECTRAL_ANCHOR_HPP
#define TABWEAVE_SPECTRAL_ANCHOR_HPP

#include "math_primitives.hpp"
#include "quantized_grid.hpp"
#include <Eigen/Dense>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace tabweave {

struct PairInteraction {
  int j1 = 0;
  int j2 = 0;
  double score = 0.0;
};

struct HingeSpec {
  int col = 0;
  float threshold = 0.0f;
  float sign = 1.0f;
  double scale = 1.0;
};

class SpectralAnchor {
public:
  TaskType task = TaskType::Regression;
  int n_cols = 0;
  int n_miss_cols = 0;
  int out_dim = 1;
  int n_poly = 0;
  int n_rff_pairs = 0;
  int p_total = 1;
  int latent_dim = 4;

  // Target normalization (for Regression)
  double y_mean = 0.0;
  double y_std = 1.0;
  std::vector<double> base_logits; // prior class logits (out_dim)

  // Feature screening & importance weights
  std::vector<double> feat_scores;
  std::vector<double> feat_bin_scores;
  std::vector<double> feat_spec_scores;
  Eigen::VectorXd eb_gate; // length n_cols
  DiscreteTargetEncoder disc_te;

  // Basis parameters
  std::vector<int> poly_cols;
  std::vector<int> rff_cols;        // active features entering ORF
  double sigma_bw = 1.0;
  Eigen::MatrixXf W_rff;            // rff_cols.size() x (2 * n_rff_pairs) (two scales)
  float rff_scale = 1.0f;
  std::vector<HingeSpec> hinges;
  std::vector<PairInteraction> pairs;

  // Basis column standardization (for non-intercept columns 0 .. p_total - 2)
  Eigen::VectorXd phi_mean;
  Eigen::VectorXd phi_inv_std;
  Eigen::VectorXd col_penalty_mult; // length p_total

  // Solved ridge / IRLS weights (p_total x out_dim)
  Eigen::MatrixXd W_anchor;
  double selected_lambda = 1.0;

  // Latent projection psi(X) = Phi_nl_and_raw * P_psi (standardized)
  bool use_anchor_in_latent = true;
  std::vector<int> latent_source_cols; // top active feature cols for latent coordinates
  Eigen::MatrixXd P_psi_gs;            // Gram-Schmidt orthogonalizer
  Eigen::VectorXd psi_mean;
  Eigen::VectorXd psi_inv_std;

  // Training out-of-sample logits (N x out_dim) and latent matrix (N x q)
  Eigen::MatrixXd train_in_sample_eta;
  Eigen::MatrixXd train_loo_eta;
  Eigen::MatrixXd train_psi;

  void clear_train_cache() {
    disc_te.clear_train_cache();
    train_in_sample_eta.resize(0, 0);
    train_loo_eta.resize(0, 0);
    train_psi.resize(0, 0);
  }

  // Build design matrix Phi(N, p_total) from EncodedGrid (last col is intercept = 1.0)
  Eigen::MatrixXd build_basis(const EncodedGrid& grid, bool apply_col_std = true,
                              bool use_train_oof = false) const {
    int N = grid.n_rows;
    Eigen::MatrixXd Phi(N, p_total);
    if (N <= 0) return Phi;

    const int off_lin = 0;
    const int off_miss = off_lin + n_cols;
    const int off_te = off_miss + n_miss_cols;
    const int n_te = disc_te.n_te_cols;
    const int off_poly = off_te + n_te;
    const int n_poly_here = static_cast<int>(poly_cols.size());
    const int off_rff = off_poly + 2 * n_poly_here;
    const int has_rff = (n_rff_pairs > 0 && !rff_cols.empty()) ? 1 : 0;
    const int k_freq = has_rff ? (2 * n_rff_pairs) : 0;
    const int off_hinge = off_rff + 2 * k_freq;
    const int n_hinge = static_cast<int>(hinges.size());
    const int off_pair = off_hinge + n_hinge;
    const int n_pair = static_cast<int>(pairs.size());

    // 1. Gated linear soft-clipped features
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_cols >= 4 && N >= 256)
#endif
    for (int j = 0; j < n_cols; ++j) {
      double g = eb_gate(j);
      const float* zc = grid.z_soft.col(j).data();
      double* dst = Phi.col(off_lin + j).data();
      for (int i = 0; i < N; ++i) {
        dst[i] = static_cast<double>(zc[i]) * g;
      }
    }

    // 2. Missingness indicators
    for (int m = 0; m < n_miss_cols; ++m) {
      const float* mc = grid.miss_ind.col(m).data();
      double* dst = Phi.col(off_miss + m).data();
      for (int i = 0; i < N; ++i) {
        dst[i] = static_cast<double>(mc[i]);
      }
    }

    // 2b. Out-of-fold Empirical-Bayes discrete target statistics
    if (n_te > 0) {
      Eigen::MatrixXf TE = disc_te.encode(grid, use_train_oof);
      for (int t = 0; t < n_te; ++t) {
        const float* tc = TE.col(t).data();
        double* dst = Phi.col(off_te + t).data();
        for (int i = 0; i < N; ++i) {
          dst[i] = static_cast<double>(tc[i]);
        }
      }
    }

    // 3. Smooth quadratic / cubic polynomials for top active features
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_poly_here >= 4 && N >= 256)
#endif
    for (int p = 0; p < n_poly_here; ++p) {
      int j = poly_cols[p];
      const float* zc = grid.z_soft.col(j).data();
      double g = eb_gate(j);
      double* dst2 = Phi.col(off_poly + 2 * p).data();
      double* dst3 = Phi.col(off_poly + 2 * p + 1).data();
      for (int i = 0; i < N; ++i) {
        double z = static_cast<double>(zc[i]) * g;
        dst2[i] = z * z - 1.0;
        dst3[i] = z * (z * z - 3.0) * 0.25;
      }
    }

    // 4. Multi-scale Orthogonal Random Fourier Features (ORF)
    if (has_rff) {
      int d_act = static_cast<int>(rff_cols.size());
      Eigen::MatrixXf X_act(N, d_act);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (d_act >= 4 && N >= 256)
#endif
      for (int u = 0; u < d_act; ++u) {
        int j = rff_cols[u];
        float g = static_cast<float>(eb_gate(j));
        const float* zc = grid.z_soft.col(j).data();
        float* dst = X_act.col(u).data();
        for (int i = 0; i < N; ++i) dst[i] = zc[i] * g;
      }
      Eigen::MatrixXf XW(N, k_freq);
      math::gemm_f32_raw(false, false, N, k_freq, d_act,
                         X_act.data(), N,
                         W_rff.data(), d_act,
                         XW.data(), N, 1.0f, 0.0f);
#ifdef _OPENMP
#pragma omp parallel if (k_freq >= 4 && N >= 256)
#endif
      {
        Eigen::MatrixXf cos_buf(N, 1), sin_buf(N, 1);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int k = 0; k < k_freq; ++k) {
          const float* in_col = XW.col(k).data();
          math::vcos_f32(N, in_col, cos_buf.data());
          math::vsin_f32(N, in_col, sin_buf.data());
          double* dst_c = Phi.col(off_rff + 2 * k).data();
          double* dst_s = Phi.col(off_rff + 2 * k + 1).data();
          for (int i = 0; i < N; ++i) {
            dst_c[i] = static_cast<double>(cos_buf(i, 0) * rff_scale);
            dst_s[i] = static_cast<double>(sin_buf(i, 0) * rff_scale);
          }
        }
      }
    }

    // 5. Quantile hinge basis functions
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_hinge >= 4 && N >= 256)
#endif
    for (int hi = 0; hi < n_hinge; ++hi) {
      const auto& hg = hinges[hi];
      const float* zc = grid.z_soft.col(hg.col).data();
      double* dst = Phi.col(off_hinge + hi).data();
      float thr = hg.threshold;
      float sgn = hg.sign;
      double sc = hg.scale;
      for (int i = 0; i < N; ++i) {
        float diff = (zc[i] - thr) * sgn;
        dst[i] = (diff > 0.0f) ? (static_cast<double>(diff) * sc) : 0.0;
      }
    }

    // 6. Screened pairwise bilinear interactions
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_pair >= 4 && N >= 256)
#endif
    for (int pi = 0; pi < n_pair; ++pi) {
      const auto& pr = pairs[pi];
      const float* z1 = grid.z_soft.col(pr.j1).data();
      const float* z2 = grid.z_soft.col(pr.j2).data();
      double* dst = Phi.col(off_pair + pi).data();
      for (int i = 0; i < N; ++i) {
        dst[i] = static_cast<double>(z1[i]) * static_cast<double>(z2[i]);
      }
    }

    // 7. Unpenalized intercept column
    Phi.col(p_total - 1).setOnes();

    if (apply_col_std && phi_mean.size() == p_total - 1 && phi_inv_std.size() == p_total - 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (p_total >= 8 && N >= 256)
#endif
      for (int c = 0; c < p_total - 1; ++c) {
        double m = phi_mean(c);
        double inv_s = phi_inv_std(c);
        double* dst = Phi.col(c).data();
        for (int i = 0; i < N; ++i) {
          dst[i] = (dst[i] - m) * inv_s;
        }
      }
    }
    return Phi;
  }

  // Build raw latent matrix (N x (1 + latent_source_cols.size()))
  Eigen::MatrixXd build_raw_latent_inputs(const EncodedGrid& grid, const Eigen::MatrixXd& eta_anchor) const {
    int N = grid.n_rows;
    int M = static_cast<int>(latent_source_cols.size());
    Eigen::MatrixXd raw = Eigen::MatrixXd::Zero(N, 1 + M);
    if (N <= 0) return raw;

    if (use_anchor_in_latent) {
      if (task == TaskType::Multiclass && out_dim > 1) {
        for (int i = 0; i < N; ++i) {
          double max_e = eta_anchor(i, 0);
          double second_e = -std::numeric_limits<double>::infinity();
          for (int c = 1; c < out_dim; ++c) {
            double v = eta_anchor(i, c);
            if (v > max_e) {
              second_e = max_e;
              max_e = v;
            } else if (v > second_e) {
              second_e = v;
            }
          }
          raw(i, 0) = max_e - second_e;
        }
      } else {
        double inv_ys = (task == TaskType::Regression && y_std > 1e-8) ? (1.0 / y_std) : 1.0;
        double ym = (task == TaskType::Regression) ? y_mean : 0.0;
        for (int i = 0; i < N; ++i) {
          raw(i, 0) = (eta_anchor(i, 0) - ym) * inv_ys;
        }
      }
    }

    for (int u = 0; u < M; ++u) {
      int j = latent_source_cols[u];
      const float* zc = grid.z_soft.col(j).data();
      for (int i = 0; i < N; ++i) {
        raw(i, 1 + u) = static_cast<double>(zc[i]);
      }
    }
    return raw;
  }

  // Extract standardized & signal-damped latent coordinates psi(X) in R^(N x latent_dim)
  Eigen::MatrixXd extract_latent(const EncodedGrid& grid, const Eigen::MatrixXd& eta_anchor) const {
    int N = grid.n_rows;
    int q = latent_dim;
    if (N <= 0 || q <= 0) return Eigen::MatrixXd::Zero(N, q);

    Eigen::MatrixXd raw = build_raw_latent_inputs(grid, eta_anchor);
    Eigen::MatrixXd psi = raw * P_psi_gs;
    for (int m = 0; m < q; ++m) {
      double mu = psi_mean(m);
      double inv_s = psi_inv_std(m);
      for (int i = 0; i < N; ++i) {
        psi(i, m) = math::soft_clip((psi(i, m) - mu) * inv_s, 6.0);
      }
    }
    return psi;
  }

  void fit(const DualFeatureGrid& feature_grid, const EncodedGrid& grid,
           const double* y_train, TaskType task_type, int num_classes, int seed = 42,
           bool use_ts_refinement = true) {
    task = task_type;
    n_cols = grid.n_cols;
    n_miss_cols = grid.n_miss_cols;
    out_dim = (task == TaskType::Multiclass) ? std::max(2, num_classes) : 1;
    sigma_bw = 1.0;
    selected_lambda = 0.0;
    y_mean = 0.0;
    y_std = 1.0;
    int N = grid.n_rows;

    // 1. Target stats & prior logits
    base_logits.assign(out_dim, 0.0);
    if (N <= 0 || n_cols <= 0) {
      p_total = 1;
      n_rff_pairs = 0;
      latent_dim = 0;
      use_anchor_in_latent = false;
      W_anchor = Eigen::MatrixXd::Zero(1, out_dim);
      train_in_sample_eta = Eigen::MatrixXd::Zero(std::max(0, N), out_dim);
      train_loo_eta = Eigen::MatrixXd::Zero(std::max(0, N), out_dim);
      train_psi = Eigen::MatrixXd::Zero(std::max(0, N), 0);
      feat_scores.assign(std::max(0, n_cols), 0.0);
      feat_bin_scores.assign(std::max(0, n_cols), 0.0);
      feat_spec_scores.assign(std::max(0, n_cols), 0.0);
      eb_gate = Eigen::VectorXd::Ones(std::max(0, n_cols));
      pairs.clear();
      return;
    }
    std::vector<double> y_work(N, 0.0);
    if (task == TaskType::Regression) {
      double s = 0.0;
      for (int i = 0; i < N; ++i) s += y_train[i];
      y_mean = (N > 0) ? (s / static_cast<double>(N)) : 0.0;
      double ss = 0.0;
      for (int i = 0; i < N; ++i) {
        double d = y_train[i] - y_mean;
        ss += d * d;
      }
      y_std = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
      if (!std::isfinite(y_std) || y_std < 1e-8) y_std = 1.0;
      for (int i = 0; i < N; ++i) y_work[i] = (y_train[i] - y_mean) / y_std;
    } else if (task == TaskType::Binary) {
      double pos = 0.0;
      for (int i = 0; i < N; ++i) {
        y_work[i] = (y_train[i] > 0.5) ? 1.0 : 0.0;
        pos += y_work[i];
      }
      double p0 = std::clamp((pos + 1.0) / (static_cast<double>(N) + 2.0), 1e-4, 1.0 - 1e-4);
      base_logits[0] = std::log(p0 / (1.0 - p0));
    } else {
      std::vector<double> counts(out_dim, 1.0);
      for (int i = 0; i < N; ++i) {
        int c = std::clamp(static_cast<int>(std::llround(y_train[i])), 0, out_dim - 1);
        y_work[i] = static_cast<double>(c);
        counts[c] += 1.0;
      }
      double tot = static_cast<double>(N) + static_cast<double>(out_dim);
      double mean_log = 0.0;
      for (int c = 0; c < out_dim; ++c) {
        base_logits[c] = std::log(counts[c] / tot);
        mean_log += base_logits[c];
      }
      mean_log /= static_cast<double>(out_dim);
      for (int c = 0; c < out_dim; ++c) base_logits[c] -= mean_log;
    }

    // 2. Shared fold assignment + Fast Feature, Discrete Target & 2D Interaction Screening
    int k_cv_anchor = (N >= 100000) ? 3 : std::clamp(5, 2, std::max(2, std::min(5, N / 4)));
    std::vector<int> shared_fold(N);
    if (N >= 50) {
      for (int i = 0; i < N; ++i) {
        uint64_t h = static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL;
        shared_fold[i] = static_cast<int>((h >> 32) % static_cast<uint64_t>(k_cv_anchor));
      }
    } else {
      for (int i = 0; i < N; ++i) shared_fold[i] = i % k_cv_anchor;
    }
    disc_te.fit(feature_grid, grid, y_work, task, out_dim, &shared_fold, k_cv_anchor);
    screen_features_and_pairs(feature_grid, grid, y_work, seed);

    // 3. Construct adaptive basis specs (poly, ORF, quantile hinges, interactions)
    build_basis_specs(feature_grid, grid, seed);

    // 4. Build unstandardized basis (using OOF discrete target stats) and standardize
    Eigen::MatrixXd Phi = build_basis(grid, false, true);
    phi_mean = Eigen::VectorXd::Zero(p_total - 1);
    phi_inv_std = Eigen::VectorXd::Ones(p_total - 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (p_total >= 8 && N >= 256)
#endif
    for (int c = 0; c < p_total - 1; ++c) {
      double m = Phi.col(c).mean();
      double ss = (Phi.col(c).array() - m).square().sum();
      double sd = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
      phi_mean(c) = m;
      phi_inv_std(c) = (sd > 1e-8 && std::isfinite(sd)) ? (1.0 / sd) : 1.0;
      Phi.col(c) = (Phi.col(c).array() - m) * phi_inv_std(c);
    }

    // 5. K-Fold OOF Ridge / IRLS Newton Solver using aligned fold partition
    solve_gcv_newton(Phi, y_work, use_ts_refinement, &shared_fold, k_cv_anchor);

    // 6. Build and calibrate latent space psi(X) from strictly OOF anchor logits
    fit_latent_projection(grid, train_loo_eta, &feature_grid, &y_work, nullptr);
  }

  Eigen::MatrixXd predict_eta(const EncodedGrid& grid) const {
    int N = grid.n_rows;
    if (N <= 0) return Eigen::MatrixXd(0, out_dim);
    Eigen::MatrixXd Phi = build_basis(grid, true, false);
    Eigen::MatrixXd eta = Eigen::MatrixXd::Zero(N, out_dim);
    const int P = static_cast<int>(Phi.cols());
    if (N > 0 && P > 0 && W_anchor.rows() == P && W_anchor.cols() >= out_dim) {
      math::gemm_f64_raw(false, false, N, out_dim, P, Phi.data(), N, W_anchor.data(), P, eta.data(), N, 1.0, 0.0);
    }
    if (task == TaskType::Regression) {
      for (int i = 0; i < N; ++i) {
        eta(i, 0) = eta(i, 0) * y_std + y_mean;
      }
    }
    return eta;
  }

private:
  void screen_features_and_pairs(const DualFeatureGrid& feature_grid, const EncodedGrid& grid,
                                 const std::vector<double>& y_work, int seed) {
    int N = grid.n_rows;
    feat_scores.assign(n_cols, 0.0);
    feat_bin_scores.assign(n_cols, 0.0);
    feat_spec_scores.assign(n_cols, 0.0);
    eb_gate = Eigen::VectorXd::Ones(n_cols);
    pairs.clear();

    if (n_cols <= 0 || N < 12) return;

    int N_s = std::min(N, 32768);
    double inv_Ns = 1.0 / static_cast<double>(N_s);
    std::vector<int> idx_s(N_s);
    for (int i = 0; i < N_s; ++i) {
      idx_s[i] = static_cast<int>((static_cast<int64_t>(i) * N) / N_s);
    }

    int K_t = (task == TaskType::Multiclass) ? std::min(out_dim, 16) : 1;
    Eigen::MatrixXd Y_s = Eigen::MatrixXd::Zero(N_s, K_t);
    std::vector<int> active_t;
    if (task == TaskType::Regression || task == TaskType::Binary) {
      for (int i = 0; i < N_s; ++i) Y_s(i, 0) = y_work[idx_s[i]];
      Y_s.col(0).array() -= Y_s.col(0).mean();
      double sd = std::sqrt(Y_s.col(0).squaredNorm() * inv_Ns);
      if (sd > 1e-12 && std::isfinite(sd)) {
        Y_s.col(0) /= sd;
        active_t.push_back(0);
      }
    } else {
      for (int i = 0; i < N_s; ++i) {
        int c = static_cast<int>(std::llround(y_work[idx_s[i]]));
        if (c >= 0 && c < K_t) Y_s(i, c) = 1.0;
      }
      for (int c = 0; c < K_t; ++c) {
        Y_s.col(c).array() -= Y_s.col(c).mean();
        double sd = std::sqrt(Y_s.col(c).squaredNorm() * inv_Ns);
        if (sd > 1e-12 && std::isfinite(sd)) {
          Y_s.col(c) /= sd;
          active_t.push_back(c);
        }
      }
    }
    if (active_t.empty()) return;

    int n_act = static_cast<int>(active_t.size());
    Eigen::MatrixXd Y_act(N_s, n_act);
    for (int ci = 0; ci < n_act; ++ci) Y_act.col(ci) = Y_s.col(active_t[ci]);

    Eigen::MatrixXd X_s(N_s, n_cols);
    for (int j = 0; j < n_cols; ++j) {
      const float* zc = grid.z_soft.col(j).data();
      double* dst = X_s.col(j).data();
      double mu_x = 0.0;
      for (int i = 0; i < N_s; ++i) {
        double v = static_cast<double>(zc[idx_s[i]]);
        dst[i] = v;
        mu_x += v;
      }
      mu_x *= inv_Ns;
      double ss_x = 0.0;
      for (int i = 0; i < N_s; ++i) {
        double d = dst[i] - mu_x;
        dst[i] = d;
        ss_x += d * d;
      }
      double sd_x = std::sqrt(ss_x * inv_Ns);
      if (sd_x > 1e-12 && std::isfinite(sd_x)) {
        double inv_sx = 1.0 / sd_x;
        for (int i = 0; i < N_s; ++i) dst[i] *= inv_sx;
      } else {
        std::fill(dst, dst + N_s, 0.0);
      }
    }

    Eigen::MatrixXd corr_mat = (X_s.transpose() * Y_act) * inv_Ns;
    std::vector<double> score_lin(n_cols, 0.0);
    double corr_floor = 1.5 * inv_Ns;
    for (int j = 0; j < n_cols; ++j) {
      double s = 0.0;
      for (int ci = 0; ci < n_act; ++ci) {
        double r = corr_mat(j, ci);
        s += std::max(0.0, r * r - corr_floor);
      }
      score_lin[j] = s / static_cast<double>(n_act);
    }

    int D_lin = std::min(n_cols, 48);
    std::vector<int> lin_order(n_cols);
    std::iota(lin_order.begin(), lin_order.end(), 0);
    std::partial_sort(lin_order.begin(), lin_order.begin() + D_lin, lin_order.end(),
                      [&](int a, int b) {
                        return (score_lin[a] != score_lin[b]) ? (score_lin[a] > score_lin[b]) : (a < b);
                      });
    Eigen::MatrixXd X_lin(N_s, D_lin);
    for (int u = 0; u < D_lin; ++u) X_lin.col(u) = X_s.col(lin_order[u]);
    Eigen::MatrixXd G_lin = (X_lin.transpose() * X_lin) * inv_Ns;
    for (int u = 0; u < D_lin; ++u) G_lin(u, u) += 0.05;
    Eigen::MatrixXd rhs_lin = (X_lin.transpose() * Y_act) * inv_Ns;
    Eigen::MatrixXd R_s = Y_act;
    Eigen::LDLT<Eigen::MatrixXd> ldlt_lin(G_lin);
    if (ldlt_lin.info() == Eigen::Success) {
      for (int ci = 0; ci < n_act; ++ci) {
        Eigen::VectorXd beta = ldlt_lin.solve(rhs_lin.col(ci));
        Eigen::VectorXd res = Y_act.col(ci) - X_lin * beta;
        res.array() -= res.mean();
        double sdr = std::sqrt(res.squaredNorm() * inv_Ns);
        if (sdr >= 1e-3 && std::isfinite(sdr)) R_s.col(ci) = res / sdr;
      }
    }

    const double reg_spec = 8.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_cols >= 2 && N_s >= 256)
#endif
    for (int j = 0; j < n_cols; ++j) {
      const double* xc = X_s.col(j).data();
      double sum_phi[7] = {};
      double G_raw[7][7] = {};
      Eigen::MatrixXd rhs(7, n_act);
      rhs.setZero();

      for (int i = 0; i < N_s; ++i) {
        double x = xc[i];
        double x2 = x * x - 1.0;
        double x3 = x * (x * x - 3.0) * 0.25;
        double p15 = 1.5 * x;
        double p30 = 3.0 * x;
        double phi[7] = {x, x2, x3, std::cos(p15), std::sin(p15), std::cos(p30), std::sin(p30)};
        for (int a = 0; a < 7; ++a) {
          sum_phi[a] += phi[a];
          for (int b = a; b < 7; ++b) G_raw[a][b] += phi[a] * phi[b];
        }
        for (int ci = 0; ci < n_act; ++ci) {
          double rv = R_s(i, ci);
          for (int a = 0; a < 7; ++a) rhs(a, ci) += phi[a] * rv;
        }
      }

      Eigen::Matrix<double, 7, 7> G_d;
      for (int a = 0; a < 7; ++a) {
        double ma = sum_phi[a] * inv_Ns;
        for (int b = a; b < 7; ++b) {
          double mb = sum_phi[b] * inv_Ns;
          double cov = G_raw[a][b] - static_cast<double>(N_s) * ma * mb;
          G_d(a, b) = cov;
          G_d(b, a) = cov;
        }
        G_d(a, a) += reg_spec;
      }
      Eigen::LLT<Eigen::Matrix<double, 7, 7>> llt(G_d);
      if (llt.info() == Eigen::Success) {
        double tr = 0.0;
        for (int k = 0; k < 7; ++k) {
          Eigen::Matrix<double, 7, 1> ek = Eigen::Matrix<double, 7, 1>::Zero();
          ek(k) = 1.0;
          tr += llt.solve(ek)(k);
        }
        double eff_df = std::max(0.0, 7.0 - reg_spec * tr);
        double null_thr = 1.5 * eff_df * inv_Ns;
        double r2_sum = 0.0;
        for (int ci = 0; ci < n_act; ++ci) {
          Eigen::Matrix<double, 7, 1> w = llt.solve(rhs.col(ci));
          r2_sum += w.dot(rhs.col(ci)) * inv_Ns;
        }
        feat_spec_scores[j] = std::max(0.0, r2_sum / static_cast<double>(n_act) - null_thr);
      }

      int nb_raw = std::max(1, feature_grid.cols[j].n_bins);
      int nb = std::min(nb_raw, 32);
      int total_slots = nb + 1;
      std::vector<int> cnt(total_slots, 0);
      Eigen::MatrixXd sum_y = Eigen::MatrixXd::Zero(total_slots, n_act);
      const uint8_t* bcol = grid.bin_col(j);
      for (int i = 0; i < N_s; ++i) {
        uint8_t b = bcol[idx_s[i]];
        int slot = (b == kMissingBin) ? nb : std::min(nb - 1, (static_cast<int>(b) * nb) / nb_raw);
        cnt[slot]++;
        for (int ci = 0; ci < n_act; ++ci) sum_y(slot, ci) += R_s(i, ci);
      }
      const double lam_bin = 6.0;
      double gain_b = 0.0;
      int active_slots = 0;
      for (int s = 0; s < total_slots; ++s) {
        if (cnt[s] > 0) {
          active_slots++;
          for (int ci = 0; ci < n_act; ++ci) {
            double sv = sum_y(s, ci);
            gain_b += (sv * sv) / (static_cast<double>(cnt[s]) + lam_bin);
          }
        }
      }
      double r2_bin = (gain_b * inv_Ns) / static_cast<double>(n_act);
      double bin_null = 1.5 * std::max(0, active_slots - 1) * inv_Ns;
      feat_bin_scores[j] = std::max(0.0, r2_bin - bin_null);
    }

    int D_pair = std::min(n_cols, 64);
    std::vector<int> pair_cand(n_cols);
    std::iota(pair_cand.begin(), pair_cand.end(), 0);
    if (n_cols > D_pair) {
      std::partial_sort(pair_cand.begin(), pair_cand.begin() + D_pair, pair_cand.end(),
                        [&](int a, int b) {
                          double sa = score_lin[a] + feat_spec_scores[a] + feat_bin_scores[a];
                          double sb = score_lin[b] + feat_spec_scores[b] + feat_bin_scores[b];
                          return (sa != sb) ? (sa > sb) : (a < b);
                        });
    }

    Eigen::MatrixXd X_pair(N_s, D_pair);
    for (int u = 0; u < D_pair; ++u) X_pair.col(u) = X_s.col(pair_cand[u]);

    double n_pairs_tested = std::max(1.0, 0.5 * D_pair * (D_pair - 1));
    double pair_floor = std::max(4.0, 2.2 * std::log(std::max(2.0, n_pairs_tested))) * inv_Ns;
    Eigen::MatrixXd pair_r2 = Eigen::MatrixXd::Zero(D_pair, D_pair);
    Eigen::MatrixXd XR(N_s, D_pair);
    Eigen::MatrixXd Ex2_uv(D_pair, D_pair);
    for (int u = 0; u < D_pair; ++u) {
      for (int v = u + 1; v < D_pair; ++v) {
        double ex2 = (X_pair.col(u).array() * X_pair.col(v).array()).square().mean();
        Ex2_uv(u, v) = std::max(1.0, std::isfinite(ex2) ? ex2 : 1.0);
      }
    }
    for (int ci = 0; ci < n_act; ++ci) {
      XR.array() = X_pair.array().colwise() * R_s.col(ci).array();
      Eigen::MatrixXd M = (X_pair.transpose() * XR) * inv_Ns;
      for (int u = 0; u < D_pair; ++u) {
        for (int v = u + 1; v < D_pair; ++v) {
          double mv = M(u, v);
          double r2_uv = (mv * mv) / Ex2_uv(u, v);
          double pr = std::max(0.0, r2_uv - pair_floor) / static_cast<double>(n_act);
          if (pr > 0.0) {
            pair_r2(u, v) += pr;
            pair_r2(v, u) += pr;
          }
        }
      }
    }

    std::vector<double> score_2d(n_cols, 0.0);
    for (int u = 0; u < D_pair; ++u) {
      score_2d[pair_cand[u]] = pair_r2.row(u).sum();
      for (int v = u + 1; v < D_pair; ++v) {
        double sc = pair_r2(u, v);
        if (sc > 0.0) {
          int d1 = std::min(pair_cand[u], pair_cand[v]);
          int d2 = std::max(pair_cand[u], pair_cand[v]);
          pairs.push_back(PairInteraction{d1, d2, sc});
        }
      }
    }
    std::sort(pairs.begin(), pairs.end(), [](const PairInteraction& a, const PairInteraction& b) {
      if (a.score != b.score) return a.score > b.score;
      return (a.j1 != b.j1) ? (a.j1 < b.j1) : (a.j2 < b.j2);
    });
    int max_pairs = std::min({24, std::max(4, N / 25), static_cast<int>(pairs.size())});
    pairs.resize(max_pairs);

    double max_tot = 0.0;
    for (int j = 0; j < n_cols; ++j) {
      double tot = score_lin[j] + feat_spec_scores[j] + 0.8 * feat_bin_scores[j] + 1.5 * score_2d[j];
      feat_scores[j] = tot;
      if (tot > max_tot) max_tot = tot;
    }

    double prior_noise = 2.0 * inv_Ns;
    if (max_tot > 1e-10) {
      double rho_sig = std::min(1.0, max_tot / std::max(1e-12, prior_noise));
      double sum_sq = 0.0;
      for (int j = 0; j < n_cols; ++j) {
        double g = std::sqrt(feat_scores[j] / max_tot + 0.0025);
        eb_gate(j) = g;
        sum_sq += g * g;
      }
      double inv_rms = std::sqrt(static_cast<double>(n_cols) / std::max(1e-12, sum_sq));
      for (int j = 0; j < n_cols; ++j) {
        double g_norm = std::clamp(eb_gate(j) * inv_rms, 0.05, 2.0);
        eb_gate(j) = (1.0 - rho_sig) * 1.0 + rho_sig * g_norm;
      }
    } else {
      eb_gate.setOnes();
    }

    std::vector<double> dists;
    dists.reserve(1024);
    std::mt19937 rng(static_cast<uint32_t>(seed + 17));
    std::uniform_int_distribution<int> uni_i(0, N_s - 1);
    for (int t = 0; t < 800; ++t) {
      int i1 = uni_i(rng), i2 = uni_i(rng);
      if (i1 == i2) continue;
      double d2 = 0.0;
      for (int j = 0; j < n_cols; ++j) {
        double diff = (X_s(i1, j) - X_s(i2, j)) * eb_gate(j);
        d2 += diff * diff;
      }
      if (d2 > 1e-10) dists.push_back(std::sqrt(d2));
    }
    if (!dists.empty()) {
      std::nth_element(dists.begin(), dists.begin() + dists.size() / 2, dists.end());
      sigma_bw = std::clamp(dists[dists.size() / 2], 0.5, 25.0);
    } else {
      sigma_bw = std::sqrt(static_cast<double>(std::max(1, n_cols)));
    }
  }

  void build_basis_specs(const DualFeatureGrid& feature_grid, const EncodedGrid& grid, int seed) {
    int N = grid.n_rows;
    poly_cols.clear();
    rff_cols.clear();
    hinges.clear();

    std::vector<int> order(n_cols);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      if (feat_scores[a] != feat_scores[b]) return feat_scores[a] > feat_scores[b];
      return a < b;
    });

    int max_poly = std::min({n_cols, 12, std::max(1, N / 35)});
    for (int u = 0; u < max_poly; ++u) {
      int j = order[u];
      if (!feature_grid.cols[j].is_constant) poly_cols.push_back(j);
    }
    n_poly = static_cast<int>(poly_cols.size());

    int max_rff_cols = std::min(n_cols, 32);
    for (int u = 0; u < max_rff_cols; ++u) {
      int j = order[u];
      if (!feature_grid.cols[j].is_constant) rff_cols.push_back(j);
    }
    if (rff_cols.empty() && n_cols > 0) rff_cols.push_back(0);

    int rff_budget = std::clamp(N / 16, 12, 80);
    n_rff_pairs = std::max(8, rff_budget / 2);
    if (N < 350) n_rff_pairs = std::min(n_rff_pairs, 16);

    int d_act = static_cast<int>(rff_cols.size());
    int k_freq = (d_act > 0) ? (2 * n_rff_pairs) : 0;
    if (d_act > 0 && k_freq > 0) {
      W_rff.resize(d_act, k_freq);
      std::mt19937 rng(static_cast<uint32_t>(seed + 101));
      std::normal_distribution<double> norm_d(0.0, 1.0);
      std::chi_squared_distribution<double> chi_d(static_cast<double>(d_act));

      double inv_sig1 = 1.0 / (0.65 * sigma_bw);
      double inv_sig2 = 1.0 / (1.50 * sigma_bw);
      for (int blk = 0; blk < k_freq; blk += d_act) {
        int cols_here = std::min(d_act, k_freq - blk);
        Eigen::MatrixXd G_mat(d_act, d_act);
        for (int r = 0; r < d_act; ++r) {
          for (int c = 0; c < d_act; ++c) G_mat(r, c) = norm_d(rng);
        }
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(G_mat);
        Eigen::MatrixXd Q = qr.householderQ();
        for (int c = 0; c < cols_here; ++c) {
          int f_idx = blk + c;
          double rad = std::sqrt(std::max(0.1, chi_d(rng)));
          double inv_s = (f_idx < n_rff_pairs) ? inv_sig1 : inv_sig2;
          for (int r = 0; r < d_act; ++r) {
            W_rff(r, f_idx) = static_cast<float>(Q(r, c) * rad * inv_s);
          }
        }
      }
      rff_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(std::max(1, k_freq))));
    } else {
      n_rff_pairs = 0;
      W_rff.resize(0, 0);
      rff_scale = 1.0f;
    }

    int hinge_budget = std::clamp(N / 20, 8, 48);
    int top_h_cols = std::min(n_cols, 12);
    double sum_hs = 0.0;
    std::vector<double> hw(top_h_cols, 0.0);
    for (int u = 0; u < top_h_cols; ++u) {
      int j = order[u];
      hw[u] = feat_bin_scores[j] + feat_spec_scores[j] + 1e-4;
      sum_hs += hw[u];
    }
    for (int u = 0; u < top_h_cols; ++u) {
      int j = order[u];
      const auto& cs = feature_grid.cols[j];
      if (cs.is_constant || cs.n_bins < 3) continue;
      int alloc = std::max(1, static_cast<int>(std::round(hinge_budget * (hw[u] / std::max(1e-12, sum_hs)))));
      alloc = std::min(alloc, std::min(6, cs.n_bins - 1));
      for (int k = 1; k <= alloc; ++k) {
        int b_idx = std::clamp((k * cs.n_bins) / (alloc + 1), 1, cs.n_bins - 1);
        double thr_raw = cs.edges[b_idx];
        float thr_z = static_cast<float>(cs.transform_z(thr_raw, feature_grid.soft_clip_bound));
        hinges.push_back(HingeSpec{j, thr_z, (k % 2 == 1) ? 1.0f : -1.0f, 1.0});
      }
    }

    p_total = n_cols + n_miss_cols + disc_te.n_te_cols + 2 * n_poly + 2 * k_freq +
              static_cast<int>(hinges.size()) + static_cast<int>(pairs.size()) + 1;

    col_penalty_mult = Eigen::VectorXd::Ones(p_total);
    int c_idx = 0;
    for (int j = 0; j < n_cols; ++j) col_penalty_mult(c_idx++) = 0.25;
    for (int m = 0; m < n_miss_cols; ++m) col_penalty_mult(c_idx++) = 0.35;
    for (int t = 0; t < disc_te.n_te_cols; ++t) col_penalty_mult(c_idx++) = 0.35;
    for (int k = 0; k < 2 * n_poly; ++k) col_penalty_mult(c_idx++) = 0.75;
    for (int k = 0; k < 2 * k_freq; ++k) col_penalty_mult(c_idx++) = 1.25;
    for (size_t k = 0; k < hinges.size(); ++k) col_penalty_mult(c_idx++) = 1.0;
    for (size_t k = 0; k < pairs.size(); ++k) col_penalty_mult(c_idx++) = 1.25;
    col_penalty_mult(p_total - 1) = 0.0;
  }

  void solve_gcv_newton(const Eigen::MatrixXd& Phi, const std::vector<double>& y_work,
                        bool use_ts_refinement,
                        const std::vector<int>* shared_fold = nullptr,
                        int shared_k = 0) {
    int N = static_cast<int>(Phi.rows());
    int P = static_cast<int>(Phi.cols());
    W_anchor = Eigen::MatrixXd::Zero(P, out_dim);
    train_in_sample_eta = Eigen::MatrixXd::Zero(N, out_dim);
    train_loo_eta = Eigen::MatrixXd::Zero(N, out_dim);
    if (N <= 0 || P <= 0) return;

    Eigen::MatrixXd W_prior = Eigen::MatrixXd::Zero(P, out_dim);
    for (int c = 0; c < out_dim; ++c) W_prior(P - 1, c) = base_logits[c];
    Eigen::MatrixXd eta_prior = Eigen::MatrixXd::Zero(N, out_dim);
    for (int c = 0; c < out_dim; ++c) eta_prior.col(c).setConstant(base_logits[c]);

    if (N < 2) {
      W_anchor = W_prior;
      if (task == TaskType::Regression) {
        for (int i = 0; i < N; ++i) {
          train_in_sample_eta(i, 0) = eta_prior(i, 0) * y_std + y_mean;
          train_loo_eta(i, 0) = train_in_sample_eta(i, 0);
        }
      } else {
        train_in_sample_eta = eta_prior;
        train_loo_eta = eta_prior;
      }
      return;
    }

    const int k_folds = (shared_fold && static_cast<int>(shared_fold->size()) == N && shared_k >= 2 && shared_k <= 5)
                            ? shared_k
                            : ((N >= 100000) ? 3 : std::clamp(5, 2, std::max(2, std::min(5, N / 4))));
    std::vector<std::vector<int>> fold_rows(k_folds);
    for (int i = 0; i < N; ++i) {
      int f = (shared_fold && static_cast<int>(shared_fold->size()) == N)
                  ? std::clamp((*shared_fold)[i], 0, k_folds - 1)
                  : (i % k_folds);
      fold_rows[f].push_back(i);
    }
    std::vector<std::vector<double>> y_fold(k_folds);
    for (int f = 0; f < k_folds; ++f) {
      int nf = static_cast<int>(fold_rows[f].size());
      y_fold[f].resize(nf);
      for (int r = 0; r < nf; ++r) y_fold[f][r] = y_work[fold_rows[f][r]];
    }

    struct FoldTrainBlocks {
      int ntr = 0;
      int nb = 0;
      int blk_g[5] = {};
      int blk_off[6] = {};
    };
    auto make_tr_blocks = [&](int f) {
      FoldTrainBlocks tb;
      tb.blk_off[0] = 0;
      for (int g = 0; g < k_folds; ++g) {
        if (g == f) continue;
        tb.blk_g[tb.nb] = g;
        tb.blk_off[tb.nb + 1] = tb.blk_off[tb.nb] + static_cast<int>(fold_rows[g].size());
        tb.nb++;
      }
      tb.ntr = tb.blk_off[tb.nb];
      return tb;
    };

    const bool use_f32_cls = (task != TaskType::Regression && N >= 50000);
    std::vector<Eigen::MatrixXd> Phi_f;
    std::vector<Eigen::MatrixXf> Phi_f32;
    const int fc_tot = k_folds * P;

    if (use_f32_cls) {
      Phi_f32.resize(k_folds);
      for (int f = 0; f < k_folds; ++f) {
        Phi_f32[f].resize(static_cast<int>(fold_rows[f].size()), P);
      }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (fc_tot >= 8 && N >= 512)
#endif
      for (int fc = 0; fc < fc_tot; ++fc) {
        int f = fc / P;
        int c = fc % P;
        const double* src = Phi.col(c).data();
        int nf = static_cast<int>(fold_rows[f].size());
        float* dst_f = Phi_f32[f].col(c).data();
        for (int r = 0; r < nf; ++r) dst_f[r] = static_cast<float>(src[fold_rows[f][r]]);
      }
    } else {
      Phi_f.resize(k_folds);
      for (int f = 0; f < k_folds; ++f) Phi_f[f].resize(static_cast<int>(fold_rows[f].size()), P);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (fc_tot >= 8 && N >= 512)
#endif
      for (int fc = 0; fc < fc_tot; ++fc) {
        int f = fc / P;
        int c = fc % P;
        const double* src = Phi.col(c).data();
        int nf = static_cast<int>(fold_rows[f].size());
        double* dst_f = Phi_f[f].col(c).data();
        for (int r = 0; r < nf; ++r) dst_f[r] = src[fold_rows[f][r]];
      }
    }

    const double lam_rel_grid[8] = {1e-3, 4e-3, 1.5e-2, 6e-2, 0.25, 1.0, 4.0, 16.0};
    const double alpha_grid[5] = {0.0, 0.25, 0.5, 0.75, 1.0};

    if (task == TaskType::Regression) {
      std::vector<Eigen::MatrixXd> G_f(k_folds, Eigen::MatrixXd::Zero(P, P));
      std::vector<Eigen::VectorXd> rhs_f(k_folds, Eigen::VectorXd::Zero(P));
      Eigen::MatrixXd G_tot = Eigen::MatrixXd::Zero(P, P);
      Eigen::VectorXd rhs_tot = Eigen::VectorXd::Zero(P);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k_folds >= 2 && N >= 512)
#endif
      for (int f = 0; f < k_folds; ++f) {
        int nf = static_cast<int>(fold_rows[f].size());
        if (nf > 0) {
          math::gemm_f64_raw(true, false, P, P, nf, Phi_f[f].data(), nf, Phi_f[f].data(), nf, G_f[f].data(), P, 1.0, 0.0);
          Eigen::Map<const Eigen::VectorXd> yf(y_fold[f].data(), nf);
          rhs_f[f] = Phi_f[f].transpose() * yf;
        }
      }
      for (int f = 0; f < k_folds; ++f) {
        G_tot += G_f[f];
        rhs_tot += rhs_f[f];
      }

      double best_oof_loss = math::compute_task_loss_from_eta(TaskType::Regression, N, 1, eta_prior.data(), y_work.data());
      Eigen::VectorXd best_w_bar = W_prior.col(0);
      Eigen::VectorXd best_oof_eta = eta_prior.col(0);

      for (double lr : lam_rel_grid) {
        Eigen::VectorXd oof_eta = Eigen::VectorXd::Zero(N);
        std::vector<Eigen::VectorXd> w_folds(k_folds);
        std::vector<uint8_t> fold_ok(k_folds, 1);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k_folds >= 2 && N >= 512)
#endif
        for (int f = 0; f < k_folds; ++f) {
          int nf = static_cast<int>(fold_rows[f].size());
          int ntr = N - nf;
          double lam = lr * static_cast<double>(std::max(1, ntr));
          Eigen::MatrixXd A = G_tot - G_f[f];
          Eigen::VectorXd rhs = rhs_tot - rhs_f[f];
          for (int c = 0; c < P - 1; ++c) A(c, c) += lam * col_penalty_mult(c);
          A(P - 1, P - 1) += 1e-8;

          Eigen::LDLT<Eigen::MatrixXd> ldlt(A);
          if (ldlt.info() != Eigen::Success) {
            fold_ok[f] = 0;
            continue;
          }
          Eigen::VectorXd wf = ldlt.solve(rhs);
          w_folds[f] = wf;
          if (nf > 0) {
            Eigen::VectorXd pf(nf);
            math::gemv_f64_raw(false, nf, P, Phi_f[f].data(), nf, wf.data(), pf.data(), 1.0, 0.0);
            for (int r = 0; r < nf; ++r) oof_eta(fold_rows[f][r]) = pf(r);
          }
        }
        bool all_ok = true;
        Eigen::VectorXd w_sum = Eigen::VectorXd::Zero(P);
        for (int f = 0; f < k_folds; ++f) {
          if (!fold_ok[f]) { all_ok = false; break; }
          w_sum += w_folds[f];
        }
        if (!all_ok) continue;
        Eigen::VectorXd w_bar = w_sum / static_cast<double>(k_folds);
        Eigen::VectorXd eta_diff = oof_eta - eta_prior.col(0);
        Eigen::VectorXd w_diff = w_bar - W_prior.col(0);

        for (double alpha : alpha_grid) {
          Eigen::VectorXd cand = eta_prior.col(0) + alpha * eta_diff;
          double loss = math::compute_task_loss_from_eta(TaskType::Regression, N, 1, cand.data(), y_work.data());
          if (std::isfinite(loss) && loss < best_oof_loss - 1e-7) {
            best_oof_loss = loss;
            best_w_bar = W_prior.col(0) + alpha * w_diff;
            best_oof_eta = cand;
            selected_lambda = lr * static_cast<double>(N);
          }
        }
      }

      W_anchor.col(0) = best_w_bar;
      Eigen::VectorXd in_eta(N);
      math::gemv_f64_raw(false, N, P, Phi.data(), N, best_w_bar.data(), in_eta.data(), 1.0, 0.0);
      for (int i = 0; i < N; ++i) {
        train_in_sample_eta(i, 0) = in_eta(i) * y_std + y_mean;
        train_loo_eta(i, 0) = best_oof_eta(i) * y_std + y_mean;
      }
    } else if (task == TaskType::Binary) {
      double best_oof_ll = math::compute_task_loss_from_eta(TaskType::Binary, N, 1, eta_prior.data(), y_work.data());
      Eigen::VectorXd best_w_bar = W_prior.col(0);
      Eigen::VectorXd best_oof_eta = eta_prior.col(0);

      std::vector<Eigen::VectorXd> w_warm(k_folds, W_prior.col(0));
      std::vector<Eigen::VectorXd> eta_warm;
      std::vector<Eigen::VectorXf> eta_warm_f32;
      std::vector<std::vector<int>> hess_pos_f(k_folds);
      std::vector<double> scale_g_f(k_folds, 1.0);
      std::vector<Eigen::MatrixXd> PhiSub_f;
      std::vector<Eigen::MatrixXf> PhiSub_f32;

      if (use_f32_cls) {
        eta_warm_f32.resize(k_folds);
        PhiSub_f32.resize(k_folds);
      } else {
        eta_warm.resize(k_folds);
        PhiSub_f.resize(k_folds);
      }

      std::vector<FoldTrainBlocks> tr_blocks(k_folds);
      for (int f = 0; f < k_folds; ++f) tr_blocks[f] = make_tr_blocks(f);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k_folds >= 2 && N >= 512)
#endif
      for (int f = 0; f < k_folds; ++f) {
        const FoldTrainBlocks& tb = tr_blocks[f];
        int ntr = tb.ntr;
        int n_hess = (N > 6000 && ntr > 8192) ? 8192 : ntr;
        hess_pos_f[f].resize(n_hess);
        if (n_hess == ntr) {
          std::iota(hess_pos_f[f].begin(), hess_pos_f[f].end(), 0);
        } else {
          for (int r = 0; r < n_hess; ++r) {
            hess_pos_f[f][r] = static_cast<int>((static_cast<int64_t>(r) * ntr) / n_hess);
          }
        }
        scale_g_f[f] = static_cast<double>(ntr) / static_cast<double>(std::max(1, n_hess));
        std::vector<int> hess_g, hess_lr;
        if (n_hess < ntr && n_hess > 0) {
          hess_g.resize(n_hess);
          hess_lr.resize(n_hess);
          int b = 0;
          for (int r = 0; r < n_hess; ++r) {
            int pos = hess_pos_f[f][r];
            while (b + 1 < tb.nb && pos >= tb.blk_off[b + 1]) ++b;
            hess_g[r] = tb.blk_g[b];
            hess_lr[r] = pos - tb.blk_off[b];
          }
        }
        if (use_f32_cls) {
          eta_warm_f32[f] = Eigen::VectorXf::Constant(ntr, static_cast<float>(base_logits[0]));
          if (n_hess < ntr && n_hess > 0) {
            PhiSub_f32[f].resize(n_hess, P);
            for (int c = 0; c < P; ++c) {
              float* dst = PhiSub_f32[f].col(c).data();
              for (int r = 0; r < n_hess; ++r) dst[r] = Phi_f32[hess_g[r]](hess_lr[r], c);
            }
          }
        } else {
          eta_warm[f] = Eigen::VectorXd::Constant(ntr, base_logits[0]);
          if (n_hess < ntr && n_hess > 0) {
            PhiSub_f[f].resize(n_hess, P);
            for (int c = 0; c < P; ++c) {
              double* dst = PhiSub_f[f].col(c).data();
              for (int r = 0; r < n_hess; ++r) dst[r] = Phi_f[hess_g[r]](hess_lr[r], c);
            }
          }
        }
      }

      int stale_lam = 0;

      for (int li = 7; li >= 0; --li) {
        const int max_irls_it = use_f32_cls ? ((li == 7) ? 3 : 2) : ((N > 10000) ? 3 : 4);
        Eigen::VectorXd oof_eta = Eigen::VectorXd::Zero(N);
        std::vector<Eigen::VectorXd> w_folds(k_folds);
        std::vector<uint8_t> fold_ok(k_folds, 1);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 2000 && k_folds >= 2)
#endif
        for (int f = 0; f < k_folds; ++f) {
          const FoldTrainBlocks& tb = tr_blocks[f];
          int ntr = tb.ntr;
          int nf = static_cast<int>(fold_rows[f].size());
          int n_hess = static_cast<int>(hess_pos_f[f].size());
          double scale_g = scale_g_f[f];
          double lam = lam_rel_grid[li] * static_cast<double>(std::max(1, ntr)) * 0.25;
          Eigen::VectorXd w = w_warm[f];

          if (use_f32_cls) {
            Eigen::MatrixXf PhiH_buf, G_f32(P, P);
            Eigen::MatrixXd G(P, P);
            std::vector<float> h_vec_f32(n_hess);
            Eigen::VectorXf eta_f32 = eta_warm_f32[f];
            Eigen::VectorXf g_all_f32(ntr), grad_f32(P);
            Eigen::VectorXd grad_loss(P);

            for (int it = 0; it < max_irls_it && ntr > 0; ++it) {
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                const double* yg = y_fold[g_id].data();
                for (int r = 0; r < ng; ++r) {
                  double e = std::clamp(static_cast<double>(eta_f32(off + r)), -20.0, 20.0);
                  double p = 1.0 / (1.0 + std::exp(-e));
                  g_all_f32(off + r) = static_cast<float>(p - yg[r]);
                }
              }
              bool first_g = true;
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                if (ng <= 0) continue;
                math::gemv_f32_raw(true, ng, P, Phi_f32[g_id].data(), ng, g_all_f32.data() + off,
                                   grad_f32.data(), 1.0f, first_g ? 0.0f : 1.0f);
                first_g = false;
              }
              if (first_g) grad_f32.setZero();
              grad_loss = grad_f32.cast<double>();
              for (int c = 0; c < P - 1; ++c) grad_loss(c) += lam * col_penalty_mult(c) * w(c);
              grad_loss(P - 1) += 1e-8 * w(P - 1);

              for (int r = 0; r < n_hess; ++r) {
                int pos = hess_pos_f[f][r];
                double e = std::clamp(static_cast<double>(eta_f32(pos)), -20.0, 20.0);
                double p = 1.0 / (1.0 + std::exp(-e));
                h_vec_f32[r] = static_cast<float>(std::max(p * (1.0 - p), 1e-4));
              }
              if (n_hess < ntr) {
                if (PhiH_buf.rows() < n_hess || PhiH_buf.cols() != P) PhiH_buf.resize(n_hess, P);
                const Eigen::MatrixXf& Phi_r32 = PhiSub_f32[f];
                for (int c = 0; c < P; ++c) {
                  const float* src_c = Phi_r32.col(c).data();
                  float* dst_c = PhiH_buf.col(c).data();
                  for (int r = 0; r < n_hess; ++r) dst_c[r] = src_c[r] * h_vec_f32[r];
                }
                math::gemm_f32_raw(true, false, P, P, n_hess, PhiH_buf.data(), n_hess, Phi_r32.data(), n_hess,
                                   G_f32.data(), P, static_cast<float>(scale_g), 0.0f);
              } else {
                bool first_h = true;
                for (int b = 0; b < tb.nb; ++b) {
                  int g_id = tb.blk_g[b];
                  int off = tb.blk_off[b];
                  int ng = tb.blk_off[b + 1] - off;
                  if (ng <= 0) continue;
                  if (PhiH_buf.rows() < ng || PhiH_buf.cols() != P) PhiH_buf.resize(ng, P);
                  for (int c = 0; c < P; ++c) {
                    const float* src_c = Phi_f32[g_id].col(c).data();
                    float* dst_c = PhiH_buf.col(c).data();
                    for (int r = 0; r < ng; ++r) dst_c[r] = src_c[r] * h_vec_f32[off + r];
                  }
                  math::gemm_f32_raw(true, false, P, P, ng, PhiH_buf.data(), ng, Phi_f32[g_id].data(), ng,
                                     G_f32.data(), P, static_cast<float>(scale_g), first_h ? 0.0f : 1.0f);
                  first_h = false;
                }
                if (first_h) G_f32.setZero();
              }
              G = G_f32.cast<double>();
              for (int c = 0; c < P - 1; ++c) G(c, c) += lam * col_penalty_mult(c);
              G(P - 1, P - 1) += 1e-8;
              Eigen::LDLT<Eigen::MatrixXd> ldlt(G);
              if (ldlt.info() != Eigen::Success) { fold_ok[f] = 0; break; }
              Eigen::VectorXd step = ldlt.solve(grad_loss);
              if (!step.allFinite()) { fold_ok[f] = 0; break; }
              double step_norm = step.norm();
              auto eval_bin_obj_f32 = [&](const Eigen::VectorXd& wc, const Eigen::VectorXf& ec) -> double {
                double obj = 0.0;
                for (int b = 0; b < tb.nb; ++b) {
                  int g_id = tb.blk_g[b];
                  int off = tb.blk_off[b];
                  int ng = tb.blk_off[b + 1] - off;
                  const double* yg = y_fold[g_id].data();
                  for (int r = 0; r < ng; ++r) {
                    double e = static_cast<double>(ec(off + r));
                    double log1pe = (e > 0.0) ? (e + std::log1p(std::exp(-e))) : std::log1p(std::exp(e));
                    obj += log1pe - yg[r] * e;
                  }
                }
                for (int c = 0; c < P - 1; ++c) obj += 0.5 * lam * col_penalty_mult(c) * wc(c) * wc(c);
                obj += 0.5 * 1e-8 * wc(P - 1) * wc(P - 1);
                return obj;
              };
              double cur_obj = eval_bin_obj_f32(w, eta_f32);
              double step_scale = 1.0;
              bool accepted = false;
              Eigen::VectorXd w_cand = w;
              Eigen::VectorXf eta_cand(ntr);
              for (int bt = 0; bt < 3; ++bt) {
                w_cand = w - step_scale * step;
                if (w_cand.allFinite()) {
                  Eigen::VectorXf w_f32 = w_cand.cast<float>();
                  if (w_f32.allFinite()) {
                    for (int b = 0; b < tb.nb; ++b) {
                      int g_id = tb.blk_g[b];
                      int off = tb.blk_off[b];
                      int ng = tb.blk_off[b + 1] - off;
                      if (ng > 0) {
                        math::gemv_f32_raw(false, ng, P, Phi_f32[g_id].data(), ng, w_f32.data(),
                                           eta_cand.data() + off, 1.0f, 0.0f);
                      }
                    }
                    double new_obj = eval_bin_obj_f32(w_cand, eta_cand);
                    if (std::isfinite(new_obj) && new_obj <= cur_obj + 1e-6 * std::max(1.0, std::abs(cur_obj))) {
                      accepted = true;
                      break;
                    }
                  }
                }
                step_scale *= 0.5;
              }
              if (!accepted) {
                if (it == 0) fold_ok[f] = 0;
                break;
              }
              w = w_cand;
              eta_f32 = eta_cand;
              if (step_scale * step_norm < 1e-4) break;
            }
            if (fold_ok[f] && w.allFinite()) {
              w_warm[f] = w;
              eta_warm_f32[f] = eta_f32;
              w_folds[f] = w;
              if (nf > 0) {
                Eigen::VectorXf w_f32 = w.cast<float>();
                Eigen::VectorXf pf32(nf);
                math::gemv_f32_raw(false, nf, P, Phi_f32[f].data(), nf, w_f32.data(), pf32.data(), 1.0f, 0.0f);
                for (int r = 0; r < nf; ++r) oof_eta(fold_rows[f][r]) = static_cast<double>(pf32(r));
              }
            } else {
              fold_ok[f] = 0;
            }
          } else {
            Eigen::MatrixXd PhiH_buf, G(P, P);
            std::vector<double> h_vec(n_hess);
            Eigen::VectorXd eta = eta_warm[f];
            Eigen::VectorXd g_all(ntr), grad_loss(P);

            for (int it = 0; it < max_irls_it && ntr > 0; ++it) {
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                const double* yg = y_fold[g_id].data();
                for (int r = 0; r < ng; ++r) {
                  double e = std::clamp(eta(off + r), -20.0, 20.0);
                  double p = 1.0 / (1.0 + std::exp(-e));
                  g_all(off + r) = p - yg[r];
                }
              }
              bool first_g = true;
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                if (ng <= 0) continue;
                math::gemv_f64_raw(true, ng, P, Phi_f[g_id].data(), ng, g_all.data() + off,
                                   grad_loss.data(), 1.0, first_g ? 0.0 : 1.0);
                first_g = false;
              }
              if (first_g) grad_loss.setZero();
              for (int c = 0; c < P - 1; ++c) grad_loss(c) += lam * col_penalty_mult(c) * w(c);
              grad_loss(P - 1) += 1e-8 * w(P - 1);

              for (int r = 0; r < n_hess; ++r) {
                int pos = hess_pos_f[f][r];
                double e = std::clamp(eta(pos), -20.0, 20.0);
                double p = 1.0 / (1.0 + std::exp(-e));
                h_vec[r] = std::max(p * (1.0 - p), 1e-4);
              }
              if (n_hess < ntr) {
                if (PhiH_buf.rows() < n_hess || PhiH_buf.cols() != P) PhiH_buf.resize(n_hess, P);
                const Eigen::MatrixXd& Phi_r = PhiSub_f[f];
                for (int c = 0; c < P; ++c) {
                  const double* src_c = Phi_r.col(c).data();
                  double* dst_c = PhiH_buf.col(c).data();
                  for (int r = 0; r < n_hess; ++r) dst_c[r] = src_c[r] * h_vec[r];
                }
                math::gemm_f64_raw(true, false, P, P, n_hess, PhiH_buf.data(), n_hess, Phi_r.data(), n_hess,
                                   G.data(), P, scale_g, 0.0);
              } else {
                bool first_h = true;
                for (int b = 0; b < tb.nb; ++b) {
                  int g_id = tb.blk_g[b];
                  int off = tb.blk_off[b];
                  int ng = tb.blk_off[b + 1] - off;
                  if (ng <= 0) continue;
                  if (PhiH_buf.rows() < ng || PhiH_buf.cols() != P) PhiH_buf.resize(ng, P);
                  for (int c = 0; c < P; ++c) {
                    const double* src_c = Phi_f[g_id].col(c).data();
                    double* dst_c = PhiH_buf.col(c).data();
                    for (int r = 0; r < ng; ++r) dst_c[r] = src_c[r] * h_vec[off + r];
                  }
                  math::gemm_f64_raw(true, false, P, P, ng, PhiH_buf.data(), ng, Phi_f[g_id].data(), ng,
                                     G.data(), P, scale_g, first_h ? 0.0 : 1.0);
                  first_h = false;
                }
                if (first_h) G.setZero();
              }
              for (int c = 0; c < P - 1; ++c) G(c, c) += lam * col_penalty_mult(c);
              G(P - 1, P - 1) += 1e-8;
              Eigen::LDLT<Eigen::MatrixXd> ldlt(G);
              if (ldlt.info() != Eigen::Success) { fold_ok[f] = 0; break; }
              Eigen::VectorXd step = ldlt.solve(grad_loss);
              if (!step.allFinite()) { fold_ok[f] = 0; break; }
              double step_norm = step.norm();
              auto eval_bin_obj = [&](const Eigen::VectorXd& wc, const Eigen::VectorXd& ec) -> double {
                double obj = 0.0;
                for (int b = 0; b < tb.nb; ++b) {
                  int g_id = tb.blk_g[b];
                  int off = tb.blk_off[b];
                  int ng = tb.blk_off[b + 1] - off;
                  const double* yg = y_fold[g_id].data();
                  for (int r = 0; r < ng; ++r) {
                    double e = ec(off + r);
                    double log1pe = (e > 0.0) ? (e + std::log1p(std::exp(-e))) : std::log1p(std::exp(e));
                    obj += log1pe - yg[r] * e;
                  }
                }
                for (int c = 0; c < P - 1; ++c) obj += 0.5 * lam * col_penalty_mult(c) * wc(c) * wc(c);
                obj += 0.5 * 1e-8 * wc(P - 1) * wc(P - 1);
                return obj;
              };
              double cur_obj = eval_bin_obj(w, eta);
              double step_scale = 1.0;
              bool accepted = false;
              Eigen::VectorXd w_cand = w;
              Eigen::VectorXd eta_cand(ntr);
              for (int bt = 0; bt < 3; ++bt) {
                w_cand = w - step_scale * step;
                if (w_cand.allFinite()) {
                  for (int b = 0; b < tb.nb; ++b) {
                    int g_id = tb.blk_g[b];
                    int off = tb.blk_off[b];
                    int ng = tb.blk_off[b + 1] - off;
                    if (ng > 0) {
                      math::gemv_f64_raw(false, ng, P, Phi_f[g_id].data(), ng, w_cand.data(),
                                         eta_cand.data() + off, 1.0, 0.0);
                    }
                  }
                  double new_obj = eval_bin_obj(w_cand, eta_cand);
                  if (std::isfinite(new_obj) && new_obj <= cur_obj + 1e-6 * std::max(1.0, std::abs(cur_obj))) {
                    accepted = true;
                    break;
                  }
                }
                step_scale *= 0.5;
              }
              if (!accepted) {
                if (it == 0) fold_ok[f] = 0;
                break;
              }
              w = w_cand;
              eta = eta_cand;
              if (step_scale * step_norm < 1e-4) break;
            }
            if (fold_ok[f] && w.allFinite()) {
              w_warm[f] = w;
              eta_warm[f] = eta;
              w_folds[f] = w;
              if (nf > 0) {
                Eigen::VectorXd pf(nf);
                math::gemv_f64_raw(false, nf, P, Phi_f[f].data(), nf, w.data(), pf.data(), 1.0, 0.0);
                for (int r = 0; r < nf; ++r) oof_eta(fold_rows[f][r]) = pf(r);
              }
            } else {
              fold_ok[f] = 0;
            }
          }
        }
        bool all_ok = true;
        Eigen::VectorXd w_sum = Eigen::VectorXd::Zero(P);
        for (int f = 0; f < k_folds; ++f) {
          if (!fold_ok[f]) { all_ok = false; break; }
          w_sum += w_folds[f];
        }
        if (!all_ok) continue;
        Eigen::VectorXd w_bar = w_sum / static_cast<double>(k_folds);
        Eigen::VectorXd eta_diff = oof_eta - eta_prior.col(0);
        Eigen::VectorXd w_diff = w_bar - W_prior.col(0);

        bool improved_lam = false;
        double iter_best_ll = std::numeric_limits<double>::infinity();
        for (double alpha : alpha_grid) {
          Eigen::VectorXd cand = eta_prior.col(0) + alpha * eta_diff;
          double ll = math::compute_task_loss_from_eta(TaskType::Binary, N, 1, cand.data(), y_work.data());
          if (std::isfinite(ll)) {
            iter_best_ll = std::min(iter_best_ll, ll);
            if (ll < best_oof_ll - 1e-7) {
              best_oof_ll = ll;
              best_w_bar = W_prior.col(0) + alpha * w_diff;
              best_oof_eta = cand;
              selected_lambda = lam_rel_grid[li] * static_cast<double>(N) * 0.25;
              improved_lam = true;
            }
          }
        }

        if (use_ts_refinement) {
          double beta_opt = 1.0;
          math::compute_ts_refinement(TaskType::Binary, N, 1, oof_eta.data(), y_work.data(), 1.0, &beta_opt);
          double beta_use = std::clamp(beta_opt, 0.1, 4.0);
          Eigen::VectorXd cand_ts = beta_use * oof_eta;
          double ll_ts = math::compute_task_loss_from_eta(TaskType::Binary, N, 1, cand_ts.data(), y_work.data());
          if (std::isfinite(ll_ts)) {
            iter_best_ll = std::min(iter_best_ll, ll_ts);
            if (ll_ts < best_oof_ll - 1e-7) {
              best_oof_ll = ll_ts;
              best_w_bar = beta_use * w_bar;
              best_oof_eta = cand_ts;
              selected_lambda = lam_rel_grid[li] * static_cast<double>(N) * 0.25;
              improved_lam = true;
            }
          }
        }

        if (improved_lam) {
          stale_lam = 0;
        } else {
          stale_lam++;
          if (li <= 5 && stale_lam >= 2 && iter_best_ll > best_oof_ll + std::max(1e-12, 2e-4 * std::abs(best_oof_ll))) break;
        }
      }

      W_anchor.col(0) = best_w_bar;
      math::gemv_f64_raw(false, N, P, Phi.data(), N, best_w_bar.data(), train_in_sample_eta.col(0).data(), 1.0, 0.0);
      train_loo_eta.col(0) = best_oof_eta;
    } else {
      const double alpha_b = 0.5;
      std::vector<Eigen::MatrixXd> G_f(k_folds, Eigen::MatrixXd::Zero(P, P));
      Eigen::MatrixXd G_tot = Eigen::MatrixXd::Zero(P, P);
      std::vector<FoldTrainBlocks> tr_blocks(k_folds);
      std::vector<Eigen::MatrixXd> eta_warm;
      std::vector<Eigen::MatrixXf> eta_warm_f32;
      if (use_f32_cls) eta_warm_f32.resize(k_folds);
      else eta_warm.resize(k_folds);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k_folds >= 2 && N >= 512)
#endif
      for (int f = 0; f < k_folds; ++f) {
        tr_blocks[f] = make_tr_blocks(f);
        int nf = static_cast<int>(fold_rows[f].size());
        int ntr = tr_blocks[f].ntr;

        if (use_f32_cls) {
          if (nf > 0) {
            Eigen::MatrixXf G_tmp_f32(P, P);
            math::gemm_f32_raw(true, false, P, P, nf, Phi_f32[f].data(), nf, Phi_f32[f].data(), nf,
                               G_tmp_f32.data(), P, 1.0f, 0.0f);
            G_f[f] = G_tmp_f32.cast<double>();
          }
          eta_warm_f32[f].resize(ntr, out_dim);
          for (int c = 0; c < out_dim; ++c) {
            eta_warm_f32[f].col(c).setConstant(static_cast<float>(base_logits[c]));
          }
        } else {
          if (nf > 0) {
            math::gemm_f64_raw(true, false, P, P, nf, Phi_f[f].data(), nf, Phi_f[f].data(), nf, G_f[f].data(), P, 1.0, 0.0);
          }
          eta_warm[f].resize(ntr, out_dim);
          for (int c = 0; c < out_dim; ++c) {
            eta_warm[f].col(c).setConstant(base_logits[c]);
          }
        }
      }
      for (int f = 0; f < k_folds; ++f) G_tot += G_f[f];

      double best_oof_ll = math::compute_task_loss_from_eta(TaskType::Multiclass, N, out_dim, eta_prior.data(), y_work.data());
      Eigen::MatrixXd best_W_bar = W_prior;
      Eigen::MatrixXd best_oof_eta = eta_prior;

      std::vector<Eigen::MatrixXd> W_warm(k_folds, W_prior);
      int stale_lam = 0;

      for (int li = 7; li >= 0; --li) {
        const int max_mc_it = use_f32_cls ? ((li == 7) ? 4 : 3) : 5;
        Eigen::MatrixXd oof_eta = Eigen::MatrixXd::Zero(N, out_dim);
        std::vector<Eigen::MatrixXd> W_folds(k_folds);
        std::vector<uint8_t> fold_ok(k_folds, 1);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 2000 && k_folds >= 2)
#endif
        for (int f = 0; f < k_folds; ++f) {
          const FoldTrainBlocks& tb = tr_blocks[f];
          int ntr = tb.ntr;
          int nf = static_cast<int>(fold_rows[f].size());
          double lam = lam_rel_grid[li] * static_cast<double>(std::max(1, ntr)) * alpha_b;
          Eigen::MatrixXd A = alpha_b * (G_tot - G_f[f]);
          for (int c = 0; c < P - 1; ++c) A(c, c) += lam * col_penalty_mult(c);
          A(P - 1, P - 1) += 1e-8;
          Eigen::LDLT<Eigen::MatrixXd> ldlt(A);
          if (ldlt.info() != Eigen::Success) { fold_ok[f] = 0; continue; }

          Eigen::MatrixXd W = W_warm[f];

          if (use_f32_cls) {
            Eigen::MatrixXf eta_f32 = eta_warm_f32[f];
            Eigen::MatrixXf Z_f32(ntr, out_dim), RHS_f32(P, out_dim);
            std::vector<double> row_p(out_dim);

            for (int it = 0; it < max_mc_it && ntr > 0; ++it) {
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                const double* yg = y_fold[g_id].data();
                for (int r = 0; r < ng; ++r) {
                  int rr = off + r;
                  double max_e = static_cast<double>(eta_f32(rr, 0));
                  for (int c = 1; c < out_dim; ++c) {
                    double ec = static_cast<double>(eta_f32(rr, c));
                    if (ec > max_e) max_e = ec;
                  }
                  double sum_exp = 0.0;
                  for (int c = 0; c < out_dim; ++c) {
                    double d = std::clamp(static_cast<double>(eta_f32(rr, c)) - max_e, -60.0, 0.0);
                    double ep = std::exp(d);
                    row_p[c] = ep;
                    sum_exp += ep;
                  }
                  double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : (1.0 / out_dim);
                  int cls = std::clamp(static_cast<int>(std::llround(yg[r])), 0, out_dim - 1);
                  for (int c = 0; c < out_dim; ++c) {
                    double g_val = row_p[c] * inv_sum - ((c == cls) ? 1.0 : 0.0);
                    double e_d = static_cast<double>(eta_f32(rr, c));
                    Z_f32(rr, c) = static_cast<float>(alpha_b * e_d - g_val);
                  }
                }
              }
              bool first_b = true;
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                if (ng <= 0) continue;
                math::gemm_f32_raw(true, false, P, out_dim, ng, Phi_f32[g_id].data(), ng,
                                   Z_f32.data() + off, ntr, RHS_f32.data(), P, 1.0f, first_b ? 0.0f : 1.0f);
                first_b = false;
              }
              if (first_b) RHS_f32.setZero();
              Eigen::MatrixXd W_new = ldlt.solve(RHS_f32.cast<double>());
              if (!W_new.allFinite()) { fold_ok[f] = 0; break; }
              double diff = (W_new - W).norm();
              W = W_new;
              Eigen::MatrixXf W_f32 = W.cast<float>();
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                if (ng > 0) {
                  math::gemm_f32_raw(false, false, ng, out_dim, P, Phi_f32[g_id].data(), ng,
                                     W_f32.data(), P, eta_f32.data() + off, ntr, 1.0f, 0.0f);
                }
              }
              if (diff < 1e-4) break;
            }
            if (!fold_ok[f]) continue;
            W_warm[f] = W;
            eta_warm_f32[f] = eta_f32;
            W_folds[f] = W;
            if (nf > 0) {
              Eigen::MatrixXf W_f32 = W.cast<float>();
              Eigen::MatrixXf pf32(nf, out_dim);
              math::gemm_f32_raw(false, false, nf, out_dim, P, Phi_f32[f].data(), nf, W_f32.data(), P,
                                 pf32.data(), nf, 1.0f, 0.0f);
              for (int c = 0; c < out_dim; ++c) {
                for (int r = 0; r < nf; ++r) oof_eta(fold_rows[f][r], c) = static_cast<double>(pf32(r, c));
              }
            }
          } else {
            Eigen::MatrixXd eta = eta_warm[f];
            Eigen::MatrixXd Z(ntr, out_dim), RHS(P, out_dim);
            std::vector<double> row_p(out_dim);

            for (int it = 0; it < max_mc_it && ntr > 0; ++it) {
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                const double* yg = y_fold[g_id].data();
                for (int r = 0; r < ng; ++r) {
                  int rr = off + r;
                  double max_e = eta(rr, 0);
                  for (int c = 1; c < out_dim; ++c) {
                    double ec = eta(rr, c);
                    if (ec > max_e) max_e = ec;
                  }
                  double sum_exp = 0.0;
                  for (int c = 0; c < out_dim; ++c) {
                    double ep = std::exp(std::clamp(eta(rr, c) - max_e, -60.0, 0.0));
                    row_p[c] = ep;
                    sum_exp += ep;
                  }
                  double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : (1.0 / out_dim);
                  int cls = std::clamp(static_cast<int>(std::llround(yg[r])), 0, out_dim - 1);
                  for (int c = 0; c < out_dim; ++c) {
                    double g_val = row_p[c] * inv_sum - ((c == cls) ? 1.0 : 0.0);
                    Z(rr, c) = alpha_b * eta(rr, c) - g_val;
                  }
                }
              }
              bool first_b = true;
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                if (ng <= 0) continue;
                math::gemm_f64_raw(true, false, P, out_dim, ng, Phi_f[g_id].data(), ng,
                                   Z.data() + off, ntr, RHS.data(), P, 1.0, first_b ? 0.0 : 1.0);
                first_b = false;
              }
              if (first_b) RHS.setZero();
              Eigen::MatrixXd W_new = ldlt.solve(RHS);
              if (!W_new.allFinite()) { fold_ok[f] = 0; break; }
              double diff = (W_new - W).norm();
              W = W_new;
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                if (ng > 0) {
                  math::gemm_f64_raw(false, false, ng, out_dim, P, Phi_f[g_id].data(), ng,
                                     W.data(), P, eta.data() + off, ntr, 1.0, 0.0);
                }
              }
              if (diff < 1e-4) break;
            }
            if (!fold_ok[f]) continue;
            W_warm[f] = W;
            eta_warm[f] = eta;
            W_folds[f] = W;
            if (nf > 0) {
              Eigen::MatrixXd pf(nf, out_dim);
              math::gemm_f64_raw(false, false, nf, out_dim, P, Phi_f[f].data(), nf, W.data(), P, pf.data(), nf, 1.0, 0.0);
              for (int c = 0; c < out_dim; ++c) {
                for (int r = 0; r < nf; ++r) oof_eta(fold_rows[f][r], c) = pf(r, c);
              }
            }
          }
        }
        bool all_ok = true;
        Eigen::MatrixXd W_sum = Eigen::MatrixXd::Zero(P, out_dim);
        for (int f = 0; f < k_folds; ++f) {
          if (!fold_ok[f]) { all_ok = false; break; }
          W_sum += W_folds[f];
        }
        if (!all_ok) continue;
        Eigen::MatrixXd W_bar = W_sum / static_cast<double>(k_folds);
        Eigen::MatrixXd eta_diff = oof_eta - eta_prior;
        Eigen::MatrixXd W_diff = W_bar - W_prior;

        bool improved_lam = false;
        double iter_best_ll = std::numeric_limits<double>::infinity();
        for (double alpha : alpha_grid) {
          Eigen::MatrixXd cand = eta_prior + alpha * eta_diff;
          double ll = math::compute_task_loss_from_eta(TaskType::Multiclass, N, out_dim, cand.data(), y_work.data());
          if (std::isfinite(ll)) {
            iter_best_ll = std::min(iter_best_ll, ll);
            if (ll < best_oof_ll - 1e-7) {
              best_oof_ll = ll;
              best_W_bar = W_prior + alpha * W_diff;
              best_oof_eta = cand;
              selected_lambda = lam_rel_grid[li] * static_cast<double>(N) * alpha_b;
              improved_lam = true;
            }
          }
        }

        if (use_ts_refinement) {
          double beta_opt = 1.0;
          math::compute_ts_refinement(TaskType::Multiclass, N, out_dim, oof_eta.data(), y_work.data(), 1.0, &beta_opt);
          double beta_use = std::clamp(beta_opt, 0.1, 4.0);
          Eigen::MatrixXd cand_ts = beta_use * oof_eta;
          double ll_ts = math::compute_task_loss_from_eta(TaskType::Multiclass, N, out_dim, cand_ts.data(), y_work.data());
          if (std::isfinite(ll_ts)) {
            iter_best_ll = std::min(iter_best_ll, ll_ts);
            if (ll_ts < best_oof_ll - 1e-7) {
              best_oof_ll = ll_ts;
              best_W_bar = beta_use * W_bar;
              best_oof_eta = cand_ts;
              selected_lambda = lam_rel_grid[li] * static_cast<double>(N) * alpha_b;
              improved_lam = true;
            }
          }
        }

        if (improved_lam) {
          stale_lam = 0;
        } else {
          stale_lam++;
          if (li <= 5 && stale_lam >= 2 && iter_best_ll > best_oof_ll + std::max(1e-12, 2e-4 * std::abs(best_oof_ll))) break;
        }
      }

      W_anchor = best_W_bar;
      math::gemm_f64_raw(false, false, N, out_dim, P, Phi.data(), N, best_W_bar.data(), P, train_in_sample_eta.data(), N, 1.0, 0.0);
      train_loo_eta = best_oof_eta;
    }
  }

  void fit_latent_projection(const EncodedGrid& grid, const Eigen::MatrixXd& eta_anchor,
                             const DualFeatureGrid* feature_grid = nullptr,
                             const std::vector<double>* y_work = nullptr,
                             const std::vector<bool>* is_binary_col = nullptr) {
    int N = grid.n_rows;
    latent_dim = std::min(4, std::max(1, n_cols));
    int q = latent_dim;

    auto is_bin_col = [&](int j) -> bool {
      if (is_binary_col && j >= 0 && j < static_cast<int>(is_binary_col->size()) && (*is_binary_col)[j]) return true;
      if (feature_grid && j >= 0 && j < static_cast<int>(feature_grid->cols.size())) {
        return (!feature_grid->cols[j].is_constant && feature_grid->cols[j].n_bins <= 2);
      }
      return false;
    };

    std::vector<int> cont_cols;
    std::vector<int> bin_cols;
    for (int j = 0; j < n_cols; ++j) {
      if (is_bin_col(j)) bin_cols.push_back(j);
      else cont_cols.push_back(j);
    }
    auto by_score = [&](int a, int b) {
      if (feat_scores[a] != feat_scores[b]) return feat_scores[a] > feat_scores[b];
      return a < b;
    };
    std::sort(cont_cols.begin(), cont_cols.end(), by_score);
    std::sort(bin_cols.begin(), bin_cols.end(), by_score);

    // Exclude 0/1 binary dummies from psi_1..3 whenever non-binary features exist (F2)
    std::vector<int> pool_cols = !cont_cols.empty() ? std::move(cont_cols) : std::move(bin_cols);
    int M = std::min(static_cast<int>(pool_cols.size()), 12);
    latent_source_cols.clear();
    for (int m = 0; m < M; ++m) {
      latent_source_cols.push_back(pool_cols[m]);
    }

    use_anchor_in_latent = true;
    Eigen::MatrixXd raw = build_raw_latent_inputs(grid, eta_anchor);
    double col0_mean = raw.col(0).mean();
    if ((raw.col(0).array() - col0_mean).matrix().norm() < 1e-6) {
      use_anchor_in_latent = false;
      raw.col(0).setZero();
    }

    Eigen::VectorXd m_raw = raw.colwise().mean();
    Eigen::MatrixXd centered = raw.rowwise() - m_raw.transpose();
    Eigen::MatrixXd rem = centered.rightCols(M);
    Eigen::VectorXd orig_sq(M);
    for (int u = 0; u < M; ++u) {
      orig_sq(u) = std::max(1e-12, rem.col(u).squaredNorm());
    }

    P_psi_gs = Eigen::MatrixXd::Zero(1 + M, q);
    std::vector<double> coord_eff_score(q, 0.0);

    auto deflate_rem = [&](const Eigen::VectorXd& v) {
      double vn2 = v.squaredNorm();
      if (vn2 <= 1e-12) return;
      for (int u = 0; u < M; ++u) {
        double proj = rem.col(u).dot(v) / vn2;
        rem.col(u) -= proj * v;
      }
    };

    if (use_anchor_in_latent) {
      P_psi_gs(0, 0) = 1.0;
      double max_sc = (!latent_source_cols.empty()) ? feat_scores[latent_source_cols[0]] : 0.0;
      coord_eff_score[0] = std::max(max_sc, 10.0 / std::max(1, N));
      deflate_rem(centered.col(0));
    }

    int k_start = use_anchor_in_latent ? 1 : 0;
    // On dense continuous tables (M >= 12), allocate psi_1 to a supervised PLS residual direction orthogonalized to psi_0 (F2)
    if (M >= 12 && y_work && static_cast<int>(y_work->size()) == N && k_start < q) {
      Eigen::VectorXd res_y(N);
      if (task == TaskType::Regression) {
        double inv_ys = (y_std > 1e-8) ? (1.0 / y_std) : 1.0;
        for (int i = 0; i < N; ++i) {
          res_y(i) = (*y_work)[i] - (eta_anchor(i, 0) - y_mean) * inv_ys;
        }
      } else if (task == TaskType::Binary) {
        for (int i = 0; i < N; ++i) {
          double p = 1.0 / (1.0 + std::exp(-std::clamp(eta_anchor(i, 0), -25.0, 25.0)));
          res_y(i) = (*y_work)[i] - p;
        }
      } else {
        for (int i = 0; i < N; ++i) {
          int cls = std::clamp(static_cast<int>(std::llround((*y_work)[i])), 0, std::max(1, out_dim) - 1);
          double max_e = eta_anchor.row(i).maxCoeff();
          double se = 0.0;
          for (int c = 0; c < out_dim; ++c) se += std::exp(eta_anchor(i, c) - max_e);
          double p_c = std::exp(eta_anchor(i, cls) - max_e) / std::max(1e-30, se);
          res_y(i) = 1.0 - p_c;
        }
      }
      res_y.array() -= res_y.mean();
      if (use_anchor_in_latent) {
        double c0_sq = centered.col(0).squaredNorm();
        if (c0_sq > 1e-12) res_y -= (res_y.dot(centered.col(0)) / c0_sq) * centered.col(0);
      }
      Eigen::VectorXd w_pls(M);
      for (int u = 0; u < M; ++u) {
        w_pls(u) = rem.col(u).dot(res_y) / (orig_sq(u) + 1e-8 * N);
      }
      double wn = w_pls.norm();
      if (wn > 1e-12) {
        w_pls /= wn;
        P_psi_gs.block(1, k_start, M, 1) = w_pls;
        Eigen::VectorXd col_k = centered * P_psi_gs.col(k_start);
        if (use_anchor_in_latent) {
          double denom = centered.col(0).squaredNorm();
          if (denom > 1e-10) {
            double proj = col_k.dot(centered.col(0)) / denom;
            P_psi_gs.col(k_start) -= proj * P_psi_gs.col(0);
            col_k -= proj * centered.col(0);
          }
        }
        double col_sq = col_k.squaredNorm();
        double res_sq = res_y.squaredNorm();
        double dot_yr = col_k.dot(res_y);
        double r2_pls = (col_sq > 1e-12 && res_sq > 1e-12) ? ((dot_yr * dot_yr) / (col_sq * res_sq)) : 0.0;
        double min_r2_pls = std::max(0.02, 24.0 / static_cast<double>(std::max(1, N)));
        if (col_sq > 1e-8 * N && r2_pls > min_r2_pls) {
          coord_eff_score[k_start] = std::max(r2_pls, 10.0 / std::max(1, N));
          deflate_rem(col_k);
          k_start++;
        } else {
          P_psi_gs.col(k_start).setZero();
        }
      }
    }

    for (int k = k_start; k < q; ++k) {
      std::vector<double> eff_s(M, 0.0);
      int u_best = -1;
      double best_s = -1.0;
      for (int u = 0; u < M; ++u) {
        double var_ratio = std::clamp(rem.col(u).squaredNorm() / orig_sq(u), 0.0, 1.0);
        double es = feat_scores[latent_source_cols[u]] * var_ratio;
        eff_s[u] = es;
        if (es > best_s) {
          best_s = es;
          u_best = u;
        }
      }
      if (best_s <= 0.0) {
        coord_eff_score[k] = 0.0;
        double best_vr = -1.0;
        u_best = -1;
        for (int u = 0; u < M; ++u) {
          double vr = std::clamp(rem.col(u).squaredNorm() / orig_sq(u), 0.0, 1.0);
          if (vr > best_vr) {
            best_vr = vr;
            u_best = u;
          }
        }
        best_s = 0.0;
      } else {
        coord_eff_score[k] = best_s;
      }
      if (u_best < 0 || rem.col(u_best).squaredNorm() <= 1e-10) break;

      Eigen::VectorXd w_comb = Eigen::VectorXd::Zero(M);
      w_comb(u_best) = 1.0;
      if (best_s > 0.0) {
        double best_nrm = std::sqrt(std::max(1e-12, rem.col(u_best).squaredNorm()));
        for (int u = 0; u < M; ++u) {
          if (u == u_best || eff_s[u] < 0.75 * best_s) continue;
          double u_nrm = std::sqrt(std::max(1e-12, rem.col(u).squaredNorm()));
          double r_u = rem.col(u).dot(rem.col(u_best)) / (u_nrm * best_nrm);
          if (std::abs(r_u) >= 0.50) {
            double rel = eff_s[u] / best_s;
            w_comb(u) = (rel * rel) * r_u;
          }
        }
      }
      double wn = w_comb.norm();
      if (wn > 1e-12) w_comb /= wn;
      P_psi_gs.block(1, k, M, 1) = w_comb;

      Eigen::VectorXd col_k = centered * P_psi_gs.col(k);
      double pre_sq = col_k.squaredNorm();
      for (int prev = 0; prev < k; ++prev) {
        Eigen::VectorXd prev_v = centered * P_psi_gs.col(prev);
        double denom = prev_v.squaredNorm();
        if (denom > 1e-10) {
          double proj = col_k.dot(prev_v) / denom;
          P_psi_gs.col(k) -= proj * P_psi_gs.col(prev);
          col_k -= proj * prev_v;
        }
      }
      double post_sq = col_k.squaredNorm();
      if (pre_sq <= 1e-12 || post_sq < 1e-4 * pre_sq) {
        P_psi_gs.col(k).setZero();
        coord_eff_score[k] = 0.0;
        deflate_rem(centered.block(0, 1, N, M) * w_comb);
        continue;
      }
      deflate_rem(col_k);
    }

    Eigen::MatrixXd psi = raw * P_psi_gs;
    psi_mean = Eigen::VectorXd::Zero(q);
    psi_inv_std = Eigen::VectorXd::Ones(q);
    double noise_scale = 1.5 / static_cast<double>(std::max(12, std::min(N, 32768)));
    for (int m = 0; m < q; ++m) {
      double mu = psi.col(m).mean();
      double ss = (psi.col(m).array() - mu).square().sum();
      double sd = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
      double sc = coord_eff_score[m];
      double gamma_m = (m == 0 && use_anchor_in_latent)
                           ? 1.0
                           : ((sc > 0.0) ? std::min(1.0, std::sqrt(sc / std::max(1e-12, noise_scale))) : 0.0);
      psi_mean(m) = mu;
      psi_inv_std(m) = (sd > 1e-8 && std::isfinite(sd)) ? (gamma_m / sd) : 0.0;
    }
    train_psi = extract_latent(grid, eta_anchor);
  }
};

} // namespace tabweave

#endif // TABWEAVE_SPECTRAL_ANCHOR_HPP

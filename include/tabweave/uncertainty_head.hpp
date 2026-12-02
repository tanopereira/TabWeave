#ifndef TABWEAVE_UNCERTAINTY_HEAD_HPP
#define TABWEAVE_UNCERTAINTY_HEAD_HPP

#include "math_primitives.hpp"
#include "quantized_grid.hpp"
#include "spectral_anchor.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace tabweave {

class CalibratedUncertaintyHead {
public:
  bool active = false;
  double y_std = 1.0;
  double inv_bw = 1.0;
  double tau_nugget = 0.05;
  double c0 = 0.0;
  double c_gp = 1.0;
  double c_ens = 0.0;
  double min_se = 1e-6;

  std::vector<int> cont_cols;
  std::vector<int> cat_cols;
  Eigen::VectorXd cont_weights;
  Eigen::VectorXd cat_weights;
  Eigen::MatrixXd lm_cont;        // M x d_cont
  std::vector<uint8_t> lm_cat;    // M * d_cat row-major
  Eigen::MatrixXd L_chol;         // M x M lower triangular factor of (K_MM + tau_nugget * I)

  void reset() {
    active = false;
    y_std = 1.0;
    inv_bw = 1.0;
    tau_nugget = 0.05;
    c0 = 0.0;
    c_gp = 1.0;
    c_ens = 0.0;
    min_se = 1e-6;
    cont_cols.clear();
    cat_cols.clear();
    cont_weights.resize(0);
    cat_weights.resize(0);
    lm_cont.resize(0, 0);
    lm_cat.clear();
    L_chol.resize(0, 0);
  }

  void fit(const DualFeatureGrid& feature_grid,
           const EncodedGrid& grid,
           const SpectralAnchor& anchor,
           const double* y_raw,
           const Eigen::MatrixXd& oof_eta,
           const Eigen::VectorXd* tree_std,
           const Eigen::VectorXd* nn_std,
           TaskType task,
           int out_dim,
           bool surrogate_mode = false,
           double nystrom_bw_mult = 1.0,
           const double* sample_weight = nullptr) {
    reset();
    const int N = grid.n_rows;
    const int D = grid.n_cols;
    if (N <= 1 || D <= 0 || !y_raw || oof_eta.rows() != N || oof_eta.cols() < 1) return;

    double y_sd_use = (task == TaskType::Regression && std::isfinite(anchor.y_std) && anchor.y_std > 1e-12)
                          ? anchor.y_std
                          : 1.0;
    y_std = y_sd_use;
    min_se = std::max(1e-6 * y_std, 1e-8);

    // 1. Collect mixed continuous + nominal categorical columns
    std::vector<int> order(D);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      double sa = (a < static_cast<int>(anchor.feat_scores.size())) ? anchor.feat_scores[a] : 0.0;
      double sb = (b < static_cast<int>(anchor.feat_scores.size())) ? anchor.feat_scores[b] : 0.0;
      return (sa != sb) ? (sa > sb) : (a < b);
    });

    for (int u = 0; u < D; ++u) {
      int j = order[u];
      if (j < 0 || j >= static_cast<int>(feature_grid.cols.size())) continue;
      const ColumnSummary& cs = feature_grid.cols[j];
      if (cs.is_constant) continue;
      if (cs.is_categorical && cs.n_unique >= 3) {
        if (static_cast<int>(cat_cols.size()) < 32) cat_cols.push_back(j);
      } else {
        if (static_cast<int>(cont_cols.size()) < 64) cont_cols.push_back(j);
      }
    }
    const int d_cont = static_cast<int>(cont_cols.size());
    const int d_cat = static_cast<int>(cat_cols.size());
    if (d_cont == 0 && d_cat == 0) {
      // Degenerate all-constant features: keep simple residual scale
      double w_sum = 0.0, ss = 0.0;
      for (int i = 0; i < N; ++i) {
        double wi = sample_weight ? std::max(0.0, sample_weight[i]) : 1.0;
        double e = row_residual(i, y_raw, oof_eta, task, out_dim);
        w_sum += wi;
        ss += wi * e * e;
      }
      double mse = (w_sum > 1e-12) ? (ss / w_sum) : (y_std * y_std);
      c0 = std::max(min_se * min_se, mse);
      c_gp = 0.0;
      c_ens = 0.0;
      active = true;
      return;
    }

    cont_weights.resize(d_cont);
    for (int u = 0; u < d_cont; ++u) {
      int j = cont_cols[u];
      double g = (j < anchor.eb_gate.size()) ? std::max(0.25, anchor.eb_gate(j)) : 1.0;
      double zsd = (j < static_cast<int>(anchor.z_col_sd.size())) ? std::max(1e-4, anchor.z_col_sd[j]) : 1.0;
      cont_weights(u) = std::sqrt(g) / zsd;
    }

    cat_weights.resize(d_cat);
    const double cat_norm = std::max(1.0, std::sqrt(static_cast<double>(d_cont + d_cat)));
    for (int u = 0; u < d_cat; ++u) {
      int j = cat_cols[u];
      double g = (j < anchor.eb_gate.size()) ? std::max(0.25, anchor.eb_gate(j)) : 1.0;
      cat_weights(u) = g / cat_norm;
    }

    // 2. Deterministic landmark selection (exact GP for N <= 256, Nystrom landmarks otherwise)
    const int M = (N <= 256) ? N : 128;
    std::vector<int> lm_idx(M);
    for (int m = 0; m < M; ++m) {
      lm_idx[m] = (M == N) ? m : static_cast<int>((static_cast<int64_t>(m) * N) / M);
    }

    lm_cont.resize(M, d_cont);
    for (int u = 0; u < d_cont; ++u) {
      const float* zc = grid.z_soft.col(cont_cols[u]).data();
      double sc = cont_weights(u);
      for (int m = 0; m < M; ++m) {
        lm_cont(m, u) = static_cast<double>(zc[lm_idx[m]]) * sc;
      }
    }
    lm_cat.resize(static_cast<size_t>(M) * static_cast<size_t>(d_cat));
    for (int m = 0; m < M; ++m) {
      int r = lm_idx[m];
      for (int u = 0; u < d_cat; ++u) {
        const uint8_t* bc = grid.bin_col(cat_cols[u]);
        lm_cat[static_cast<size_t>(m) * d_cat + u] = bc[r];
      }
    }

    // 3. Median pairwise distance bandwidth over continuous landmarks
    double bw = 1.0;
    if (d_cont > 0 && M >= 2) {
      std::vector<double> dists;
      const int max_pairs = 1024;
      if (M <= 45) {
        dists.reserve(M * (M - 1) / 2);
        for (int a = 0; a < M; ++a) {
          for (int b = a + 1; b < M; ++b) {
            double d2 = (lm_cont.row(a) - lm_cont.row(b)).squaredNorm();
            if (d2 > 1e-12) dists.push_back(std::sqrt(d2));
          }
        }
      } else {
        dists.reserve(max_pairs);
        uint64_t rng_s = 0x517cc1b727220a95ULL ^ static_cast<uint64_t>(N * 131 + D);
        for (int t = 0; t < max_pairs; ++t) {
          rng_s = math::splitmix64(rng_s);
          int a = static_cast<int>(math::lemire_range(rng_s, static_cast<uint32_t>(M)));
          rng_s = math::splitmix64(rng_s);
          int b = static_cast<int>(math::lemire_range(rng_s, static_cast<uint32_t>(M)));
          if (a == b) continue;
          double d2 = (lm_cont.row(a) - lm_cont.row(b)).squaredNorm();
          if (d2 > 1e-12) dists.push_back(std::sqrt(d2));
        }
      }
      if (!dists.empty()) {
        std::nth_element(dists.begin(), dists.begin() + dists.size() / 2, dists.end());
        bw = std::clamp(dists[dists.size() / 2], 0.35, 20.0);
      } else {
        bw = std::sqrt(static_cast<double>(d_cont));
      }
    }
    if (std::isfinite(nystrom_bw_mult) && nystrom_bw_mult > 0.0) {
      bw = std::clamp(bw * nystrom_bw_mult, 0.15, 40.0);
    }
    inv_bw = 1.0 / std::max(1e-6, bw);

    // 4. Calibration rows + OOF residuals
    const int n_cal = (N <= 2048) ? N : 2048;
    std::vector<int> cal_idx(n_cal);
    for (int ci = 0; ci < n_cal; ++ci) {
      cal_idx[ci] = (n_cal == N) ? ci : static_cast<int>((static_cast<int64_t>(ci) * N) / n_cal);
    }

    std::vector<double> cal_e(n_cal, 0.0);
    std::vector<double> cal_w(n_cal, 1.0);
    double w_sum = 0.0;
    double ss_err = 0.0;
    for (int ci = 0; ci < n_cal; ++ci) {
      int r = cal_idx[ci];
      double e = row_residual(r, y_raw, oof_eta, task, out_dim);
      double wi = sample_weight ? std::max(0.0, sample_weight[r]) : 1.0;
      cal_e[ci] = e;
      cal_w[ci] = wi;
      w_sum += wi;
      ss_err += wi * e * e;
    }
    double oof_mse = (w_sum > 1e-12) ? (ss_err / w_sum) : (0.05 * y_std * y_std);
    double rel_mse = oof_mse / std::max(1e-12, y_std * y_std);
    tau_nugget = surrogate_mode
                     ? std::clamp(0.10 * rel_mse, 1e-4, 0.25)
                     : std::clamp(0.20 * rel_mse, 1e-4, 0.35);

    // 5. Build K_MM + tau_nugget * I and Cholesky factor
    Eigen::MatrixXd K_mm(M, M);
    constexpr double kSqrt3 = 1.7320508075688772;
    for (int a = 0; a < M; ++a) {
      K_mm(a, a) = 1.0 + tau_nugget;
      for (int b = a + 1; b < M; ++b) {
        double km_c = 1.0;
        if (d_cont > 0) {
          double d = std::sqrt((lm_cont.row(a) - lm_cont.row(b)).squaredNorm()) * inv_bw;
          double t = kSqrt3 * d;
          km_c = (1.0 + t) * std::exp(-std::min(80.0, t));
        }
        double km_cat = 1.0;
        if (d_cat > 0) {
          double sum_g = 0.0;
          const uint8_t* ba = lm_cat.data() + static_cast<size_t>(a) * d_cat;
          const uint8_t* bb = lm_cat.data() + static_cast<size_t>(b) * d_cat;
          for (int u = 0; u < d_cat; ++u) {
            if (ba[u] != bb[u]) sum_g += cat_weights(u);
          }
          if (sum_g > 0.0) km_cat = std::exp(-std::min(80.0, sum_g));
        }
        double kv = km_c * km_cat;
        K_mm(a, b) = kv;
        K_mm(b, a) = kv;
      }
    }

    Eigen::LLT<Eigen::MatrixXd> llt;
    const double jitters[4] = {0.0, 1e-4, 1e-3, 1e-2};
    bool chol_ok = false;
    for (double jit : jitters) {
      if (jit > 0.0) {
        for (int a = 0; a < M; ++a) K_mm(a, a) += jit;
        tau_nugget += jit;
      }
      llt.compute(K_mm);
      if (llt.info() == Eigen::Success) {
        chol_ok = true;
        break;
      }
    }
    if (!chol_ok) {
      L_chol = Eigen::MatrixXd::Identity(M, M);
    } else {
      L_chol = llt.matrixL();
    }

    // 6. Compute raw GP variance on calibration rows (exact LOO variance when M == N)
    std::vector<double> cal_v_gp(n_cal, 0.0);
    if (M == N && n_cal == N && chol_ok) {
      Eigen::MatrixXd A_inv = llt.solve(Eigen::MatrixXd::Identity(M, M));
      for (int i = 0; i < M; ++i) {
        double diag = std::max(1e-9, A_inv(i, i));
        cal_v_gp[i] = std::clamp((1.0 / diag) - tau_nugget, 0.0, 1.0);
      }
    } else {
      std::vector<double> row_u(d_cont);
      std::vector<uint8_t> row_b(d_cat);
      Eigen::VectorXd kv_buf(M);
      for (int ci = 0; ci < n_cal; ++ci) {
        cal_v_gp[ci] = eval_gp_var_row(grid, cal_idx[ci], row_u, row_b, kv_buf);
      }
    }

    // 7. Ensemble variance signal s_ens^2 = tree_std^2 + nn_std^2
    std::vector<double> cal_v_ens(n_cal, 0.0);
    double v_gp_mean = 0.0, v_ens_mean = 0.0;
    for (int ci = 0; ci < n_cal; ++ci) {
      int r = cal_idx[ci];
      double ts = (tree_std && r < tree_std->size() && std::isfinite((*tree_std)(r))) ? (*tree_std)(r) : 0.0;
      double ns = (nn_std && r < nn_std->size() && std::isfinite((*nn_std)(r))) ? (*nn_std)(r) : 0.0;
      double se2 = ts * ts + ns * ns;
      cal_v_ens[ci] = se2;
      v_gp_mean += cal_v_gp[ci];
      v_ens_mean += se2;
    }
    v_gp_mean /= static_cast<double>(n_cal);
    v_ens_mean /= static_cast<double>(n_cal);

    const double gp_norm = std::max(1e-6, v_gp_mean);
    const bool has_ens = (v_ens_mean > 1e-11);
    const double ens_norm = has_ens ? v_ens_mean : 1.0;

    // 8. Simplex grid search minimizing weighted OOF Gaussian NLL
    double best_nll = std::numeric_limits<double>::infinity();
    double best_a0 = surrogate_mode ? 0.1 : 0.2;
    double best_agp = surrogate_mode ? 0.9 : 0.8;
    double best_aens = 0.0;
    double best_s2 = std::max(1e-6 * y_std * y_std, oof_mse);
    if (w_sum <= 1e-12) w_sum = static_cast<double>(n_cal);

    const int min_gp_step = surrogate_mode ? 4 : 1; // >= 0.4 in surrogate_mode, >= 0.1 otherwise
    const int max_a0_step = surrogate_mode ? 2 : 9; // <= 0.2 in surrogate_mode
    for (int i_gp = min_gp_step; i_gp <= 10; ++i_gp) {
      for (int i_ens = 0; i_ens <= 10 - i_gp; ++i_ens) {
        if (!has_ens && i_ens > 0) continue;
        int i_0 = 10 - i_gp - i_ens;
        if (i_0 > max_a0_step) continue;

        double a0 = 0.1 * static_cast<double>(i_0);
        double agp = 0.1 * static_cast<double>(i_gp);
        double aens = 0.1 * static_cast<double>(i_ens);

        double num = 0.0;
        for (int ci = 0; ci < n_cal; ++ci) {
          double ui = a0 + agp * (cal_v_gp[ci] / gp_norm) + (has_ens ? aens * (cal_v_ens[ci] / ens_norm) : 0.0);
          ui = std::max(1e-4, ui);
          double e = cal_e[ci];
          num += cal_w[ci] * (e * e) / ui;
        }
        double s2 = std::max(1e-12 * y_std * y_std, num / w_sum);
        double nll = 0.0;
        for (int ci = 0; ci < n_cal; ++ci) {
          double ui = std::max(1e-4, a0 + agp * (cal_v_gp[ci] / gp_norm) + (has_ens ? aens * (cal_v_ens[ci] / ens_norm) : 0.0));
          double sig2 = std::max(1e-12 * y_std * y_std, s2 * ui);
          double e = cal_e[ci];
          nll += cal_w[ci] * (std::log(sig2) + (e * e) / sig2);
        }
        nll /= w_sum;
        if (std::isfinite(nll) && nll < best_nll) {
          best_nll = nll;
          best_a0 = a0;
          best_agp = agp;
          best_aens = aens;
          best_s2 = s2;
        }
      }
    }

    if (surrogate_mode) {
      double surrogate_floor = std::max(1e-4 * y_std * y_std, oof_mse);
      best_s2 = std::max(best_s2, surrogate_floor);
    }

    c0 = best_s2 * best_a0;
    c_gp = best_s2 * best_agp / gp_norm;
    c_ens = has_ens ? (best_s2 * best_aens / ens_norm) : 0.0;
    active = true;
  }

  Eigen::VectorXd predict_se(const EncodedGrid& test_grid,
                             const Eigen::VectorXd* tree_std,
                             const Eigen::VectorXd* nn_std) const {
    const int N = test_grid.n_rows;
    Eigen::VectorXd se(N);
    if (N <= 0) return se;
    if (!active) {
      se.setConstant(min_se);
      return se;
    }
    const int d_cont = static_cast<int>(cont_cols.size());
    const int d_cat = static_cast<int>(cat_cols.size());
    const int M = static_cast<int>(lm_cont.rows());
    const double min_var = min_se * min_se;

    if (M <= 0 || L_chol.rows() != M || c_gp <= 0.0) {
      for (int i = 0; i < N; ++i) {
        double ts = (tree_std && i < tree_std->size() && std::isfinite((*tree_std)(i))) ? (*tree_std)(i) : 0.0;
        double ns = (nn_std && i < nn_std->size() && std::isfinite((*nn_std)(i))) ? (*nn_std)(i) : 0.0;
        double var = std::max(min_var, c0 + c_ens * (ts * ts + ns * ns));
        se(i) = std::sqrt(var);
      }
      return se;
    }

#ifdef _OPENMP
#pragma omp parallel if (N >= 64 && M >= 8)
#endif
    {
      std::vector<double> row_u(d_cont);
      std::vector<uint8_t> row_b(d_cat);
      Eigen::VectorXd kv_buf(M);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int i = 0; i < N; ++i) {
        double v_gp = eval_gp_var_row(test_grid, i, row_u, row_b, kv_buf);
        double ts = (tree_std && i < tree_std->size() && std::isfinite((*tree_std)(i))) ? (*tree_std)(i) : 0.0;
        double ns = (nn_std && i < nn_std->size() && std::isfinite((*nn_std)(i))) ? (*nn_std)(i) : 0.0;
        double var = std::max(min_var, c0 + c_gp * v_gp + c_ens * (ts * ts + ns * ns));
        se(i) = std::sqrt(var);
      }
    }
    return se;
  }

private:
  static inline double row_residual(int r, const double* y_raw, const Eigen::MatrixXd& oof_eta,
                                    TaskType task, int out_dim) {
    if (task == TaskType::Regression) {
      return y_raw[r] - oof_eta(r, 0);
    }
    if (task == TaskType::Binary) {
      double e = std::clamp(oof_eta(r, 0), -25.0, 25.0);
      double p = 1.0 / (1.0 + std::exp(-e));
      double y = (y_raw[r] > 0.5) ? 1.0 : 0.0;
      return y - p;
    }
    int cls = std::clamp(static_cast<int>(std::llround(y_raw[r])), 0, std::max(1, out_dim) - 1);
    double max_e = oof_eta(r, 0);
    for (int c = 1; c < out_dim; ++c) max_e = std::max(max_e, oof_eta(r, c));
    double sum_exp = 0.0;
    for (int c = 0; c < out_dim; ++c) sum_exp += std::exp(oof_eta(r, c) - max_e);
    double p_cls = std::exp(oof_eta(r, cls) - max_e) / std::max(1e-12, sum_exp);
    return 1.0 - p_cls;
  }

  inline double eval_gp_var_row(const EncodedGrid& grid, int row,
                                std::vector<double>& row_u,
                                std::vector<uint8_t>& row_b,
                                Eigen::VectorXd& kv_buf) const {
    const int d_cont = static_cast<int>(cont_cols.size());
    const int d_cat = static_cast<int>(cat_cols.size());
    const int M = static_cast<int>(lm_cont.rows());
    const int N = grid.n_rows;
    if (M <= 0 || L_chol.rows() != M) return 1.0;

    for (int u = 0; u < d_cont; ++u) {
      row_u[u] = static_cast<double>(grid.z_soft(row, cont_cols[u])) * cont_weights(u);
    }
    for (int u = 0; u < d_cat; ++u) {
      row_b[u] = grid.bins[static_cast<size_t>(cat_cols[u]) * static_cast<size_t>(N) + row];
    }

    constexpr double kSqrt3 = 1.7320508075688772;
    for (int m = 0; m < M; ++m) {
      double km_c = 1.0;
      if (d_cont > 0) {
        double d2 = 0.0;
        for (int u = 0; u < d_cont; ++u) {
          double diff = row_u[u] - lm_cont(m, u);
          d2 += diff * diff;
        }
        double t = kSqrt3 * std::sqrt(d2) * inv_bw;
        km_c = (1.0 + t) * std::exp(-std::min(80.0, t));
      }
      double km_cat = 1.0;
      if (d_cat > 0) {
        double sum_g = 0.0;
        const uint8_t* bm = lm_cat.data() + static_cast<size_t>(m) * d_cat;
        for (int u = 0; u < d_cat; ++u) {
          if (row_b[u] != bm[u]) sum_g += cat_weights(u);
        }
        if (sum_g > 0.0) km_cat = std::exp(-std::min(80.0, sum_g));
      }
      kv_buf(m) = km_c * km_cat;
    }

    // Solve L_chol * v = k(x, M) via forward substitution
    for (int i = 0; i < M; ++i) {
      double s = kv_buf(i);
      for (int j = 0; j < i; ++j) s -= L_chol(i, j) * kv_buf(j);
      double diag = L_chol(i, i);
      kv_buf(i) = (std::abs(diag) > 1e-12) ? (s / diag) : 0.0;
    }
    double norm2 = kv_buf.squaredNorm();
    return std::clamp(1.0 - norm2, 0.0, 1.0);
  }
};

} // namespace tabweave

#endif // TABWEAVE_UNCERTAINTY_HEAD_HPP

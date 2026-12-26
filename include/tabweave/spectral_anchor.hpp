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

struct NystromBlock {
  std::vector<int> cols;
  Eigen::VectorXf col_scales;
  int kernel_type = 0; // 0 = Matern-3/2, 1 = RBF
  Eigen::MatrixXf landmarks;     // M x d_blk (scaled by col_scales)
  Eigen::VectorXf lm_sq_norms;   // M
  Eigen::MatrixXd inv_sqrt_K;    // M x r_blk (double for accuracy + deterministic sign)
  Eigen::MatrixXf inv_sqrt_K_f32;
  int n_cols_out() const { return static_cast<int>(inv_sqrt_K.cols()); }
};

class SpectralAnchor {
public:
  TaskType task = TaskType::Regression;
  int n_cols = 0;
  int n_miss_cols = 0;
  int out_dim = 1;
  int n_poly = 0;
  int n_kernel_cols = 0;
  int p_total = 1;
  int latent_dim = 4;
  bool use_f32_nystrom = false;

  // Target normalization (for Regression)
  double y_mean = 0.0;
  double y_std = 1.0;
  std::vector<double> base_logits; // prior class logits (out_dim)

  // Feature screening & importance weights
  std::vector<double> feat_scores;
  std::vector<double> feat_bin_scores;
  std::vector<double> feat_spec_scores;
  std::vector<double> z_col_sd;
  Eigen::VectorXd eb_gate; // length n_cols
  double eb_g_min = 0.25;
  DiscreteTargetEncoder disc_te;

  // Basis parameters
  std::vector<int> poly_cols;
  double sigma_bw = 1.0;
  std::vector<NystromBlock> nystrom_blocks;
  std::vector<HingeSpec> hinges;
  std::vector<PairInteraction> pairs;

  // Basis column standardization (for non-intercept columns 0 .. p_total - 2)
  Eigen::VectorXd phi_mean;
  Eigen::VectorXd phi_inv_std;
  Eigen::VectorXd col_penalty_mult; // length p_total

  // Solved ridge / IRLS weights (p_total x out_dim)
  Eigen::MatrixXd W_anchor;
  double selected_lambda = 1.0;
  double selected_lam_rel = 0.0;

  // Latent projection psi(X) = Phi_nl_and_raw * P_psi (standardized)
  bool use_anchor_in_latent = true;
  std::vector<int> latent_source_cols; // top active feature cols for latent coordinates
  Eigen::MatrixXd P_psi_gs;            // Gram-Schmidt orthogonalizer
  Eigen::VectorXd psi_mean;
  Eigen::VectorXd psi_inv_std;

  // Training out-of-sample logits (N x out_dim) and latent matrix (N x q)
  Eigen::MatrixXd train_loo_eta;
  Eigen::MatrixXd train_psi;

  void clear_train_cache() {
    disc_te.clear_train_cache();
    train_loo_eta.resize(0, 0);
    train_psi.resize(0, 0);
  }

  // Build design matrix rows [row_start, row_start + nc) into Phi_out(nc, p_total)
  void build_basis_rows(const EncodedGrid& grid, int row_start, int nc,
                        bool apply_col_std, bool use_train_oof,
                        const Eigen::MatrixXf* te_cached,
                        Eigen::MatrixXd& Phi_out) const {
    Phi_out.resize(nc, p_total);
    if (nc <= 0) return;

    const int off_lin = 0;
    const int off_miss = off_lin + n_cols;
    const int off_te = off_miss + n_miss_cols;
    const int n_te = disc_te.n_te_cols;
    const int off_poly = off_te + n_te;
    const int n_poly_here = static_cast<int>(poly_cols.size());
    const int off_kern = off_poly + 2 * n_poly_here;
    const int off_hinge = off_kern + n_kernel_cols;
    const int n_hinge = static_cast<int>(hinges.size());
    const int off_pair = off_hinge + n_hinge;
    const int n_pair = static_cast<int>(pairs.size());

    // 1. Unweighted linear soft-clipped features (ARD applied via col_penalty_mult)
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_cols >= 4 && (nc >= 256 || static_cast<int64_t>(n_cols) * nc >= 65536))
#endif
    for (int j = 0; j < n_cols; ++j) {
      const float* zc = grid.z_soft.col(j).data() + row_start;
      double* dst = Phi_out.col(off_lin + j).data();
      for (int i = 0; i < nc; ++i) {
        dst[i] = static_cast<double>(zc[i]);
      }
    }

    // 2. Missingness indicators
    for (int m = 0; m < n_miss_cols; ++m) {
      const float* mc = grid.miss_ind.col(m).data() + row_start;
      double* dst = Phi_out.col(off_miss + m).data();
      for (int i = 0; i < nc; ++i) {
        dst[i] = static_cast<double>(mc[i]);
      }
    }

    // 2b. Out-of-fold Empirical-Bayes discrete target statistics
    if (n_te > 0) {
      Eigen::MatrixXf TE_local;
      const Eigen::MatrixXf* TE_ptr = te_cached;
      if (!TE_ptr) {
        TE_local = disc_te.encode(grid, use_train_oof);
        TE_ptr = &TE_local;
      }
      int src_off = te_cached ? row_start : row_start;
      (void)src_off;
      for (int t = 0; t < n_te && t < TE_ptr->cols(); ++t) {
        const float* tc = TE_ptr->col(t).data() + row_start;
        double* dst = Phi_out.col(off_te + t).data();
        for (int i = 0; i < nc; ++i) {
          dst[i] = static_cast<double>(tc[i]);
        }
      }
    }

    // 3. Unweighted Hermite quadratic / cubic polynomials for top active features
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_poly_here >= 4 && nc >= 256)
#endif
    for (int p = 0; p < n_poly_here; ++p) {
      int j = poly_cols[p];
      const float* zc = grid.z_soft.col(j).data() + row_start;
      double* dst2 = Phi_out.col(off_poly + 2 * p).data();
      double* dst3 = Phi_out.col(off_poly + 2 * p + 1).data();
      for (int i = 0; i < nc; ++i) {
        double zb = math::soft_clip(static_cast<double>(zc[i]), 3.5);
        dst2[i] = zb * zb - 1.0;
        dst3[i] = zb * (zb * zb - 3.0) * 0.25;
      }
    }

    // 4. Multi-scale deterministic Nystrom kernels (Matern-3/2, coarse RBF, top-6 subspace)
    int k_cur = off_kern;
    for (const auto& blk : nystrom_blocks) {
      int M = static_cast<int>(blk.landmarks.rows());
      int d_blk = static_cast<int>(blk.cols.size());
      int r_blk = blk.n_cols_out();
      if (M <= 0 || d_blk <= 0 || r_blk <= 0) continue;

      Eigen::MatrixXf X_blk(nc, d_blk);
      Eigen::VectorXf x_sq = Eigen::VectorXf::Zero(nc);
      for (int u = 0; u < d_blk; ++u) {
        const float* zc = grid.z_soft.col(blk.cols[u]).data() + row_start;
        float sc = blk.col_scales(u);
        float* dst = X_blk.col(u).data();
        for (int i = 0; i < nc; ++i) {
          float v = zc[i] * sc;
          dst[i] = v;
          x_sq(i) += v * v;
        }
      }
      Eigen::MatrixXf D2(nc, M);
      math::gemm_f32_raw(false, true, nc, M, d_blk,
                         X_blk.data(), nc,
                         blk.landmarks.data(), M,
                         D2.data(), nc, -2.0f, 0.0f);
      Eigen::MatrixXf K_nm_f(nc, M);
      const bool is_rbf = (blk.kernel_type == 1);
#ifdef _OPENMP
#pragma omp parallel if (M >= 16 && nc >= 256)
#endif
      {
        std::vector<float> exp_buf;
        if (!is_rbf) exp_buf.resize(nc);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int j = 0; j < M; ++j) {
          float lsq = blk.lm_sq_norms(j);
          const float* d2_col = D2.col(j).data();
          float* arg_col = K_nm_f.col(j).data();
          float* out_col = D2.col(j).data();
          if (is_rbf) {
            for (int i = 0; i < nc; ++i) {
              float d2 = x_sq(i) + lsq + d2_col[i];
              if (d2 < 0.0f) d2 = 0.0f;
              arg_col[i] = std::max(-80.0f, -0.5f * d2);
            }
            math::vexp_f32(nc, arg_col, out_col);
          } else {
            constexpr float kSqrt3 = 1.7320508075688772f;
            for (int i = 0; i < nc; ++i) {
              float d2 = x_sq(i) + lsq + d2_col[i];
              if (d2 < 0.0f) d2 = 0.0f;
              float t = kSqrt3 * std::sqrt(d2);
              out_col[i] = t;
              arg_col[i] = -std::min(80.0f, t);
            }
            math::vexp_f32(nc, arg_col, exp_buf.data());
            for (int i = 0; i < nc; ++i) {
              out_col[i] = (1.0f + out_col[i]) * exp_buf[i];
            }
          }
        }
      }
      if (use_f32_nystrom && blk.inv_sqrt_K_f32.rows() == M && blk.inv_sqrt_K_f32.cols() == r_blk) {
        Eigen::MatrixXf Proj_f32(nc, r_blk);
        math::gemm_f32_raw(false, false, nc, r_blk, M,
                           D2.data(), nc,
                           blk.inv_sqrt_K_f32.data(), M,
                           Proj_f32.data(), nc, 1.0f, 0.0f);
        Phi_out.middleCols(k_cur, r_blk) = Proj_f32.cast<double>();
      } else {
        Eigen::MatrixXd K_nm = D2.cast<double>();
        math::gemm_f64_raw(false, false, nc, r_blk, M,
                           K_nm.data(), nc,
                           blk.inv_sqrt_K.data(), M,
                           Phi_out.col(k_cur).data(), nc, 1.0, 0.0);
      }
      k_cur += r_blk;
    }

    // 5. Quantile hinge basis functions
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_hinge >= 4 && nc >= 256)
#endif
    for (int hi = 0; hi < n_hinge; ++hi) {
      const auto& hg = hinges[hi];
      const float* zc = grid.z_soft.col(hg.col).data() + row_start;
      double* dst = Phi_out.col(off_hinge + hi).data();
      float thr = hg.threshold;
      float sgn = hg.sign;
      double sc = hg.scale;
      for (int i = 0; i < nc; ++i) {
        double diff = (static_cast<double>(zc[i]) - static_cast<double>(thr)) * static_cast<double>(sgn);
        dst[i] = (diff > 0.0) ? (math::soft_clip(diff, 4.5) * sc) : 0.0;
      }
    }

    // 6. Screened pairwise bilinear interactions
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_pair >= 4 && nc >= 256)
#endif
    for (int pi = 0; pi < n_pair; ++pi) {
      const auto& pr = pairs[pi];
      const float* z1 = grid.z_soft.col(pr.j1).data() + row_start;
      const float* z2 = grid.z_soft.col(pr.j2).data() + row_start;
      double* dst = Phi_out.col(off_pair + pi).data();
      for (int i = 0; i < nc; ++i) {
        double z1b = math::soft_clip(static_cast<double>(z1[i]), 3.5);
        double z2b = math::soft_clip(static_cast<double>(z2[i]), 3.5);
        dst[i] = z1b * z2b;
      }
    }

    // 7. Unpenalized intercept column
    Phi_out.col(p_total - 1).setOnes();

    if (apply_col_std && phi_mean.size() == p_total - 1 && phi_inv_std.size() == p_total - 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (p_total >= 8 && nc >= 256)
#endif
      for (int c = 0; c < p_total - 1; ++c) {
        double m = phi_mean(c);
        double inv_s = phi_inv_std(c);
        double* dst = Phi_out.col(c).data();
        if (c >= off_poly) {
          for (int i = 0; i < nc; ++i) {
            dst[i] = math::soft_clip((dst[i] - m) * inv_s, 6.0);
          }
        } else {
          for (int i = 0; i < nc; ++i) {
            double x = (dst[i] - m) * inv_s;
            if (std::abs(x) > 6.0) {
              double ex = std::abs(x) - 6.0;
              x = std::copysign(6.0 + 4.0 * std::tanh(ex / 4.0), x);
            }
            dst[i] = x;
          }
        }
      }
    }
  }

  // Build design matrix Phi(N, p_total) from EncodedGrid (last col is intercept = 1.0)
  Eigen::MatrixXd build_basis(const EncodedGrid& grid, bool apply_col_std = true,
                              bool use_train_oof = false) const {
    Eigen::MatrixXd Phi;
    build_basis_rows(grid, 0, grid.n_rows, apply_col_std, use_train_oof, nullptr, Phi);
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
           bool use_ts_refinement = true, const double* sample_weight = nullptr,
           double nystrom_bw_mult = 1.0, bool force_kernel = false,
           const std::vector<int>* ext_shared_fold = nullptr, int ext_k_cv = -1,
           const EncodedGrid* val_grid = nullptr,
           double nystrom_mult = -1.0, int force_kernel_mode = -1,
           double lambda_mult = -1.0, int max_pairs_override = -1) {
    task = task_type;
    n_cols = grid.n_cols;
    n_miss_cols = grid.n_miss_cols;
    out_dim = (task == TaskType::Multiclass) ? std::max(2, num_classes) : 1;
    sigma_bw = 1.0;
    selected_lambda = 0.0;
    selected_lam_rel = 0.0;
    y_mean = 0.0;
    y_std = 1.0;
    int N = grid.n_rows;

    // 1. Target stats & prior logits
    base_logits.assign(out_dim, 0.0);
    nystrom_blocks.clear();
    n_kernel_cols = 0;
    use_f32_nystrom = (N >= 8000);
    if (N <= 0 || n_cols <= 0) {
      p_total = 1;
      latent_dim = 0;
      use_anchor_in_latent = false;
      W_anchor = Eigen::MatrixXd::Zero(1, out_dim);
      train_loo_eta = Eigen::MatrixXd::Zero(std::max(0, N), out_dim);
      train_psi = Eigen::MatrixXd::Zero(std::max(0, N), 0);
      feat_scores.assign(std::max(0, n_cols), 0.0);
      feat_bin_scores.assign(std::max(0, n_cols), 0.0);
      feat_spec_scores.assign(std::max(0, n_cols), 0.0);
      z_col_sd.assign(std::max(0, n_cols), 1.0);
      eb_gate = Eigen::VectorXd::Ones(std::max(0, n_cols));
      pairs.clear();
      return;
    }
    std::vector<double> y_work(N, 0.0);
    if (sample_weight) {
      double sum_w = 0.0;
      for (int i = 0; i < N; ++i) sum_w += sample_weight[i];
      double tot_w = std::max(1e-12, sum_w);
      if (task == TaskType::Regression) {
        double s = 0.0;
        for (int i = 0; i < N; ++i) s += sample_weight[i] * y_train[i];
        y_mean = s / tot_w;
        double ss = 0.0;
        for (int i = 0; i < N; ++i) {
          double d = y_train[i] - y_mean;
          ss += sample_weight[i] * d * d;
        }
        double denom_w = std::max(1.0, tot_w - 1.0);
        y_std = (N > 1) ? std::sqrt(ss / denom_w) : 1.0;
        if (!std::isfinite(y_std) || y_std < 1e-8) y_std = 1.0;
        for (int i = 0; i < N; ++i) y_work[i] = (y_train[i] - y_mean) / y_std;
      } else if (task == TaskType::Binary) {
        double pos = 0.0;
        for (int i = 0; i < N; ++i) {
          y_work[i] = (y_train[i] > 0.5) ? 1.0 : 0.0;
          pos += sample_weight[i] * y_work[i];
        }
        double p0 = std::clamp((pos + 1.0) / (tot_w + 2.0), 1e-4, 1.0 - 1e-4);
        base_logits[0] = std::log(p0 / (1.0 - p0));
      } else {
        std::vector<double> counts(out_dim, 1.0);
        for (int i = 0; i < N; ++i) {
          int c = std::clamp(static_cast<int>(std::llround(y_train[i])), 0, out_dim - 1);
          y_work[i] = static_cast<double>(c);
          counts[c] += sample_weight[i];
        }
        double tot = tot_w + static_cast<double>(out_dim);
        double mean_log = 0.0;
        for (int c = 0; c < out_dim; ++c) {
          base_logits[c] = std::log(counts[c] / tot);
          mean_log += base_logits[c];
        }
        mean_log /= static_cast<double>(out_dim);
        for (int c = 0; c < out_dim; ++c) base_logits[c] -= mean_log;
      }
    } else {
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
    }

    // 2. Stratified CV fold assignment + Fast Feature, Discrete Target & 2D Interaction Screening (F9)
    int k_cv_anchor = (N >= 100000) ? 3 : std::clamp(5, 2, std::max(2, std::min(5, N / 4)));
    std::vector<int> shared_fold;
    if (ext_shared_fold != nullptr && static_cast<int>(ext_shared_fold->size()) == N &&
        ext_k_cv >= 2 && ext_k_cv <= 10) {
      k_cv_anchor = ext_k_cv;
      shared_fold = *ext_shared_fold;
    } else {
      shared_fold = math::make_stratified_folds(
          y_work.data(), task, N, k_cv_anchor, static_cast<uint64_t>(seed) + 17ULL);
    }
    disc_te.fit(feature_grid, grid, y_work, task, out_dim, &shared_fold, k_cv_anchor, sample_weight, val_grid);
    screen_features_and_pairs(feature_grid, grid, y_work, seed, max_pairs_override);

    // 3. Construct adaptive basis specs (poly, multi-scale Nystrom, hinges, interactions)
    const double eff_nystrom_mult = (force_kernel_mode == 0) ? 0.0 : nystrom_mult;
    build_basis_specs(feature_grid, grid, seed, nystrom_bw_mult, eff_nystrom_mult);

    // 4. Cache OOF TE once and stream standardization + OOF-gated Nystrom vs Lean Newton Solver (P10 + F6)
    Eigen::MatrixXf TE_cached;
    if (disc_te.n_te_cols > 0) {
      TE_cached = disc_te.encode(grid, true);
    }
    if (n_kernel_cols > 0 && force_kernel_mode != 1) {
      auto saved_blocks = std::move(nystrom_blocks);
      int saved_nk = n_kernel_cols;
      int saved_pt = p_total;
      Eigen::VectorXd saved_pen = col_penalty_mult;

      // 4a. Strictly leakage-free lean basis (linear + miss + TE + poly + hinges + pairs)
      nystrom_blocks.clear();
      n_kernel_cols = 0;
      p_total = saved_pt - saved_nk;
      col_penalty_mult.resize(p_total);
      int off_k = n_cols + n_miss_cols + disc_te.n_te_cols + 2 * n_poly;
      for (int c = 0; c < off_k; ++c) col_penalty_mult(c) = saved_pen(c);
      for (int c = off_k; c < p_total; ++c) col_penalty_mult(c) = saved_pen(c + saved_nk);
      solve_gcv_newton_streaming(grid, TE_cached, y_work, use_ts_refinement, &shared_fold, k_cv_anchor, sample_weight, lambda_mult);
      auto lean_pen = std::move(col_penalty_mult);
      auto lean_W = std::move(W_anchor);
      auto lean_loo = std::move(train_loo_eta);
      auto lean_mean = std::move(phi_mean);
      auto lean_inv = std::move(phi_inv_std);
      double lean_lam = selected_lambda;
      double lean_lam_rel = selected_lam_rel;

      // 4b. Full multi-scale Nystrom basis
      nystrom_blocks = std::move(saved_blocks);
      n_kernel_cols = saved_nk;
      p_total = saved_pt;
      col_penalty_mult = std::move(saved_pen);
      solve_gcv_newton_streaming(grid, TE_cached, y_work, use_ts_refinement, &shared_fold, k_cv_anchor, sample_weight, lambda_mult);
      double kern_oob = math::compute_eval_metric(task, N, out_dim, train_loo_eta.data(), y_train, use_ts_refinement, sample_weight);

      double beta_lean = 1.0, beta_kern = 1.0;
      if (use_ts_refinement && task != TaskType::Regression) {
        math::compute_ts_refinement(task, N, out_dim, lean_loo.data(), y_train, 1.0, &beta_lean, nullptr, nullptr, nullptr, sample_weight);
        math::compute_ts_refinement(task, N, out_dim, train_loo_eta.data(), y_train, 1.0, &beta_kern, nullptr, nullptr, nullptr, sample_weight);
      }
      math::PairedOOFResult pr = math::eval_paired_oof_improvement(
          task, N, out_dim, lean_loo.data(), train_loo_eta.data(), y_train, beta_lean, beta_kern, sample_weight);
      // Smooth DOF-adaptive paired-t bar (no hard N cutoff or fixed percentage cliff):
      // stringent when n_kernel_cols/N is large, smoothly relaxing to gentle non-inferiority as n_kernel_cols << N.
      const double dof_ratio = static_cast<double>(saved_nk) / static_cast<double>(std::max(1, N));
      const double t_req = std::clamp(4.0 * std::sqrt(dof_ratio) - 0.50, -0.50, 2.0);
      bool keep_kernel = force_kernel
                             ? (std::isfinite(kern_oob) && std::isfinite(pr.t_stat) && pr.t_stat > -1.28)
                             : (std::isfinite(kern_oob) && std::isfinite(pr.t_stat) && pr.t_stat > t_req);
      if (!keep_kernel) {
        nystrom_blocks.clear();
        n_kernel_cols = 0;
        p_total = saved_pt - saved_nk;
        col_penalty_mult = std::move(lean_pen);
        W_anchor = std::move(lean_W);
        train_loo_eta = std::move(lean_loo);
        phi_mean = std::move(lean_mean);
        phi_inv_std = std::move(lean_inv);
        selected_lambda = lean_lam;
        selected_lam_rel = lean_lam_rel;
      }
    } else {
      solve_gcv_newton_streaming(grid, TE_cached, y_work, use_ts_refinement, &shared_fold, k_cv_anchor, sample_weight, lambda_mult);
    }

    // 5. Build and calibrate latent space psi(X) from strictly OOF anchor logits
    fit_latent_projection(grid, train_loo_eta, &feature_grid, &y_work, nullptr);
  }

  Eigen::MatrixXd predict_eta(const EncodedGrid& grid) const {
    int N = grid.n_rows;
    if (N <= 0) return Eigen::MatrixXd(0, out_dim);
    Eigen::MatrixXd eta = Eigen::MatrixXd::Zero(N, out_dim);
    if (p_total <= 0 || W_anchor.rows() != p_total || W_anchor.cols() < out_dim) {
      if (task == TaskType::Regression) {
        eta.col(0).setConstant(y_mean);
      }
      return eta;
    }

    Eigen::MatrixXf TE_cached;
    if (disc_te.n_te_cols > 0) {
      TE_cached = disc_te.encode(grid, false);
    }
    constexpr int kChunk = 16384;
    Eigen::MatrixXd Phi_ch;
    Eigen::MatrixXd eta_ch;
    for (int st = 0; st < N; st += kChunk) {
      int nc = std::min(kChunk, N - st);
      build_basis_rows(grid, st, nc, true, false, &TE_cached, Phi_ch);
      eta_ch.resize(nc, out_dim);
      math::gemm_f64_raw(false, false, nc, out_dim, p_total,
                         Phi_ch.data(), nc, W_anchor.data(), p_total, eta_ch.data(), nc, 1.0, 0.0);
      for (int c = 0; c < out_dim; ++c) {
        std::memcpy(eta.col(c).data() + st, eta_ch.col(c).data(), static_cast<size_t>(nc) * sizeof(double));
      }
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
                                 const std::vector<double>& y_work, int seed,
                                 int max_pairs_override = -1) {
    int N = grid.n_rows;
    feat_scores.assign(n_cols, 0.0);
    feat_bin_scores.assign(n_cols, 0.0);
    feat_spec_scores.assign(n_cols, 0.0);
    z_col_sd.assign(n_cols, 1.0);
    eb_gate = Eigen::VectorXd::Ones(n_cols);
    pairs.clear();

    if (n_cols <= 0 || N < 12) {
      if (n_cols > 0 && N >= 2) {
        for (int j = 0; j < n_cols; ++j) {
          const float* zc = grid.z_soft.col(j).data();
          double mu_x = 0.0;
          for (int i = 0; i < N; ++i) mu_x += static_cast<double>(zc[i]);
          mu_x /= static_cast<double>(N);
          double ss_x = 0.0;
          for (int i = 0; i < N; ++i) {
            double d = static_cast<double>(zc[i]) - mu_x;
            ss_x += d * d;
          }
          double sd_x = std::sqrt(ss_x / static_cast<double>(N));
          z_col_sd[j] = (sd_x > 1e-12 && std::isfinite(sd_x)) ? std::max(1e-4, sd_x) : 1.0;
        }
        std::vector<double> dists;
        for (int a = 0; a < N; ++a) {
          for (int b = a + 1; b < N; ++b) {
            double d2 = 0.0;
            for (int j = 0; j < n_cols; ++j) {
              bool nom = j < static_cast<int>(feature_grid.cols.size()) &&
                         feature_grid.cols[j].is_categorical && feature_grid.cols[j].n_unique >= 3;
              if (nom) continue;
              double diff = (static_cast<double>(grid.z_soft(a, j)) - static_cast<double>(grid.z_soft(b, j))) / z_col_sd[j];
              d2 += diff * diff;
            }
            if (d2 > 1e-10) dists.push_back(std::sqrt(d2));
          }
        }
        if (!dists.empty()) {
          std::nth_element(dists.begin(), dists.begin() + dists.size() / 2, dists.end());
          sigma_bw = std::clamp(dists[dists.size() / 2], 0.5, 25.0);
        } else {
          sigma_bw = std::sqrt(static_cast<double>(std::max(1, n_cols)));
        }
      }
      return;
    }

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
        z_col_sd[j] = std::max(1e-4, sd_x);
        double inv_sx = 1.0 / sd_x;
        for (int i = 0; i < N_s; ++i) dst[i] *= inv_sx;
      } else {
        z_col_sd[j] = 1.0;
        std::fill(dst, dst + N_s, 0.0);
      }
    }

    Eigen::MatrixXd corr_mat = (X_s.transpose() * Y_act) * inv_Ns;
    auto is_nom_cat = [&](int j) -> bool {
      return j >= 0 && j < static_cast<int>(feature_grid.cols.size()) &&
             feature_grid.cols[j].is_categorical && feature_grid.cols[j].n_unique >= 3;
    };
    std::vector<double> score_lin(n_cols, 0.0);
    double corr_floor = 1.5 * inv_Ns;
    for (int j = 0; j < n_cols; ++j) {
      if (is_nom_cat(j)) {
        score_lin[j] = 0.0;
        continue;
      }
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
    Eigen::MatrixXd G_lin = Eigen::MatrixXd::Zero(D_lin, D_lin);
    math::syrk_f64_lower(true, D_lin, N_s, X_lin.data(), N_s, G_lin.data(), D_lin, inv_Ns, 0.0);
    math::mirror_lower_to_upper(D_lin, G_lin.data(), D_lin);
    for (int u = 0; u < D_lin; ++u) G_lin(u, u) += 0.05;
    Eigen::MatrixXd rhs_lin(D_lin, n_act);
    math::gemm_f64_raw(true, false, D_lin, n_act, N_s, X_lin.data(), N_s, Y_act.data(), N_s,
                       rhs_lin.data(), D_lin, inv_Ns, 0.0);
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
#pragma omp parallel for schedule(static) if (n_cols >= 2 && (N_s >= 256 || static_cast<int64_t>(n_cols) * N_s >= 65536))
#endif
    for (int j = 0; j < n_cols; ++j) {
      const double* xc = X_s.col(j).data();
      if (is_nom_cat(j)) {
        feat_spec_scores[j] = 0.0;
      } else {
        double sum_phi[7] = {};
        double G_raw[7][7] = {};
        Eigen::MatrixXd rhs(7, n_act);
        rhs.setZero();

        for (int i = 0; i < N_s; ++i) {
          double x = xc[i];
          double x2 = x * x - 1.0;
          double x3 = x * (x * x - 3.0) * 0.25;
          double p15 = 1.5 * x;
          double c1 = std::cos(p15);
          double s1 = std::sin(p15);
          // Exact double-angle identities: cos(3x) = cos^2(1.5x) - sin^2(1.5x), sin(3x) = 2*sin(1.5x)*cos(1.5x)
          double c2 = c1 * c1 - s1 * s1;
          double s2 = 2.0 * s1 * c1;
          double phi[7] = {x, x2, x3, c1, s1, c2, s2};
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

    std::vector<int> pair_cand;
    pair_cand.reserve(n_cols);
    for (int j = 0; j < n_cols; ++j) {
      if (!is_nom_cat(j)) pair_cand.push_back(j);
    }
    int D_pair = std::min(static_cast<int>(pair_cand.size()), 64);
    if (static_cast<int>(pair_cand.size()) > D_pair) {
      std::partial_sort(pair_cand.begin(), pair_cand.begin() + D_pair, pair_cand.end(),
                        [&](int a, int b) {
                          double sa = score_lin[a] + feat_spec_scores[a] + feat_bin_scores[a];
                          double sb = score_lin[b] + feat_spec_scores[b] + feat_bin_scores[b];
                          return (sa != sb) ? (sa > sb) : (a < b);
                        });
    }

    std::vector<double> score_2d(n_cols, 0.0);
    if (D_pair >= 2) {
      Eigen::MatrixXd X_pair(N_s, D_pair);
      for (int u = 0; u < D_pair; ++u) X_pair.col(u) = X_s.col(pair_cand[u]);

      double n_pairs_tested = std::max(1.0, 0.5 * D_pair * (D_pair - 1));
      double pair_floor = std::max(4.0, 2.2 * std::log(std::max(2.0, n_pairs_tested))) * inv_Ns;
      Eigen::MatrixXd pair_r2 = Eigen::MatrixXd::Zero(D_pair, D_pair);
      Eigen::MatrixXd XR(N_s, D_pair);
      Eigen::MatrixXd X_pair_sq = X_pair.array().square().matrix();
      Eigen::MatrixXd Ex2_uv = Eigen::MatrixXd::Zero(D_pair, D_pair);
      math::syrk_f64_lower(true, D_pair, N_s, X_pair_sq.data(), N_s, Ex2_uv.data(), D_pair, inv_Ns, 0.0);
      math::mirror_lower_to_upper(D_pair, Ex2_uv.data(), D_pair);
      for (int u = 0; u < D_pair; ++u) {
        for (int v = u + 1; v < D_pair; ++v) {
          double ex2 = Ex2_uv(u, v);
          Ex2_uv(u, v) = std::max(1.0, std::isfinite(ex2) ? ex2 : 1.0);
        }
      }
      Eigen::MatrixXd M(D_pair, D_pair);
      for (int ci = 0; ci < n_act; ++ci) {
        XR.array() = X_pair.array().colwise() * R_s.col(ci).array();
        math::gemm_f64_raw(true, false, D_pair, D_pair, N_s, X_pair.data(), N_s, XR.data(), N_s,
                           M.data(), D_pair, inv_Ns, 0.0);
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
      int max_pairs = (max_pairs_override == 0)
                          ? 0
                          : ((max_pairs_override > 0)
                                 ? std::min(std::clamp(max_pairs_override, 0, 128), static_cast<int>(pairs.size()))
                                 : std::min({24, std::max(4, N / 25), static_cast<int>(pairs.size())}));
      pairs.resize(max_pairs);
    }

    double max_tot = 0.0;
    for (int j = 0; j < n_cols; ++j) {
      double tot = score_lin[j] + feat_spec_scores[j] + 0.8 * feat_bin_scores[j] + 1.5 * score_2d[j];
      feat_scores[j] = tot;
      if (tot > max_tot) max_tot = tot;
    }

    const double d_over_n = static_cast<double>(n_cols) / std::max(1.0, static_cast<double>(N));
    eb_g_min = std::clamp(0.55 + 1.5 * d_over_n, 0.55, 0.95);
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
      double leak_damp = std::clamp(
          (static_cast<double>(N) - 12.0 * static_cast<double>(n_cols)) /
              std::max(1.0, static_cast<double>(N) + 12.0 * static_cast<double>(n_cols)),
          0.0, 1.0);
      double eff_rho = rho_sig * leak_damp;
      for (int j = 0; j < n_cols; ++j) {
        double g_norm = std::clamp(eb_gate(j) * inv_rms, eb_g_min, 1.4);
        eb_gate(j) = (1.0 - eff_rho) * 1.0 + eff_rho * g_norm;
      }
    } else {
      eb_gate.setOnes();
    }

    std::vector<int> bw_order;
    bw_order.reserve(n_cols);
    for (int j = 0; j < n_cols; ++j) {
      if (!is_nom_cat(j)) bw_order.push_back(j);
    }
    int n_bw_cols = std::min(static_cast<int>(bw_order.size()), 128);
    if (static_cast<int>(bw_order.size()) > n_bw_cols) {
      std::partial_sort(bw_order.begin(), bw_order.begin() + n_bw_cols, bw_order.end(),
                        [&](int a, int b) {
                          return (feat_scores[a] != feat_scores[b]) ? (feat_scores[a] > feat_scores[b]) : (a < b);
                        });
    }
    int N_bw = std::min(N_s, 512);
    std::vector<double> dists;
    dists.reserve(1024);
    std::mt19937 rng(static_cast<uint32_t>(seed + 17));
    std::uniform_int_distribution<int> uni_i(0, N_s - 1);
    for (int t = 0; t < 800 && N_bw >= 2; ++t) {
      int i1 = uni_i(rng), i2 = uni_i(rng);
      if (i1 == i2) continue;
      double d2 = 0.0;
      for (int u = 0; u < n_bw_cols; ++u) {
        int j = bw_order[u];
        double diff = (X_s(i1, j) - X_s(i2, j)) * eb_gate(j);
        d2 += diff * diff;
      }
      if (d2 > 1e-10) dists.push_back(std::sqrt(d2));
    }
    if (!dists.empty()) {
      std::nth_element(dists.begin(), dists.begin() + dists.size() / 2, dists.end());
      sigma_bw = std::clamp(dists[dists.size() / 2], 0.5, 25.0);
    } else {
      sigma_bw = std::sqrt(static_cast<double>(std::max(1, n_bw_cols)));
    }
  }

  NystromBlock build_nystrom_block(const EncodedGrid& grid, const std::vector<int>& cols,
                                   double bw_scale, int kernel_type, int M_target) const {
    NystromBlock blk;
    int N = grid.n_rows;
    int d_blk = static_cast<int>(cols.size());
    int M = std::clamp(M_target, 0, N);
    if (N <= 0 || d_blk <= 0 || M <= 0) return blk;

    blk.cols = cols;
    blk.kernel_type = kernel_type;
    blk.col_scales.resize(d_blk);
    for (int u = 0; u < d_blk; ++u) {
      int j = cols[u];
      double g = (j < eb_gate.size()) ? eb_gate(j) : 1.0;
      double sd = (j < static_cast<int>(z_col_sd.size())) ? std::max(1e-4, z_col_sd[j]) : 1.0;
      blk.col_scales(u) = static_cast<float>(g / (sd * std::max(1e-3, bw_scale)));
    }

    const int N_cand = (N <= 320 || M >= N) ? N : std::min(N, 4096);
    std::vector<int> cand_idx(N_cand);
    for (int c = 0; c < N_cand; ++c) {
      cand_idx[c] = (N_cand == N) ? c : static_cast<int>((static_cast<int64_t>(c) * N) / N_cand);
    }

    Eigen::MatrixXf X_cand(N_cand, d_blk);
    for (int u = 0; u < d_blk; ++u) {
      const float* zc = grid.z_soft.col(cols[u]).data();
      float sc = blk.col_scales(u);
      float* dst = X_cand.col(u).data();
      for (int c = 0; c < N_cand; ++c) {
        dst[c] = zc[cand_idx[c]] * sc;
      }
    }

    std::vector<int> sel_cand(M);
    if (M >= N_cand) {
      M = N_cand;
      std::iota(sel_cand.begin(), sel_cand.end(), 0);
    } else {
      // Deterministic farthest-point k-center starting from candidate closest to mean
      Eigen::VectorXf mean_vec = X_cand.colwise().mean();
      int first_c = 0;
      double best_d2 = std::numeric_limits<double>::infinity();
      for (int c = 0; c < N_cand; ++c) {
        double d2 = 0.0;
        for (int u = 0; u < d_blk; ++u) {
          double diff = static_cast<double>(X_cand(c, u) - mean_vec(u));
          d2 += diff * diff;
        }
        if (d2 < best_d2) {
          best_d2 = d2;
          first_c = c;
        }
      }
      sel_cand[0] = first_c;
      std::vector<double> min_d2(N_cand, 0.0);
      for (int c = 0; c < N_cand; ++c) {
        double d2 = 0.0;
        for (int u = 0; u < d_blk; ++u) {
          double diff = static_cast<double>(X_cand(c, u) - X_cand(first_c, u));
          d2 += diff * diff;
        }
        min_d2[c] = d2;
      }
      for (int m = 1; m < M; ++m) {
        int next_c = 0;
        if (N_cand >= 4 * M) {
          // Quantile-damped farthest-point seeding avoids picking 100% extreme corner outliers
          double max_d2 = -1.0;
          double sum_d2 = 0.0;
          int cnt_pos = 0;
          for (int c = 0; c < N_cand; ++c) {
            if (min_d2[c] > 0.0) {
              sum_d2 += min_d2[c];
              ++cnt_pos;
              if (min_d2[c] > max_d2) max_d2 = min_d2[c];
            }
          }
          const double cap_d2 = (cnt_pos > 0) ? std::min(max_d2, 6.0 * (sum_d2 / cnt_pos)) : max_d2;
          double far_d2 = -1.0;
          for (int c = 0; c < N_cand; ++c) {
            double sc_d2 = (min_d2[c] <= cap_d2) ? min_d2[c] : (cap_d2 * 0.5);
            if (sc_d2 > far_d2) {
              far_d2 = sc_d2;
              next_c = c;
            }
          }
        } else {
          double far_d2 = -1.0;
          for (int c = 0; c < N_cand; ++c) {
            if (min_d2[c] > far_d2) {
              far_d2 = min_d2[c];
              next_c = c;
            }
          }
        }
        sel_cand[m] = next_c;
        for (int c = 0; c < N_cand; ++c) {
          double d2 = 0.0;
          for (int u = 0; u < d_blk; ++u) {
            double diff = static_cast<double>(X_cand(c, u) - X_cand(next_c, u));
            d2 += diff * diff;
          }
          if (d2 < min_d2[c]) min_d2[c] = d2;
        }
      }
    }

    blk.landmarks.resize(M, d_blk);
    blk.lm_sq_norms = Eigen::VectorXf::Zero(M);
    for (int m = 0; m < M; ++m) {
      int ci = sel_cand[m];
      float nrm2 = 0.0f;
      for (int u = 0; u < d_blk; ++u) {
        float v = X_cand(ci, u);
        blk.landmarks(m, u) = v;
        nrm2 += v * v;
      }
      blk.lm_sq_norms(m) = nrm2;
    }

    Eigen::MatrixXd L_d = blk.landmarks.cast<double>();
    Eigen::MatrixXd K_MM = Eigen::MatrixXd::Zero(M, M);
    for (int j = 0; j < M; ++j) {
      K_MM(j, j) = 1.0 + 1e-5;
      for (int i = j + 1; i < M; ++i) {
        double d2 = (L_d.row(i) - L_d.row(j)).squaredNorm();
        double kv = 0.0;
        if (kernel_type == 1) {
          kv = std::exp(std::max(-80.0, -0.5 * d2));
        } else {
          double t = std::sqrt(3.0 * std::max(0.0, d2));
          kv = (1.0 + t) * std::exp(-std::min(80.0, t));
        }
        K_MM(i, j) = kv;
        K_MM(j, i) = kv;
      }
    }

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(K_MM);
    if (es.info() != Eigen::Success) {
      blk.landmarks.resize(0, 0);
      blk.lm_sq_norms.resize(0);
      blk.inv_sqrt_K.resize(0, 0);
      return blk;
    }
    double max_ev = std::max(1e-12, es.eigenvalues()(M - 1));
    double ev_thr = 5e-4 * max_ev;
    std::vector<int> keep_ev;
    keep_ev.reserve(M);
    for (int ei = M - 1; ei >= 0; --ei) {
      double ev = es.eigenvalues()(ei);
      if (ev > ev_thr || keep_ev.empty()) {
        if (ev > 1e-12) keep_ev.push_back(ei);
      } else {
        break;
      }
    }
    int r_blk = static_cast<int>(keep_ev.size());
    blk.inv_sqrt_K.resize(M, r_blk);
    for (int u = 0; u < r_blk; ++u) {
      int ei = keep_ev[u];
      double inv_rt = 1.0 / std::sqrt(es.eigenvalues()(ei));
      Eigen::VectorXd vec = es.eigenvectors().col(ei);
      int r_max = 0;
      double max_a = -1.0;
      for (int r = 0; r < M; ++r) {
        double av = std::abs(vec(r));
        if (av > max_a + 1e-15) {
          max_a = av;
          r_max = r;
        }
      }
      if (vec(r_max) < 0.0) vec = -vec;
      blk.inv_sqrt_K.col(u) = vec * inv_rt;
    }
    blk.inv_sqrt_K_f32 = blk.inv_sqrt_K.cast<float>();
    return blk;
  }

  void build_basis_specs(const DualFeatureGrid& feature_grid, const EncodedGrid& grid, int seed,
                         double nystrom_bw_mult = 1.0, double nystrom_mult = -1.0) {
    int N = grid.n_rows;
    poly_cols.clear();
    nystrom_blocks.clear();
    n_kernel_cols = 0;
    use_f32_nystrom = (N >= 8000);
    hinges.clear();
    const double bw_mult = (std::isfinite(nystrom_bw_mult) && nystrom_bw_mult > 0.0)
                               ? std::clamp(nystrom_bw_mult, 0.25, 4.0)
                               : 1.0;
    auto is_nom_cat = [&](int j) -> bool {
      return j >= 0 && j < static_cast<int>(feature_grid.cols.size()) &&
             feature_grid.cols[j].is_categorical && feature_grid.cols[j].n_unique >= 3;
    };

    std::vector<int> order(n_cols);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      if (feat_scores[a] != feat_scores[b]) return feat_scores[a] > feat_scores[b];
      return a < b;
    });

    int max_poly = std::min({n_cols, 12, std::max(1, N / 35)});
    for (int u = 0; u < n_cols && static_cast<int>(poly_cols.size()) < max_poly; ++u) {
      int j = order[u];
      if (!feature_grid.cols[j].is_constant && !is_nom_cat(j)) poly_cols.push_back(j);
    }
    n_poly = static_cast<int>(poly_cols.size());

    // Multi-scale Nystrom blocks over up to 128 active non-categorical columns + top-6 continuous subspace (F6)
    std::vector<int> kern_cols;
    int max_kern_cols = std::min(n_cols, 128);
    for (int u = 0; u < n_cols && static_cast<int>(kern_cols.size()) < max_kern_cols; ++u) {
      int j = order[u];
      if (!feature_grid.cols[j].is_constant && !is_nom_cat(j)) kern_cols.push_back(j);
    }

    std::vector<int> sub_cols;
    for (int u = 0; u < n_cols && static_cast<int>(sub_cols.size()) < 6; ++u) {
      int j = order[u];
      if (!feature_grid.cols[j].is_constant && !is_nom_cat(j) && feature_grid.cols[j].n_bins > 2) {
        sub_cols.push_back(j);
      }
    }

    int m_mat = 0, m_rbf = 0, m_sub = 0;
    const bool allow_sub = (sub_cols.size() >= 2 && n_cols > 6 && N >= 16 * n_cols);
    if (N <= 320) {
      m_mat = std::min(N, 128);
      m_rbf = std::min(N, 64);
      m_sub = allow_sub ? std::min(N, 32) : 0;
    } else if (N < 12000) {
      m_mat = std::min(96, N / 4);
      m_rbf = std::min(48, N / 5);
      m_sub = allow_sub ? std::min(48, N / 6) : 0;
    } else if (N < 100000) {
      m_mat = 80;
      m_rbf = 48;
      m_sub = (sub_cols.size() >= 2) ? 40 : 0;
    } else {
      m_mat = 36;
      m_rbf = 24;
      m_sub = (sub_cols.size() >= 2) ? 16 : 0;
    }
    if (std::isfinite(nystrom_mult) && nystrom_mult >= 0.0) {
      if (nystrom_mult == 0.0) {
        m_mat = 0;
        m_rbf = 0;
        m_sub = 0;
      } else {
        double nm = std::clamp(nystrom_mult, 0.0, 4.0);
        if (m_mat > 0) m_mat = std::min(N, std::max(1, static_cast<int>(std::lround(m_mat * nm))));
        if (m_rbf > 0) m_rbf = std::min(N, std::max(1, static_cast<int>(std::lround(m_rbf * nm))));
        if (m_sub > 0) m_sub = std::min(N, std::max(1, static_cast<int>(std::lround(m_sub * nm))));
      }
    }

    if (!kern_cols.empty() && N >= 2) {
      if (m_mat > 0) {
        auto blk = build_nystrom_block(grid, kern_cols, 0.8 * sigma_bw * bw_mult, 0, m_mat);
        if (blk.n_cols_out() > 0) {
          n_kernel_cols += blk.n_cols_out();
          nystrom_blocks.push_back(std::move(blk));
        }
      }
      if (m_rbf > 0) {
        auto blk = build_nystrom_block(grid, kern_cols, 1.5 * sigma_bw * bw_mult, 1, m_rbf);
        if (blk.n_cols_out() > 0) {
          n_kernel_cols += blk.n_cols_out();
          nystrom_blocks.push_back(std::move(blk));
        }
      }
      if (m_sub > 0 && sub_cols.size() >= 2) {
        // Compute subspace bandwidth median over deterministic pairs
        int n_sub_s = std::min(N, 512);
        std::vector<int> sub_idx(n_sub_s);
        for (int i = 0; i < n_sub_s; ++i) {
          sub_idx[i] = static_cast<int>((static_cast<int64_t>(i) * N) / n_sub_s);
        }
        int d_sub = static_cast<int>(sub_cols.size());
        std::vector<double> sd_sub(d_sub, 1.0);
        for (int u = 0; u < d_sub; ++u) {
          int j = sub_cols[u];
          double s = (j < static_cast<int>(z_col_sd.size())) ? std::max(1e-4, z_col_sd[j]) : 1.0;
          sd_sub[u] = eb_gate(j) / s;
        }
        std::vector<double> d_sub_v;
        d_sub_v.reserve(512);
        std::mt19937 rng_sub(static_cast<uint32_t>(seed + 131));
        std::uniform_int_distribution<int> uni_sub(0, std::max(0, n_sub_s - 1));
        for (int t = 0; t < 400 && n_sub_s >= 2; ++t) {
          int i1 = sub_idx[uni_sub(rng_sub)], i2 = sub_idx[uni_sub(rng_sub)];
          if (i1 == i2) continue;
          double d2 = 0.0;
          for (int u = 0; u < d_sub; ++u) {
            int j = sub_cols[u];
            double df = static_cast<double>(grid.z_soft(i1, j) - grid.z_soft(i2, j)) * sd_sub[u];
            d2 += df * df;
          }
          if (d2 > 1e-10) d_sub_v.push_back(std::sqrt(d2));
        }
        double sigma_sub = std::sqrt(static_cast<double>(d_sub));
        if (!d_sub_v.empty()) {
          std::nth_element(d_sub_v.begin(), d_sub_v.begin() + d_sub_v.size() / 2, d_sub_v.end());
          sigma_sub = std::clamp(d_sub_v[d_sub_v.size() / 2], 0.35, 20.0);
        }
        auto blk = build_nystrom_block(grid, sub_cols, 0.55 * sigma_sub * bw_mult, 0, m_sub);
        if (blk.n_cols_out() > 0) {
          n_kernel_cols += blk.n_cols_out();
          nystrom_blocks.push_back(std::move(blk));
        }
      }
    }

    int hinge_budget = std::clamp(N / 20, 8, 48);
    int top_h_cols = std::min(n_cols, 12);
    double sum_hs = 0.0;
    std::vector<double> hw(top_h_cols, 0.0);
    for (int u = 0; u < top_h_cols; ++u) {
      int j = order[u];
      if (is_nom_cat(j)) {
        hw[u] = 0.0;
        continue;
      }
      hw[u] = feat_bin_scores[j] + feat_spec_scores[j] + 1e-4;
      sum_hs += hw[u];
    }
    for (int u = 0; u < top_h_cols; ++u) {
      int j = order[u];
      const auto& cs = feature_grid.cols[j];
      if (cs.is_constant || is_nom_cat(j) || cs.n_bins < 3) continue;
      int alloc = std::max(1, static_cast<int>(std::round(hinge_budget * (hw[u] / std::max(1e-12, sum_hs)))));
      alloc = std::min(alloc, std::min(6, cs.n_bins - 1));
      for (int k = 1; k <= alloc; ++k) {
        int b_idx = std::clamp((k * cs.n_bins) / (alloc + 1), 1, cs.n_bins - 1);
        double thr_raw = cs.edges[b_idx];
        float thr_z = static_cast<float>(cs.transform_z(thr_raw, feature_grid.soft_clip_bound));
        hinges.push_back(HingeSpec{j, thr_z, (k % 2 == 1) ? 1.0f : -1.0f, 1.0});
      }
    }

    p_total = n_cols + n_miss_cols + disc_te.n_te_cols + 2 * n_poly + n_kernel_cols +
              static_cast<int>(hinges.size()) + static_cast<int>(pairs.size()) + 1;

    col_penalty_mult = Eigen::VectorXd::Ones(p_total);
    int c_idx = 0;
    for (int j = 0; j < n_cols; ++j) {
      double g_ard = std::clamp(eb_gate(j), eb_g_min, 2.0);
      col_penalty_mult(c_idx++) = 0.25 / (g_ard * g_ard);
    }
    for (int m = 0; m < n_miss_cols; ++m) col_penalty_mult(c_idx++) = 0.35;
    for (int t = 0; t < disc_te.n_te_cols; ++t) col_penalty_mult(c_idx++) = 0.35;
    for (int p = 0; p < n_poly; ++p) {
      int j = poly_cols[p];
      double g_ard = std::clamp(eb_gate(j), eb_g_min, 2.0);
      double pen = 0.75 / (g_ard * g_ard);
      col_penalty_mult(c_idx++) = pen;
      col_penalty_mult(c_idx++) = pen;
    }
    for (int k = 0; k < n_kernel_cols; ++k) col_penalty_mult(c_idx++) = 0.75;
    for (size_t k = 0; k < hinges.size(); ++k) col_penalty_mult(c_idx++) = 1.0;
    for (size_t k = 0; k < pairs.size(); ++k) col_penalty_mult(c_idx++) = 1.25;
    col_penalty_mult(p_total - 1) = 0.0;
  }

  void solve_gcv_newton_streaming(const EncodedGrid& grid,
                                  const Eigen::MatrixXf& TE_cached,
                                  const std::vector<double>& y_work,
                                  bool use_ts_refinement,
                                  const std::vector<int>* shared_fold = nullptr,
                                  int shared_k = 0,
                                  const double* sample_weight = nullptr,
                                  double lambda_mult = -1.0) {
    int N = grid.n_rows;
    int P = p_total;
    W_anchor = Eigen::MatrixXd::Zero(P, out_dim);
    train_loo_eta = Eigen::MatrixXd::Zero(N, out_dim);
    if (N <= 0 || P <= 0) return;

    phi_mean = Eigen::VectorXd::Zero(std::max(0, P - 1));
    phi_inv_std = Eigen::VectorXd::Ones(std::max(0, P - 1));

    Eigen::MatrixXd W_prior = Eigen::MatrixXd::Zero(P, out_dim);
    for (int c = 0; c < out_dim; ++c) W_prior(P - 1, c) = base_logits[c];
    Eigen::MatrixXd eta_prior = Eigen::MatrixXd::Zero(N, out_dim);
    for (int c = 0; c < out_dim; ++c) eta_prior.col(c).setConstant(base_logits[c]);

    if (N < 2) {
      W_anchor = W_prior;
      if (task == TaskType::Regression) {
        for (int i = 0; i < N; ++i) train_loo_eta(i, 0) = eta_prior(i, 0) * y_std + y_mean;
      } else {
        train_loo_eta = eta_prior;
      }
      return;
    }

    constexpr int kChunk = 16384;
    const int n_chunks = (N + kChunk - 1) / kChunk;
    const Eigen::MatrixXf* te_ptr = (disc_te.n_te_cols > 0) ? &TE_cached : nullptr;

    const int k_folds = (shared_fold && static_cast<int>(shared_fold->size()) == N && shared_k >= 2 && shared_k <= 5)
                            ? shared_k
                            : ((N >= 100000) ? 3 : std::clamp(5, 2, std::max(2, std::min(5, N / 4))));
    std::vector<int> row_to_fold(N, 0);
    std::vector<int> row_to_fpos(N, 0);
    std::vector<std::vector<int>> fold_rows(k_folds);
    for (int i = 0; i < N; ++i) {
      int f = (shared_fold && static_cast<int>(shared_fold->size()) == N)
                  ? std::clamp((*shared_fold)[i], 0, k_folds - 1)
                  : (i % k_folds);
      row_to_fold[i] = f;
      row_to_fpos[i] = static_cast<int>(fold_rows[f].size());
      fold_rows[f].push_back(i);
    }

    std::vector<double> fold_w_sum(k_folds, 0.0);
    double tot_w_all = 0.0;
    if (sample_weight) {
      for (int i = 0; i < N; ++i) {
        fold_w_sum[row_to_fold[i]] += sample_weight[i];
        tot_w_all += sample_weight[i];
      }
    } else {
      tot_w_all = static_cast<double>(N);
      for (int f = 0; f < k_folds; ++f) fold_w_sum[f] = static_cast<double>(fold_rows[f].size());
    }

    // Exact Dual / Woodbury solver when basis dimension P dominates sample count N (e.g. genomics p >> N)
    const bool use_dual = (P > 256) && (P > (3 * N) / 2) && (N <= 4096) && (P > 1);
    const bool use_f32_cls = (N >= 8000);
    const int64_t np_elems = static_cast<int64_t>(N) * static_cast<int64_t>(P);
    const bool cache_f64 = !use_dual &&
                           ((task == TaskType::Regression && np_elems * 8LL <= (256LL << 20)) ||
                            (task != TaskType::Regression && !use_f32_cls));
    const bool cache_f32 = !use_dual && !cache_f64 &&
                           ((task != TaskType::Regression && use_f32_cls) ||
                            (task == TaskType::Regression && np_elems * 4LL <= (512LL << 20)));

    std::vector<Eigen::MatrixXd> Phi_f;
    std::vector<Eigen::MatrixXf> Phi_f32;
    if (cache_f64) {
      Phi_f.resize(k_folds);
      for (int f = 0; f < k_folds; ++f) {
        Phi_f[f].resize(static_cast<int>(fold_rows[f].size()), P);
        if (P == 1) Phi_f[f].setOnes();
      }
    } else if (cache_f32) {
      Phi_f32.resize(k_folds);
      for (int f = 0; f < k_folds; ++f) {
        Phi_f32[f].resize(static_cast<int>(fold_rows[f].size()), P);
        if (P == 1) Phi_f32[f].setOnes();
      }
    }

    // Single-pass deterministic Chan's mean/std + fold-partitioned Phi caching (eliminates 2x-3x build_basis_rows rebuilds!)
    if (P > 1) {
      Eigen::MatrixXd Phi_ch;
      std::vector<int64_t> tot_n(P - 1, 0);
      std::vector<double> tot_m(P - 1, 0.0);
      std::vector<double> tot_m2(P - 1, 0.0);
      std::vector<double> ch_m(P - 1, 0.0);
      std::vector<double> ch_m2(P - 1, 0.0);

      for (int ch = 0; ch < n_chunks; ++ch) {
        int st = ch * kChunk;
        int nc = std::min(kChunk, N - st);
        build_basis_rows(grid, st, nc, false, true, te_ptr, Phi_ch);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (P >= 16 && (nc >= 256 || static_cast<int64_t>(P) * nc >= 65536))
#endif
        for (int c = 0; c < P - 1; ++c) {
          const double* col_p = Phi_ch.col(c).data();
          double sum = 0.0;
          for (int i = 0; i < nc; ++i) sum += col_p[i];
          double mc = sum / static_cast<double>(nc);
          double m2c = 0.0;
          for (int i = 0; i < nc; ++i) {
            double d = col_p[i] - mc;
            m2c += d * d;
          }
          ch_m[c] = mc;
          ch_m2[c] = m2c;
        }
        if (cache_f64 || cache_f32) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (P >= 8 && nc >= 256)
#endif
          for (int c = 0; c < P; ++c) {
            const double* src = Phi_ch.col(c).data();
            if (cache_f64) {
              for (int r = 0; r < nc; ++r) {
                int row_id = st + r;
                Phi_f[row_to_fold[row_id]](row_to_fpos[row_id], c) = src[r];
              }
            } else {
              for (int r = 0; r < nc; ++r) {
                int row_id = st + r;
                Phi_f32[row_to_fold[row_id]](row_to_fpos[row_id], c) = static_cast<float>(src[r]);
              }
            }
          }
        }
        for (int c = 0; c < P - 1; ++c) {
          if (tot_n[c] == 0) {
            tot_n[c] = nc;
            tot_m[c] = ch_m[c];
            tot_m2[c] = ch_m2[c];
          } else {
            double delta = ch_m[c] - tot_m[c];
            int64_t new_n = tot_n[c] + nc;
            tot_m[c] += delta * (static_cast<double>(nc) / static_cast<double>(new_n));
            tot_m2[c] += ch_m2[c] + delta * delta *
                (static_cast<double>(tot_n[c]) * static_cast<double>(nc) / static_cast<double>(new_n));
            tot_n[c] = new_n;
          }
        }
      }
      const int off_poly = n_cols + n_miss_cols + disc_te.n_te_cols;
      const int off_kern = off_poly + 2 * n_poly;
      const int end_kern = off_kern + n_kernel_cols;
      for (int c = 0; c < P - 1; ++c) {
        if (c >= off_kern && c < end_kern) continue;
        double sd = std::sqrt(std::max(0.0, tot_m2[c]) / static_cast<double>(N - 1));
        phi_mean(c) = tot_m[c];
        phi_inv_std(c) = (sd > 1e-8 && std::isfinite(sd)) ? (1.0 / sd) : 1.0;
      }
      int k_pos = off_kern;
      for (const auto& blk : nystrom_blocks) {
        int r_blk = blk.n_cols_out();
        if (r_blk <= 0) continue;
        double blk_var_sum = 0.0;
        for (int c = k_pos; c < k_pos + r_blk && c < P - 1; ++c) {
          phi_mean(c) = tot_m[c];
          blk_var_sum += std::max(0.0, tot_m2[c]) / static_cast<double>(N - 1);
        }
        double mean_var_blk = blk_var_sum / static_cast<double>(r_blk);
        double inv_s_blk = (mean_var_blk > 1e-10 && std::isfinite(mean_var_blk))
                               ? (1.0 / std::sqrt(mean_var_blk))
                               : 1.0;
        for (int c = k_pos; c < k_pos + r_blk && c < P - 1; ++c) {
          phi_inv_std(c) = inv_s_blk;
        }
        k_pos += r_blk;
      }

      // Standardize cached Phi_f / Phi_f32 in-place (parallel across fold x column)
      if (cache_f64 || cache_f32) {
        const int n_fc = k_folds * (P - 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_fc >= 4 && static_cast<int64_t>(N) * (P - 1) >= 32768)
#endif
        for (int fc = 0; fc < n_fc; ++fc) {
          int f = fc / (P - 1);
          int c = fc % (P - 1);
          double m = phi_mean(c);
          double inv_s = phi_inv_std(c);
          bool do_clip = (c >= off_poly);
          if (cache_f64) {
            int nf = static_cast<int>(Phi_f[f].rows());
            double* dst = Phi_f[f].col(c).data();
            if (do_clip) {
              for (int i = 0; i < nf; ++i) dst[i] = math::soft_clip((dst[i] - m) * inv_s, 6.0);
            } else {
              for (int i = 0; i < nf; ++i) {
                double x = (dst[i] - m) * inv_s;
                if (std::abs(x) > 6.0) {
                  double ex = std::abs(x) - 6.0;
                  x = std::copysign(6.0 + 4.0 * std::tanh(ex / 4.0), x);
                }
                dst[i] = x;
              }
            }
          } else {
            int nf = static_cast<int>(Phi_f32[f].rows());
            float* dst = Phi_f32[f].col(c).data();
            if (do_clip) {
              for (int i = 0; i < nf; ++i) {
                dst[i] = static_cast<float>(math::soft_clip((static_cast<double>(dst[i]) - m) * inv_s, 6.0));
              }
            } else {
              for (int i = 0; i < nf; ++i) {
                double x = (static_cast<double>(dst[i]) - m) * inv_s;
                if (std::abs(x) > 6.0) {
                  double ex = std::abs(x) - 6.0;
                  x = std::copysign(6.0 + 4.0 * std::tanh(ex / 4.0), x);
                }
                dst[i] = static_cast<float>(x);
              }
            }
          }
        }
      }
    }

    double lam_rel_grid[9] = {2.5e-4, 1e-3, 4e-3, 1.5e-2, 6e-2, 0.25, 1.0, 4.0, 16.0};
    if (std::isfinite(lambda_mult) && lambda_mult > 0.0) {
      const double lm = std::clamp(lambda_mult, 0.05, 20.0);
      for (int li = 0; li < 9; ++li) lam_rel_grid[li] *= lm;
    }
    const int n_lam = 9;
    const double alpha_grid[5] = {0.0, 0.25, 0.5, 0.75, 1.0};

    if (use_dual) {
      const int P_feat = P - 1;
      Eigen::MatrixXd Phi_scaled;
      build_basis_rows(grid, 0, N, true, true, te_ptr, Phi_scaled);

      std::vector<double> inv_sqrt_m(P_feat, 1.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (P_feat >= 16 && (N >= 256 || static_cast<int64_t>(P_feat) * N >= 65536))
#endif
      for (int c = 0; c < P_feat; ++c) {
        double s = 1.0 / std::sqrt(std::max(1e-8, col_penalty_mult(c)));
        inv_sqrt_m[c] = s;
        double* col_p = Phi_scaled.col(c).data();
        for (int i = 0; i < N; ++i) col_p[i] *= s;
      }

      Eigen::MatrixXd K_all = Eigen::MatrixXd::Zero(N, N);
      math::syrk_f64_lower(false, N, P_feat, Phi_scaled.data(), N, K_all.data(), N, 1.0, 0.0);
      math::mirror_lower_to_upper(N, K_all.data(), N);

      std::vector<std::vector<int>> tr_rows(k_folds);
      std::vector<Eigen::MatrixXd> K_tr(k_folds), K_vt(k_folds);
      std::vector<Eigen::VectorXd> y_tr(k_folds), w_tr_vec(k_folds);
      for (int f = 0; f < k_folds; ++f) {
        int nf = static_cast<int>(fold_rows[f].size());
        int ntr = N - nf;
        tr_rows[f].reserve(ntr);
        for (int i = 0; i < N; ++i) {
          if (row_to_fold[i] != f) tr_rows[f].push_back(i);
        }
        K_tr[f].resize(ntr, ntr);
        for (int c = 0; c < ntr; ++c) {
          int jc = tr_rows[f][c];
          double* dst = K_tr[f].col(c).data();
          const double* src = K_all.col(jc).data();
          for (int r = 0; r < ntr; ++r) dst[r] = src[tr_rows[f][r]];
        }
        K_vt[f].resize(nf, ntr);
        for (int c = 0; c < ntr; ++c) {
          int jc = tr_rows[f][c];
          double* dst = K_vt[f].col(c).data();
          const double* src = K_all.col(jc).data();
          for (int r = 0; r < nf; ++r) dst[r] = src[fold_rows[f][r]];
        }
        y_tr[f].resize(ntr);
        for (int r = 0; r < ntr; ++r) y_tr[f](r) = y_work[tr_rows[f][r]];
        if (sample_weight) {
          w_tr_vec[f].resize(ntr);
          for (int r = 0; r < ntr; ++r) w_tr_vec[f](r) = sample_weight[tr_rows[f][r]];
        }
      }

      auto reconstruct_weights = [&](const Eigen::MatrixXd& Alpha_bar, const Eigen::VectorXd& b_bar) {
        if (P_feat > 0) {
          Eigen::MatrixXd W_feat(P_feat, out_dim);
          math::gemm_f64_raw(true, false, P_feat, out_dim, N, Phi_scaled.data(), N,
                             Alpha_bar.data(), N, W_feat.data(), P_feat, 1.0, 0.0);
          for (int k = 0; k < out_dim; ++k) {
            const double* src = W_feat.col(k).data();
            double* dst = W_anchor.col(k).data();
            for (int c = 0; c < P_feat; ++c) dst[c] = src[c] * inv_sqrt_m[c];
          }
        }
        for (int k = 0; k < out_dim; ++k) {
          W_anchor(P - 1, k) = b_bar(k);
        }
      };

      auto solve_spd_pair = [&](const Eigen::MatrixXd& B,
                                const Eigen::VectorXd& rhs1, const Eigen::VectorXd& rhs2,
                                Eigen::VectorXd& out1, Eigen::VectorXd& out2) -> bool {
        Eigen::LLT<Eigen::MatrixXd> llt(B);
        if (llt.info() == Eigen::Success) {
          out1 = llt.solve(rhs1);
          out2 = llt.solve(rhs2);
          if (out1.allFinite() && out2.allFinite()) return true;
        }
        Eigen::LDLT<Eigen::MatrixXd> ldlt(B);
        if (ldlt.info() != Eigen::Success) return false;
        out1 = ldlt.solve(rhs1);
        out2 = ldlt.solve(rhs2);
        return out1.allFinite() && out2.allFinite();
      };

      if (task == TaskType::Regression) {
        Eigen::MatrixXd oof_eta_all = Eigen::MatrixXd::Zero(N, n_lam);
        Eigen::MatrixXd alpha_bar_all = Eigen::MatrixXd::Zero(N, n_lam);
        Eigen::VectorXd b_bar_all = Eigen::VectorXd::Constant(n_lam, base_logits[0]);
        std::vector<uint8_t> lam_ok(n_lam, 1);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (N >= 64 && k_folds >= 2)
#endif
        for (int li = 0; li < n_lam; ++li) {
          Eigen::VectorXd alpha_bar_l = Eigen::VectorXd::Zero(N);
          double b_sum_l = 0.0;
          bool ok_l = true;
          for (int f = 0; f < k_folds; ++f) {
            int nf = static_cast<int>(fold_rows[f].size());
            int ntr = static_cast<int>(tr_rows[f].size());
            if (ntr <= 0) {
              double bf = base_logits[0];
              b_sum_l += bf;
              for (int r = 0; r < nf; ++r) oof_eta_all(fold_rows[f][r], li) = bf;
              continue;
            }
            double w_tr = sample_weight ? std::max(1.0, tot_w_all - fold_w_sum[f]) : static_cast<double>(std::max(1, ntr));
            double lam = lam_rel_grid[li] * w_tr;
            Eigen::VectorXd s_tr = Eigen::VectorXd::Ones(ntr);
            if (sample_weight) {
              for (int r = 0; r < ntr; ++r) s_tr(r) = std::sqrt(std::max(0.0, w_tr_vec[f](r)));
            }
            Eigen::MatrixXd B(ntr, ntr);
            for (int c = 0; c < ntr; ++c) {
              double sc = s_tr(c);
              const double* kc = K_tr[f].col(c).data();
              double* bc = B.col(c).data();
              for (int r = 0; r < ntr; ++r) bc[r] = s_tr(r) * kc[r] * sc;
              bc[c] += lam;
            }
            Eigen::VectorXd rhs_y = s_tr.cwiseProduct(y_tr[f]);
            Eigen::VectorXd u(ntr), v(ntr);
            if (!solve_spd_pair(B, rhs_y, s_tr, u, v)) { ok_l = false; break; }
            double denom = s_tr.dot(v) + 1e-8 / lam;
            if (!(denom > 1e-18) || !std::isfinite(denom)) { ok_l = false; break; }
            double b_f = s_tr.dot(u) / denom;
            Eigen::VectorXd alpha_f = s_tr.cwiseProduct(u - b_f * v);
            if (!alpha_f.allFinite() || !std::isfinite(b_f)) { ok_l = false; break; }

            if (nf > 0) {
              Eigen::VectorXd oof_f = K_vt[f] * alpha_f;
              for (int r = 0; r < nf; ++r) oof_eta_all(fold_rows[f][r], li) = oof_f(r) + b_f;
            }
            for (int r = 0; r < ntr; ++r) alpha_bar_l(tr_rows[f][r]) += alpha_f(r);
            b_sum_l += b_f;
          }
          if (ok_l) {
            alpha_bar_all.col(li) = alpha_bar_l / static_cast<double>(k_folds);
            b_bar_all(li) = b_sum_l / static_cast<double>(k_folds);
          } else {
            lam_ok[li] = 0;
          }
        }

        double best_oof_loss = math::compute_task_loss_from_eta(TaskType::Regression, N, 1, eta_prior.data(), y_work.data(), sample_weight);
        Eigen::MatrixXd best_Alpha_bar = Eigen::MatrixXd::Zero(N, 1);
        Eigen::VectorXd best_b_bar(1);
        best_b_bar(0) = base_logits[0];
        Eigen::VectorXd best_oof_eta = eta_prior.col(0);

        for (int li = n_lam - 1; li >= 0; --li) {
          if (!lam_ok[li]) continue;
          Eigen::VectorXd oof_l = oof_eta_all.col(li);
          Eigen::VectorXd eta_diff = oof_l - eta_prior.col(0);
          double b_diff = b_bar_all(li) - base_logits[0];
          for (double alpha : alpha_grid) {
            Eigen::VectorXd cand = eta_prior.col(0) + alpha * eta_diff;
            double loss = math::compute_task_loss_from_eta(TaskType::Regression, N, 1, cand.data(), y_work.data(), sample_weight);
            if (std::isfinite(loss) && loss < best_oof_loss - 1e-7) {
              best_oof_loss = loss;
              best_Alpha_bar.col(0) = alpha * alpha_bar_all.col(li);
              best_b_bar(0) = base_logits[0] + alpha * b_diff;
              best_oof_eta = cand;
              selected_lam_rel = lam_rel_grid[li];
              selected_lambda = lam_rel_grid[li] * tot_w_all;
            }
          }
        }
        reconstruct_weights(best_Alpha_bar, best_b_bar);
        for (int i = 0; i < N; ++i) train_loo_eta(i, 0) = best_oof_eta(i) * y_std + y_mean;
        return;
      }

      if (task == TaskType::Binary) {
        double best_oof_ll = math::compute_task_loss_from_eta(TaskType::Binary, N, 1, eta_prior.data(), y_work.data(), sample_weight);
        Eigen::MatrixXd best_Alpha_bar = Eigen::MatrixXd::Zero(N, 1);
        Eigen::VectorXd best_b_bar(1);
        best_b_bar(0) = base_logits[0];
        Eigen::VectorXd best_oof_eta = eta_prior.col(0);

        std::vector<Eigen::VectorXd> alpha_warm(k_folds);
        std::vector<double> b_warm(k_folds, base_logits[0]);
        std::vector<Eigen::VectorXd> eta_warm(k_folds);
        for (int f = 0; f < k_folds; ++f) {
          int ntr = static_cast<int>(tr_rows[f].size());
          alpha_warm[f] = Eigen::VectorXd::Zero(ntr);
          eta_warm[f] = Eigen::VectorXd::Constant(ntr, base_logits[0]);
        }

        int stale_lam = 0;
        for (int li = n_lam - 1; li >= 0; --li) {
          const int max_irls_it = 10;
          Eigen::VectorXd oof_eta = Eigen::VectorXd::Zero(N);
          std::vector<Eigen::VectorXd> alpha_folds(k_folds);
          std::vector<double> b_folds(k_folds, base_logits[0]);
          std::vector<uint8_t> fold_ok(k_folds, 1);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k_folds >= 2 && N >= 32)
#endif
          for (int f = 0; f < k_folds; ++f) {
            int ntr = static_cast<int>(tr_rows[f].size());
            int nf = static_cast<int>(fold_rows[f].size());
            double w_tr = sample_weight ? std::max(1.0, tot_w_all - fold_w_sum[f]) : static_cast<double>(std::max(1, ntr));
            double lam = lam_rel_grid[li] * w_tr * 0.25;

            Eigen::VectorXd a = alpha_warm[f];
            double b = b_warm[f];
            Eigen::VectorXd eta = eta_warm[f];
            Eigen::VectorXd g(ntr), s(ntr), rhs(ntr);

            for (int it = 0; it < max_irls_it && ntr > 0; ++it) {
              for (int r = 0; r < ntr; ++r) {
                double e = std::clamp(eta(r), -20.0, 20.0);
                double p = 1.0 / (1.0 + std::exp(-e));
                double wi = sample_weight ? w_tr_vec[f](r) : 1.0;
                g(r) = wi * (p - y_tr[f](r));
                double hr = wi * std::max(p * (1.0 - p), 1e-4);
                double sr = std::sqrt(std::max(0.0, hr));
                s(r) = sr;
                rhs(r) = (sr > 0.0) ? (sr * eta(r) - g(r) / sr) : 0.0;
              }
              Eigen::MatrixXd B(ntr, ntr);
              for (int c = 0; c < ntr; ++c) {
                double sc = s(c);
                const double* kc = K_tr[f].col(c).data();
                double* bc = B.col(c).data();
                for (int r = 0; r < ntr; ++r) bc[r] = s(r) * kc[r] * sc;
                bc[c] += lam;
              }
              Eigen::VectorXd u(ntr), v(ntr);
              if (!solve_spd_pair(B, rhs, s, u, v)) { fold_ok[f] = 0; break; }
              double denom = s.dot(v) + 1e-8 / lam;
              if (!(denom > 1e-18) || !std::isfinite(denom)) { fold_ok[f] = 0; break; }
              double b_tgt = s.dot(u) / denom;
              Eigen::VectorXd a_tgt = s.cwiseProduct(u - b_tgt * v);
              if (!a_tgt.allFinite() || !std::isfinite(b_tgt)) { fold_ok[f] = 0; break; }
              Eigen::VectorXd eta_tgt = K_tr[f] * a_tgt;
              eta_tgt.array() += b_tgt;

              Eigen::VectorXd d_a = a_tgt - a;
              double d_b = b_tgt - b;
              Eigen::VectorXd d_eta = eta_tgt - eta;

              auto eval_bin_obj_dual = [&](const Eigen::VectorXd& ac, double bc, const Eigen::VectorXd& ec) -> double {
                double obj = 0.0;
                for (int r = 0; r < ntr; ++r) {
                  double wi = sample_weight ? w_tr_vec[f](r) : 1.0;
                  double e = ec(r);
                  double log1pe = (e > 0.0) ? (e + std::log1p(std::exp(-e))) : std::log1p(std::exp(e));
                  obj += wi * (log1pe - y_tr[f](r) * e);
                }
                double reg_w2 = ac.dot(ec - Eigen::VectorXd::Constant(ntr, bc));
                obj += 0.5 * lam * std::max(0.0, reg_w2) + 0.5 * 1e-8 * bc * bc;
                return obj;
              };

              double cur_obj = eval_bin_obj_dual(a, b, eta);
              double step_scale = 1.0;
              bool accepted = false;
              Eigen::VectorXd a_cand = a, eta_cand = eta;
              double b_cand = b;
              for (int bt = 0; bt < 4; ++bt) {
                a_cand = a + step_scale * d_a;
                b_cand = b + step_scale * d_b;
                eta_cand = eta + step_scale * d_eta;
                if (a_cand.allFinite() && eta_cand.allFinite() && std::isfinite(b_cand)) {
                  double new_obj = eval_bin_obj_dual(a_cand, b_cand, eta_cand);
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
              a = std::move(a_cand);
              b = b_cand;
              eta = std::move(eta_cand);
              if (step_scale * (d_eta.norm() + std::abs(d_b)) < 1e-5 * std::max(1.0, eta.norm() + std::abs(b))) break;
            }
            if (fold_ok[f] && a.allFinite() && std::isfinite(b)) {
              alpha_warm[f] = a;
              b_warm[f] = b;
              eta_warm[f] = eta;
              alpha_folds[f] = std::move(a);
              b_folds[f] = b;
              if (nf > 0) {
                Eigen::VectorXd pf = Eigen::VectorXd::Zero(nf);
                if (ntr > 0) pf.noalias() = K_vt[f] * alpha_folds[f];
                for (int r = 0; r < nf; ++r) oof_eta(fold_rows[f][r]) = pf(r) + b;
              }
            } else {
              fold_ok[f] = 0;
            }
          }

          bool all_ok = true;
          Eigen::VectorXd alpha_bar = Eigen::VectorXd::Zero(N);
          double b_sum = 0.0;
          for (int f = 0; f < k_folds; ++f) {
            if (!fold_ok[f]) { all_ok = false; break; }
            int ntr = static_cast<int>(tr_rows[f].size());
            for (int r = 0; r < ntr; ++r) alpha_bar(tr_rows[f][r]) += alpha_folds[f](r);
            b_sum += b_folds[f];
          }
          if (!all_ok) continue;
          alpha_bar /= static_cast<double>(k_folds);
          double b_bar = b_sum / static_cast<double>(k_folds);
          Eigen::VectorXd eta_diff = oof_eta - eta_prior.col(0);
          double b_diff = b_bar - base_logits[0];

          bool improved_lam = false;
          double iter_best_ll = std::numeric_limits<double>::infinity();
          for (double alpha : alpha_grid) {
            Eigen::VectorXd cand = eta_prior.col(0) + alpha * eta_diff;
            double ll = math::compute_task_loss_from_eta(TaskType::Binary, N, 1, cand.data(), y_work.data(), sample_weight);
            if (std::isfinite(ll)) {
              iter_best_ll = std::min(iter_best_ll, ll);
              if (ll < best_oof_ll - 1e-7) {
                best_oof_ll = ll;
                best_Alpha_bar.col(0) = alpha * alpha_bar;
                best_b_bar(0) = base_logits[0] + alpha * b_diff;
                best_oof_eta = cand;
                selected_lam_rel = lam_rel_grid[li];
                selected_lambda = lam_rel_grid[li] * tot_w_all * 0.25;
                improved_lam = true;
              }
            }
          }

          if (use_ts_refinement) {
            double beta_opt = 1.0;
            for (int ts_it = 0; ts_it < 6; ++ts_it) {
              double g_ts = 0.0, h_ts = 1e-6;
              for (int i = 0; i < N; ++i) {
                double wi = sample_weight ? sample_weight[i] : 1.0;
                double d = eta_diff(i);
                double e = std::clamp(eta_prior(i, 0) + beta_opt * d, -30.0, 30.0);
                double p = 1.0 / (1.0 + std::exp(-e));
                g_ts += wi * (p - y_work[i]) * d;
                h_ts += wi * p * (1.0 - p) * d * d;
              }
              double sb = std::clamp(g_ts / h_ts, -0.5, 0.5);
              double max_b = (N >= 2000) ? 1.5 : 1.0;
              beta_opt = std::clamp(beta_opt - sb, 0.1, max_b);
              if (std::abs(sb) < 1e-4) break;
            }
            Eigen::VectorXd cand_ts = eta_prior.col(0) + beta_opt * eta_diff;
            double ll_ts = math::compute_task_loss_from_eta(TaskType::Binary, N, 1, cand_ts.data(), y_work.data(), sample_weight);
            if (std::isfinite(ll_ts)) {
              iter_best_ll = std::min(iter_best_ll, ll_ts);
              if (ll_ts < best_oof_ll - 1e-7) {
                best_oof_ll = ll_ts;
                best_Alpha_bar.col(0) = beta_opt * alpha_bar;
                best_b_bar(0) = base_logits[0] + beta_opt * b_diff;
                best_oof_eta = cand_ts;
                selected_lam_rel = lam_rel_grid[li];
                selected_lambda = lam_rel_grid[li] * tot_w_all * 0.25;
                improved_lam = true;
              }
            }
          }

          if (improved_lam) {
            stale_lam = 0;
          } else {
            stale_lam++;
            int max_stale_lam = (N >= 100000) ? 1 : 2;
            if (li <= 6 && stale_lam >= max_stale_lam && iter_best_ll > best_oof_ll + std::max(1e-12, 2e-4 * std::abs(best_oof_ll))) break;
          }
        }

        reconstruct_weights(best_Alpha_bar, best_b_bar);
        train_loo_eta.col(0) = best_oof_eta;
        return;
      }

      // Dual Multiclass valid Bohning MM bound (0.5) + safeguarded Nesterov MM acceleration
      const double alpha_b = 0.5;
      double best_oof_ll = math::compute_task_loss_from_eta(TaskType::Multiclass, N, out_dim, eta_prior.data(), y_work.data(), sample_weight);
      Eigen::MatrixXd best_Alpha_bar = Eigen::MatrixXd::Zero(N, out_dim);
      Eigen::VectorXd best_b_bar(out_dim);
      for (int c = 0; c < out_dim; ++c) best_b_bar(c) = base_logits[c];
      Eigen::MatrixXd best_oof_eta = eta_prior;

      std::vector<Eigen::MatrixXd> Alpha_warm(k_folds);
      std::vector<Eigen::VectorXd> b_warm(k_folds, best_b_bar);
      std::vector<Eigen::MatrixXd> eta_warm(k_folds);
      for (int f = 0; f < k_folds; ++f) {
        int ntr = static_cast<int>(tr_rows[f].size());
        Alpha_warm[f] = Eigen::MatrixXd::Zero(ntr, out_dim);
        eta_warm[f].resize(ntr, out_dim);
        for (int c = 0; c < out_dim; ++c) eta_warm[f].col(c).setConstant(base_logits[c]);
      }

      int stale_lam = 0;
      for (int li = n_lam - 1; li >= 0; --li) {
        const int max_mc_it = 12;
        Eigen::MatrixXd oof_eta = Eigen::MatrixXd::Zero(N, out_dim);
        std::vector<Eigen::MatrixXd> Alpha_folds(k_folds);
        std::vector<Eigen::VectorXd> b_folds(k_folds, best_b_bar);
        std::vector<uint8_t> fold_ok(k_folds, 1);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k_folds >= 2 && N >= 32)
#endif
        for (int f = 0; f < k_folds; ++f) {
          int ntr = static_cast<int>(tr_rows[f].size());
          int nf = static_cast<int>(fold_rows[f].size());
          double w_tr = sample_weight ? std::max(1.0, tot_w_all - fold_w_sum[f]) : static_cast<double>(std::max(1, ntr));
          double lam = lam_rel_grid[li] * w_tr * alpha_b;

          Eigen::MatrixXd Alpha = Alpha_warm[f];
          Eigen::MatrixXd Alpha_nest = Alpha;
          Eigen::VectorXd b = b_warm[f];
          Eigen::VectorXd b_nest = b;
          Eigen::MatrixXd eta = eta_warm[f];
          Eigen::MatrixXd eta_nest = eta;
          double t_nest = 1.0;

          if (ntr > 0) {
            Eigen::VectorXd s_mm(ntr);
            for (int r = 0; r < ntr; ++r) {
              double wi = sample_weight ? w_tr_vec[f](r) : 1.0;
              s_mm(r) = std::sqrt(std::max(0.0, alpha_b * wi));
            }
            Eigen::MatrixXd B(ntr, ntr);
            for (int c = 0; c < ntr; ++c) {
              double sc = s_mm(c);
              const double* kc = K_tr[f].col(c).data();
              double* bc = B.col(c).data();
              for (int r = 0; r < ntr; ++r) bc[r] = s_mm(r) * kc[r] * sc;
              bc[c] += lam;
            }
            Eigen::LLT<Eigen::MatrixXd> llt(B);
            bool use_llt = (llt.info() == Eigen::Success);
            Eigen::LDLT<Eigen::MatrixXd> ldlt;
            if (!use_llt) {
              ldlt.compute(B);
              if (ldlt.info() != Eigen::Success) { fold_ok[f] = 0; continue; }
            }
            Eigen::VectorXd v = use_llt ? Eigen::VectorXd(llt.solve(s_mm)) : Eigen::VectorXd(ldlt.solve(s_mm));
            double denom = s_mm.dot(v) + 1e-8 / lam;
            if (!v.allFinite() || !(denom > 1e-18) || !std::isfinite(denom)) { fold_ok[f] = 0; continue; }

            Eigen::MatrixXd R_mm(ntr, out_dim);
            std::vector<double> row_p(out_dim);
            for (int it = 0; it < max_mc_it; ++it) {
              for (int r = 0; r < ntr; ++r) {
                double wi = sample_weight ? w_tr_vec[f](r) : 1.0;
                double sr = s_mm(r);
                double max_e = eta_nest(r, 0);
                for (int c = 1; c < out_dim; ++c) {
                  double ec = eta_nest(r, c);
                  if (ec > max_e) max_e = ec;
                }
                double sum_exp = 0.0;
                for (int c = 0; c < out_dim; ++c) {
                  double ep = std::exp(std::clamp(eta_nest(r, c) - max_e, -60.0, 0.0));
                  row_p[c] = ep;
                  sum_exp += ep;
                }
                double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : (1.0 / out_dim);
                int cls = std::clamp(static_cast<int>(std::llround(y_tr[f](r))), 0, out_dim - 1);
                for (int c = 0; c < out_dim; ++c) {
                  double g_val = row_p[c] * inv_sum - ((c == cls) ? 1.0 : 0.0);
                  R_mm(r, c) = (sr > 0.0) ? (sr * eta_nest(r, c) - wi * g_val / sr) : 0.0;
                }
              }

              Eigen::MatrixXd U = use_llt ? Eigen::MatrixXd(llt.solve(R_mm)) : Eigen::MatrixXd(ldlt.solve(R_mm));
              if (!U.allFinite()) { fold_ok[f] = 0; break; }
              Eigen::VectorXd b_new = (U.transpose() * s_mm) / denom;
              if (!b_new.allFinite()) { fold_ok[f] = 0; break; }
              Eigen::MatrixXd Beta_new = U - v * b_new.transpose();
              Eigen::MatrixXd Alpha_new = s_mm.asDiagonal() * Beta_new;
              if (!Alpha_new.allFinite()) { fold_ok[f] = 0; break; }

              Eigen::MatrixXd eta_new(ntr, out_dim);
              math::gemm_f64_raw(false, false, ntr, out_dim, ntr,
                                 K_tr[f].data(), ntr, Alpha_new.data(), ntr, eta_new.data(), ntr, 1.0, 0.0);
              eta_new.rowwise() += b_new.transpose();

              Eigen::MatrixXd Alpha_prev = Alpha;
              Eigen::VectorXd b_prev = b;
              Eigen::MatrixXd eta_prev = eta;
              Eigen::MatrixXd d_eta_no_b = eta_new - eta_prev;
              d_eta_no_b.rowwise() -= (b_new - b_prev).transpose();
              double ip = (Alpha_nest - Alpha_new).cwiseProduct(d_eta_no_b).sum() + (b_nest - b_new).dot(b_new - b_prev);
              bool restart = (ip > 0.0);
              double t_next = restart ? 1.0 : (0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t_nest * t_nest)));
              double mom = restart ? 0.0 : ((t_nest - 1.0) / t_next);

              double diff = (eta_new - eta_prev).norm() + (b_new - b_prev).norm();
              Alpha = std::move(Alpha_new);
              b = std::move(b_new);
              eta = std::move(eta_new);
              if (mom > 0.0) {
                Alpha_nest.noalias() = Alpha + mom * (Alpha - Alpha_prev);
                b_nest.noalias() = b + mom * (b - b_prev);
                eta_nest.noalias() = eta + mom * (eta - eta_prev);
                t_nest = t_next;
              } else {
                Alpha_nest = Alpha;
                b_nest = b;
                eta_nest = eta;
                t_nest = 1.0;
              }
              if (diff < 1e-4 * std::max(1.0, eta.norm() + b.norm())) break;
            }
          }
          if (!fold_ok[f]) continue;
          Alpha_warm[f] = Alpha;
          b_warm[f] = b;
          eta_warm[f] = eta;
          Alpha_folds[f] = std::move(Alpha);
          b_folds[f] = std::move(b);
          if (nf > 0) {
            Eigen::MatrixXd pf = Eigen::MatrixXd::Zero(nf, out_dim);
            if (ntr > 0) {
              math::gemm_f64_raw(false, false, nf, out_dim, ntr,
                                 K_vt[f].data(), nf, Alpha_folds[f].data(), ntr, pf.data(), nf, 1.0, 0.0);
            }
            for (int c = 0; c < out_dim; ++c) {
              double bc = b_folds[f](c);
              for (int r = 0; r < nf; ++r) oof_eta(fold_rows[f][r], c) = pf(r, c) + bc;
            }
          }
        }

        bool all_ok = true;
        Eigen::MatrixXd Alpha_bar = Eigen::MatrixXd::Zero(N, out_dim);
        Eigen::VectorXd b_sum = Eigen::VectorXd::Zero(out_dim);
        for (int f = 0; f < k_folds; ++f) {
          if (!fold_ok[f]) { all_ok = false; break; }
          int ntr = static_cast<int>(tr_rows[f].size());
          for (int c = 0; c < out_dim; ++c) {
            const double* src = Alpha_folds[f].col(c).data();
            double* dst = Alpha_bar.col(c).data();
            for (int r = 0; r < ntr; ++r) dst[tr_rows[f][r]] += src[r];
          }
          b_sum += b_folds[f];
        }
        if (!all_ok) continue;
        Alpha_bar /= static_cast<double>(k_folds);
        Eigen::VectorXd b_bar = b_sum / static_cast<double>(k_folds);
        Eigen::VectorXd b_prior_v(out_dim);
        for (int c = 0; c < out_dim; ++c) b_prior_v(c) = base_logits[c];
        Eigen::MatrixXd eta_diff = oof_eta - eta_prior;
        Eigen::VectorXd b_diff = b_bar - b_prior_v;

        bool improved_lam = false;
        double iter_best_ll = std::numeric_limits<double>::infinity();
        for (double alpha : alpha_grid) {
          Eigen::MatrixXd cand = eta_prior + alpha * eta_diff;
          double ll = math::compute_task_loss_from_eta(TaskType::Multiclass, N, out_dim, cand.data(), y_work.data(), sample_weight);
          if (std::isfinite(ll)) {
            iter_best_ll = std::min(iter_best_ll, ll);
            if (ll < best_oof_ll - 1e-7) {
              best_oof_ll = ll;
              best_Alpha_bar = alpha * Alpha_bar;
              best_b_bar = b_prior_v + alpha * b_diff;
              best_oof_eta = cand;
              selected_lam_rel = lam_rel_grid[li];
              selected_lambda = lam_rel_grid[li] * tot_w_all * alpha_b;
              improved_lam = true;
            }
          }
        }

        if (use_ts_refinement) {
          double beta_opt = 1.0;
          math::compute_ts_refinement(TaskType::Multiclass, N, out_dim, oof_eta.data(), y_work.data(), 1.0, &beta_opt, nullptr, nullptr, nullptr, sample_weight);
          double beta_use = std::clamp(beta_opt, 0.1, 4.0);
          Eigen::MatrixXd cand_ts = beta_use * oof_eta;
          double ll_ts = math::compute_task_loss_from_eta(TaskType::Multiclass, N, out_dim, cand_ts.data(), y_work.data(), sample_weight);
          if (std::isfinite(ll_ts)) {
            iter_best_ll = std::min(iter_best_ll, ll_ts);
            if (ll_ts < best_oof_ll - 1e-7) {
              best_oof_ll = ll_ts;
              best_Alpha_bar = beta_use * Alpha_bar;
              best_b_bar = beta_use * b_bar;
              best_oof_eta = cand_ts;
              selected_lam_rel = lam_rel_grid[li];
              selected_lambda = lam_rel_grid[li] * tot_w_all * alpha_b;
              improved_lam = true;
            }
          }
        }

        if (improved_lam) {
          stale_lam = 0;
        } else {
          stale_lam++;
          int max_stale_lam = (N >= 100000) ? 1 : 2;
          if (li <= 6 && stale_lam >= max_stale_lam && iter_best_ll > best_oof_ll + std::max(1e-12, 2e-4 * std::abs(best_oof_ll))) break;
        }
      }

      reconstruct_weights(best_Alpha_bar, best_b_bar);
      train_loo_eta = best_oof_eta;
      return;
    }

    if (task == TaskType::Regression) {
      // Cached single-pass Regression Gram + Batched Multi-Lambda OOF Prediction (streaming fallback if > 512MB)
      std::vector<Eigen::MatrixXd> G_f(k_folds, Eigen::MatrixXd::Zero(P, P));
      std::vector<Eigen::VectorXd> rhs_f(k_folds, Eigen::VectorXd::Zero(P));

      if (cache_f64 || cache_f32) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k_folds >= 2 && N >= 512)
#endif
        for (int f = 0; f < k_folds; ++f) {
          const int nf = static_cast<int>(fold_rows[f].size());
          if (nf <= 0) continue;
          const auto& fr = fold_rows[f];
          if (cache_f64 && !sample_weight) {
            Eigen::VectorXd yf(nf);
            for (int r = 0; r < nf; ++r) yf(r) = y_work[fr[r]];
            math::syrk_f64_lower(true, P, nf, Phi_f[f].data(), nf, G_f[f].data(), P, 1.0, 0.0);
            math::gemv_f64_raw(true, nf, P, Phi_f[f].data(), nf, yf.data(), rhs_f[f].data(), 1.0, 0.0);
          } else {
            constexpr int kTileG = 16384;
            Eigen::MatrixXd Phi_tile(std::min(kTileG, nf), P);
            Eigen::VectorXd y_tile(std::min(kTileG, nf));
            bool first_t = true;
            for (int r0 = 0; r0 < nf; r0 += kTileG) {
              const int nc = std::min(kTileG, nf - r0);
              std::vector<double> sqw;
              if (sample_weight) {
                sqw.resize(nc);
                for (int r = 0; r < nc; ++r) {
                  double s = std::sqrt(sample_weight[fr[r0 + r]]);
                  sqw[r] = s;
                  y_tile(r) = s * y_work[fr[r0 + r]];
                }
              } else {
                for (int r = 0; r < nc; ++r) y_tile(r) = y_work[fr[r0 + r]];
              }
              if (cache_f64) {
                for (int c = 0; c < P; ++c) {
                  const double* src = Phi_f[f].col(c).data() + r0;
                  double* dst = Phi_tile.data() + static_cast<size_t>(c) * nc;
                  for (int r = 0; r < nc; ++r) dst[r] = sqw[r] * src[r];
                }
              } else {
                for (int c = 0; c < P; ++c) {
                  const float* src = Phi_f32[f].col(c).data() + r0;
                  double* dst = Phi_tile.data() + static_cast<size_t>(c) * nc;
                  if (sample_weight) {
                    for (int r = 0; r < nc; ++r) dst[r] = sqw[r] * static_cast<double>(src[r]);
                  } else {
                    for (int r = 0; r < nc; ++r) dst[r] = static_cast<double>(src[r]);
                  }
                }
              }
              math::syrk_f64_lower(true, P, nc, Phi_tile.data(), nc, G_f[f].data(), P, 1.0, first_t ? 0.0 : 1.0);
              math::gemv_f64_raw(true, nc, P, Phi_tile.data(), nc, y_tile.data(), rhs_f[f].data(), 1.0, first_t ? 0.0 : 1.0);
              first_t = false;
            }
          }
          math::mirror_lower_to_upper(P, G_f[f].data(), P);
        }
      } else {
        Eigen::MatrixXd Phi_ch;
        std::vector<Eigen::MatrixXd> Phi_cf(k_folds);
        std::vector<Eigen::VectorXd> y_cf(k_folds);
        for (int ch = 0; ch < n_chunks; ++ch) {
          int st = ch * kChunk;
          int nc = std::min(kChunk, N - st);
          build_basis_rows(grid, st, nc, true, true, te_ptr, Phi_ch);
          int cnt_f[12] = {};
          for (int r = 0; r < nc; ++r) cnt_f[row_to_fold[st + r]]++;
          for (int f = 0; f < k_folds; ++f) {
            Phi_cf[f].resize(cnt_f[f], P);
            y_cf[f].resize(cnt_f[f]);
          }
          int cur_f[12] = {};
          for (int r = 0; r < nc; ++r) {
            int f = row_to_fold[st + r];
            int u = cur_f[f]++;
            double sw_r = sample_weight ? std::sqrt(sample_weight[st + r]) : 1.0;
            y_cf[f](u) = sw_r * y_work[st + r];
          }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (P >= 8 && nc >= 256)
#endif
          for (int c = 0; c < P; ++c) {
            const double* src = Phi_ch.col(c).data();
            int pos_f[12] = {};
            if (sample_weight) {
              for (int r = 0; r < nc; ++r) {
                int f = row_to_fold[st + r];
                Phi_cf[f](pos_f[f]++, c) = std::sqrt(sample_weight[st + r]) * src[r];
              }
            } else {
              for (int r = 0; r < nc; ++r) {
                int f = row_to_fold[st + r];
                Phi_cf[f](pos_f[f]++, c) = src[r];
              }
            }
          }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k_folds >= 2 && N >= 512)
#endif
          for (int f = 0; f < k_folds; ++f) {
            int nf_c = cnt_f[f];
            if (nf_c <= 0) continue;
            math::syrk_f64_lower(true, P, nf_c, Phi_cf[f].data(), nf_c, G_f[f].data(), P, 1.0, 1.0);
            math::gemv_f64_raw(true, nf_c, P, Phi_cf[f].data(), nf_c, y_cf[f].data(), rhs_f[f].data(), 1.0, 1.0);
          }
        }
        for (int f = 0; f < k_folds; ++f) {
          math::mirror_lower_to_upper(P, G_f[f].data(), P);
        }
      }

      Eigen::MatrixXd G_tot = Eigen::MatrixXd::Zero(P, P);
      Eigen::VectorXd rhs_tot = Eigen::VectorXd::Zero(P);
      for (int f = 0; f < k_folds; ++f) {
        G_tot += G_f[f];
        rhs_tot += rhs_f[f];
      }

      std::vector<Eigen::MatrixXd> W_fold_all(k_folds, Eigen::MatrixXd::Zero(P, n_lam));
      std::vector<uint8_t> lam_ok(n_lam, 1);
      Eigen::MatrixXd W_sum_all = Eigen::MatrixXd::Zero(P, n_lam);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (N >= 512 || P >= 64)
#endif
      for (int li = 0; li < n_lam; ++li) {
        Eigen::VectorXd W_sum_l = Eigen::VectorXd::Zero(P);
        bool ok_l = true;
        for (int f = 0; f < k_folds; ++f) {
          int nf = static_cast<int>(fold_rows[f].size());
          int ntr = N - nf;
          double w_tr = sample_weight ? std::max(1.0, tot_w_all - fold_w_sum[f]) : static_cast<double>(std::max(1, ntr));
          double lam = lam_rel_grid[li] * w_tr;
          Eigen::MatrixXd A = G_tot - G_f[f];
          Eigen::VectorXd b = rhs_tot - rhs_f[f];
          for (int c = 0; c < P - 1; ++c) A(c, c) += lam * col_penalty_mult(c);
          A(P - 1, P - 1) += 1e-8;
          Eigen::LDLT<Eigen::MatrixXd> ldlt(A);
          if (ldlt.info() != Eigen::Success) {
            ok_l = false;
            break;
          }
          Eigen::VectorXd w_f = ldlt.solve(b);
          if (!w_f.allFinite()) {
            ok_l = false;
            break;
          }
          W_fold_all[f].col(li) = w_f;
          W_sum_l += w_f;
        }
        if (ok_l) {
          W_sum_all.col(li) = W_sum_l / static_cast<double>(k_folds);
        } else {
          lam_ok[li] = 0;
        }
      }

      Eigen::MatrixXd oof_eta_all = Eigen::MatrixXd::Zero(N, n_lam);
      if (cache_f64 || cache_f32) {
        std::vector<Eigen::MatrixXd> eta_fold_pred(k_folds);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k_folds >= 2 && N >= 512)
#endif
        for (int f = 0; f < k_folds; ++f) {
          const int nf = static_cast<int>(fold_rows[f].size());
          if (nf <= 0) continue;
          eta_fold_pred[f].resize(nf, n_lam);
          if (cache_f64) {
            math::gemm_f64_raw(false, false, nf, n_lam, P, Phi_f[f].data(), nf,
                               W_fold_all[f].data(), P, eta_fold_pred[f].data(), nf, 1.0, 0.0);
          } else {
            Eigen::MatrixXf W_f32 = W_fold_all[f].cast<float>();
            Eigen::MatrixXf pf32(nf, n_lam);
            math::gemm_f32_raw(false, false, nf, n_lam, P, Phi_f32[f].data(), nf,
                               W_f32.data(), P, pf32.data(), nf, 1.0f, 0.0f);
            eta_fold_pred[f] = pf32.cast<double>();
          }
        }
        for (int f = 0; f < k_folds; ++f) {
          const int nf = static_cast<int>(fold_rows[f].size());
          const auto& fr = fold_rows[f];
          for (int li = 0; li < n_lam; ++li) {
            const double* src_l = eta_fold_pred[f].col(li).data();
            double* dst_l = oof_eta_all.col(li).data();
            for (int u = 0; u < nf; ++u) dst_l[fr[u]] = src_l[u];
          }
        }
      } else {
        Eigen::MatrixXd Phi_ch;
        std::vector<Eigen::MatrixXd> Phi_cf(k_folds);
        std::vector<Eigen::MatrixXd> eta_cf(k_folds);
        std::vector<std::vector<int>> rows_cf(k_folds);
        for (int ch = 0; ch < n_chunks; ++ch) {
          int st = ch * kChunk;
          int nc = std::min(kChunk, N - st);
          build_basis_rows(grid, st, nc, true, true, te_ptr, Phi_ch);
          int cnt_f[12] = {};
          for (int r = 0; r < nc; ++r) cnt_f[row_to_fold[st + r]]++;
          for (int f = 0; f < k_folds; ++f) {
            Phi_cf[f].resize(cnt_f[f], P);
            rows_cf[f].clear();
            rows_cf[f].reserve(cnt_f[f]);
            eta_cf[f].resize(cnt_f[f], n_lam);
          }
          for (int r = 0; r < nc; ++r) rows_cf[row_to_fold[st + r]].push_back(st + r);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (P >= 8 && nc >= 256)
#endif
          for (int c = 0; c < P; ++c) {
            const double* src = Phi_ch.col(c).data();
            int pos_f[12] = {};
            for (int r = 0; r < nc; ++r) {
              int f = row_to_fold[st + r];
              Phi_cf[f](pos_f[f]++, c) = src[r];
            }
          }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k_folds >= 2 && N >= 512)
#endif
          for (int f = 0; f < k_folds; ++f) {
            int nf_c = cnt_f[f];
            if (nf_c > 0) {
              math::gemm_f64_raw(false, false, nf_c, n_lam, P, Phi_cf[f].data(), nf_c,
                                 W_fold_all[f].data(), P, eta_cf[f].data(), nf_c, 1.0, 0.0);
            }
          }
          for (int f = 0; f < k_folds; ++f) {
            int nf_c = cnt_f[f];
            for (int li = 0; li < n_lam; ++li) {
              const double* src_l = eta_cf[f].col(li).data();
              double* dst_l = oof_eta_all.col(li).data();
              for (int u = 0; u < nf_c; ++u) dst_l[rows_cf[f][u]] = src_l[u];
            }
          }
        }
      }

      double best_oof_loss = math::compute_task_loss_from_eta(TaskType::Regression, N, 1, eta_prior.data(), y_work.data(), sample_weight);
      Eigen::VectorXd best_w_bar = W_prior.col(0);
      Eigen::VectorXd best_oof_eta = eta_prior.col(0);
      for (int li = n_lam - 1; li >= 0; --li) {
        if (!lam_ok[li]) continue;
        Eigen::VectorXd oof_l = oof_eta_all.col(li);
        Eigen::VectorXd eta_diff = oof_l - eta_prior.col(0);
        Eigen::VectorXd w_diff = W_sum_all.col(li) - W_prior.col(0);
        for (double alpha : alpha_grid) {
          Eigen::VectorXd cand = eta_prior.col(0) + alpha * eta_diff;
          double loss = math::compute_task_loss_from_eta(TaskType::Regression, N, 1, cand.data(), y_work.data(), sample_weight);
          if (std::isfinite(loss) && loss < best_oof_loss - 1e-7) {
            best_oof_loss = loss;
            best_w_bar = W_prior.col(0) + alpha * w_diff;
            best_oof_eta = cand;
            selected_lam_rel = lam_rel_grid[li];
            selected_lambda = lam_rel_grid[li] * tot_w_all;
          }
        }
      }
      W_anchor.col(0) = best_w_bar;
      for (int i = 0; i < N; ++i) train_loo_eta(i, 0) = best_oof_eta(i) * y_std + y_mean;
      return;
    }

    // Classification (Binary / Multiclass): Phi_f32 or Phi_f is already populated & standardized from Pass 1!
    std::vector<std::vector<double>> y_fold(k_folds);
    std::vector<std::vector<double>> w_fold;
    if (sample_weight) w_fold.resize(k_folds);
    for (int f = 0; f < k_folds; ++f) {
      int nf = static_cast<int>(fold_rows[f].size());
      y_fold[f].resize(nf);
      for (int r = 0; r < nf; ++r) y_fold[f][r] = y_work[fold_rows[f][r]];
      if (sample_weight) {
        w_fold[f].resize(nf);
        for (int r = 0; r < nf; ++r) w_fold[f][r] = sample_weight[fold_rows[f][r]];
      }
    }

    struct FoldTrainBlocks {
      int ntr = 0;
      int nb = 0;
      int blk_g[12] = {};
      int blk_off[13] = {};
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

    struct TrSlice {
      int g_id = 0;
      int g_off = 0;
      int tr_off = 0;
      int len = 0;
    };
    auto build_tr_slices = [&](const FoldTrainBlocks& tb, int slice_len = 8192) -> std::vector<TrSlice> {
      std::vector<TrSlice> slices;
      for (int b = 0; b < tb.nb; ++b) {
        int g_id = tb.blk_g[b];
        int off = tb.blk_off[b];
        int ng = tb.blk_off[b + 1] - off;
        for (int r = 0; r < ng; r += slice_len) {
          int len = std::min(slice_len, ng - r);
          slices.push_back(TrSlice{g_id, r, off + r, len});
        }
      }
      return slices;
    };

    if (task == TaskType::Binary) {
      double best_oof_ll = math::compute_task_loss_from_eta(TaskType::Binary, N, 1, eta_prior.data(), y_work.data(), sample_weight);
      Eigen::VectorXd best_w_bar = W_prior.col(0);
      Eigen::VectorXd best_oof_eta = eta_prior.col(0);

      std::vector<Eigen::VectorXd> w_warm(k_folds, W_prior.col(0));
      std::vector<Eigen::VectorXd> eta_warm;
      std::vector<Eigen::VectorXf> eta_warm_f32;
      std::vector<std::vector<int>> hess_pos_f(k_folds);
      std::vector<std::vector<double>> hess_w_sqrt_f(k_folds);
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
      std::vector<std::vector<TrSlice>> tr_slices_f(k_folds);
      for (int f = 0; f < k_folds; ++f) {
        tr_blocks[f] = make_tr_blocks(f);
        tr_slices_f[f] = build_tr_slices(tr_blocks[f]);
      }

      // Stratified Horvitz-Thompson Hessian subsampling (F6)
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k_folds >= 2 && (N >= 512 || P >= 64))
#endif
      for (int f = 0; f < k_folds; ++f) {
        const FoldTrainBlocks& tb = tr_blocks[f];
        int ntr = tb.ntr;
        const int n_hess_cap = 16384;
        std::vector<int> pos_0, pos_1;
        pos_0.reserve(ntr);
        pos_1.reserve(ntr);
        for (int b = 0; b < tb.nb; ++b) {
          int g_id = tb.blk_g[b];
          int off = tb.blk_off[b];
          int ng = tb.blk_off[b + 1] - off;
          const double* yg = y_fold[g_id].data();
          for (int r = 0; r < ng; ++r) {
            if (yg[r] > 0.5) pos_1.push_back(off + r);
            else pos_0.push_back(off + r);
          }
        }
        int n0 = static_cast<int>(pos_0.size());
        int n1 = static_cast<int>(pos_1.size());
        std::vector<std::pair<int, double>> sel_pw;
        if (ntr <= n_hess_cap || (n0 == 0 || n1 == 0)) {
          int nh = std::min(ntr, n_hess_cap);
          sel_pw.reserve(nh);
          double w_ht = (nh > 0) ? (static_cast<double>(ntr) / static_cast<double>(nh)) : 1.0;
          for (int r = 0; r < nh; ++r) {
            int pos = (nh == ntr) ? r : static_cast<int>((static_cast<int64_t>(r) * ntr) / nh);
            sel_pw.emplace_back(pos, std::sqrt(w_ht));
          }
        } else {
          int n_min = std::min(n0, n1);
          if (n_min <= n_hess_cap / 2) {
            const auto& p_min = (n1 <= n0) ? pos_1 : pos_0;
            const auto& p_maj = (n1 <= n0) ? pos_0 : pos_1;
            int n_maj = static_cast<int>(p_maj.size());
            int n_maj_sub = std::min(n_maj, n_hess_cap - n_min);
            double w_maj_sqrt = std::sqrt(static_cast<double>(n_maj) / static_cast<double>(std::max(1, n_maj_sub)));
            sel_pw.reserve(n_min + n_maj_sub);
            for (int pos_m : p_min) sel_pw.emplace_back(pos_m, 1.0);
            for (int r = 0; r < n_maj_sub; ++r) {
              int idx = static_cast<int>((static_cast<int64_t>(r) * n_maj) / n_maj_sub);
              sel_pw.emplace_back(p_maj[idx], w_maj_sqrt);
            }
          } else {
            int n_sub1 = std::clamp(static_cast<int>(std::llround(
                                        static_cast<double>(n_hess_cap) * static_cast<double>(n1) / static_cast<double>(ntr))),
                                    1, n_hess_cap - 1);
            int n_sub0 = n_hess_cap - n_sub1;
            double w1_sqrt = std::sqrt(static_cast<double>(n1) / static_cast<double>(n_sub1));
            double w0_sqrt = std::sqrt(static_cast<double>(n0) / static_cast<double>(n_sub0));
            sel_pw.reserve(n_hess_cap);
            for (int r = 0; r < n_sub1; ++r) {
              sel_pw.emplace_back(pos_1[static_cast<int>((static_cast<int64_t>(r) * n1) / n_sub1)], w1_sqrt);
            }
            for (int r = 0; r < n_sub0; ++r) {
              sel_pw.emplace_back(pos_0[static_cast<int>((static_cast<int64_t>(r) * n0) / n_sub0)], w0_sqrt);
            }
          }
          std::sort(sel_pw.begin(), sel_pw.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        }

        int n_hess = static_cast<int>(sel_pw.size());
        hess_pos_f[f].resize(n_hess);
        hess_w_sqrt_f[f].resize(n_hess);
        for (int r = 0; r < n_hess; ++r) {
          hess_pos_f[f][r] = sel_pw[r].first;
          hess_w_sqrt_f[f][r] = sel_pw[r].second;
        }
        std::vector<int> hess_g, hess_lr;
        if (sample_weight || (n_hess < ntr && n_hess > 0)) {
          hess_g.resize(n_hess);
          hess_lr.resize(n_hess);
          int b = 0;
          for (int r = 0; r < n_hess; ++r) {
            int pos = hess_pos_f[f][r];
            while (b + 1 < tb.nb && pos >= tb.blk_off[b + 1]) ++b;
            hess_g[r] = tb.blk_g[b];
            hess_lr[r] = pos - tb.blk_off[b];
            if (sample_weight) {
              hess_w_sqrt_f[f][r] *= std::sqrt(w_fold[hess_g[r]][hess_lr[r]]);
            }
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

      const bool use_bin_tasks = (use_f32_cls && N >= 20000);
      int stale_lam = 0;
      Eigen::VectorXd cand_buf(N);

      for (int li = n_lam - 1; li >= 0; --li) {
        const int max_irls_it = use_f32_cls
                                    ? ((N >= 100000) ? ((li == n_lam - 1) ? 4 : 3) : ((li == n_lam - 1) ? 6 : 4))
                                    : 10;
        Eigen::VectorXd oof_eta = Eigen::VectorXd::Zero(N);
        std::vector<Eigen::VectorXd> w_folds(k_folds);
        std::vector<uint8_t> fold_ok(k_folds, 1);

        auto solve_bin_fold = [&](int f) {
          const FoldTrainBlocks& tb = tr_blocks[f];
          const auto& slices = tr_slices_f[f];
          const int n_sl = static_cast<int>(slices.size());
          int ntr = tb.ntr;
          int nf = static_cast<int>(fold_rows[f].size());
          int n_hess = static_cast<int>(hess_pos_f[f].size());
          double w_tr = sample_weight ? std::max(1.0, tot_w_all - fold_w_sum[f]) : static_cast<double>(std::max(1, ntr));
          double lam = lam_rel_grid[li] * w_tr * 0.25;
          Eigen::VectorXd w = w_warm[f];

          if (use_f32_cls) {
            Eigen::MatrixXf PhiH_buf, G_f32(P, P);
            Eigen::MatrixXd G(P, P);
            std::vector<float> h_vec_f32(n_hess);
            Eigen::VectorXf eta_f32 = eta_warm_f32[f];
            Eigen::VectorXf g_all_f32(ntr), d_eta_f32(ntr);
            Eigen::VectorXd grad_loss(P);
            std::vector<Eigen::VectorXf> sl_grads(std::max(1, n_sl), Eigen::VectorXf::Zero(P));
            std::vector<Eigen::VectorXf> sl_arg(std::max(1, n_sl));
            std::vector<Eigen::VectorXf> sl_exp(std::max(1, n_sl));
            for (int si = 0; si < n_sl; ++si) {
              sl_arg[si].resize(slices[si].len);
              sl_exp[si].resize(slices[si].len);
            }
            std::vector<double> sl_obj(std::max(1, n_sl), 0.0);

            for (int it = 0; it < max_irls_it && ntr > 0; ++it) {
              auto grad_slice = [&](int si) {
                const TrSlice& sl = slices[si];
                const double* yg = y_fold[sl.g_id].data() + sl.g_off;
                const double* wg = sample_weight ? (w_fold[sl.g_id].data() + sl.g_off) : nullptr;
                float* ga = g_all_f32.data() + sl.tr_off;
                const float* ep = eta_f32.data() + sl.tr_off;
                float* arg_p = sl_arg[si].data();
                float* exp_p = sl_exp[si].data();
                for (int r = 0; r < sl.len; ++r) {
                  arg_p[r] = -std::clamp(ep[r], -20.0f, 20.0f);
                }
                math::vexp_f32(sl.len, arg_p, exp_p);
                for (int r = 0; r < sl.len; ++r) {
                  double p = 1.0 / (1.0 + static_cast<double>(exp_p[r]));
                  double wi = wg ? wg[r] : 1.0;
                  ga[r] = static_cast<float>(wi * (p - yg[r]));
                }
                const int ng_tot = static_cast<int>(Phi_f32[sl.g_id].rows());
                math::gemv_f32_raw(true, sl.len, P, Phi_f32[sl.g_id].data() + sl.g_off, ng_tot,
                                   ga, sl_grads[si].data(), 1.0f, 0.0f);
              };
              if (use_bin_tasks && n_sl >= 2) {
                for (int si = 0; si < n_sl; ++si) {
#ifdef _OPENMP
#pragma omp task firstprivate(si) shared(grad_slice)
#endif
                  {
                    grad_slice(si);
                  }
                }
#ifdef _OPENMP
#pragma omp taskwait
#endif
              } else {
                for (int si = 0; si < n_sl; ++si) grad_slice(si);
              }
              grad_loss.setZero();
              for (int si = 0; si < n_sl; ++si) grad_loss += sl_grads[si].cast<double>();
              for (int c = 0; c < P - 1; ++c) grad_loss(c) += lam * col_penalty_mult(c) * w(c);
              grad_loss(P - 1) += 1e-8 * w(P - 1);

              {
                constexpr int kHV = 1024;
                float h_arg[kHV], h_exp[kHV];
                for (int r0 = 0; r0 < n_hess; r0 += kHV) {
                  const int cn = std::min(kHV, n_hess - r0);
                  for (int k = 0; k < cn; ++k) {
                    h_arg[k] = -std::clamp(eta_f32(hess_pos_f[f][r0 + k]), -20.0f, 20.0f);
                  }
                  math::vexp_f32(cn, h_arg, h_exp);
                  for (int k = 0; k < cn; ++k) {
                    double p = 1.0 / (1.0 + static_cast<double>(h_exp[k]));
                    h_vec_f32[r0 + k] = static_cast<float>(std::sqrt(std::max(p * (1.0 - p), 1e-4)) * hess_w_sqrt_f[f][r0 + k]);
                  }
                }
              }
              if (n_hess < ntr) {
                if (PhiH_buf.rows() < n_hess || PhiH_buf.cols() != P) PhiH_buf.resize(n_hess, P);
                const Eigen::MatrixXf& Phi_r32 = PhiSub_f32[f];
                for (int c = 0; c < P; ++c) {
                  const float* src_c = Phi_r32.col(c).data();
                  float* dst_c = PhiH_buf.col(c).data();
                  for (int r = 0; r < n_hess; ++r) dst_c[r] = src_c[r] * h_vec_f32[r];
                }
                math::syrk_f32_lower(true, P, n_hess, PhiH_buf.data(), n_hess, G_f32.data(), P, 1.0f, 0.0f);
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
                  math::syrk_f32_lower(true, P, ng, PhiH_buf.data(), ng, G_f32.data(), P, 1.0f, first_h ? 0.0f : 1.0f);
                  first_h = false;
                }
                if (first_h) G_f32.setZero();
              }
              G = G_f32.cast<double>();
              math::mirror_lower_to_upper(P, G.data(), P);
              for (int c = 0; c < P - 1; ++c) G(c, c) += lam * col_penalty_mult(c);
              G(P - 1, P - 1) += 1e-8;
              Eigen::LDLT<Eigen::MatrixXd> ldlt(G);
              if (ldlt.info() != Eigen::Success) { fold_ok[f] = 0; break; }
              Eigen::VectorXd step = ldlt.solve(grad_loss);
              if (!step.allFinite()) { fold_ok[f] = 0; break; }
              double step_norm = step.norm();

              Eigen::VectorXf neg_step_f32 = (-step).cast<float>();
              if (!neg_step_f32.allFinite()) { fold_ok[f] = 0; break; }
              auto deta_slice = [&](int si) {
                const TrSlice& sl = slices[si];
                const int ng_tot = static_cast<int>(Phi_f32[sl.g_id].rows());
                math::gemv_f32_raw(false, sl.len, P, Phi_f32[sl.g_id].data() + sl.g_off, ng_tot,
                                   neg_step_f32.data(), d_eta_f32.data() + sl.tr_off, 1.0f, 0.0f);
              };
              if (use_bin_tasks && n_sl >= 2) {
                for (int si = 0; si < n_sl; ++si) {
#ifdef _OPENMP
#pragma omp task firstprivate(si) shared(deta_slice)
#endif
                  {
                    deta_slice(si);
                  }
                }
#ifdef _OPENMP
#pragma omp taskwait
#endif
              } else {
                for (int si = 0; si < n_sl; ++si) deta_slice(si);
              }

              auto eval_bin_obj_f32 = [&](const Eigen::VectorXd& wc, float scale_a) -> double {
                auto obj_slice = [&](int si) {
                  const TrSlice& sl = slices[si];
                  const double* yg = y_fold[sl.g_id].data() + sl.g_off;
                  const double* wg = sample_weight ? (w_fold[sl.g_id].data() + sl.g_off) : nullptr;
                  const float* ep = eta_f32.data() + sl.tr_off;
                  const float* dp = d_eta_f32.data() + sl.tr_off;
                  float* arg_p = sl_arg[si].data();
                  float* exp_p = sl_exp[si].data();
                  for (int r = 0; r < sl.len; ++r) {
                    float e = ep[r] + scale_a * dp[r];
                    arg_p[r] = -std::min(80.0f, std::abs(e));
                  }
                  math::vexp_f32(sl.len, arg_p, exp_p);
                  double o_s = 0.0;
                  constexpr int kLV = 512;
                  double ex_d[kLV], lp_d[kLV];
                  for (int r0 = 0; r0 < sl.len; r0 += kLV) {
                    const int cn = std::min(kLV, sl.len - r0);
                    for (int k = 0; k < cn; ++k) ex_d[k] = static_cast<double>(exp_p[r0 + k]);
                    math::vlog1p_f64(cn, ex_d, lp_d);
                    for (int k = 0; k < cn; ++k) {
                      int r = r0 + k;
                      double wi = wg ? wg[r] : 1.0;
                      double e = static_cast<double>(ep[r] + scale_a * dp[r]);
                      double log1pe = ((e > 0.0) ? e : 0.0) + lp_d[k];
                      o_s += wi * (log1pe - yg[r] * e);
                    }
                  }
                  sl_obj[si] = o_s;
                };
                if (use_bin_tasks && n_sl >= 2) {
                  for (int si = 0; si < n_sl; ++si) {
#ifdef _OPENMP
#pragma omp task firstprivate(si) shared(obj_slice)
#endif
                    {
                      obj_slice(si);
                    }
                  }
#ifdef _OPENMP
#pragma omp taskwait
#endif
                } else {
                  for (int si = 0; si < n_sl; ++si) obj_slice(si);
                }
                double obj = 0.0;
                for (int si = 0; si < n_sl; ++si) obj += sl_obj[si];
                for (int c = 0; c < P - 1; ++c) obj += 0.5 * lam * col_penalty_mult(c) * wc(c) * wc(c);
                obj += 0.5 * 1e-8 * wc(P - 1) * wc(P - 1);
                return obj;
              };

              double cur_obj = eval_bin_obj_f32(w, 0.0f);
              double step_scale = 1.0;
              bool accepted = false;
              Eigen::VectorXd w_cand = w;
              for (int bt = 0; bt < 4; ++bt) {
                w_cand = w - step_scale * step;
                if (w_cand.allFinite()) {
                  double new_obj = eval_bin_obj_f32(w_cand, static_cast<float>(step_scale));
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
              float sf = static_cast<float>(step_scale);
              eta_f32.noalias() += sf * d_eta_f32;
              if (step_scale * step_norm < 1e-5 * std::max(1.0, w.norm())) break;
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
            Eigen::VectorXd g_all(ntr), d_eta(ntr), grad_loss(P);

            for (int it = 0; it < max_irls_it && ntr > 0; ++it) {
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                const double* yg = y_fold[g_id].data();
                const double* wg = sample_weight ? w_fold[g_id].data() : nullptr;
                for (int r = 0; r < ng; ++r) {
                  double e = std::clamp(eta(off + r), -20.0, 20.0);
                  double p = 1.0 / (1.0 + std::exp(-e));
                  double wi = wg ? wg[r] : 1.0;
                  g_all(off + r) = wi * (p - yg[r]);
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
                h_vec[r] = std::sqrt(std::max(p * (1.0 - p), 1e-4)) * hess_w_sqrt_f[f][r];
              }
              if (n_hess < ntr) {
                if (PhiH_buf.rows() < n_hess || PhiH_buf.cols() != P) PhiH_buf.resize(n_hess, P);
                const Eigen::MatrixXd& Phi_r = PhiSub_f[f];
                for (int c = 0; c < P; ++c) {
                  const double* src_c = Phi_r.col(c).data();
                  double* dst_c = PhiH_buf.col(c).data();
                  for (int r = 0; r < n_hess; ++r) dst_c[r] = src_c[r] * h_vec[r];
                }
                math::syrk_f64_lower(true, P, n_hess, PhiH_buf.data(), n_hess, G.data(), P, 1.0, 0.0);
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
                  math::syrk_f64_lower(true, P, ng, PhiH_buf.data(), ng, G.data(), P, 1.0, first_h ? 0.0 : 1.0);
                  first_h = false;
                }
                if (first_h) G.setZero();
              }
              math::mirror_lower_to_upper(P, G.data(), P);
              for (int c = 0; c < P - 1; ++c) G(c, c) += lam * col_penalty_mult(c);
              G(P - 1, P - 1) += 1e-8;
              Eigen::LDLT<Eigen::MatrixXd> ldlt(G);
              if (ldlt.info() != Eigen::Success) { fold_ok[f] = 0; break; }
              Eigen::VectorXd step = ldlt.solve(grad_loss);
              if (!step.allFinite()) { fold_ok[f] = 0; break; }
              double step_norm = step.norm();

              Eigen::VectorXd neg_step = -step;
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                if (ng > 0) {
                  math::gemv_f64_raw(false, ng, P, Phi_f[g_id].data(), ng, neg_step.data(),
                                     d_eta.data() + off, 1.0, 0.0);
                }
              }

              auto eval_bin_obj = [&](const Eigen::VectorXd& wc, double scale_a) -> double {
                double obj = 0.0;
                for (int b = 0; b < tb.nb; ++b) {
                  int g_id = tb.blk_g[b];
                  int off = tb.blk_off[b];
                  int ng = tb.blk_off[b + 1] - off;
                  const double* yg = y_fold[g_id].data();
                  const double* wg = sample_weight ? w_fold[g_id].data() : nullptr;
                  for (int r = 0; r < ng; ++r) {
                    double wi = wg ? wg[r] : 1.0;
                    double e = eta(off + r) + scale_a * d_eta(off + r);
                    double log1pe = (e > 0.0) ? (e + std::log1p(std::exp(-e))) : std::log1p(std::exp(e));
                    obj += wi * (log1pe - yg[r] * e);
                  }
                }
                for (int c = 0; c < P - 1; ++c) obj += 0.5 * lam * col_penalty_mult(c) * wc(c) * wc(c);
                obj += 0.5 * 1e-8 * wc(P - 1) * wc(P - 1);
                return obj;
              };
              double cur_obj = eval_bin_obj(w, 0.0);
              double step_scale = 1.0;
              bool accepted = false;
              Eigen::VectorXd w_cand = w;
              for (int bt = 0; bt < 4; ++bt) {
                w_cand = w - step_scale * step;
                if (w_cand.allFinite()) {
                  double new_obj = eval_bin_obj(w_cand, step_scale);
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
              eta.noalias() += step_scale * d_eta;
              if (step_scale * step_norm < 1e-5 * std::max(1.0, w.norm())) break;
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
        };

        if (use_bin_tasks) {
#ifdef _OPENMP
#pragma omp parallel
          {
#pragma omp single
            {
              for (int f = 0; f < k_folds; ++f) {
#pragma omp task firstprivate(f) shared(solve_bin_fold)
                {
                  solve_bin_fold(f);
                }
              }
#pragma omp taskwait
            }
          }
#else
          for (int f = 0; f < k_folds; ++f) solve_bin_fold(f);
#endif
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if ((N >= 2000 || P >= 64) && k_folds >= 2)
#endif
          for (int f = 0; f < k_folds; ++f) solve_bin_fold(f);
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
          cand_buf.noalias() = eta_prior.col(0) + alpha * eta_diff;
          double ll = math::compute_task_loss_from_eta(TaskType::Binary, N, 1, cand_buf.data(), y_work.data(), sample_weight);
          if (std::isfinite(ll)) {
            iter_best_ll = std::min(iter_best_ll, ll);
            if (ll < best_oof_ll - 1e-7) {
              best_oof_ll = ll;
              best_w_bar = W_prior.col(0) + alpha * w_diff;
              best_oof_eta = cand_buf;
              selected_lam_rel = lam_rel_grid[li];
              selected_lambda = lam_rel_grid[li] * tot_w_all * 0.25;
              improved_lam = true;
            }
          }
        }

        // Vectorized & parallel intercept-preserving Binary TS refinement: eta_prior + beta * (oof_eta - eta_prior) (F6)
        if (use_ts_refinement) {
          double beta_opt = 1.0;
          constexpr int kTsBlk = 4096;
          constexpr int kTsVec = 1024;
          const bool use_ts_blocked = (N >= 16384);
          const int n_ts_blks = use_ts_blocked ? ((N + kTsBlk - 1) / kTsBlk) : 1;
          const bool par_ts = use_ts_blocked && math::can_parallel_loss_blocks(n_ts_blks);
          std::vector<double> blk_g(use_ts_blocked ? n_ts_blks : 1, 0.0);
          std::vector<double> blk_h(use_ts_blocked ? n_ts_blks : 1, 0.0);
          const double* ep0 = eta_prior.col(0).data();
          const double* edp = eta_diff.data();
          const double* ywp = y_work.data();
          for (int ts_it = 0; ts_it < 6; ++ts_it) {
            auto eval_ts_blk = [&](int i0, int i1, double& og, double& oh) noexcept {
              double gl = 0.0, hl = 0.0;
              double arg_b[kTsVec], exp_b[kTsVec];
              for (int c0 = i0; c0 < i1; c0 += kTsVec) {
                const int cn = std::min(kTsVec, i1 - c0);
                for (int k = 0; k < cn; ++k) {
                  arg_b[k] = -std::clamp(ep0[c0 + k] + beta_opt * edp[c0 + k], -30.0, 30.0);
                }
                math::vexp_f64(cn, arg_b, exp_b);
                if (!sample_weight) {
                  for (int k = 0; k < cn; ++k) {
                    double p = 1.0 / (1.0 + exp_b[k]);
                    double d = edp[c0 + k];
                    gl += (p - ywp[c0 + k]) * d;
                    hl += p * (1.0 - p) * d * d;
                  }
                } else {
                  for (int k = 0; k < cn; ++k) {
                    double wi = sample_weight[c0 + k];
                    double p = 1.0 / (1.0 + exp_b[k]);
                    double d = edp[c0 + k];
                    gl += wi * (p - ywp[c0 + k]) * d;
                    hl += wi * p * (1.0 - p) * d * d;
                  }
                }
              }
              og = gl;
              oh = hl;
            };
            double g_ts = 0.0, h_ts = 1e-6;
            if (use_ts_blocked) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_ts)
#endif
              for (int b = 0; b < n_ts_blks; ++b) {
                int i0 = b * kTsBlk;
                eval_ts_blk(i0, std::min(N, i0 + kTsBlk), blk_g[b], blk_h[b]);
              }
              for (int b = 0; b < n_ts_blks; ++b) {
                g_ts += blk_g[b];
                h_ts += blk_h[b];
              }
            } else {
              double gl = 0.0, hl = 0.0;
              eval_ts_blk(0, N, gl, hl);
              g_ts += gl;
              h_ts += hl;
            }
            double sb = std::clamp(g_ts / h_ts, -0.5, 0.5);
            double max_b = (N >= 2000) ? 1.5 : 1.0;
            beta_opt = std::clamp(beta_opt - sb, 0.1, max_b);
            if (std::abs(sb) < 1e-4) break;
          }
          cand_buf.noalias() = eta_prior.col(0) + beta_opt * eta_diff;
          double ll_ts = math::compute_task_loss_from_eta(TaskType::Binary, N, 1, cand_buf.data(), y_work.data(), sample_weight);
          if (std::isfinite(ll_ts)) {
            iter_best_ll = std::min(iter_best_ll, ll_ts);
            if (ll_ts < best_oof_ll - 1e-7) {
              best_oof_ll = ll_ts;
              best_w_bar = W_prior.col(0) + beta_opt * w_diff;
              best_oof_eta = cand_buf;
              selected_lam_rel = lam_rel_grid[li];
              selected_lambda = lam_rel_grid[li] * tot_w_all * 0.25;
              improved_lam = true;
            }
          }
        }

        if (improved_lam) {
          stale_lam = 0;
        } else {
          stale_lam++;
          int max_stale_lam = 2;
          if (li <= 4 && stale_lam >= max_stale_lam && iter_best_ll > best_oof_ll + std::max(1e-12, 2e-4 * std::abs(best_oof_ll))) break;
        }
      }

      W_anchor.col(0) = best_w_bar;
      train_loo_eta.col(0) = best_oof_eta;
    } else {
      // Multiclass valid Bohning MM bound (0.5) + safeguarded Nesterov MM acceleration (F6 + P10)
      const double alpha_b = 0.5;
      std::vector<Eigen::MatrixXd> G_f(k_folds, Eigen::MatrixXd::Zero(P, P));
      Eigen::MatrixXd G_tot = Eigen::MatrixXd::Zero(P, P);
      std::vector<FoldTrainBlocks> tr_blocks(k_folds);
      std::vector<std::vector<TrSlice>> tr_slices_f(k_folds);
      std::vector<Eigen::MatrixXd> eta_warm;
      std::vector<Eigen::MatrixXf> eta_warm_f32;
      if (use_f32_cls) eta_warm_f32.resize(k_folds);
      else eta_warm.resize(k_folds);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (k_folds >= 2 && (N >= 512 || P >= 64))
#endif
      for (int f = 0; f < k_folds; ++f) {
        tr_blocks[f] = make_tr_blocks(f);
        tr_slices_f[f] = build_tr_slices(tr_blocks[f]);
        int nf = static_cast<int>(fold_rows[f].size());
        int ntr = tr_blocks[f].ntr;

        if (use_f32_cls) {
          if (nf > 0) {
            Eigen::MatrixXf G_tmp_f32(P, P);
            if (sample_weight) {
              Eigen::MatrixXf Phi_w(nf, P);
              for (int c = 0; c < P; ++c) {
                const float* src_c = Phi_f32[f].col(c).data();
                float* dst_c = Phi_w.col(c).data();
                for (int r = 0; r < nf; ++r) dst_c[r] = src_c[r] * static_cast<float>(std::sqrt(w_fold[f][r]));
              }
              math::syrk_f32_lower(true, P, nf, Phi_w.data(), nf, G_tmp_f32.data(), P, 1.0f, 0.0f);
            } else {
              math::syrk_f32_lower(true, P, nf, Phi_f32[f].data(), nf, G_tmp_f32.data(), P, 1.0f, 0.0f);
            }
            G_f[f] = G_tmp_f32.cast<double>();
            math::mirror_lower_to_upper(P, G_f[f].data(), P);
          }
          eta_warm_f32[f].resize(ntr, out_dim);
          for (int c = 0; c < out_dim; ++c) eta_warm_f32[f].col(c).setConstant(static_cast<float>(base_logits[c]));
        } else {
          if (nf > 0) {
            if (sample_weight) {
              Eigen::MatrixXd Phi_w(nf, P);
              for (int c = 0; c < P; ++c) {
                const double* src_c = Phi_f[f].col(c).data();
                double* dst_c = Phi_w.col(c).data();
                for (int r = 0; r < nf; ++r) dst_c[r] = src_c[r] * std::sqrt(w_fold[f][r]);
              }
              math::syrk_f64_lower(true, P, nf, Phi_w.data(), nf, G_f[f].data(), P, 1.0, 0.0);
            } else {
              math::syrk_f64_lower(true, P, nf, Phi_f[f].data(), nf, G_f[f].data(), P, 1.0, 0.0);
            }
            math::mirror_lower_to_upper(P, G_f[f].data(), P);
          }
          eta_warm[f].resize(ntr, out_dim);
          for (int c = 0; c < out_dim; ++c) eta_warm[f].col(c).setConstant(base_logits[c]);
        }
      }
      for (int f = 0; f < k_folds; ++f) G_tot += G_f[f];

      double best_oof_ll = math::compute_task_loss_from_eta(TaskType::Multiclass, N, out_dim, eta_prior.data(), y_work.data(), sample_weight);
      Eigen::MatrixXd best_W_bar = W_prior;
      Eigen::MatrixXd best_oof_eta = eta_prior;

      std::vector<Eigen::MatrixXd> W_warm(k_folds, W_prior);
      const bool use_mc_tasks = (use_f32_cls && N >= 20000);
      const float alpha_bf = static_cast<float>(alpha_b);
      int stale_lam = 0;
      Eigen::MatrixXd cand_mc(N, out_dim);

      for (int li = n_lam - 1; li >= 0; --li) {
        const int max_mc_it = use_f32_cls ? 10 : 12;
        Eigen::MatrixXd oof_eta = Eigen::MatrixXd::Zero(N, out_dim);
        std::vector<Eigen::MatrixXd> W_folds(k_folds);
        std::vector<uint8_t> fold_ok(k_folds, 1);

        auto solve_mc_fold = [&](int f) {
          const FoldTrainBlocks& tb = tr_blocks[f];
          const auto& slices = tr_slices_f[f];
          const int n_sl = static_cast<int>(slices.size());
          int ntr = tb.ntr;
          int nf = static_cast<int>(fold_rows[f].size());
          double w_tr = sample_weight ? std::max(1.0, tot_w_all - fold_w_sum[f]) : static_cast<double>(std::max(1, ntr));
          double lam = lam_rel_grid[li] * w_tr * alpha_b;
          Eigen::MatrixXd A = alpha_b * (G_tot - G_f[f]);
          for (int c = 0; c < P - 1; ++c) A(c, c) += lam * col_penalty_mult(c);
          A(P - 1, P - 1) += 1e-8;
          Eigen::LDLT<Eigen::MatrixXd> ldlt(A);
          if (ldlt.info() != Eigen::Success) { fold_ok[f] = 0; return; }

          Eigen::MatrixXd W = W_warm[f];
          Eigen::MatrixXd W_nest = W;
          double t_nest = 1.0;

          if (use_f32_cls) {
            Eigen::MatrixXf eta_f32 = eta_warm_f32[f];
            Eigen::MatrixXf eta_nest = eta_f32;
            Eigen::MatrixXf eta_new(ntr, out_dim);
            Eigen::MatrixXf Z_f32(ntr, out_dim), RHS_f32(P, out_dim);
            std::vector<Eigen::MatrixXf> sl_rhs(std::max(1, n_sl), Eigen::MatrixXf::Zero(P, out_dim));

            for (int it = 0; it < max_mc_it && ntr > 0; ++it) {
              auto softmax_rhs_slice = [&](int si) {
                const TrSlice& sl = slices[si];
                const double* yg = y_fold[sl.g_id].data() + sl.g_off;
                const double* wg = sample_weight ? (w_fold[sl.g_id].data() + sl.g_off) : nullptr;
                constexpr int kVec = 512;
                float max_e[kVec], se_b[kVec], arg_b[kVec];
                int cls_b[kVec];
                std::vector<float> P_ch(static_cast<size_t>(kVec) * out_dim);
                for (int r0 = 0; r0 < sl.len; r0 += kVec) {
                  const int cn = std::min(kVec, sl.len - r0);
                  const int rr0 = sl.tr_off + r0;
                  const float* e0 = eta_nest.col(0).data() + rr0;
                  for (int k = 0; k < cn; ++k) {
                    max_e[k] = e0[k];
                    cls_b[k] = std::clamp(static_cast<int>(std::llround(yg[r0 + k])), 0, out_dim - 1);
                  }
                  for (int c = 1; c < out_dim; ++c) {
                    const float* ec = eta_nest.col(c).data() + rr0;
                    for (int k = 0; k < cn; ++k) if (ec[k] > max_e[k]) max_e[k] = ec[k];
                  }
                  for (int k = 0; k < cn; ++k) se_b[k] = 0.0f;
                  for (int c = 0; c < out_dim; ++c) {
                    const float* ec = eta_nest.col(c).data() + rr0;
                    float* pc = P_ch.data() + static_cast<size_t>(c) * kVec;
                    for (int k = 0; k < cn; ++k) arg_b[k] = std::clamp(ec[k] - max_e[k], -60.0f, 0.0f);
                    math::vexp_f32(cn, arg_b, pc);
                    for (int k = 0; k < cn; ++k) se_b[k] += pc[k];
                  }
                  const float inv_C = 1.0f / static_cast<float>(out_dim);
                  for (int k = 0; k < cn; ++k) se_b[k] = (se_b[k] > 0.0f) ? (1.0f / se_b[k]) : inv_C;
                  for (int c = 0; c < out_dim; ++c) {
                    const float* ec = eta_nest.col(c).data() + rr0;
                    const float* pc = P_ch.data() + static_cast<size_t>(c) * kVec;
                    float* zc = Z_f32.col(c).data() + rr0;
                    if (!wg) {
                      for (int k = 0; k < cn; ++k) {
                        float g_val = pc[k] * se_b[k] - ((c == cls_b[k]) ? 1.0f : 0.0f);
                        zc[k] = alpha_bf * ec[k] - g_val;
                      }
                    } else {
                      for (int k = 0; k < cn; ++k) {
                        float g_val = pc[k] * se_b[k] - ((c == cls_b[k]) ? 1.0f : 0.0f);
                        zc[k] = static_cast<float>(wg[r0 + k]) * (alpha_bf * ec[k] - g_val);
                      }
                    }
                  }
                }
                const int ng_tot = static_cast<int>(Phi_f32[sl.g_id].rows());
                math::gemm_f32_raw(true, false, P, out_dim, sl.len,
                                   Phi_f32[sl.g_id].data() + sl.g_off, ng_tot,
                                   Z_f32.data() + sl.tr_off, ntr,
                                   sl_rhs[si].data(), P, 1.0f, 0.0f);
              };

              if (use_mc_tasks && n_sl >= 2) {
                for (int si = 0; si < n_sl; ++si) {
#ifdef _OPENMP
#pragma omp task firstprivate(si) shared(softmax_rhs_slice)
#endif
                  {
                    softmax_rhs_slice(si);
                  }
                }
#ifdef _OPENMP
#pragma omp taskwait
#endif
              } else {
                for (int si = 0; si < n_sl; ++si) softmax_rhs_slice(si);
              }
              RHS_f32.setZero();
              for (int si = 0; si < n_sl; ++si) RHS_f32 += sl_rhs[si];

              Eigen::MatrixXd W_new = ldlt.solve(RHS_f32.cast<double>());
              if (!W_new.allFinite()) { fold_ok[f] = 0; break; }
              Eigen::MatrixXf W_new_f32 = W_new.cast<float>();
              if (!W_new_f32.allFinite()) { fold_ok[f] = 0; break; }

              // Compute Nesterov restart/momentum before forward GEMM so eta_nest update fuses into slice loop
              Eigen::MatrixXd W_prev = W;
              double diff = (W_new - W_prev).norm();
              bool restart = ((W_nest - W_new).cwiseProduct(W_new - W_prev).sum() > 0.0);
              double t_next = restart ? 1.0 : (0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t_nest * t_nest)));
              double mom = restart ? 0.0 : ((t_nest - 1.0) / t_next);
              const float mf = static_cast<float>(mom);
              const bool done_it = (diff < 1e-4 * std::max(1.0, W_new.norm())) || (it + 1 >= max_mc_it);

              auto fwd_nest_slice = [&](int si) {
                const TrSlice& sl = slices[si];
                const int ng_tot = static_cast<int>(Phi_f32[sl.g_id].rows());
                math::gemm_f32_raw(false, false, sl.len, out_dim, P,
                                   Phi_f32[sl.g_id].data() + sl.g_off, ng_tot,
                                   W_new_f32.data(), P,
                                   eta_new.data() + sl.tr_off, ntr, 1.0f, 0.0f);
                if (!done_it) {
                  if (mom > 0.0) {
                    const float c_new = 1.0f + mf;
                    for (int c = 0; c < out_dim; ++c) {
                      const float* en = eta_new.col(c).data() + sl.tr_off;
                      const float* ep = eta_f32.col(c).data() + sl.tr_off;
                      float* eo = eta_nest.col(c).data() + sl.tr_off;
                      for (int r = 0; r < sl.len; ++r) eo[r] = c_new * en[r] - mf * ep[r];
                    }
                  } else {
                    for (int c = 0; c < out_dim; ++c) {
                      std::memcpy(eta_nest.col(c).data() + sl.tr_off,
                                  eta_new.col(c).data() + sl.tr_off,
                                  static_cast<size_t>(sl.len) * sizeof(float));
                    }
                  }
                }
              };

              if (use_mc_tasks && n_sl >= 2) {
                for (int si = 0; si < n_sl; ++si) {
#ifdef _OPENMP
#pragma omp task firstprivate(si) shared(fwd_nest_slice)
#endif
                  {
                    fwd_nest_slice(si);
                  }
                }
#ifdef _OPENMP
#pragma omp taskwait
#endif
              } else {
                for (int si = 0; si < n_sl; ++si) fwd_nest_slice(si);
              }

              W = W_new;
              eta_f32.swap(eta_new);
              if (mom > 0.0) {
                W_nest.noalias() = W + mom * (W - W_prev);
                t_nest = t_next;
              } else {
                W_nest = W;
                t_nest = 1.0;
              }
              if (diff < 1e-4 * std::max(1.0, W.norm())) break;
            }
            if (!fold_ok[f]) return;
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
            Eigen::MatrixXd eta_nest = eta;
            Eigen::MatrixXd eta_new(ntr, out_dim);
            Eigen::MatrixXd Z(ntr, out_dim), RHS(P, out_dim);
            constexpr int kVec = 512;
            double max_e[kVec], se_b[kVec], arg_b[kVec];
            int cls_b[kVec];
            std::vector<double> P_ch(static_cast<size_t>(kVec) * out_dim);

            for (int it = 0; it < max_mc_it && ntr > 0; ++it) {
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                const double* yg = y_fold[g_id].data();
                const double* wg = sample_weight ? w_fold[g_id].data() : nullptr;
                for (int r0 = 0; r0 < ng; r0 += kVec) {
                  const int cn = std::min(kVec, ng - r0);
                  const int rr0 = off + r0;
                  const double* e0 = eta_nest.col(0).data() + rr0;
                  for (int k = 0; k < cn; ++k) {
                    max_e[k] = e0[k];
                    cls_b[k] = std::clamp(static_cast<int>(std::llround(yg[r0 + k])), 0, out_dim - 1);
                  }
                  for (int c = 1; c < out_dim; ++c) {
                    const double* ec = eta_nest.col(c).data() + rr0;
                    for (int k = 0; k < cn; ++k) if (ec[k] > max_e[k]) max_e[k] = ec[k];
                  }
                  for (int k = 0; k < cn; ++k) se_b[k] = 0.0;
                  for (int c = 0; c < out_dim; ++c) {
                    const double* ec = eta_nest.col(c).data() + rr0;
                    double* pc = P_ch.data() + static_cast<size_t>(c) * kVec;
                    for (int k = 0; k < cn; ++k) arg_b[k] = std::clamp(ec[k] - max_e[k], -60.0, 0.0);
                    math::vexp_f64(cn, arg_b, pc);
                    for (int k = 0; k < cn; ++k) se_b[k] += pc[k];
                  }
                  const double inv_C = 1.0 / static_cast<double>(out_dim);
                  for (int k = 0; k < cn; ++k) se_b[k] = (se_b[k] > 0.0) ? (1.0 / se_b[k]) : inv_C;
                  for (int c = 0; c < out_dim; ++c) {
                    const double* ec = eta_nest.col(c).data() + rr0;
                    const double* pc = P_ch.data() + static_cast<size_t>(c) * kVec;
                    double* zc = Z.col(c).data() + rr0;
                    for (int k = 0; k < cn; ++k) {
                      double wi = wg ? wg[r0 + k] : 1.0;
                      double g_val = pc[k] * se_b[k] - ((c == cls_b[k]) ? 1.0 : 0.0);
                      zc[k] = wi * (alpha_b * ec[k] - g_val);
                    }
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
              for (int b = 0; b < tb.nb; ++b) {
                int g_id = tb.blk_g[b];
                int off = tb.blk_off[b];
                int ng = tb.blk_off[b + 1] - off;
                if (ng > 0) {
                  math::gemm_f64_raw(false, false, ng, out_dim, P, Phi_f[g_id].data(), ng,
                                     W_new.data(), P, eta_new.data() + off, ntr, 1.0, 0.0);
                }
              }
              Eigen::MatrixXd W_prev = W;
              double diff = (W_new - W_prev).norm();
              bool restart = ((W_nest - W_new).cwiseProduct(W_new - W_prev).sum() > 0.0);
              double t_next = restart ? 1.0 : (0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t_nest * t_nest)));
              double mom = restart ? 0.0 : ((t_nest - 1.0) / t_next);
              W = W_new;
              eta.swap(eta_new); // eta_new holds old eta
              if (mom > 0.0) {
                W_nest.noalias() = W + mom * (W - W_prev);
                eta_nest.noalias() = eta + mom * (eta - eta_new);
                t_nest = t_next;
              } else {
                W_nest = W;
                eta_nest = eta;
                t_nest = 1.0;
              }
              if (diff < 1e-4 * std::max(1.0, W.norm())) break;
            }
            if (!fold_ok[f]) return;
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
        };

        if (use_mc_tasks) {
#ifdef _OPENMP
#pragma omp parallel
          {
#pragma omp single
            {
              for (int f = 0; f < k_folds; ++f) {
#pragma omp task firstprivate(f) shared(solve_mc_fold)
                {
                  solve_mc_fold(f);
                }
              }
#pragma omp taskwait
            }
          }
#else
          for (int f = 0; f < k_folds; ++f) solve_mc_fold(f);
#endif
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if ((N >= 2000 || P >= 64) && k_folds >= 2)
#endif
          for (int f = 0; f < k_folds; ++f) solve_mc_fold(f);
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
          cand_mc.noalias() = eta_prior + alpha * eta_diff;
          double ll = math::compute_task_loss_from_eta(TaskType::Multiclass, N, out_dim, cand_mc.data(), y_work.data(), sample_weight);
          if (std::isfinite(ll)) {
            iter_best_ll = std::min(iter_best_ll, ll);
            if (ll < best_oof_ll - 1e-7) {
              best_oof_ll = ll;
              best_W_bar = W_prior + alpha * W_diff;
              best_oof_eta = cand_mc;
              selected_lam_rel = lam_rel_grid[li];
              selected_lambda = lam_rel_grid[li] * tot_w_all * alpha_b;
              improved_lam = true;
            }
          }
        }

        if (use_ts_refinement) {
          double beta_opt = 1.0;
          math::compute_ts_refinement(TaskType::Multiclass, N, out_dim, oof_eta.data(), y_work.data(), 1.0, &beta_opt, nullptr, nullptr, nullptr, sample_weight);
          double beta_use = std::clamp(beta_opt, 0.1, 4.0);
          Eigen::MatrixXd cand_ts = oof_eta;
          for (int c = 0; c < out_dim; ++c) {
            cand_ts.col(c).array() = base_logits[c] + beta_use * (oof_eta.col(c).array() - base_logits[c]);
          }
          double ll_ts = math::compute_task_loss_from_eta(TaskType::Multiclass, N, out_dim, cand_ts.data(), y_work.data(), sample_weight);
          if (std::isfinite(ll_ts)) {
            iter_best_ll = std::min(iter_best_ll, ll_ts);
            if (ll_ts < best_oof_ll - 1e-7) {
              best_oof_ll = ll_ts;
              best_W_bar = beta_use * W_bar;
              for (int c = 0; c < out_dim; ++c) {
                best_W_bar(P - 1, c) = base_logits[c] + beta_use * (W_bar(P - 1, c) - base_logits[c]);
              }
              best_oof_eta = cand_ts;
              selected_lam_rel = lam_rel_grid[li];
              selected_lambda = lam_rel_grid[li] * tot_w_all * alpha_b;
              improved_lam = true;
            }
          }
        }

        if (improved_lam) {
          stale_lam = 0;
        } else {
          stale_lam++;
          int max_stale_lam = 2;
          if (li <= 4 && stale_lam >= max_stale_lam && iter_best_ll > best_oof_ll + std::max(1e-12, 2e-4 * std::abs(best_oof_ll))) break;
        }
      }

      W_anchor = best_W_bar;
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
      if (feature_grid && j < static_cast<int>(feature_grid->cols.size()) &&
          feature_grid->cols[j].is_categorical && feature_grid->cols[j].n_unique >= 3) {
        continue;
      }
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

    const int K_dim = 1 + M;
    Eigen::VectorXd m_raw(K_dim);
    for (int c = 0; c < K_dim; ++c) m_raw(c) = raw.col(c).mean();
    Eigen::MatrixXd centered(N, K_dim);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (K_dim >= 4 && N >= 1024)
#endif
    for (int c = 0; c < K_dim; ++c) {
      const double mu = m_raw(c);
      const double* src = raw.col(c).data();
      double* dst = centered.col(c).data();
      for (int i = 0; i < N; ++i) dst[i] = src[i] - mu;
    }

    // Small-K (<=13x13) Gram matrix S_raw via chunked deterministic syrk_f64_lower (P10)
    Eigen::MatrixXd S_raw = Eigen::MatrixXd::Zero(K_dim, K_dim);
    constexpr int kTile = 16384;
    if (N > 0) {
      int n_tiles = (N + kTile - 1) / kTile;
      std::vector<Eigen::MatrixXd> S_tiles(n_tiles, Eigen::MatrixXd::Zero(K_dim, K_dim));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (n_tiles >= 2 && N >= 16384)
#endif
      for (int ti = 0; ti < n_tiles; ++ti) {
        int st = ti * kTile;
        int len = std::min(kTile, N - st);
        math::syrk_f64_lower(true, K_dim, len, centered.data() + st, N, S_tiles[ti].data(), K_dim, 1.0, 0.0);
      }
      for (int ti = 0; ti < n_tiles; ++ti) S_raw += S_tiles[ti];
      math::mirror_lower_to_upper(K_dim, S_raw.data(), K_dim);
    }

    Eigen::VectorXd orig_sq(M);
    for (int u = 0; u < M; ++u) orig_sq(u) = std::max(1e-12, S_raw(1 + u, 1 + u));

    // Track deflated remainder space rem = centered * U_rem strictly in K_dim x M Gram coordinates
    Eigen::MatrixXd U_rem = Eigen::MatrixXd::Zero(K_dim, M);
    for (int u = 0; u < M; ++u) U_rem(1 + u, u) = 1.0;

    P_psi_gs = Eigen::MatrixXd::Zero(K_dim, q);
    std::vector<double> coord_eff_score(q, 0.0);

    auto deflate_rem_vec = [&](const Eigen::VectorXd& v) {
      Eigen::VectorXd Sv = S_raw * v;
      double vn2 = v.dot(Sv);
      if (vn2 <= 1e-12) return;
      double inv_vn2 = 1.0 / vn2;
      for (int u = 0; u < M; ++u) {
        double proj = U_rem.col(u).dot(Sv) * inv_vn2;
        U_rem.col(u).noalias() -= proj * v;
      }
    };

    if (use_anchor_in_latent) {
      P_psi_gs(0, 0) = 1.0;
      double max_sc = (!latent_source_cols.empty()) ? feat_scores[latent_source_cols[0]] : 0.0;
      coord_eff_score[0] = std::max(max_sc, 10.0 / std::max(1, N));
      deflate_rem_vec(P_psi_gs.col(0));
    }

    int k_start = use_anchor_in_latent ? 1 : 0;
    if (M >= 12 && y_work && static_cast<int>(y_work->size()) == N && k_start < q) {
      Eigen::VectorXd res_y(N);
      if (task == TaskType::Regression) {
        double inv_ys = (y_std > 1e-8) ? (1.0 / y_std) : 1.0;
        for (int i = 0; i < N; ++i) res_y(i) = (*y_work)[i] - (eta_anchor(i, 0) - y_mean) * inv_ys;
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
      double res_sq = res_y.squaredNorm();
      Eigen::VectorXd c_res = Eigen::VectorXd::Zero(K_dim);
      if (N > 0) {
        math::gemv_f64_raw(true, N, K_dim, centered.data(), N, res_y.data(), c_res.data(), 1.0, 0.0);
      }
      if (use_anchor_in_latent && S_raw(0, 0) > 1e-12) {
        double alpha_r = c_res(0) / S_raw(0, 0);
        c_res.noalias() -= alpha_r * S_raw.col(0);
        res_sq = std::max(0.0, res_sq - alpha_r * alpha_r * S_raw(0, 0));
      }

      Eigen::VectorXd w_pls(M);
      for (int u = 0; u < M; ++u) {
        w_pls(u) = U_rem.col(u).dot(c_res) / (orig_sq(u) + 1e-8 * N);
      }
      double wn = w_pls.norm();
      if (wn > 1e-12) {
        w_pls /= wn;
        P_psi_gs.block(1, k_start, M, 1) = w_pls;
        if (use_anchor_in_latent && S_raw(0, 0) > 1e-10) {
          double proj = S_raw.col(0).dot(P_psi_gs.col(k_start)) / S_raw(0, 0);
          P_psi_gs.col(k_start) -= proj * P_psi_gs.col(0);
        }
        Eigen::VectorXd pk = P_psi_gs.col(k_start);
        double col_sq = pk.dot(S_raw * pk);
        double dot_yr = pk.dot(c_res);
        double r2_pls = (col_sq > 1e-12 && res_sq > 1e-12) ? ((dot_yr * dot_yr) / (col_sq * res_sq)) : 0.0;
        double min_r2_pls = std::max(0.02, 24.0 / static_cast<double>(std::max(1, N)));
        if (col_sq > 1e-8 * N && r2_pls > min_r2_pls) {
          coord_eff_score[k_start] = std::max(r2_pls, 10.0 / std::max(1, N));
          deflate_rem_vec(pk);
          k_start++;
        } else {
          P_psi_gs.col(k_start).setZero();
        }
      }
    }

    for (int k = k_start; k < q; ++k) {
      Eigen::MatrixXd SU = S_raw * U_rem;
      Eigen::VectorXd rem_sq(M);
      for (int u = 0; u < M; ++u) rem_sq(u) = std::max(0.0, U_rem.col(u).dot(SU.col(u)));

      std::vector<double> eff_s(M, 0.0);
      int u_best = -1;
      double best_s = -1.0;
      for (int u = 0; u < M; ++u) {
        double var_ratio = std::clamp(rem_sq(u) / orig_sq(u), 0.0, 1.0);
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
          double vr = std::clamp(rem_sq(u) / orig_sq(u), 0.0, 1.0);
          if (vr > best_vr) {
            best_vr = vr;
            u_best = u;
          }
        }
        best_s = 0.0;
      } else {
        coord_eff_score[k] = best_s;
      }
      if (u_best < 0 || rem_sq(u_best) <= 1e-10) break;

      Eigen::VectorXd w_comb = Eigen::VectorXd::Zero(M);
      w_comb(u_best) = 1.0;
      if (best_s > 0.0) {
        double best_nrm = std::sqrt(std::max(1e-12, rem_sq(u_best)));
        for (int u = 0; u < M; ++u) {
          if (u == u_best || eff_s[u] < 0.75 * best_s) continue;
          double u_nrm = std::sqrt(std::max(1e-12, rem_sq(u)));
          double r_u = U_rem.col(u).dot(SU.col(u_best)) / (u_nrm * best_nrm);
          if (std::abs(r_u) >= 0.50) {
            double rel = eff_s[u] / best_s;
            w_comb(u) = (rel * rel) * r_u;
          }
        }
      }
      double wn = w_comb.norm();
      if (wn > 1e-12) w_comb /= wn;
      P_psi_gs.block(1, k, M, 1) = w_comb;

      double pre_sq = P_psi_gs.col(k).dot(S_raw * P_psi_gs.col(k));
      for (int prev = 0; prev < k; ++prev) {
        Eigen::VectorXd S_prev = S_raw * P_psi_gs.col(prev);
        double denom = P_psi_gs.col(prev).dot(S_prev);
        if (denom > 1e-10) {
          double proj = P_psi_gs.col(k).dot(S_prev) / denom;
          P_psi_gs.col(k) -= proj * P_psi_gs.col(prev);
        }
      }
      double post_sq = P_psi_gs.col(k).dot(S_raw * P_psi_gs.col(k));
      if (pre_sq <= 1e-12 || post_sq < 1e-4 * pre_sq) {
        Eigen::VectorXd raw_v = Eigen::VectorXd::Zero(K_dim);
        raw_v.tail(M) = w_comb;
        P_psi_gs.col(k).setZero();
        coord_eff_score[k] = 0.0;
        deflate_rem_vec(raw_v);
        continue;
      }
      deflate_rem_vec(P_psi_gs.col(k));
    }

    Eigen::MatrixXd psi(N, q);
    if (N > 0) {
      math::gemm_f64_raw(false, false, N, q, K_dim, raw.data(), N, P_psi_gs.data(), K_dim, psi.data(), N, 1.0, 0.0);
    }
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
    train_psi = psi;
    for (int m = 0; m < q; ++m) {
      double mu = psi_mean(m);
      double inv_s = psi_inv_std(m);
      double* pcol = train_psi.col(m).data();
      for (int i = 0; i < N; ++i) {
        pcol[i] = math::soft_clip((pcol[i] - mu) * inv_s, 6.0);
      }
    }
  }
};

} // namespace tabweave

#endif // TABWEAVE_SPECTRAL_ANCHOR_HPP

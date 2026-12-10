#ifndef TABWEAVE_MODEL_HPP
#define TABWEAVE_MODEL_HPP

#include "math_primitives.hpp"
#include "modulated_trunk.hpp"
#include "quantized_grid.hpp"
#include "regime_trees.hpp"
#include "spectral_anchor.hpp"
#include "uncertainty_head.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace tabweave {

struct ModelConfig {
  TaskType task = TaskType::Regression;
  AblationStage stage = AblationStage::Stage5_FullBlend;
  int num_classes = 1;
  int n_threads = 4;
  int seed = 42;
  int verbose = 0;
  bool use_ts_refinement = true;
  math::LogFn log_fn = nullptr;

  // Optional tunable hyperparameter overrides (< 0 preserves scale-adaptive defaults)
  int max_depth = -1;
  int max_leaves = -1;
  int n_rounds = -1;
  double tree_lr = -1.0;
  double lambda_level = -1.0;
  double subsample = -1.0;
  double colsample = -1.0;
  int hidden_dim = -1;
  double trunk_lr = -1.0;
  double weight_decay = -1.0;
  int min_child_cnt = -1;
  int enable_regime_gain = -1;
  double regime_alpha = -1.0;

  // Wave 6A/6B multi-pillar HPO & categorical overrides
  double lambda_l1 = -1.0;
  double min_split_t2 = -1.0;
  double colsample_bynode = -1.0;
  double nystrom_bw_mult = -1.0;
  int direct_hidden_dim = -1;
  int k_pathways = -1;
  double nn_wd_mult = -1.0;
  double nn_dropout_mult = -1.0;
  int obv_depth = -1;
  int obv_rounds = -1;
  std::vector<int> cat_cols;

  // Wave 6C runtime, preset & calibrated MBO surrogate options
  int preset = 0;            // 0 = balanced (default), 1 = fast, 2 = best
  int k_folds = -1;          // <= 0 keeps preset/scale-adaptive default; > 0 clamped to [2, 10]
  double time_limit_sec = 0.0; // <= 0 = unlimited
  bool surrogate_mode = false;
};

class TabWeaveModel {
public:
  ModelConfig cfg;
  int n_features = 0;
  int out_dim = 1;

  DualFeatureGrid grid_spec;
  SpectralAnchor anchor;
  RegimeForest wave1_obv;
  RegimeForest wave1_leaf;
  ModulatedTrunk trunk;
  ModulatedTrunk direct_trunk;
  DualFeatureGrid refine_grid_spec;
  DualFeatureGrid refine_lat_spec;
  std::vector<int> refine_raw_cols;
  int refine_n_cols = 0;
  int refine_lat_cols = 0;
  bool refine_uses_psi_nn = false;
  int refine_psi_nn_src = 0;
  bool refine_uses_sigma_res = false;
  bool refine_uses_sigma_dir = false;
  RegimeForest wave2_latent;
  CalibratedUncertaintyHead uncertainty_head;
  bool stopped_early_by_time_limit = false;

  // Cross-fitted Step-2 temperature alignment & Step-3 DirectTabM blend
  double s2_align_scale = 1.0;
  double s3_dir_blend = 0.0;

  // Final blend weights: [intercept, w_base, w_trees, w_res_nn, w_dir_nn, w_obv, w_refine_trees] + uncertainty gate
  double cons_bias = 0.0;
  double cons_w[6] = {1.0, 1.0, 1.0, 0.0, 0.0, 1.0};
  double cons_w_gate = 0.0;
  int cons_gate_src = 2;
  double tree_std_mean = 0.0;
  double tree_std_inv_sd = 1.0;
  bool use_consolidation = false;
  double temp_scale = 1.0;
  bool use_beta_cal = false;
  double cal_beta_a = 1.0;
  double cal_beta_b = 1.0;
  std::vector<double> cal_bias;
  bool is_fitted = false;

  // Diagnostics recorded during fit
  int wave1_obv_rounds = 0;
  int wave1_leaf_rounds = 0;
  int trunk_best_epoch = 0;
  int direct_trunk_best_epoch = 0;
  int wave2_rounds = 0;

  // Calibrated in-memory out-of-fold training predictions (N x out_dim; omitted in serialized blobs)
  Eigen::MatrixXd train_oof_preds;

  std::array<double, 8> blend_weights() const {
    return {cons_w[0], cons_w[1], cons_w[2], cons_w[3],
            cons_w[4], cons_w[5], cons_w_gate, cons_bias};
  }

  inline std::vector<uint8_t> serialize() const;
  static inline TabWeaveModel deserialize(const uint8_t* data, size_t len);

  void fit(const double* X_train_col_major, const double* y_train, int n_train, int d_cols,
           const ModelConfig& model_cfg, const double* sample_weight = nullptr,
           const double* X_val_col_major = nullptr, const double* y_val = nullptr,
           int n_val = 0) {
    using Clock = std::chrono::steady_clock;
    auto t_start = Clock::now();
    auto elapsed_s = [](Clock::time_point a, Clock::time_point b) -> double {
      return std::chrono::duration<double>(b - a).count();
    };

    cfg = model_cfg;
    is_fitted = false;
    train_oof_preds.resize(0, 0);
    n_features = d_cols;
    out_dim = (cfg.task == TaskType::Multiclass) ? std::max(2, cfg.num_classes) : 1;
    if (!X_train_col_major || !y_train || n_train <= 0 || d_cols <= 0) {
      throw std::invalid_argument("Invalid training inputs to TabWeaveModel::fit");
    }
    std::vector<double> w_norm;
    const double* w_ptr = nullptr;
    if (sample_weight) {
      double sum_w = 0.0;
      for (int i = 0; i < n_train; ++i) {
        double wi = sample_weight[i];
        if (!std::isfinite(wi) || wi < 0.0) {
          throw std::invalid_argument("sample_weight must be finite and non-negative");
        }
        sum_w += wi;
      }
      if (!std::isfinite(sum_w) || sum_w <= 0.0) {
        throw std::invalid_argument("sample_weight sum must be strictly positive");
      }
      const double scale_w = static_cast<double>(n_train) / sum_w;
      w_norm.resize(n_train);
      bool all_uniform = true;
      for (int i = 0; i < n_train; ++i) {
        double wn = sample_weight[i] * scale_w;
        w_norm[i] = wn;
        if (std::abs(wn - 1.0) > 1e-12) all_uniform = false;
      }
      if (!all_uniform) w_ptr = w_norm.data();
    }
    std::vector<double> y_clean(n_train, 0.0);
    for (int i = 0; i < n_train; ++i) {
      double yv = y_train[i];
      if (!std::isfinite(yv)) {
        throw std::invalid_argument("y_train contains non-finite (NA/NaN/Inf) values");
      }
      if (cfg.task == TaskType::Binary) {
        y_clean[i] = (yv > 0.5) ? 1.0 : 0.0;
      } else if (cfg.task == TaskType::Multiclass) {
        double yr = std::round(yv);
        if (yr < -0.5 || yr > static_cast<double>(out_dim) - 0.5) {
          throw std::invalid_argument("Multiclass target out of valid [0, num_classes - 1] range");
        }
        y_clean[i] = static_cast<double>(std::clamp(static_cast<int>(yr), 0, out_dim - 1));
      } else {
        y_clean[i] = yv;
      }
    }
    const double* y_safe = y_clean.data();
    y_train = y_safe;

    use_consolidation = false;
    cons_bias = 0.0;
    cons_w[0] = 1.0; cons_w[1] = 1.0; cons_w[2] = 1.0;
    cons_w[3] = 0.0; cons_w[4] = 0.0; cons_w[5] = 1.0;
    cons_w_gate = 0.0;
    cons_gate_src = 2;
    tree_std_mean = 0.0;
    tree_std_inv_sd = 1.0;
    s2_align_scale = 1.0;
    s3_dir_blend = 0.0;
    temp_scale = 1.0;
    use_beta_cal = false;
    cal_beta_a = 1.0;
    cal_beta_b = 1.0;
    cal_bias.assign(out_dim, 0.0);
    wave1_obv_rounds = 0;
    wave1_leaf_rounds = 0;
    trunk_best_epoch = 0;
    direct_trunk_best_epoch = 0;
    wave2_rounds = 0;
    refine_raw_cols.clear();
    refine_n_cols = 0;
    refine_lat_cols = 0;
    refine_uses_psi_nn = false;
    refine_psi_nn_src = 0;
    refine_uses_sigma_res = false;
    refine_uses_sigma_dir = false;
    stopped_early_by_time_limit = false;
    uncertainty_head.reset();

    const bool has_deadline = (std::isfinite(cfg.time_limit_sec) && cfg.time_limit_sec > 0.0);
    const double final_reserve_sec = has_deadline ? std::min(0.03 * cfg.time_limit_sec, 8.0) : 0.0;
    const double eff_budget_sec = has_deadline
                                      ? std::max(1e-6, cfg.time_limit_sec - final_reserve_sec)
                                      : 0.0;
    const double refine_reserve_frac = (eff_budget_sec > 1e-6) ? std::min(0.03, 18.0 / eff_budget_sec) : 0.03;
    auto stage_deadline = [&](double frac) {
      double clamped = std::clamp(frac, 1e-6, 1.0);
      return t_start + std::chrono::duration_cast<Clock::duration>(
                           std::chrono::duration<double>(std::max(1e-6, clamped * eff_budget_sec)));
    };
    const auto deadline = stage_deadline(1.0);
    auto time_expired = [&]() -> bool { return has_deadline && (Clock::now() >= deadline); };
    const int eff_preset = std::clamp(cfg.preset, 0, 2);

    bool has_ext_val = (X_val_col_major != nullptr && y_val != nullptr && n_val >= 16);
    std::vector<double> y_val_clean;
    if (has_ext_val) {
      y_val_clean.resize(n_val, 0.0);
      for (int i = 0; i < n_val; ++i) {
        double yv = y_val[i];
        if (!std::isfinite(yv)) {
          has_ext_val = false;
          break;
        }
        if (cfg.task == TaskType::Binary) {
          y_val_clean[i] = (yv > 0.5) ? 1.0 : 0.0;
        } else if (cfg.task == TaskType::Multiclass) {
          double yr = std::round(yv);
          if (yr < -0.5 || yr > static_cast<double>(out_dim) - 0.5) {
            has_ext_val = false;
            break;
          }
          y_val_clean[i] = static_cast<double>(std::clamp(static_cast<int>(yr), 0, out_dim - 1));
        } else {
          y_val_clean[i] = yv;
        }
      }
      if (has_ext_val) y_val = y_val_clean.data();
    }

    math::OmpThreadsGuard omp_guard(cfg.n_threads);
    int active_threads = 1;
#ifdef _OPENMP
    active_threads = omp_get_max_threads();
#endif

    const bool use_ts = (cfg.use_ts_refinement && cfg.task != TaskType::Regression);
    const char* tname = math::task_name(cfg.task);
    const char* mname = math::loss_metric_name(cfg.task, use_ts);
    const char* metric_arg_name = (cfg.task == TaskType::Regression) ? "rmse" : (use_ts ? "ts_refinement" : "logloss");
    const int total_steps = (cfg.stage == AblationStage::Stage1_SmoothBase)
                                ? 1
                                : ((cfg.stage == AblationStage::Stage2_PlainTrees ||
                                    cfg.stage == AblationStage::Stage3_SlopeTrees)
                                       ? 2
                                       : ((cfg.stage == AblationStage::Stage4_ResidualMLP) ? 3 : 4));

    if (cfg.verbose >= 1) {
      if (cfg.stage == AblationStage::Stage5_FullBlend) {
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Training: %d rows, %d features | threads=%d, metric=%s\n",
                       tname, n_train, d_cols, active_threads, metric_arg_name);
      } else {
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Training: %d rows, %d features | preset=v0.%d, threads=%d, metric=%s\n",
                       tname, n_train, d_cols, static_cast<int>(cfg.stage), active_threads, metric_arg_name);
      }
    }

    // 0. Shared Quantized Feature Grid (254 quantile bins + missingness bucket 255)
    auto t_g0 = Clock::now();
    grid_spec.fit(X_train_col_major, n_train, d_cols, 254, 0,
                  cfg.cat_cols.empty() ? nullptr : &cfg.cat_cols);
    EncodedGrid train_grid = grid_spec.encode(X_train_col_major, n_train, d_cols);
    EncodedGrid val_grid;
    if (has_ext_val) {
      val_grid = grid_spec.encode(X_val_col_major, n_val, d_cols, false);
    }
    auto t_g1 = Clock::now();
    double t_grid = elapsed_s(t_g0, t_g1);

    // 1. Step 1: Smooth Baseline (SmoothBase)
    const double nys_bw = (std::isfinite(cfg.nystrom_bw_mult) && cfg.nystrom_bw_mult > 0.0)
                              ? cfg.nystrom_bw_mult
                              : 1.0;
    const bool force_kern_surr = cfg.surrogate_mode && (cfg.task == TaskType::Regression);
    anchor.fit(grid_spec, train_grid, y_train, cfg.task, out_dim, cfg.seed, use_ts, w_ptr, nys_bw, force_kern_surr);
    Eigen::MatrixXd val_base_eta;
    Eigen::MatrixXd val_psi;
    if (has_ext_val) {
      val_base_eta = anchor.predict_eta(val_grid);
      val_psi = anchor.extract_latent(val_grid, val_base_eta);
    }
    auto finalize_uncertainty_head = [&](const EncodedGrid& tgrid, const Eigen::MatrixXd& oob_eta,
                                         const Eigen::VectorXd* t_std, const Eigen::VectorXd* n_std) {
      uncertainty_head.fit(grid_spec, tgrid, anchor, y_train, oob_eta, t_std, n_std,
                           cfg.task, out_dim, cfg.surrogate_mode, nys_bw, w_ptr);
    };
    auto t_s1 = Clock::now();
    double t_anchor = elapsed_s(t_g1, t_s1);
    if (cfg.verbose >= 1) {
      double s1_m = math::compute_eval_metric(cfg.task, n_train, out_dim, anchor.train_loo_eta.data(), y_train, use_ts, w_ptr);
      math::log_line(cfg.log_fn,
                     "    [TabWeave C++ %s] Step 1/%d (SmoothBase) | basis=%d (kern=%d, pairs=%d) | OOB %s: %.4f (%.3fs)\n",
                     tname, total_steps, anchor.p_total, anchor.n_kernel_cols,
                     static_cast<int>(anchor.pairs.size()), mname, s1_m, t_anchor);
    }
    if (cfg.verbose >= 2) {
      math::log_line(cfg.log_fn,
                     "      [SmoothBase] lam_rel=%.3g (lambda=%.3g) | nystrom=%s (blocks=%d, cols=%d) | te=%d, poly=%d, hinges=%d, pairs=%d\n",
                     anchor.selected_lam_rel, anchor.selected_lambda,
                     (anchor.n_kernel_cols > 0) ? "on" : "off",
                     static_cast<int>(anchor.nystrom_blocks.size()), anchor.n_kernel_cols,
                     anchor.disc_te.n_te_cols, anchor.n_poly,
                     static_cast<int>(anchor.hinges.size()), static_cast<int>(anchor.pairs.size()));
    }
    if (cfg.stage == AblationStage::Stage1_SmoothBase || time_expired()) {
      if (cfg.stage != AblationStage::Stage1_SmoothBase) {
        stopped_early_by_time_limit = true;
        use_consolidation = true;
        if (cfg.verbose >= 1) {
          math::log_line(cfg.log_fn,
                         "    [TabWeave C++ %s] Global time limit (%.1fs) reached after Step 1 -> finalizing model\n",
                         tname, cfg.time_limit_sec);
        }
      }
      cons_w[0] = 1.0; cons_w[1] = 0.0; cons_w[2] = 0.0;
      cons_w[3] = 0.0; cons_w[4] = 0.0; cons_w[5] = 0.0;
      wave1_leaf.task = cfg.task;
      wave1_leaf.out_dim = out_dim;
      wave1_leaf.q_dim = std::max(1, anchor.latent_dim);
      wave1_leaf.y_mean = anchor.y_mean;
      wave1_leaf.y_std = anchor.y_std;
      trunk.active_model = false;
      direct_trunk.active_model = false;
      finalize_uncertainty_head(train_grid, anchor.train_loo_eta, nullptr, nullptr);
      calibrate_temperature(n_train, y_train, anchor.train_loo_eta, tname, w_ptr);
      record_oof_preds(anchor.train_loo_eta);
      anchor.clear_train_cache();
      is_fitted = true;
      if (cfg.verbose >= 1) {
        math::log_line(cfg.log_fn,
                       "    [TabWeave Profile (threads=%d)] Total: %.3fs | Grid: %.3fs | SmoothBase: %.3fs\n",
                       active_threads, elapsed_s(t_start, Clock::now()), t_grid, t_anchor);
      }
      return;
    }

    // Online Step-1 Surface SNR & chisel cleanliness (hoisted eta_prior)
    Eigen::MatrixXd eta_prior = build_prior_eta_mat(n_train);
    const double y_var_s1 = anchor.y_std * anchor.y_std;
    const double null_raw_loss = (cfg.task == TaskType::Regression)
                                     ? (0.5 * std::max(1e-12, y_var_s1))
                                     : math::compute_task_loss_from_eta(cfg.task, n_train, out_dim, eta_prior.data(), y_train, w_ptr);
    const double s1_raw_loss = math::compute_task_loss_from_eta(cfg.task, n_train, out_dim, anchor.train_loo_eta.data(), y_train, w_ptr);
    const double dof_trust_s1 = static_cast<double>(n_train) /
                                (static_cast<double>(n_train) + 1.5 * static_cast<double>(std::min(n_train, std::max(1, anchor.p_total))));
    const double eta_s1 = (std::isfinite(s1_raw_loss) && null_raw_loss > 1e-12)
                              ? (dof_trust_s1 * std::clamp(1.0 - s1_raw_loss / null_raw_loss, 0.0, 1.0))
                              : 0.0;
    double s_clean = (cfg.task == TaskType::Regression)
                         ? std::clamp((eta_s1 - 0.38) / 0.42, 0.0, 1.0)
                         : std::clamp((eta_s1 - 0.25) / 0.30, 0.0, 1.0);
    if (n_train >= 60000) s_clean = std::max(s_clean, 0.50);
    else if (n_train >= 20000) s_clean = std::max(s_clean, 0.25);
    auto lerp_d = [](double a, double b, double t) -> double { return a + (b - a) * t; };

    // Configure scale-adaptive & SNR-adaptive tree and MLP budgets (F9 + Master Weaver v2)
    RegimeTreeConfig leaf_cfg;
    leaf_cfg.verbose = cfg.verbose;
    leaf_cfg.log_fn = cfg.log_fn;
    leaf_cfg.log_label = "SlopeTrees";
    leaf_cfg.use_ts_refinement = use_ts;
    leaf_cfg.lambda_l1 = (std::isfinite(cfg.lambda_l1) && cfg.lambda_l1 >= 0.0)
                             ? std::clamp(cfg.lambda_l1, 0.0, 20.0)
                             : ((d_cols >= 24) ? 0.20 : 0.0);
    const bool is_reg_task = (cfg.task == TaskType::Regression);
    if (n_train >= 250000) {
      leaf_cfg.k_oob_folds = 3;
      leaf_cfg.n_rounds = 3500;
      leaf_cfg.max_depth = 9;
      leaf_cfg.max_leaves = 96;
      leaf_cfg.learning_rate = 0.075;
      leaf_cfg.slope_lr = 0.055;
      leaf_cfg.patience = 32;
      leaf_cfg.subsample = 0.78;
      leaf_cfg.lambda_level = 1.0;
    } else if (n_train >= 100000) {
      leaf_cfg.k_oob_folds = 3;
      leaf_cfg.n_rounds = 3500;
      leaf_cfg.max_depth = 8;
      leaf_cfg.max_leaves = 80;
      leaf_cfg.learning_rate = 0.055;
      leaf_cfg.slope_lr = 0.042;
      leaf_cfg.patience = 32;
      leaf_cfg.subsample = 0.82;
      leaf_cfg.lambda_level = 1.0;
    } else if (n_train >= 60000) {
      leaf_cfg.k_oob_folds = 4;
      leaf_cfg.n_rounds = 3500;
      leaf_cfg.max_depth = 8;
      leaf_cfg.max_leaves = 80;
      leaf_cfg.learning_rate = 0.055;
      leaf_cfg.slope_lr = 0.042;
      leaf_cfg.patience = 30;
      leaf_cfg.subsample = 0.85;
      leaf_cfg.lambda_level = 1.0;
    } else if (n_train >= 12000) {
      leaf_cfg.k_oob_folds = 5;
      leaf_cfg.n_rounds = 3500;
      leaf_cfg.max_depth = 8;
      leaf_cfg.max_leaves = static_cast<int>(std::lround(lerp_d(64.0, 80.0, s_clean)));
      leaf_cfg.learning_rate = 0.055;
      leaf_cfg.slope_lr = 0.042;
      leaf_cfg.patience = 30;
      leaf_cfg.subsample = 0.85;
      leaf_cfg.lambda_level = lerp_d(is_reg_task ? 1.5 : 2.0, is_reg_task ? 0.85 : 1.2, s_clean);
    } else if (n_train >= 4000) {
      leaf_cfg.k_oob_folds = 5;
      leaf_cfg.n_rounds = 3000;
      leaf_cfg.max_depth = (s_clean >= 0.5) ? (is_reg_task ? 8 : 7) : (is_reg_task ? 7 : 6);
      leaf_cfg.max_leaves = static_cast<int>(std::lround(lerp_d(is_reg_task ? 40.0 : 32.0, is_reg_task ? 64.0 : 48.0, s_clean)));
      leaf_cfg.learning_rate = 0.055;
      leaf_cfg.slope_lr = 0.04;
      leaf_cfg.patience = 28;
      leaf_cfg.subsample = 0.80;
      leaf_cfg.lambda_level = lerp_d(is_reg_task ? 1.5 : 2.2, is_reg_task ? 0.85 : 1.2, s_clean);
    } else if (n_train >= 1000) {
      leaf_cfg.k_oob_folds = 5;
      leaf_cfg.n_rounds = is_reg_task ? 2000 : 1500;
      leaf_cfg.max_depth = is_reg_task ? 6 : 5;
      leaf_cfg.max_leaves = static_cast<int>(std::lround(lerp_d(is_reg_task ? 28.0 : 20.0, is_reg_task ? 36.0 : 28.0, s_clean)));
      leaf_cfg.learning_rate = 0.055;
      leaf_cfg.slope_lr = 0.04;
      leaf_cfg.patience = 24;
      leaf_cfg.subsample = 0.80;
      leaf_cfg.lambda_level = is_reg_task ? 1.2 : 2.0;
    } else {
      leaf_cfg.k_oob_folds = 5;
      leaf_cfg.n_rounds = is_reg_task ? 800 : 600;
      leaf_cfg.max_depth = (n_train < 400) ? 4 : (is_reg_task ? 6 : 5);
      leaf_cfg.max_leaves = (n_train < 400) ? 10 : (is_reg_task ? 22 : 16);
      leaf_cfg.learning_rate = 0.075;
      leaf_cfg.slope_lr = 0.055;
      leaf_cfg.patience = 20;
      leaf_cfg.subsample = 0.80;
      leaf_cfg.lambda_level = (n_train < 400) ? 2.8 : (is_reg_task ? 1.2 : 2.2);
    }
    leaf_cfg.lambda_slope = (n_train < 500) ? 14.0 : 9.0;
    leaf_cfg.min_child_hess = is_reg_task
                                  ? ((n_train < 2000) ? 1.5 : 2.5)
                                  : ((n_train < 500) ? 4.0 : 3.0);
    leaf_cfg.colsample = (d_cols > 20) ? 0.75 : 0.90;
    leaf_cfg.colsample_bynode = (std::isfinite(cfg.colsample_bynode) && cfg.colsample_bynode > 0.0)
                                    ? std::clamp(cfg.colsample_bynode, 0.15, 1.0)
                                    : ((d_cols >= 32) ? 0.80 : 1.0);
    {
      double t2_broad = is_reg_task ? 0.65 : 1.25;
      double t2_fine = (n_train >= 100000) ? (is_reg_task ? 0.12 : 0.25)
                       : ((n_train >= 12000) ? (is_reg_task ? 0.15 : 0.30)
                       : ((n_train >= 4000)  ? (is_reg_task ? 0.25 : 0.45)
                       : ((n_train >= 1000)  ? (is_reg_task ? 0.45 : 0.85) : t2_broad)));
      leaf_cfg.min_split_t2 = lerp_d(t2_broad, t2_fine, s_clean);
    }
    if (std::isfinite(cfg.min_split_t2) && cfg.min_split_t2 >= 0.0) {
      leaf_cfg.min_split_t2 = std::clamp(cfg.min_split_t2, 0.0, 10.0);
    }
    leaf_cfg.enable_cooldown = true;
    leaf_cfg.allow_dual_stream = true;
    if (eff_preset == 1) {
      leaf_cfg.k_oob_folds = std::min(leaf_cfg.k_oob_folds, 3);
      leaf_cfg.n_rounds = std::clamp(leaf_cfg.n_rounds / 4, 24, 300);
      leaf_cfg.patience = std::max(5, leaf_cfg.patience / 2);
    } else if (eff_preset == 2) {
      leaf_cfg.n_rounds = static_cast<int>(std::round(leaf_cfg.n_rounds * 1.25));
      leaf_cfg.patience += 4;
    }
    if (cfg.k_folds > 0) {
      leaf_cfg.k_oob_folds = std::clamp(cfg.k_folds, 2, 10);
    }
    if (cfg.surrogate_mode && n_train < 24) {
      leaf_cfg.k_oob_folds = std::clamp(n_train / 3, 2, 4);
      leaf_cfg.max_depth = std::min(leaf_cfg.max_depth, 3);
      leaf_cfg.max_leaves = std::min(leaf_cfg.max_leaves, 6);
      leaf_cfg.n_rounds = std::min(leaf_cfg.n_rounds, 45);
      if (cfg.min_child_cnt <= 0) leaf_cfg.min_child_cnt = 2;
    }
    if (has_deadline) {
      leaf_cfg.has_deadline = true;
      leaf_cfg.deadline = (cfg.stage >= AblationStage::Stage4_ResidualMLP) ? stage_deadline(0.48) : deadline;
    }

    const double default_tree_lr = leaf_cfg.learning_rate;
    if (cfg.max_depth > 0) leaf_cfg.max_depth = std::clamp(cfg.max_depth, 2, 12);
    if (cfg.max_leaves > 1) leaf_cfg.max_leaves = std::clamp(cfg.max_leaves, 4, 256);
    if (cfg.n_rounds > 0) leaf_cfg.n_rounds = std::clamp(cfg.n_rounds, 10, 5000);
    if (std::isfinite(cfg.tree_lr) && cfg.tree_lr > 0.0) {
      leaf_cfg.learning_rate = std::clamp(cfg.tree_lr, 1e-4, 1.0);
      leaf_cfg.slope_lr = 0.75 * leaf_cfg.learning_rate;
      if (cfg.n_rounds <= 0) {
        double lr_ratio = std::clamp(default_tree_lr / leaf_cfg.learning_rate, 0.75, 4.0);
        leaf_cfg.n_rounds = std::clamp(static_cast<int>(std::round(leaf_cfg.n_rounds * lr_ratio)), 400, 4000);
        leaf_cfg.patience = std::clamp(static_cast<int>(std::round(leaf_cfg.patience * std::sqrt(lr_ratio))), 14, 50);
      }
    }
    if (std::isfinite(cfg.lambda_level) && cfg.lambda_level > 0.0) {
      leaf_cfg.lambda_level = std::clamp(cfg.lambda_level, 1e-3, 1e4);
      leaf_cfg.lambda_slope = 3.5 * leaf_cfg.lambda_level;
    }
    if (std::isfinite(cfg.subsample) && cfg.subsample > 0.0) leaf_cfg.subsample = std::clamp(cfg.subsample, 0.3, 1.0);
    if (std::isfinite(cfg.colsample) && cfg.colsample > 0.0) leaf_cfg.colsample = std::clamp(cfg.colsample, 0.3, 1.0);
    if (cfg.min_child_cnt > 0) leaf_cfg.min_child_cnt = std::clamp(cfg.min_child_cnt, 1, 5000);
    if (std::isfinite(cfg.regime_alpha) && cfg.regime_alpha >= 0.0) {
      leaf_cfg.regime_alpha = std::clamp(cfg.regime_alpha, 0.0, 2.0);
    }

    // Preset v0.2 ablation: Plain Scalar Histogram Trees
    if (cfg.stage == AblationStage::Stage2_PlainTrees) {
      leaf_cfg.enable_regime_gain = false;
      leaf_cfg.oblivious = false;
      leaf_cfg.compute_u_oob = false;
      leaf_cfg.compute_tree_std = false;
      leaf_cfg.log_label = "PlainTrees";
      auto t_f0 = Clock::now();
      ExternalValData p_ext_val;
      if (has_ext_val) {
        p_ext_val.grid = &val_grid;
        p_ext_val.y_raw = y_val;
        p_ext_val.n = n_val;
        p_ext_val.base_eta_raw = &val_base_eta;
        p_ext_val.psi_mat = nullptr;
        p_ext_val.force_val_es = false;
      }
      ForestFitResult w1 = wave1_leaf.fit(grid_spec, train_grid, y_train, anchor.train_loo_eta,
                                          nullptr, cfg.task, out_dim, leaf_cfg, cfg.seed + 11, w_ptr,
                                          has_ext_val ? &p_ext_val : nullptr);
      wave1_leaf_rounds = w1.best_rounds;
      double t_for = elapsed_s(t_f0, Clock::now());
      if (cfg.verbose >= 1) {
        double s2_m = math::compute_eval_metric(cfg.task, n_train, out_dim, w1.train_oob_eta.data(), y_train, use_ts, w_ptr);
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Step 2/2 (PlainTrees) | rounds=%d | blend=[base=%.2f, res=%.2f, dir=%.2f] | OOB %s: %.4f (%.3fs)\n",
                       tname, w1.best_rounds, wave1_leaf.w_base, wave1_leaf.w_A, wave1_leaf.w_B,
                       mname, s2_m, t_for);
      }
      cons_w[0] = 1.0; cons_w[1] = 1.0; cons_w[2] = 0.0;
      cons_w[3] = 0.0; cons_w[4] = 0.0; cons_w[5] = 0.0;
      finalize_uncertainty_head(train_grid, w1.train_oob_eta, nullptr, nullptr);
      if (has_ext_val && w1.non_iid_shift_detected) {
        calibrate_temperature(n_val, y_val, w1.val_eta, tname, nullptr, true);
      } else {
        calibrate_temperature(n_train, y_train, w1.train_oob_eta, tname, w_ptr);
      }
      record_oof_preds(w1.train_oob_eta);
      anchor.clear_train_cache();
      is_fitted = true;
      if (cfg.verbose >= 1) {
        math::log_line(cfg.log_fn,
                       "    [TabWeave Profile (threads=%d)] Total: %.3fs | Grid: %.3fs | SmoothBase: %.3fs | Trees: %.3fs\n",
                       active_threads, elapsed_s(t_start, Clock::now()), t_grid, t_anchor, t_for);
      }
      return;
    }

    // 2. Step 2: Slope-Aware Decision Trees (SlopeTrees)
    leaf_cfg.enable_regime_gain = (cfg.enable_regime_gain < 0) ? true : (cfg.enable_regime_gain != 0);
    leaf_cfg.oblivious = false;
    leaf_cfg.compute_u_oob = (cfg.stage != AblationStage::Stage3_SlopeTrees);
    leaf_cfg.compute_tree_std = (cfg.stage != AblationStage::Stage3_SlopeTrees) || cfg.surrogate_mode;
    auto t_f0 = Clock::now();
    ExternalValData s2_ext_val;
    if (has_ext_val) {
      s2_ext_val.grid = &val_grid;
      s2_ext_val.y_raw = y_val;
      s2_ext_val.n = n_val;
      s2_ext_val.base_eta_raw = &val_base_eta;
      s2_ext_val.psi_mat = leaf_cfg.enable_regime_gain ? &val_psi : nullptr;
      s2_ext_val.force_val_es = false;
    }
    ForestFitResult w1 = wave1_leaf.fit(grid_spec, train_grid, y_train, anchor.train_loo_eta,
                                        leaf_cfg.enable_regime_gain ? &anchor.train_psi : nullptr,
                                        cfg.task, out_dim, leaf_cfg, cfg.seed + 11, w_ptr,
                                        has_ext_val ? &s2_ext_val : nullptr);
    const bool non_iid_shift = has_ext_val && w1.non_iid_shift_detected;
    wave1_leaf_rounds = w1.best_rounds;
    double t_for = elapsed_s(t_f0, Clock::now());
    if (cfg.verbose >= 1) {
      if (non_iid_shift) {
        double s3_v = math::compute_eval_metric(cfg.task, n_val, out_dim, w1.val_eta.data(), y_val, use_ts, nullptr);
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Step 2/%d (SlopeTrees [ExtVal]) | rounds=%d | blend=[base=%.2f, res=%.2f, dir=%.2f] | ExtVal %s: %.4f (%.3fs)\n",
                       tname, total_steps, w1.best_rounds, wave1_leaf.w_base, wave1_leaf.w_A, wave1_leaf.w_B,
                       mname, s3_v, t_for);
      } else {
        double s3_m = math::compute_eval_metric(cfg.task, n_train, out_dim, w1.train_oob_eta.data(), y_train, use_ts, w_ptr);
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Step 2/%d (SlopeTrees) | rounds=%d | blend=[base=%.2f, res=%.2f, dir=%.2f] | OOB %s: %.4f (%.3fs)\n",
                       tname, total_steps, w1.best_rounds, wave1_leaf.w_base, wave1_leaf.w_A, wave1_leaf.w_B,
                       mname, s3_m, t_for);
      }
    }
    if (cfg.stage == AblationStage::Stage3_SlopeTrees || time_expired() || (cfg.surrogate_mode && n_train < 24)) {
      if (cfg.stage != AblationStage::Stage3_SlopeTrees) {
        if (time_expired()) {
          stopped_early_by_time_limit = true;
          if (cfg.verbose >= 1) {
            math::log_line(cfg.log_fn,
                           "    [TabWeave C++ %s] Global time limit (%.1fs) reached after Step 2 -> finalizing model\n",
                           tname, cfg.time_limit_sec);
          }
        }
        use_consolidation = true;
      }
      cons_w[0] = 1.0; cons_w[1] = 1.0; cons_w[2] = 0.0;
      cons_w[3] = 0.0; cons_w[4] = 0.0; cons_w[5] = 0.0;
      trunk.active_model = false;
      direct_trunk.active_model = false;
      finalize_uncertainty_head(train_grid, w1.train_oob_eta,
                                (w1.train_tree_std.size() == n_train) ? &w1.train_tree_std : nullptr, nullptr);
      if (non_iid_shift) {
        calibrate_temperature(n_val, y_val, w1.val_eta, tname, nullptr, true);
      } else {
        calibrate_temperature(n_train, y_train, w1.train_oob_eta, tname, w_ptr);
      }
      record_oof_preds(w1.train_oob_eta);
      anchor.clear_train_cache();
      is_fitted = true;
      if (cfg.verbose >= 1) {
        math::log_line(cfg.log_fn,
                       "    [TabWeave Profile (threads=%d)] Total: %.3fs | Grid: %.3fs | SmoothBase: %.3fs | Trees: %.3fs\n",
                       active_threads, elapsed_s(t_start, Clock::now()), t_grid, t_anchor, t_for);
      }
      return;
    }
    if (has_deadline && Clock::now() >= leaf_cfg.deadline) {
      stopped_early_by_time_limit = true;
      if (cfg.verbose >= 1) {
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Step 2/%d reached stage time budget (%.1fs / %.1fs) -> proceeding to Step 3\n",
                       tname, total_steps, elapsed_s(t_start, Clock::now()), cfg.time_limit_sec);
      }
    }

    // Cross-fitted Step-2 temperature alignment before Step 3/4 so TS & raw classification gradients align
    Eigen::MatrixXd w1_aligned_oob;
    Eigen::MatrixXd w1_aligned_val;
    if (non_iid_shift) {
      w1_aligned_val = align_step2_oob_for_step3(n_val, y_val, w1.val_eta, use_ts, nullptr);
      w1_aligned_oob = (std::abs(s2_align_scale - 1.0) > 1e-9) ? Eigen::MatrixXd(s2_align_scale * w1.train_oob_eta) : w1.train_oob_eta;
    } else {
      w1_aligned_oob = align_step2_oob_for_step3(n_train, y_train, w1.train_oob_eta, use_ts, w_ptr);
      if (has_ext_val) {
        w1_aligned_val = (std::abs(s2_align_scale - 1.0) > 1e-9) ? Eigen::MatrixXd(s2_align_scale * w1.val_eta) : w1.val_eta;
      }
    }

    TrunkConfig t_cfg;
    t_cfg.verbose = cfg.verbose;
    t_cfg.log_fn = cfg.log_fn;
    t_cfg.use_ts_refinement = use_ts;
    t_cfg.k_pathways = 8;
    t_cfg.n_layers = 2;
    t_cfg.use_film = true;
    t_cfg.use_qnorm = false;
    t_cfg.log_label = "ResidualMLP";
    if (n_train >= 250000) {
      t_cfg.k_folds = 3;
      t_cfg.hidden_dim = 128;
      t_cfg.max_epochs = 16;
      t_cfg.batch_size = 2048;
      t_cfg.patience = 5;
      t_cfg.lr = 1.0e-2;
    } else if (n_train >= 100000) {
      t_cfg.k_folds = 3;
      t_cfg.hidden_dim = 128;
      t_cfg.max_epochs = 20;
      t_cfg.batch_size = 1024;
      t_cfg.patience = 6;
      t_cfg.lr = 9.0e-3;
    } else if (n_train >= 30000) {
      t_cfg.k_folds = 3;
      t_cfg.hidden_dim = 128;
      t_cfg.max_epochs = 26;
      t_cfg.batch_size = 512;
      t_cfg.patience = 7;
      t_cfg.lr = 1.0e-2;
    } else if (n_train >= 12000) {
      t_cfg.k_folds = 3;
      t_cfg.hidden_dim = 112;
      t_cfg.max_epochs = 28;
      t_cfg.batch_size = 256;
      t_cfg.patience = 8;
      t_cfg.lr = 1.2e-2;
    } else {
      t_cfg.k_folds = 5;
      t_cfg.hidden_dim = (n_train >= 2500) ? 64 : ((n_train >= 600) ? 48 : 32);
      t_cfg.max_epochs = 22;
      t_cfg.batch_size = (n_train >= 3000) ? 192 : ((n_train >= 800) ? 96 : 64);
      t_cfg.patience = 6;
      t_cfg.lr = (n_train < 500) ? 1.0e-2 : 1.6e-2;
    }
    t_cfg.weight_decay = -1.0; // Auto-compute scale-corrected WD inside ModulatedTrunk::fit (F4)
    if (cfg.hidden_dim > 0) t_cfg.hidden_dim = std::clamp(cfg.hidden_dim, 16, 512);
    const bool has_user_trunk_lr = (std::isfinite(cfg.trunk_lr) && cfg.trunk_lr > 0.0);
    if (has_user_trunk_lr) t_cfg.lr = std::clamp(cfg.trunk_lr, 1e-5, 0.2);
    if (std::isfinite(cfg.weight_decay) && cfg.weight_decay >= 0.0) t_cfg.weight_decay = std::clamp(cfg.weight_decay, 0.0, 1.0);

    // 3. Step 3: Cross-Fitted Dual-Stream True-TabM Neural Trunks (ResidualMLP + DirectTabM, F5 + Wave 5A)
    auto t_tr0 = Clock::now();
    const double s2_oob_loss = math::compute_task_loss_from_eta(cfg.task, n_train, out_dim, w1_aligned_oob.data(), y_train, w_ptr);
    const double dof_trust_s2 = static_cast<double>(n_train) / (static_cast<double>(n_train) + 150.0);
    const double eta_s2 = (std::isfinite(s2_oob_loss) && null_raw_loss > 1e-12)
                              ? (dof_trust_s2 * std::clamp(1.0 - s2_oob_loss / null_raw_loss, 0.0, 1.0))
                              : 0.0;
    const bool high_snr_s2 = (cfg.task == TaskType::Regression) ? (eta_s2 >= 0.62) : (eta_s2 >= 0.36);
    const bool low_snr_s2 = (cfg.task == TaskType::Regression) ? (eta_s2 < 0.35) : (eta_s2 < 0.22);

    double s2_raw_loss = non_iid_shift
                             ? math::compute_task_loss_from_eta(cfg.task, n_val, out_dim, w1_aligned_val.data(), y_val, nullptr)
                             : s2_oob_loss;
    const bool can_saturate = (!non_iid_shift) && (n_train >= std::max(1000, 12 * d_cols));
    bool s2_saturated = false;
    TrunkConfig dt_cfg = t_cfg;
    if (cfg.task == TaskType::Regression) {
      double y_var = anchor.y_std * anchor.y_std;
      s2_saturated = can_saturate && std::isfinite(s2_raw_loss) && (y_var > 1e-12) && ((2.0 * s2_raw_loss) < 1e-8 * y_var);
      dt_cfg.ref_s2_loss = (y_var > 1e-12 && std::isfinite(s2_raw_loss)) ? (s2_raw_loss / y_var) : -1.0;
    } else {
      s2_saturated = can_saturate && std::isfinite(s2_raw_loss) && (s2_raw_loss < 5e-4);
      double s2_eval_loss = s2_raw_loss;
      if (use_ts) {
        const int ref_n = non_iid_shift ? n_val : n_train;
        const double* ref_y = non_iid_shift ? y_val : y_train;
        const double* ref_w = non_iid_shift ? nullptr : w_ptr;
        const Eigen::MatrixXd& ref_eta = non_iid_shift ? w1_aligned_val : w1_aligned_oob;
        math::TSRefContext s2_ref_ctx;
        s2_ref_ctx.init(cfg.task, ref_n, out_dim, ref_y, 1.0, ref_w);
        double s2_ref_beta = 1.0;
        s2_eval_loss = math::compute_ts_refinement(cfg.task, ref_n, out_dim, ref_eta.data(), ref_y, 1.0, &s2_ref_beta, &s2_ref_ctx, nullptr, nullptr, ref_w);
      }
      dt_cfg.ref_s2_loss = std::isfinite(s2_eval_loss) ? s2_eval_loss : -1.0;
    }

    dt_cfg.use_film = false;
    dt_cfg.use_qnorm = false;
    dt_cfg.n_layers = (n_train >= 400 && eff_preset != 1) ? 3 : 2;
    dt_cfg.log_label = "DirectTabM";
    dt_cfg.max_ple_cols = (n_train >= 1000) ? 64 : 32;
    dt_cfg.ple_bins = (n_train >= 1000) ? 24 : ((n_train >= 400) ? 16 : 12);
    dt_cfg.max_periodic_cols = (n_train >= 1000) ? 48 : 24;
    dt_cfg.periodic_k_freq = (d_cols <= 16) ? 16 : 12;
    dt_cfg.periodic_d_proj = (d_cols <= 16) ? 8 : ((d_cols <= 48) ? 4 : 3);
    dt_cfg.two_cycle_cosine = true;
    int cont_cols = 0;
    for (int j = 0; j < d_cols && j < static_cast<int>(grid_spec.cols.size()); ++j) {
      if (!grid_spec.cols[j].is_categorical && grid_spec.cols[j].n_bins >= 6) cont_cols++;
    }
    const double cont_frac = static_cast<double>(cont_cols) / static_cast<double>(std::max(1, d_cols));
    const bool nn_favored_surface = (!non_iid_shift) && high_snr_s2 && (cont_frac >= 0.45) && (d_cols <= 80);
    if (n_train >= 250000) {
      dt_cfg.k_folds = 3;
      dt_cfg.k_pathways = 16;
      dt_cfg.hidden_dim = 256;
      dt_cfg.cycle1_epochs_cfg = 44;
      dt_cfg.max_epochs = 72;
      dt_cfg.batch_size = 2048;
      dt_cfg.patience = 7;
      dt_cfg.lr = 8.0e-3;
    } else if (n_train >= 100000) {
      dt_cfg.k_folds = 3;
      dt_cfg.k_pathways = 16;
      dt_cfg.hidden_dim = 256;
      dt_cfg.cycle1_epochs_cfg = 52;
      dt_cfg.max_epochs = 84;
      dt_cfg.batch_size = 1024;
      dt_cfg.patience = 8;
      dt_cfg.lr = 8.5e-3;
    } else if (n_train >= 30000) {
      dt_cfg.k_folds = 3;
      dt_cfg.k_pathways = 16;
      dt_cfg.hidden_dim = 224;
      dt_cfg.cycle1_epochs_cfg = 64;
      dt_cfg.max_epochs = 108;
      dt_cfg.batch_size = 512;
      dt_cfg.patience = 10;
      dt_cfg.lr = 9.0e-3;
    } else if (n_train >= 12000) {
      dt_cfg.k_folds = (n_train < 20000) ? 5 : 3;
      dt_cfg.k_pathways = 16;
      dt_cfg.hidden_dim = 224;
      dt_cfg.cycle1_epochs_cfg = 68;
      dt_cfg.max_epochs = 112;
      dt_cfg.batch_size = 256;
      dt_cfg.patience = 11;
      dt_cfg.lr = 9.0e-3;
    } else if (n_train >= 4000) {
      dt_cfg.k_folds = 5;
      dt_cfg.k_pathways = 16;
      dt_cfg.hidden_dim = 192;
      dt_cfg.cycle1_epochs_cfg = 76;
      dt_cfg.max_epochs = 124;
      dt_cfg.batch_size = 160;
      dt_cfg.patience = 14;
      dt_cfg.lr = 9.0e-3;
    } else if (n_train >= 1500) {
      dt_cfg.k_folds = 5;
      dt_cfg.k_pathways = 16;
      dt_cfg.hidden_dim = 192;
      dt_cfg.cycle1_epochs_cfg = is_reg_task ? 115 : 86;
      dt_cfg.max_epochs = is_reg_task ? 175 : 130;
      dt_cfg.batch_size = 96;
      dt_cfg.patience = is_reg_task ? 20 : 15;
      dt_cfg.lr = is_reg_task ? 8.5e-3 : 9.0e-3;
    } else if (n_train >= 600) {
      dt_cfg.k_folds = 5;
      dt_cfg.k_pathways = 16;
      dt_cfg.hidden_dim = is_reg_task ? 192 : 160;
      dt_cfg.cycle1_epochs_cfg = is_reg_task ? 135 : 96;
      dt_cfg.max_epochs = is_reg_task ? 195 : 140;
      dt_cfg.batch_size = 48;
      dt_cfg.patience = is_reg_task ? 22 : 16;
      dt_cfg.lr = is_reg_task ? 8.0e-3 : 8.5e-3;
    } else {
      dt_cfg.k_folds = 5;
      dt_cfg.k_pathways = 12;
      dt_cfg.hidden_dim = is_reg_task ? 128 : std::clamp(std::max(96, 2 * d_cols), 96, 160);
      dt_cfg.cycle1_epochs_cfg = is_reg_task ? 120 : 88;
      dt_cfg.max_epochs = is_reg_task ? 170 : 124;
      dt_cfg.batch_size = 32;
      dt_cfg.patience = is_reg_task ? 22 : 16;
      dt_cfg.lr = is_reg_task ? 7.0e-3 : 8.0e-3;
    }
    dt_cfg.allow_cycle2 = (!non_iid_shift) && (!low_snr_s2 || n_train < 1200);
    if (nn_favored_surface && eff_preset != 1) {
      dt_cfg.hidden_dim = (n_train >= 4000) ? 256 : dt_cfg.hidden_dim;
      dt_cfg.k_pathways = (n_train >= 30000) ? std::max(dt_cfg.k_pathways, 16) : std::max(dt_cfg.k_pathways, 24);
      dt_cfg.dropout_mult = 0.35;
      dt_cfg.wd_mult = 0.45;
      dt_cfg.lr = std::min(1.15e-2, dt_cfg.lr * 1.18);
    } else if ((low_snr_s2 || non_iid_shift) && n_train >= 1500 && eff_preset != 1) {
      dt_cfg.dropout_mult = 1.25;
      dt_cfg.wd_mult = 1.30;
      dt_cfg.allow_cycle2 = false;
    }
    if (eff_preset == 1) {
      t_cfg.k_folds = std::min(t_cfg.k_folds, 3);
      t_cfg.k_pathways = std::min(t_cfg.k_pathways, 4);
      t_cfg.max_epochs = std::max(4, (t_cfg.max_epochs + 1) / 2);
      t_cfg.patience = std::max(2, t_cfg.patience / 2);
      dt_cfg.n_layers = 2;
      dt_cfg.k_folds = std::min(dt_cfg.k_folds, 3);
      dt_cfg.k_pathways = std::min(dt_cfg.k_pathways, 4);
      dt_cfg.allow_cycle2 = false;
      dt_cfg.max_epochs = std::max(6, (dt_cfg.cycle1_epochs_cfg + 1) / 2);
      dt_cfg.cycle1_epochs_cfg = dt_cfg.max_epochs;
      dt_cfg.patience = std::max(3, dt_cfg.patience / 2);
    } else if (eff_preset == 2) {
      t_cfg.max_epochs = static_cast<int>(std::round(t_cfg.max_epochs * 1.25));
      t_cfg.patience += 2;
      dt_cfg.k_pathways = std::min(SubTrunk::kMaxPathways, std::max(dt_cfg.k_pathways, 24));
      dt_cfg.cycle1_epochs_cfg = static_cast<int>(std::round(dt_cfg.cycle1_epochs_cfg * 1.20));
      dt_cfg.max_epochs = static_cast<int>(std::round(dt_cfg.max_epochs * 1.20));
      dt_cfg.patience += 2;
    }
    if (cfg.k_folds > 0) {
      int kf = std::clamp(cfg.k_folds, 2, 10);
      t_cfg.k_folds = kf;
      dt_cfg.k_folds = kf;
    }
    if (has_deadline) {
      t_cfg.has_deadline = true;
      t_cfg.deadline = (cfg.stage == AblationStage::Stage5_FullBlend) ? stage_deadline(0.66) : stage_deadline(0.68);
      dt_cfg.has_deadline = true;
      dt_cfg.deadline = (cfg.stage == AblationStage::Stage5_FullBlend) ? stage_deadline(0.93) : deadline;
    }
    if (cfg.direct_hidden_dim > 0) {
      dt_cfg.hidden_dim = std::clamp(cfg.direct_hidden_dim, 16, 512);
    } else if (cfg.hidden_dim > 0) {
      dt_cfg.hidden_dim = std::clamp(cfg.hidden_dim, 16, 512);
    }
    if (has_user_trunk_lr) dt_cfg.lr = std::clamp(cfg.trunk_lr, 1e-5, 0.2);
    if (cfg.k_pathways > 0) {
      int kp = std::clamp(cfg.k_pathways, 2, SubTrunk::kMaxPathways);
      dt_cfg.k_pathways = kp;
      t_cfg.k_pathways = std::min(t_cfg.k_pathways, kp);
    }
    if (std::isfinite(cfg.nn_wd_mult) && cfg.nn_wd_mult > 0.0) {
      double wm = std::clamp(cfg.nn_wd_mult, 0.05, 10.0);
      t_cfg.wd_mult = wm;
      dt_cfg.wd_mult = wm;
    }
    if (std::isfinite(cfg.nn_dropout_mult) && cfg.nn_dropout_mult >= 0.0) {
      double dm = std::clamp(cfg.nn_dropout_mult, 0.0, 3.0);
      t_cfg.dropout_mult = dm;
      dt_cfg.dropout_mult = dm;
    }

    TrunkFitResult tr_res, dir_res;
    Eigen::MatrixXd eta_s3_combined = w1_aligned_oob;
    Eigen::MatrixXd eta_s3_val = w1_aligned_val;
    Eigen::MatrixXd w1_val_u, val_tree_delta, val_prior_eta;
    Eigen::VectorXd w1_val_std;
    Eigen::MatrixXd val_res_eta = w1_aligned_val;
    Eigen::MatrixXd val_dir_eta = w1_aligned_val;
    Eigen::MatrixXd val_res_psi_nn, val_dir_psi_nn;
    Eigen::VectorXd val_res_sig, val_dir_sig;
    bool val_w1_prepped = false;
    auto prep_val_w1_feats = [&]() {
      if (!has_ext_val || val_w1_prepped) return;
      Eigen::MatrixXd d_leaf_v_tmp;
      wave1_leaf.predict_delta(val_grid, &val_psi, d_leaf_v_tmp, &w1_val_u, &w1_val_std, &val_base_eta);
      val_tree_delta = w1_aligned_val - val_base_eta;
      val_prior_eta = build_prior_eta_mat(n_val);
      val_w1_prepped = true;
    };
    auto compute_val_nn_preds = [&]() {
      if (!has_ext_val) return;
      if (trunk.active_model) {
        Eigen::MatrixXd d_res_v;
        trunk.predict_delta(val_grid, w1_val_u, val_tree_delta, w1_val_std, d_res_v,
                            &val_res_psi_nn, &val_res_sig);
        val_res_eta = w1_aligned_val + d_res_v;
      } else {
        val_res_eta = w1_aligned_val;
        val_res_psi_nn = Eigen::MatrixXd(n_val, 0);
        val_res_sig = Eigen::VectorXd::Zero(n_val);
      }
      if (direct_trunk.active_model) {
        Eigen::MatrixXd empty_m, d_dir_v;
        Eigen::VectorXd empty_v;
        direct_trunk.predict_delta(val_grid, empty_m, Eigen::MatrixXd::Zero(n_val, out_dim),
                                   empty_v, d_dir_v, &val_dir_psi_nn, &val_dir_sig);
        val_dir_eta = val_prior_eta + d_dir_v;
      } else {
        val_dir_eta = val_prior_eta;
        val_dir_psi_nn = Eigen::MatrixXd(n_val, 0);
        val_dir_sig = Eigen::VectorXd::Zero(n_val);
      }
      eta_s3_val = (direct_trunk.active_model && s3_dir_blend > 1e-9)
                       ? ((s3_dir_blend >= 0.999)
                              ? val_dir_eta
                              : ((1.0 - s3_dir_blend) * val_res_eta + s3_dir_blend * val_dir_eta))
                       : val_res_eta;
    };
    s3_dir_blend = 0.0;
    if (s2_saturated) {
      trunk.reset_inactive(n_train, cfg.task, out_dim, t_cfg);
      direct_trunk.reset_inactive(n_train, cfg.task, out_dim, dt_cfg);
      trunk_best_epoch = 0;
      direct_trunk_best_epoch = 0;
      tr_res.train_oob_eta = w1_aligned_oob;
      tr_res.train_psi_nn = Eigen::MatrixXd(n_train, 0);
      tr_res.train_sigma_nn = Eigen::VectorXd::Zero(n_train);
      dir_res.train_oob_eta = eta_prior;
      dir_res.train_psi_nn = Eigen::MatrixXd(n_train, 0);
      dir_res.train_sigma_nn = Eigen::VectorXd::Zero(n_train);
    } else {
      Eigen::MatrixXd tree_delta = w1_aligned_oob - anchor.train_loo_eta;
      ExternalTrunkVal tr_ext_val;
      if (non_iid_shift) {
        prep_val_w1_feats();
        tr_ext_val.grid = &val_grid;
        tr_ext_val.y_raw = y_val;
        tr_ext_val.n = n_val;
        tr_ext_val.res_base_eta = &w1_aligned_val;
        tr_ext_val.u_val = &w1_val_u;
        tr_ext_val.tree_delta_val = &val_tree_delta;
        tr_ext_val.tree_std_val = &w1_val_std;
        tr_ext_val.dir_base_eta = &val_prior_eta;
      }
      ModulatedTrunk::fit_dual(
          trunk, t_cfg, w1_aligned_oob, w1.train_u_oob, tree_delta, w1.train_tree_std,
          cfg.seed + 23, tr_res,
          &direct_trunk, &dt_cfg, &eta_prior, cfg.seed + 53, &dir_res,
          grid_spec, train_grid, anchor, y_train, cfg.task, out_dim, &anchor.train_psi, w_ptr,
          non_iid_shift ? &tr_ext_val : nullptr);
      trunk_best_epoch = tr_res.avg_best_epoch;
      direct_trunk_best_epoch = dir_res.avg_best_epoch;

      if (non_iid_shift) {
        compute_val_nn_preds();
      }

      // 1D CV-validated Step-3 blend of ResidualMLP & DirectTabM via unified paired-t gate
      eta_s3_combined = tr_res.train_oob_eta;
      eta_s3_val = val_res_eta;
      if (direct_trunk.active_model) {
        const double b_grid[7] = {0.10, 0.20, 0.30, 0.45, 0.60, 0.80, 1.00};
        const int gN = non_iid_shift ? n_val : n_train;
        const double* g_y = non_iid_shift ? y_val : y_train;
        const double* g_w = non_iid_shift ? nullptr : w_ptr;
        const Eigen::MatrixXd& g_init = non_iid_shift ? val_res_eta : tr_res.train_oob_eta;
        const Eigen::MatrixXd& g_dir = non_iid_shift ? val_dir_eta : dir_res.train_oob_eta;
        math::TSRefContext s3_ts_ctx;
        if (use_ts) s3_ts_ctx.init(cfg.task, gN, out_dim, g_y, 1.0, g_w);
        auto eval_s3_loss = [&](const Eigen::MatrixXd& eta_m, double& beta_o) -> double {
          beta_o = 1.0;
          if (use_ts) return math::compute_ts_refinement(cfg.task, gN, out_dim, eta_m.data(), g_y, 1.0, &beta_o, &s3_ts_ctx, nullptr, nullptr, g_w);
          return math::compute_task_loss_from_eta(cfg.task, gN, out_dim, eta_m.data(), g_y, g_w);
        };
        double init_beta = 1.0;
        double init_loss = eval_s3_loss(g_init, init_beta);
        double dir_beta = 1.0;
        double dir_loss = eval_s3_loss(g_dir, dir_beta);
        if (std::isfinite(dir_loss) && dir_loss < init_loss - std::max(1e-12, 1e-5 * std::abs(init_loss))) {
          s3_dir_blend = 1.0;
          double cur_loss = dir_loss;
          if (non_iid_shift) eta_s3_val = g_dir;
          else eta_s3_combined = g_dir;
          const double blend_b[6] = {0.80, 0.60, 0.45, 0.30, 0.20, 0.10};
          const double blend_t_min = (gN < 2000) ? 1.28 : 1.00;
          for (int bi = 0; bi < 6; ++bi) {
            double b = blend_b[bi];
            Eigen::MatrixXd cand = (1.0 - b) * g_init + b * g_dir;
            double cand_beta = 1.0;
            double lc = eval_s3_loss(cand, cand_beta);
            math::PairedOOFResult pr_vs_ref = math::eval_paired_oof_improvement(
                cfg.task, gN, out_dim, g_dir.data(), cand.data(), g_y, dir_beta, cand_beta, g_w);
            if (std::isfinite(lc) && lc < cur_loss && pr_vs_ref.mean_d > 0.0 && pr_vs_ref.t_stat > blend_t_min) {
              cur_loss = lc;
              s3_dir_blend = b;
              if (non_iid_shift) eta_s3_val = std::move(cand);
              else eta_s3_combined = std::move(cand);
            }
          }
        } else {
          double cur_loss = init_loss;
          const double s3_t_min = (gN < 2000) ? 1.50 : 1.28;
          for (int bi = 0; bi < 6; ++bi) {
            double b = b_grid[bi];
            Eigen::MatrixXd cand = (1.0 - b) * g_init + b * g_dir;
            double cand_beta = 1.0;
            double lc = eval_s3_loss(cand, cand_beta);
            math::PairedOOFResult pr_vs_init = math::eval_paired_oof_improvement(
                cfg.task, gN, out_dim, g_init.data(), cand.data(), g_y, init_beta, cand_beta, g_w);
            if (std::isfinite(lc) && lc < cur_loss && pr_vs_init.mean_d > 0.0 && pr_vs_init.t_stat > s3_t_min) {
              cur_loss = lc;
              s3_dir_blend = b;
              if (non_iid_shift) eta_s3_val = std::move(cand);
              else eta_s3_combined = std::move(cand);
            }
          }
        }
        if (non_iid_shift && s3_dir_blend > 1e-9) {
          eta_s3_combined = (s3_dir_blend >= 0.999)
                                ? dir_res.train_oob_eta
                                : ((1.0 - s3_dir_blend) * tr_res.train_oob_eta + s3_dir_blend * dir_res.train_oob_eta);
        }
      }
    }

    double t_trunk = elapsed_s(t_tr0, Clock::now());
    if (cfg.verbose >= 1) {
      double s4_m = non_iid_shift
                        ? math::compute_eval_metric(cfg.task, n_val, out_dim, eta_s3_val.data(), y_val, use_ts, nullptr)
                        : math::compute_eval_metric(cfg.task, n_train, out_dim, eta_s3_combined.data(), y_train, use_ts, w_ptr);
      const char* eval_lbl = non_iid_shift ? "ExtVal" : "OOB";
      if (s2_saturated) {
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Step 3/%d (TabM-Dual) | skipped-saturated | %s %s: %.4f (%.3fs)\n",
                       tname, total_steps, eval_lbl, mname, s4_m, t_trunk);
      } else {
        const char* mtl_tag = (tr_res.used_metal || dir_res.used_metal) ? " [Metal]" : "";
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Step 3/%d (TabM-Dual%s) | res=%d/%d(ep=%d), dir=%d/%d(ep=%d, w_dir=%.2f), d_in=%d, H=%d/%d | %s %s: %.4f (%.3fs)\n",
                       tname, total_steps, mtl_tag,
                       tr_res.active_folds, trunk.k_folds, tr_res.avg_best_epoch,
                       dir_res.active_folds, direct_trunk.k_folds, dir_res.avg_best_epoch,
                       s3_dir_blend, trunk.d_in, trunk.H, direct_trunk.H, eval_lbl, mname, s4_m, t_trunk);
      }
    }
    if (cfg.verbose >= 2 && dir_res.active_folds > 0) {
      double dir_m = non_iid_shift
                         ? math::compute_eval_metric(cfg.task, n_val, out_dim, val_dir_eta.data(), y_val, use_ts, nullptr)
                         : math::compute_eval_metric(cfg.task, n_train, out_dim, dir_res.train_oob_eta.data(), y_train, use_ts, w_ptr);
      math::log_line(cfg.log_fn,
                     "      [TabM-Dual] DirectTabM standalone %s %s: %.4f | paired-t blend gate: w_dir=%.2f (%s)\n",
                     non_iid_shift ? "ExtVal" : "OOB", mname, dir_m, s3_dir_blend, (s3_dir_blend > 1e-9) ? "accepted" : "rejected");
    }
    auto compute_blended_nn_std = [&](double w_r, double w_d) -> Eigen::VectorXd {
      double wr = (trunk.active_model && tr_res.train_sigma_nn.size() == n_train) ? std::max(0.0, w_r) : 0.0;
      double wd = (direct_trunk.active_model && dir_res.train_sigma_nn.size() == n_train) ? std::max(0.0, w_d) : 0.0;
      double ws = wr + wd;
      Eigen::VectorXd out = Eigen::VectorXd::Zero(n_train);
      if (ws > 1e-12) {
        if (wr > 1e-12) out.noalias() += (wr / ws) * tr_res.train_sigma_nn;
        if (wd > 1e-12) out.noalias() += (wd / ws) * dir_res.train_sigma_nn;
      }
      return out;
    };

    if (cfg.stage == AblationStage::Stage4_ResidualMLP || time_expired()) {
      if (cfg.stage != AblationStage::Stage4_ResidualMLP) {
        stopped_early_by_time_limit = true;
        use_consolidation = true;
        if (cfg.verbose >= 1) {
          math::log_line(cfg.log_fn,
                         "    [TabWeave C++ %s] Global time limit (%.1fs) reached after Step 3 -> finalizing model\n",
                         tname, cfg.time_limit_sec);
        }
      }
      cons_w[0] = 1.0; cons_w[1] = 1.0;
      cons_w[2] = trunk.active_model ? (1.0 - s3_dir_blend) : 0.0;
      cons_w[3] = direct_trunk.active_model ? s3_dir_blend : 0.0;
      cons_w[4] = 0.0; cons_w[5] = 0.0;
      Eigen::VectorXd nn_std_s4 = compute_blended_nn_std(cons_w[2], cons_w[3]);
      finalize_uncertainty_head(train_grid, eta_s3_combined,
                                (w1.train_tree_std.size() == n_train) ? &w1.train_tree_std : nullptr,
                                &nn_std_s4);
      if (non_iid_shift) {
        calibrate_temperature(n_val, y_val, eta_s3_val, tname, nullptr, true);
      } else {
        calibrate_temperature(n_train, y_train, eta_s3_combined, tname, w_ptr);
      }
      record_oof_preds(eta_s3_combined);
      anchor.clear_train_cache();
      is_fitted = true;
      if (cfg.verbose >= 1) {
        math::log_line(cfg.log_fn,
                       "    [TabWeave Profile (threads=%d)] Total: %.3fs | Grid: %.3fs | SmoothBase: %.3fs | Trees: %.3fs | MLP: %.3fs\n",
                       active_threads, elapsed_s(t_start, Clock::now()), t_grid, t_anchor, t_for, t_trunk);
      }
      return;
    }
    if (has_deadline && Clock::now() >= dt_cfg.deadline) {
      stopped_early_by_time_limit = true;
      if (cfg.verbose >= 1) {
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Step 3/%d reached stage time budget (%.1fs / %.1fs) -> proceeding to Step 4\n",
                       tname, total_steps, elapsed_s(t_start, Clock::now()), cfg.time_limit_sec);
      }
    }

    // 4. Step 4: Parallel ObliviousTable + Latent RefineTrees + FinalBlend (F7 + F9)
    auto t_w20 = Clock::now();
    ForestFitResult w2a, w2b;
    if (s2_saturated) {
      wave1_obv_rounds = 0;
      wave2_rounds = 0;
      refine_n_cols = 0;
      refine_lat_cols = 0;
      refine_uses_psi_nn = false;
      refine_psi_nn_src = 0;
      refine_uses_sigma_res = false;
      refine_uses_sigma_dir = false;
      w2a.train_oob_eta = w1_aligned_oob;
      w2b.train_oob_eta = w1_aligned_oob;
    } else {
      RegimeTreeConfig obv_cfg = leaf_cfg;
      obv_cfg.log_label = "ObliviousTable";
      obv_cfg.oblivious = true;
      obv_cfg.allow_dual_stream = true;
      obv_cfg.enable_regime_gain = false;
      obv_cfg.enable_cooldown = true;
      obv_cfg.compute_u_oob = false;
      obv_cfg.compute_tree_std = false;
      obv_cfg.lambda_l1 = 0.0;
      if (n_train >= 250000) {
        obv_cfg.max_depth = 6;
        obv_cfg.n_rounds = 3500;
        obv_cfg.subsample = 0.72;
        obv_cfg.learning_rate = 0.085;
        obv_cfg.patience = 28;
      } else if (n_train >= 100000) {
        obv_cfg.max_depth = 6;
        obv_cfg.n_rounds = 3500;
        obv_cfg.subsample = 0.80;
        obv_cfg.learning_rate = 0.08;
        obv_cfg.patience = 28;
      } else if (n_train >= 12000) {
        obv_cfg.max_depth = 6;
        obv_cfg.n_rounds = 3500;
        obv_cfg.learning_rate = 0.075;
        obv_cfg.patience = 28;
      } else if (n_train >= 4000) {
        obv_cfg.max_depth = 6;
        obv_cfg.n_rounds = 3500;
        obv_cfg.learning_rate = 0.075;
        obv_cfg.patience = 24;
      } else {
        obv_cfg.max_depth = (n_train >= 500) ? 6 : 4;
        obv_cfg.n_rounds = 2500;
        obv_cfg.learning_rate = 0.075;
        obv_cfg.patience = 24;
      }
      if (eff_preset == 1) {
        obv_cfg.n_rounds = std::clamp(obv_cfg.n_rounds / 4, 20, 200);
        obv_cfg.patience = std::max(5, obv_cfg.patience / 2);
      } else if (eff_preset == 2) {
        obv_cfg.n_rounds = static_cast<int>(std::round(obv_cfg.n_rounds * 1.25));
      }
      if (cfg.obv_depth > 0) obv_cfg.max_depth = std::clamp(cfg.obv_depth, 2, 8);
      if (cfg.obv_rounds == 0 || time_expired()) {
        if (cfg.obv_rounds != 0) stopped_early_by_time_limit = true;
        wave1_obv_rounds = 0;
        w2a.train_oob_eta = w1_aligned_oob;
        if (has_ext_val) w2a.val_eta = w1_aligned_val;
      } else {
        if (cfg.obv_rounds > 0) {
          obv_cfg.n_rounds = std::clamp(cfg.obv_rounds, 10, 4000);
        }
        if (has_deadline) {
          obv_cfg.has_deadline = true;
          obv_cfg.deadline = stage_deadline(1.0 - refine_reserve_frac);
        }
        obv_cfg.lr_decay_floor = 1.0;
        obv_cfg.fold_perm_seed = cfg.seed + 701;
        obv_cfg.lambda_level = (cfg.task == TaskType::Regression) ? 1.5 : ((n_train < 500) ? 4.0 : 2.5);
        if (non_iid_shift && w1.best_rounds < 80 && cfg.obv_depth <= 0) {
          obv_cfg.max_depth = 4;
          obv_cfg.learning_rate = 0.035;
          obv_cfg.lambda_level = std::max(obv_cfg.lambda_level, 5.0);
          obv_cfg.patience = 28;
        }
        ExternalValData obv_ext_val;
        if (has_ext_val) {
          obv_ext_val.grid = &val_grid;
          obv_ext_val.y_raw = y_val;
          obv_ext_val.n = n_val;
          obv_ext_val.base_eta_raw = &val_base_eta;
          obv_ext_val.psi_mat = nullptr;
          obv_ext_val.force_val_es = non_iid_shift;
        }
        w2a = wave1_obv.fit(grid_spec, train_grid, y_train, anchor.train_loo_eta,
                            nullptr, cfg.task, out_dim, obv_cfg, cfg.seed + 29, w_ptr,
                            has_ext_val ? &obv_ext_val : nullptr);
        wave1_obv_rounds = w2a.best_rounds;
        if (has_deadline && Clock::now() >= obv_cfg.deadline) {
          stopped_early_by_time_limit = true;
        }
      }

      const bool s4_shift = non_iid_shift || (has_ext_val && w2a.non_iid_shift_detected);
      if (s4_shift && !non_iid_shift) {
        prep_val_w1_feats();
        if (!s2_saturated) {
          compute_val_nn_preds();
        }
      }

      if (time_expired()) {
        stopped_early_by_time_limit = true;
        wave2_rounds = 0;
        refine_n_cols = 0;
        refine_lat_cols = 0;
        refine_uses_psi_nn = false;
        refine_psi_nn_src = 0;
        refine_uses_sigma_res = false;
        refine_uses_sigma_dir = false;
        w2b.train_oob_eta = eta_s3_combined;
        if (has_ext_val) w2b.val_eta = eta_s3_val;
      } else {
        // Rank raw refinement features using combined Step 1 spectral + Step 2 tree-gain importance (F4)
        std::vector<double> comb_score(d_cols, 0.0);
        {
          double s_sum = 0.0, t_sum = 0.0;
          for (int j = 0; j < d_cols; ++j) {
            if (j < static_cast<int>(anchor.feat_scores.size()) && anchor.feat_scores[j] > 0.0) s_sum += anchor.feat_scores[j];
            if (j < static_cast<int>(grid_spec.feat_gain_totals.size()) && grid_spec.feat_gain_totals[j] > 0.0) t_sum += grid_spec.feat_gain_totals[j];
          }
          for (int j = 0; j < d_cols; ++j) {
            double si = (s_sum > 1e-18 && j < static_cast<int>(anchor.feat_scores.size())) ? (std::max(0.0, anchor.feat_scores[j]) / s_sum) : 0.0;
            double ti = (t_sum > 1e-18 && j < static_cast<int>(grid_spec.feat_gain_totals.size())) ? (std::max(0.0, grid_spec.feat_gain_totals[j]) / t_sum) : si;
            comb_score[j] = 0.40 * si + 0.60 * ti;
          }
        }
        std::vector<int> feat_order(d_cols);
        std::iota(feat_order.begin(), feat_order.end(), 0);
        std::sort(feat_order.begin(), feat_order.end(), [&](int a, int b) {
          return (comb_score[a] != comb_score[b]) ? (comb_score[a] > comb_score[b]) : (a < b);
        });
        int k_raw = std::min(d_cols, (n_train >= 4000) ? 20 : 14);
        refine_raw_cols.assign(feat_order.begin(), feat_order.begin() + k_raw);

        const bool dir_psi_ok = direct_trunk.active_model && dir_res.train_psi_nn.cols() > 0;
        const bool res_psi_ok = trunk.active_model && tr_res.train_psi_nn.cols() > 0;
        refine_psi_nn_src = (dir_psi_ok && (!res_psi_ok || s3_dir_blend >= 0.5)) ? 2 : (res_psi_ok ? 1 : 0);
        refine_uses_psi_nn = (refine_psi_nn_src != 0);
        refine_uses_sigma_res = trunk.active_model && (tr_res.train_sigma_nn.size() == n_train);
        refine_uses_sigma_dir = direct_trunk.active_model && (dir_res.train_sigma_nn.size() == n_train);
        const Eigen::MatrixXd* refine_psi_nn_tr = (refine_psi_nn_src == 1)
                                                      ? &tr_res.train_psi_nn
                                                      : ((refine_psi_nn_src == 2) ? &dir_res.train_psi_nn : nullptr);
        std::vector<double> X_lat_tr = build_refine_latent_matrix(
            n_train, anchor.train_psi, refine_psi_nn_tr, w1.train_u_oob, w1.train_tree_std,
            refine_uses_sigma_res ? &tr_res.train_sigma_nn : nullptr,
            refine_uses_sigma_dir ? &dir_res.train_sigma_nn : nullptr,
            &refine_lat_cols);
        refine_lat_spec.fit_subsampled(X_lat_tr.data(), n_train, refine_lat_cols, 128, 65536);
        EncodedGrid refine_train_grid = assemble_refine_grid(
            train_grid, X_lat_tr, n_train, refine_grid_spec);
        refine_n_cols = refine_grid_spec.n_cols;

        const Eigen::MatrixXd* psi_w2 = refine_psi_nn_tr ? refine_psi_nn_tr : &anchor.train_psi;
        RegimeTreeConfig w2_cfg = leaf_cfg;
        w2_cfg.log_label = "RefineTrees";
        w2_cfg.oblivious = false;
        w2_cfg.allow_dual_stream = false;
        w2_cfg.enable_regime_gain = true;
        w2_cfg.enable_cooldown = false;
        w2_cfg.compute_u_oob = false;
        w2_cfg.compute_tree_std = false;
        w2_cfg.lambda_l1 = 0.0;
        w2_cfg.max_depth = (n_train >= 12000) ? 4 : 3;
        w2_cfg.max_leaves = (n_train >= 12000) ? 14 : ((n_train >= 2000) ? 10 : 6);
        w2_cfg.n_rounds = (n_train >= 12000) ? 240 : ((n_train >= 4000) ? 180 : 120);
        if (eff_preset == 1) {
          w2_cfg.n_rounds = std::clamp(w2_cfg.n_rounds / 3, 12, 40);
        } else if (eff_preset == 2) {
          w2_cfg.n_rounds = static_cast<int>(std::round(w2_cfg.n_rounds * 1.25));
        }
        w2_cfg.subsample = (n_train >= 250000) ? 0.65 : leaf_cfg.subsample;
        w2_cfg.learning_rate = (n_train >= 250000) ? 0.04 : 0.025;
        w2_cfg.slope_lr = 0.018;
        w2_cfg.lr_decay_floor = 0.25;
        w2_cfg.fold_perm_seed = cfg.seed + 907;
        w2_cfg.lambda_level = (n_train < 500) ? 10.0 : 6.0;
        w2_cfg.lambda_slope = (n_train < 500) ? 24.0 : 16.0;
        w2_cfg.patience = (n_train >= 12000) ? 18 : 14;
        if (has_deadline) {
          w2_cfg.has_deadline = true;
          w2_cfg.deadline = deadline;
        }
        EncodedGrid refine_val_grid;
        ExternalValData ref_ext_val;
        const Eigen::MatrixXd* val_psi_w2 = nullptr;
        if (s4_shift) {
          const Eigen::MatrixXd* refine_psi_nn_v = (refine_psi_nn_src == 1)
                                                       ? &val_res_psi_nn
                                                       : ((refine_psi_nn_src == 2) ? &val_dir_psi_nn : nullptr);
          val_psi_w2 = refine_psi_nn_v ? refine_psi_nn_v : &val_psi;
          std::vector<double> X_lat_va = build_refine_latent_matrix(
              n_val, val_psi, refine_psi_nn_v, w1_val_u, w1_val_std,
              refine_uses_sigma_res ? &val_res_sig : nullptr,
              refine_uses_sigma_dir ? &val_dir_sig : nullptr);
          DualFeatureGrid dummy_ref_spec;
          refine_val_grid = assemble_refine_grid(val_grid, X_lat_va, n_val, dummy_ref_spec);
          ref_ext_val.grid = &refine_val_grid;
          ref_ext_val.y_raw = y_val;
          ref_ext_val.n = n_val;
          ref_ext_val.base_eta_raw = &eta_s3_val;
          ref_ext_val.psi_mat = val_psi_w2;
          ref_ext_val.force_val_es = true;
        }
        w2b = wave2_latent.fit(refine_grid_spec, refine_train_grid, y_train, eta_s3_combined,
                               psi_w2, cfg.task, out_dim, w2_cfg, cfg.seed + 37, w_ptr,
                               s4_shift ? &ref_ext_val : nullptr);
        wave2_rounds = w2b.best_rounds;
        if (has_deadline && Clock::now() >= w2_cfg.deadline) {
          stopped_early_by_time_limit = true;
        }
      }
    }

    const bool blend_shift = non_iid_shift || (has_ext_val && w2a.non_iid_shift_detected);
    Eigen::MatrixXd d_w1 = w1_aligned_oob - anchor.train_loo_eta;
    Eigen::MatrixXd d_res_nn = s2_saturated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_train, out_dim))
                                            : Eigen::MatrixXd(tr_res.train_oob_eta - w1_aligned_oob);
    Eigen::MatrixXd d_dir_nn = s2_saturated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_train, out_dim))
                                            : Eigen::MatrixXd(dir_res.train_oob_eta - w1_aligned_oob);
    Eigen::MatrixXd d_obv = s2_saturated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_train, out_dim))
                                         : Eigen::MatrixXd(w2a.train_oob_eta - w1_aligned_oob);
    Eigen::MatrixXd d_reftrees = s2_saturated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_train, out_dim))
                                              : Eigen::MatrixXd(w2b.train_oob_eta - eta_s3_combined);
    Eigen::MatrixXd cons_oob_eta;
    Eigen::MatrixXd cons_val_eta;
    if (blend_shift) {
      Eigen::MatrixXd vd_w1 = w1_aligned_val - val_base_eta;
      Eigen::MatrixXd vd_res_nn = s2_saturated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_val, out_dim))
                                               : Eigen::MatrixXd(val_res_eta - w1_aligned_val);
      Eigen::MatrixXd vd_dir_nn = s2_saturated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_val, out_dim))
                                               : Eigen::MatrixXd(val_dir_eta - w1_aligned_val);
      Eigen::MatrixXd vd_obv = s2_saturated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_val, out_dim))
                                            : Eigen::MatrixXd(w2a.val_eta - w1_aligned_val);
      Eigen::MatrixXd vd_reftrees = s2_saturated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_val, out_dim))
                                                 : Eigen::MatrixXd(w2b.val_eta - eta_s3_val);
      fit_consolidation(n_val, y_val, val_base_eta, vd_w1, vd_res_nn, vd_dir_nn, vd_obv, vd_reftrees,
                        s3_dir_blend, w1_val_std, &cons_val_eta, nullptr, true);
      cons_oob_eta = cons_w[0] * anchor.train_loo_eta + cons_w[1] * d_w1 + cons_w[2] * d_res_nn +
                     cons_w[3] * d_dir_nn + cons_w[4] * d_obv + cons_w[5] * d_reftrees;
      if (use_consolidation && std::abs(cons_w_gate) > 1e-9 && w1.train_tree_std.size() == n_train) {
        Eigen::VectorXd u_g_tr = compute_uncertainty_gate(w1.train_tree_std);
        const Eigen::MatrixXd& g_src = (cons_gate_src == 3) ? d_dir_nn : d_res_nn;
        for (int c = 0; c < out_dim; ++c) cons_oob_eta.col(c).array() += cons_w_gate * u_g_tr.array() * g_src.col(c).array();
      }
      if (use_consolidation && (cfg.task == TaskType::Regression || cfg.task == TaskType::Binary)) {
        cons_oob_eta.array() += cons_bias;
      }
    } else {
      fit_consolidation(n_train, y_train, anchor.train_loo_eta, d_w1, d_res_nn, d_dir_nn, d_obv, d_reftrees,
                        s3_dir_blend, w1.train_tree_std, &cons_oob_eta, w_ptr);
    }

    double t_coevo = elapsed_s(t_w20, Clock::now());
    if (cfg.verbose >= 1) {
      double s5_m = blend_shift
                        ? math::compute_eval_metric(cfg.task, n_val, out_dim, cons_val_eta.data(), y_val, use_ts, nullptr)
                        : math::compute_eval_metric(cfg.task, n_train, out_dim, cons_oob_eta.data(), y_train, use_ts, w_ptr);
      math::log_line(cfg.log_fn,
                     "    [TabWeave C++ %s] Step 4/4 (FinalBlend) | refine=(obv=%d,ref=%d), w=[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f], gate=%+.2f | %s %s: %.4f (%.3fs)\n",
                     tname, wave1_obv_rounds, wave2_rounds,
                     cons_w[0], cons_w[1], cons_w[2], cons_w[3], cons_w[4], cons_w[5], cons_w_gate,
                     blend_shift ? "ExtVal" : "OOB", mname, s5_m, t_coevo);
    }

    {
      Eigen::VectorXd nn_std_s5 = compute_blended_nn_std(cons_w[2], cons_w[3]);
      finalize_uncertainty_head(train_grid, cons_oob_eta,
                                (w1.train_tree_std.size() == n_train) ? &w1.train_tree_std : nullptr,
                                &nn_std_s5);
    }
    if (blend_shift) {
      calibrate_temperature(n_val, y_val, cons_val_eta, tname, nullptr, true);
    } else {
      calibrate_temperature(n_train, y_train, cons_oob_eta, tname, w_ptr);
    }
    record_oof_preds(cons_oob_eta);
    anchor.clear_train_cache();
    is_fitted = true;

    double t_total = elapsed_s(t_start, Clock::now());
    if (cfg.verbose >= 1) {
      math::log_line(cfg.log_fn,
                     "    [TabWeave Profile (threads=%d)] Total: %.3fs | Grid: %.3fs | SmoothBase: %.3fs | Trees: %.3fs | MLP: %.3fs | FinalBlend: %.3fs\n",
                     active_threads, t_total, t_grid, t_anchor, t_for, t_trunk, t_coevo);
    }
  }

  void apply_calibration_inplace(Eigen::MatrixXd& eta) const {
    if (cfg.task == TaskType::Regression) return;
    int n_rows = static_cast<int>(eta.rows());
    if (n_rows <= 0) return;
    if (cfg.task == TaskType::Binary && use_beta_cal) {
      double c_b = cal_bias.empty() ? 0.0 : cal_bias[0];
      for (int i = 0; i < n_rows; ++i) {
        eta(i, 0) = math::apply_beta_cal_logit(eta(i, 0), cal_beta_a, cal_beta_b, c_b);
      }
      return;
    }
    if (std::abs(temp_scale - 1.0) > 1e-9) {
      eta *= temp_scale;
    }
    for (int c = 0; c < out_dim && c < static_cast<int>(cal_bias.size()); ++c) {
      if (std::abs(cal_bias[c]) > 1e-12) {
        eta.col(c).array() += cal_bias[c];
      }
    }
  }

  void record_oof_preds(const Eigen::MatrixXd& raw_oob_eta) {
    int n_rows = static_cast<int>(raw_oob_eta.rows());
    if (n_rows <= 0) {
      train_oof_preds.resize(0, out_dim);
      return;
    }
    Eigen::MatrixXd eta = raw_oob_eta;
    apply_calibration_inplace(eta);
    train_oof_preds.resize(n_rows, out_dim);
    math::logits_to_predictions(cfg.task, n_rows, out_dim, eta.data(), train_oof_preds.data());
  }

  Eigen::MatrixXd predict_logits(const double* X_test_col_major, int n_test, int d_cols) const {
    if (n_test <= 0) return Eigen::MatrixXd(0, out_dim);
    Eigen::MatrixXd eta = predict_raw_logits(X_test_col_major, n_test, d_cols);
    apply_calibration_inplace(eta);
    return eta;
  }

  // Returns column-major predictions (N x out_dim): raw value for Regression, P(y=1) for Binary, Probs for Multiclass
  Eigen::MatrixXd predict(const double* X_test_col_major, int n_test, int d_cols) const {
    if (n_test <= 0) return Eigen::MatrixXd(0, out_dim);
    Eigen::MatrixXd eta = predict_logits(X_test_col_major, n_test, d_cols);
    Eigen::MatrixXd preds(n_test, out_dim);
    math::logits_to_predictions(cfg.task, n_test, out_dim, eta.data(), preds.data());
    return preds;
  }

  void predict_with_uncertainty(const double* X_test_col_major, int n_test, int d_cols,
                                Eigen::MatrixXd& preds_out,
                                Eigen::VectorXd& tree_std_out,
                                Eigen::VectorXd& nn_std_out) const {
    if (n_test <= 0) {
      if (!is_fitted || n_features <= 0) {
        throw std::runtime_error("TabWeaveModel must be fitted before predict_with_uncertainty()");
      }
      preds_out.resize(0, out_dim);
      tree_std_out.resize(0);
      nn_std_out.resize(0);
      return;
    }
    Eigen::MatrixXd eta = predict_raw_logits(X_test_col_major, n_test, d_cols, &tree_std_out, &nn_std_out);
    apply_calibration_inplace(eta);
    preds_out.resize(n_test, out_dim);
    math::logits_to_predictions(cfg.task, n_test, out_dim, eta.data(), preds_out.data());
  }

  void predict_with_se(const double* X_test_col_major, int n_test, int d_cols,
                       Eigen::MatrixXd& preds_out,
                       Eigen::VectorXd& se_out) const {
    if (!is_fitted || n_features <= 0) {
      throw std::runtime_error("TabWeaveModel must be fitted before predict_with_se()");
    }
    if (n_test <= 0) {
      preds_out.resize(0, out_dim);
      se_out.resize(0);
      return;
    }
    if (!X_test_col_major || d_cols != n_features) {
      throw std::invalid_argument("X_test is null or d_cols does not match fitted model features");
    }
    math::OmpThreadsGuard omp_guard(cfg.n_threads);
    constexpr int kTestChunk = 32768;
    Eigen::MatrixXd eta(n_test, out_dim);
    se_out.resize(n_test);
    for (int off = 0; off < n_test; off += kTestChunk) {
      int len = std::min(kTestChunk, n_test - off);
      EncodedGrid chunk_grid = (off == 0 && len == n_test)
                                   ? grid_spec.encode(X_test_col_major, n_test, d_cols, false)
                                   : grid_spec.encode_chunk(X_test_col_major, n_test, off, len, d_cols, false);
      Eigen::VectorXd cts, cns;
      Eigen::MatrixXd chunk_eta = predict_raw_logits_grid(chunk_grid, len, &cts, &cns);
      Eigen::VectorXd cse = uncertainty_head.predict_se(chunk_grid, &cts, &cns);
      for (int c = 0; c < out_dim; ++c) {
        std::memcpy(eta.col(c).data() + off, chunk_eta.col(c).data(), static_cast<size_t>(len) * sizeof(double));
      }
      if (cse.size() == len) {
        std::memcpy(se_out.data() + off, cse.data(), static_cast<size_t>(len) * sizeof(double));
      }
    }
    apply_calibration_inplace(eta);
    preds_out.resize(n_test, out_dim);
    math::logits_to_predictions(cfg.task, n_test, out_dim, eta.data(), preds_out.data());
  }

  // Normalized feature importances blending Step 1 basis/interaction scores & accumulated tree split gains
  std::vector<double> feature_importances() const {
    if (n_features <= 0) return {};
    std::vector<double> spec_imp(n_features, 0.0);
    double spec_sum = 0.0;
    for (int j = 0; j < n_features; ++j) {
      double s = (j < static_cast<int>(anchor.feat_scores.size()) &&
                  std::isfinite(anchor.feat_scores[j]) && anchor.feat_scores[j] > 0.0)
                     ? anchor.feat_scores[j]
                     : 0.0;
      spec_imp[j] = s;
      spec_sum += s;
    }
    if (spec_sum > 1e-18) {
      for (double& v : spec_imp) v /= spec_sum;
    } else {
      double u = 1.0 / static_cast<double>(n_features);
      std::fill(spec_imp.begin(), spec_imp.end(), u);
    }

    std::vector<double> tree_imp(n_features, 0.0);
    double tree_sum = 0.0;
    if (static_cast<int>(grid_spec.feat_gain_totals.size()) == n_features) {
      for (int j = 0; j < n_features; ++j) {
        double g = grid_spec.feat_gain_totals[j];
        if (std::isfinite(g) && g > 0.0) {
          tree_imp[j] = g;
          tree_sum += g;
        }
      }
    }
    if (tree_sum <= 1e-18) {
      for (const auto& kn : grid_spec.discovered_knots) {
        if (kn.col >= 0 && kn.col < n_features && std::isfinite(kn.gain_score) && kn.gain_score > 0.0) {
          tree_imp[kn.col] += kn.gain_score;
          tree_sum += kn.gain_score;
        }
      }
    }

    if (tree_sum <= 1e-18) {
      return spec_imp;
    }
    if (spec_sum <= 1e-18) {
      std::vector<double> out(n_features, 0.0);
      for (int j = 0; j < n_features; ++j) {
        out[j] = tree_imp[j] / tree_sum;
      }
      return out;
    }
    std::vector<double> out(n_features, 0.0);
    for (int j = 0; j < n_features; ++j) {
      out[j] = 0.45 * spec_imp[j] + 0.55 * (tree_imp[j] / tree_sum);
    }
    return out;
  }

private:
  Eigen::MatrixXd align_step2_oob_for_step3(int N, const double* y_train,
                                            const Eigen::MatrixXd& w1_oob, bool use_ts,
                                            const double* sample_weight = nullptr) {
    s2_align_scale = 1.0;
    if (!use_ts || cfg.task == TaskType::Regression || N < 40) return w1_oob;

    constexpr int kFolds = 5;
    std::vector<int> folds = math::make_stratified_folds(y_train, cfg.task, N, kFolds,
                                                         static_cast<uint64_t>(cfg.seed + 811));
    std::vector<std::vector<int>> tr_r(kFolds), va_r(kFolds);
    for (int i = 0; i < N; ++i) {
      int rf = folds[i];
      va_r[rf].push_back(i);
      for (int f = 0; f < kFolds; ++f) {
        if (f != rf) tr_r[f].push_back(i);
      }
    }

    Eigen::MatrixXd aligned_oob(N, out_dim);
    std::vector<double> dummy_bias;
    for (int f = 0; f < kFolds; ++f) {
      double bf = 1.0;
      math::fit_affine_calibration_on_rows(cfg.task, N, out_dim, w1_oob.data(), y_train,
                                           tr_r[f], false, bf, dummy_bias, sample_weight);
      bf = std::clamp(bf, 0.25, 4.0);
      for (int r : va_r[f]) {
        for (int c = 0; c < out_dim; ++c) {
          aligned_oob(r, c) = bf * w1_oob(r, c);
        }
      }
    }

    math::PairedOOFResult pr = math::eval_paired_oof_improvement(
        cfg.task, N, out_dim, w1_oob.data(), aligned_oob.data(), y_train, 1.0, 1.0, sample_weight);
    if (std::isfinite(pr.cand_loss) && pr.mean_d > 0.0 && pr.t_stat > 1.0) {
      std::vector<int> all_rows(N);
      std::iota(all_rows.begin(), all_rows.end(), 0);
      double b_all = 1.0;
      math::fit_affine_calibration_on_rows(cfg.task, N, out_dim, w1_oob.data(), y_train,
                                           all_rows, false, b_all, dummy_bias, sample_weight);
      s2_align_scale = std::clamp(b_all, 0.25, 4.0);
      return aligned_oob;
    }
    return w1_oob;
  }

  Eigen::MatrixXd build_prior_eta_mat(int N) const {
    Eigen::MatrixXd ep = Eigen::MatrixXd::Zero(N, out_dim);
    if (N <= 0) return ep;
    if (cfg.task == TaskType::Regression) {
      ep.col(0).setConstant(anchor.y_mean);
    } else {
      for (int c = 0; c < out_dim && c < static_cast<int>(anchor.base_logits.size()); ++c) {
        ep.col(c).setConstant(anchor.base_logits[c]);
      }
    }
    return ep;
  }

  std::vector<double> build_refine_latent_matrix(int N,
                                                 const Eigen::MatrixXd& psi0_mat,
                                                 const Eigen::MatrixXd* psi_nn_mat,
                                                 const Eigen::MatrixXd& u_mat,
                                                 const Eigen::VectorXd& std_vec,
                                                 const Eigen::VectorXd* sigma_res_vec,
                                                 const Eigen::VectorXd* sigma_dir_vec,
                                                 int* out_n_lat = nullptr) const {
    int q0 = static_cast<int>(psi0_mat.cols());
    int qn = (refine_uses_psi_nn && psi_nn_mat) ? static_cast<int>(psi_nn_mat->cols()) : 0;
    int qu = static_cast<int>(u_mat.cols());
    int qs = (std_vec.size() == N) ? 1 : 0;
    int qsr = (refine_uses_sigma_res && sigma_res_vec && sigma_res_vec->size() == N) ? 1 : 0;
    int qsd = (refine_uses_sigma_dir && sigma_dir_vec && sigma_dir_vec->size() == N) ? 1 : 0;
    int lat_cols = q0 + qn + qu + qs + qsr + qsd;
    if (out_n_lat) *out_n_lat = lat_cols;
    std::vector<double> buf(static_cast<size_t>(N) * static_cast<size_t>(std::max(1, lat_cols)), 0.0);
    if (N <= 0 || lat_cols <= 0) return buf;

    int col = 0;
    auto copy_mat = [&](const Eigen::MatrixXd& M) {
      int mc = static_cast<int>(M.cols());
      for (int j = 0; j < mc; ++j) {
        double* dst = buf.data() + static_cast<size_t>(col) * N;
        std::memcpy(dst, M.col(j).data(), static_cast<size_t>(N) * sizeof(double));
        col++;
      }
    };
    copy_mat(psi0_mat);
    if (qn > 0) copy_mat(*psi_nn_mat);
    copy_mat(u_mat);
    if (qs > 0) {
      double* dst = buf.data() + static_cast<size_t>(col) * N;
      std::memcpy(dst, std_vec.data(), static_cast<size_t>(N) * sizeof(double));
      col++;
    }
    if (qsr > 0) {
      double* dst = buf.data() + static_cast<size_t>(col) * N;
      std::memcpy(dst, sigma_res_vec->data(), static_cast<size_t>(N) * sizeof(double));
      col++;
    }
    if (qsd > 0) {
      double* dst = buf.data() + static_cast<size_t>(col) * N;
      std::memcpy(dst, sigma_dir_vec->data(), static_cast<size_t>(N) * sizeof(double));
      col++;
    }
    return buf;
  }

  EncodedGrid assemble_refine_grid(const EncodedGrid& raw_src_grid,
                                   const std::vector<double>& X_lat,
                                   int N,
                                   DualFeatureGrid& out_spec_opt_fill) const {
    int k_raw = static_cast<int>(refine_raw_cols.size());
    EncodedGrid lat_grid = refine_lat_spec.encode(X_lat.data(), N, refine_lat_cols, true);

    if (&out_spec_opt_fill == &refine_grid_spec && out_spec_opt_fill.n_cols != k_raw + refine_lat_cols) {
      out_spec_opt_fill.cols.resize(k_raw + refine_lat_cols);
      out_spec_opt_fill.n_cols = k_raw + refine_lat_cols;
      out_spec_opt_fill.max_bins = 128;
      out_spec_opt_fill.missing_cols.clear();
      out_spec_opt_fill.hi_card_cols.clear();
      out_spec_opt_fill.discovered_knots.clear();
      out_spec_opt_fill.feat_gain_totals.assign(out_spec_opt_fill.n_cols, 0.0);
      for (int k = 0; k < k_raw; ++k) {
        int rj = refine_raw_cols[k];
        if (rj >= 0 && rj < static_cast<int>(grid_spec.cols.size())) {
          out_spec_opt_fill.cols[k] = grid_spec.cols[rj];
          out_spec_opt_fill.cols[k].is_hi_card_int = false;
          out_spec_opt_fill.cols[k].hi_card_idx = -1;
          out_spec_opt_fill.cols[k].hi_card_keys.clear();
        }
      }
      for (int u = 0; u < refine_lat_cols; ++u) {
        if (u < static_cast<int>(refine_lat_spec.cols.size())) {
          out_spec_opt_fill.cols[k_raw + u] = refine_lat_spec.cols[u];
        }
      }
    }

    EncodedGrid out;
    out.n_rows = N;
    out.n_cols = k_raw + refine_lat_cols;
    out.bins.resize(static_cast<size_t>(N) * static_cast<size_t>(std::max(1, out.n_cols)));
    for (int k = 0; k < k_raw; ++k) {
      int rj = refine_raw_cols[k];
      if (rj >= 0 && rj < raw_src_grid.n_cols) {
        std::memcpy(out.bin_col(k), raw_src_grid.bin_col(rj), static_cast<size_t>(N));
      } else {
        std::fill(out.bin_col(k), out.bin_col(k) + N, kMissingBin);
      }
    }
    if (refine_lat_cols > 0 && lat_grid.n_cols == refine_lat_cols) {
      std::memcpy(out.bin_col(k_raw), lat_grid.bins.data(),
                  static_cast<size_t>(N) * static_cast<size_t>(refine_lat_cols));
    }
    return out;
  }

  Eigen::MatrixXd predict_raw_logits_grid(const EncodedGrid& test_grid, int n_test,
                                          Eigen::VectorXd* out_tree_std = nullptr,
                                          Eigen::VectorXd* out_nn_std = nullptr) const {
    Eigen::MatrixXd eta1 = anchor.predict_eta(test_grid);
    if (cfg.stage == AblationStage::Stage1_SmoothBase) {
      if (out_tree_std) out_tree_std->setZero(n_test);
      if (out_nn_std) out_nn_std->setZero(n_test);
      return eta1;
    }

    if (cfg.stage == AblationStage::Stage2_PlainTrees) {
      Eigen::MatrixXd d_leaf;
      Eigen::VectorXd std_leaf;
      wave1_leaf.predict_delta(test_grid, nullptr, d_leaf, nullptr,
                               out_tree_std ? &std_leaf : nullptr, &eta1);
      if (out_tree_std) {
        *out_tree_std = (cfg.task == TaskType::Regression) ? (std_leaf * wave1_leaf.y_std) : std_leaf;
      }
      if (out_nn_std) out_nn_std->setZero(n_test);
      return eta1 + d_leaf;
    }

    Eigen::MatrixXd psi0 = anchor.extract_latent(test_grid, eta1);
    if (cfg.stage == AblationStage::Stage3_SlopeTrees) {
      Eigen::MatrixXd d_leaf;
      Eigen::VectorXd std_leaf;
      wave1_leaf.predict_delta(test_grid, &psi0, d_leaf, nullptr,
                               out_tree_std ? &std_leaf : nullptr, &eta1);
      if (out_tree_std) {
        *out_tree_std = (cfg.task == TaskType::Regression) ? (std_leaf * wave1_leaf.y_std) : std_leaf;
      }
      if (out_nn_std) out_nn_std->setZero(n_test);
      return eta1 + d_leaf;
    }

    if (cfg.stage == AblationStage::Stage4_ResidualMLP) {
      Eigen::MatrixXd d_leaf, u_leaf;
      Eigen::VectorXd std_leaf;
      const bool need_tr = trunk.active_model && (s3_dir_blend < 1.0 - 1e-12);
      const bool need_dir = direct_trunk.active_model && (s3_dir_blend > 1e-12);
      wave1_leaf.predict_delta(test_grid, &psi0, d_leaf,
                               need_tr ? &u_leaf : nullptr,
                               (need_tr || out_tree_std != nullptr) ? &std_leaf : nullptr, &eta1);
      if (out_tree_std) {
        *out_tree_std = (cfg.task == TaskType::Regression) ? (std_leaf * wave1_leaf.y_std) : std_leaf;
      }
      Eigen::MatrixXd eta_s2 = eta1 + d_leaf;
      if (std::abs(s2_align_scale - 1.0) > 1e-9) eta_s2 *= s2_align_scale;
      Eigen::MatrixXd eta_res = eta_s2;
      Eigen::VectorXd sig_res, sig_dir;
      if (need_tr) {
        Eigen::MatrixXd tree_delta_s3 = eta_s2 - eta1;
        Eigen::MatrixXd d_trunk;
        trunk.predict_delta(test_grid, u_leaf, tree_delta_s3, std_leaf, d_trunk, nullptr,
                            out_nn_std ? &sig_res : nullptr);
        eta_res += d_trunk;
      }
      if (!need_dir) {
        if (out_nn_std) {
          *out_nn_std = need_tr ? sig_res : Eigen::VectorXd::Zero(n_test);
        }
        return eta_res;
      }
      Eigen::MatrixXd empty_m, d_dir;
      Eigen::VectorXd empty_v;
      direct_trunk.predict_delta(test_grid, empty_m, Eigen::MatrixXd::Zero(n_test, out_dim),
                                 empty_v, d_dir, nullptr, out_nn_std ? &sig_dir : nullptr);
      Eigen::MatrixXd eta_dir = build_prior_eta_mat(n_test) + d_dir;
      if (out_nn_std) {
        if (s3_dir_blend >= 1.0 - 1e-12 || !need_tr) *out_nn_std = sig_dir;
        else *out_nn_std = (1.0 - s3_dir_blend) * sig_res + s3_dir_blend * sig_dir;
      }
      if (s3_dir_blend >= 1.0 - 1e-12) return eta_dir;
      return (1.0 - s3_dir_blend) * eta_res + s3_dir_blend * eta_dir;
    }

    // Step 4: Full Blend — skip zero-weight / inactive components
    const bool run_w2 = (wave2_rounds > 0 && refine_n_cols > 0) &&
                        (!use_consolidation || std::abs(cons_w[5]) > 1e-12);
    const bool need_psi_nn_res = run_w2 && (refine_psi_nn_src == 1);
    const bool need_psi_nn_dir = run_w2 && (refine_psi_nn_src == 2);
    const bool need_sig_res = (run_w2 && refine_uses_sigma_res) ||
                              (out_nn_std != nullptr && trunk.active_model && (!use_consolidation || cons_w[2] > 1e-12));
    const bool need_sig_dir = (run_w2 && refine_uses_sigma_dir) ||
                              (out_nn_std != nullptr && direct_trunk.active_model && (!use_consolidation || cons_w[3] > 1e-12));
    const bool need_trunk = trunk.active_model &&
                            (!use_consolidation || std::abs(cons_w[2]) > 1e-12 ||
                             (cons_gate_src == 2 && std::abs(cons_w_gate) > 1e-12) ||
                             need_psi_nn_res || need_sig_res);
    const bool need_dir_trunk = direct_trunk.active_model &&
                                (!use_consolidation || std::abs(cons_w[3]) > 1e-12 ||
                                 (cons_gate_src == 3 && std::abs(cons_w_gate) > 1e-12) ||
                                 need_psi_nn_dir || need_sig_dir);
    const bool need_obv = (wave1_obv_rounds > 0) &&
                          (!use_consolidation || std::abs(cons_w[4]) > 1e-12);
    const bool need_u_leaf = need_trunk || run_w2;
    const bool need_std_leaf = need_trunk || run_w2 || (use_consolidation && std::abs(cons_w_gate) > 1e-12) || (out_tree_std != nullptr);

    Eigen::MatrixXd d_leaf, u_leaf;
    Eigen::VectorXd std_leaf;
    wave1_leaf.predict_delta(test_grid, &psi0, d_leaf,
                             need_u_leaf ? &u_leaf : nullptr,
                             need_std_leaf ? &std_leaf : nullptr, &eta1);
    if (out_tree_std) {
      *out_tree_std = (cfg.task == TaskType::Regression) ? (std_leaf * wave1_leaf.y_std) : std_leaf;
    }
    Eigen::MatrixXd eta_s2 = eta1 + d_leaf;
    if (std::abs(s2_align_scale - 1.0) > 1e-9) eta_s2 *= s2_align_scale;
    Eigen::MatrixXd d_leaf_net = eta_s2 - eta1;

    Eigen::MatrixXd d_res_nn, psi_nn_res;
    Eigen::VectorXd sig_res;
    if (need_trunk) {
      trunk.predict_delta(test_grid, u_leaf, d_leaf_net, std_leaf, d_res_nn,
                          need_psi_nn_res ? &psi_nn_res : nullptr,
                          need_sig_res ? &sig_res : nullptr);
    } else {
      d_res_nn = Eigen::MatrixXd::Zero(n_test, out_dim);
    }

    Eigen::MatrixXd d_dir_nn, psi_nn_dir;
    Eigen::VectorXd sig_dir;
    if (need_dir_trunk) {
      Eigen::MatrixXd empty_m, d_dir_raw;
      Eigen::VectorXd empty_v;
      direct_trunk.predict_delta(test_grid, empty_m, Eigen::MatrixXd::Zero(n_test, out_dim),
                                 empty_v, d_dir_raw,
                                 need_psi_nn_dir ? &psi_nn_dir : nullptr,
                                 need_sig_dir ? &sig_dir : nullptr);
      d_dir_nn = (build_prior_eta_mat(n_test) + d_dir_raw) - eta_s2;
    } else {
      d_dir_nn = Eigen::MatrixXd::Zero(n_test, out_dim);
    }

    if (out_nn_std) {
      double w_r = (trunk.active_model && sig_res.size() == n_test) ? (use_consolidation ? std::max(0.0, cons_w[2]) : (1.0 - s3_dir_blend)) : 0.0;
      double w_d = (direct_trunk.active_model && sig_dir.size() == n_test) ? (use_consolidation ? std::max(0.0, cons_w[3]) : s3_dir_blend) : 0.0;
      double w_sum = w_r + w_d;
      if (w_sum > 1e-12) {
        *out_nn_std = Eigen::VectorXd::Zero(n_test);
        if (w_r > 1e-12) out_nn_std->noalias() += (w_r / w_sum) * sig_res;
        if (w_d > 1e-12) out_nn_std->noalias() += (w_d / w_sum) * sig_dir;
      } else {
        out_nn_std->setZero(n_test);
      }
    }

    Eigen::MatrixXd d_obv_rel;
    if (need_obv) {
      Eigen::MatrixXd d_obv_raw;
      wave1_obv.predict_delta(test_grid, nullptr, d_obv_raw, nullptr, nullptr, &eta1);
      d_obv_rel = (eta1 + d_obv_raw) - eta_s2;
    } else {
      d_obv_rel = Eigen::MatrixXd::Zero(n_test, out_dim);
    }

    Eigen::MatrixXd d_w2;
    if (run_w2) {
      const Eigen::MatrixXd* psi_nn_ptr = (refine_psi_nn_src == 1)
                                              ? &psi_nn_res
                                              : ((refine_psi_nn_src == 2) ? &psi_nn_dir : nullptr);
      const Eigen::MatrixXd* psi_w2 = psi_nn_ptr ? psi_nn_ptr : &psi0;
      std::vector<double> X_lat_te = build_refine_latent_matrix(
          n_test, psi0, psi_nn_ptr, u_leaf, std_leaf,
          (run_w2 && refine_uses_sigma_res) ? &sig_res : nullptr,
          (run_w2 && refine_uses_sigma_dir) ? &sig_dir : nullptr);
      DualFeatureGrid dummy_spec_unused;
      EncodedGrid refine_test_grid = assemble_refine_grid(test_grid, X_lat_te, n_test, dummy_spec_unused);
      wave2_latent.predict_delta(refine_test_grid, psi_w2, d_w2, nullptr, nullptr);
    } else {
      d_w2 = Eigen::MatrixXd::Zero(n_test, out_dim);
    }

    Eigen::MatrixXd eta_out = cons_w[0] * eta1 + cons_w[1] * d_leaf_net + cons_w[2] * d_res_nn +
                              cons_w[3] * d_dir_nn + cons_w[4] * d_obv_rel + cons_w[5] * d_w2;
    if (use_consolidation && std::abs(cons_w_gate) > 1e-9 && std_leaf.size() == n_test) {
      Eigen::VectorXd u_gate = compute_uncertainty_gate(std_leaf);
      const Eigen::MatrixXd& gate_src = (cons_gate_src == 3) ? d_dir_nn : d_res_nn;
      for (int c = 0; c < out_dim; ++c) {
        eta_out.col(c).array() += cons_w_gate * u_gate.array() * gate_src.col(c).array();
      }
    }
    if (use_consolidation && (cfg.task == TaskType::Regression || cfg.task == TaskType::Binary)) {
      eta_out.array() += cons_bias;
    }
    return eta_out;
  }

  Eigen::MatrixXd predict_raw_logits(const double* X_test_col_major, int n_test, int d_cols,
                                     Eigen::VectorXd* out_tree_std = nullptr,
                                     Eigen::VectorXd* out_nn_std = nullptr) const {
    if (!is_fitted || n_features <= 0) {
      throw std::runtime_error("TabWeaveModel must be fitted before predict()");
    }
    if (n_test <= 0) {
      if (out_tree_std) out_tree_std->resize(0);
      if (out_nn_std) out_nn_std->resize(0);
      return Eigen::MatrixXd(0, out_dim);
    }
    if (!X_test_col_major || d_cols != n_features) {
      throw std::invalid_argument("X_test is null or d_cols does not match fitted model features");
    }
    math::OmpThreadsGuard omp_guard(cfg.n_threads);
    constexpr int kTestChunk = 32768;
    if (n_test <= kTestChunk) {
      EncodedGrid test_grid = grid_spec.encode(X_test_col_major, n_test, d_cols, false);
      return predict_raw_logits_grid(test_grid, n_test, out_tree_std, out_nn_std);
    }

    Eigen::MatrixXd out(n_test, out_dim);
    if (out_tree_std) out_tree_std->resize(n_test);
    if (out_nn_std) out_nn_std->resize(n_test);
    for (int off = 0; off < n_test; off += kTestChunk) {
      int len = std::min(kTestChunk, n_test - off);
      EncodedGrid chunk_grid = grid_spec.encode_chunk(X_test_col_major, n_test, off, len, d_cols, false);
      Eigen::VectorXd cts, cns;
      Eigen::MatrixXd chunk_eta = predict_raw_logits_grid(
          chunk_grid, len, out_tree_std ? &cts : nullptr, out_nn_std ? &cns : nullptr);
      for (int c = 0; c < out_dim; ++c) {
        std::memcpy(out.col(c).data() + off, chunk_eta.col(c).data(), static_cast<size_t>(len) * sizeof(double));
      }
      if (out_tree_std && cts.size() == len) {
        std::memcpy(out_tree_std->data() + off, cts.data(), static_cast<size_t>(len) * sizeof(double));
      }
      if (out_nn_std && cns.size() == len) {
        std::memcpy(out_nn_std->data() + off, cns.data(), static_cast<size_t>(len) * sizeof(double));
      }
    }
    return out;
  }

  Eigen::VectorXd compute_uncertainty_gate(const Eigen::VectorXd& t_std) const {
    int n = static_cast<int>(t_std.size());
    Eigen::VectorXd u(n);
    for (int i = 0; i < n; ++i) {
      u(i) = std::tanh((t_std(i) - tree_std_mean) * tree_std_inv_sd);
    }
    return u;
  }

  void calibrate_temperature(int n_train, const double* y_train,
                             const Eigen::MatrixXd& final_oob_eta,
                             const char* tname,
                             const double* sample_weight = nullptr,
                             bool temp_scale_only = false) {
    temp_scale = 1.0;
    use_beta_cal = false;
    cal_beta_a = 1.0;
    cal_beta_b = 1.0;
    cal_bias.assign(out_dim, 0.0);
    if (!cfg.use_ts_refinement || cfg.task == TaskType::Regression || n_train < 40) return;

    if (temp_scale_only) {
      constexpr int kFolds = 5;
      std::vector<int> folds = math::make_stratified_folds(y_train, cfg.task, n_train, kFolds,
                                                           static_cast<uint64_t>(cfg.seed + 919));
      std::vector<std::vector<int>> tr_r(kFolds), va_r(kFolds);
      for (int i = 0; i < n_train; ++i) {
        int rf = folds[i];
        va_r[rf].push_back(i);
        for (int f = 0; f < kFolds; ++f) {
          if (f != rf) tr_r[f].push_back(i);
        }
      }
      Eigen::MatrixXd cv_eta(n_train, out_dim);
      std::vector<double> dummy_bias;
      for (int f = 0; f < kFolds; ++f) {
        double bf = 1.0;
        math::fit_affine_calibration_on_rows(cfg.task, n_train, out_dim, final_oob_eta.data(), y_train,
                                             tr_r[f], false, bf, dummy_bias, sample_weight);
        bf = std::clamp(bf, 0.25, 4.0);
        for (int r : va_r[f]) {
          for (int c = 0; c < out_dim; ++c) cv_eta(r, c) = bf * final_oob_eta(r, c);
        }
      }
      double raw_l = math::compute_task_loss_from_eta(cfg.task, n_train, out_dim, final_oob_eta.data(), y_train, sample_weight);
      double cal_l = math::compute_task_loss_from_eta(cfg.task, n_train, out_dim, cv_eta.data(), y_train, sample_weight);
      math::PairedOOFResult pr = math::eval_paired_oof_improvement(
          cfg.task, n_train, out_dim, final_oob_eta.data(), cv_eta.data(), y_train, 1.0, 1.0, sample_weight);
      if (std::isfinite(cal_l) && pr.mean_d > 0.0 && pr.t_stat > 1.28) {
        std::vector<int> all_rows(n_train);
        std::iota(all_rows.begin(), all_rows.end(), 0);
        double b_all = 1.0;
        math::fit_affine_calibration_on_rows(cfg.task, n_train, out_dim, final_oob_eta.data(), y_train,
                                             all_rows, false, b_all, dummy_bias, sample_weight);
        temp_scale = std::clamp(b_all, 0.25, 4.0);
      } else {
        cal_l = raw_l;
      }
      if (cfg.verbose >= 1) {
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Calibration (TempScale [ExtVal]) | T=%.3f (scale=%.3f) | CV ExtVal %s: %.4f -> %.4f\n",
                       tname, 1.0 / temp_scale, temp_scale,
                       math::loss_metric_name(cfg.task, false), raw_l, cal_l);
      }
      return;
    }

    math::AffineCalibrationResult cal = math::fit_cv_affine_calibration(
        cfg.task, n_train, out_dim, final_oob_eta.data(), y_train, cfg.seed, sample_weight);
    temp_scale = cal.accepted ? cal.beta : 1.0;
    use_beta_cal = cal.accepted && cal.beta_cal_used && (cfg.task == TaskType::Binary);
    cal_beta_a = use_beta_cal ? cal.beta_a : 1.0;
    cal_beta_b = use_beta_cal ? cal.beta_b : 1.0;
    if (cal.accepted && static_cast<int>(cal.bias.size()) == out_dim) {
      cal_bias = cal.bias;
    }

    if (cfg.verbose >= 1) {
      if (use_beta_cal) {
        double c_b = cal_bias.empty() ? 0.0 : cal_bias[0];
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Calibration (BetaCal) | a=%.3f, b=%.3f, c=%+.3f | CV OOB %s: %.4f -> %.4f\n",
                       tname, cal_beta_a, cal_beta_b, c_b,
                       math::loss_metric_name(cfg.task, false), cal.raw_cv_loss, cal.cal_cv_loss);
      } else {
        double disp_T = 1.0 / temp_scale;
        const char* mode_str = cal.affine_used ? "AffineTS" : "TempScale";
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Calibration (%s) | T=%.3f (scale=%.3f) | CV OOB %s: %.4f -> %.4f\n",
                       tname, mode_str, disp_T, temp_scale,
                       math::loss_metric_name(cfg.task, false), cal.raw_cv_loss, cal.cal_cv_loss);
      }
    }
  }

  void fit_consolidation(int N, const double* y_raw,
                         const Eigen::MatrixXd& d0_base,
                         const Eigen::MatrixXd& d1_trees,
                         const Eigen::MatrixXd& d2_res_nn,
                         const Eigen::MatrixXd& d3_dir_nn,
                         const Eigen::MatrixXd& d4_obv,
                         const Eigen::MatrixXd& d5_reftrees,
                         double s3_dir_blend_prior,
                         const Eigen::VectorXd& train_tree_std,
                         Eigen::MatrixXd* out_cons_oob_eta = nullptr,
                         const double* sample_weight = nullptr,
                         bool conservative_ext_val = false) {
    use_consolidation = true;
    cons_bias = 0.0;
    cons_w[0] = 1.0; cons_w[1] = 1.0;
    cons_w[2] = 1.0 - s3_dir_blend_prior; cons_w[3] = s3_dir_blend_prior;
    cons_w[4] = 0.0; cons_w[5] = 1.0;
    cons_w_gate = 0.0;
    cons_gate_src = 2;
    tree_std_mean = 0.0;
    tree_std_inv_sd = 1.0;
    const int min_cons_n = cfg.surrogate_mode ? 16 : 40;
    if (N < min_cons_n) {
      use_consolidation = false;
      if (out_cons_oob_eta) {
        *out_cons_oob_eta = d0_base + d1_trees + cons_w[2] * d2_res_nn +
                            cons_w[3] * d3_dir_nn + d5_reftrees;
      }
      return;
    }

    const Eigen::MatrixXd* base_comps[6] = {&d0_base, &d1_trees, &d2_res_nn, &d3_dir_nn, &d4_obv, &d5_reftrees};
    bool base_active[6] = {};
    for (int m = 0; m < 6; ++m) {
      base_active[m] = (base_comps[m]->rows() == N && base_comps[m]->cols() == out_dim && base_comps[m]->size() > 0) &&
                       (base_comps[m]->cwiseAbs().maxCoeff() > 1e-12);
    }
    cons_gate_src = (base_active[3] && (!base_active[2] || s3_dir_blend_prior >= 0.5)) ? 3 : 2;

    // Fit row-wise uncertainty gate standardization from SlopeTrees inter-fold spread
    Eigen::MatrixXd d6_gate = Eigen::MatrixXd::Zero(N, out_dim);
    if (train_tree_std.size() == N) {
      tree_std_mean = train_tree_std.mean();
      double ss = (train_tree_std.array() - tree_std_mean).square().sum();
      double sd = (N > 1) ? std::sqrt(ss / static_cast<double>(N - 1)) : 1.0;
      tree_std_inv_sd = (sd > 1e-6 && std::isfinite(sd)) ? (1.0 / sd) : 1.0;
      Eigen::VectorXd u_gate = compute_uncertainty_gate(train_tree_std);
      const Eigen::MatrixXd& gate_src_mat = (cons_gate_src == 3) ? d3_dir_nn : d2_res_nn;
      if (gate_src_mat.rows() == N && gate_src_mat.cols() == out_dim) {
        for (int c = 0; c < out_dim; ++c) {
          for (int i = 0; i < N; ++i) d6_gate(i, c) = u_gate(i) * gate_src_mat(i, c);
        }
      }
    }

    const Eigen::MatrixXd* comps[7] = {&d0_base, &d1_trees, &d2_res_nn, &d3_dir_nn, &d4_obv, &d5_reftrees, &d6_gate};
    bool comp_active[7] = {};
    for (int m = 0; m < 7; ++m) {
      comp_active[m] = (comps[m]->rows() == N && comps[m]->cols() == out_dim && comps[m]->size() > 0) &&
                       (comps[m]->cwiseAbs().maxCoeff() > 1e-12);
    }

    double y_m = (cfg.task == TaskType::Regression) ? anchor.y_mean : 0.0;
    double y_s = (cfg.task == TaskType::Regression) ? anchor.y_std : 1.0;

    std::vector<double> y_norm(N, 0.0);
    if (cfg.task == TaskType::Regression) {
      for (int i = 0; i < N; ++i) y_norm[i] = (y_raw[i] - y_m) / y_s;
    } else {
      for (int i = 0; i < N; ++i) y_norm[i] = y_raw[i];
    }

    const bool use_ts = (cfg.use_ts_refinement && cfg.task != TaskType::Regression);
    math::TSRefContext ts_ctx;
    if (use_ts) {
      ts_ctx.init(cfg.task, N, out_dim, y_norm.data(), 1.0, sample_weight);
    }
    auto eval_loss_beta = [&](const double* eta_ptr, double* out_beta) -> double {
      if (out_beta) *out_beta = 1.0;
      if (use_ts) {
        return math::compute_ts_refinement(cfg.task, N, out_dim, eta_ptr, y_norm.data(), 1.0, out_beta, &ts_ctx, nullptr, nullptr, sample_weight);
      }
      return math::compute_task_loss_from_eta(cfg.task, N, out_dim, eta_ptr, y_norm.data(), sample_weight);
    };

    // Step-3-anchored convex prior search via unified multiplicity-guarded paired-t OOF gate (F5 + F7 + v2)
    const double w0_act = comp_active[0] ? 1.0 : 0.0;
    const double w1_act = comp_active[1] ? 1.0 : 0.0;
    const double s3_d_eff = comp_active[3] ? std::clamp(s3_dir_blend_prior, 0.0, 1.0) : 0.0;
    const double s3_r_eff = comp_active[2] ? (1.0 - s3_d_eff) : 0.0;
    double w_prior[6] = {w0_act, w1_act, s3_r_eff, s3_d_eff, 0.0, 0.0};
    auto make_prefix_ep = [&](const double wp[6]) -> Eigen::MatrixXd {
      Eigen::MatrixXd ep = wp[0] * d0_base + wp[1] * d1_trees + wp[2] * d2_res_nn +
                           wp[3] * d3_dir_nn + wp[4] * d4_obv + wp[5] * d5_reftrees;
      if (cfg.task == TaskType::Regression) ep = (ep.array() - y_m) / y_s;
      return ep;
    };
    Eigen::MatrixXd base_ep = make_prefix_ep(w_prior);
    double base_beta = 1.0;
    double base_loss = eval_loss_beta(base_ep.data(), &base_beta);
    Eigen::MatrixXd best_ep = base_ep;
    double best_beta = base_beta;
    double best_cv_loss = base_loss;

    const double prior_t_min = ((N < 600) ? 1.65 : ((N < 2000) ? 1.45 : ((N < 10000) ? 1.35 : 1.25))) +
                               (conservative_ext_val ? 0.35 : 0.0);
    const double min_rel_imp = std::max(1e-12, 1e-5 * std::abs(base_loss));
    auto try_prior_cand = [&](const double cand_w[6], double extra_t = 0.0) {
      Eigen::MatrixXd cand_ep = make_prefix_ep(cand_w);
      double cand_beta = 1.0;
      double lc = eval_loss_beta(cand_ep.data(), &cand_beta);
      if (!std::isfinite(lc) || lc >= best_cv_loss - min_rel_imp) return;
      math::PairedOOFResult pr_vs_base = math::eval_paired_oof_improvement(
          cfg.task, N, out_dim, base_ep.data(), cand_ep.data(), y_norm.data(),
          base_beta, cand_beta, sample_weight);
      if (pr_vs_base.mean_d > 0.0 && pr_vs_base.t_stat > prior_t_min + extra_t) {
        best_cv_loss = lc;
        best_beta = cand_beta;
        best_ep = std::move(cand_ep);
        for (int m = 2; m < 6; ++m) w_prior[m] = cand_w[m];
      }
    };

    const double w_dir_grid[5] = {0.0, 0.25, 0.50, 0.75, 1.00};
    const double w_obv_grid[5] = {0.0, 0.20, 0.40, 0.65, 0.90};
    for (int m_res = 0; m_res <= 1; ++m_res) {
      if (m_res && !comp_active[2]) continue;
      for (int m_ref = 0; m_ref <= 1; ++m_ref) {
        if (m_ref && (!comp_active[5] || conservative_ext_val)) continue;
        for (int id = 0; id < 5; ++id) {
          if (id > 0 && !comp_active[3]) continue;
          double wd_c = w_dir_grid[id];
          double wr_c = (m_res && id > 0) ? (1.0 - wd_c) : (m_res ? 1.0 : 0.0);
          for (int io = 0; io < 5; ++io) {
            if (io > 0 && !comp_active[4]) continue;
            if (io > 0 && m_res == 0 && wd_c + w_obv_grid[io] > 1.05) continue;
            if (conservative_ext_val && (wr_c + wd_c + w_obv_grid[io] > 1.001)) continue;
            double cand_w[6] = {w_prior[0], w_prior[1], wr_c, wd_c, w_obv_grid[io], m_ref ? 1.0 : 0.0};
            bool is_pure_corner = comp_active[1] && !m_res &&
                                  ((wd_c >= 0.999 && io == 0) || (w_obv_grid[io] >= 0.899 && id == 0));
            try_prior_cand(cand_w, is_pure_corner ? 0.25 : 0.0);
          }
        }
      }
    }
    if (comp_active[4]) {
      double p2_w[6] = {w_prior[0], w_prior[1], 0.0, 0.0, 1.0, 0.0};
      try_prior_cand(p2_w, comp_active[1] ? 0.25 : 0.0);
    }
    if (s3_dir_blend_prior > 1e-6 && comp_active[3] && (!comp_active[2] || s3_dir_blend_prior >= 0.10)) {
      double cand_w[6] = {w_prior[0], w_prior[1],
                          comp_active[2] ? (1.0 - s3_dir_blend_prior) : 0.0,
                          s3_dir_blend_prior, conservative_ext_val ? 0.0 : w_prior[4],
                          conservative_ext_val ? 0.0 : w_prior[5]};
      try_prior_cand(cand_w);
    }
    if (conservative_ext_val && comp_active[5]) {
      double cand_w[6] = {w_prior[0], w_prior[1],
                          comp_active[2] ? (1.0 - s3_dir_blend_prior) : 0.0,
                          comp_active[3] ? s3_dir_blend_prior : 0.0, 0.0, 1.0};
      try_prior_cand(cand_w);
    }

    for (int m = 0; m < 6; ++m) cons_w[m] = w_prior[m];
    if (conservative_ext_val) {
      if (out_cons_oob_eta) {
        if (cfg.task == TaskType::Regression) {
          *out_cons_oob_eta = best_ep.array() * y_s + y_m;
        } else {
          *out_cons_oob_eta = std::move(best_ep);
        }
      }
      return;
    }

    const int K_cv = 5;
    std::vector<int> fold_of = math::make_stratified_folds(
        y_norm.data(), cfg.task, N, K_cv, static_cast<uint64_t>(cfg.seed + 1301));
    std::vector<std::vector<int>> tr_r(K_cv), va_r(K_cv);
    for (int i = 0; i < N; ++i) {
      int rf = fold_of[i];
      va_r[rf].push_back(i);
      for (int f = 0; f < K_cv; ++f) {
        if (f != rf) tr_r[f].push_back(i);
      }
    }

    const double pen_grid[4] = {1.0, 4.0, 16.0, 64.0};
    const double qp_t_min = (N < 600) ? 2.00 : ((N < 2000) ? 1.65 : ((N < 10000) ? 1.45 : 1.28));
    const double b_lo = (cfg.task == TaskType::Regression) ? -1.0 : ((cfg.task == TaskType::Binary) ? -2.0 : 0.0);
    const double b_hi = (cfg.task == TaskType::Regression) ? 1.0 : ((cfg.task == TaskType::Binary) ? 2.0 : 0.0);
    const double w_hi = 2.0;
    const double g_lim = 0.45;
    const double lo[8] = {b_lo, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -g_lim};
    const double hi[8] = {b_hi, w_hi, w_hi, w_hi, w_hi, w_hi, w_hi, g_lim};

    auto solve_reg_from_gram = [&](const Eigen::Matrix<double, 8, 8>& H_base,
                                   const Eigen::Matrix<double, 8, 1>& g_base,
                                   double nr_d, double pen_rel,
                                   double& out_b, double out_w[6], double& out_gate) {
      out_b = 0.0;
      for (int m = 0; m < 6; ++m) out_w[m] = w_prior[m];
      out_gate = 0.0;
      if (nr_d < 10.0) return;

      double w[8] = {0.0, w_prior[0], w_prior[1], w_prior[2], w_prior[3], w_prior[4], w_prior[5], 0.0};
      const double denom_n = std::sqrt(std::max(16.0, nr_d));
      Eigen::Matrix<double, 8, 8> H_mat = H_base;
      double lam0 = pen_rel * std::max(H_base(0, 0), 1e-4 * nr_d) / denom_n;
      H_mat(0, 0) += 0.05 * lam0;
      for (int a = 1; a <= 6; ++a) {
        double lam_a = pen_rel * std::max(H_base(a, a), 1e-4 * nr_d) / denom_n;
        H_mat(a, a) += lam_a;
      }
      double lam7 = pen_rel * std::max(H_base(7, 7), 1e-4 * nr_d) / denom_n;
      H_mat(7, 7) += 2.0 * lam7;

      Eigen::Matrix<double, 8, 1> g_vec;
      for (int it = 0; it < 10; ++it) {
        Eigen::Matrix<double, 8, 1> w_eig;
        for (int a = 0; a < 8; ++a) w_eig(a) = w[a];
        g_vec = H_base * w_eig - g_base;
        g_vec(0) += 0.05 * lam0 * w[0];
        for (int a = 1; a <= 6; ++a) {
          double lam_a = pen_rel * std::max(H_base(a, a), 1e-4 * nr_d) / denom_n;
          g_vec(a) += lam_a * (w[a] - w_prior[a - 1]);
        }
        g_vec(7) += 2.0 * lam7 * w[7];

        double w_new[8];
        math::solve_box_qp(8, H_mat.data(), g_vec.data(), w, lo, hi, w_new, 24);
        double step_sq = 0.0;
        for (int a = 0; a < 8; ++a) {
          double d = w_new[a] - w[a];
          step_sq += d * d;
          w[a] = w_new[a];
        }
        if (step_sq < 1e-8) break;
      }
      out_b = w[0] * y_s + (1.0 - w[1]) * y_m;
      for (int m = 0; m < 6; ++m) out_w[m] = w[m + 1];
      out_gate = w[7];
    };

    auto solve_cls_fold = [&](const std::vector<int>& rows, double pen_rel, bool allow_block_par,
                              double& out_b, double out_w[6], double& out_gate) {
      out_b = 0.0;
      for (int m = 0; m < 6; ++m) out_w[m] = w_prior[m];
      out_gate = 0.0;
      int nr = static_cast<int>(rows.size());
      if (nr < 10) return;

      double w[8] = {0.0, w_prior[0], w_prior[1], w_prior[2], w_prior[3], w_prior[4], w_prior[5], 0.0};
      constexpr int kBlk = 8192;
      const int n_blk = (nr + kBlk - 1) / kBlk;
      const bool par_blk = allow_block_par && (nr >= 16384) && (n_blk >= 2);
      const double denom_n = std::sqrt(std::max(16.0, static_cast<double>(nr)));

      for (int it = 0; it < 10; ++it) {
        std::vector<Eigen::Matrix<double, 8, 8>> blk_H(n_blk, Eigen::Matrix<double, 8, 8>::Zero());
        std::vector<Eigen::Matrix<double, 8, 1>> blk_g(n_blk, Eigen::Matrix<double, 8, 1>::Zero());
        std::vector<double> blk_sh(n_blk, 0.0);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (par_blk)
#endif
        for (int bi = 0; bi < n_blk; ++bi) {
          int k0 = bi * kBlk;
          int k1 = std::min(nr, k0 + kBlk);
          Eigen::Matrix<double, 8, 8> Hb = Eigen::Matrix<double, 8, 8>::Zero();
          Eigen::Matrix<double, 8, 1> gb = Eigen::Matrix<double, 8, 1>::Zero();
          double sh = 0.0;
          std::vector<double> e_row(out_dim), p_row(out_dim);

          for (int k = k0; k < k1; ++k) {
            int idx = rows[k];
            double wi = sample_weight ? sample_weight[idx] : 1.0;
            if (cfg.task == TaskType::Multiclass) {
              double max_e = -std::numeric_limits<double>::infinity();
              for (int c = 0; c < out_dim; ++c) {
                double ev = 0.0;
                for (int m = 0; m < 7; ++m) {
                  if (comp_active[m]) ev += w[m + 1] * (*comps[m])(idx, c);
                }
                e_row[c] = ev;
                if (ev > max_e) max_e = ev;
              }
              double se = 0.0;
              for (int c = 0; c < out_dim; ++c) {
                p_row[c] = std::exp(std::clamp(e_row[c] - max_e, -60.0, 0.0));
                se += p_row[c];
              }
              int cls = std::clamp(static_cast<int>(std::llround(y_norm[idx])), 0, out_dim - 1);
              double p_dot[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
              for (int c = 0; c < out_dim; ++c) {
                double pc = p_row[c] / std::max(1e-30, se);
                p_row[c] = pc;
                sh += wi * std::max(pc * (1.0 - pc), 1e-4);
                for (int m = 0; m < 7; ++m) {
                  if (comp_active[m]) p_dot[m + 1] += pc * (*comps[m])(idx, c);
                }
              }
              for (int c = 0; c < out_dim; ++c) {
                double pc = p_row[c];
                double gc = wi * (pc - ((c == cls) ? 1.0 : 0.0));
                double feat[8] = {0.0,
                                  (*comps[0])(idx, c), (*comps[1])(idx, c),
                                  (*comps[2])(idx, c), (*comps[3])(idx, c),
                                  (*comps[4])(idx, c), (*comps[5])(idx, c),
                                  (*comps[6])(idx, c)};
                for (int a = 1; a < 8; ++a) {
                  if (!comp_active[a - 1]) continue;
                  gb(a) += gc * feat[a];
                  double fa_c = feat[a] - p_dot[a];
                  for (int b = a; b < 8; ++b) {
                    if (!comp_active[b - 1]) continue;
                    double hv = wi * pc * fa_c * (feat[b] - p_dot[b]);
                    Hb(a, b) += hv;
                    if (a != b) Hb(b, a) += hv;
                  }
                }
              }
            } else {
              double x[8] = {1.0,
                             (*comps[0])(idx, 0), (*comps[1])(idx, 0),
                             (*comps[2])(idx, 0), (*comps[3])(idx, 0),
                             (*comps[4])(idx, 0), (*comps[5])(idx, 0),
                             (*comps[6])(idx, 0)};
              double eta = w[0];
              for (int a = 1; a < 8; ++a) {
                if (comp_active[a - 1]) eta += w[a] * x[a];
              }
              double e = std::clamp(eta, -25.0, 25.0);
              double p = 1.0 / (1.0 + std::exp(-e));
              double gi = wi * (p - y_norm[idx]);
              double hi_val = wi * std::max(p * (1.0 - p), 1e-4);
              sh += hi_val;
              for (int a = 0; a < 8; ++a) {
                if (a > 0 && !comp_active[a - 1]) continue;
                gb(a) += gi * x[a];
                for (int b = a; b < 8; ++b) {
                  if (b > 0 && !comp_active[b - 1]) continue;
                  double hv = hi_val * x[a] * x[b];
                  Hb(a, b) += hv;
                  if (a != b) Hb(b, a) += hv;
                }
              }
            }
          }
          blk_H[bi] = Hb;
          blk_g[bi] = gb;
          blk_sh[bi] = sh;
        }

        Eigen::Matrix<double, 8, 8> H_mat = Eigen::Matrix<double, 8, 8>::Zero();
        Eigen::Matrix<double, 8, 1> g_vec = Eigen::Matrix<double, 8, 1>::Zero();
        double sum_h = 0.0;
        for (int bi = 0; bi < n_blk; ++bi) {
          H_mat += blk_H[bi];
          g_vec += blk_g[bi];
          sum_h += blk_sh[bi];
        }

        double lam_floor = 1e-4 * std::max(1.0, sum_h);
        if (cfg.task == TaskType::Multiclass) {
          H_mat(0, 0) += 1.0;
        } else {
          double lam0 = pen_rel * std::max(H_mat(0, 0), lam_floor) / denom_n;
          H_mat(0, 0) += 0.05 * lam0;
          g_vec(0) += 0.05 * lam0 * w[0];
        }
        for (int a = 1; a <= 6; ++a) {
          double lam_a = pen_rel * std::max(H_mat(a, a), lam_floor) / denom_n;
          H_mat(a, a) += lam_a;
          g_vec(a) += lam_a * (w[a] - w_prior[a - 1]);
        }
        double lam7 = pen_rel * std::max(H_mat(7, 7), lam_floor) / denom_n;
        H_mat(7, 7) += 2.0 * lam7;
        g_vec(7) += 2.0 * lam7 * w[7];

        double w_new[8];
        math::solve_box_qp(8, H_mat.data(), g_vec.data(), w, lo, hi, w_new, 24);
        double step_sq = 0.0;
        for (int a = 0; a < 8; ++a) {
          double d = w_new[a] - w[a];
          step_sq += d * d;
          w[a] = w_new[a];
        }
        if (step_sq < 1e-8) break;
      }

      out_b = w[0];
      for (int m = 0; m < 6; ++m) out_w[m] = w[m + 1];
      out_gate = w[7];
    };

    std::vector<Eigen::MatrixXd> cv_etas(4, Eigen::MatrixXd(N, out_dim));
    const int total_cv = 4 * K_cv;
    double best_pen = -1.0;

    if (cfg.task == TaskType::Regression) {
      std::vector<Eigen::Matrix<double, 8, 8>> H_f(K_cv, Eigen::Matrix<double, 8, 8>::Zero());
      std::vector<Eigen::Matrix<double, 8, 1>> g_f(K_cv, Eigen::Matrix<double, 8, 1>::Zero());
      std::vector<double> w_f(K_cv, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (K_cv >= 2 && N >= 256)
#endif
      for (int f = 0; f < K_cv; ++f) {
        Eigen::Matrix<double, 8, 8> Hf = Eigen::Matrix<double, 8, 8>::Zero();
        Eigen::Matrix<double, 8, 1> gf = Eigen::Matrix<double, 8, 1>::Zero();
        double wf = 0.0;
        for (int idx : va_r[f]) {
          double wi = sample_weight ? sample_weight[idx] : 1.0;
          wf += wi;
          double x[8];
          x[0] = 1.0;
          x[1] = ((*comps[0])(idx, 0) - y_m) / y_s;
          for (int m = 1; m < 7; ++m) x[m + 1] = (*comps[m])(idx, 0) / y_s;
          double yi = y_norm[idx];
          for (int a = 0; a < 8; ++a) {
            gf(a) += wi * yi * x[a];
            for (int b = a; b < 8; ++b) {
              double hv = wi * x[a] * x[b];
              Hf(a, b) += hv;
              if (a != b) Hf(b, a) += hv;
            }
          }
        }
        H_f[f] = Hf;
        g_f[f] = gf;
        w_f[f] = wf;
      }
      Eigen::Matrix<double, 8, 8> H_tot = Eigen::Matrix<double, 8, 8>::Zero();
      Eigen::Matrix<double, 8, 1> g_tot = Eigen::Matrix<double, 8, 1>::Zero();
      double w_tot = 0.0;
      for (int f = 0; f < K_cv; ++f) {
        H_tot += H_f[f];
        g_tot += g_f[f];
        w_tot += w_f[f];
      }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (total_cv >= 4 && N >= 256)
#endif
      for (int pf = 0; pf < total_cv; ++pf) {
        int pi = pf / K_cv;
        int f = pf % K_cv;
        double fb = 0.0, fg = 0.0, fw[6] = {1, 1, 1, 0, 0, 1};
        double nr_tr = sample_weight ? (w_tot - w_f[f]) : static_cast<double>(tr_r[f].size());
        solve_reg_from_gram(H_tot - H_f[f], g_tot - g_f[f], nr_tr, pen_grid[pi], fb, fw, fg);
        for (int idx : va_r[f]) {
          double ev = fw[0] * (*comps[0])(idx, 0) + fw[1] * (*comps[1])(idx, 0) +
                      fw[2] * (*comps[2])(idx, 0) + fw[3] * (*comps[3])(idx, 0) +
                      fw[4] * (*comps[4])(idx, 0) + fw[5] * (*comps[5])(idx, 0) + fg * (*comps[6])(idx, 0);
          cv_etas[pi](idx, 0) = (ev + fb - y_m) / y_s;
        }
      }

      int best_pi = -1;
      double cur_best_loss = best_cv_loss;
      for (int pi = 0; pi < 4; ++pi) {
        math::PairedOOFResult pr = math::eval_paired_oof_improvement(
            cfg.task, N, 1, best_ep.data(), cv_etas[pi].data(), y_norm.data(), 1.0, 1.0, sample_weight);
        if (std::isfinite(pr.cand_loss) && (pr.cand_loss < cur_best_loss) &&
            (pr.mean_d > 0.0) && (pr.t_stat > qp_t_min)) {
          cur_best_loss = pr.cand_loss;
          best_pi = pi;
        }
      }
      if (best_pi >= 0) {
        best_pen = pen_grid[best_pi];
        solve_reg_from_gram(H_tot, g_tot, sample_weight ? w_tot : static_cast<double>(N), best_pen, cons_bias, cons_w, cons_w_gate);
        if (out_cons_oob_eta) {
          *out_cons_oob_eta = cv_etas[best_pi].array() * y_s + y_m;
        }
        return;
      }
      if (out_cons_oob_eta) {
        *out_cons_oob_eta = best_ep.array() * y_s + y_m;
      }
      return;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (total_cv >= 4 && N >= 256)
#endif
    for (int pf = 0; pf < total_cv; ++pf) {
      int pi = pf / K_cv;
      int f = pf % K_cv;
      double fb = 0.0, fg = 0.0, fw[6] = {1, 1, 1, 0, 0, 1};
      solve_cls_fold(tr_r[f], pen_grid[pi], false, fb, fw, fg);
      for (int idx : va_r[f]) {
        for (int c = 0; c < out_dim; ++c) {
          double ev = fw[0] * (*comps[0])(idx, c) + fw[1] * (*comps[1])(idx, c) +
                      fw[2] * (*comps[2])(idx, c) + fw[3] * (*comps[3])(idx, c) +
                      fw[4] * (*comps[4])(idx, c) + fw[5] * (*comps[5])(idx, c) + fg * (*comps[6])(idx, c);
          if (cfg.task == TaskType::Binary) ev += fb;
          cv_etas[pi](idx, c) = ev;
        }
      }
    }

    int best_pi = -1;
    double cur_best_loss = best_cv_loss;
    for (int pi = 0; pi < 4; ++pi) {
      double cand_beta = 1.0;
      double cv_loss = eval_loss_beta(cv_etas[pi].data(), &cand_beta);
      math::PairedOOFResult pr = math::eval_paired_oof_improvement(
          cfg.task, N, out_dim, best_ep.data(), cv_etas[pi].data(), y_norm.data(),
          best_beta, cand_beta, sample_weight);
      if (std::isfinite(cv_loss) && (cv_loss < cur_best_loss) &&
          (pr.mean_d > 0.0) && (pr.t_stat > qp_t_min)) {
        cur_best_loss = cv_loss;
        best_pi = pi;
      }
    }
    if (best_pi >= 0) best_pen = pen_grid[best_pi];

    if (best_pen > 0.0) {
      std::vector<int> all_rows(N);
      std::iota(all_rows.begin(), all_rows.end(), 0);
      solve_cls_fold(all_rows, best_pen, true, cons_bias, cons_w, cons_w_gate);
      if (out_cons_oob_eta) {
        *out_cons_oob_eta = std::move(cv_etas[best_pi]);
      }
    } else if (out_cons_oob_eta) {
      *out_cons_oob_eta = std::move(best_ep);
    }
  }
};

} // namespace tabweave

#include "serialization.hpp"

namespace tabweave {

inline std::vector<uint8_t> TabWeaveModel::serialize() const {
  return serialize_model(*this);
}

inline TabWeaveModel TabWeaveModel::deserialize(const uint8_t* data, size_t len) {
  return deserialize_model<TabWeaveModel>(data, len);
}

} // namespace tabweave

#endif // TABWEAVE_MODEL_HPP

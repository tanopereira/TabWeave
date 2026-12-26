#ifndef TABWEAVE_MODEL_HPP
#define TABWEAVE_MODEL_HPP

#include "geodesic_transport.hpp"
#include "manifold_graph.hpp"
#include "math_primitives.hpp"
#include "modulated_trunk.hpp"
#include "quantized_grid.hpp"
#include "regime_trees.hpp"
#include "spectral_anchor.hpp"
#include "uncertainty_head.hpp"
#include "weave_icl.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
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
  int active_folds = -1;     // <= 0 evaluates all k_folds; 1..k_folds evaluates prefix folds (multi-fidelity)
  double time_limit_sec = 0.0; // <= 0 = unlimited
  bool surrogate_mode = false;
  int manifold_max_support = 65536; // Max indexed rows for shared ConsensusGenieManifold (subsampled above this)

  // Stage 1 (SmoothBase) overrides (< 0 preserves defaults)
  double smooth_nystrom_mult = -1.0;
  int smooth_force_kernel = -1; // -1 = auto, 0 = off, 1 = force on
  double smooth_lambda_mult = -1.0;
  int smooth_max_pairs = -1;

  // Stage 2 (Wave 1 Trees) overrides (< 0 preserves defaults)
  double slope_lr = -1.0;
  double lambda_slope = -1.0;
  double min_child_hess = -1.0;
  int tree_patience = -1;
  int allow_dual_stream = -1; // -1 = auto, 0 = off, 1 = on

  // Stage 3 (Neural Trunks) overrides (< 0 preserves defaults)
  int nn_n_layers = -1;
  int nn_max_epochs = -1;
  int nn_patience = -1;
  int nn_batch_size = -1;
  int nn_ple_bins = -1;
  int nn_periodic_k_freq = -1;
  double nn_label_smoothing = -1.0;
  double nn_adam_beta2 = -1.0;
  int nn_allow_cycle2 = -1; // -1 = auto, 0 = off, 1 = on
  int nn_use_qnorm = -1;    // -1 = auto, 0 = off, 1 = on

  // Stage 4a (Embedded GLT) overrides (< 0 preserves defaults)
  int glt_mode = -1; // -1 = auto, 0 = off, 1 = fast, 2 = full
  int glt_n_landmarks = -1;
  int glt_r_eval = -1;
  int glt_top_k = -1;
  int glt_tangent_dim = -1;
  int glt_emb_dim = -1;
  int glt_hidden_dim = -1;
  int glt_max_steps = -1;
  double glt_metric_lr = -1.0;
  double glt_weight_decay = -1.0;
  double glt_lambda_0 = -1.0;
  double glt_bw_mult = -1.0;
  int glt_max_cliffs = -1;
  int glt_n_heads = -1;
  int glt_use_manifold_index = -1; // -1 = auto (on), 0 = off, 1 = on
  int glt_manifold_max_support = -1;

  // Stage 4b (Wave 2 Refine, FinalBlend & Calibration) overrides (< 0 preserves defaults)
  int refine_n_rounds = -1;
  double refine_lr_mult = -1.0;
  double blend_t_mult = -1.0;
  double blend_pen_mult = -1.0;
  int blend_prior_mode = -1; // -1/0 = sequential w_prior, 1 = unanchored (shrink toward 0)
  double blend_gate_max = -1.0;
  double blend_w_max = -1.0;
  int cal_mode = -1; // -1 = auto, 0 = off, 1 = temp-scale only, 2 = allow affine/beta cal
  int eval_metric_code = 0; // 0 = auto, 1 = roc_auc/rank, 2 = log_loss, 3 = rmse, 4 = mae
  double nn_plr_sigma = -1.0; // <0 keeps default PBLD/PLR sigma
  int target_transform_mode = -1; // -1 = auto (OOF-verified Yeo-Johnson on right-skewed regression), 0 = off, 1 = force on
  int nn_arch_mode = 1; // -1/1 = Real Adaptive SwiGLU on DirectTabM (default), 0 = RealMLP-SiLU, 2 = SwiGLU on both trunks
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
  bool refine_uses_glt = false;
  bool refine_uses_manifold = false;
  bool refine_uses_manifold_margin = false;
  bool manifold_uses_psi_nn = false;
  int manifold_psi_nn_src = 0;
  int manifold_psi_cols = 0;
  float manifold_psi_scale = 0.75f;
  std::vector<int> manifold_raw_cols;
  std::vector<float> manifold_col_weights;
  std::vector<double> manifold_basin_res;
  manifold::ConsensusGenieManifold manifold_index;
  claris::InductiveMCA manifold_mca;
  math::YeoJohnsonTransform yj_transform;
  WeaveICL weave_icl;
  bool glt_specialist_active = false;
  bool glt_res_active = false;
  GeodesicTransport glt_specialist;
  RegimeForest wave2_latent;
  CalibratedUncertaintyHead uncertainty_head;
  bool stopped_early_by_time_limit = false;

  // Cross-fitted Step-2 temperature alignment & Step-3 DirectTabM blend
  double s2_align_scale = 1.0;
  double s3_dir_blend = 0.0;

  // Final blend weights: [intercept, w_base, w_trees, w_res_nn, w_dir_nn, w_obv, w_refine_trees] + GLT & gates
  double cons_bias = 0.0;
  double cons_w[6] = {1.0, 1.0, 1.0, 0.0, 0.0, 1.0};
  double cons_w_glt = 0.0;
  double cons_w_glt_res = 0.0;
  double cons_w_icl = 0.0;
  double cons_w_gate = 0.0;
  double cons_w_neff_gate = 0.0;
  int cons_gate_src = 2;
  double tree_std_mean = 0.0;
  double tree_std_inv_sd = 1.0;
  double glt_neff_mean = 0.0;
  double glt_neff_inv_sd = 1.0;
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

  std::array<double, 11> blend_weights_ex() const {
    return {cons_w[0], cons_w[1], cons_w[2], cons_w[3],
            cons_w[4], cons_w[5], cons_w_glt, cons_w_glt_res,
            cons_w_gate, cons_w_neff_gate, cons_bias};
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
    cons_w_glt = 0.0;
    cons_w_glt_res = 0.0;
    cons_w_icl = 0.0;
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
    refine_grid_spec = DualFeatureGrid{};
    refine_lat_spec = DualFeatureGrid{};
    refine_raw_cols.clear();
    refine_n_cols = 0;
    refine_lat_cols = 0;
    refine_uses_psi_nn = false;
    refine_psi_nn_src = 0;
    refine_uses_sigma_res = false;
    refine_uses_sigma_dir = false;
    refine_uses_glt = false;
    refine_uses_manifold = false;
    refine_uses_manifold_margin = false;
    manifold_uses_psi_nn = false;
    manifold_psi_nn_src = 0;
    manifold_psi_cols = 0;
    manifold_psi_scale = 0.75f;
    manifold_raw_cols.clear();
    manifold_col_weights.clear();
    manifold_basin_res.clear();
    manifold_index.reset();
    manifold_mca.reset();
    yj_transform.reset();
    weave_icl.reset();
    glt_specialist_active = false;
    glt_res_active = false;
    glt_specialist.reset();
    cons_w_glt = 0.0;
    cons_w_glt_res = 0.0;
    cons_w_gate = 0.0;
    cons_w_neff_gate = 0.0;
    glt_neff_mean = 0.0;
    glt_neff_inv_sd = 1.0;
    stopped_early_by_time_limit = false;
    uncertainty_head.reset();

    const bool has_deadline = (std::isfinite(cfg.time_limit_sec) && cfg.time_limit_sec > 0.0);
    const double final_reserve_sec = has_deadline ? std::min(0.03 * cfg.time_limit_sec, 8.0) : 0.0;
    const double eff_budget_sec = has_deadline
                                      ? std::max(1e-6, cfg.time_limit_sec - final_reserve_sec)
                                      : 0.0;
    const double refine_reserve_frac = (eff_budget_sec > 1e-6) ? std::min(0.04, 24.0 / eff_budget_sec) : 0.04;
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
    bool in_outer_omp = false;
#ifdef _OPENMP
    in_outer_omp = (omp_in_parallel() != 0);
#endif
    bool metal_avail_for_overlap = false;
#ifdef TABWEAVE_USE_METAL
    metal_avail_for_overlap = (eff_preset != 1) && (n_train >= 2500) && metal_backend::metal_is_available();
#endif
    const bool expect_obv_overlap =
        (cfg.stage == AblationStage::Stage5_FullBlend) &&
        (cfg.obv_rounds == 0 ||
         (metal_avail_for_overlap && active_threads >= 2 && !in_outer_omp &&
          trunk_detail::overlap_env_enabled()));
    const double step4_max_reserve_sec = expect_obv_overlap ? 65.0 : 120.0;
    const double step4_reserve_frac =
        (cfg.stage == AblationStage::Stage5_FullBlend && eff_budget_sec > 1e-6)
            ? std::min(0.18, step4_max_reserve_sec / eff_budget_sec)
            : 0.0;
    const double s3_end_frac =
        (cfg.stage == AblationStage::Stage5_FullBlend) ? (1.0 - step4_reserve_frac) : 1.0;
    const double s5_stage_scale =
        (cfg.stage == AblationStage::Stage5_FullBlend) ? (s3_end_frac / 0.82) : 1.0;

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

    // 1. Shared Fold Plan & Cap-Free Entity-ID GroupCV Detection (before encoding so IDs are neutralized)
    const int base_k_cv = (cfg.k_folds > 0)
                            ? std::clamp(cfg.k_folds, 2, 10)
                            : ((cfg.surrogate_mode && n_train < 24)
                                   ? std::clamp(n_train / 3, 2, 4)
                                   : ((n_train >= 45000) ? 3 : ((n_train >= 15000) ? 4 : 5)));
    const int k_cv_shared = (eff_preset == 1 && cfg.k_folds <= 0) ? std::min(base_k_cv, 3) : base_k_cv;
    const int K_act = (cfg.active_folds > 0) ? std::clamp(cfg.active_folds, 1, k_cv_shared) : k_cv_shared;
    EntityIdGroupResult eid_res = detect_entity_id_group_folds(
        X_train_col_major, y_train, n_train, d_cols, k_cv_shared,
        static_cast<uint64_t>(cfg.seed + 701),
        has_ext_val ? X_val_col_major : nullptr, has_ext_val ? n_val : 0);
    if (eid_res.active) {
      grid_spec.neutralize_columns(eid_res.matched_cols);
    }
    EntityIdGroupResult coconst_res;
    if (!eid_res.active) {
      coconst_res = detect_coconstant_group_folds(
          X_train_col_major, y_train, n_train, d_cols, k_cv_shared,
          static_cast<uint64_t>(cfg.seed + 701),
          has_ext_val ? X_val_col_major : nullptr, has_ext_val ? n_val : 0);
    }

    EncodedGrid train_grid = grid_spec.encode(X_train_col_major, n_train, d_cols);
    EncodedGrid val_grid;
    if (has_ext_val) {
      val_grid = grid_spec.encode(X_val_col_major, n_val, d_cols, false);
    }
    auto t_g1 = Clock::now();
    double t_grid = elapsed_s(t_g0, t_g1);

    // Step 1: Smooth Baseline (SmoothBase) & Cluster-Aware Shared Fold Plan
    bool dup_clustered = false;
    int dup_clustered_rows = 0, dup_n_groups = 0;
    std::vector<int> shared_fold_of;
    if (eid_res.active) {
      dup_clustered = true;
      dup_clustered_rows = eid_res.clustered_rows;
      dup_n_groups = eid_res.n_groups;
      shared_fold_of = std::move(eid_res.fold_of);
    } else if (coconst_res.active) {
      dup_clustered = true;
      dup_clustered_rows = coconst_res.clustered_rows;
      dup_n_groups = coconst_res.n_groups;
      shared_fold_of = std::move(coconst_res.fold_of);
    } else {
      shared_fold_of = detect_and_make_cluster_folds(
          train_grid, y_train, n_train, k_cv_shared, static_cast<uint64_t>(cfg.seed + 701),
          dup_clustered, &dup_clustered_rows, &dup_n_groups,
          has_ext_val ? &val_grid : nullptr);
    }
    std::vector<int> eval_rows_act;
    if (K_act < k_cv_shared) {
      eval_rows_act.reserve(n_train);
      for (int i = 0; i < n_train; ++i) {
        if (shared_fold_of[i] < K_act) eval_rows_act.push_back(i);
      }
    }

    // Wave 4: OOF-verified Yeo-Johnson target warp for skewed regression
    std::vector<double> y_warped;
    std::vector<double> y_val_warped;
    if (cfg.task == TaskType::Regression && cfg.target_transform_mode != 0) {
      yj_transform.fit(y_train, n_train, cfg.target_transform_mode, cfg.eval_metric_code);
      if (yj_transform.active && cfg.target_transform_mode < 0) {
        yj_transform.verify_oof_gain(train_grid.z_soft.data(), n_train, d_cols,
                                     y_train, shared_fold_of, k_cv_shared, w_ptr);
      }
      if (yj_transform.active) {
        y_warped.resize(n_train);
        for (int i = 0; i < n_train; ++i) y_warped[i] = yj_transform.forward(y_train[i]);
        y_train = y_warped.data();
        if (has_ext_val) {
          y_val_warped.resize(n_val);
          for (int i = 0; i < n_val; ++i) y_val_warped[i] = yj_transform.forward(y_val[i]);
          y_val = y_val_warped.data();
        }
        if (cfg.verbose >= 1) {
          math::log_line(cfg.log_fn,
                         "    [TabWeave C++ regression] Yeo-Johnson target warp active | lambda=%.3f, unwarping=%s\n",
                         yj_transform.lambda, yj_transform.use_mae ? "direct-median" : "GH-7");
        }
      }
    }

    const double nys_bw = (std::isfinite(cfg.nystrom_bw_mult) && cfg.nystrom_bw_mult > 0.0)
                              ? cfg.nystrom_bw_mult
                              : 1.0;
    const bool force_kern_surr = cfg.surrogate_mode && (cfg.task == TaskType::Regression);
    anchor.fit(grid_spec, train_grid, y_train, cfg.task, out_dim, cfg.seed, use_ts, w_ptr, nys_bw, force_kern_surr,
               dup_clustered ? &shared_fold_of : nullptr, dup_clustered ? k_cv_shared : -1,
               has_ext_val ? &val_grid : nullptr,
               cfg.smooth_nystrom_mult, cfg.smooth_force_kernel,
               cfg.smooth_lambda_mult, cfg.smooth_max_pairs);
    if (eid_res.active && cfg.verbose >= 1) {
      math::log_line(cfg.log_fn,
                     "    [TabWeave C++ %s] Entity-ID GroupCV active on col %d (%d groups, %.1f rows/grp, %zu ID col%s neutralized) -> using entity-disjoint %d-fold CV\n",
                     tname, eid_res.primary_col, eid_res.n_groups, eid_res.mean_rows_per_group,
                     eid_res.matched_cols.size(), (eid_res.matched_cols.size() == 1u) ? "" : "s", k_cv_shared);
    } else if (coconst_res.active && cfg.verbose >= 1) {
      math::log_line(cfg.log_fn,
                     "    [TabWeave C++ %s] Co-constant GroupCV active (%zu static cols -> %d groups, %.1f rows/grp) -> using entity-disjoint %d-fold CV\n",
                     tname, coconst_res.matched_cols.size(), coconst_res.n_groups, coconst_res.mean_rows_per_group, k_cv_shared);
    } else if (dup_clustered && cfg.verbose >= 1) {
      math::log_line(cfg.log_fn,
                     "    [TabWeave C++ %s] Detected near-duplicate entity clusters -> using grouped %d-fold CV (%d/%d rows in %d groups)\n",
                     tname, k_cv_shared, dup_clustered_rows, n_train, dup_n_groups);
    }
    Eigen::MatrixXd val_base_eta;
    Eigen::MatrixXd val_psi;
    if (has_ext_val) {
      val_base_eta = anchor.predict_eta(val_grid);
      val_psi = anchor.extract_latent(val_grid, val_base_eta);
    }
    auto finalize_uncertainty_head = [&](const EncodedGrid& tgrid, const Eigen::MatrixXd& oob_eta,
                                         const Eigen::VectorXd* t_std, const Eigen::VectorXd* n_std,
                                         const Eigen::VectorXd* mf_ood = nullptr) {
      // Match test-time predict_raw_logits_grid units: on Regression, wave1_leaf.train_tree_std is in y/y_std units
      Eigen::VectorXd t_std_scaled;
      const Eigen::VectorXd* t_std_use = t_std;
      if (t_std && t_std->size() > 0 && cfg.task == TaskType::Regression &&
          std::isfinite(wave1_leaf.y_std) && wave1_leaf.y_std > 1e-12) {
        t_std_scaled = (*t_std) * wave1_leaf.y_std;
        t_std_use = &t_std_scaled;
      }
      if (K_act < k_cv_shared && !eval_rows_act.empty()) {
        std::vector<double> unc_w(n_train, 0.0);
        for (int r : eval_rows_act) unc_w[r] = w_ptr ? w_ptr[r] : 1.0;
        uncertainty_head.fit(grid_spec, tgrid, anchor, y_train, oob_eta, t_std_use, n_std,
                             cfg.task, out_dim, cfg.surrogate_mode, nys_bw, unc_w.data(), mf_ood);
      } else {
        uncertainty_head.fit(grid_spec, tgrid, anchor, y_train, oob_eta, t_std_use, n_std,
                             cfg.task, out_dim, cfg.surrogate_mode, nys_bw, w_ptr, mf_ood);
      }
    };
    auto t_s1 = Clock::now();
    double t_anchor = elapsed_s(t_g1, t_s1);
    if (cfg.verbose >= 1) {
      double s1_m = math::compute_eval_metric(cfg.task, n_train, out_dim, anchor.train_loo_eta.data(), y_train, use_ts, w_ptr);
      math::log_line(cfg.log_fn,
                     "    [TabWeave C++ %s] Step 1/%d (SmoothBase) | basis=%d (kern=%d, pairs=%d) | OOB %s: %.6f (%.3fs)\n",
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
      update_yj_default_sigma(anchor.train_loo_eta, y_train, (K_act < k_cv_shared) ? &eval_rows_act : nullptr, w_ptr);
      finalize_uncertainty_head(train_grid, anchor.train_loo_eta, nullptr, nullptr);
      calibrate_temperature_on_active(n_train, y_train, anchor.train_loo_eta, tname, w_ptr, false,
                                      (K_act < k_cv_shared) ? &eval_rows_act : nullptr);
      record_oof_preds(anchor.train_loo_eta, &shared_fold_of, K_act, &train_grid);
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
    const double u_log = std::clamp(
        (std::log(std::max(30.0, static_cast<double>(n_train))) - std::log(200.0)) /
            (std::log(250000.0) - std::log(200.0)),
        0.0, 1.0);
    auto round_batch16 = [](double x, int lo_b, int hi_b) -> int {
      int v = static_cast<int>(std::lround(x / 16.0)) * 16;
      return std::clamp(v, lo_b, hi_b);
    };

    // Configure scale-adaptive & SNR-adaptive tree and MLP budgets (Master Weaver v3 smooth curves)
    RegimeTreeConfig leaf_cfg;
    leaf_cfg.verbose = cfg.verbose;
    leaf_cfg.log_fn = cfg.log_fn;
    leaf_cfg.log_label = "SlopeTrees";
    leaf_cfg.use_ts_refinement = use_ts;
    leaf_cfg.lambda_l1 = (std::isfinite(cfg.lambda_l1) && cfg.lambda_l1 >= 0.0)
                             ? std::clamp(cfg.lambda_l1, 0.0, 20.0)
                             : ((d_cols >= 24) ? 0.20 : 0.0);
    const bool is_reg_task = (cfg.task == TaskType::Regression);
    leaf_cfg.k_oob_folds = k_cv_shared;
    leaf_cfg.active_folds = -1; // Always supply full-N base OOB from SlopeTrees
    leaf_cfg.shared_fold_of = &shared_fold_of;
    leaf_cfg.is_grouped_cv = dup_clustered;
    leaf_cfg.fold_perm_seed = cfg.seed + 701;
    leaf_cfg.n_rounds = static_cast<int>(std::lround(lerp_d(is_reg_task ? 750.0 : 580.0, 3500.0, std::pow(u_log, 0.55))));
    leaf_cfg.max_depth = static_cast<int>(std::clamp(
        std::lround(lerp_d(4.0, is_reg_task ? 8.8 : 8.4, std::pow(u_log, 0.78)) + 0.5 * s_clean), 4L, 9L));
    {
      double ml_base = lerp_d(10.0, 88.0, std::pow(u_log, 1.12));
      double ml_clean = ml_base * lerp_d(0.88, 1.12, s_clean);
      leaf_cfg.max_leaves = static_cast<int>(std::clamp(std::lround(ml_clean), 8L, 96L));
    }
    leaf_cfg.learning_rate = lerp_d(0.075, 0.055, std::sin(std::min(1.0, u_log * 1.45) * 1.5707963)) +
                             0.020 * std::max(0.0, (u_log - 0.85) / 0.15);
    leaf_cfg.slope_lr = 0.74 * leaf_cfg.learning_rate;
    leaf_cfg.patience = static_cast<int>(std::lround(lerp_d(20.0, 32.0, std::sqrt(u_log))));
    leaf_cfg.subsample = lerp_d(0.84, 0.78, std::max(0.0, (u_log - 0.65) / 0.35));
    leaf_cfg.lambda_level = lerp_d(is_reg_task ? 2.4 : 3.0, 1.0, std::sqrt(u_log)) * lerp_d(1.18, 0.82, s_clean);
    leaf_cfg.lambda_slope = lerp_d(14.0, 9.0, std::min(1.0, u_log * 3.0));
    leaf_cfg.min_child_hess = is_reg_task
                                  ? lerp_d(1.5, 2.5, std::min(1.0, u_log * 2.5))
                                  : lerp_d(4.0, 3.0, std::min(1.0, u_log * 3.5));
    leaf_cfg.colsample = (d_cols > 20) ? 0.75 : 0.90;
    leaf_cfg.colsample_bynode = (std::isfinite(cfg.colsample_bynode) && cfg.colsample_bynode > 0.0)
                                    ? std::clamp(cfg.colsample_bynode, 0.15, 1.0)
                                    : ((d_cols >= 32) ? 0.80 : 1.0);
    {
      double t2_broad = is_reg_task ? 0.65 : 1.25;
      double t2_fine = lerp_d(t2_broad, is_reg_task ? 0.12 : 0.25, std::pow(u_log, 0.85));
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
      leaf_cfg.deadline = (cfg.stage == AblationStage::Stage5_FullBlend)
                              ? stage_deadline(0.48 * s5_stage_scale)
                              : ((cfg.stage == AblationStage::Stage4_ResidualMLP) ? stage_deadline(0.48) : deadline);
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
    if (std::isfinite(cfg.slope_lr) && cfg.slope_lr > 0.0) {
      leaf_cfg.slope_lr = std::clamp(cfg.slope_lr, 1e-4, 1.0);
    }
    if (std::isfinite(cfg.lambda_slope) && cfg.lambda_slope > 0.0) {
      leaf_cfg.lambda_slope = std::clamp(cfg.lambda_slope, 1e-3, 1e4);
    }
    if (std::isfinite(cfg.min_child_hess) && cfg.min_child_hess > 0.0) {
      leaf_cfg.min_child_hess = std::clamp(cfg.min_child_hess, 1e-3, 1e4);
    }
    if (cfg.tree_patience > 0) {
      leaf_cfg.patience = std::clamp(cfg.tree_patience, 2, 200);
    }
    if (cfg.allow_dual_stream >= 0) {
      leaf_cfg.allow_dual_stream = (cfg.allow_dual_stream != 0);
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
                       "    [TabWeave C++ %s] Step 2/2 (PlainTrees) | rounds=%d | blend=[base=%.2f, res=%.2f, dir=%.2f] | OOB %s: %.6f (%.3fs)\n",
                       tname, w1.best_rounds, wave1_leaf.w_base, wave1_leaf.w_A, wave1_leaf.w_B,
                       mname, s2_m, t_for);
      }
      cons_w[0] = 1.0; cons_w[1] = 1.0; cons_w[2] = 0.0;
      cons_w[3] = 0.0; cons_w[4] = 0.0; cons_w[5] = 0.0;
      finalize_uncertainty_head(train_grid, w1.train_oob_eta, nullptr, nullptr);
      if (has_ext_val && w1.non_iid_shift_detected) {
        calibrate_temperature(n_val, y_val, w1.val_eta, tname, nullptr, true);
      } else {
        calibrate_temperature_on_active(n_train, y_train, w1.train_oob_eta, tname, w_ptr, false,
                                        (K_act < k_cv_shared) ? &eval_rows_act : nullptr);
      }
      record_oof_preds(w1.train_oob_eta, &shared_fold_of, K_act);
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
                       "    [TabWeave C++ %s] Step 2/%d (SlopeTrees [ExtVal]) | rounds=%d | blend=[base=%.2f, res=%.2f, dir=%.2f] | ExtVal %s: %.6f (%.3fs)\n",
                       tname, total_steps, w1.best_rounds, wave1_leaf.w_base, wave1_leaf.w_A, wave1_leaf.w_B,
                       mname, s3_v, t_for);
      } else {
        double s3_m = math::compute_eval_metric(cfg.task, n_train, out_dim, w1.train_oob_eta.data(), y_train, use_ts, w_ptr);
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Step 2/%d (SlopeTrees) | rounds=%d | blend=[base=%.2f, res=%.2f, dir=%.2f] | OOB %s: %.6f (%.3fs)\n",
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
        calibrate_temperature_on_active(n_train, y_train, w1.train_oob_eta, tname, w_ptr, false,
                                        (K_act < k_cv_shared) ? &eval_rows_act : nullptr);
      }
      record_oof_preds(w1.train_oob_eta, &shared_fold_of, K_act);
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
      w1_aligned_val = align_step2_oob_for_step3(n_val, y_val, w1.val_eta, use_ts, nullptr, nullptr, -1);
      w1_aligned_oob = (std::abs(s2_align_scale - 1.0) > 1e-9) ? Eigen::MatrixXd(s2_align_scale * w1.train_oob_eta) : w1.train_oob_eta;
    } else {
      w1_aligned_oob = align_step2_oob_for_step3(
          n_train, y_train, w1.train_oob_eta, use_ts, w_ptr,
          dup_clustered ? &shared_fold_of : nullptr, dup_clustered ? k_cv_shared : -1);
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
    t_cfg.k_folds = k_cv_shared;
    t_cfg.active_folds = K_act;
    t_cfg.shared_fold_of = &shared_fold_of;
    t_cfg.hidden_dim = round_batch16(lerp_d(32.0, 128.0, std::pow(u_log, 0.72)), 32, 128);
    t_cfg.max_epochs = static_cast<int>(std::lround(
        lerp_d(22.0, 28.0, std::sin(std::min(1.0, u_log / 0.6) * 1.5707963)) -
        12.0 * std::max(0.0, (u_log - 0.6) / 0.4)));
    t_cfg.batch_size = round_batch16(
        std::exp(lerp_d(std::log(64.0), std::log(2048.0), std::pow(u_log, 0.90))), 64, 2048);
    t_cfg.patience = static_cast<int>(std::lround(
        lerp_d(6.0, 8.0, std::sin(std::min(1.0, u_log / 0.6) * 1.5707963)) -
        3.0 * std::max(0.0, (u_log - 0.6) / 0.4)));
    t_cfg.lr = lerp_d(1.4e-2, 9.5e-3, std::pow(u_log, 0.75));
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
    dt_cfg.k_folds = k_cv_shared;
    dt_cfg.active_folds = K_act;
    dt_cfg.shared_fold_of = &shared_fold_of;
    dt_cfg.max_ple_cols = round_batch16(lerp_d(32.0, 64.0, std::min(1.0, u_log * 3.5)), 32, 64);
    dt_cfg.ple_bins = static_cast<int>(std::lround(lerp_d(12.0, 24.0, std::min(1.0, u_log * 3.5))));
    dt_cfg.max_periodic_cols = round_batch16(lerp_d(24.0, 48.0, std::min(1.0, u_log * 3.5)), 24, 48);
    dt_cfg.periodic_k_freq = (d_cols <= 16) ? 16 : 12;
    dt_cfg.periodic_d_proj = (d_cols <= 16) ? 8 : ((d_cols <= 48) ? 4 : 3);
    dt_cfg.two_cycle_cosine = true;
    int cont_cols = 0;
    for (int j = 0; j < d_cols && j < static_cast<int>(grid_spec.cols.size()); ++j) {
      if (!grid_spec.cols[j].is_categorical && grid_spec.cols[j].n_bins >= 6) cont_cols++;
    }
    const double cont_frac = static_cast<double>(cont_cols) / static_cast<double>(std::max(1, d_cols));
    const bool nn_favored_surface = (!non_iid_shift) && high_snr_s2 && (cont_frac >= 0.45) &&
                                    (d_cols <= 80) && (n_train >= std::max(128, 4 * d_cols));
    dt_cfg.k_pathways = static_cast<int>(std::clamp(std::lround(lerp_d(12.0, 16.0, std::min(1.0, u_log * 3.0))), 12L, 16L));
    {
      int dt_h_min = is_reg_task
                         ? round_batch16(lerp_d(128.0, 192.0, std::clamp((static_cast<double>(n_train) - 200.0) / 300.0, 0.0, 1.0)), 128, 192)
                         : std::clamp(std::max(96, 2 * d_cols), 96, 160);
      dt_cfg.hidden_dim = round_batch16(lerp_d(static_cast<double>(dt_h_min), 256.0, std::pow(u_log, 0.85)), dt_h_min, 256);
    }
    dt_cfg.cycle1_epochs_cfg = static_cast<int>(std::lround(lerp_d(is_reg_task ? 128.0 : 92.0, 44.0, std::pow(u_log, 0.90))));
    dt_cfg.max_epochs = static_cast<int>(std::lround(lerp_d(is_reg_task ? 185.0 : 132.0, 72.0, std::pow(u_log, 0.90))));
    dt_cfg.batch_size = round_batch16(
        std::exp(lerp_d(std::log(32.0), std::log(2048.0), std::pow(u_log, 0.88))), 32, 2048);
    dt_cfg.patience = static_cast<int>(std::lround(lerp_d(is_reg_task ? 22.0 : 16.0, 7.0, std::pow(u_log, 0.85))));
    dt_cfg.lr = lerp_d(is_reg_task ? 7.5e-3 : 8.5e-3, 9.0e-3, std::sin(std::min(1.0, u_log / 0.6) * 1.5707963));
    dt_cfg.allow_cycle2 = (!non_iid_shift) && (!low_snr_s2 || n_train < 1200);
    if (nn_favored_surface && eff_preset != 1) {
      if (is_reg_task ? (n_train >= 400) : (n_train >= 1200)) {
        const double h_lo = is_reg_task ? 208.0 : 176.0;
        dt_cfg.hidden_dim = std::max(dt_cfg.hidden_dim, round_batch16(lerp_d(h_lo, 256.0, std::min(1.0, u_log * 2.0)), static_cast<int>(h_lo), 256));
      }
      dt_cfg.k_pathways = (n_train < 600)
                              ? std::max(dt_cfg.k_pathways, 16)
                              : std::max(dt_cfg.k_pathways, 24);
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
      t_cfg.deadline = (cfg.stage == AblationStage::Stage5_FullBlend)
                           ? stage_deadline(0.62 * s5_stage_scale)
                           : stage_deadline(0.68);
      dt_cfg.has_deadline = true;
      dt_cfg.deadline = (cfg.stage == AblationStage::Stage5_FullBlend)
                            ? stage_deadline(s3_end_frac)
                            : deadline;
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
    if (cfg.nn_n_layers > 0) {
      int nl = std::clamp(cfg.nn_n_layers, 1, 4);
      t_cfg.n_layers = nl;
      dt_cfg.n_layers = nl;
    }
    if (cfg.nn_allow_cycle2 >= 0) {
      dt_cfg.allow_cycle2 = (cfg.nn_allow_cycle2 != 0);
    }
    if (cfg.nn_max_epochs > 0) {
      int ep = std::clamp(cfg.nn_max_epochs, 4, 400);
      t_cfg.max_epochs = ep;
      dt_cfg.max_epochs = ep;
      dt_cfg.cycle1_epochs_cfg = dt_cfg.allow_cycle2 ? std::max(4, (ep * 2 + 1) / 3) : ep;
    }
    if (cfg.nn_patience > 0) {
      int pat = std::clamp(cfg.nn_patience, 2, 400);
      t_cfg.patience = pat;
      dt_cfg.patience = pat;
    }
    if (cfg.nn_batch_size > 0) {
      int bs = std::clamp(cfg.nn_batch_size, 16, 4096);
      t_cfg.batch_size = bs;
      dt_cfg.batch_size = bs;
    }
    if (cfg.nn_ple_bins > 0) {
      dt_cfg.ple_bins = std::clamp(cfg.nn_ple_bins, 2, 64);
    }
    if (cfg.nn_periodic_k_freq > 0) {
      dt_cfg.periodic_k_freq = std::clamp(cfg.nn_periodic_k_freq, 2, 32);
    }
    if (std::isfinite(cfg.nn_label_smoothing) && cfg.nn_label_smoothing >= 0.0) {
      dt_cfg.label_smoothing = std::clamp(cfg.nn_label_smoothing, 0.0, 0.25);
    }
    if (std::isfinite(cfg.nn_adam_beta2) && cfg.nn_adam_beta2 > 0.0) {
      double b2 = std::clamp(cfg.nn_adam_beta2, 0.8, 0.9999);
      t_cfg.adam_beta2 = b2;
      dt_cfg.adam_beta2 = b2;
    }
    if (cfg.nn_use_qnorm >= 0) {
      dt_cfg.use_qnorm = (cfg.nn_use_qnorm != 0);
    }
    t_cfg.plr_sigma = cfg.nn_plr_sigma;
    dt_cfg.plr_sigma = cfg.nn_plr_sigma;
    t_cfg.eval_metric_code = cfg.eval_metric_code;
    dt_cfg.eval_metric_code = cfg.eval_metric_code;
    t_cfg.is_final_stage5 = (cfg.stage == AblationStage::Stage5_FullBlend);
    dt_cfg.is_final_stage5 = (cfg.stage == AblationStage::Stage5_FullBlend);
    dt_cfg.nn_arch_mode = (cfg.nn_arch_mode < 0) ? -1 : ((cfg.nn_arch_mode >= 1) ? 1 : 0);
    t_cfg.nn_arch_mode = (cfg.nn_arch_mode >= 2) ? 1 : 0;
    dt_cfg.use_glu = (cfg.nn_arch_mode != 0);
    t_cfg.use_glu = (cfg.nn_arch_mode >= 2);
    const bool skip_res_large_n = (eff_preset == 1 && n_train >= 60000);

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
    // Pre-build Step-4 ObliviousTable config before Step 3 so CPU ObliviousTable can overlap with Metal DirectTabM
    auto build_obv_cfg_and_ext = [&](RegimeTreeConfig& out_obv_cfg, ExternalValData& out_obv_ext) {
      out_obv_cfg = leaf_cfg;
      out_obv_cfg.log_label = "ObliviousTable";
      out_obv_cfg.oblivious = true;
      out_obv_cfg.allow_dual_stream = true;
      out_obv_cfg.enable_regime_gain = false;
      out_obv_cfg.enable_cooldown = true;
      out_obv_cfg.compute_u_oob = false;
      out_obv_cfg.compute_tree_std = false;
      out_obv_cfg.lambda_l1 = 0.0;
      out_obv_cfg.k_oob_folds = k_cv_shared;
      out_obv_cfg.active_folds = K_act;
      out_obv_cfg.shared_fold_of = &shared_fold_of;
      out_obv_cfg.max_depth = static_cast<int>(std::clamp(std::lround(lerp_d(4.0, 6.0, std::min(1.0, u_log * 3.0))), 4L, 6L));
      out_obv_cfg.n_rounds = static_cast<int>(std::lround(lerp_d(2500.0, 3500.0, std::min(1.0, u_log * 2.4))));
      out_obv_cfg.subsample = lerp_d(leaf_cfg.subsample, 0.72, std::max(0.0, (u_log - 0.65) / 0.35));
      out_obv_cfg.learning_rate = lerp_d(0.075, 0.085, std::pow(u_log, 1.3));
      out_obv_cfg.patience = static_cast<int>(std::lround(lerp_d(24.0, 28.0, std::min(1.0, u_log * 2.0))));
      if (eff_preset == 1) {
        out_obv_cfg.n_rounds = std::clamp(out_obv_cfg.n_rounds / 4, 20, 200);
        out_obv_cfg.patience = std::max(5, out_obv_cfg.patience / 2);
      } else if (eff_preset == 2) {
        out_obv_cfg.n_rounds = static_cast<int>(std::round(out_obv_cfg.n_rounds * 1.25));
      }
      if (cfg.obv_depth > 0) out_obv_cfg.max_depth = std::clamp(cfg.obv_depth, 2, 8);
      if (cfg.obv_rounds > 0) {
        out_obv_cfg.n_rounds = std::clamp(cfg.obv_rounds, 10, 4000);
      }
      if (has_deadline) {
        out_obv_cfg.has_deadline = true;
        out_obv_cfg.deadline = stage_deadline(1.0 - refine_reserve_frac);
      }
      out_obv_cfg.lr_decay_floor = 1.0;
      out_obv_cfg.fold_perm_seed = cfg.seed + 701;
      out_obv_cfg.lambda_level = (cfg.task == TaskType::Regression) ? 1.5 : ((n_train < 500) ? 4.0 : 2.5);
      if (non_iid_shift && w1.best_rounds < 80 && cfg.obv_depth <= 0) {
        out_obv_cfg.max_depth = 4;
        out_obv_cfg.learning_rate = 0.035;
        out_obv_cfg.lambda_level = std::max(out_obv_cfg.lambda_level, 5.0);
        out_obv_cfg.patience = 28;
      }
      if (cfg.tree_patience > 0) {
        out_obv_cfg.patience = std::clamp(cfg.tree_patience, 2, 200);
      }
      if (cfg.allow_dual_stream >= 0) {
        out_obv_cfg.allow_dual_stream = (cfg.allow_dual_stream != 0);
      }
      if (has_ext_val) {
        out_obv_ext.grid = &val_grid;
        out_obv_ext.y_raw = y_val;
        out_obv_ext.n = n_val;
        out_obv_ext.base_eta_raw = &val_base_eta;
        out_obv_ext.psi_mat = nullptr;
        out_obv_ext.force_val_es = non_iid_shift;
      }
    };

    RegimeTreeConfig obv_cfg_pre;
    ExternalValData obv_ext_val_pre;
    ForestFitResult w2a_overlapped;
    std::vector<std::string> obv_bg_logs;
    bool obv_ran_overlapped = false;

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
      // Overlap Step-4 ObliviousTable on CPU behind Metal Step-3 trunk(s) (passes shared deadline when present)
      const bool can_overlap_obv =
          (cfg.stage == AblationStage::Stage5_FullBlend) &&
          (cfg.obv_rounds != 0) &&
          (active_threads >= 2);
      std::function<void()> obv_bg_fn;
      if (can_overlap_obv) {
        build_obv_cfg_and_ext(obv_cfg_pre, obv_ext_val_pre);
        if (has_deadline && dt_cfg.has_deadline) {
          obv_cfg_pre.deadline = dt_cfg.deadline;
        }
        obv_bg_fn = [&]() {
          RegimeTreeConfig obv_bg_cfg = obv_cfg_pre;
          obv_bg_cfg.log_fn = trunk_detail::ScopedThreadLogCapture::sink;
          trunk_detail::ScopedThreadLogCapture cap_obv(obv_bg_logs, true);
          w2a_overlapped = wave1_obv.fit(
              grid_spec, train_grid, y_train, anchor.train_loo_eta,
              nullptr, cfg.task, out_dim, obv_bg_cfg, cfg.seed + 29, w_ptr,
              has_ext_val ? &obv_ext_val_pre : nullptr);
        };
      }
      if (skip_res_large_n) {
        trunk.reset_inactive(n_train, cfg.task, out_dim, t_cfg);
        trunk_best_epoch = 0;
        tr_res.train_oob_eta = w1_aligned_oob;
        tr_res.train_psi_nn = Eigen::MatrixXd(n_train, 0);
        tr_res.train_sigma_nn = Eigen::VectorXd::Zero(n_train);
        ModulatedTrunk::fit_dual(
            direct_trunk, dt_cfg, eta_prior, Eigen::MatrixXd(n_train, 0),
            Eigen::MatrixXd::Zero(n_train, out_dim), Eigen::VectorXd::Zero(n_train),
            cfg.seed + 53, dir_res,
            nullptr, nullptr, nullptr, cfg.seed + 53, nullptr,
            grid_spec, train_grid, anchor, y_train, cfg.task, out_dim, &anchor.train_psi, w_ptr,
            non_iid_shift ? &tr_ext_val : nullptr,
            obv_bg_fn, &obv_ran_overlapped);
      } else {
        ModulatedTrunk::fit_dual(
            trunk, t_cfg, w1_aligned_oob, w1.train_u_oob, tree_delta, w1.train_tree_std,
            cfg.seed + 23, tr_res,
            &direct_trunk, &dt_cfg, &eta_prior, cfg.seed + 53, &dir_res,
            grid_spec, train_grid, anchor, y_train, cfg.task, out_dim, &anchor.train_psi, w_ptr,
            non_iid_shift ? &tr_ext_val : nullptr,
            obv_bg_fn, &obv_ran_overlapped);
      }
      trunk_best_epoch = tr_res.avg_best_epoch;
      direct_trunk_best_epoch = dir_res.avg_best_epoch;

      if (non_iid_shift) {
        compute_val_nn_preds();
      }

      // 1D CV-validated Step-3 blend of ResidualMLP & DirectTabM via unified paired-t gate
      eta_s3_combined = tr_res.train_oob_eta;
      eta_s3_val = val_res_eta;
      const bool compact_s3 = (!non_iid_shift) && (K_act < k_cv_shared) && !eval_rows_act.empty();
      auto compact_mat_rows = [&](const Eigen::MatrixXd& M, const std::vector<int>& rows) -> Eigen::MatrixXd {
        Eigen::MatrixXd out(static_cast<int>(rows.size()), M.cols());
        for (size_t i = 0; i < rows.size(); ++i) out.row(static_cast<int>(i)) = M.row(rows[i]);
        return out;
      };
      if (direct_trunk.active_model) {
        const double b_grid[7] = {0.10, 0.20, 0.30, 0.45, 0.60, 0.80, 1.00};
        const int gN = non_iid_shift ? n_val : (compact_s3 ? static_cast<int>(eval_rows_act.size()) : n_train);
        std::vector<double> g_y_comp, g_w_comp;
        Eigen::MatrixXd g_init_comp, g_dir_comp;
        if (compact_s3) {
          g_y_comp.resize(gN);
          for (int i = 0; i < gN; ++i) g_y_comp[i] = y_train[eval_rows_act[i]];
          if (w_ptr) {
            g_w_comp.resize(gN);
            for (int i = 0; i < gN; ++i) g_w_comp[i] = w_ptr[eval_rows_act[i]];
          }
          g_init_comp = compact_mat_rows(tr_res.train_oob_eta, eval_rows_act);
          g_dir_comp = compact_mat_rows(dir_res.train_oob_eta, eval_rows_act);
        }
        const double* g_y = non_iid_shift ? y_val : (compact_s3 ? g_y_comp.data() : y_train);
        const double* g_w = non_iid_shift ? nullptr : (compact_s3 ? (w_ptr ? g_w_comp.data() : nullptr) : w_ptr);
        const Eigen::MatrixXd& g_init = non_iid_shift ? val_res_eta : (compact_s3 ? g_init_comp : tr_res.train_oob_eta);
        const Eigen::MatrixXd& g_dir = non_iid_shift ? val_dir_eta : (compact_s3 ? g_dir_comp : dir_res.train_oob_eta);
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
            }
          }
        } else {
          double cur_loss = init_loss;
          const double s3_t_min = (gN < 2000) ? 1.50 : 1.28;
          for (int bi = 0; bi < 7; ++bi) {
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
            }
          }
        }
        if (s3_dir_blend > 1e-9) {
          eta_s3_combined = (s3_dir_blend >= 0.999)
                                ? dir_res.train_oob_eta
                                : ((1.0 - s3_dir_blend) * tr_res.train_oob_eta + s3_dir_blend * dir_res.train_oob_eta);
        }
      }
    }

    auto eval_active_metric = [&](const Eigen::MatrixXd& full_eta) -> double {
      if (K_act >= k_cv_shared || eval_rows_act.empty()) {
        return math::compute_eval_metric(cfg.task, n_train, out_dim, full_eta.data(), y_train, use_ts, w_ptr);
      }
      int N_ev = static_cast<int>(eval_rows_act.size());
      Eigen::MatrixXd ev_eta(N_ev, out_dim);
      std::vector<double> ev_y(N_ev), ev_w;
      for (int i = 0; i < N_ev; ++i) {
        int r = eval_rows_act[i];
        ev_eta.row(i) = full_eta.row(r);
        ev_y[i] = y_train[r];
      }
      if (w_ptr) {
        ev_w.resize(N_ev);
        for (int i = 0; i < N_ev; ++i) ev_w[i] = w_ptr[eval_rows_act[i]];
      }
      return math::compute_eval_metric(cfg.task, N_ev, out_dim, ev_eta.data(), ev_y.data(), use_ts,
                                       w_ptr ? ev_w.data() : nullptr);
    };
    double t_trunk = elapsed_s(t_tr0, Clock::now());
    if (cfg.verbose >= 1) {
      double s4_m = non_iid_shift
                        ? math::compute_eval_metric(cfg.task, n_val, out_dim, eta_s3_val.data(), y_val, use_ts, nullptr)
                        : eval_active_metric(eta_s3_combined);
      const char* eval_lbl = non_iid_shift ? "ExtVal" : "OOB";
      if (s2_saturated) {
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Step 3/%d (TabM-Dual) | skipped-saturated | %s %s: %.6f (%.3fs)\n",
                       tname, total_steps, eval_lbl, mname, s4_m, t_trunk);
      } else {
        const char* mtl_tag = (tr_res.used_metal || dir_res.used_metal) ? " [Metal]" : "";
        double glu_mu_sum = 0.0;
        int glu_mu_cnt = 0;
        auto accum_glu_mu = [&](const ModulatedTrunk& mt) {
          for (const auto& ft : mt.fold_trunks) {
            if (!ft.active || !ft.use_glu) continue;
            for (int h = 0; h < ft.glu_beta2.val.rows(); ++h) {
              double b = std::clamp(static_cast<double>(ft.glu_beta2.val(h, 0)), -10.0, 10.0);
              glu_mu_sum += 1.0 / (1.0 + std::exp(-b));
              glu_mu_cnt++;
            }
            if (ft.n_layers >= 3) {
              for (int h = 0; h < ft.glu_beta3.val.rows(); ++h) {
                double b = std::clamp(static_cast<double>(ft.glu_beta3.val(h, 0)), -10.0, 10.0);
                glu_mu_sum += 1.0 / (1.0 + std::exp(-b));
                glu_mu_cnt++;
              }
            }
          }
        };
        accum_glu_mu(trunk);
        accum_glu_mu(direct_trunk);
        char glu_tag[48] = "";
        if (glu_mu_cnt > 0) {
          std::snprintf(glu_tag, sizeof(glu_tag), "+SwiGLU(mu=%.2f)", glu_mu_sum / static_cast<double>(glu_mu_cnt));
        } else if (dt_cfg.use_glu || t_cfg.use_glu) {
          std::snprintf(glu_tag, sizeof(glu_tag), "+SwiGLU");
        }
        const int res_max_ep = (tr_res.max_epochs > 0) ? tr_res.max_epochs : t_cfg.max_epochs;
        const int dir_max_ep = (dir_res.max_epochs > 0) ? dir_res.max_epochs : dt_cfg.max_epochs;
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Step 3/%d (TabM-Dual%s%s) | res=%d/%d(ep=%d/%d/%d), dir=%d/%d(ep=%d/%d/%d, w_dir=%.2f), d_in=%d/%d, H=%d/%d | %s %s: %.6f (%.3fs)\n",
                       tname, total_steps, mtl_tag, glu_tag,
                       tr_res.active_folds, trunk.k_folds, tr_res.avg_best_epoch, tr_res.avg_ran_epochs, res_max_ep,
                       dir_res.active_folds, direct_trunk.k_folds, dir_res.avg_best_epoch, dir_res.avg_ran_epochs, dir_max_ep,
                       s3_dir_blend, trunk.d_in, direct_trunk.d_in, trunk.H, direct_trunk.H, eval_lbl, mname, s4_m, t_trunk);
      }
    }
    if (cfg.verbose >= 2 && dir_res.active_folds > 0) {
      double dir_m = non_iid_shift
                         ? math::compute_eval_metric(cfg.task, n_val, out_dim, val_dir_eta.data(), y_val, use_ts, nullptr)
                         : eval_active_metric(dir_res.train_oob_eta);
      math::log_line(cfg.log_fn,
                     "      [TabM-Dual] DirectTabM standalone %s %s: %.6f | paired-t blend gate: w_dir=%.2f (%s)\n",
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
      update_yj_default_sigma(eta_s3_combined, y_train, (K_act < k_cv_shared) ? &eval_rows_act : nullptr, w_ptr);
      finalize_uncertainty_head(train_grid, eta_s3_combined,
                                (w1.train_tree_std.size() == n_train) ? &w1.train_tree_std : nullptr,
                                &nn_std_s4);
      if (non_iid_shift) {
        calibrate_temperature(n_val, y_val, eta_s3_val, tname, nullptr, true);
      } else {
        calibrate_temperature_on_active(n_train, y_train, eta_s3_combined, tname, w_ptr, false,
                                        (K_act < k_cv_shared) ? &eval_rows_act : nullptr);
      }
      record_oof_preds(eta_s3_combined, &shared_fold_of, K_act, &train_grid);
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

    // 4. Step 4: GLT Specialist (UCB Fold-Raced) + Parallel ObliviousTable + Latent RefineTrees + FinalBlend
    auto t_glt0 = Clock::now();
    ForestFitResult w2a, w2b;
    GLTEmbeddedFitResult glt_res;
    Eigen::MatrixXd d_glt_oob = Eigen::MatrixXd::Zero(n_train, out_dim);
    Eigen::VectorXd glt_neff_oob = Eigen::VectorXd::Zero(n_train);
    Eigen::MatrixXd d_glt_val = has_ext_val ? Eigen::MatrixXd::Zero(n_val, out_dim) : Eigen::MatrixXd(0, out_dim);
    Eigen::VectorXd glt_neff_val = has_ext_val ? Eigen::VectorXd::Zero(n_val) : Eigen::VectorXd(0);
    Eigen::MatrixXd d_glt_res_oob = Eigen::MatrixXd::Zero(n_train, out_dim);
    Eigen::MatrixXd d_glt_res_val = has_ext_val ? Eigen::MatrixXd::Zero(n_val, out_dim) : Eigen::MatrixXd(0, out_dim);

    bool try_glt = (!s2_saturated) && (!time_expired()) && (n_train >= 40) &&
                   !(eff_preset == 1 && n_train > 8000) &&
                   !(n_train > 25000 && cfg.task == TaskType::Multiclass && out_dim > 32);
    int glt_preset = eff_preset;
    if (cfg.glt_mode == 0) {
      try_glt = false;
    } else if (cfg.glt_mode == 1) {
      try_glt = (!s2_saturated) && (!time_expired()) && (n_train >= 40);
      glt_preset = 1;
    } else if (cfg.glt_mode == 2) {
      try_glt = (!s2_saturated) && (!time_expired()) && (n_train >= 40);
      glt_preset = (eff_preset == 2) ? 2 : 0;
    }
    if (try_glt) {
      double glt_rem_sec = has_deadline ? std::max(0.1, std::chrono::duration<double>(deadline - Clock::now()).count()) : 0.0;
      double glt_budget = has_deadline ? std::max(0.1, std::min(15.0, glt_rem_sec * 0.35)) : 0.0;
      const double step3_glt_ref = (n_train >= 4000 && !non_iid_shift) ? eval_active_metric(eta_s3_combined) : -1.0;
      GLTConfig glt_ov;
      glt_ov.n_landmarks = cfg.glt_n_landmarks;
      glt_ov.r_eval = cfg.glt_r_eval;
      glt_ov.top_k = cfg.glt_top_k;
      glt_ov.tangent_dim = cfg.glt_tangent_dim;
      glt_ov.emb_dim = cfg.glt_emb_dim;
      glt_ov.hidden_dim = cfg.glt_hidden_dim;
      glt_ov.max_steps = cfg.glt_max_steps;
      glt_ov.metric_lr = cfg.glt_metric_lr;
      glt_ov.weight_decay = cfg.glt_weight_decay;
      glt_ov.lambda_0 = cfg.glt_lambda_0;
      glt_ov.bw_mult = cfg.glt_bw_mult;
      glt_ov.max_cliffs = cfg.glt_max_cliffs;
      glt_ov.n_heads = cfg.glt_n_heads;
      glt_ov.use_manifold_index = (cfg.glt_use_manifold_index < 0) ? true : (cfg.glt_use_manifold_index != 0);
      glt_ov.manifold_max_support = (cfg.glt_manifold_max_support > 0) ? cfg.glt_manifold_max_support : 16384;
      // Guard large-N folds from oversized HPO GLT overrides starving the budget
      if (n_train > 50000 && has_deadline) {
        if (glt_ov.r_eval > 4096) glt_ov.r_eval = 4096;
        if (glt_ov.top_k > 64) glt_ov.top_k = 64;
        if (glt_ov.tangent_dim > 6) glt_ov.tangent_dim = 6;
      }
      glt_res = glt_specialist.fit_embedded(
          cfg.task, out_dim, active_threads, cfg.seed + 41, glt_preset,
          grid_spec, train_grid, y_train, n_train,
          shared_fold_of, k_cv_shared, K_act, anchor.train_loo_eta, w_ptr,
          has_ext_val ? &val_grid : nullptr, glt_budget, cfg.verbose, cfg.log_fn,
          has_ext_val ? &val_base_eta : nullptr, step3_glt_ref, &eta_s3_combined,
          &glt_ov);
      if (glt_res.active || glt_res.res_active) {
        const bool compact_glt = (!non_iid_shift) && (K_act < k_cv_shared) && !eval_rows_act.empty();
        const int gN = non_iid_shift ? n_val : (compact_glt ? static_cast<int>(eval_rows_act.size()) : n_train);
        std::vector<double> gy_buf, gw_buf;
        Eigen::MatrixXd gs3_buf;
        if (compact_glt) {
          gy_buf.resize(gN);
          gs3_buf.resize(gN, out_dim);
          if (w_ptr) gw_buf.resize(gN);
          for (int i = 0; i < gN; ++i) {
            int r = eval_rows_act[i];
            gy_buf[i] = y_train[r];
            if (w_ptr) gw_buf[i] = w_ptr[r];
            gs3_buf.row(i) = eta_s3_combined.row(r);
          }
        }
        const double* gy_ptr = non_iid_shift ? y_val : (compact_glt ? gy_buf.data() : y_train);
        const double* gw_ptr = non_iid_shift ? nullptr : (compact_glt ? (w_ptr ? gw_buf.data() : nullptr) : w_ptr);
        const Eigen::MatrixXd& g_s3 = non_iid_shift ? eta_s3_val
                                                    : (compact_glt ? gs3_buf : eta_s3_combined);
        math::TSRefContext glt_ts_ctx;
        if (use_ts) glt_ts_ctx.init(cfg.task, gN, out_dim, gy_ptr, 1.0, gw_ptr);
        auto eval_glt_loss = [&](const Eigen::MatrixXd& eta_m, double& beta_o) -> double {
          beta_o = 1.0;
          if (use_ts) return math::compute_ts_refinement(cfg.task, gN, out_dim, eta_m.data(), gy_ptr, 1.0, &beta_o, &glt_ts_ctx, nullptr, nullptr, gw_ptr);
          return math::compute_task_loss_from_eta(cfg.task, gN, out_dim, eta_m.data(), gy_ptr, gw_ptr);
        };
        double s3_beta = 1.0;
        double s3_loss = eval_glt_loss(g_s3, s3_beta);
        const double glt_t_min = 1.00 + 0.85 / (1.0 + std::sqrt(static_cast<double>(std::max(1, gN)) / 800.0)) +
                                 (non_iid_shift ? 0.25 : 0.0);

        // Gate 1: Independent GLT Specialist (in Stage 5, let unified FinalBlend decide shrinkage weight)
        double best_alpha = 0.0;
        const bool is_s5_glt = (cfg.stage == AblationStage::Stage5_FullBlend);
        if (glt_res.active) {
          Eigen::MatrixXd gglt_buf;
          if (compact_glt) {
            gglt_buf.resize(gN, out_dim);
            for (int i = 0; i < gN; ++i) {
              int r = eval_rows_act[i];
              gglt_buf.row(i) = anchor.train_loo_eta.row(r) + glt_res.train_oof_delta.row(r);
            }
          }
          const Eigen::MatrixXd g_glt = non_iid_shift
                                            ? Eigen::MatrixXd(val_base_eta + glt_res.val_delta)
                                            : (compact_glt ? gglt_buf
                                                           : Eigen::MatrixXd(anchor.train_loo_eta + glt_res.train_oof_delta));
          const double a_grid[6] = {0.06, 0.12, 0.22, 0.40, 0.65, 1.00};
          for (int ai = 0; ai < 6; ++ai) {
            double a = a_grid[ai];
            Eigen::MatrixXd cand = (1.0 - a) * g_s3 + a * g_glt;
            double cb = 1.0;
            double cl = eval_glt_loss(cand, cb);
            math::PairedOOFResult pr = math::eval_paired_oof_improvement(
                cfg.task, gN, out_dim, g_s3.data(), cand.data(), gy_ptr, s3_beta, cb, gw_ptr);
            if (std::isfinite(cl) && cl < s3_loss - std::max(1e-12, 1e-6 * std::abs(s3_loss)) &&
                pr.mean_d > 0.0 && (is_s5_glt || pr.t_stat > glt_t_min)) {
              glt_specialist_active = true;
              best_alpha = a;
            }
          }
        }

        // Gate 2: Decoupled Residual-Transport GLT
        double best_res_alpha = 0.0;
        const double glt_res_t_min = is_s5_glt ? 0.25 : (glt_t_min + (non_iid_shift ? 0.0 : 0.35));
        if (glt_res.res_active) {
          Eigen::MatrixXd gglt_res_buf;
          if (compact_glt) {
            gglt_res_buf.resize(gN, out_dim);
            for (int i = 0; i < gN; ++i) {
              gglt_res_buf.row(i) = glt_res.train_oof_res_delta.row(eval_rows_act[i]);
            }
          }
          const Eigen::MatrixXd g_glt_res = non_iid_shift
                                                ? glt_res.val_res_delta
                                                : (compact_glt ? gglt_res_buf : glt_res.train_oof_res_delta);
          if (g_glt_res.rows() == gN && g_glt_res.cols() == out_dim) {
            const double a_res_grid[4] = {0.25, 0.50, 0.75, 1.00};
            double best_res_loss = s3_loss - std::max(1e-12, 1e-6 * std::abs(s3_loss));
            for (int ai = 0; ai < 4; ++ai) {
              double a = a_res_grid[ai];
              Eigen::MatrixXd cand = g_s3 + a * g_glt_res;
              double cb = 1.0;
              double cl = eval_glt_loss(cand, cb);
              math::PairedOOFResult pr = math::eval_paired_oof_improvement(
                  cfg.task, gN, out_dim, g_s3.data(), cand.data(), gy_ptr, s3_beta, cb, gw_ptr);
              if (std::isfinite(cl) && cl < best_res_loss &&
                  pr.mean_d > 0.0 && pr.t_stat > glt_res_t_min) {
                best_res_loss = cl;
                glt_res_active = true;
                best_res_alpha = a;
              }
            }
          }
        }

        if (glt_specialist_active) {
          d_glt_oob = glt_res.train_oof_delta;
          glt_neff_oob = glt_res.train_oof_neff;
          if (has_ext_val && glt_res.val_delta.rows() == n_val) {
            d_glt_val = glt_res.val_delta;
            glt_neff_val = glt_res.val_neff;
          }
        }
        if (glt_res_active) {
          d_glt_res_oob = glt_res.train_oof_res_delta;
          if (has_ext_val && glt_res.val_res_delta.rows() == n_val) {
            d_glt_res_val = glt_res.val_res_delta;
          }
        }
        if (K_act < k_cv_shared && (glt_specialist_active || glt_res_active)) {
          Eigen::VectorXd fill_neff;
          Eigen::MatrixXd fill_res_delta;
          Eigen::MatrixXd fill_delta = glt_specialist.predict_delta_grid(
              train_grid, n_train,
              glt_specialist_active ? &fill_neff : nullptr,
              glt_specialist_active ? &anchor.train_loo_eta : nullptr,
              glt_res_active ? &fill_res_delta : nullptr);
          for (int i = 0; i < n_train; ++i) {
            if (glt_specialist_active &&
                (shared_fold_of[i] >= K_act || !d_glt_oob.row(i).allFinite() || !std::isfinite(glt_neff_oob(i)))) {
              d_glt_oob.row(i) = fill_delta.row(i);
              glt_neff_oob(i) = fill_neff(i);
            }
            if (glt_res_active &&
                (shared_fold_of[i] >= K_act || !d_glt_res_oob.row(i).allFinite())) {
              d_glt_res_oob.row(i) = fill_res_delta.row(i);
            }
          }
        }

        if (glt_specialist_active) {
          if (cfg.verbose >= 1) {
            math::log_line(cfg.log_fn, "      [GLT Specialist] UCB-accepted into Step 4 (alpha=%.2f)\n", best_alpha);
          }
        } else if (glt_res.active && cfg.verbose >= 2) {
          math::log_line(cfg.log_fn, "      [GLT Specialist] UCB-rejected vs Step 3 (t <= %.2f)\n", glt_t_min);
        }
        if (glt_res_active) {
          if (cfg.verbose >= 1) {
            math::log_line(cfg.log_fn, "      [GLT ResTransport] UCB-accepted into Step 4 (alpha=%.2f, bw=%.2f, reg=%.1f, rt=%d)\n",
                           best_res_alpha, glt_specialist.res_bw_scale, glt_specialist.res_reg_mult, glt_specialist.res_tang_dim);
          }
        } else if (glt_res.res_active && cfg.verbose >= 2) {
          math::log_line(cfg.log_fn, "      [GLT ResTransport] UCB-rejected vs Step 3 (t <= %.2f)\n", glt_res_t_min);
        }

        if (!glt_specialist_active && !glt_res_active) {
          glt_specialist.reset();
        } else if (glt_specialist_active && !glt_res_active) {
          glt_specialist.clear_res_transport();
        } else if (!glt_specialist_active && glt_res_active) {
          glt_specialist.prune_to_residual_only();
        }
      }
    }
    double t_glt = elapsed_s(t_glt0, Clock::now());
    auto t_w20 = Clock::now();

    Eigen::VectorXd mf_ood_tr;
    if (s2_saturated) {
      wave1_obv_rounds = 0;
      wave2_rounds = 0;
      refine_n_cols = 0;
      refine_lat_cols = 0;
      refine_uses_psi_nn = false;
      refine_psi_nn_src = 0;
      refine_uses_sigma_res = false;
      refine_uses_sigma_dir = false;
      refine_uses_glt = false;
      w2a.train_oob_eta = w1_aligned_oob;
      w2b.train_oob_eta = w1_aligned_oob;
    } else {
      if (obv_ran_overlapped) {
        trunk_detail::ScopedThreadLogCapture::flush_to(obv_bg_logs, cfg.log_fn);
        w2a = std::move(w2a_overlapped);
        wave1_obv_rounds = w2a.best_rounds;
      } else if (cfg.obv_rounds == 0 || time_expired()) {
        if (cfg.obv_rounds != 0) stopped_early_by_time_limit = true;
        wave1_obv_rounds = 0;
        w2a.train_oob_eta = w1_aligned_oob;
        if (has_ext_val) w2a.val_eta = w1_aligned_val;
      } else {
        RegimeTreeConfig obv_cfg;
        ExternalValData obv_ext_val;
        build_obv_cfg_and_ext(obv_cfg, obv_ext_val);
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

      if (time_expired() || cfg.refine_n_rounds == 0) {
        if (time_expired()) stopped_early_by_time_limit = true;
        wave2_rounds = 0;
        refine_n_cols = 0;
        refine_lat_cols = 0;
        refine_uses_psi_nn = false;
        refine_psi_nn_src = 0;
        refine_uses_sigma_res = false;
        refine_uses_sigma_dir = false;
        refine_uses_glt = false;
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
        int k_raw = std::min(d_cols, static_cast<int>(std::lround(lerp_d(14.0, 20.0, std::min(1.0, u_log * 2.3)))));
        refine_raw_cols.assign(feat_order.begin(), feat_order.begin() + k_raw);

        int res_act_folds = 0, dir_act_folds = 0;
        for (const auto& ft : trunk.fold_trunks) {
          if (ft.active) ++res_act_folds;
        }
        for (const auto& ft : direct_trunk.fold_trunks) {
          if (ft.active) ++dir_act_folds;
        }
        // Only expose neural latent projections with complete active-fold OOF coverage (no partial-fold gaps or leakage)
        const bool dir_psi_ok = direct_trunk.active_model && dir_res.train_psi_nn.cols() > 0 && (dir_act_folds >= K_act);
        const bool res_psi_ok = trunk.active_model && tr_res.train_psi_nn.cols() > 0 && (res_act_folds >= K_act);
        refine_psi_nn_src = (dir_psi_ok && (!res_psi_ok || s3_dir_blend >= 0.5)) ? 2 : (res_psi_ok ? 1 : 0);
        refine_uses_psi_nn = (refine_psi_nn_src != 0);
        refine_uses_sigma_res = trunk.active_model && (res_act_folds >= K_act) && (tr_res.train_sigma_nn.size() == n_train);
        refine_uses_sigma_dir = direct_trunk.active_model && (dir_act_folds >= K_act) && (dir_res.train_sigma_nn.size() == n_train);
        refine_uses_glt = glt_specialist_active;
        Eigen::MatrixXd d_glt_rel_tr;
        if (refine_uses_glt) d_glt_rel_tr = (anchor.train_loo_eta + d_glt_oob) - w1_aligned_oob;
        const Eigen::MatrixXd* refine_psi_nn_tr = (refine_psi_nn_src == 1)
                                                      ? &tr_res.train_psi_nn
                                                      : ((refine_psi_nn_src == 2) ? &dir_res.train_psi_nn : nullptr);

        // Build shared supervised-denoised ConsensusGenieManifold for RefineTrees & UncertaintyHead
        Eigen::VectorXd mf_log_core_tr, mf_bridge_tr, mf_bres_tr, mf_margin_tr, mf_rival_bres_tr;
        std::vector<uint8_t> mf_reg_c_tr, mf_reg_f_tr;
        const int eff_n_mf = dup_clustered ? dup_n_groups : n_train;
        const bool try_manifold = (!dup_clustered) && (eff_n_mf >= 300) &&
                                   !(eff_preset == 1 && n_train > 12000) && !time_expired();
        if (try_manifold) {
          manifold_raw_cols.clear();
          manifold_col_weights.clear();
          const int k_mf_raw = std::min(d_cols, 16);
          double max_cs = 0.0;
          for (int k = 0; k < k_mf_raw; ++k) max_cs = std::max(max_cs, comb_score[feat_order[k]]);
          for (int k = 0; k < k_mf_raw; ++k) {
            int cj = feat_order[k];
            if (cj < 0 || cj >= static_cast<int>(grid_spec.cols.size())) continue;
            if (grid_spec.cols[cj].is_constant || grid_spec.cols[cj].is_categorical) continue;
            double rel = (max_cs > 1e-12) ? (comb_score[cj] / max_cs) : 1.0;
            float wt = static_cast<float>(std::sqrt(std::clamp(rel, 0.05, 1.0)));
            manifold_raw_cols.push_back(cj);
            manifold_col_weights.push_back(wt);
          }
          manifold_uses_psi_nn = (refine_psi_nn_tr != nullptr && refine_psi_nn_tr->cols() > 0);
          manifold_psi_nn_src = manifold_uses_psi_nn ? refine_psi_nn_src : 0;
          manifold_psi_cols = manifold_uses_psi_nn ? std::min<int>(static_cast<int>(refine_psi_nn_tr->cols()), 8) : 0;
          manifold_psi_scale = 0.75f;
          manifold_mca.fit_transform(grid_spec, train_grid, 6, 0.55f);

          Eigen::MatrixXf X_mf_tr = build_manifold_coords(train_grid, n_train, refine_psi_nn_tr);
          if (X_mf_tr.rows() == n_train && X_mf_tr.cols() >= 2) {
            const int mf_max_sup = (cfg.manifold_max_support > 0) ? std::max(64, cfg.manifold_max_support) : 65536;
            const bool mf_subsampled = (n_train > mf_max_sup);
            Eigen::MatrixXf X_mf_sub;
            std::vector<int> mf_sub_folds;
            const Eigen::MatrixXf* X_mf_idx_ptr = &X_mf_tr;
            const std::vector<int>* mf_idx_folds_ptr = &shared_fold_of;
            if (mf_subsampled) {
              std::vector<int> sub_idx = manifold::make_stratified_support_indices(
                  n_train, mf_max_sup, shared_fold_of, k_cv_shared,
                  y_train, cfg.task, out_dim, static_cast<uint64_t>(cfg.seed + 8209));
              const int n_sup = static_cast<int>(sub_idx.size());
              const int d_mf = static_cast<int>(X_mf_tr.cols());
              X_mf_sub.resize(n_sup, d_mf);
              mf_sub_folds.resize(n_sup);
              for (int j = 0; j < d_mf; ++j) {
                const float* src_col = X_mf_tr.col(j).data();
                float* dst_col = X_mf_sub.col(j).data();
                for (int si = 0; si < n_sup; ++si) dst_col[si] = src_col[sub_idx[si]];
              }
              for (int si = 0; si < n_sup; ++si) mf_sub_folds[si] = shared_fold_of[sub_idx[si]];
              X_mf_idx_ptr = &X_mf_sub;
              mf_idx_folds_ptr = &mf_sub_folds;
            }
            const int k_mf_g = (static_cast<int>(X_mf_idx_ptr->rows()) >= 4000) ? 16 : 14;
            manifold_index.build(*X_mf_idx_ptr, k_mf_g, static_cast<uint64_t>(cfg.seed + 8209),
                                 mf_idx_folds_ptr, std::min(5, k_cv_shared), 0.45f,
                                 0, nullptr, nullptr, nullptr, false, true);
            if (manifold_index.active && manifold_index.k_coarse >= 2 && manifold_index.k_fine >= 2) {
              std::vector<manifold::ConsensusGenieManifold::QueryTopology> topo_tr;
              manifold_index.query_topology_batch(X_mf_tr, 10, topo_tr, &shared_fold_of, mf_idx_folds_ptr);

              // Strictly fold-masked Step-3 residual per fine Genie basin (zero OOF leakage)
              const int kf = manifold_index.k_fine;
              std::vector<double> tot_r_sum(kf, 0.0), tot_r_cnt(kf, 0.0);
              std::vector<std::vector<double>> fold_r_sum(k_cv_shared, std::vector<double>(kf, 0.0));
              std::vector<std::vector<double>> fold_r_cnt(k_cv_shared, std::vector<double>(kf, 0.0));
              const double y_sd_mf = (cfg.task == TaskType::Regression && anchor.y_std > 1e-12) ? anchor.y_std : 1.0;
              for (int i = 0; i < n_train; ++i) {
                int f = shared_fold_of[i];
                if (f < 0 || f >= k_cv_shared || f >= K_act) continue;
                int b = static_cast<int>(topo_tr[i].reg_fine);
                if (b < 0 || b >= kf) continue;
                double ri = 0.0;
                if (cfg.task == TaskType::Regression) {
                  ri = (y_train[i] - eta_s3_combined(i, 0)) / y_sd_mf;
                } else if (cfg.task == TaskType::Binary) {
                  double e = std::clamp(eta_s3_combined(i, 0), -25.0, 25.0);
                  double p = 1.0 / (1.0 + std::exp(-e));
                  ri = ((y_train[i] > 0.5) ? 1.0 : 0.0) - p;
                } else {
                  int cls = std::clamp(static_cast<int>(std::llround(y_train[i])), 0, out_dim - 1);
                  double mx = eta_s3_combined(i, 0);
                  for (int c = 1; c < out_dim; ++c) mx = std::max(mx, eta_s3_combined(i, c));
                  double se = 0.0;
                  for (int c = 0; c < out_dim; ++c) se += std::exp(eta_s3_combined(i, c) - mx);
                  double pc = std::exp(eta_s3_combined(i, cls) - mx) / std::max(1e-12, se);
                  ri = 1.0 - pc;
                }
                if (!std::isfinite(ri)) ri = 0.0;
                double wi = w_ptr ? std::max(0.0, w_ptr[i]) : 1.0;
                tot_r_sum[b] += wi * ri;
                tot_r_cnt[b] += wi;
                fold_r_sum[f][b] += wi * ri;
                fold_r_cnt[f][b] += wi;
              }
              manifold_basin_res.assign(kf, 0.0);
              for (int b = 0; b < kf; ++b) {
                manifold_basin_res[b] = tot_r_sum[b] / (tot_r_cnt[b] + 8.0);
              }

              mf_log_core_tr.resize(n_train);
              mf_bridge_tr.resize(n_train);
              mf_bres_tr.resize(n_train);
              mf_margin_tr.resize(n_train);
              mf_rival_bres_tr.resize(n_train);
              mf_ood_tr.resize(n_train);
              mf_reg_c_tr.resize(n_train);
              mf_reg_f_tr.resize(n_train);
              for (int i = 0; i < n_train; ++i) {
                const auto& qt = topo_tr[i];
                mf_log_core_tr(i) = static_cast<double>(qt.log_core_dist);
                mf_bridge_tr(i) = static_cast<double>(qt.bridge_score);
                mf_margin_tr(i) = static_cast<double>(qt.margin);
                const double amb = manifold_index.has_margin_stats()
                                       ? std::clamp(1.0 - static_cast<double>(qt.margin), 0.0, 2.0)
                                       : 0.0;
                mf_ood_tr(i) = static_cast<double>(qt.bridge_score) +
                               0.35 * static_cast<double>(qt.log_core_dist) +
                               0.50 * amb;
                mf_reg_c_tr[i] = qt.reg_coarse;
                mf_reg_f_tr[i] = qt.reg_fine;
                int f = shared_fold_of[i];
                int b = static_cast<int>(qt.reg_fine);
                if (b >= 0 && b < kf && f >= 0 && f < k_cv_shared) {
                  double s_oof = tot_r_sum[b] - fold_r_sum[f][b];
                  double c_oof = std::max(0.0, tot_r_cnt[b] - fold_r_cnt[f][b]);
                  mf_bres_tr(i) = s_oof / (c_oof + 8.0);
                } else {
                  mf_bres_tr(i) = 0.0;
                }
                int rb = static_cast<int>(qt.reg_rival_fine);
                if (rb >= 0 && rb < kf && f >= 0 && f < k_cv_shared) {
                  double s_oof = tot_r_sum[rb] - fold_r_sum[f][rb];
                  double c_oof = std::max(0.0, tot_r_cnt[rb] - fold_r_cnt[f][rb]);
                  mf_rival_bres_tr(i) = s_oof / (c_oof + 8.0);
                } else {
                  mf_rival_bres_tr(i) = 0.0;
                }
              }
              // OOF basin-signal gate: only inject Genie micro-regimes into RefineTrees when
              // strictly fold-masked basin residuals correlate significantly with Step-3 residuals
              double mf_num = 0.0, mf_den_x = 0.0, mf_den_y = 0.0, mf_wsum = 0.0;
              double mf_mx = 0.0, mf_my = 0.0;
              std::vector<double> r_act_v, b_act_v, w_act_v;
              r_act_v.reserve(n_train);
              b_act_v.reserve(n_train);
              w_act_v.reserve(n_train);
              for (int i = 0; i < n_train; ++i) {
                int f = shared_fold_of[i];
                if (f < 0 || f >= K_act) continue;
                double ri = 0.0;
                if (cfg.task == TaskType::Regression) {
                  ri = (y_train[i] - eta_s3_combined(i, 0)) / y_sd_mf;
                } else if (cfg.task == TaskType::Binary) {
                  double e = std::clamp(eta_s3_combined(i, 0), -25.0, 25.0);
                  double p = 1.0 / (1.0 + std::exp(-e));
                  ri = ((y_train[i] > 0.5) ? 1.0 : 0.0) - p;
                } else {
                  int cls = std::clamp(static_cast<int>(std::llround(y_train[i])), 0, out_dim - 1);
                  double mx = eta_s3_combined(i, 0);
                  for (int c = 1; c < out_dim; ++c) mx = std::max(mx, eta_s3_combined(i, c));
                  double se = 0.0;
                  for (int c = 0; c < out_dim; ++c) se += std::exp(eta_s3_combined(i, c) - mx);
                  ri = 1.0 - (std::exp(eta_s3_combined(i, cls) - mx) / std::max(1e-12, se));
                }
                if (!std::isfinite(ri)) continue;
                double wi = w_ptr ? std::max(0.0, w_ptr[i]) : 1.0;
                double bi = mf_bres_tr(i);
                r_act_v.push_back(ri);
                b_act_v.push_back(bi);
                w_act_v.push_back(wi);
                mf_mx += wi * bi;
                mf_my += wi * ri;
                mf_wsum += wi;
              }
              double mf_t_stat = 0.0;
              if (mf_wsum > 16.0) {
                mf_mx /= mf_wsum;
                mf_my /= mf_wsum;
                for (size_t k = 0; k < r_act_v.size(); ++k) {
                  double dx = b_act_v[k] - mf_mx;
                  double dy = r_act_v[k] - mf_my;
                  mf_num += w_act_v[k] * dx * dy;
                  mf_den_x += w_act_v[k] * dx * dx;
                  mf_den_y += w_act_v[k] * dy * dy;
                }
                double r_corr = (mf_den_x > 1e-12 && mf_den_y > 1e-12)
                                    ? (mf_num / std::sqrt(mf_den_x * mf_den_y))
                                    : 0.0;
                if (r_corr > 0.0 && r_corr < 0.999999) {
                  mf_t_stat = r_corr * std::sqrt(std::max(1.0, mf_wsum - 2.0) / std::max(1e-9, 1.0 - r_corr * r_corr));
                }
              }
              // Also check if Genie fine regimes separate target classes/values out-of-fold
              // (valuable for Multiclass/curved manifolds where RefineTrees splits directly on basin IDs)
              const double mf_t_req = (cfg.task == TaskType::Multiclass) ? 1.10 : 1.35;
              if (mf_t_stat >= mf_t_req) {
                refine_uses_manifold = true;
                refine_uses_manifold_margin = manifold_index.has_margin_stats();
              }
              if (cfg.verbose >= 2) {
                math::log_line(cfg.log_fn,
                               "      [TabWeave Manifold] Built ConsensusGenieManifold (idx=%d/%d, d=%d, K_coarse=%d, K_fine=%d, basin_t=%.2f -> refine=%d)\n",
                               manifold_index.n_rows, n_train,
                               static_cast<int>(X_mf_tr.cols()), manifold_index.k_coarse, manifold_index.k_fine,
                               mf_t_stat, refine_uses_manifold ? 1 : 0);
              }
            }
          }
        }

        // Zero-leakage RefineTrees: pass pure unsupervised manifold topology & basin IDs (no target-residual mf_bres!)
        std::vector<double> X_lat_tr = build_refine_latent_matrix(
            n_train, anchor.train_psi, refine_psi_nn_tr, w1.train_u_oob, w1.train_tree_std,
            refine_uses_sigma_res ? &tr_res.train_sigma_nn : nullptr,
            refine_uses_sigma_dir ? &dir_res.train_sigma_nn : nullptr,
            refine_uses_glt ? &d_glt_rel_tr : nullptr,
            refine_uses_glt ? &glt_neff_oob : nullptr,
            &refine_lat_cols,
            refine_uses_manifold ? &mf_log_core_tr : nullptr,
            refine_uses_manifold ? &mf_bridge_tr : nullptr,
            nullptr,
            (refine_uses_manifold && refine_uses_manifold_margin) ? &mf_margin_tr : nullptr,
            nullptr);
        refine_lat_spec.fit_subsampled(X_lat_tr.data(), n_train, refine_lat_cols, 128, 65536);
        EncodedGrid refine_train_grid = assemble_refine_grid(
            train_grid, X_lat_tr, n_train, refine_grid_spec,
            refine_uses_manifold ? &mf_reg_c_tr : nullptr,
            refine_uses_manifold ? &mf_reg_f_tr : nullptr);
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
        w2_cfg.k_oob_folds = k_cv_shared;
        w2_cfg.active_folds = K_act;
        w2_cfg.shared_fold_of = &shared_fold_of;
        w2_cfg.max_depth = static_cast<int>(std::clamp(std::lround(lerp_d(3.0, 4.0, std::pow(u_log, 1.4))), 3L, 4L));
        w2_cfg.max_leaves = static_cast<int>(std::lround(lerp_d(6.0, 14.0, std::pow(u_log, 0.8))));
        w2_cfg.n_rounds = static_cast<int>(std::lround(lerp_d(120.0, 240.0, std::min(1.0, u_log * 1.75))));
        if (eff_preset == 1) {
          w2_cfg.n_rounds = std::clamp(w2_cfg.n_rounds / 3, 12, 40);
        } else if (eff_preset == 2) {
          w2_cfg.n_rounds = static_cast<int>(std::round(w2_cfg.n_rounds * 1.25));
        }
        w2_cfg.subsample = lerp_d(leaf_cfg.subsample, 0.65, std::max(0.0, (u_log - 0.75) / 0.25));
        w2_cfg.learning_rate = lerp_d(0.025, 0.040, std::max(0.0, (u_log - 0.75) / 0.25));
        w2_cfg.slope_lr = 0.018;
        w2_cfg.lr_decay_floor = 0.25;
        w2_cfg.fold_perm_seed = cfg.seed + 907;
        w2_cfg.lambda_level = lerp_d(10.0, 6.0, std::min(1.0, u_log * 4.0));
        w2_cfg.lambda_slope = lerp_d(24.0, 16.0, std::min(1.0, u_log * 4.0));
        w2_cfg.patience = std::max(12, static_cast<int>(std::lround(lerp_d(14.0, 18.0, std::min(1.0, u_log * 1.75)))));
        if (cfg.refine_n_rounds > 0) {
          w2_cfg.n_rounds = std::clamp(cfg.refine_n_rounds, 10, 2000);
        }
        if (std::isfinite(cfg.refine_lr_mult) && cfg.refine_lr_mult > 0.0) {
          const double rlm = std::clamp(cfg.refine_lr_mult, 0.1, 10.0);
          w2_cfg.learning_rate = std::clamp(w2_cfg.learning_rate * rlm, 1e-4, 0.5);
          w2_cfg.slope_lr = std::clamp(w2_cfg.slope_lr * rlm, 1e-4, 0.5);
        }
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
          Eigen::MatrixXd vd_glt_rel;
          if (refine_uses_glt) vd_glt_rel = (val_base_eta + d_glt_val) - w1_aligned_val;
          Eigen::VectorXd mf_lc_va, mf_br_va, mf_bres_va, mf_marg_va, mf_rbres_va;
          std::vector<uint8_t> mf_rc_va, mf_rf_va;
          if (refine_uses_manifold && manifold_index.active) {
            query_manifold_features_for_grid(val_grid, n_val, refine_psi_nn_v,
                                             &mf_lc_va, &mf_br_va, &mf_bres_va, &mf_rc_va, &mf_rf_va, nullptr,
                                             refine_uses_manifold_margin ? &mf_marg_va : nullptr,
                                             refine_uses_manifold_margin ? &mf_rbres_va : nullptr);
          }
          std::vector<double> X_lat_va = build_refine_latent_matrix(
              n_val, val_psi, refine_psi_nn_v, w1_val_u, w1_val_std,
              refine_uses_sigma_res ? &val_res_sig : nullptr,
              refine_uses_sigma_dir ? &val_dir_sig : nullptr,
              refine_uses_glt ? &vd_glt_rel : nullptr,
              refine_uses_glt ? &glt_neff_val : nullptr,
              nullptr,
              refine_uses_manifold ? &mf_lc_va : nullptr,
              refine_uses_manifold ? &mf_br_va : nullptr,
              nullptr,
              (refine_uses_manifold && refine_uses_manifold_margin) ? &mf_marg_va : nullptr,
              nullptr);
          DualFeatureGrid dummy_ref_spec;
          refine_val_grid = assemble_refine_grid(val_grid, X_lat_va, n_val, dummy_ref_spec,
                                                 refine_uses_manifold ? &mf_rc_va : nullptr,
                                                 refine_uses_manifold ? &mf_rf_va : nullptr);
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

    // Real Learned WeaveICL (TabR / ModernNCA full-modality multi-head metric attention specialist)
    // Fitted strictly out-of-fold BEFORE FinalBlend so simplex + QP jointly optimize its weight (IID & shift)
    Eigen::MatrixXd eta_icl_oob = Eigen::MatrixXd::Zero(n_train, out_dim);
    Eigen::MatrixXd eta_icl_val = has_ext_val ? Eigen::MatrixXd::Zero(n_val, out_dim) : Eigen::MatrixXd(0, out_dim);
    {
      const double icl_rem_sec = has_deadline ? std::chrono::duration<double>(deadline - Clock::now()).count() : 1e9;
      const bool try_icl = (!s2_saturated) && (!time_expired()) && (eff_preset != 1) &&
                           (n_train >= 60) &&
                           !(n_train > 25000 && cfg.task == TaskType::Multiclass && out_dim > 32) &&
                           (!has_deadline || icl_rem_sec >= std::max(0.5, std::min(8.0, 0.08 * eff_budget_sec)));
      if (try_icl) {
        auto t_icl0 = Clock::now();
        std::vector<double> icl_comb(d_cols, 0.0);
        {
          double s_sum = 0.0, t_sum = 0.0;
          for (int j = 0; j < d_cols; ++j) {
            if (j < static_cast<int>(anchor.feat_scores.size()) && anchor.feat_scores[j] > 0.0) s_sum += anchor.feat_scores[j];
            if (j < static_cast<int>(grid_spec.feat_gain_totals.size()) && grid_spec.feat_gain_totals[j] > 0.0) t_sum += grid_spec.feat_gain_totals[j];
          }
          for (int j = 0; j < d_cols; ++j) {
            double si = (s_sum > 1e-18 && j < static_cast<int>(anchor.feat_scores.size())) ? (std::max(0.0, anchor.feat_scores[j]) / s_sum) : 0.0;
            double ti = (t_sum > 1e-18 && j < static_cast<int>(grid_spec.feat_gain_totals.size())) ? (std::max(0.0, grid_spec.feat_gain_totals[j]) / t_sum) : si;
            icl_comb[j] = 0.40 * si + 0.60 * ti;
          }
        }
        std::vector<int> icl_feat_order(d_cols);
        std::iota(icl_feat_order.begin(), icl_feat_order.end(), 0);
        std::sort(icl_feat_order.begin(), icl_feat_order.end(), [&](int a, int b) {
          return (icl_comb[a] != icl_comb[b]) ? (icl_comb[a] > icl_comb[b]) : (a < b);
        });
        int res_act_f = 0, dir_act_f = 0;
        for (const auto& ft : trunk.fold_trunks) {
          if (ft.active) ++res_act_f;
        }
        for (const auto& ft : direct_trunk.fold_trunks) {
          if (ft.active) ++dir_act_f;
        }
        const bool icl_dir_ok = direct_trunk.active_model && dir_res.train_psi_nn.cols() > 0 && (dir_act_f >= K_act);
        const bool icl_res_ok = trunk.active_model && tr_res.train_psi_nn.cols() > 0 && (res_act_f >= K_act);
        const int icl_psi_src = (icl_dir_ok && (!icl_res_ok || s3_dir_blend >= 0.5)) ? 2 : (icl_res_ok ? 1 : 0);
        const Eigen::MatrixXd* icl_psi_nn = (icl_psi_src == 1)
                                                ? &tr_res.train_psi_nn
                                                : ((icl_psi_src == 2) ? &dir_res.train_psi_nn : nullptr);
        const Eigen::MatrixXd* val_icl_psi_nn = (icl_psi_src == 1)
                                                    ? &val_res_psi_nn
                                                    : ((icl_psi_src == 2) ? &val_dir_psi_nn : nullptr);
        const int icl_max_sup = static_cast<int>(std::clamp(
            std::lround(lerp_d((eff_preset == 2) ? 1536.0 : 1024.0, (eff_preset == 2) ? 3072.0 : 2048.0, u_log)),
            512L, 3072L));
        eta_icl_oob = weave_icl.fit_specialist(
            grid_spec, train_grid, n_train, out_dim, cfg.task, y_train, &anchor.disc_te,
            icl_psi_nn, &w1.train_u_oob, &anchor.train_psi,
            shared_fold_of, k_cv_shared, K_act, icl_feat_order, w_ptr,
            icl_max_sup, use_ts, icl_psi_src, cfg.eval_metric_code,
            static_cast<uint64_t>(cfg.seed + 9137),
            blend_shift ? &val_grid : nullptr,
            blend_shift ? val_icl_psi_nn : nullptr,
            blend_shift ? &w1_val_u : nullptr,
            blend_shift ? &val_psi : nullptr,
            blend_shift ? &eta_icl_val : nullptr);
        if (weave_icl.active && cfg.verbose >= 1) {
          double icl_m = blend_shift
                             ? math::compute_eval_metric(cfg.task, n_val, out_dim, eta_icl_val.data(), y_val, use_ts, nullptr)
                             : eval_active_metric(eta_icl_oob);
          math::log_line(cfg.log_fn,
                         "    [WeaveICL Specialist] Fit %d heads (d_in=%d [num=%d,te=%d,mca=%d,nn=%d], M=%d) | %s %s: %.6f (%.2fs)\n",
                         static_cast<int>(weave_icl.heads.size()), weave_icl.d_in,
                         static_cast<int>(weave_icl.raw_cols.size()), weave_icl.n_te_cols,
                         weave_icl.icl_mca.active ? weave_icl.icl_mca.out_dim : 0, weave_icl.n_psi_nn_cols,
                         weave_icl.n_support, blend_shift ? "ExtVal" : "OOB", mname, icl_m,
                         elapsed_s(t_icl0, Clock::now()));
        }
      }
    }

    Eigen::MatrixXd d_w1 = w1_aligned_oob - anchor.train_loo_eta;
    Eigen::MatrixXd d_res_nn = s2_saturated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_train, out_dim))
                                            : Eigen::MatrixXd(tr_res.train_oob_eta - w1_aligned_oob);
    Eigen::MatrixXd d_dir_nn = s2_saturated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_train, out_dim))
                                            : Eigen::MatrixXd(dir_res.train_oob_eta - w1_aligned_oob);
    Eigen::MatrixXd d_obv = s2_saturated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_train, out_dim))
                                         : Eigen::MatrixXd(w2a.train_oob_eta - w1_aligned_oob);
    Eigen::MatrixXd d_reftrees = s2_saturated ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_train, out_dim))
                                              : Eigen::MatrixXd(w2b.train_oob_eta - eta_s3_combined);
    Eigen::MatrixXd d_glt = (s2_saturated || !glt_specialist_active)
                                ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_train, out_dim))
                                : Eigen::MatrixXd((anchor.train_loo_eta + d_glt_oob) - w1_aligned_oob);
    Eigen::MatrixXd d_glt_res = (s2_saturated || !glt_res_active)
                                    ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_train, out_dim))
                                    : d_glt_res_oob;
    Eigen::MatrixXd d_icl = (s2_saturated || !weave_icl.active)
                                ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_train, out_dim))
                                : Eigen::MatrixXd(eta_icl_oob - w1_aligned_oob);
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
      Eigen::MatrixXd vd_glt = (s2_saturated || !glt_specialist_active)
                                   ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_val, out_dim))
                                   : Eigen::MatrixXd((val_base_eta + d_glt_val) - w1_aligned_val);
      Eigen::MatrixXd vd_glt_res = (s2_saturated || !glt_res_active)
                                       ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_val, out_dim))
                                       : d_glt_res_val;
      Eigen::MatrixXd vd_icl = (s2_saturated || !weave_icl.active)
                                   ? Eigen::MatrixXd(Eigen::MatrixXd::Zero(n_val, out_dim))
                                   : Eigen::MatrixXd(eta_icl_val - w1_aligned_val);
      fit_consolidation(n_val, y_val, val_base_eta, vd_w1, vd_res_nn, vd_dir_nn, vd_obv, vd_reftrees, vd_glt, vd_glt_res, vd_icl,
                        s3_dir_blend, w1_val_std, glt_neff_val, &cons_val_eta, nullptr, true, nullptr);
      cons_oob_eta = cons_w[0] * anchor.train_loo_eta + cons_w[1] * d_w1 + cons_w[2] * d_res_nn +
                     cons_w[3] * d_dir_nn + cons_w[4] * d_obv + cons_w[5] * d_reftrees +
                     cons_w_glt * d_glt + cons_w_glt_res * d_glt_res + cons_w_icl * d_icl;
      if (use_consolidation && std::abs(cons_w_gate) > 1e-9 && w1.train_tree_std.size() == n_train) {
        Eigen::VectorXd u_g_tr = compute_uncertainty_gate(w1.train_tree_std);
        const Eigen::MatrixXd& g_src = (cons_gate_src == 3) ? d_dir_nn : d_res_nn;
        for (int c = 0; c < out_dim; ++c) cons_oob_eta.col(c).array() += cons_w_gate * u_g_tr.array() * g_src.col(c).array();
      }
      if (use_consolidation && std::abs(cons_w_neff_gate) > 1e-9 && glt_specialist_active && glt_neff_oob.size() == n_train) {
        Eigen::VectorXd u_ng_tr = compute_neff_gate(glt_neff_oob);
        for (int c = 0; c < out_dim; ++c) cons_oob_eta.col(c).array() += cons_w_neff_gate * u_ng_tr.array() * d_glt.col(c).array();
      }
      if (use_consolidation && (cfg.task == TaskType::Regression || cfg.task == TaskType::Binary)) {
        cons_oob_eta.array() += cons_bias;
      }
    } else {
      fit_consolidation(n_train, y_train, anchor.train_loo_eta, d_w1, d_res_nn, d_dir_nn, d_obv, d_reftrees, d_glt, d_glt_res, d_icl,
                        s3_dir_blend, w1.train_tree_std, glt_neff_oob, &cons_oob_eta, w_ptr, false,
                        (K_act < k_cv_shared) ? &eval_rows_act : nullptr,
                        dup_clustered ? &shared_fold_of : nullptr, dup_clustered ? k_cv_shared : -1);
    }

    // Prune WeaveICL when FinalBlend assigns zero weight (0 bytes serialized, 0 ms at test time)
    if (weave_icl.active && (!use_consolidation || std::abs(cons_w_icl) <= 1e-12)) {
      weave_icl.reset();
      cons_w_icl = 0.0;
    }

    double t_coevo = elapsed_s(t_w20, Clock::now());
    if (cfg.verbose >= 1) {
      double s5_m = blend_shift
                        ? math::compute_eval_metric(cfg.task, n_val, out_dim, cons_val_eta.data(), y_val, use_ts, nullptr)
                        : eval_active_metric(cons_oob_eta);
      math::log_line(cfg.log_fn,
                     "    [TabWeave C++ %s] Step 4/4 (FinalBlend) | refine=(obv=%d,ref=%d,glt=%d,rglt=%d,icl=%.2f,mca=%d,sws=%d), w=[%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,glt=%.2f,rglt=%.2f,icl=%.2f], gate=%+.2f, ngate=%+.2f | %s %s: %.6f (%.3fs)\n",
                     tname, wave1_obv_rounds, wave2_rounds, glt_specialist_active ? 1 : 0, glt_res_active ? 1 : 0,
                     weave_icl.active ? cons_w_icl : 0.0,
                     manifold_mca.active ? manifold_mca.out_dim : 0,
                     manifold_index.active ? manifold_index.k_coarse : 0,
                     cons_w[0], cons_w[1], cons_w[2], cons_w[3], cons_w[4], cons_w[5], cons_w_glt, cons_w_glt_res, cons_w_icl,
                     cons_w_gate, cons_w_neff_gate,
                     blend_shift ? "ExtVal" : "OOB", mname, s5_m, t_coevo);
    }

    // Calibrate temperature BEFORE UncertaintyHead so Binary uncertainty sees calibrated p*(1-p)
    if (blend_shift) {
      calibrate_temperature(n_val, y_val, cons_val_eta, tname, nullptr, true, nullptr, -1);
    } else {
      calibrate_temperature_on_active(n_train, y_train, cons_oob_eta, tname, w_ptr, false,
                                      (K_act < k_cv_shared) ? &eval_rows_act : nullptr,
                                      dup_clustered ? &shared_fold_of : nullptr, dup_clustered ? k_cv_shared : -1);
    }
    update_yj_default_sigma(cons_oob_eta, y_train, (K_act < k_cv_shared) ? &eval_rows_act : nullptr, w_ptr);
    {
      Eigen::MatrixXd cal_oob_eta = cons_oob_eta;
      if (cfg.task != TaskType::Regression) apply_calibration_inplace(cal_oob_eta);
      Eigen::VectorXd nn_std_s5 = compute_blended_nn_std(cons_w[2], cons_w[3]);
      finalize_uncertainty_head(train_grid, cal_oob_eta,
                                (w1.train_tree_std.size() == n_train) ? &w1.train_tree_std : nullptr,
                                &nn_std_s5,
                                (mf_ood_tr.size() == n_train) ? &mf_ood_tr : nullptr);
    }
    // Prune unused ManifoldIndex so non-manifold datasets pay 0 bytes serialized & 0 ms at test time
    {
      const bool keep_mf_w2 = refine_uses_manifold && (wave2_rounds > 0) &&
                              (!use_consolidation || std::abs(cons_w[5]) > 1e-12);
      const bool keep_mf_unc = uncertainty_head.active && (uncertainty_head.c_mf > 1e-12);
      if (!keep_mf_w2 && !keep_mf_unc) {
        manifold_index.reset();
        manifold_mca.reset();
        refine_uses_manifold = false;
        refine_uses_manifold_margin = false;
        manifold_uses_psi_nn = false;
        manifold_psi_nn_src = 0;
        manifold_psi_cols = 0;
        manifold_raw_cols.clear();
        manifold_col_weights.clear();
        manifold_basin_res.clear();
      }
    }
    record_oof_preds(cons_oob_eta, &shared_fold_of, K_act, &train_grid);
    anchor.clear_train_cache();
    is_fitted = true;

    double t_total = elapsed_s(t_start, Clock::now());
    if (cfg.verbose >= 1) {
      math::log_line(cfg.log_fn,
                     "    [TabWeave Profile (threads=%d)] Total: %.3fs | Grid: %.3fs | SmoothBase: %.3fs | Trees: %.3fs | MLP: %.3fs | GLT: %.3fs | FinalBlend: %.3fs\n",
                     active_threads, t_total, t_grid, t_anchor, t_for, t_trunk, t_glt, t_coevo);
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

  void update_yj_default_sigma(const Eigen::MatrixXd& oob_eta, const double* y_w,
                               const std::vector<int>* act_rows, const double* sw) {
    if (cfg.task != TaskType::Regression || !yj_transform.active || !y_w || oob_eta.rows() <= 0) return;
    const int N = static_cast<int>(oob_eta.rows());
    double ss = 0.0, ws = 0.0;
    if (act_rows && !act_rows->empty()) {
      for (int r : *act_rows) {
        if (r < 0 || r >= N) continue;
        double d = y_w[r] - oob_eta(r, 0);
        if (!std::isfinite(d)) continue;
        double wi = sw ? std::max(0.0, sw[r]) : 1.0;
        ss += wi * d * d;
        ws += wi;
      }
    } else {
      for (int r = 0; r < N; ++r) {
        double d = y_w[r] - oob_eta(r, 0);
        if (!std::isfinite(d)) continue;
        double wi = sw ? std::max(0.0, sw[r]) : 1.0;
        ss += wi * d * d;
        ws += wi;
      }
    }
    yj_transform.sigma_z_def = (ws > 1e-12) ? std::clamp(std::sqrt(ss / ws), 1e-4, 3.0) : 0.0;
  }

  void record_oof_preds(const Eigen::MatrixXd& raw_oob_eta,
                        const std::vector<int>* shared_fold_of_ptr = nullptr,
                        int k_act = -1,
                        const EncodedGrid* tgrid_ptr = nullptr) {
    int n_rows = static_cast<int>(raw_oob_eta.rows());
    if (n_rows <= 0) {
      train_oof_preds.resize(0, out_dim);
      return;
    }
    Eigen::MatrixXd eta = raw_oob_eta;
    apply_calibration_inplace(eta);
    train_oof_preds.resize(n_rows, out_dim);
    if (cfg.task == TaskType::Regression && yj_transform.active) {
      Eigen::VectorXd se_vec;
      if (tgrid_ptr && uncertainty_head.active) {
        se_vec = uncertainty_head.predict_se(*tgrid_ptr, nullptr, nullptr, nullptr);
      }
      for (int i = 0; i < n_rows; ++i) {
        double sig_w = (se_vec.size() == n_rows && std::isfinite(se_vec(i)))
                           ? se_vec(i)
                           : yj_transform.sigma_z_def;
        train_oof_preds(i, 0) = yj_transform.inverse_gh7(eta(i, 0), sig_w);
      }
    } else {
      math::logits_to_predictions(cfg.task, n_rows, out_dim, eta.data(), train_oof_preds.data());
    }
    if (shared_fold_of_ptr && k_act > 0 && static_cast<int>(shared_fold_of_ptr->size()) == n_rows) {
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      for (int i = 0; i < n_rows; ++i) {
        if ((*shared_fold_of_ptr)[i] >= k_act || !raw_oob_eta.row(i).allFinite()) {
          train_oof_preds.row(i).setConstant(qnan);
        }
      }
    }
  }

  Eigen::MatrixXd predict_logits(const double* X_test_col_major, int n_test, int d_cols) const {
    if (n_test <= 0) return Eigen::MatrixXd(0, out_dim);
    if (cfg.task == TaskType::Regression && yj_transform.active) {
      return predict(X_test_col_major, n_test, d_cols);
    }
    Eigen::MatrixXd eta = predict_raw_logits(X_test_col_major, n_test, d_cols);
    apply_calibration_inplace(eta);
    return eta;
  }

  // Returns column-major predictions (N x out_dim): raw value for Regression, P(y=1) for Binary, Probs for Multiclass
  Eigen::MatrixXd predict(const double* X_test_col_major, int n_test, int d_cols) const {
    if (n_test <= 0) return Eigen::MatrixXd(0, out_dim);
    if (cfg.task == TaskType::Regression && yj_transform.active) {
      Eigen::MatrixXd preds;
      Eigen::VectorXd se_tmp;
      predict_with_se(X_test_col_major, n_test, d_cols, preds, se_tmp);
      return preds;
    }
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
    if (cfg.task == TaskType::Regression && yj_transform.active) {
      Eigen::VectorXd se_tmp;
      predict_with_se(X_test_col_major, n_test, d_cols, preds_out, se_tmp);
      constexpr double kH = 0.25;
      for (int i = 0; i < n_test; ++i) {
        double w = eta(i, 0);
        double slope = 0.5 * std::abs(yj_transform.inverse_direct(w + kH) - yj_transform.inverse_direct(w - kH)) / kH;
        if (!std::isfinite(slope)) slope = 1.0;
        if (i < tree_std_out.size()) tree_std_out(i) *= slope;
        if (i < nn_std_out.size()) nn_std_out(i) *= slope;
      }
      return;
    }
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
      Eigen::VectorXd cts, cns, cmf;
      const bool want_mf_se = uncertainty_head.active && (uncertainty_head.c_mf > 1e-12) && manifold_index.active;
      Eigen::MatrixXd chunk_eta = predict_raw_logits_grid(chunk_grid, len, &cts, &cns, want_mf_se ? &cmf : nullptr);
      Eigen::VectorXd cse = uncertainty_head.predict_se(chunk_grid, &cts, &cns, want_mf_se ? &cmf : nullptr);
      for (int c = 0; c < out_dim; ++c) {
        std::memcpy(eta.col(c).data() + off, chunk_eta.col(c).data(), static_cast<size_t>(len) * sizeof(double));
      }
      if (cse.size() == len) {
        std::memcpy(se_out.data() + off, cse.data(), static_cast<size_t>(len) * sizeof(double));
      }
    }
    apply_calibration_inplace(eta);
    preds_out.resize(n_test, out_dim);
    if (cfg.task == TaskType::Regression && yj_transform.active) {
      for (int i = 0; i < n_test; ++i) {
        double sig_w = (uncertainty_head.active && std::isfinite(se_out(i)))
                           ? se_out(i)
                           : yj_transform.sigma_z_def;
        double mu_y = 0.0, se_y = 0.0;
        yj_transform.inverse_gh7_with_se(eta(i, 0), sig_w, mu_y, se_y);
        preds_out(i, 0) = mu_y;
        se_out(i) = se_y;
      }
    } else {
      math::logits_to_predictions(cfg.task, n_test, out_dim, eta.data(), preds_out.data());
    }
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
    // Weight SmoothBase vs Tree specialist importances according to actual FinalBlend simplex shares
    double w_smooth_share = 0.45;
    double w_tree_share = 0.55;
    if (use_consolidation) {
      double pi_0 = std::max(0.0, cons_w[0] - cons_w[1]);
      double pi_tree = std::max(0.0, cons_w[1] - cons_w[2] - cons_w[3] - cons_w[4] - cons_w_glt) +
                       std::max(0.0, cons_w[4]) + std::max(0.0, cons_w[5]);
      double tot = pi_0 + pi_tree;
      if (tot > 1e-6) {
        w_smooth_share = std::clamp(0.20 + 0.60 * (pi_0 / tot), 0.15, 0.85);
        w_tree_share = 1.0 - w_smooth_share;
      }
    }
    std::vector<double> out(n_features, 0.0);
    for (int j = 0; j < n_features; ++j) {
      out[j] = w_smooth_share * spec_imp[j] + w_tree_share * (tree_imp[j] / tree_sum);
    }
    return out;
  }

private:
  struct EntityIdGroupResult {
    bool active = false;
    int primary_col = -1;
    int n_groups = 0;
    int clustered_rows = 0;
    double mean_rows_per_group = 0.0;
    std::vector<int> matched_cols;
    std::vector<int> fold_of;
  };

  EntityIdGroupResult detect_entity_id_group_folds(const double* X_tr,
                                                   const double* y_tr,
                                                   int N,
                                                   int D,
                                                   int K_cv,
                                                   uint64_t seed,
                                                   const double* X_val = nullptr,
                                                   int n_val = 0) const {
    EntityIdGroupResult res;
    if (N < 40 || D < 2 || K_cv < 2 || !X_tr || !y_tr ||
        static_cast<int>(grid_spec.cols.size()) != D) {
      return res;
    }

    std::vector<int> cont_cols;
    for (int c = 0; c < D && static_cast<int>(cont_cols.size()) < 64; ++c) {
      if (!grid_spec.cols[c].is_categorical && !grid_spec.cols[c].is_constant &&
          grid_spec.cols[c].n_bins >= 16) {
        cont_cols.push_back(c);
      }
    }

    int best_col = -1;
    bool best_is_crit_a = false;
    double best_dup_frac = -1.0;
    int best_k_dup = 0;
    int best_n_dup_rows = 0;
    double best_mean_cnt = 0.0;
    std::vector<std::vector<int>> best_groups;

    std::vector<std::pair<int64_t, int>> kv;
    std::vector<int> miss_rows;
    std::vector<int64_t> u_keys;
    std::vector<std::pair<int, int>> dup_spans;

    for (int j = 0; j < D; ++j) {
      if (!grid_spec.cols[j].is_categorical || grid_spec.cols[j].is_constant) continue;
      const double* col = X_tr + static_cast<size_t>(j) * static_cast<size_t>(N);
      kv.clear();
      miss_rows.clear();
      kv.reserve(static_cast<size_t>(N));
      for (int i = 0; i < N; ++i) {
        double v = col[i];
        if (std::isfinite(v) && std::abs(v - std::round(v)) <= 1e-6 && std::abs(v) <= 9e15) {
          kv.emplace_back(static_cast<int64_t>(std::llround(v)), i);
        } else {
          miss_rows.push_back(i);
        }
      }
      const int n_valid = static_cast<int>(kv.size());
      if (n_valid < std::max(40, static_cast<int>(0.80 * N))) continue;

      std::sort(kv.begin(), kv.end());
      u_keys.clear();
      dup_spans.clear();
      int max_cnt = 0;
      int n_dup_rows = 0;
      for (int r0 = 0; r0 < n_valid; ) {
        const int64_t key = kv[static_cast<size_t>(r0)].first;
        int r1 = r0 + 1;
        while (r1 < n_valid && kv[static_cast<size_t>(r1)].first == key) ++r1;
        const int cnt = r1 - r0;
        u_keys.push_back(key);
        if (cnt > max_cnt) max_cnt = cnt;
        if (cnt >= 2) {
          dup_spans.emplace_back(r0, r1);
          n_dup_rows += cnt;
        }
        r0 = r1;
      }

      const int K_u = static_cast<int>(u_keys.size());
      const int K_dup = static_cast<int>(dup_spans.size());
      if (K_u < std::max(16, 2 * K_cv) || K_u > n_valid / 2) continue;
      if (K_dup < std::max(10, 2 * K_cv)) continue;
      const int dof_within = n_dup_rows - K_dup;
      if (dof_within < 40) continue;
      const double dup_frac = static_cast<double>(n_dup_rows) / static_cast<double>(N);
      if (dup_frac < 0.50) continue;
      const double mean_cnt = static_cast<double>(n_valid) / static_cast<double>(K_u);
      if (mean_cnt < 2.0 || mean_cnt > 500.0) continue;
      if (max_cnt > std::max(64, N / 6)) continue;

      // External validation overlap guard: recurring entities across train & val -> keep ID feature
      if (X_val != nullptr && n_val >= 16) {
        const double* vcol = X_val + static_cast<size_t>(j) * static_cast<size_t>(n_val);
        int n_vf = 0, n_v_seen = 0;
        for (int i = 0; i < n_val; ++i) {
          double v = vcol[i];
          if (std::isfinite(v) && std::abs(v - std::round(v)) <= 1e-6 && std::abs(v) <= 9e15) {
            ++n_vf;
            int64_t key_v = static_cast<int64_t>(std::llround(v));
            if (std::binary_search(u_keys.begin(), u_keys.end(), key_v)) ++n_v_seen;
          }
        }
        if (n_vf >= 16 && static_cast<double>(n_v_seen) / static_cast<double>(n_vf) >= 0.30) {
          continue;
        }
      }

      // Criterion A: Entity-level target invariance
      bool crit_a = false;
      if (cfg.task == TaskType::Regression || cfg.task == TaskType::Binary) {
        double sum_y = 0.0;
        for (int p = 0; p < n_valid; ++p) sum_y += y_tr[kv[static_cast<size_t>(p)].second];
        const double ym = sum_y / static_cast<double>(n_valid);
        double ss_tot = 0.0;
        for (int p = 0; p < n_valid; ++p) {
          double d = y_tr[kv[static_cast<size_t>(p)].second] - ym;
          ss_tot += d * d;
        }
        const double y_var = ss_tot / static_cast<double>(n_valid);
        if (y_var > 1e-12) {
          double within_ss = 0.0;
          for (const auto& sp : dup_spans) {
            double gs = 0.0;
            for (int p = sp.first; p < sp.second; ++p) gs += y_tr[kv[static_cast<size_t>(p)].second];
            const double gm = gs / static_cast<double>(sp.second - sp.first);
            for (int p = sp.first; p < sp.second; ++p) {
              double d = y_tr[kv[static_cast<size_t>(p)].second] - gm;
              within_ss += d * d;
            }
          }
          const double wy_ratio = (within_ss / static_cast<double>(dof_within)) / y_var;
          crit_a = (wy_ratio <= 0.02);
        }
      } else {
        const int nc = std::max(2, out_dim);
        std::vector<int> g_cnt(nc, 0);
        for (int p = 0; p < n_valid; ++p) {
          int cl = std::clamp(static_cast<int>(std::llround(y_tr[kv[static_cast<size_t>(p)].second])), 0, nc - 1);
          g_cnt[static_cast<size_t>(cl)]++;
        }
        const int max_g = *std::max_element(g_cnt.begin(), g_cnt.end());
        const double p_max = static_cast<double>(max_g) / static_cast<double>(n_valid);
        std::vector<int> loc_cnt(nc, 0);
        std::vector<int> touched;
        touched.reserve(16);
        int64_t modal_hits = 0;
        for (const auto& sp : dup_spans) {
          touched.clear();
          int best_mc = 0;
          for (int p = sp.first; p < sp.second; ++p) {
            int cl = std::clamp(static_cast<int>(std::llround(y_tr[kv[static_cast<size_t>(p)].second])), 0, nc - 1);
            int c_now = ++loc_cnt[static_cast<size_t>(cl)];
            if (c_now == 1) touched.push_back(cl);
            if (c_now > best_mc) best_mc = c_now;
          }
          for (int cl : touched) loc_cnt[static_cast<size_t>(cl)] = 0;
          modal_hits += best_mc;
        }
        const double purity = static_cast<double>(modal_hits) / static_cast<double>(n_dup_rows);
        crit_a = (purity >= 0.985 && purity >= std::min(0.995, p_max + 0.15));
      }

      // Criterion B: Longitudinal trajectory entity ID (entity-static + time-varying continuous covariates)
      bool crit_b = false;
      if (!crit_a && K_u >= 200 && K_dup >= 100 && mean_cnt >= 2.5 && mean_cnt <= 250.0 &&
          dof_within >= 200 && cont_cols.size() >= 3u) {
        const int M_grp = std::min(K_dup, 4096);
        std::vector<std::pair<int, int>> samp_spans(static_cast<size_t>(M_grp));
        for (int m = 0; m < M_grp; ++m) {
          samp_spans[static_cast<size_t>(m)] = dup_spans[static_cast<size_t>((static_cast<int64_t>(m) * K_dup) / M_grp)];
        }
        int n_static_cont = 0;
        int n_varying_cont = 0;
        for (int c : cont_cols) {
          const double* xcol = X_tr + static_cast<size_t>(c) * static_cast<size_t>(N);
          double gx_sum = 0.0;
          int64_t gx_cnt = 0;
          for (const auto& sp : samp_spans) {
            for (int p = sp.first; p < sp.second; ++p) {
              double xv = xcol[kv[static_cast<size_t>(p)].second];
              if (std::isfinite(xv)) {
                gx_sum += xv;
                ++gx_cnt;
              }
            }
          }
          if (gx_cnt < 100) continue;
          const double gx_mean = gx_sum / static_cast<double>(gx_cnt);
          double gx_ss = 0.0;
          double wx_ss = 0.0;
          int64_t xdof = 0;
          for (const auto& sp : samp_spans) {
            double gs = 0.0;
            int gc = 0;
            for (int p = sp.first; p < sp.second; ++p) {
              double xv = xcol[kv[static_cast<size_t>(p)].second];
              if (std::isfinite(xv)) {
                double dg = xv - gx_mean;
                gx_ss += dg * dg;
                gs += xv;
                ++gc;
              }
            }
            if (gc >= 2) {
              const double gm = gs / static_cast<double>(gc);
              for (int p = sp.first; p < sp.second; ++p) {
                double xv = xcol[kv[static_cast<size_t>(p)].second];
                if (std::isfinite(xv)) {
                  double dw = xv - gm;
                  wx_ss += dw * dw;
                }
              }
              xdof += (gc - 1);
            }
          }
          const double x_var = gx_ss / static_cast<double>(gx_cnt);
          if (xdof >= 100 && x_var > 1e-12) {
            const double wx_ratio = (wx_ss / static_cast<double>(xdof)) / x_var;
            if (grid_spec.cols[c].n_bins >= 32 && wx_ratio <= 0.001) ++n_static_cont;
            if (wx_ratio >= 0.70) ++n_varying_cont;
          }
        }
        crit_b = (n_static_cont >= 2 && n_varying_cont >= 1);
      }

      if (!crit_a && !crit_b) continue;
      res.matched_cols.push_back(j);

      const bool is_better = (best_col < 0) ||
                             (crit_a && !best_is_crit_a) ||
                             (crit_a == best_is_crit_a && dup_frac > best_dup_frac + 1e-12) ||
                             (crit_a == best_is_crit_a && std::abs(dup_frac - best_dup_frac) <= 1e-12 && K_dup > best_k_dup);
      if (is_better) {
        best_col = j;
        best_is_crit_a = crit_a;
        best_dup_frac = dup_frac;
        best_k_dup = K_dup;
        best_n_dup_rows = n_dup_rows;
        best_mean_cnt = mean_cnt;
        best_groups.clear();
        best_groups.reserve(static_cast<size_t>(K_u) + miss_rows.size());
        for (int r0 = 0; r0 < n_valid; ) {
          const int64_t key = kv[static_cast<size_t>(r0)].first;
          int r1 = r0 + 1;
          while (r1 < n_valid && kv[static_cast<size_t>(r1)].first == key) ++r1;
          std::vector<int> grp;
          grp.reserve(static_cast<size_t>(r1 - r0));
          for (int p = r0; p < r1; ++p) grp.push_back(kv[static_cast<size_t>(p)].second);
          std::sort(grp.begin(), grp.end());
          best_groups.push_back(std::move(grp));
          r0 = r1;
        }
        for (int mr : miss_rows) {
          best_groups.push_back(std::vector<int>{mr});
        }
      }
    }

    if (res.matched_cols.empty()) return res;

    res.fold_of = build_stratified_group_folds(best_groups, y_tr, N, K_cv, seed);
    res.active = true;
    res.primary_col = best_col;
    res.n_groups = static_cast<int>(best_groups.size());
    res.clustered_rows = best_n_dup_rows;
    res.mean_rows_per_group = best_mean_cnt;
    return res;
  }

  std::vector<int> build_stratified_group_folds(const std::vector<std::vector<int>>& groups,
                                                const double* y_tr,
                                                int N,
                                                int K_cv,
                                                uint64_t seed) const {
    const int n_grp = static_cast<int>(groups.size());
    struct CompInfo {
      int gid = 0;
      int bucket = 0;
      int size = 0;
      int min_row = 0;
      double reg_mean = 0.0;
    };
    std::vector<CompInfo> comps(static_cast<size_t>(n_grp));
    for (int g = 0; g < n_grp; ++g) {
      const auto& grp = groups[static_cast<size_t>(g)];
      comps[static_cast<size_t>(g)].gid = g;
      comps[static_cast<size_t>(g)].size = static_cast<int>(grp.size());
      comps[static_cast<size_t>(g)].min_row = grp[0];
      if (cfg.task == TaskType::Regression) {
        double s = 0.0;
        for (int r : grp) s += y_tr[r];
        comps[static_cast<size_t>(g)].reg_mean = s / static_cast<double>(grp.size());
      } else if (cfg.task == TaskType::Binary) {
        int pos = 0;
        for (int r : grp) {
          if (y_tr[r] > 0.5) ++pos;
        }
        comps[static_cast<size_t>(g)].bucket = (pos == 0) ? 0 : ((pos == static_cast<int>(grp.size())) ? 2 : 1);
      } else {
        const int nc = std::max(2, out_dim);
        std::vector<int> cnt(nc, 0);
        for (int r : grp) cnt[static_cast<size_t>(std::clamp(static_cast<int>(std::llround(y_tr[r])), 0, nc - 1))]++;
        comps[static_cast<size_t>(g)].bucket = static_cast<int>(std::max_element(cnt.begin(), cnt.end()) - cnt.begin());
      }
    }
    if (cfg.task == TaskType::Regression) {
      std::vector<int> rord(static_cast<size_t>(n_grp));
      std::iota(rord.begin(), rord.end(), 0);
      std::sort(rord.begin(), rord.end(), [&](int a, int b) noexcept {
        if (comps[static_cast<size_t>(a)].reg_mean != comps[static_cast<size_t>(b)].reg_mean) {
          return comps[static_cast<size_t>(a)].reg_mean < comps[static_cast<size_t>(b)].reg_mean;
        }
        return comps[static_cast<size_t>(a)].min_row < comps[static_cast<size_t>(b)].min_row;
      });
      const int n_bkt = std::min(10, std::max(2, n_grp / K_cv));
      for (int pos = 0; pos < n_grp; ++pos) {
        comps[static_cast<size_t>(rord[static_cast<size_t>(pos)])].bucket =
            std::min(n_bkt - 1, static_cast<int>((static_cast<int64_t>(pos) * n_bkt) / n_grp));
      }
    }

    std::sort(comps.begin(), comps.end(), [&](const CompInfo& a, const CompInfo& b) noexcept {
      if (a.bucket != b.bucket) return a.bucket < b.bucket;
      if (a.size != b.size) return a.size > b.size;
      uint64_t ha = math::splitmix64(seed ^ static_cast<uint64_t>(a.min_row + 1));
      uint64_t hb = math::splitmix64(seed ^ static_cast<uint64_t>(b.min_row + 1));
      return (ha != hb) ? (ha < hb) : (a.min_row < b.min_row);
    });

    int max_bkt = 0;
    for (const auto& c : comps) max_bkt = std::max(max_bkt, c.bucket);
    std::vector<int> fold_tot(static_cast<size_t>(K_cv), 0);
    std::vector<std::vector<int>> fold_bkt(static_cast<size_t>(K_cv), std::vector<int>(static_cast<size_t>(max_bkt + 1), 0));
    std::vector<int> fold_of(static_cast<size_t>(N), 0);
    for (const auto& c : comps) {
      int best_f = 0;
      for (int f = 1; f < K_cv; ++f) {
        if (fold_bkt[static_cast<size_t>(f)][static_cast<size_t>(c.bucket)] <
                fold_bkt[static_cast<size_t>(best_f)][static_cast<size_t>(c.bucket)] ||
            (fold_bkt[static_cast<size_t>(f)][static_cast<size_t>(c.bucket)] ==
                 fold_bkt[static_cast<size_t>(best_f)][static_cast<size_t>(c.bucket)] &&
             fold_tot[static_cast<size_t>(f)] < fold_tot[static_cast<size_t>(best_f)])) {
          best_f = f;
        }
      }
      fold_tot[static_cast<size_t>(best_f)] += c.size;
      fold_bkt[static_cast<size_t>(best_f)][static_cast<size_t>(c.bucket)] += c.size;
      for (int r : groups[static_cast<size_t>(c.gid)]) {
        fold_of[static_cast<size_t>(r)] = best_f;
      }
    }

    if (cfg.task == TaskType::Multiclass && out_dim > 1) {
      std::vector<int> tot_c(static_cast<size_t>(out_dim), 0);
      std::vector<std::vector<int>> fc(static_cast<size_t>(K_cv), std::vector<int>(static_cast<size_t>(out_dim), 0));
      for (int i = 0; i < N; ++i) {
        int cl = std::clamp(static_cast<int>(std::llround(y_tr[i])), 0, out_dim - 1);
        tot_c[static_cast<size_t>(cl)]++;
        fc[static_cast<size_t>(fold_of[static_cast<size_t>(i)])][static_cast<size_t>(cl)]++;
      }
      bool ok_mc = true;
      for (int f = 0; f < K_cv && ok_mc; ++f) {
        for (int cl = 0; cl < out_dim; ++cl) {
          if (tot_c[static_cast<size_t>(cl)] >= 2 &&
              (tot_c[static_cast<size_t>(cl)] - fc[static_cast<size_t>(f)][static_cast<size_t>(cl)]) <= 0) {
            ok_mc = false;
            break;
          }
        }
      }
      if (!ok_mc) {
        return math::make_stratified_folds(y_tr, cfg.task, N, K_cv, seed);
      }
    }
    return fold_of;
  }

  EntityIdGroupResult detect_coconstant_group_folds(const double* X_tr,
                                                    const double* y_tr,
                                                    int N,
                                                    int D,
                                                    int K_cv,
                                                    uint64_t seed,
                                                    const double* X_val = nullptr,
                                                    int n_val = 0) const {
    EntityIdGroupResult res;
    if (N < 40 || D < 3 || K_cv < 2 || !X_tr || !y_tr ||
        static_cast<int>(grid_spec.cols.size()) != D) {
      return res;
    }

    constexpr uint32_t kNanBits = 0x7FC00000u;
    const int min_ku = std::max(12, 2 * K_cv);
    const int min_kdup = std::max(8, 2 * K_cv);
    const int min_dof = (N < 400) ? std::max(20, N / 10) : 40;
    auto float_to_bits = [](double v) noexcept -> uint32_t {
      if (!std::isfinite(v)) return kNanBits;
      float fv = static_cast<float>(v);
      if (fv == 0.0f) fv = 0.0f;
      uint32_t b = 0;
      std::memcpy(&b, &fv, sizeof(uint32_t));
      return b;
    };
    auto mix64 = [](uint64_t h, uint64_t b) noexcept -> uint64_t {
      return h ^ (b * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL + (h << 6) + (h >> 2));
    };

    // Step A: Parallel per-column candidate scan
    struct CandCol {
      bool ok = false;
      int col = -1;
      int has_frac = 0;
      int dup_bkt = 0;
      int ku = 0;
      double dup_frac = 0.0;
      std::vector<uint32_t> bits;
    };
    std::vector<CandCol> raw_cands(static_cast<size_t>(D));
    math::run_for_static(D, D >= 4 && N >= 1024, [&](int j) {
      if (grid_spec.cols[j].is_categorical || grid_spec.cols[j].is_constant ||
          grid_spec.cols[j].n_bins < 8) {
        return;
      }
      const double* col = X_tr + static_cast<size_t>(j) * static_cast<size_t>(N);
      std::vector<uint32_t> col_b(static_cast<size_t>(N), kNanBits);
      std::vector<uint32_t> fin_b;
      fin_b.reserve(static_cast<size_t>(N));
      int n_fin = 0;
      for (int i = 0; i < N; ++i) {
        uint32_t b = float_to_bits(col[i]);
        col_b[static_cast<size_t>(i)] = b;
        if (b != kNanBits) {
          fin_b.push_back(b);
          ++n_fin;
        }
      }
      if (n_fin < std::max(30, static_cast<int>(0.75 * N))) return;

      const int n_probe = std::min(N, 16384);
      int nf_p = 0, n_ni = 0;
      for (int s = 0; s < n_probe; ++s) {
        int idx = static_cast<int>((static_cast<int64_t>(s) * N) / n_probe);
        double v = col[idx];
        if (std::isfinite(v)) {
          ++nf_p;
          if (std::abs(v - std::round(v)) > 1e-5) ++n_ni;
        }
      }
      const double frac_non_int = (nf_p > 0) ? (static_cast<double>(n_ni) / static_cast<double>(nf_p)) : 0.0;

      std::sort(fin_b.begin(), fin_b.end());
      int ku = 0, k_dup = 0, n_dup_rows = 0, max_cnt = 0;
      for (int r0 = 0; r0 < n_fin; ) {
        uint32_t key = fin_b[static_cast<size_t>(r0)];
        int r1 = r0 + 1;
        while (r1 < n_fin && fin_b[static_cast<size_t>(r1)] == key) ++r1;
        int cnt = r1 - r0;
        ++ku;
        if (cnt > max_cnt) max_cnt = cnt;
        if (cnt >= 2) {
          ++k_dup;
          n_dup_rows += cnt;
        }
        r0 = r1;
      }
      if (ku < min_ku || ku > static_cast<int>(0.75 * n_fin)) return;
      if (ku <= 32 && frac_non_int < 0.20) return;
      if (k_dup < min_kdup) return;
      const double dup_frac = static_cast<double>(n_dup_rows) / static_cast<double>(N);
      if (dup_frac < 0.45 || max_cnt > std::max(32, static_cast<int>(0.85 * N))) return;

      CandCol& cc = raw_cands[static_cast<size_t>(j)];
      cc.ok = true;
      cc.col = j;
      cc.has_frac = (frac_non_int >= 0.20) ? 1 : 0;
      cc.dup_bkt = static_cast<int>(std::llround(dup_frac * 1000.0));
      cc.ku = ku;
      cc.dup_frac = dup_frac;
      cc.bits = std::move(col_b);
    });

    // Step B: Deterministic candidate compaction & ordering
    std::vector<CandCol> cands;
    for (int j = 0; j < D; ++j) {
      if (raw_cands[static_cast<size_t>(j)].ok) {
        cands.push_back(std::move(raw_cands[static_cast<size_t>(j)]));
      }
    }
    std::sort(cands.begin(), cands.end(), [](const CandCol& a, const CandCol& b) noexcept {
      if (a.has_frac != b.has_frac) return a.has_frac > b.has_frac;
      if (a.dup_bkt != b.dup_bkt) return a.dup_bkt > b.dup_bkt;
      if (a.ku != b.ku) return a.ku > b.ku;
      return a.col < b.col;
    });
    if (cands.size() > 48u) cands.resize(48u);
    if (cands.size() < 3u) return res;

    // Step C: Precompute global target stats
    double y_var = 0.0;
    double p_max = 0.0;
    const int nc = std::max(2, out_dim);
    if (cfg.task == TaskType::Regression || cfg.task == TaskType::Binary) {
      double ys = 0.0;
      for (int i = 0; i < N; ++i) ys += y_tr[i];
      const double ym = ys / static_cast<double>(N);
      double ss = 0.0;
      for (int i = 0; i < N; ++i) {
        double d = y_tr[i] - ym;
        ss += d * d;
      }
      y_var = ss / static_cast<double>(N);
      if (!std::isfinite(y_var) || y_var <= 1e-12) return res;
    } else {
      std::vector<int> g_cnt(static_cast<size_t>(nc), 0);
      for (int i = 0; i < N; ++i) {
        g_cnt[static_cast<size_t>(std::clamp(static_cast<int>(std::llround(y_tr[i])), 0, nc - 1))]++;
      }
      p_max = static_cast<double>(*std::max_element(g_cnt.begin(), g_cnt.end())) / static_cast<double>(N);
    }

    // Step D: Greedy co-constant clique refinement across up to 16 unvisited seeds
    const int n_cands = static_cast<int>(cands.size());
    const int max_seeds = std::min(16, n_cands);
    std::vector<uint8_t> visited(static_cast<size_t>(n_cands), 0u);
    std::vector<uint64_t> h(static_cast<size_t>(N));
    std::vector<uint64_t> h_try(static_cast<size_t>(N));
    std::vector<uint64_t> h_fin;
    h_fin.reserve(static_cast<size_t>(N));
    std::vector<uint8_t> any_fin(static_cast<size_t>(N));
    std::vector<uint8_t> both_fin(static_cast<size_t>(N));
    std::vector<std::pair<uint64_t, int>> h_rows;
    std::vector<uint64_t> u_keys;
    std::vector<int> loc_cnt(static_cast<size_t>(nc), 0);
    std::vector<int> touched;
    touched.reserve(16);

    bool has_best = false;
    size_t best_clique_sz = 0;
    double best_dup = -1.0;
    int best_k_dup = 0;
    int best_n_dup_rows = 0;
    double best_mean_cnt = 0.0;
    std::vector<int> best_cols;
    std::vector<std::vector<int>> best_groups;

    for (int s_idx = 0; s_idx < max_seeds; ++s_idx) {
      if (visited[static_cast<size_t>(s_idx)]) continue;
      const auto& b0_vec = cands[static_cast<size_t>(s_idx)].bits;
      for (int i = 0; i < N; ++i) {
        uint32_t b0 = b0_vec[static_cast<size_t>(i)];
        h[static_cast<size_t>(i)] = (b0 != kNanBits) ? (static_cast<uint64_t>(b0) + 1ULL) : 0x9E3779B97F4A7C15ULL;
        any_fin[static_cast<size_t>(i)] = (b0 != kNanBits) ? 1u : 0u;
      }
      std::vector<int> clique_idx = {s_idx};
      double cur_dup = cands[static_cast<size_t>(s_idx)].dup_frac;

      for (int c_idx = 0; c_idx < n_cands; ++c_idx) {
        if (c_idx == s_idx) continue;
        bool in_clique = false;
        for (int existing : clique_idx) {
          if (existing == c_idx) { in_clique = true; break; }
        }
        if (in_clique) continue;

        const auto& b1_vec = cands[static_cast<size_t>(c_idx)].bits;
        h_fin.clear();
        for (int i = 0; i < N; ++i) {
          uint32_t b1 = b1_vec[static_cast<size_t>(i)];
          uint64_t v1 = (b1 != kNanBits) ? (static_cast<uint64_t>(b1) + 1ULL) : 0xBF58476D1CE4E5B9ULL;
          uint64_t ht = mix64(h[static_cast<size_t>(i)], v1);
          uint8_t bf = any_fin[static_cast<size_t>(i)] | ((b1 != kNanBits) ? 1u : 0u);
          h_try[static_cast<size_t>(i)] = ht;
          both_fin[static_cast<size_t>(i)] = bf;
          if (bf != 0u) h_fin.push_back(ht);
        }
        if (h_fin.empty()) continue;
        std::sort(h_fin.begin(), h_fin.end());
        const int nf_t = static_cast<int>(h_fin.size());
        int ku_t = 0, n_dup_t = 0;
        for (int r0 = 0; r0 < nf_t; ) {
          uint64_t key = h_fin[static_cast<size_t>(r0)];
          int r1 = r0 + 1;
          while (r1 < nf_t && h_fin[static_cast<size_t>(r1)] == key) ++r1;
          ++ku_t;
          if (r1 - r0 >= 2) n_dup_t += (r1 - r0);
          r0 = r1;
        }
        const double dup_t = static_cast<double>(n_dup_t) / static_cast<double>(N);
        const double min_req_dup = std::max(0.45, 0.78 * std::min(cur_dup, cands[static_cast<size_t>(c_idx)].dup_frac));
        if (ku_t <= static_cast<int>(0.75 * nf_t) && dup_t >= min_req_dup) {
          h.swap(h_try);
          any_fin.swap(both_fin);
          cur_dup = dup_t;
          clique_idx.push_back(c_idx);
          if (clique_idx.size() >= 8u) break;
        }
      }

      if (clique_idx.size() < 3u) continue;
      for (int ci : clique_idx) visited[static_cast<size_t>(ci)] = 1u;

      h_rows.resize(static_cast<size_t>(N));
      for (int i = 0; i < N; ++i) h_rows[static_cast<size_t>(i)] = {h[static_cast<size_t>(i)], i};
      std::sort(h_rows.begin(), h_rows.end());

      u_keys.clear();
      int K_u = 0, K_dup = 0, n_dup_rows = 0, max_cnt_h = 0;
      double sum_p2 = 0.0;
      for (int r0 = 0; r0 < N; ) {
        uint64_t key = h_rows[static_cast<size_t>(r0)].first;
        int r1 = r0 + 1;
        while (r1 < N && h_rows[static_cast<size_t>(r1)].first == key) ++r1;
        int cnt = r1 - r0;
        u_keys.push_back(key);
        ++K_u;
        if (cnt > max_cnt_h) max_cnt_h = cnt;
        if (cnt >= 2) {
          ++K_dup;
          n_dup_rows += cnt;
        }
        double p = static_cast<double>(cnt) / static_cast<double>(N);
        sum_p2 += p * p;
        r0 = r1;
      }
      const int dof_w = n_dup_rows - K_dup;
      const double mean_cnt = static_cast<double>(N) / static_cast<double>(std::max(1, K_u));
      const double neff_h = 1.0 / std::max(1e-12, sum_p2);
      if (K_u < min_ku || K_dup < min_kdup || dof_w < min_dof || mean_cnt < 1.5 || mean_cnt > 500.0) continue;
      if (max_cnt_h > std::max(32, static_cast<int>(0.35 * N)) || neff_h < std::max(6.0, 1.5 * K_cv)) continue;

      // External validation overlap guard
      if (X_val != nullptr && n_val >= 16) {
        int n_vf = 0, n_v_seen = 0;
        const int c_len = static_cast<int>(clique_idx.size());
        for (int i = 0; i < n_val; ++i) {
          bool any_v = false;
          uint64_t hv = 0ULL;
          for (int k = 0; k < c_len; ++k) {
            int col_k = cands[static_cast<size_t>(clique_idx[static_cast<size_t>(k)])].col;
            double v = X_val[static_cast<size_t>(col_k) * static_cast<size_t>(n_val) + static_cast<size_t>(i)];
            uint32_t bv = float_to_bits(v);
            if (bv != kNanBits) any_v = true;
            if (k == 0) {
              hv = (bv != kNanBits) ? (static_cast<uint64_t>(bv) + 1ULL) : 0x9E3779B97F4A7C15ULL;
            } else {
              uint64_t vv = (bv != kNanBits) ? (static_cast<uint64_t>(bv) + 1ULL) : 0xBF58476D1CE4E5B9ULL;
              hv = mix64(hv, vv);
            }
          }
          if (any_v) {
            ++n_vf;
            if (std::binary_search(u_keys.begin(), u_keys.end(), hv)) ++n_v_seen;
          }
        }
        if (n_vf >= 16 && static_cast<double>(n_v_seen) / static_cast<double>(n_vf) >= 0.30) {
          continue;
        }
      }

      // Criterion A: Entity-level target invariance
      bool crit_a = false;
      if (cfg.task == TaskType::Regression || cfg.task == TaskType::Binary) {
        double within_ss = 0.0;
        for (int r0 = 0; r0 < N; ) {
          uint64_t key = h_rows[static_cast<size_t>(r0)].first;
          int r1 = r0 + 1;
          while (r1 < N && h_rows[static_cast<size_t>(r1)].first == key) ++r1;
          const int cnt = r1 - r0;
          if (cnt >= 2) {
            double gs = 0.0;
            for (int p = r0; p < r1; ++p) gs += y_tr[h_rows[static_cast<size_t>(p)].second];
            const double gm = gs / static_cast<double>(cnt);
            for (int p = r0; p < r1; ++p) {
              double d = y_tr[h_rows[static_cast<size_t>(p)].second] - gm;
              within_ss += d * d;
            }
          }
          r0 = r1;
        }
        const double wy_ratio = (within_ss / static_cast<double>(dof_w)) / y_var;
        crit_a = (wy_ratio <= 0.02);
      } else {
        int64_t modal_hits = 0;
        for (int r0 = 0; r0 < N; ) {
          uint64_t key = h_rows[static_cast<size_t>(r0)].first;
          int r1 = r0 + 1;
          while (r1 < N && h_rows[static_cast<size_t>(r1)].first == key) ++r1;
          if (r1 - r0 >= 2) {
            touched.clear();
            int best_mc = 0;
            for (int p = r0; p < r1; ++p) {
              int cl = std::clamp(static_cast<int>(std::llround(y_tr[h_rows[static_cast<size_t>(p)].second])), 0, nc - 1);
              int c_now = ++loc_cnt[static_cast<size_t>(cl)];
              if (c_now == 1) touched.push_back(cl);
              if (c_now > best_mc) best_mc = c_now;
            }
            for (int cl : touched) loc_cnt[static_cast<size_t>(cl)] = 0;
            modal_hits += best_mc;
          }
          r0 = r1;
        }
        const double purity = static_cast<double>(modal_hits) / static_cast<double>(n_dup_rows);
        crit_a = (purity >= 0.985 && purity >= std::min(0.995, p_max + 0.15));
      }
      if (!crit_a) continue;

      const bool is_better = !has_best ||
                             (clique_idx.size() > best_clique_sz) ||
                             (clique_idx.size() == best_clique_sz && cur_dup > best_dup + 1e-12) ||
                             (clique_idx.size() == best_clique_sz && std::abs(cur_dup - best_dup) <= 1e-12 && K_dup > best_k_dup);
      if (is_better) {
        has_best = true;
        best_clique_sz = clique_idx.size();
        best_dup = cur_dup;
        best_k_dup = K_dup;
        best_n_dup_rows = n_dup_rows;
        best_mean_cnt = mean_cnt;
        best_cols.clear();
        best_cols.reserve(clique_idx.size());
        for (int ci : clique_idx) best_cols.push_back(cands[static_cast<size_t>(ci)].col);
        best_groups.clear();
        best_groups.reserve(static_cast<size_t>(K_u));
        for (int r0 = 0; r0 < N; ) {
          uint64_t key = h_rows[static_cast<size_t>(r0)].first;
          int r1 = r0 + 1;
          while (r1 < N && h_rows[static_cast<size_t>(r1)].first == key) ++r1;
          std::vector<int> grp;
          grp.reserve(static_cast<size_t>(r1 - r0));
          for (int p = r0; p < r1; ++p) grp.push_back(h_rows[static_cast<size_t>(p)].second);
          std::sort(grp.begin(), grp.end());
          best_groups.push_back(std::move(grp));
          r0 = r1;
        }
      }
    }

    if (best_groups.empty()) return res;

    res.fold_of = build_stratified_group_folds(best_groups, y_tr, N, K_cv, seed);
    res.active = true;
    res.primary_col = best_cols[0];
    res.n_groups = static_cast<int>(best_groups.size());
    res.clustered_rows = best_n_dup_rows;
    res.mean_rows_per_group = best_mean_cnt;
    res.matched_cols = std::move(best_cols);
    return res;
  }

  std::vector<int> detect_and_make_cluster_folds(const EncodedGrid& grid,
                                                 const double* y_tr,
                                                 int N,
                                                 int K_cv,
                                                 uint64_t seed,
                                                 bool& out_clustered,
                                                 int* out_clustered_rows = nullptr,
                                                 int* out_n_groups = nullptr,
                                                 const EncodedGrid* val_grid_ptr = nullptr) const {
    out_clustered = false;
    if (out_clustered_rows) *out_clustered_rows = 0;
    if (out_n_groups) *out_n_groups = 0;
    if (N < 40 || K_cv < 2 || !y_tr || grid.n_rows != N) {
      return math::make_stratified_folds(y_tr, cfg.task, N, K_cv, seed);
    }
    if (cfg.preset == 1 && N > 25000) {
      return math::make_stratified_folds(y_tr, cfg.task, N, K_cv, seed);
    }

    const int D = grid.n_cols;
    struct ColStat {
      int col = 0;
      float mean = 0.0f;
      float inv_sd = 1.0f;
    };
    std::vector<ColStat> all_cols;
    all_cols.reserve(D);
    int bin_hist[256];
    for (int j = 0; j < D; ++j) {
      if (j >= static_cast<int>(grid_spec.cols.size())) break;
      if (grid_spec.cols[j].is_categorical || grid_spec.cols[j].is_constant || grid_spec.cols[j].n_bins < 8) continue;
      const uint8_t* bcol = grid.bin_col(j);
      std::memset(bin_hist, 0, sizeof(bin_hist));
      double sum = 0.0, ss = 0.0;
      int cnt = 0, max_bc = 0;
      for (int i = 0; i < N; ++i) {
        uint8_t b = bcol[i];
        if (b != kMissingBin) {
          int c = ++bin_hist[b];
          if (c > max_bc) max_bc = c;
          double v = static_cast<double>(grid.z_soft(i, j));
          sum += v;
          ss += v * v;
          ++cnt;
        }
      }
      // Skip sparse/zero-inflated columns (>50% of rows tied in a single bin, e.g. word counts)
      if (cnt < 10 || max_bc * 2 > cnt) continue;
      double mean = sum / static_cast<double>(cnt);
      double var = (ss / static_cast<double>(cnt)) - mean * mean;
      if (!std::isfinite(var) || var <= 1e-10) continue;
      float inv_sd = static_cast<float>(1.0 / std::sqrt(var));
      all_cols.push_back(ColStat{j, static_cast<float>(mean), inv_sd});
    }
    std::vector<ColStat> sel_cols;
    if (all_cols.size() <= 32u) {
      sel_cols = std::move(all_cols);
    } else {
      sel_cols.reserve(32);
      for (int k = 0; k < 32; ++k) {
        sel_cols.push_back(all_cols[static_cast<size_t>((static_cast<int64_t>(k) * all_cols.size()) / 32)]);
      }
    }
    const int D_chk = static_cast<int>(sel_cols.size());
    if (D_chk < 4) {
      return math::make_stratified_folds(y_tr, cfg.task, N, K_cv, seed);
    }

    Eigen::MatrixXf Z(N, D_chk);
    for (int cj = 0; cj < D_chk; ++cj) {
      const int j = sel_cols[cj].col;
      const float mu = sel_cols[cj].mean;
      const float isd = sel_cols[cj].inv_sd;
      const uint8_t* bcol = grid.bin_col(j);
      for (int i = 0; i < N; ++i) {
        Z(i, cj) = (bcol[i] == kMissingBin)
                       ? 0.0f
                       : math::soft_clip_f((grid.z_soft(i, j) - mu) * isd, 4.5f);
      }
    }

    Eigen::MatrixXf Z_val;
    const Eigen::MatrixXf* Z_val_ptr = nullptr;
    if (val_grid_ptr && val_grid_ptr->n_rows >= 16 && val_grid_ptr->n_cols == D) {
      const int n_vr = val_grid_ptr->n_rows;
      Z_val.resize(n_vr, D_chk);
      for (int cj = 0; cj < D_chk; ++cj) {
        const int j = sel_cols[cj].col;
        const float mu = sel_cols[cj].mean;
        const float isd = sel_cols[cj].inv_sd;
        const uint8_t* vbcol = val_grid_ptr->bin_col(j);
        for (int i = 0; i < n_vr; ++i) {
          Z_val(i, cj) = (vbcol[i] == kMissingBin)
                             ? 0.0f
                             : math::soft_clip_f((val_grid_ptr->z_soft(i, j) - mu) * isd, 4.5f);
        }
      }
      Z_val_ptr = &Z_val;
    }

    auto c_res = manifold::detect_entity_cluster_folds_scalable(
        Z, y_tr, cfg.task, out_dim, K_cv, seed, Z_val_ptr);
    if (c_res.clustered && cfg.task == TaskType::Multiclass && out_dim > 1 &&
        static_cast<int>(c_res.fold_of.size()) == N) {
      std::vector<int> tot_c(static_cast<size_t>(out_dim), 0);
      std::vector<std::vector<int>> fc(static_cast<size_t>(K_cv), std::vector<int>(static_cast<size_t>(out_dim), 0));
      for (int i = 0; i < N; ++i) {
        int cl = std::clamp(static_cast<int>(std::llround(y_tr[i])), 0, out_dim - 1);
        tot_c[static_cast<size_t>(cl)]++;
        fc[static_cast<size_t>(c_res.fold_of[static_cast<size_t>(i)])][static_cast<size_t>(cl)]++;
      }
      bool ok_mc = true;
      for (int f = 0; f < K_cv && ok_mc; ++f) {
        for (int cl = 0; cl < out_dim; ++cl) {
          if (tot_c[static_cast<size_t>(cl)] >= 2 &&
              (tot_c[static_cast<size_t>(cl)] - fc[static_cast<size_t>(f)][static_cast<size_t>(cl)]) <= 0) {
            ok_mc = false;
            break;
          }
        }
      }
      if (!ok_mc) {
        out_clustered = false;
        return math::make_stratified_folds(y_tr, cfg.task, N, K_cv, seed);
      }
    }
    out_clustered = c_res.clustered;
    if (out_clustered_rows) *out_clustered_rows = c_res.clustered_rows;
    if (out_n_groups) *out_n_groups = c_res.n_groups;
    return std::move(c_res.fold_of);
  }

  Eigen::MatrixXd align_step2_oob_for_step3(int N, const double* y_train,
                                            const Eigen::MatrixXd& w1_oob, bool use_ts,
                                            const double* sample_weight = nullptr,
                                            const std::vector<int>* ext_fold_of = nullptr,
                                            int ext_k_cv = -1) {
    s2_align_scale = 1.0;
    if (!use_ts || cfg.task == TaskType::Regression || N < 40) return w1_oob;

    int kFolds = 5;
    std::vector<int> folds;
    if (ext_fold_of && static_cast<int>(ext_fold_of->size()) == N && ext_k_cv >= 2) {
      bool ok_f = true;
      std::vector<int> fcnt(ext_k_cv, 0);
      for (int i = 0; i < N; ++i) {
        int fi = (*ext_fold_of)[i];
        if (fi < 0 || fi >= ext_k_cv) { ok_f = false; break; }
        fcnt[fi]++;
      }
      for (int f = 0; f < ext_k_cv && ok_f; ++f) {
        if (fcnt[f] < 1) ok_f = false;
      }
      if (ok_f) {
        kFolds = ext_k_cv;
        folds = *ext_fold_of;
      }
    }
    if (folds.empty()) {
      folds = math::make_stratified_folds(y_train, cfg.task, N, kFolds,
                                          static_cast<uint64_t>(cfg.seed + 811));
    }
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

  Eigen::MatrixXf build_manifold_coords(const EncodedGrid& src_grid,
                                        int N,
                                        const Eigen::MatrixXd* psi_nn_mat) const {
    const int n_raw = static_cast<int>(manifold_raw_cols.size());
    const int n_psi = (manifold_uses_psi_nn && psi_nn_mat && psi_nn_mat->rows() == N && psi_nn_mat->cols() > 0)
                          ? std::min<int>(manifold_psi_cols, static_cast<int>(psi_nn_mat->cols()))
                          : 0;
    Eigen::MatrixXf X_mca = (N > 0 && manifold_mca.active)
                                ? manifold_mca.transform(src_grid, 0.55f)
                                : Eigen::MatrixXf(std::max(0, N), 0);
    const int n_mca = static_cast<int>(X_mca.cols());
    const int d_tot = n_raw + n_psi + n_mca;
    if (N <= 0 || d_tot <= 0) return Eigen::MatrixXf(0, 0);

    Eigen::MatrixXf X_mf(N, d_tot);
    for (int k = 0; k < n_raw; ++k) {
      const int cj = manifold_raw_cols[k];
      const float wt = (k < static_cast<int>(manifold_col_weights.size())) ? manifold_col_weights[k] : 1.0f;
      if (cj >= 0 && cj < src_grid.n_cols) {
        const uint8_t* bcol = src_grid.bin_col(cj);
        float* dst = X_mf.col(k).data();
        for (int i = 0; i < N; ++i) {
          float v = (bcol[i] == kMissingBin) ? 0.0f : math::soft_clip_f(src_grid.z_soft(i, cj), 4.5f);
          dst[i] = wt * v;
        }
      } else {
        X_mf.col(k).setZero();
      }
    }
    for (int p = 0; p < n_psi; ++p) {
      const double* src = psi_nn_mat->col(p).data();
      float* dst = X_mf.col(n_raw + p).data();
      for (int i = 0; i < N; ++i) {
        float v = std::isfinite(src[i]) ? math::soft_clip_f(static_cast<float>(src[i]), 4.5f) : 0.0f;
        dst[i] = manifold_psi_scale * v;
      }
    }
    if (n_mca > 0) {
      X_mf.middleCols(n_raw + n_psi, n_mca) = X_mca;
    }
    return X_mf;
  }

  void query_manifold_features_for_grid(const EncodedGrid& src_grid,
                                        int N,
                                        const Eigen::MatrixXd* psi_nn_mat,
                                        Eigen::VectorXd* out_log_core,
                                        Eigen::VectorXd* out_bridge,
                                        Eigen::VectorXd* out_basin_res,
                                        std::vector<uint8_t>* out_reg_c,
                                        std::vector<uint8_t>* out_reg_f,
                                        Eigen::VectorXd* out_ood,
                                        Eigen::VectorXd* out_margin = nullptr,
                                        Eigen::VectorXd* out_rival_basin_res = nullptr) const {
    if (out_log_core) out_log_core->setZero(N);
    if (out_bridge) out_bridge->setZero(N);
    if (out_basin_res) out_basin_res->setZero(N);
    if (out_reg_c) out_reg_c->assign(N, 0u);
    if (out_reg_f) out_reg_f->assign(N, 0u);
    if (out_ood) out_ood->setZero(N);
    if (out_margin) out_margin->setZero(N);
    if (out_rival_basin_res) out_rival_basin_res->setZero(N);
    if (!manifold_index.active || N <= 0) return;

    Eigen::MatrixXf X_mf = build_manifold_coords(src_grid, N, psi_nn_mat);
    if (X_mf.rows() != N || X_mf.cols() != manifold_index.space.d_cont) return;

    std::vector<manifold::ConsensusGenieManifold::QueryTopology> topo;
    manifold_index.query_topology_batch(X_mf, 10, topo);
    const int kf = static_cast<int>(manifold_basin_res.size());
    for (int i = 0; i < N; ++i) {
      const auto& qt = topo[i];
      if (out_log_core) (*out_log_core)(i) = static_cast<double>(qt.log_core_dist);
      if (out_bridge) (*out_bridge)(i) = static_cast<double>(qt.bridge_score);
      if (out_ood) {
        const double amb = manifold_index.has_margin_stats()
                               ? std::clamp(1.0 - static_cast<double>(qt.margin), 0.0, 2.0)
                               : 0.0;
        (*out_ood)(i) = static_cast<double>(qt.bridge_score) +
                        0.35 * static_cast<double>(qt.log_core_dist) +
                        0.50 * amb;
      }
      if (out_reg_c) (*out_reg_c)[i] = qt.reg_coarse;
      if (out_reg_f) (*out_reg_f)[i] = qt.reg_fine;
      if (out_basin_res) {
        int b = static_cast<int>(qt.reg_fine);
        (*out_basin_res)(i) = (b >= 0 && b < kf) ? manifold_basin_res[b] : 0.0;
      }
      if (out_margin) (*out_margin)(i) = static_cast<double>(qt.margin);
      if (out_rival_basin_res) {
        int rb = static_cast<int>(qt.reg_rival_fine);
        (*out_rival_basin_res)(i) = (rb >= 0 && rb < kf) ? manifold_basin_res[rb] : 0.0;
      }
    }
  }

  std::vector<double> build_refine_latent_matrix(int N,
                                                 const Eigen::MatrixXd& psi0_mat,
                                                 const Eigen::MatrixXd* psi_nn_mat,
                                                 const Eigen::MatrixXd& u_mat,
                                                 const Eigen::VectorXd& std_vec,
                                                 const Eigen::VectorXd* sigma_res_vec,
                                                 const Eigen::VectorXd* sigma_dir_vec,
                                                 const Eigen::MatrixXd* d_glt_rel_mat = nullptr,
                                                 const Eigen::VectorXd* glt_neff_vec = nullptr,
                                                 int* out_n_lat = nullptr,
                                                 const Eigen::VectorXd* mf_log_core_vec = nullptr,
                                                 const Eigen::VectorXd* mf_bridge_vec = nullptr,
                                                 const Eigen::VectorXd* mf_basin_res_vec = nullptr,
                                                 const Eigen::VectorXd* mf_margin_vec = nullptr,
                                                 const Eigen::VectorXd* mf_rival_bres_vec = nullptr) const {
    int q0 = static_cast<int>(psi0_mat.cols());
    int qn = (refine_uses_psi_nn && psi_nn_mat) ? static_cast<int>(psi_nn_mat->cols()) : 0;
    int qu = static_cast<int>(u_mat.cols());
    int qs = (std_vec.size() == N) ? 1 : 0;
    int qsr = (refine_uses_sigma_res && sigma_res_vec && sigma_res_vec->size() == N) ? 1 : 0;
    int qsd = (refine_uses_sigma_dir && sigma_dir_vec && sigma_dir_vec->size() == N) ? 1 : 0;
    int qglt = (refine_uses_glt && d_glt_rel_mat && glt_neff_vec &&
                d_glt_rel_mat->rows() == N && glt_neff_vec->size() == N)
                   ? 2
                   : 0;
    const bool has_mf_geom = (refine_uses_manifold && mf_log_core_vec && mf_bridge_vec &&
                              mf_log_core_vec->size() == N && mf_bridge_vec->size() == N);
    const bool has_mf_bres = has_mf_geom && (mf_basin_res_vec && mf_basin_res_vec->size() == N);
    int qmf = has_mf_geom ? (has_mf_bres ? 3 : 2) : 0;
    const bool has_mf_marg = (refine_uses_manifold && refine_uses_manifold_margin &&
                              mf_margin_vec && mf_margin_vec->size() == N);
    const bool has_mf_rbres = has_mf_marg && (mf_rival_bres_vec && mf_rival_bres_vec->size() == N);
    int qmf_m = has_mf_marg ? (has_mf_rbres ? 2 : 1) : 0;
    int lat_cols = q0 + qn + qu + qs + qsr + qsd + qglt + qmf + qmf_m;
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
    if (qglt == 2) {
      double* dst_d = buf.data() + static_cast<size_t>(col) * N;
      double* dst_n = buf.data() + static_cast<size_t>(col + 1) * N;
      for (int i = 0; i < N; ++i) {
        double d_val = (out_dim == 1) ? (*d_glt_rel_mat)(i, 0) : d_glt_rel_mat->row(i).norm();
        dst_d[i] = std::isfinite(d_val) ? d_val : 0.0;
        double nv = (*glt_neff_vec)(i);
        dst_n[i] = std::isfinite(nv) ? std::log1p(std::max(0.0, nv)) : 0.0;
      }
      col += 2;
    }
    if (qmf >= 2) {
      double* dst_lc = buf.data() + static_cast<size_t>(col) * N;
      double* dst_br = buf.data() + static_cast<size_t>(col + 1) * N;
      for (int i = 0; i < N; ++i) {
        dst_lc[i] = std::isfinite((*mf_log_core_vec)(i)) ? (*mf_log_core_vec)(i) : 0.0;
        dst_br[i] = std::isfinite((*mf_bridge_vec)(i)) ? (*mf_bridge_vec)(i) : 0.0;
      }
      if (qmf == 3) {
        double* dst_rs = buf.data() + static_cast<size_t>(col + 2) * N;
        for (int i = 0; i < N; ++i) {
          dst_rs[i] = std::isfinite((*mf_basin_res_vec)(i)) ? (*mf_basin_res_vec)(i) : 0.0;
        }
      }
      col += qmf;
    }
    if (qmf_m >= 1) {
      double* dst_mg = buf.data() + static_cast<size_t>(col) * N;
      for (int i = 0; i < N; ++i) {
        dst_mg[i] = std::isfinite((*mf_margin_vec)(i)) ? (*mf_margin_vec)(i) : 1.0;
      }
      if (qmf_m == 2) {
        double* dst_rr = buf.data() + static_cast<size_t>(col + 1) * N;
        for (int i = 0; i < N; ++i) {
          dst_rr[i] = std::isfinite((*mf_rival_bres_vec)(i)) ? (*mf_rival_bres_vec)(i) : 0.0;
        }
      }
      col += qmf_m;
    }
    return buf;
  }

  EncodedGrid assemble_refine_grid(const EncodedGrid& raw_src_grid,
                                   const std::vector<double>& X_lat,
                                   int N,
                                   DualFeatureGrid& out_spec_opt_fill,
                                   const std::vector<uint8_t>* mf_reg_c = nullptr,
                                   const std::vector<uint8_t>* mf_reg_f = nullptr) const {
    int k_raw = static_cast<int>(refine_raw_cols.size());
    const bool has_mf_cat = (refine_uses_manifold && mf_reg_c && mf_reg_f &&
                             static_cast<int>(mf_reg_c->size()) == N &&
                             static_cast<int>(mf_reg_f->size()) == N);
    const int k_mf_cat = has_mf_cat ? 2 : 0;
    const int tot_cols = k_raw + refine_lat_cols + k_mf_cat;
    EncodedGrid lat_grid = refine_lat_spec.encode(X_lat.data(), N, refine_lat_cols, true);

    if (&out_spec_opt_fill == &refine_grid_spec && out_spec_opt_fill.n_cols != tot_cols) {
      out_spec_opt_fill.cols.resize(tot_cols);
      out_spec_opt_fill.n_cols = tot_cols;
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
      if (has_mf_cat) {
        auto make_regime_summary = [](int k_reg) {
          ColumnSummary cs;
          cs.is_categorical = true;
          cs.is_discrete = true;
          cs.n_bins = std::clamp(k_reg, 2, 64);
          cs.n_unique = cs.n_bins;
          cs.is_constant = (cs.n_bins <= 1);
          cs.has_missing = false;
          cs.edges.resize(static_cast<size_t>(cs.n_bins) + 1u);
          for (int b = 0; b <= cs.n_bins; ++b) cs.edges[b] = static_cast<double>(b) - 0.5;
          cs.center = 0.5 * static_cast<double>(cs.n_bins - 1);
          cs.inv_scale = 1.0 / std::max(1.0, 0.5 * static_cast<double>(cs.n_bins));
          cs.finite_mean = cs.center;
          cs.finite_sd = std::max(1.0, 0.5 * static_cast<double>(cs.n_bins));
          cs.median = cs.center;
          cs.iqr_scale = cs.finite_sd;
          return cs;
        };
        out_spec_opt_fill.cols[k_raw + refine_lat_cols] = make_regime_summary(manifold_index.k_coarse);
        out_spec_opt_fill.cols[k_raw + refine_lat_cols + 1] = make_regime_summary(manifold_index.k_fine);
      }
    }

    EncodedGrid out;
    out.n_rows = N;
    out.n_cols = tot_cols;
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
    if (has_mf_cat) {
      std::memcpy(out.bin_col(k_raw + refine_lat_cols), mf_reg_c->data(), static_cast<size_t>(N));
      std::memcpy(out.bin_col(k_raw + refine_lat_cols + 1), mf_reg_f->data(), static_cast<size_t>(N));
    }
    return out;
  }

  Eigen::MatrixXd predict_raw_logits_grid(const EncodedGrid& test_grid, int n_test,
                                          Eigen::VectorXd* out_tree_std = nullptr,
                                          Eigen::VectorXd* out_nn_std = nullptr,
                                          Eigen::VectorXd* out_mf_ood = nullptr) const {
    // Pre-check DirectTabM Metal inference overlap (DirectTabM depends ONLY on test_grid — no SmoothBase/Tree/FiLM dep!)
    const bool is_stage4 = (cfg.stage == AblationStage::Stage4_ResidualMLP);
    const bool is_stage5 = (cfg.stage == AblationStage::Stage5_FullBlend);
    const bool run_w2_s5 = is_stage5 && (wave2_rounds > 0 && refine_n_cols > 0) &&
                           (!use_consolidation || std::abs(cons_w[5]) > 1e-12);
    const bool run_icl_s5 = is_stage5 && weave_icl.active &&
                            (weave_icl.legacy_residual_mode || !use_consolidation || std::abs(cons_w_icl) > 1e-12);
    const bool need_mf_s5 = manifold_index.active &&
                            ((run_w2_s5 && refine_uses_manifold) || (out_mf_ood != nullptr));
    const bool need_psi_nn_dir_s5 = (run_w2_s5 && (refine_psi_nn_src == 2)) ||
                                    (need_mf_s5 && manifold_uses_psi_nn && (manifold_psi_nn_src == 2)) ||
                                    (run_icl_s5 && (weave_icl.psi_nn_src == 2));
    const bool need_sig_dir_s5 = (run_w2_s5 && refine_uses_sigma_dir) ||
                                 (out_nn_std != nullptr && direct_trunk.active_model && (!use_consolidation || cons_w[3] > 1e-12));
    const bool need_dir_s5 = direct_trunk.active_model &&
                             (!use_consolidation || std::abs(cons_w[3]) > 1e-12 ||
                              (cons_gate_src == 3 && std::abs(cons_w_gate) > 1e-12) ||
                              need_psi_nn_dir_s5 || need_sig_dir_s5);
    const bool need_dir_s4 = is_stage4 && direct_trunk.active_model && (s3_dir_blend > 1e-12);
    const bool async_want_dir = need_dir_s4 || need_dir_s5;
    const bool async_want_psi = is_stage5 && need_psi_nn_dir_s5;
    const bool async_want_sig = is_stage4 ? (out_nn_std != nullptr) : need_sig_dir_s5;

    int pred_host_threads = 1;
#ifdef _OPENMP
    if (omp_in_parallel() == 0) pred_host_threads = std::max(1, omp_get_max_threads());
#endif
    const bool launch_dir_async =
        async_want_dir &&
        (n_test >= 4096) &&
        (pred_host_threads >= 2) &&
        trunk_detail::overlap_env_enabled() &&
        direct_trunk.will_use_metal_predict(n_test);

    Eigen::MatrixXd async_d_dir_raw, async_psi_nn_dir;
    Eigen::VectorXd async_sig_dir;
    std::exception_ptr dir_pred_exc = nullptr;
    std::thread dir_pred_thr;
    struct ScopedThreadJoiner {
      std::thread& t;
      ~ScopedThreadJoiner() {
        if (t.joinable()) t.join();
      }
    } dir_pred_joiner{dir_pred_thr};

    if (launch_dir_async) {
      dir_pred_thr = std::thread([&]() {
        try {
          math::ScopedDisableOmp no_omp;
          Eigen::MatrixXd empty_m;
          Eigen::VectorXd empty_v;
          direct_trunk.predict_delta(test_grid, empty_m, Eigen::MatrixXd::Zero(n_test, out_dim),
                                     empty_v, async_d_dir_raw,
                                     async_want_psi ? &async_psi_nn_dir : nullptr,
                                     async_want_sig ? &async_sig_dir : nullptr);
        } catch (...) {
          dir_pred_exc = std::current_exception();
        }
      });
    }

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
      const bool need_dir = need_dir_s4;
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
      Eigen::MatrixXd d_dir;
      if (launch_dir_async) {
        dir_pred_thr.join();
        if (dir_pred_exc) std::rethrow_exception(dir_pred_exc);
        d_dir = std::move(async_d_dir_raw);
        if (out_nn_std) sig_dir = std::move(async_sig_dir);
      } else {
        Eigen::MatrixXd empty_m;
        Eigen::VectorXd empty_v;
        direct_trunk.predict_delta(test_grid, empty_m, Eigen::MatrixXd::Zero(n_test, out_dim),
                                   empty_v, d_dir, nullptr, out_nn_std ? &sig_dir : nullptr);
      }
      Eigen::MatrixXd eta_dir = build_prior_eta_mat(n_test) + d_dir;
      if (out_nn_std) {
        if (s3_dir_blend >= 1.0 - 1e-12 || !need_tr) *out_nn_std = sig_dir;
        else *out_nn_std = (1.0 - s3_dir_blend) * sig_res + s3_dir_blend * sig_dir;
      }
      if (s3_dir_blend >= 1.0 - 1e-12) return eta_dir;
      return (1.0 - s3_dir_blend) * eta_res + s3_dir_blend * eta_dir;
    }

    // Step 4: Full Blend — skip zero-weight / inactive components
    const bool run_w2 = run_w2_s5;
    const bool need_psi_nn_res = (run_w2 && (refine_psi_nn_src == 1)) ||
                                 (need_mf_s5 && manifold_uses_psi_nn && (manifold_psi_nn_src == 1)) ||
                                 (run_icl_s5 && (weave_icl.psi_nn_src == 1));
    const bool need_psi_nn_dir = need_psi_nn_dir_s5;
    const bool need_sig_res = (run_w2 && refine_uses_sigma_res) ||
                              (out_nn_std != nullptr && trunk.active_model && (!use_consolidation || cons_w[2] > 1e-12));
    const bool need_sig_dir = need_sig_dir_s5;
    const bool need_trunk = trunk.active_model &&
                            (!use_consolidation || std::abs(cons_w[2]) > 1e-12 ||
                             (cons_gate_src == 2 && std::abs(cons_w_gate) > 1e-12) ||
                             need_psi_nn_res || need_sig_res);
    const bool need_dir_trunk = need_dir_s5;
    const bool need_obv = (wave1_obv_rounds > 0) &&
                          (!use_consolidation || std::abs(cons_w[4]) > 1e-12);
    const bool need_glt_ind = glt_specialist_active &&
                              ((run_w2 && refine_uses_glt) || !use_consolidation ||
                               std::abs(cons_w_glt) > 1e-12 || std::abs(cons_w_neff_gate) > 1e-12);
    const bool need_glt_res = glt_res_active &&
                              (!use_consolidation || std::abs(cons_w_glt_res) > 1e-12);
    const bool need_glt = need_glt_ind || need_glt_res;
    const bool need_u_leaf = need_trunk || run_w2 || (run_icl_s5 && weave_icl.uses_u_oob);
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

    // Run independent CPU stages (ObliviousTable, GLT, ResidualMLP) before joining async Metal DirectTabM
    Eigen::MatrixXd d_obv_rel;
    if (need_obv) {
      Eigen::MatrixXd d_obv_raw;
      wave1_obv.predict_delta(test_grid, nullptr, d_obv_raw, nullptr, nullptr, &eta1);
      d_obv_rel = (eta1 + d_obv_raw) - eta_s2;
    } else {
      d_obv_rel = Eigen::MatrixXd::Zero(n_test, out_dim);
    }

    Eigen::MatrixXd d_glt_rel, d_glt_res_te;
    Eigen::VectorXd glt_neff_te;
    if (need_glt) {
      Eigen::MatrixXd d_glt_raw = glt_specialist.predict_delta_grid(
          test_grid, n_test,
          need_glt_ind ? &glt_neff_te : nullptr,
          need_glt_ind ? &eta1 : nullptr,
          need_glt_res ? &d_glt_res_te : nullptr);
      if (need_glt_ind) {
        d_glt_rel = (eta1 + d_glt_raw) - eta_s2;
      } else {
        d_glt_rel = Eigen::MatrixXd::Zero(n_test, out_dim);
      }
      if (!need_glt_res) d_glt_res_te = Eigen::MatrixXd::Zero(n_test, out_dim);
    } else {
      d_glt_rel = Eigen::MatrixXd::Zero(n_test, out_dim);
      d_glt_res_te = Eigen::MatrixXd::Zero(n_test, out_dim);
    }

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
      if (launch_dir_async) {
        dir_pred_thr.join();
        if (dir_pred_exc) std::rethrow_exception(dir_pred_exc);
        if (need_psi_nn_dir) psi_nn_dir = std::move(async_psi_nn_dir);
        if (need_sig_dir) sig_dir = std::move(async_sig_dir);
        d_dir_nn = (build_prior_eta_mat(n_test) + async_d_dir_raw) - eta_s2;
      } else {
        Eigen::MatrixXd empty_m, d_dir_raw;
        Eigen::VectorXd empty_v;
        direct_trunk.predict_delta(test_grid, empty_m, Eigen::MatrixXd::Zero(n_test, out_dim),
                                   empty_v, d_dir_raw,
                                   need_psi_nn_dir ? &psi_nn_dir : nullptr,
                                   need_sig_dir ? &sig_dir : nullptr);
        d_dir_nn = (build_prior_eta_mat(n_test) + d_dir_raw) - eta_s2;
      }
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

    Eigen::VectorXd mf_lc_te, mf_br_te, mf_bres_te, mf_marg_te, mf_rbres_te;
    std::vector<uint8_t> mf_rc_te, mf_rf_te;
    if (need_mf_s5) {
      const Eigen::MatrixXd* mf_psi_ptr = (manifold_uses_psi_nn && manifold_psi_nn_src == 1)
                                              ? &psi_nn_res
                                              : ((manifold_uses_psi_nn && manifold_psi_nn_src == 2) ? &psi_nn_dir : nullptr);
      query_manifold_features_for_grid(
          test_grid, n_test, mf_psi_ptr,
          (run_w2 && refine_uses_manifold) ? &mf_lc_te : nullptr,
          (run_w2 && refine_uses_manifold) ? &mf_br_te : nullptr,
          (run_w2 && refine_uses_manifold) ? &mf_bres_te : nullptr,
          (run_w2 && refine_uses_manifold) ? &mf_rc_te : nullptr,
          (run_w2 && refine_uses_manifold) ? &mf_rf_te : nullptr,
          out_mf_ood,
          (run_w2 && refine_uses_manifold && refine_uses_manifold_margin) ? &mf_marg_te : nullptr,
          (run_w2 && refine_uses_manifold && refine_uses_manifold_margin) ? &mf_rbres_te : nullptr);
    } else if (out_mf_ood) {
      out_mf_ood->setZero(n_test);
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
          (run_w2 && refine_uses_sigma_dir) ? &sig_dir : nullptr,
          refine_uses_glt ? &d_glt_rel : nullptr,
          refine_uses_glt ? &glt_neff_te : nullptr,
          nullptr,
          refine_uses_manifold ? &mf_lc_te : nullptr,
          refine_uses_manifold ? &mf_br_te : nullptr,
          nullptr,
          (refine_uses_manifold && refine_uses_manifold_margin) ? &mf_marg_te : nullptr,
          nullptr);
      DualFeatureGrid dummy_spec_unused;
      EncodedGrid refine_test_grid = assemble_refine_grid(
          test_grid, X_lat_te, n_test, dummy_spec_unused,
          refine_uses_manifold ? &mf_rc_te : nullptr,
          refine_uses_manifold ? &mf_rf_te : nullptr);
      wave2_latent.predict_delta(refine_test_grid, psi_w2, d_w2, nullptr, nullptr);
    } else {
      d_w2 = Eigen::MatrixXd::Zero(n_test, out_dim);
    }

    Eigen::MatrixXd eta_out = cons_w[0] * eta1 + cons_w[1] * d_leaf_net + cons_w[2] * d_res_nn +
                              cons_w[3] * d_dir_nn + cons_w[4] * d_obv_rel + cons_w[5] * d_w2 +
                              cons_w_glt * d_glt_rel + cons_w_glt_res * d_glt_res_te;
    if (use_consolidation && std::abs(cons_w_gate) > 1e-9 && std_leaf.size() == n_test) {
      Eigen::VectorXd u_gate = compute_uncertainty_gate(std_leaf);
      const Eigen::MatrixXd& gate_src = (cons_gate_src == 3) ? d_dir_nn : d_res_nn;
      for (int c = 0; c < out_dim; ++c) {
        eta_out.col(c).array() += cons_w_gate * u_gate.array() * gate_src.col(c).array();
      }
    }
    if (use_consolidation && std::abs(cons_w_neff_gate) > 1e-9 && need_glt_ind && glt_neff_te.size() == n_test) {
      Eigen::VectorXd u_neff = compute_neff_gate(glt_neff_te);
      for (int c = 0; c < out_dim; ++c) {
        eta_out.col(c).array() += cons_w_neff_gate * u_neff.array() * d_glt_rel.col(c).array();
      }
    }
    if (use_consolidation && (cfg.task == TaskType::Regression || cfg.task == TaskType::Binary)) {
      eta_out.array() += cons_bias;
    }
    if (run_icl_s5) {
      const Eigen::MatrixXd* icl_psi_nn = (weave_icl.psi_nn_src == 1)
                                              ? &psi_nn_res
                                              : ((weave_icl.psi_nn_src == 2) ? &psi_nn_dir : nullptr);
      Eigen::MatrixXd eta_icl = weave_icl.predict_eta(
          test_grid, n_test, &anchor.disc_te, icl_psi_nn,
          weave_icl.uses_u_oob ? &u_leaf : nullptr,
          weave_icl.uses_psi0 ? &psi0 : nullptr);
      if (weave_icl.legacy_residual_mode) {
        eta_out += eta_icl;
      } else {
        eta_out += cons_w_icl * (eta_icl - eta_s2);
      }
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

  Eigen::VectorXd compute_neff_gate(const Eigen::VectorXd& neff_vec) const {
    int n = static_cast<int>(neff_vec.size());
    Eigen::VectorXd u(n);
    for (int i = 0; i < n; ++i) {
      double v = std::isfinite(neff_vec(i)) ? std::log1p(std::max(0.0, neff_vec(i))) : glt_neff_mean;
      u(i) = std::tanh((v - glt_neff_mean) * glt_neff_inv_sd);
    }
    return u;
  }

  void calibrate_temperature(int n_train, const double* y_train,
                             const Eigen::MatrixXd& final_oob_eta,
                             const char* tname,
                             const double* sample_weight = nullptr,
                             bool temp_scale_only = false,
                             const std::vector<int>* ext_fold_of = nullptr,
                             int ext_k_cv = -1) {
    temp_scale = 1.0;
    use_beta_cal = false;
    cal_beta_a = 1.0;
    cal_beta_b = 1.0;
    cal_bias.assign(out_dim, 0.0);
    const bool is_ext_val = temp_scale_only;
    if (!cfg.use_ts_refinement || cfg.task == TaskType::Regression || n_train < 40 || cfg.cal_mode == 0) return;
    if (cfg.cal_mode == 1) temp_scale_only = true;
    else if (cfg.cal_mode == 2) temp_scale_only = false;
    else if (cfg.eval_metric_code == 1) temp_scale_only = true; // ROC-AUC: strictly monotone temperature scaling prevents multi-bag 0/1 saturation without distorting rank

    if (temp_scale_only) {
      int kFolds = 5;
      std::vector<int> folds;
      if (!is_ext_val && ext_fold_of && static_cast<int>(ext_fold_of->size()) == n_train && ext_k_cv >= 2) {
        std::vector<int> cnt_f(static_cast<size_t>(ext_k_cv), 0);
        bool ok_f = true;
        for (int i = 0; i < n_train; ++i) {
          int fi = (*ext_fold_of)[static_cast<size_t>(i)];
          if (fi < 0 || fi >= ext_k_cv) { ok_f = false; break; }
          cnt_f[static_cast<size_t>(fi)]++;
        }
        for (int f = 0; f < ext_k_cv && ok_f; ++f) {
          if (cnt_f[static_cast<size_t>(f)] < 1) ok_f = false;
        }
        if (ok_f) {
          kFolds = ext_k_cv;
          folds = *ext_fold_of;
        }
      }
      if (folds.empty()) {
        folds = math::make_stratified_folds(y_train, cfg.task, n_train, kFolds,
                                            static_cast<uint64_t>(cfg.seed + 919));
      }
      std::vector<std::vector<int>> tr_r(static_cast<size_t>(kFolds)), va_r(static_cast<size_t>(kFolds));
      for (int i = 0; i < n_train; ++i) {
        int rf = folds[static_cast<size_t>(i)];
        va_r[static_cast<size_t>(rf)].push_back(i);
        for (int f = 0; f < kFolds; ++f) {
          if (f != rf) tr_r[static_cast<size_t>(f)].push_back(i);
        }
      }
      Eigen::MatrixXd cv_eta(n_train, out_dim);
      std::vector<double> dummy_bias;
      for (int f = 0; f < kFolds; ++f) {
        double bf = 1.0;
        math::fit_affine_calibration_on_rows(cfg.task, n_train, out_dim, final_oob_eta.data(), y_train,
                                             tr_r[static_cast<size_t>(f)], false, bf, dummy_bias, sample_weight);
        bf = std::clamp(bf, 0.25, 4.0);
        for (int r : va_r[static_cast<size_t>(f)]) {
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
                       "    [TabWeave C++ %s] Calibration (%s) | T=%.3f (scale=%.3f) | CV %s %s: %.6f -> %.6f\n",
                       tname, is_ext_val ? "TempScale [ExtVal]" : "TempScale",
                       1.0 / temp_scale, temp_scale,
                       is_ext_val ? "ExtVal" : "OOB",
                       math::loss_metric_name(cfg.task, false), raw_l, cal_l);
      }
      return;
    }

    math::AffineCalibrationResult cal = math::fit_cv_affine_calibration(
        cfg.task, n_train, out_dim, final_oob_eta.data(), y_train, cfg.seed, sample_weight,
        ext_fold_of, ext_k_cv);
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
                       "    [TabWeave C++ %s] Calibration (BetaCal) | a=%.3f, b=%.3f, c=%+.3f | CV OOB %s: %.6f -> %.6f\n",
                       tname, cal_beta_a, cal_beta_b, c_b,
                       math::loss_metric_name(cfg.task, false), cal.raw_cv_loss, cal.cal_cv_loss);
      } else {
        double disp_T = 1.0 / temp_scale;
        const char* mode_str = cal.affine_used ? "AffineTS" : "TempScale";
        math::log_line(cfg.log_fn,
                       "    [TabWeave C++ %s] Calibration (%s) | T=%.3f (scale=%.3f) | CV OOB %s: %.6f -> %.6f\n",
                       tname, mode_str, disp_T, temp_scale,
                       math::loss_metric_name(cfg.task, false), cal.raw_cv_loss, cal.cal_cv_loss);
      }
    }
  }

  void calibrate_temperature_on_active(int n_rows, const double* y_rows,
                                       const Eigen::MatrixXd& oob_eta,
                                       const char* tname,
                                       const double* sample_weight,
                                       bool temp_scale_only,
                                       const std::vector<int>* eval_rows_ptr,
                                       const std::vector<int>* ext_fold_of = nullptr,
                                       int ext_k_cv = -1) {
    if (!eval_rows_ptr || temp_scale_only || static_cast<int>(eval_rows_ptr->size()) >= n_rows ||
        eval_rows_ptr->empty()) {
      calibrate_temperature(n_rows, y_rows, oob_eta, tname, sample_weight, temp_scale_only,
                            ext_fold_of, ext_k_cv);
      return;
    }
    const int n_ev = static_cast<int>(eval_rows_ptr->size());
    std::vector<double> y_ev(n_ev), w_ev;
    std::vector<int> f_ev;
    const bool has_ef = (ext_fold_of && static_cast<int>(ext_fold_of->size()) == n_rows && ext_k_cv >= 2);
    if (has_ef) f_ev.resize(n_ev);
    Eigen::MatrixXd eta_ev(n_ev, out_dim);
    for (int i = 0; i < n_ev; ++i) {
      int r = (*eval_rows_ptr)[i];
      y_ev[i] = y_rows[r];
      eta_ev.row(i) = oob_eta.row(r);
      if (has_ef) f_ev[i] = (*ext_fold_of)[r];
    }
    if (sample_weight) {
      w_ev.resize(n_ev);
      for (int i = 0; i < n_ev; ++i) w_ev[i] = sample_weight[(*eval_rows_ptr)[i]];
    }
    calibrate_temperature(n_ev, y_ev.data(), eta_ev, tname,
                          sample_weight ? w_ev.data() : nullptr, false,
                          has_ef ? &f_ev : nullptr, has_ef ? ext_k_cv : -1);
  }

  void fit_consolidation_core(int N, const double* y_raw,
                              const Eigen::MatrixXd& d0_base,
                              const Eigen::MatrixXd& d1_trees,
                              const Eigen::MatrixXd& d2_res_nn,
                              const Eigen::MatrixXd& d3_dir_nn,
                              const Eigen::MatrixXd& d4_obv,
                              const Eigen::MatrixXd& d5_reftrees,
                              const Eigen::MatrixXd& d_glt,
                              const Eigen::MatrixXd& d_glt_res,
                              const Eigen::MatrixXd& d_icl,
                              double s3_dir_blend_prior,
                              const Eigen::VectorXd& train_tree_std,
                              const Eigen::VectorXd& train_glt_neff,
                              Eigen::MatrixXd* out_cons_oob_eta = nullptr,
                              const double* sample_weight = nullptr,
                              bool conservative_ext_val = false,
                              const std::vector<int>* ext_fold_of = nullptr,
                              int ext_k_cv = -1) {
    use_consolidation = true;
    cons_bias = 0.0;
    cons_w[0] = 1.0; cons_w[1] = 1.0;
    cons_w[2] = 1.0 - s3_dir_blend_prior; cons_w[3] = s3_dir_blend_prior;
    cons_w[4] = 0.0; cons_w[5] = 1.0;
    cons_w_glt = 0.0;
    cons_w_glt_res = 0.0;
    cons_w_icl = 0.0;
    cons_w_gate = 0.0;
    cons_w_neff_gate = 0.0;
    cons_gate_src = 2;
    tree_std_mean = 0.0;
    tree_std_inv_sd = 1.0;
    glt_neff_mean = 0.0;
    glt_neff_inv_sd = 1.0;
    const int min_cons_n = cfg.surrogate_mode ? 16 : 40;
    if (N < min_cons_n) {
      use_consolidation = false;
      if (out_cons_oob_eta) {
        *out_cons_oob_eta = d0_base + d1_trees + cons_w[2] * d2_res_nn +
                            cons_w[3] * d3_dir_nn + d5_reftrees;
      }
      return;
    }

    const Eigen::MatrixXd* base_comps[9] = {
        &d0_base, &d1_trees, &d2_res_nn, &d3_dir_nn, &d4_obv, &d5_reftrees, &d_glt, &d_glt_res, &d_icl};
    bool base_active[9] = {};
    for (int m = 0; m < 9; ++m) {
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

    // Fit row-wise centered log1p(N_eff(x)) gate standardization for GLT density trust
    Eigen::MatrixXd d7_neff_gate = Eigen::MatrixXd::Zero(N, out_dim);
    if (base_active[6] && train_glt_neff.size() == N) {
      std::vector<double> lnv;
      lnv.reserve(N);
      for (int i = 0; i < N; ++i) {
        if (std::isfinite(train_glt_neff(i))) lnv.push_back(std::log1p(std::max(0.0, train_glt_neff(i))));
      }
      if (!lnv.empty()) {
        double mean_v = 0.0;
        for (double v : lnv) mean_v += v;
        mean_v /= static_cast<double>(lnv.size());
        double ss = 0.0;
        for (double v : lnv) ss += (v - mean_v) * (v - mean_v);
        double sd = (lnv.size() > 1) ? std::sqrt(ss / static_cast<double>(lnv.size() - 1)) : 1.0;
        glt_neff_mean = mean_v;
        glt_neff_inv_sd = (sd > 1e-6 && std::isfinite(sd)) ? (1.0 / sd) : 1.0;
        Eigen::VectorXd u_neff = compute_neff_gate(train_glt_neff);
        for (int c = 0; c < out_dim; ++c) {
          for (int i = 0; i < N; ++i) d7_neff_gate(i, c) = u_neff(i) * d_glt(i, c);
        }
      }
    }

    const Eigen::MatrixXd* comps[11] = {
        &d0_base, &d1_trees, &d2_res_nn, &d3_dir_nn, &d4_obv, &d5_reftrees,
        &d_glt, &d_glt_res, &d_icl, &d6_gate, &d7_neff_gate};
    bool comp_active[11] = {};
    for (int m = 0; m < 11; ++m) {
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

    // Build exact full-prediction simplex basis f_0..f_6 (f_6 = WeaveICL) + residuals r_0, r_1 + gates g_0, g_1
    Eigen::MatrixXd f_mats[7];
    f_mats[0] = (d0_base.rows() == N && d0_base.cols() == out_dim) ? d0_base : Eigen::MatrixXd::Zero(N, out_dim);
    f_mats[1] = f_mats[0] + ((d1_trees.rows() == N && d1_trees.cols() == out_dim) ? d1_trees : Eigen::MatrixXd::Zero(N, out_dim));
    f_mats[2] = f_mats[1] + ((d2_res_nn.rows() == N && d2_res_nn.cols() == out_dim) ? d2_res_nn : Eigen::MatrixXd::Zero(N, out_dim));
    f_mats[3] = f_mats[1] + ((d3_dir_nn.rows() == N && d3_dir_nn.cols() == out_dim) ? d3_dir_nn : Eigen::MatrixXd::Zero(N, out_dim));
    f_mats[4] = f_mats[1] + ((d4_obv.rows() == N && d4_obv.cols() == out_dim) ? d4_obv : Eigen::MatrixXd::Zero(N, out_dim));
    f_mats[5] = f_mats[1] + ((d_glt.rows() == N && d_glt.cols() == out_dim) ? d_glt : Eigen::MatrixXd::Zero(N, out_dim));
    f_mats[6] = f_mats[1] + ((d_icl.rows() == N && d_icl.cols() == out_dim) ? d_icl : Eigen::MatrixXd::Zero(N, out_dim));

    const bool spec_active[7] = {
        comp_active[0], comp_active[0] || comp_active[1],
        comp_active[2], comp_active[3], comp_active[4], comp_active[6], comp_active[8]};
    // Strictly proper TS-Refined LogLoss is Bayes-optimal for ROC-AUC too (Neyman-Pearson) and preserves calibration + paired-t gating
    const bool use_auc_obj = false;
    const bool use_mae_obj = (cfg.task == TaskType::Regression && cfg.eval_metric_code == 4);

    // Optional dispersion matching for ROC-AUC Binary so mismatched logit scales blend fairly
    double spec_scale[7] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    Eigen::MatrixXd f_scaled[7];
    if (use_auc_obj) {
      double ref_sd = 1.0;
      if (spec_active[1]) {
        double mu = f_mats[1].col(0).mean();
        double var = (f_mats[1].col(0).array() - mu).square().mean();
        ref_sd = std::max(1e-4, std::sqrt(var));
      }
      for (int m = 0; m < 7; ++m) {
        if (spec_active[m]) {
          double mu = f_mats[m].col(0).mean();
          double var = (f_mats[m].col(0).array() - mu).square().mean();
          double sd = std::max(1e-4, std::sqrt(var));
          spec_scale[m] = ref_sd / sd;
        }
        f_scaled[m] = f_mats[m] * spec_scale[m];
      }
    } else {
      for (int m = 0; m < 7; ++m) {
        f_scaled[m] = (cfg.task == TaskType::Regression) ? ((f_mats[m].array() - y_m) / y_s).matrix() : f_mats[m];
      }
    }
    Eigen::MatrixXd r0_norm = (cfg.task == TaskType::Regression) ? (d5_reftrees / y_s) : d5_reftrees;
    Eigen::MatrixXd r1_norm = (cfg.task == TaskType::Regression) ? (d_glt_res / y_s) : d_glt_res;
    Eigen::MatrixXd g0_norm = (cfg.task == TaskType::Regression) ? (d6_gate / y_s) : d6_gate;
    Eigen::MatrixXd g1_norm = (cfg.task == TaskType::Regression) ? (d7_neff_gate / y_s) : d7_neff_gate;

    // Exact bijection: simplex theta (pi[0..6], alpha[0..1], gate[0..1], b) -> cons_w + cons_w_glt + cons_w_icl
    auto map_simplex_to_cons = [&](const double pi[7], double a0, double a1, double g0, double g1, double b_norm,
                                   double& out_b, double out_w[6], double& out_glt, double& out_glt_res,
                                   double& out_icl, double& out_gate, double& out_neff_gate) {
      double pe[7];
      for (int m = 0; m < 7; ++m) pe[m] = pi[m] * spec_scale[m];
      double sum_p = pe[0] + pe[1] + pe[2] + pe[3] + pe[4] + pe[5] + pe[6];
      double sum_p1 = pe[1] + pe[2] + pe[3] + pe[4] + pe[5] + pe[6];
      out_w[0] = sum_p;
      out_w[1] = sum_p1;
      out_w[2] = pe[2];
      out_w[3] = pe[3];
      out_w[4] = pe[4];
      out_w[5] = a0;
      out_glt = pe[5];
      out_glt_res = a1;
      out_icl = pe[6];
      out_gate = g0;
      out_neff_gate = g1;
      out_b = (cfg.task == TaskType::Regression) ? (b_norm * y_s + (1.0 - sum_p) * y_m) : b_norm;
    };

    const bool use_ts = (cfg.use_ts_refinement && cfg.task != TaskType::Regression && !use_auc_obj);
    math::TSRefContext ts_ctx;
    if (use_ts) {
      ts_ctx.init(cfg.task, N, out_dim, y_norm.data(), 1.0, sample_weight);
    }
    auto compute_weighted_auc_loss = [&](const double* eta_ptr) -> double {
      std::vector<int> ord(N);
      std::iota(ord.begin(), ord.end(), 0);
      std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (eta_ptr[a] != eta_ptr[b]) return eta_ptr[a] < eta_ptr[b];
        return a < b;
      });
      double pos_w = 0.0, neg_w = 0.0, sum_pos_rank = 0.0;
      for (int i = 0; i < N; ) {
        int j = i + 1;
        while (j < N && eta_ptr[ord[j]] == eta_ptr[ord[i]]) ++j;
        double blk_neg = 0.0, blk_pos = 0.0;
        for (int k = i; k < j; ++k) {
          double wk = sample_weight ? sample_weight[ord[k]] : 1.0;
          if (y_norm[ord[k]] > 0.5) blk_pos += wk;
          else blk_neg += wk;
        }
        sum_pos_rank += blk_pos * (neg_w + 0.5 * blk_neg);
        neg_w += blk_neg;
        pos_w += blk_pos;
        i = j;
      }
      if (pos_w <= 1e-12 || neg_w <= 1e-12) return 0.5;
      return 1.0 - (sum_pos_rank / (pos_w * neg_w));
    };
    auto compute_mae_loss = [&](const double* eta_ptr) -> double {
      double s = 0.0, sw = 0.0;
      for (int i = 0; i < N; ++i) {
        double wi = sample_weight ? sample_weight[i] : 1.0;
        s += wi * std::abs(eta_ptr[i] - y_norm[i]);
        sw += wi;
      }
      return s / std::max(1e-12, sw);
    };
    auto eval_loss_beta_ctx = [&](const double* eta_ptr, double* out_beta, math::TSRefContext* ctx_p) -> double {
      if (out_beta) *out_beta = 1.0;
      if (use_auc_obj) return compute_weighted_auc_loss(eta_ptr);
      if (use_mae_obj) return compute_mae_loss(eta_ptr);
      if (use_ts) {
        return math::compute_ts_refinement(cfg.task, N, out_dim, eta_ptr, y_norm.data(), 1.0, out_beta, ctx_p, nullptr, nullptr, sample_weight);
      }
      return math::compute_task_loss_from_eta(cfg.task, N, out_dim, eta_ptr, y_norm.data(), sample_weight);
    };
    auto eval_loss_beta = [&](const double* eta_ptr, double* out_beta) -> double {
      return eval_loss_beta_ctx(eta_ptr, out_beta, &ts_ctx);
    };

    // Unified Stage-A simplex prior search anchored to Step 3 (includes fine 0.08/0.15 steps & pi_0 SmoothBase mix)
    double pi_prior[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (comp_active[2] || comp_active[3]) {
      const double sd_eff = comp_active[3] ? std::clamp(s3_dir_blend_prior, 0.0, 1.0) : 0.0;
      pi_prior[2] = comp_active[2] ? (1.0 - sd_eff) : 0.0;
      pi_prior[3] = sd_eff;
      if (!comp_active[2] && pi_prior[3] < 1.0) pi_prior[1] = 1.0 - pi_prior[3];
    } else if (comp_active[1]) {
      pi_prior[1] = 1.0;
    } else {
      pi_prior[0] = 1.0;
    }
    double a_prior[2] = {0.0, 0.0};

    auto make_simplex_ep = [&](const double pi[7], double a0, double a1) -> Eigen::MatrixXd {
      Eigen::MatrixXd ep = Eigen::MatrixXd::Zero(N, out_dim);
      for (int m = 0; m < 7; ++m) {
        if (pi[m] != 0.0) ep.noalias() += pi[m] * f_scaled[m];
      }
      if (a0 != 0.0 && comp_active[5]) ep.noalias() += a0 * r0_norm;
      if (a1 != 0.0 && comp_active[7]) ep.noalias() += a1 * r1_norm;
      return ep;
    };

    Eigen::MatrixXd base_ep = make_simplex_ep(pi_prior, 0.0, 0.0);
    double base_beta = 1.0;
    double base_loss = eval_loss_beta(base_ep.data(), &base_beta);
    Eigen::MatrixXd best_ep = base_ep;
    double best_beta = base_beta;
    double best_cv_loss = base_loss;

    const double bt_mult = (std::isfinite(cfg.blend_t_mult) && cfg.blend_t_mult >= 0.0)
                               ? std::clamp(cfg.blend_t_mult, 0.0, 3.0)
                               : 1.0;
    const double prior_t_min = (1.00 + 0.55 / (1.0 + std::sqrt(static_cast<double>(std::max(1, N)) / 1000.0)) +
                                (conservative_ext_val ? 0.35 : 0.0)) * bt_mult;
    const double min_rel_imp = std::max(1e-12, 1e-5 * std::abs(base_loss));

    struct StageASimplexCand {
      double pi[7];
      double a0;
      double a1;
    };
    auto eval_simplex_batch = [&](const std::vector<StageASimplexCand>& cands, bool require_t) {
      const int nc = static_cast<int>(cands.size());
      if (nc <= 0) return;
      std::vector<double> c_loss(nc, std::numeric_limits<double>::infinity());
      std::vector<double> c_beta(nc, 1.0);
      std::vector<uint8_t> c_ok(nc, 0u);
      const double cur_thresh = best_cv_loss - min_rel_imp;
      const bool par_a = (nc >= 4 && static_cast<int64_t>(N) * out_dim >= 16384);
#ifdef _OPENMP
#pragma omp parallel if (par_a)
#endif
      {
        math::TSRefContext thr_ctx;
        if (use_ts) thr_ctx.init(cfg.task, N, out_dim, y_norm.data(), 1.0, sample_weight);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int ci = 0; ci < nc; ++ci) {
          Eigen::MatrixXd cand_ep = make_simplex_ep(cands[ci].pi, cands[ci].a0, cands[ci].a1);
          double cb = 1.0;
          double lc = eval_loss_beta_ctx(cand_ep.data(), &cb, &thr_ctx);
          if (!std::isfinite(lc) || lc >= cur_thresh) continue;
          if (require_t && !use_auc_obj && !use_mae_obj) {
            math::PairedOOFResult pr = math::eval_paired_oof_improvement(
                cfg.task, N, out_dim, best_ep.data(), cand_ep.data(), y_norm.data(),
                best_beta, cb, sample_weight);
            if (!(pr.mean_d > 0.0 && pr.t_stat > prior_t_min)) continue;
          }
          c_loss[ci] = lc;
          c_beta[ci] = cb;
          c_ok[ci] = 1u;
        }
      }
      int best_ci = -1;
      for (int ci = 0; ci < nc; ++ci) {
        if (c_ok[ci] && c_loss[ci] < best_cv_loss - min_rel_imp) {
          best_cv_loss = c_loss[ci];
          best_beta = c_beta[ci];
          best_ci = ci;
        }
      }
      if (best_ci >= 0) {
        for (int m = 0; m < 7; ++m) pi_prior[m] = cands[best_ci].pi[m];
        a_prior[0] = cands[best_ci].a0;
        a_prior[1] = cands[best_ci].a1;
        best_ep = make_simplex_ep(pi_prior, a_prior[0], a_prior[1]);
      }
    };

    // Coordinate simplex sweep (exact convex mixtures over active specialists + fine 0.08/0.15 steps)
    const double mix_grid[7] = {0.08, 0.15, 0.25, 0.40, 0.60, 0.80, 1.00};
    for (int sweep = 0; sweep < 2; ++sweep) {
      std::vector<StageASimplexCand> cands;
      cands.reserve(64);
      for (int m = 0; m < 7; ++m) {
        if (!spec_active[m]) continue;
        for (double a : mix_grid) {
          StageASimplexCand sc;
          for (int k = 0; k < 7; ++k) sc.pi[k] = (1.0 - a) * pi_prior[k];
          sc.pi[m] += a;
          sc.a0 = a_prior[0];
          sc.a1 = a_prior[1];
          cands.push_back(sc);
        }
      }
      eval_simplex_batch(cands, !conservative_ext_val);
    }
    if (comp_active[5] && !conservative_ext_val) {
      const double ar_grid[6] = {0.08, 0.15, 0.30, 0.50, 0.75, 1.00};
      std::vector<StageASimplexCand> rc;
      for (double a0 : ar_grid) {
        StageASimplexCand sc;
        for (int k = 0; k < 7; ++k) sc.pi[k] = pi_prior[k];
        sc.a0 = a0;
        sc.a1 = a_prior[1];
        rc.push_back(sc);
      }
      eval_simplex_batch(rc, true);
    }
    if (comp_active[7] && !conservative_ext_val) {
      const double ar_grid[6] = {0.08, 0.15, 0.30, 0.50, 0.75, 1.00};
      std::vector<StageASimplexCand> rc;
      for (double a1 : ar_grid) {
        StageASimplexCand sc;
        for (int k = 0; k < 7; ++k) sc.pi[k] = pi_prior[k];
        sc.a0 = a_prior[0];
        sc.a1 = a1;
        rc.push_back(sc);
      }
      eval_simplex_batch(rc, true);
    }

    map_simplex_to_cons(pi_prior, a_prior[0], a_prior[1], 0.0, 0.0, 0.0,
                        cons_bias, cons_w, cons_w_glt, cons_w_glt_res, cons_w_icl, cons_w_gate, cons_w_neff_gate);
    cons_gate_src = (cons_w[3] > cons_w[2]) ? 3 : 2;
    if (conservative_ext_val) {
      if (out_cons_oob_eta) {
        if (cfg.task == TaskType::Regression) *out_cons_oob_eta = best_ep.array() * y_s + y_m;
        else *out_cons_oob_eta = std::move(best_ep);
      }
      return;
    }

    // Shared CV folds for apples-to-apples Stage-A vs Stage-B comparison
    int K_cv = 5;
    std::vector<int> fold_of;
    if (ext_fold_of && static_cast<int>(ext_fold_of->size()) == N && ext_k_cv >= 2) {
      std::vector<int> cnt_f(ext_k_cv, 0);
      bool ok_f = true;
      for (int i = 0; i < N; ++i) {
        int fi = (*ext_fold_of)[i];
        if (fi < 0 || fi >= ext_k_cv) { ok_f = false; break; }
        cnt_f[fi]++;
      }
      for (int f = 0; f < ext_k_cv && ok_f; ++f) {
        if (cnt_f[f] < 1) ok_f = false;
      }
      if (ok_f) { K_cv = ext_k_cv; fold_of = *ext_fold_of; }
    }
    if (fold_of.empty()) {
      fold_of = math::make_stratified_folds(
          y_norm.data(), cfg.task, N, K_cv, static_cast<uint64_t>(cfg.seed + 1301));
    }
    std::vector<std::vector<int>> tr_r(K_cv), va_r(K_cv);
    for (int i = 0; i < N; ++i) {
      int rf = fold_of[i];
      va_r[rf].push_back(i);
      for (int f = 0; f < K_cv; ++f) {
        if (f != rf) tr_r[f].push_back(i);
      }
    }

    double pen_grid[4] = {0.5, 2.0, 8.0, 32.0};
    if (std::isfinite(cfg.blend_pen_mult) && cfg.blend_pen_mult > 0.0) {
      const double bp_mult = std::clamp(cfg.blend_pen_mult, 0.05, 10.0);
      for (int pi = 0; pi < 4; ++pi) pen_grid[pi] *= bp_mult;
    }
    const double qp_t_min = (1.00 + 0.75 / (1.0 + std::sqrt(static_cast<double>(std::max(1, N)) / 1000.0))) * bt_mult;
    const double b_lo = (cfg.task == TaskType::Regression) ? -1.0 : ((cfg.task == TaskType::Binary) ? -2.0 : 0.0);
    const double b_hi = (cfg.task == TaskType::Regression) ? 1.0 : ((cfg.task == TaskType::Binary) ? 2.0 : 0.0);
    const double w_hi = (std::isfinite(cfg.blend_w_max) && cfg.blend_w_max > 0.0)
                            ? std::clamp(cfg.blend_w_max, 0.5, 2.5)
                            : 1.5;
    const double g_lim = (std::isfinite(cfg.blend_gate_max) && cfg.blend_gate_max >= 0.0)
                             ? std::clamp(cfg.blend_gate_max, 0.0, 1.0)
                             : 0.55;
    const double lo[12] = {b_lo, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -g_lim, -g_lim};
    const double hi[12] = {b_hi,
                           spec_active[0] ? w_hi : 0.0, spec_active[1] ? w_hi : 0.0,
                           spec_active[2] ? w_hi : 0.0, spec_active[3] ? w_hi : 0.0,
                           spec_active[4] ? w_hi : 0.0, spec_active[5] ? w_hi : 0.0,
                           spec_active[6] ? w_hi : 0.0,
                           comp_active[5] ? w_hi : 0.0, comp_active[7] ? w_hi : 0.0,
                           comp_active[9] ? g_lim : 0.0, comp_active[10] ? g_lim : 0.0};

    // Assemble unified 11-column matrix pointers for simplex QP (cols 0..6 = f_scaled, 7..8 = r0/r1, 9..10 = g0/g1)
    const Eigen::MatrixXd* sx_cols[11] = {
        &f_scaled[0], &f_scaled[1], &f_scaled[2], &f_scaled[3], &f_scaled[4], &f_scaled[5], &f_scaled[6],
        &r0_norm, &r1_norm, &g0_norm, &g1_norm};
    const bool sx_act[11] = {
        spec_active[0], spec_active[1], spec_active[2], spec_active[3], spec_active[4], spec_active[5], spec_active[6],
        comp_active[5], comp_active[7], comp_active[9], comp_active[10]};
    double w_init[12] = {0.0, pi_prior[0], pi_prior[1], pi_prior[2], pi_prior[3], pi_prior[4], pi_prior[5], pi_prior[6],
                         a_prior[0], a_prior[1], 0.0, 0.0};

    auto apply_simplex_reg = [&](Eigen::Matrix<double, 12, 12>& H_mat,
                                 Eigen::Matrix<double, 12, 1>& g_vec,
                                 const double w_cur[12], double nr_d, double sum_h, double pen_rel) {
      double h_sum_act = 0.0;
      int n_h_act = 0;
      for (int a = 1; a <= 7; ++a) {
        if (sx_act[a - 1]) { h_sum_act += H_mat(a, a); ++n_h_act; }
      }
      const double lam_floor = 1e-4 * std::max(1.0, sum_h);
      const double rate = 0.002 + 0.85 / std::sqrt(std::max(16.0, nr_d));
      double h_diag_bar = std::max(lam_floor, (n_h_act > 0) ? (h_sum_act / n_h_act) : 1.0);
      // Isotropic simplex ridge on full-prediction shares (1..7); per-parameter diagonal scaling on bias, residuals (8..9), and gates (10..11)
      double lam_bar = pen_rel * h_diag_bar * rate;
      double lam_sum = 0.25 * lam_bar;
      double sum_pi = w_cur[1] + w_cur[2] + w_cur[3] + w_cur[4] + w_cur[5] + w_cur[6] + w_cur[7];

      if (cfg.task == TaskType::Multiclass) {
        H_mat(0, 0) += 1.0;
      } else {
        double lam0 = 0.05 * pen_rel * std::max(H_mat(0, 0), lam_floor) * rate;
        H_mat(0, 0) += lam0;
        g_vec(0) += lam0 * w_cur[0];
      }
      for (int a = 1; a <= 7; ++a) {
        double w_tgt = (cfg.blend_prior_mode == 1) ? 0.0 : w_init[a];
        H_mat(a, a) += lam_bar;
        g_vec(a) += lam_bar * (w_cur[a] - w_tgt);
        if (sx_act[a - 1]) {
          g_vec(a) += lam_sum * (sum_pi - 1.0);
          for (int b = 1; b <= 7; ++b) {
            if (sx_act[b - 1]) H_mat(a, b) += lam_sum;
          }
        }
      }
      for (int a = 8; a <= 9; ++a) {
        double w_tgt = (cfg.blend_prior_mode == 1) ? 0.0 : w_init[a];
        double lam_a = pen_rel * std::max(H_mat(a, a), lam_floor) * rate;
        H_mat(a, a) += lam_a;
        g_vec(a) += lam_a * (w_cur[a] - w_tgt);
      }
      for (int a = 10; a <= 11; ++a) {
        double lam_a = 2.0 * pen_rel * std::max(H_mat(a, a), lam_floor) * rate;
        H_mat(a, a) += lam_a;
        g_vec(a) += lam_a * w_cur[a];
      }
    };

    auto solve_reg_from_gram = [&](const Eigen::Matrix<double, 12, 12>& H_base,
                                   const Eigen::Matrix<double, 12, 1>& g_base,
                                   double nr_d, double pen_rel,
                                   double w_out[12]) {
      for (int a = 0; a < 12; ++a) w_out[a] = w_init[a];
      if (nr_d < 10.0) return;
      Eigen::Matrix<double, 12, 12> H_mat = H_base;
      Eigen::Matrix<double, 12, 1> w_eig;
      for (int a = 0; a < 12; ++a) w_eig(a) = w_out[a];
      Eigen::Matrix<double, 12, 1> g_vec = H_base * w_eig - g_base;
      apply_simplex_reg(H_mat, g_vec, w_out, nr_d, nr_d, pen_rel);
      double w_new[12];
      math::solve_box_qp(12, H_mat.data(), g_vec.data(), w_out, lo, hi, w_new, 200);
      for (int a = 0; a < 12; ++a) w_out[a] = w_new[a];
    };

    // Weighted median intercept helper for MAE objective
    auto weighted_median_shift = [&](const std::vector<int>& rows, const double w_cur[12]) -> double {
      std::vector<std::pair<double, double>> rw;
      rw.reserve(rows.size());
      double sw = 0.0;
      for (int idx : rows) {
        double pred = 0.0;
        for (int m = 0; m < 11; ++m) {
          if (sx_act[m] && w_cur[m + 1] != 0.0) pred += w_cur[m + 1] * (*sx_cols[m])(idx, 0);
        }
        double wi = sample_weight ? sample_weight[idx] : 1.0;
        rw.emplace_back(y_norm[idx] - pred, wi);
        sw += wi;
      }
      if (rw.empty() || sw <= 1e-12) return 0.0;
      std::sort(rw.begin(), rw.end());
      double acc = 0.0, half = 0.5 * sw;
      for (const auto& p : rw) {
        acc += p.second;
        if (acc >= half) return std::clamp(p.first, b_lo, b_hi);
      }
      return std::clamp(rw.back().first, b_lo, b_hi);
    };

    auto solve_mae_fold = [&](const std::vector<int>& rows, double pen_rel, double w_out[12]) {
      for (int a = 0; a < 12; ++a) w_out[a] = w_init[a];
      int nr = static_cast<int>(rows.size());
      if (nr < 10) return;
      for (int irls = 0; irls < 6; ++irls) {
        Eigen::Matrix<double, 12, 12> H_base = Eigen::Matrix<double, 12, 12>::Zero();
        Eigen::Matrix<double, 12, 1> g_base = Eigen::Matrix<double, 12, 1>::Zero();
        double sw_tot = 0.0;
        for (int idx : rows) {
          double x[12];
          x[0] = 1.0;
          double pred = w_out[0];
          for (int m = 0; m < 11; ++m) {
            x[m + 1] = sx_act[m] ? (*sx_cols[m])(idx, 0) : 0.0;
            pred += w_out[m + 1] * x[m + 1];
          }
          double base_wi = sample_weight ? sample_weight[idx] : 1.0;
          double wi = base_wi / std::max(std::abs(pred - y_norm[idx]), 0.05);
          sw_tot += wi;
          double yi = y_norm[idx];
          for (int a = 0; a < 12; ++a) {
            g_base(a) += wi * yi * x[a];
            for (int b = a; b < 12; ++b) {
              double hv = wi * x[a] * x[b];
              H_base(a, b) += hv;
              if (a != b) H_base(b, a) += hv;
            }
          }
        }
        double w_next[12];
        solve_reg_from_gram(H_base, g_base, sw_tot, pen_rel, w_next);
        double d2 = 0.0;
        for (int a = 0; a < 12; ++a) {
          double d = w_next[a] - w_out[a];
          d2 += d * d;
          w_out[a] = w_next[a];
        }
        if (d2 < 1e-7) break;
      }
      w_out[0] = weighted_median_shift(rows, w_out);
    };

    int act_m[11] = {};
    int M_act = 0;
    for (int m = 0; m < 11; ++m) {
      if (sx_act[m]) act_m[M_act++] = m;
    }
    std::vector<double> flat_comp;
    std::vector<int> y_cls_idx;
    if (cfg.task != TaskType::Regression && M_act > 0) {
      flat_comp.resize(static_cast<size_t>(N) * static_cast<size_t>(out_dim) * static_cast<size_t>(M_act));
      const size_t row_stride = static_cast<size_t>(out_dim) * static_cast<size_t>(M_act);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 1024)
#endif
      for (int i = 0; i < N; ++i) {
        double* dst = flat_comp.data() + static_cast<size_t>(i) * row_stride;
        for (int c = 0; c < out_dim; ++c) {
          double* dc = dst + static_cast<size_t>(c) * static_cast<size_t>(M_act);
          for (int u = 0; u < M_act; ++u) dc[u] = (*sx_cols[act_m[u]])(i, c);
        }
      }
      if (cfg.task == TaskType::Multiclass) {
        y_cls_idx.resize(N);
        for (int i = 0; i < N; ++i) {
          y_cls_idx[i] = std::clamp(static_cast<int>(std::llround(y_norm[i])), 0, out_dim - 1);
        }
      }
    }

    auto solve_cls_fold = [&](const std::vector<int>& rows, double pen_rel, bool allow_block_par, double w_out[12]) {
      for (int a = 0; a < 12; ++a) w_out[a] = w_init[a];
      int nr = static_cast<int>(rows.size());
      if (nr < 10 || M_act == 0) return;

      constexpr int kBlk = 8192;
      const int n_blk = (nr + kBlk - 1) / kBlk;
      const bool par_blk = allow_block_par && (nr >= 16384) && (n_blk >= 2);
      const size_t row_stride = static_cast<size_t>(out_dim) * static_cast<size_t>(M_act);

      std::vector<Eigen::Matrix<double, 12, 12>> blk_H(n_blk);
      std::vector<Eigen::Matrix<double, 12, 1>> blk_g(n_blk);
      std::vector<double> blk_sh(n_blk, 0.0);

      for (int it = 0; it < 12; ++it) {
        double wa[11];
        for (int u = 0; u < M_act; ++u) wa[u] = w_out[act_m[u] + 1];

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (par_blk)
#endif
        for (int bi = 0; bi < n_blk; ++bi) {
          int k0 = bi * kBlk;
          int k1 = std::min(nr, k0 + kBlk);
          double H_loc[11][11] = {};
          double g_loc[11] = {};
          double H00 = 0.0, g0 = 0.0;
          double H0_row[11] = {};
          double sh = 0.0;
          double e_st[32], p_st[32];
          std::vector<double> e_heap, p_heap;
          double* e_row = e_st;
          double* p_row = p_st;
          if (out_dim > 32) {
            e_heap.resize(out_dim);
            p_heap.resize(out_dim);
            e_row = e_heap.data();
            p_row = p_heap.data();
          }

          if (cfg.task == TaskType::Multiclass) {
            double p_dot[11], df[11];
            for (int k = k0; k < k1; ++k) {
              const int idx = rows[k];
              const double wi = sample_weight ? sample_weight[idx] : 1.0;
              const double* row_f = flat_comp.data() + static_cast<size_t>(idx) * row_stride;
              double max_e = -std::numeric_limits<double>::infinity();
              for (int c = 0; c < out_dim; ++c) {
                const double* fc = row_f + static_cast<size_t>(c) * static_cast<size_t>(M_act);
                double ev = 0.0;
                for (int u = 0; u < M_act; ++u) ev += wa[u] * fc[u];
                e_row[c] = ev;
                if (ev > max_e) max_e = ev;
              }
              for (int c = 0; c < out_dim; ++c) p_row[c] = std::clamp(e_row[c] - max_e, -60.0, 0.0);
              math::vexp_f64(out_dim, p_row, p_row);
              double se = 0.0;
              for (int c = 0; c < out_dim; ++c) se += p_row[c];
              const double inv_se = 1.0 / std::max(1e-30, se);
              const int cls = y_cls_idx[idx];
              for (int u = 0; u < M_act; ++u) p_dot[u] = 0.0;
              for (int c = 0; c < out_dim; ++c) {
                const double pc = p_row[c] * inv_se;
                p_row[c] = pc;
                sh += wi * std::max(pc * (1.0 - pc), 1e-4);
                const double* fc = row_f + static_cast<size_t>(c) * static_cast<size_t>(M_act);
                for (int u = 0; u < M_act; ++u) p_dot[u] += pc * fc[u];
              }
              for (int c = 0; c < out_dim; ++c) {
                const double pc = p_row[c];
                const double gc = wi * (pc - ((c == cls) ? 1.0 : 0.0));
                const double wpc = wi * pc;
                const double* fc = row_f + static_cast<size_t>(c) * static_cast<size_t>(M_act);
                for (int u = 0; u < M_act; ++u) {
                  g_loc[u] += gc * fc[u];
                  df[u] = fc[u] - p_dot[u];
                }
                for (int u = 0; u < M_act; ++u) {
                  const double wpu = wpc * df[u];
                  for (int v = u; v < M_act; ++v) H_loc[u][v] += wpu * df[v];
                }
              }
            }
          } else {
            for (int k = k0; k < k1; ++k) {
              const int idx = rows[k];
              const double wi = sample_weight ? sample_weight[idx] : 1.0;
              const double* fc = flat_comp.data() + static_cast<size_t>(idx) * static_cast<size_t>(M_act);
              double eta = w_out[0];
              for (int u = 0; u < M_act; ++u) eta += wa[u] * fc[u];
              const double p = 1.0 / (1.0 + std::exp(-std::clamp(eta, -25.0, 25.0)));
              const double gi = wi * (p - y_norm[idx]);
              const double hi_val = wi * std::max(p * (1.0 - p), 1e-4);
              sh += hi_val;
              g0 += gi;
              H00 += hi_val;
              for (int u = 0; u < M_act; ++u) {
                const double fu = fc[u];
                g_loc[u] += gi * fu;
                const double hu = hi_val * fu;
                H0_row[u] += hu;
                for (int v = u; v < M_act; ++v) H_loc[u][v] += hu * fc[v];
              }
            }
          }

          Eigen::Matrix<double, 12, 12> Hb = Eigen::Matrix<double, 12, 12>::Zero();
          Eigen::Matrix<double, 12, 1> gb = Eigen::Matrix<double, 12, 1>::Zero();
          if (cfg.task == TaskType::Binary) {
            Hb(0, 0) = H00;
            gb(0) = g0;
            for (int u = 0; u < M_act; ++u) {
              int a = act_m[u] + 1;
              Hb(0, a) = H0_row[u];
              Hb(a, 0) = H0_row[u];
            }
          }
          for (int u = 0; u < M_act; ++u) {
            int a = act_m[u] + 1;
            gb(a) = g_loc[u];
            for (int v = u; v < M_act; ++v) {
              int b = act_m[v] + 1;
              Hb(a, b) = H_loc[u][v];
              if (a != b) Hb(b, a) = H_loc[u][v];
            }
          }
          blk_H[bi] = Hb;
          blk_g[bi] = gb;
          blk_sh[bi] = sh;
        }

        Eigen::Matrix<double, 12, 12> H_mat = Eigen::Matrix<double, 12, 12>::Zero();
        Eigen::Matrix<double, 12, 1> g_vec = Eigen::Matrix<double, 12, 1>::Zero();
        double sum_h = 0.0;
        for (int bi = 0; bi < n_blk; ++bi) {
          H_mat += blk_H[bi];
          g_vec += blk_g[bi];
          sum_h += blk_sh[bi];
        }
        apply_simplex_reg(H_mat, g_vec, w_out, static_cast<double>(nr), sum_h, pen_rel);
        double w_new[12];
        math::solve_box_qp(12, H_mat.data(), g_vec.data(), w_out, lo, hi, w_new, 200);
        double step_sq = 0.0;
        for (int a = 0; a < 12; ++a) {
          double d = w_new[a] - w_out[a];
          step_sq += d * d;
          w_out[a] = w_new[a];
        }
        if (step_sq < 1e-8) break;
      }
    };

    std::vector<Eigen::MatrixXd> cv_etas(4, Eigen::MatrixXd(N, out_dim));
    const int total_cv = 4 * K_cv;
    double best_pen = -1.0;

    if (cfg.task == TaskType::Regression) {
      if (use_mae_obj) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (total_cv >= 4 && N >= 256)
#endif
        for (int pf = 0; pf < total_cv; ++pf) {
          int pi = pf / K_cv;
          int f = pf % K_cv;
          double wf[12];
          solve_mae_fold(tr_r[f], pen_grid[pi], wf);
          for (int idx : va_r[f]) {
            double ev = wf[0];
            for (int m = 0; m < 11; ++m) {
              if (sx_act[m] && wf[m + 1] != 0.0) ev += wf[m + 1] * (*sx_cols[m])(idx, 0);
            }
            cv_etas[pi](idx, 0) = ev;
          }
        }
      } else {
        std::vector<Eigen::Matrix<double, 12, 12>> H_f(K_cv, Eigen::Matrix<double, 12, 12>::Zero());
        std::vector<Eigen::Matrix<double, 12, 1>> g_f(K_cv, Eigen::Matrix<double, 12, 1>::Zero());
        std::vector<double> w_f(K_cv, 0.0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (K_cv >= 2 && N >= 256)
#endif
        for (int f = 0; f < K_cv; ++f) {
          Eigen::Matrix<double, 12, 12> Hf = Eigen::Matrix<double, 12, 12>::Zero();
          Eigen::Matrix<double, 12, 1> gf = Eigen::Matrix<double, 12, 1>::Zero();
          double wf = 0.0;
          for (int idx : va_r[f]) {
            double wi = sample_weight ? sample_weight[idx] : 1.0;
            wf += wi;
            double x[12];
            x[0] = 1.0;
            for (int m = 0; m < 11; ++m) x[m + 1] = sx_act[m] ? (*sx_cols[m])(idx, 0) : 0.0;
            double yi = y_norm[idx];
            for (int a = 0; a < 12; ++a) {
              gf(a) += wi * yi * x[a];
              for (int b = a; b < 12; ++b) {
                double hv = wi * x[a] * x[b];
                Hf(a, b) += hv;
                if (a != b) Hf(b, a) += hv;
              }
            }
          }
          H_f[f] = Hf; g_f[f] = gf; w_f[f] = wf;
        }
        Eigen::Matrix<double, 12, 12> H_tot = Eigen::Matrix<double, 12, 12>::Zero();
        Eigen::Matrix<double, 12, 1> g_tot = Eigen::Matrix<double, 12, 1>::Zero();
        double w_tot = 0.0;
        for (int f = 0; f < K_cv; ++f) { H_tot += H_f[f]; g_tot += g_f[f]; w_tot += w_f[f]; }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (total_cv >= 4 && N >= 256)
#endif
        for (int pf = 0; pf < total_cv; ++pf) {
          int pi = pf / K_cv;
          int f = pf % K_cv;
          double wf[12];
          double nr_tr = sample_weight ? (w_tot - w_f[f]) : static_cast<double>(tr_r[f].size());
          solve_reg_from_gram(H_tot - H_f[f], g_tot - g_f[f], nr_tr, pen_grid[pi], wf);
          for (int idx : va_r[f]) {
            double ev = wf[0];
            for (int m = 0; m < 11; ++m) {
              if (sx_act[m] && wf[m + 1] != 0.0) ev += wf[m + 1] * (*sx_cols[m])(idx, 0);
            }
            cv_etas[pi](idx, 0) = ev;
          }
        }
        int best_pi = -1;
        double cur_best_loss = best_cv_loss;
        for (int pi = 0; pi < 4; ++pi) {
          math::PairedOOFResult pr = math::eval_paired_oof_improvement(
              cfg.task, N, 1, best_ep.data(), cv_etas[pi].data(), y_norm.data(), 1.0, 1.0, sample_weight);
          if (std::isfinite(pr.cand_loss) && pr.cand_loss < cur_best_loss &&
              pr.mean_d > 0.0 && pr.t_stat > qp_t_min) {
            cur_best_loss = pr.cand_loss;
            best_pi = pi;
          }
        }
        if (best_pi >= 0) {
          double w_fin[12];
          solve_reg_from_gram(H_tot, g_tot, sample_weight ? w_tot : static_cast<double>(N),
                              pen_grid[best_pi], w_fin);
          map_simplex_to_cons(w_fin + 1, w_fin[8], w_fin[9], w_fin[10], w_fin[11], w_fin[0],
                              cons_bias, cons_w, cons_w_glt, cons_w_glt_res, cons_w_icl, cons_w_gate, cons_w_neff_gate);
          cons_gate_src = (cons_w[3] > cons_w[2]) ? 3 : 2;
          if (out_cons_oob_eta) *out_cons_oob_eta = cv_etas[best_pi].array() * y_s + y_m;
          return;
        }
        if (out_cons_oob_eta) *out_cons_oob_eta = best_ep.array() * y_s + y_m;
        return;
      }

      // MAE penalty selection & final fit
      int best_pi = -1;
      double cur_best_loss = best_cv_loss;
      for (int pi = 0; pi < 4; ++pi) {
        double ml = compute_mae_loss(cv_etas[pi].data());
        if (std::isfinite(ml) && ml < cur_best_loss - min_rel_imp) {
          cur_best_loss = ml;
          best_pi = pi;
        }
      }
      if (best_pi >= 0) {
        std::vector<int> all_rows(N);
        std::iota(all_rows.begin(), all_rows.end(), 0);
        double w_fin[12];
        solve_mae_fold(all_rows, pen_grid[best_pi], w_fin);
        map_simplex_to_cons(w_fin + 1, w_fin[8], w_fin[9], w_fin[10], w_fin[11], w_fin[0],
                            cons_bias, cons_w, cons_w_glt, cons_w_glt_res, cons_w_icl, cons_w_gate, cons_w_neff_gate);
        cons_gate_src = (cons_w[3] > cons_w[2]) ? 3 : 2;
        if (out_cons_oob_eta) *out_cons_oob_eta = cv_etas[best_pi].array() * y_s + y_m;
        return;
      }
      if (out_cons_oob_eta) *out_cons_oob_eta = best_ep.array() * y_s + y_m;
      return;
    }

    const size_t eval_row_stride = static_cast<size_t>(out_dim) * static_cast<size_t>(M_act);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (total_cv >= 4 && N >= 256)
#endif
    for (int pf = 0; pf < total_cv; ++pf) {
      int pi = pf / K_cv;
      int f = pf % K_cv;
      double wf[12];
      solve_cls_fold(tr_r[f], pen_grid[pi], false, wf);
      double fwa[11];
      for (int u = 0; u < M_act; ++u) fwa[u] = wf[act_m[u] + 1];
      for (int idx : va_r[f]) {
        const double* row_f = (M_act > 0) ? (flat_comp.data() + static_cast<size_t>(idx) * eval_row_stride) : nullptr;
        for (int c = 0; c < out_dim; ++c) {
          double ev = (cfg.task == TaskType::Binary) ? wf[0] : 0.0;
          if (row_f) {
            const double* fc = row_f + static_cast<size_t>(c) * static_cast<size_t>(M_act);
            for (int u = 0; u < M_act; ++u) ev += fwa[u] * fc[u];
          }
          cv_etas[pi](idx, c) = ev;
        }
      }
    }

    int best_pi = -1;
    double cur_best_loss = best_cv_loss;
    for (int pi = 0; pi < 4; ++pi) {
      double cand_beta = 1.0;
      double cv_loss = eval_loss_beta(cv_etas[pi].data(), &cand_beta);
      bool ok = std::isfinite(cv_loss) && (cv_loss < cur_best_loss - min_rel_imp);
      if (ok && !use_auc_obj) {
        math::PairedOOFResult pr = math::eval_paired_oof_improvement(
            cfg.task, N, out_dim, best_ep.data(), cv_etas[pi].data(), y_norm.data(),
            best_beta, cand_beta, sample_weight);
        ok = (pr.mean_d > 0.0) && (pr.t_stat > qp_t_min);
      }
      if (ok) {
        cur_best_loss = cv_loss;
        best_pi = pi;
      }
    }
    if (best_pi >= 0) best_pen = pen_grid[best_pi];

    if (best_pen > 0.0) {
      std::vector<int> all_rows(N);
      std::iota(all_rows.begin(), all_rows.end(), 0);
      double w_fin[12];
      solve_cls_fold(all_rows, best_pen, true, w_fin);
      map_simplex_to_cons(w_fin + 1, w_fin[8], w_fin[9], w_fin[10], w_fin[11], w_fin[0],
                          cons_bias, cons_w, cons_w_glt, cons_w_glt_res, cons_w_icl, cons_w_gate, cons_w_neff_gate);
      cons_gate_src = (cons_w[3] > cons_w[2]) ? 3 : 2;
      if (out_cons_oob_eta) *out_cons_oob_eta = std::move(cv_etas[best_pi]);
    } else if (out_cons_oob_eta) {
      *out_cons_oob_eta = std::move(best_ep);
    }
  }

  void fit_consolidation(int N, const double* y_raw,
                         const Eigen::MatrixXd& d0_base,
                         const Eigen::MatrixXd& d1_trees,
                         const Eigen::MatrixXd& d2_res_nn,
                         const Eigen::MatrixXd& d3_dir_nn,
                         const Eigen::MatrixXd& d4_obv,
                         const Eigen::MatrixXd& d5_reftrees,
                         const Eigen::MatrixXd& d_glt,
                         const Eigen::MatrixXd& d_glt_res,
                         const Eigen::MatrixXd& d_icl,
                         double s3_dir_blend_prior,
                         const Eigen::VectorXd& train_tree_std,
                         const Eigen::VectorXd& train_glt_neff,
                         Eigen::MatrixXd* out_cons_oob_eta = nullptr,
                         const double* sample_weight = nullptr,
                         bool conservative_ext_val = false,
                         const std::vector<int>* eval_rows_ptr = nullptr,
                         const std::vector<int>* ext_fold_of = nullptr,
                         int ext_k_cv = -1) {
    if (!eval_rows_ptr || conservative_ext_val || static_cast<int>(eval_rows_ptr->size()) >= N ||
        eval_rows_ptr->empty()) {
      fit_consolidation_core(N, y_raw, d0_base, d1_trees, d2_res_nn, d3_dir_nn, d4_obv, d5_reftrees, d_glt, d_glt_res, d_icl,
                             s3_dir_blend_prior, train_tree_std, train_glt_neff,
                             out_cons_oob_eta, sample_weight, conservative_ext_val,
                             ext_fold_of, ext_k_cv);
      return;
    }

    const std::vector<int>& rows = *eval_rows_ptr;
    const int n_ev = static_cast<int>(rows.size());
    auto compact_m = [&](const Eigen::MatrixXd& M) -> Eigen::MatrixXd {
      if (M.rows() != N || M.cols() != out_dim) return Eigen::MatrixXd(0, out_dim);
      Eigen::MatrixXd out(n_ev, out_dim);
      for (int i = 0; i < n_ev; ++i) out.row(i) = M.row(rows[i]);
      return out;
    };
    auto compact_v = [&](const Eigen::VectorXd& V) -> Eigen::VectorXd {
      if (V.size() != N) return Eigen::VectorXd(0);
      Eigen::VectorXd out(n_ev);
      for (int i = 0; i < n_ev; ++i) out(i) = V(rows[i]);
      return out;
    };
    std::vector<double> y_ev(n_ev), sw_ev;
    for (int i = 0; i < n_ev; ++i) y_ev[i] = y_raw[rows[i]];
    if (sample_weight) {
      sw_ev.resize(n_ev);
      for (int i = 0; i < n_ev; ++i) sw_ev[i] = sample_weight[rows[i]];
    }
    std::vector<int> ev_fold_of, ev_f_remap;
    int ev_k_cv = -1;
    if (ext_fold_of && static_cast<int>(ext_fold_of->size()) == N && ext_k_cv >= 2) {
      ev_f_remap.assign(ext_k_cv, -1);
      ev_fold_of.resize(n_ev);
      int next_f = 0;
      for (int i = 0; i < n_ev; ++i) {
        int f = (*ext_fold_of)[rows[i]];
        if (f < 0 || f >= ext_k_cv) { next_f = 0; break; }
        if (ev_f_remap[f] < 0) ev_f_remap[f] = next_f++;
        ev_fold_of[i] = ev_f_remap[f];
      }
      if (next_f >= 2) ev_k_cv = next_f;
      else ev_fold_of.clear();
    }

    Eigen::MatrixXd cons_ev_eta;
    fit_consolidation_core(n_ev, y_ev.data(),
                           compact_m(d0_base), compact_m(d1_trees), compact_m(d2_res_nn),
                           compact_m(d3_dir_nn), compact_m(d4_obv), compact_m(d5_reftrees),
                           compact_m(d_glt), compact_m(d_glt_res), compact_m(d_icl), s3_dir_blend_prior,
                           compact_v(train_tree_std), compact_v(train_glt_neff),
                           &cons_ev_eta, sample_weight ? sw_ev.data() : nullptr, false,
                           (ev_k_cv >= 2) ? &ev_fold_of : nullptr, ev_k_cv);

    if (out_cons_oob_eta) {
      *out_cons_oob_eta = cons_w[0] * d0_base + cons_w[1] * d1_trees + cons_w[2] * d2_res_nn +
                          cons_w[3] * d3_dir_nn + cons_w[4] * d4_obv + cons_w[5] * d5_reftrees +
                          cons_w_glt * d_glt + cons_w_glt_res * d_glt_res + cons_w_icl * d_icl;
      if (use_consolidation && std::abs(cons_w_gate) > 1e-9 && train_tree_std.size() == N) {
        Eigen::VectorXd u_g = compute_uncertainty_gate(train_tree_std);
        const Eigen::MatrixXd& g_src = (cons_gate_src == 3) ? d3_dir_nn : d2_res_nn;
        for (int c = 0; c < out_dim; ++c) out_cons_oob_eta->col(c).array() += cons_w_gate * u_g.array() * g_src.col(c).array();
      }
      if (use_consolidation && std::abs(cons_w_neff_gate) > 1e-9 && train_glt_neff.size() == N && d_glt.rows() == N) {
        Eigen::VectorXd u_ng = compute_neff_gate(train_glt_neff);
        for (int c = 0; c < out_dim; ++c) out_cons_oob_eta->col(c).array() += cons_w_neff_gate * u_ng.array() * d_glt.col(c).array();
      }
      if (use_consolidation && (cfg.task == TaskType::Regression || cfg.task == TaskType::Binary)) {
        out_cons_oob_eta->array() += cons_bias;
      }
      for (int i = 0; i < n_ev; ++i) {
        out_cons_oob_eta->row(rows[i]) = cons_ev_eta.row(i);
      }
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

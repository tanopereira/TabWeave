#include "tabweave/c_api.h"
#include "tabweave/geodesic_transport.hpp"
#include "tabweave/tabweave_model.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <utility>

namespace {

thread_local std::string g_last_error;

void set_last_error(const char* msg) {
  g_last_error = msg ? msg : "";
}

struct TabWeaveWrapper {
  tabweave::ModelConfig cfg;
  tabweave::TabWeaveModel model;
  bool is_fitted = false;
};

struct GLTWrapper {
  tabweave::GLTConfig cfg;
  tabweave::GeodesicTransport model;
  bool is_fitted = false;
};

bool valid_task_code(int t) { return t >= 0 && t <= 2; }
bool valid_stage_code(int s) { return s >= 1 && s <= 5; }

tabweave::TaskType parse_task(int t) {
  if (t == 1) return tabweave::TaskType::Binary;
  if (t == 2) return tabweave::TaskType::Multiclass;
  return tabweave::TaskType::Regression;
}

tabweave::AblationStage parse_stage(int s) {
  switch (s) {
    case 1: return tabweave::AblationStage::Stage1_SmoothBase;
    case 2: return tabweave::AblationStage::Stage2_PlainTrees;
    case 3: return tabweave::AblationStage::Stage3_SlopeTrees;
    case 4: return tabweave::AblationStage::Stage4_ResidualMLP;
    default: return tabweave::AblationStage::Stage5_FullBlend;
  }
}

} // namespace

extern "C" {

tabweave_handle tabweave_create(int task_type, int ablation_stage, int num_classes, int n_threads, int seed) {
  if (!valid_task_code(task_type) || !valid_stage_code(ablation_stage)) return nullptr;
  if (task_type == 2 && num_classes < 2) return nullptr;
  try {
    auto* w = new TabWeaveWrapper();
    w->cfg.task = parse_task(task_type);
    w->cfg.stage = parse_stage(ablation_stage);
    w->cfg.num_classes = (w->cfg.task == tabweave::TaskType::Multiclass) ? num_classes : 1;
    w->cfg.n_threads = (n_threads > 0) ? n_threads : 4;
    w->cfg.seed = seed;
    w->cfg.use_ts_refinement = (w->cfg.task != tabweave::TaskType::Regression);
    w->is_fitted = false;
    return static_cast<tabweave_handle>(w);
  } catch (...) {
    return nullptr;
  }
}

int tabweave_set_params(tabweave_handle handle,
                        int max_depth, int max_leaves, int n_rounds,
                        double tree_lr, double lambda_level,
                        double subsample, double colsample,
                        int hidden_dim, double trunk_lr, double weight_decay) {
  if (!handle) return -1;
  if (!std::isfinite(tree_lr) || !std::isfinite(lambda_level) ||
      !std::isfinite(subsample) || !std::isfinite(colsample) ||
      !std::isfinite(trunk_lr) || !std::isfinite(weight_decay)) {
    return -1;
  }
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  w->cfg.max_depth = max_depth;
  w->cfg.max_leaves = max_leaves;
  w->cfg.n_rounds = n_rounds;
  w->cfg.tree_lr = tree_lr;
  w->cfg.lambda_level = lambda_level;
  w->cfg.subsample = subsample;
  w->cfg.colsample = colsample;
  w->cfg.hidden_dim = hidden_dim;
  w->cfg.trunk_lr = trunk_lr;
  w->cfg.weight_decay = weight_decay;
  return 0;
}

int tabweave_set_tree_options(tabweave_handle handle,
                              int min_child_cnt,
                              int enable_regime_gain,
                              double regime_alpha) {
  if (!handle || !std::isfinite(regime_alpha)) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  w->cfg.min_child_cnt = min_child_cnt;
  w->cfg.enable_regime_gain = enable_regime_gain;
  w->cfg.regime_alpha = regime_alpha;
  return 0;
}

int tabweave_set_hpo_options(tabweave_handle handle,
                             double lambda_l1, double min_split_t2,
                             double colsample_bynode, double nystrom_bw_mult,
                             int direct_hidden_dim, int k_pathways,
                             double nn_wd_mult, double nn_dropout_mult,
                             int obv_depth, int obv_rounds) {
  if (!handle || !std::isfinite(lambda_l1) || !std::isfinite(min_split_t2) ||
      !std::isfinite(colsample_bynode) || !std::isfinite(nystrom_bw_mult) ||
      !std::isfinite(nn_wd_mult) || !std::isfinite(nn_dropout_mult)) {
    return -1;
  }
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  w->cfg.lambda_l1 = lambda_l1;
  w->cfg.min_split_t2 = min_split_t2;
  w->cfg.colsample_bynode = colsample_bynode;
  w->cfg.nystrom_bw_mult = nystrom_bw_mult;
  w->cfg.direct_hidden_dim = direct_hidden_dim;
  w->cfg.k_pathways = k_pathways;
  w->cfg.nn_wd_mult = nn_wd_mult;
  w->cfg.nn_dropout_mult = nn_dropout_mult;
  w->cfg.obv_depth = obv_depth;
  w->cfg.obv_rounds = obv_rounds;
  return 0;
}

int tabweave_set_categorical_cols(tabweave_handle handle,
                                  const int* cat_cols, int n_cat_cols) {
  if (!handle || n_cat_cols < 0 || (n_cat_cols > 0 && !cat_cols)) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  try {
    w->cfg.cat_cols.clear();
    w->cfg.cat_cols.reserve(static_cast<size_t>(n_cat_cols));
    for (int i = 0; i < n_cat_cols; ++i) {
      if (cat_cols[i] >= 0) w->cfg.cat_cols.push_back(cat_cols[i]);
    }
    return 0;
  } catch (...) {
    return -2;
  }
}

int tabweave_set_runtime_options(tabweave_handle handle,
                                 int preset, int k_folds,
                                 double time_limit_sec,
                                 int surrogate_mode) {
  if (!handle || !std::isfinite(time_limit_sec)) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  if (preset >= 0) w->cfg.preset = std::clamp(preset, 0, 2);
  if (k_folds > 0) w->cfg.k_folds = std::clamp(k_folds, 2, 10);
  else if (k_folds == 0) w->cfg.k_folds = -1;
  if (time_limit_sec >= 0.0) w->cfg.time_limit_sec = time_limit_sec;
  if (surrogate_mode >= 0) w->cfg.surrogate_mode = (surrogate_mode != 0);
  return 0;
}

int tabweave_set_active_folds(tabweave_handle handle, int active_folds) {
  if (!handle) return -1;
  TabWeaveWrapper* w = static_cast<TabWeaveWrapper*>(handle);
  w->cfg.active_folds = (active_folds > 0) ? active_folds : -1;
  return 0;
}

int tabweave_set_int_option(tabweave_handle handle, const char* key, int value) {
  if (!handle || !key) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  auto& c = w->cfg;
  if (std::strcmp(key, "max_depth") == 0) c.max_depth = value;
  else if (std::strcmp(key, "max_leaves") == 0) c.max_leaves = value;
  else if (std::strcmp(key, "n_rounds") == 0) c.n_rounds = value;
  else if (std::strcmp(key, "hidden_dim") == 0) c.hidden_dim = value;
  else if (std::strcmp(key, "min_child_cnt") == 0) c.min_child_cnt = value;
  else if (std::strcmp(key, "enable_regime_gain") == 0) c.enable_regime_gain = value;
  else if (std::strcmp(key, "direct_hidden_dim") == 0) c.direct_hidden_dim = value;
  else if (std::strcmp(key, "k_pathways") == 0) c.k_pathways = value;
  else if (std::strcmp(key, "obv_depth") == 0) c.obv_depth = value;
  else if (std::strcmp(key, "obv_rounds") == 0) c.obv_rounds = value;
  else if (std::strcmp(key, "manifold_max_support") == 0) c.manifold_max_support = (value > 0) ? value : 65536;
  else if (std::strcmp(key, "smooth_force_kernel") == 0) c.smooth_force_kernel = value;
  else if (std::strcmp(key, "smooth_max_pairs") == 0) c.smooth_max_pairs = value;
  else if (std::strcmp(key, "tree_patience") == 0) c.tree_patience = value;
  else if (std::strcmp(key, "allow_dual_stream") == 0) c.allow_dual_stream = value;
  else if (std::strcmp(key, "nn_n_layers") == 0) c.nn_n_layers = value;
  else if (std::strcmp(key, "nn_max_epochs") == 0) c.nn_max_epochs = value;
  else if (std::strcmp(key, "nn_patience") == 0) c.nn_patience = value;
  else if (std::strcmp(key, "nn_batch_size") == 0) c.nn_batch_size = value;
  else if (std::strcmp(key, "nn_ple_bins") == 0) c.nn_ple_bins = value;
  else if (std::strcmp(key, "nn_periodic_k_freq") == 0) c.nn_periodic_k_freq = value;
  else if (std::strcmp(key, "nn_allow_cycle2") == 0) c.nn_allow_cycle2 = value;
  else if (std::strcmp(key, "nn_use_qnorm") == 0) c.nn_use_qnorm = value;
  else if (std::strcmp(key, "glt_mode") == 0) c.glt_mode = value;
  else if (std::strcmp(key, "glt_n_landmarks") == 0) c.glt_n_landmarks = value;
  else if (std::strcmp(key, "glt_r_eval") == 0) c.glt_r_eval = value;
  else if (std::strcmp(key, "glt_top_k") == 0) c.glt_top_k = value;
  else if (std::strcmp(key, "glt_tangent_dim") == 0) c.glt_tangent_dim = value;
  else if (std::strcmp(key, "glt_emb_dim") == 0) c.glt_emb_dim = value;
  else if (std::strcmp(key, "glt_hidden_dim") == 0) c.glt_hidden_dim = value;
  else if (std::strcmp(key, "glt_max_steps") == 0) c.glt_max_steps = value;
  else if (std::strcmp(key, "glt_max_cliffs") == 0) c.glt_max_cliffs = value;
  else if (std::strcmp(key, "glt_n_heads") == 0) c.glt_n_heads = value;
  else if (std::strcmp(key, "glt_use_manifold_index") == 0) c.glt_use_manifold_index = value;
  else if (std::strcmp(key, "glt_manifold_max_support") == 0) c.glt_manifold_max_support = value;
  else if (std::strcmp(key, "refine_n_rounds") == 0) c.refine_n_rounds = value;
  else if (std::strcmp(key, "blend_prior_mode") == 0) c.blend_prior_mode = value;
  else if (std::strcmp(key, "cal_mode") == 0) c.cal_mode = value;
  else if (std::strcmp(key, "eval_metric_code") == 0) c.eval_metric_code = value;
  else if (std::strcmp(key, "target_transform_mode") == 0) c.target_transform_mode = value;
  else if (std::strcmp(key, "nn_arch_mode") == 0) c.nn_arch_mode = value;
  else return -2;
  return 0;
}

int tabweave_set_double_option(tabweave_handle handle, const char* key, double value) {
  if (!handle || !key || !std::isfinite(value)) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  auto& c = w->cfg;
  if (std::strcmp(key, "tree_lr") == 0) c.tree_lr = value;
  else if (std::strcmp(key, "lambda_level") == 0) c.lambda_level = value;
  else if (std::strcmp(key, "subsample") == 0) c.subsample = value;
  else if (std::strcmp(key, "colsample") == 0) c.colsample = value;
  else if (std::strcmp(key, "trunk_lr") == 0) c.trunk_lr = value;
  else if (std::strcmp(key, "weight_decay") == 0) c.weight_decay = value;
  else if (std::strcmp(key, "regime_alpha") == 0) c.regime_alpha = value;
  else if (std::strcmp(key, "lambda_l1") == 0) c.lambda_l1 = value;
  else if (std::strcmp(key, "min_split_t2") == 0) c.min_split_t2 = value;
  else if (std::strcmp(key, "colsample_bynode") == 0) c.colsample_bynode = value;
  else if (std::strcmp(key, "nystrom_bw_mult") == 0) c.nystrom_bw_mult = value;
  else if (std::strcmp(key, "nn_wd_mult") == 0) c.nn_wd_mult = value;
  else if (std::strcmp(key, "nn_dropout_mult") == 0) c.nn_dropout_mult = value;
  else if (std::strcmp(key, "smooth_nystrom_mult") == 0) c.smooth_nystrom_mult = value;
  else if (std::strcmp(key, "smooth_lambda_mult") == 0) c.smooth_lambda_mult = value;
  else if (std::strcmp(key, "slope_lr") == 0) c.slope_lr = value;
  else if (std::strcmp(key, "lambda_slope") == 0) c.lambda_slope = value;
  else if (std::strcmp(key, "min_child_hess") == 0) c.min_child_hess = value;
  else if (std::strcmp(key, "nn_label_smoothing") == 0) c.nn_label_smoothing = value;
  else if (std::strcmp(key, "nn_adam_beta2") == 0) c.nn_adam_beta2 = value;
  else if (std::strcmp(key, "glt_metric_lr") == 0) c.glt_metric_lr = value;
  else if (std::strcmp(key, "glt_weight_decay") == 0) c.glt_weight_decay = value;
  else if (std::strcmp(key, "glt_lambda_0") == 0) c.glt_lambda_0 = value;
  else if (std::strcmp(key, "glt_bw_mult") == 0) c.glt_bw_mult = value;
  else if (std::strcmp(key, "refine_lr_mult") == 0) c.refine_lr_mult = value;
  else if (std::strcmp(key, "blend_t_mult") == 0) c.blend_t_mult = value;
  else if (std::strcmp(key, "blend_pen_mult") == 0) c.blend_pen_mult = value;
  else if (std::strcmp(key, "blend_gate_max") == 0) c.blend_gate_max = value;
  else if (std::strcmp(key, "blend_w_max") == 0) c.blend_w_max = value;
  else if (std::strcmp(key, "nn_plr_sigma") == 0) c.nn_plr_sigma = value;
  else return -2;
  return 0;
}

int tabweave_set_metric(tabweave_handle handle, int use_ts_refinement) {
  if (!handle) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  w->cfg.use_ts_refinement = (use_ts_refinement != 0);
  return 0;
}

int tabweave_set_verbose(tabweave_handle handle, int verbose, tabweave_log_fn log_fn) {
  if (!handle) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  w->cfg.verbose = verbose;
  w->cfg.log_fn = log_fn;
  return 0;
}

int tabweave_set_threads(tabweave_handle handle, int n_threads) {
  if (!handle || n_threads <= 0) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  w->cfg.n_threads = n_threads;
  w->model.cfg.n_threads = n_threads;
  return 0;
}

void tabweave_destroy(tabweave_handle handle) {
  if (!handle) return;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  delete w;
}

int tabweave_fit(tabweave_handle handle, const double* X_train_col_major, const double* y_train,
                 int n_train, int d_cols) {
  return tabweave_fit_weighted(handle, X_train_col_major, y_train, nullptr, n_train, d_cols);
}

int tabweave_fit_weighted(tabweave_handle handle, const double* X_train_col_major, const double* y_train,
                          const double* sample_weight, int n_train, int d_cols) {
  return tabweave_fit_with_val(handle, X_train_col_major, y_train, sample_weight, n_train, d_cols, nullptr, nullptr, 0);
}

int tabweave_fit_with_val(tabweave_handle handle, const double* X_train_col_major, const double* y_train,
                          const double* sample_weight, int n_train, int d_cols,
                          const double* X_val_col_major, const double* y_val, int n_val) {
  if (!handle || !X_train_col_major || !y_train || n_train <= 0 || d_cols <= 0) return -1;
  if (n_val < 0 || (n_val > 0 && (!X_val_col_major || !y_val))) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  try {
    tabweave::TabWeaveModel tmp;
    tmp.fit(X_train_col_major, y_train, n_train, d_cols, w->cfg, sample_weight,
            (n_val > 0) ? X_val_col_major : nullptr, (n_val > 0) ? y_val : nullptr, n_val);
    w->model = std::move(tmp);
    w->is_fitted = true;
    return 0;
  } catch (const std::invalid_argument& e) {
    set_last_error(e.what());
    return -1;
  } catch (const std::exception& e) {
    set_last_error(e.what());
    return -2;
  } catch (...) {
    set_last_error("Unknown C++ exception");
    return -2;
  }
}

int tabweave_predict(tabweave_handle handle, const double* X_test_col_major,
                     int n_test, int d_cols, double* preds_out_col_major) {
  if (!handle || !X_test_col_major || !preds_out_col_major || n_test < 0 || d_cols <= 0) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  if (!w->is_fitted || d_cols != w->model.n_features) return -1;
  if (n_test == 0) return 0;
  try {
    Eigen::MatrixXd preds = w->model.predict(X_test_col_major, n_test, d_cols);
    std::memcpy(preds_out_col_major, preds.data(),
                static_cast<size_t>(preds.size()) * sizeof(double));
    return 0;
  } catch (const std::invalid_argument& e) {
    set_last_error(e.what());
    return -1;
  } catch (const std::exception& e) {
    set_last_error(e.what());
    return -2;
  } catch (...) {
    set_last_error("Unknown C++ exception");
    return -2;
  }
}

int tabweave_predict_uncertainty(tabweave_handle handle, const double* X_test_col_major,
                                 int n_test, int d_cols, double* preds_out_col_major,
                                 double* tree_std_out, double* nn_std_out) {
  if (!handle || !X_test_col_major || !preds_out_col_major || n_test < 0 || d_cols <= 0) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  if (!w->is_fitted || d_cols != w->model.n_features) return -1;
  if (n_test == 0) return 0;
  try {
    Eigen::MatrixXd preds;
    Eigen::VectorXd tstd, nstd;
    w->model.predict_with_uncertainty(X_test_col_major, n_test, d_cols, preds, tstd, nstd);
    std::memcpy(preds_out_col_major, preds.data(),
                static_cast<size_t>(preds.size()) * sizeof(double));
    if (tree_std_out && tstd.size() == n_test) {
      std::memcpy(tree_std_out, tstd.data(), static_cast<size_t>(n_test) * sizeof(double));
    }
    if (nn_std_out && nstd.size() == n_test) {
      std::memcpy(nn_std_out, nstd.data(), static_cast<size_t>(n_test) * sizeof(double));
    }
    return 0;
  } catch (const std::invalid_argument& e) {
    set_last_error(e.what());
    return -1;
  } catch (const std::exception& e) {
    set_last_error(e.what());
    return -2;
  } catch (...) {
    set_last_error("Unknown C++ exception");
    return -2;
  }
}

int tabweave_predict_se(tabweave_handle handle, const double* X_test_col_major,
                        int n_test, int d_cols, double* preds_out_col_major,
                        double* se_out) {
  if (!handle || !X_test_col_major || !preds_out_col_major || !se_out || n_test < 0 || d_cols <= 0) {
    return -1;
  }
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  if (!w->is_fitted || d_cols != w->model.n_features) return -1;
  if (n_test == 0) return 0;
  try {
    Eigen::MatrixXd preds;
    Eigen::VectorXd se;
    w->model.predict_with_se(X_test_col_major, n_test, d_cols, preds, se);
    std::memcpy(preds_out_col_major, preds.data(),
                static_cast<size_t>(preds.size()) * sizeof(double));
    if (se.size() == n_test) {
      std::memcpy(se_out, se.data(), static_cast<size_t>(n_test) * sizeof(double));
    }
    return 0;
  } catch (const std::invalid_argument& e) {
    set_last_error(e.what());
    return -1;
  } catch (const std::exception& e) {
    set_last_error(e.what());
    return -2;
  } catch (...) {
    set_last_error("Unknown C++ exception");
    return -2;
  }
}

int tabweave_out_dim(tabweave_handle handle) {
  if (!handle) return 0;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  return w->is_fitted ? w->model.out_dim : w->cfg.num_classes;
}

int tabweave_n_train(tabweave_handle handle) {
  if (!handle) return 0;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  return w->is_fitted ? static_cast<int>(w->model.train_oof_preds.rows()) : 0;
}

int tabweave_get_oof(tabweave_handle handle, double* oof_out_col_major, int n_train, int out_dim) {
  if (!handle || !oof_out_col_major || n_train <= 0 || out_dim <= 0) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  if (!w->is_fitted) return -1;
  if (w->model.train_oof_preds.rows() != n_train ||
      w->model.train_oof_preds.cols() != out_dim) {
    return -1;
  }
  std::memcpy(oof_out_col_major, w->model.train_oof_preds.data(),
              static_cast<size_t>(n_train) * static_cast<size_t>(out_dim) * sizeof(double));
  return 0;
}

int tabweave_blend_weights(tabweave_handle handle, double* weights_out_8) {
  if (!handle || !weights_out_8) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  if (!w->is_fitted) return -1;
  std::array<double, 8> bw = w->model.blend_weights();
  for (int i = 0; i < 8; ++i) weights_out_8[i] = bw[i];
  return 0;
}

int tabweave_blend_weights_ex(tabweave_handle handle, double* weights_out_11) {
  if (!handle || !weights_out_11) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  if (!w->is_fitted) return -1;
  std::array<double, 11> bw = w->model.blend_weights_ex();
  for (int i = 0; i < 11; ++i) weights_out_11[i] = bw[i];
  return 0;
}

const char* tabweave_last_error(void) {
  return g_last_error.c_str();
}

int tabweave_importances(tabweave_handle handle, double* imp_out, int d_cols) {
  if (!handle || !imp_out || d_cols <= 0) return -1;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  if (!w->is_fitted || d_cols != w->model.n_features) return -1;
  try {
    std::vector<double> imp = w->model.feature_importances();
    int n_copy = std::min(d_cols, static_cast<int>(imp.size()));
    for (int j = 0; j < n_copy; ++j) imp_out[j] = imp[j];
    for (int j = n_copy; j < d_cols; ++j) imp_out[j] = 0.0;
    return 0;
  } catch (...) {
    return -2;
  }
}

double tabweave_temp_scale(tabweave_handle handle) {
  if (!handle) return 1.0;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  return w->is_fitted ? w->model.temp_scale : 1.0;
}

int tabweave_serialize(tabweave_handle handle, uint8_t** out_buf, size_t* out_len) {
  if (!handle || !out_buf || !out_len) return -1;
  *out_buf = nullptr;
  *out_len = 0;
  auto* w = static_cast<TabWeaveWrapper*>(handle);
  if (!w->is_fitted || !w->model.is_fitted) return -1;
  try {
    std::vector<uint8_t> bytes = w->model.serialize();
    if (bytes.empty()) return -2;
    uint8_t* raw = static_cast<uint8_t*>(std::malloc(bytes.size()));
    if (!raw) return -2;
    std::memcpy(raw, bytes.data(), bytes.size());
    *out_buf = raw;
    *out_len = bytes.size();
    return 0;
  } catch (...) {
    return -2;
  }
}

void tabweave_free_buffer(uint8_t* buf) {
  std::free(buf);
}

tabweave_handle tabweave_deserialize(const uint8_t* buf, size_t len) {
  if (!buf || len < 16) return nullptr;
  try {
    auto* w = new TabWeaveWrapper();
    w->model = tabweave::TabWeaveModel::deserialize(buf, len);
    w->cfg = w->model.cfg;
    w->is_fitted = w->model.is_fitted;
    return static_cast<tabweave_handle>(w);
  } catch (...) {
    return nullptr;
  }
}

int tabweave_fit_predict(const double* X_train_col_major, const double* y_train,
                         int n_train, int d_cols,
                         const double* X_test_col_major, int n_test,
                         int task_type, int ablation_stage, int num_classes,
                         int n_threads, int seed, double* preds_out_col_major) {
  if (!X_test_col_major || !preds_out_col_major || n_test < 0) return -1;
  tabweave_handle h = tabweave_create(task_type, ablation_stage, num_classes, n_threads, seed);
  if (!h) return -1;
  int rc = tabweave_fit(h, X_train_col_major, y_train, n_train, d_cols);
  if (rc == 0) {
    rc = tabweave_predict(h, X_test_col_major, n_test, d_cols, preds_out_col_major);
  }
  tabweave_destroy(h);
  return rc;
}

glt_handle glt_create(int task_type, int num_classes, int n_threads, int seed) {
  if (!valid_task_code(task_type)) return nullptr;
  if (task_type == 2 && num_classes < 2) return nullptr;
  try {
    auto* w = new GLTWrapper();
    w->cfg.task = parse_task(task_type);
    w->cfg.num_classes = (w->cfg.task == tabweave::TaskType::Multiclass) ? num_classes : 1;
    w->cfg.n_threads = (n_threads > 0) ? n_threads : 4;
    w->cfg.seed = seed;
    w->cfg.use_ts_refinement = (w->cfg.task != tabweave::TaskType::Regression);
    w->is_fitted = false;
    return static_cast<glt_handle>(w);
  } catch (...) {
    return nullptr;
  }
}

int glt_set_params(glt_handle handle,
                   int n_landmarks, int top_k, int tangent_dim,
                   int emb_dim, int hidden_dim, int max_steps,
                   double metric_lr, double weight_decay,
                   double lambda_0, double bw_mult,
                   int max_cliffs, int n_heads) {
  if (!handle || !std::isfinite(metric_lr) || !std::isfinite(weight_decay) ||
      !std::isfinite(lambda_0) || !std::isfinite(bw_mult)) {
    return -1;
  }
  auto* w = static_cast<GLTWrapper*>(handle);
  w->cfg.n_landmarks = n_landmarks;
  w->cfg.top_k = top_k;
  w->cfg.tangent_dim = tangent_dim;
  w->cfg.emb_dim = emb_dim;
  w->cfg.hidden_dim = hidden_dim;
  w->cfg.max_steps = max_steps;
  w->cfg.metric_lr = metric_lr;
  w->cfg.weight_decay = weight_decay;
  w->cfg.lambda_0 = lambda_0;
  w->cfg.bw_mult = bw_mult;
  w->cfg.max_cliffs = max_cliffs;
  w->cfg.n_heads = n_heads;
  return 0;
}

int glt_set_categorical_cols(glt_handle handle, const int* cat_cols, int n_cat_cols) {
  if (!handle || n_cat_cols < 0 || (n_cat_cols > 0 && !cat_cols)) return -1;
  auto* w = static_cast<GLTWrapper*>(handle);
  try {
    w->cfg.cat_cols.clear();
    w->cfg.cat_cols.reserve(static_cast<size_t>(n_cat_cols));
    for (int i = 0; i < n_cat_cols; ++i) {
      if (cat_cols[i] >= 0) w->cfg.cat_cols.push_back(cat_cols[i]);
    }
    return 0;
  } catch (...) {
    return -2;
  }
}

int glt_set_runtime_options(glt_handle handle, int preset, int k_folds,
                            double time_limit_sec, int surrogate_mode) {
  if (!handle || !std::isfinite(time_limit_sec)) return -1;
  auto* w = static_cast<GLTWrapper*>(handle);
  if (preset >= 0) w->cfg.preset = std::clamp(preset, 0, 2);
  if (k_folds > 0) w->cfg.k_folds = std::clamp(k_folds, 2, 10);
  else if (k_folds == 0) w->cfg.k_folds = -1;
  if (time_limit_sec >= 0.0) w->cfg.time_limit_sec = time_limit_sec;
  if (surrogate_mode >= 0) w->cfg.surrogate_mode = (surrogate_mode != 0);
  return 0;
}

int glt_set_active_folds(glt_handle handle, int active_folds) {
  if (!handle) return -1;
  GLTWrapper* w = static_cast<GLTWrapper*>(handle);
  w->cfg.active_folds = (active_folds > 0) ? active_folds : -1;
  return 0;
}

int glt_set_int_option(glt_handle handle, const char* key, int value) {
  if (!handle || !key) return -1;
  auto* w = static_cast<GLTWrapper*>(handle);
  auto& c = w->cfg;
  if (std::strcmp(key, "n_landmarks") == 0) c.n_landmarks = value;
  else if (std::strcmp(key, "r_eval") == 0) c.r_eval = value;
  else if (std::strcmp(key, "top_k") == 0) c.top_k = value;
  else if (std::strcmp(key, "tangent_dim") == 0) c.tangent_dim = value;
  else if (std::strcmp(key, "emb_dim") == 0) c.emb_dim = value;
  else if (std::strcmp(key, "hidden_dim") == 0) c.hidden_dim = value;
  else if (std::strcmp(key, "max_steps") == 0) c.max_steps = value;
  else if (std::strcmp(key, "max_cliffs") == 0) c.max_cliffs = value;
  else if (std::strcmp(key, "n_heads") == 0) c.n_heads = value;
  else if (std::strcmp(key, "use_manifold_index") == 0) {
    if (value >= 0) c.use_manifold_index = (value != 0);
  }
  else if (std::strcmp(key, "manifold_max_support") == 0) c.manifold_max_support = (value > 0) ? value : 16384;
  else return -2;
  return 0;
}

int glt_set_double_option(glt_handle handle, const char* key, double value) {
  if (!handle || !key || !std::isfinite(value)) return -1;
  auto* w = static_cast<GLTWrapper*>(handle);
  auto& c = w->cfg;
  if (std::strcmp(key, "metric_lr") == 0) c.metric_lr = value;
  else if (std::strcmp(key, "weight_decay") == 0) c.weight_decay = value;
  else if (std::strcmp(key, "lambda_0") == 0) c.lambda_0 = value;
  else if (std::strcmp(key, "bw_mult") == 0) c.bw_mult = value;
  else return -2;
  return 0;
}

int glt_set_metric(glt_handle handle, int use_ts_refinement) {
  if (!handle) return -1;
  static_cast<GLTWrapper*>(handle)->cfg.use_ts_refinement = (use_ts_refinement != 0);
  return 0;
}

int glt_set_verbose(glt_handle handle, int verbose, glt_log_fn log_fn) {
  if (!handle) return -1;
  auto* w = static_cast<GLTWrapper*>(handle);
  w->cfg.verbose = verbose;
  w->cfg.log_fn = log_fn;
  return 0;
}

int glt_set_threads(glt_handle handle, int n_threads) {
  if (!handle || n_threads <= 0) return -1;
  auto* w = static_cast<GLTWrapper*>(handle);
  w->cfg.n_threads = n_threads;
  w->model.cfg.n_threads = n_threads;
  return 0;
}

void glt_destroy(glt_handle handle) {
  if (!handle) return;
  delete static_cast<GLTWrapper*>(handle);
}

int glt_fit(glt_handle handle, const double* X_train_col_major, const double* y_train,
            int n_train, int d_cols) {
  return glt_fit_weighted(handle, X_train_col_major, y_train, nullptr, n_train, d_cols);
}

int glt_fit_weighted(glt_handle handle, const double* X_train_col_major, const double* y_train,
                     const double* sample_weight, int n_train, int d_cols) {
  return glt_fit_with_val(handle, X_train_col_major, y_train, sample_weight, n_train, d_cols, nullptr, nullptr, 0);
}

int glt_fit_with_val(glt_handle handle, const double* X_train_col_major, const double* y_train,
                     const double* sample_weight, int n_train, int d_cols,
                     const double* X_val_col_major, const double* y_val, int n_val) {
  if (!handle || !X_train_col_major || !y_train || n_train <= 0 || d_cols <= 0) return -1;
  if (n_val < 0 || (n_val > 0 && (!X_val_col_major || !y_val))) return -1;
  auto* w = static_cast<GLTWrapper*>(handle);
  try {
    tabweave::GeodesicTransport tmp;
    tmp.fit(X_train_col_major, y_train, n_train, d_cols, w->cfg, sample_weight,
            (n_val > 0) ? X_val_col_major : nullptr, (n_val > 0) ? y_val : nullptr, n_val);
    w->model = std::move(tmp);
    w->is_fitted = true;
    return 0;
  } catch (const std::invalid_argument&) {
    return -1;
  } catch (...) {
    return -2;
  }
}

int glt_predict(glt_handle handle, const double* X_test_col_major,
                int n_test, int d_cols, double* preds_out_col_major) {
  if (!handle || !X_test_col_major || !preds_out_col_major || n_test < 0 || d_cols <= 0) return -1;
  auto* w = static_cast<GLTWrapper*>(handle);
  if (!w->is_fitted || d_cols != w->model.n_features) return -1;
  if (n_test == 0) return 0;
  try {
    Eigen::MatrixXd preds = w->model.predict(X_test_col_major, n_test, d_cols);
    std::memcpy(preds_out_col_major, preds.data(),
                static_cast<size_t>(preds.size()) * sizeof(double));
    return 0;
  } catch (const std::invalid_argument&) {
    return -1;
  } catch (...) {
    return -2;
  }
}

int glt_predict_se(glt_handle handle, const double* X_test_col_major,
                   int n_test, int d_cols, double* preds_out_col_major,
                   double* se_out, double* neff_out) {
  if (!handle || !X_test_col_major || !preds_out_col_major || n_test < 0 || d_cols <= 0) return -1;
  auto* w = static_cast<GLTWrapper*>(handle);
  if (!w->is_fitted || d_cols != w->model.n_features) return -1;
  if (n_test == 0) return 0;
  try {
    Eigen::MatrixXd preds;
    Eigen::VectorXd se, neff;
    w->model.predict_with_se(X_test_col_major, n_test, d_cols, preds, se, neff_out ? &neff : nullptr);
    std::memcpy(preds_out_col_major, preds.data(),
                static_cast<size_t>(preds.size()) * sizeof(double));
    if (se_out && se.size() == n_test) {
      std::memcpy(se_out, se.data(), static_cast<size_t>(n_test) * sizeof(double));
    }
    if (neff_out && neff.size() == n_test) {
      std::memcpy(neff_out, neff.data(), static_cast<size_t>(n_test) * sizeof(double));
    }
    return 0;
  } catch (const std::invalid_argument&) {
    return -1;
  } catch (...) {
    return -2;
  }
}

int glt_out_dim(glt_handle handle) {
  if (!handle) return 0;
  auto* w = static_cast<GLTWrapper*>(handle);
  return w->is_fitted ? w->model.out_dim : w->cfg.num_classes;
}

int glt_n_train(glt_handle handle) {
  if (!handle) return 0;
  auto* w = static_cast<GLTWrapper*>(handle);
  return w->is_fitted ? static_cast<int>(w->model.train_oof_preds.rows()) : 0;
}

int glt_get_oof(glt_handle handle, double* oof_out_col_major, int n_train, int out_dim) {
  if (!handle || !oof_out_col_major || n_train <= 0 || out_dim <= 0) return -1;
  auto* w = static_cast<GLTWrapper*>(handle);
  if (!w->is_fitted) return -1;
  if (w->model.train_oof_preds.rows() != n_train ||
      w->model.train_oof_preds.cols() != out_dim) {
    return -1;
  }
  std::memcpy(oof_out_col_major, w->model.train_oof_preds.data(),
              static_cast<size_t>(n_train) * static_cast<size_t>(out_dim) * sizeof(double));
  return 0;
}

int glt_get_oof_neff(glt_handle handle, double* neff_out, int n_train) {
  if (!handle || !neff_out || n_train <= 0) return -1;
  auto* w = static_cast<GLTWrapper*>(handle);
  if (!w->is_fitted || w->model.train_oof_neff.size() != n_train) return -1;
  std::memcpy(neff_out, w->model.train_oof_neff.data(),
              static_cast<size_t>(n_train) * sizeof(double));
  return 0;
}

int glt_importances(glt_handle handle, double* imp_out, int d_cols) {
  if (!handle || !imp_out || d_cols <= 0) return -1;
  auto* w = static_cast<GLTWrapper*>(handle);
  if (!w->is_fitted || d_cols != w->model.n_features) return -1;
  try {
    const std::vector<double>& imp = w->model.feature_importances();
    int n_copy = std::min(d_cols, static_cast<int>(imp.size()));
    for (int j = 0; j < n_copy; ++j) imp_out[j] = imp[j];
    for (int j = n_copy; j < d_cols; ++j) imp_out[j] = 0.0;
    return 0;
  } catch (...) {
    return -2;
  }
}

double glt_temp_scale(glt_handle handle) {
  if (!handle) return 1.0;
  auto* w = static_cast<GLTWrapper*>(handle);
  return w->is_fitted ? w->model.temp_scale : 1.0;
}

int glt_serialize(glt_handle handle, uint8_t** out_buf, size_t* out_len) {
  if (!handle || !out_buf || !out_len) return -1;
  *out_buf = nullptr;
  *out_len = 0;
  auto* w = static_cast<GLTWrapper*>(handle);
  if (!w->is_fitted || !w->model.is_fitted) return -1;
  try {
    std::vector<uint8_t> bytes = w->model.serialize();
    if (bytes.empty()) return -2;
    uint8_t* raw = static_cast<uint8_t*>(std::malloc(bytes.size()));
    if (!raw) return -2;
    std::memcpy(raw, bytes.data(), bytes.size());
    *out_buf = raw;
    *out_len = bytes.size();
    return 0;
  } catch (...) {
    return -2;
  }
}

glt_handle glt_deserialize(const uint8_t* buf, size_t len) {
  if (!buf || len < 16) return nullptr;
  try {
    auto* w = new GLTWrapper();
    w->model = tabweave::GeodesicTransport::deserialize(buf, len);
    w->cfg = w->model.cfg;
    w->is_fitted = w->model.is_fitted;
    return static_cast<glt_handle>(w);
  } catch (...) {
    return nullptr;
  }
}

int glt_fit_predict(const double* X_train_col_major, const double* y_train,
                    int n_train, int d_cols,
                    const double* X_test_col_major, int n_test,
                    int task_type, int num_classes,
                    int n_threads, int seed, double* preds_out_col_major) {
  if (!X_test_col_major || !preds_out_col_major || n_test < 0) return -1;
  glt_handle h = glt_create(task_type, num_classes, n_threads, seed);
  if (!h) return -1;
  int rc = glt_fit(h, X_train_col_major, y_train, n_train, d_cols);
  if (rc == 0) {
    rc = glt_predict(h, X_test_col_major, n_test, d_cols, preds_out_col_major);
  }
  glt_destroy(h);
  return rc;
}

} // extern "C"

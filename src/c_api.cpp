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
    w->cfg.n_threads = n_threads;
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
  } catch (const std::invalid_argument&) {
    return -1;
  } catch (...) {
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
  } catch (const std::invalid_argument&) {
    return -1;
  } catch (...) {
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
  } catch (const std::invalid_argument&) {
    return -1;
  } catch (...) {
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
  } catch (const std::invalid_argument&) {
    return -1;
  } catch (...) {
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
    w->cfg.n_threads = n_threads;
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

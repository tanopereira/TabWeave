#include <R.h>
#include <Rinternals.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "tabweave/c_api.h"

namespace {

SEXP make_preds_sexp_raw(tabweave_handle h, SEXP s_x, int d_cols, int out_dim, int n_prot_extra) {
  int n_rows = nrows(s_x);
  SEXP s_preds = PROTECT((out_dim == 1) ? allocVector(REALSXP, n_rows) : allocMatrix(REALSXP, n_rows, out_dim));
  int rc = tabweave_predict(h, REAL(s_x), n_rows, d_cols, REAL(s_preds));
  if (rc != 0) {
    UNPROTECT(1 + n_prot_extra);
    error("tabweave_predict failed with error code %d.", rc);
  }
  return s_preds;
}

SEXP make_preds_sexp(tabweave_handle h, SEXP s_x, int d_cols, int out_dim, int n_prot_extra) {
  return make_preds_sexp_raw(h, s_x, d_cols, out_dim, n_prot_extra);
}

void r_glt_finalizer(SEXP s_ptr) {
  if (TYPEOF(s_ptr) != EXTPTRSXP) return;
  if (R_ExternalPtrTag(s_ptr) != install("glt_handle")) return;
  glt_handle h = R_ExternalPtrAddr(s_ptr);
  if (h) {
    glt_destroy(h);
    R_ClearExternalPtr(s_ptr);
  }
}

void r_tabweave_finalizer(SEXP s_ptr) {
  if (TYPEOF(s_ptr) != EXTPTRSXP) return;
  if (R_ExternalPtrTag(s_ptr) != install("tabweave_handle")) return;
  tabweave_handle h = R_ExternalPtrAddr(s_ptr);
  if (h) {
    tabweave_destroy(h);
    R_ClearExternalPtr(s_ptr);
  }
}

void r_tabweave_log_cb(const char* msg) {
  if (msg) {
    Rprintf("%s", msg);
    R_FlushConsole();
  }
}

bool apply_extra_options(SEXP s_extra_opts, bool is_glt, void* h, char* err_buf, size_t err_cap) {
  if (s_extra_opts == R_NilValue) return true;
  if (TYPEOF(s_extra_opts) != VECSXP) {
    std::snprintf(err_buf, err_cap, "extra_opts must be a named list.");
    return false;
  }
  int n = LENGTH(s_extra_opts);
  if (n == 0) return true;
  SEXP s_names = getAttrib(s_extra_opts, R_NamesSymbol);
  if (s_names == R_NilValue || LENGTH(s_names) != n) {
    std::snprintf(err_buf, err_cap, "extra_opts must be a named list with non-empty names.");
    return false;
  }
  for (int i = 0; i < n; ++i) {
    SEXP s_key = STRING_ELT(s_names, i);
    const char* key = (s_key == NA_STRING) ? "" : CHAR(s_key);
    if (!key || !*key) {
      std::snprintf(err_buf, err_cap, "extra_opts entry %d has an empty name.", i + 1);
      return false;
    }
    SEXP val = VECTOR_ELT(s_extra_opts, i);
    if (val == R_NilValue || LENGTH(val) == 0) continue;
    if (LENGTH(val) != 1) {
      std::snprintf(err_buf, err_cap, "extra_opts$%s must be a scalar.", key);
      return false;
    }
    int tp = TYPEOF(val);
    if (tp == INTSXP || tp == LGLSXP) {
      int iv = (tp == INTSXP) ? INTEGER(val)[0] : LOGICAL(val)[0];
      if (iv == NA_INTEGER || iv == NA_LOGICAL) continue;
      int rc = is_glt ? glt_set_int_option(static_cast<glt_handle>(h), key, iv)
                      : tabweave_set_int_option(static_cast<tabweave_handle>(h), key, iv);
      if (rc == -2) {
        rc = is_glt ? glt_set_double_option(static_cast<glt_handle>(h), key, static_cast<double>(iv))
                    : tabweave_set_double_option(static_cast<tabweave_handle>(h), key, static_cast<double>(iv));
      }
      if (rc != 0) {
        std::snprintf(err_buf, err_cap, "Invalid option extra_opts$%s (code %d).", key, rc);
        return false;
      }
    } else if (tp == REALSXP) {
      double dv = REAL(val)[0];
      if (ISNA(dv) || !std::isfinite(dv)) {
        std::snprintf(err_buf, err_cap, "extra_opts$%s must be finite.", key);
        return false;
      }
      int rc = is_glt ? glt_set_double_option(static_cast<glt_handle>(h), key, dv)
                      : tabweave_set_double_option(static_cast<tabweave_handle>(h), key, dv);
      if (rc == -2) {
        if (dv < -2e9 || dv > 2e9) {
          std::snprintf(err_buf, err_cap, "extra_opts$%s integer value out of range.", key);
          return false;
        }
        int iv = static_cast<int>(std::llround(dv));
        rc = is_glt ? glt_set_int_option(static_cast<glt_handle>(h), key, iv)
                    : tabweave_set_int_option(static_cast<tabweave_handle>(h), key, iv);
      }
      if (rc != 0) {
        std::snprintf(err_buf, err_cap, "Invalid option extra_opts$%s (code %d).", key, rc);
        return false;
      }
    } else {
      std::snprintf(err_buf, err_cap, "extra_opts$%s must be numeric, integer, or logical.", key);
      return false;
    }
  }
  return true;
}

} // namespace

extern "C" {

SEXP r_tabweave_fit_predict(SEXP s_x_train, SEXP s_y_train, SEXP s_x_test,
                            SEXP s_task, SEXP s_stage, SEXP s_num_classes,
                            SEXP s_n_threads, SEXP s_seed, SEXP s_use_ts,
                            SEXP s_verbose, SEXP s_cat_cols) {
  if (!isMatrix(s_x_train) || TYPEOF(s_x_train) != REALSXP) {
    error("X_train must be a numeric double matrix.");
  }
  if (!isMatrix(s_x_test) || TYPEOF(s_x_test) != REALSXP) {
    error("X_test must be a numeric double matrix.");
  }
  SEXP s_y = PROTECT(coerceVector(s_y_train, REALSXP));

  int n_train = nrows(s_x_train);
  int d_cols = ncols(s_x_train);
  int n_test = nrows(s_x_test);
  int d_test = ncols(s_x_test);
  if (d_test != d_cols) {
    UNPROTECT(1);
    error("X_test column count (%d) does not match X_train (%d).", d_test, d_cols);
  }
  if (LENGTH(s_y) != n_train) {
    UNPROTECT(1);
    error("y_train length (%d) does not match nrow(X_train) (%d).", LENGTH(s_y), n_train);
  }

  int task_type = asInteger(s_task);
  int stage = asInteger(s_stage);
  int num_classes = asInteger(s_num_classes);
  int n_threads = asInteger(s_n_threads);
  int seed = asInteger(s_seed);
  int use_ts = (s_use_ts != R_NilValue) ? asInteger(s_use_ts) : 1;
  int verbose_val = (s_verbose != R_NilValue) ? asInteger(s_verbose) : 0;

  int out_dim = (task_type == 2) ? (num_classes > 1 ? num_classes : 2) : 1;

  SEXP s_out = PROTECT((out_dim == 1) ? allocVector(REALSXP, n_test) : allocMatrix(REALSXP, n_test, out_dim));

  tabweave_handle h = tabweave_create(task_type, stage, num_classes, n_threads, seed);
  if (!h) {
    UNPROTECT(2);
    error("tabweave_create failed.");
  }
  if (s_cat_cols != R_NilValue) {
    SEXP s_cc = PROTECT(coerceVector(s_cat_cols, INTSXP));
    if (LENGTH(s_cc) > 0) {
      tabweave_set_categorical_cols(h, INTEGER(s_cc), LENGTH(s_cc));
    }
    UNPROTECT(1);
  }
  tabweave_set_metric(h, use_ts);
  tabweave_set_verbose(h, verbose_val, (verbose_val > 0) ? r_tabweave_log_cb : nullptr);
  int rc = tabweave_fit(h, REAL(s_x_train), REAL(s_y), n_train, d_cols);
  if (rc == 0) {
    rc = tabweave_predict(h, REAL(s_x_test), n_test, d_cols, REAL(s_out));
  }
  tabweave_destroy(h);

  UNPROTECT(2);
  if (rc != 0) {
    error("tabweave_fit_predict failed with error code %d.", rc);
  }
  return s_out;
}

SEXP r_tabweave_train(SEXP s_x_train, SEXP s_y_train, SEXP s_x_val,
                      SEXP s_task, SEXP s_stage, SEXP s_num_classes,
                      SEXP s_n_threads, SEXP s_seed, SEXP s_params,
                      SEXP s_verbose, SEXP s_use_ts, SEXP s_weights,
                      SEXP s_cat_cols, SEXP s_y_val, SEXP s_extra_opts) {
  if (!isMatrix(s_x_train) || TYPEOF(s_x_train) != REALSXP) {
    error("X_train must be a numeric double matrix.");
  }
  SEXP s_y = PROTECT(coerceVector(s_y_train, REALSXP));
  SEXP s_w = PROTECT((s_weights != R_NilValue) ? coerceVector(s_weights, REALSXP) : R_NilValue);

  int n_train = nrows(s_x_train);
  int d_cols = ncols(s_x_train);
  if (LENGTH(s_y) != n_train) {
    UNPROTECT(2);
    error("y_train length (%d) does not match nrow(X_train) (%d).", LENGTH(s_y), n_train);
  }
  if (s_w != R_NilValue && LENGTH(s_w) != n_train) {
    UNPROTECT(2);
    error("weights length (%d) does not match nrow(X_train) (%d).", LENGTH(s_w), n_train);
  }
  if (s_x_val != R_NilValue) {
    if (!isMatrix(s_x_val) || TYPEOF(s_x_val) != REALSXP) {
      UNPROTECT(2);
      error("X_val must be a numeric double matrix when provided.");
    }
    if (ncols(s_x_val) != d_cols) {
      UNPROTECT(2);
      error("X_val column count (%d) does not match X_train (%d).", ncols(s_x_val), d_cols);
    }
  }

  int p_max_depth = -1, p_max_leaves = -1, p_n_rounds = -1, p_hidden_dim = -1;
  double p_tree_lr = -1.0, p_lambda_level = -1.0, p_subsample = -1.0,
         p_colsample = -1.0, p_trunk_lr = -1.0, p_weight_decay = -1.0;
  int p_min_child_cnt = -1, p_enable_regime_gain = -1;
  double p_regime_alpha = -1.0;
  double p_lambda_l1 = -1.0, p_min_split_t2 = -1.0, p_colsample_bynode = -1.0, p_nystrom_bw_mult = -1.0;
  int p_direct_hidden_dim = -1, p_k_pathways = -1, p_obv_depth = -1, p_obv_rounds = -1;
  double p_nn_wd_mult = -1.0, p_nn_dropout_mult = -1.0;
  int p_preset = -1, p_k_folds = -1, p_surrogate_mode = -1, p_active_folds = -1;
  double p_time_limit_sec = -1.0;
  if (s_params != R_NilValue) {
    SEXP s_p = PROTECT(coerceVector(s_params, REALSXP));
    if (LENGTH(s_p) >= 10) {
      const double* pv = REAL(s_p);
      auto safe_int_param = [](double v) -> int {
        if (!std::isfinite(v) || v < -1.0 || v > 1e7) return -1;
        return static_cast<int>(v);
      };
      p_max_depth = safe_int_param(pv[0]);
      p_max_leaves = safe_int_param(pv[1]);
      p_n_rounds = safe_int_param(pv[2]);
      p_tree_lr = pv[3];
      p_lambda_level = pv[4];
      p_subsample = pv[5];
      p_colsample = pv[6];
      p_hidden_dim = safe_int_param(pv[7]);
      p_trunk_lr = pv[8];
      p_weight_decay = pv[9];
      if (LENGTH(s_p) >= 13) {
        p_min_child_cnt = safe_int_param(pv[10]);
        p_enable_regime_gain = safe_int_param(pv[11]);
        p_regime_alpha = std::isfinite(pv[12]) ? pv[12] : -1.0;
      }
      if (LENGTH(s_p) >= 23) {
        p_lambda_l1 = std::isfinite(pv[13]) ? pv[13] : -1.0;
        p_min_split_t2 = std::isfinite(pv[14]) ? pv[14] : -1.0;
        p_colsample_bynode = std::isfinite(pv[15]) ? pv[15] : -1.0;
        p_nystrom_bw_mult = std::isfinite(pv[16]) ? pv[16] : -1.0;
        p_direct_hidden_dim = safe_int_param(pv[17]);
        p_k_pathways = safe_int_param(pv[18]);
        p_nn_wd_mult = std::isfinite(pv[19]) ? pv[19] : -1.0;
        p_nn_dropout_mult = std::isfinite(pv[20]) ? pv[20] : -1.0;
        p_obv_depth = safe_int_param(pv[21]);
        p_obv_rounds = safe_int_param(pv[22]);
      }
      if (LENGTH(s_p) >= 27) {
        p_preset = safe_int_param(pv[23]);
        p_k_folds = safe_int_param(pv[24]);
        p_time_limit_sec = std::isfinite(pv[25]) ? pv[25] : -1.0;
        p_surrogate_mode = safe_int_param(pv[26]);
      }
      if (LENGTH(s_p) >= 28) {
        p_active_folds = safe_int_param(pv[27]);
      }
    }
    UNPROTECT(1);
  }

  int task_type = asInteger(s_task);
  int stage = asInteger(s_stage);
  int num_classes = asInteger(s_num_classes);
  int n_threads = asInteger(s_n_threads);
  int seed = asInteger(s_seed);
  int verbose_val = asInteger(s_verbose);
  int use_ts = (s_use_ts != R_NilValue) ? asInteger(s_use_ts) : 1;

  tabweave_handle h = tabweave_create(task_type, stage, num_classes, n_threads, seed);
  if (!h) {
    UNPROTECT(2);
    error("tabweave_create failed.");
  }

  SEXP s_ptr = PROTECT(R_MakeExternalPtr(h, install("tabweave_handle"), R_NilValue));
  R_RegisterCFinalizerEx(s_ptr, r_tabweave_finalizer, TRUE);

  if (s_params != R_NilValue) {
    tabweave_set_params(h, p_max_depth, p_max_leaves, p_n_rounds, p_tree_lr, p_lambda_level,
                        p_subsample, p_colsample, p_hidden_dim, p_trunk_lr, p_weight_decay);
    tabweave_set_tree_options(h, p_min_child_cnt, p_enable_regime_gain, p_regime_alpha);
    tabweave_set_hpo_options(h, p_lambda_l1, p_min_split_t2, p_colsample_bynode, p_nystrom_bw_mult,
                             p_direct_hidden_dim, p_k_pathways, p_nn_wd_mult, p_nn_dropout_mult,
                             p_obv_depth, p_obv_rounds);
    tabweave_set_runtime_options(h, p_preset, p_k_folds, p_time_limit_sec, p_surrogate_mode);
    tabweave_set_active_folds(h, p_active_folds);
  }
  if (s_cat_cols != R_NilValue) {
    SEXP s_cc = PROTECT(coerceVector(s_cat_cols, INTSXP));
    if (LENGTH(s_cc) > 0) {
      tabweave_set_categorical_cols(h, INTEGER(s_cc), LENGTH(s_cc));
    }
    UNPROTECT(1);
  }
  tabweave_set_metric(h, use_ts);
  tabweave_set_verbose(h, verbose_val, (verbose_val > 0) ? r_tabweave_log_cb : nullptr);
  {
    char err_buf[256] = {};
    if (!apply_extra_options(s_extra_opts, false, h, err_buf, sizeof(err_buf))) {
      UNPROTECT(3);
      error("%s", err_buf);
    }
  }

  const double* w_ptr = (s_w != R_NilValue) ? REAL(s_w) : nullptr;
  int rc_fit = 0;
  if (s_x_val != R_NilValue && s_y_val != R_NilValue) {
    SEXP s_yv = PROTECT(coerceVector(s_y_val, REALSXP));
    int n_val = nrows(s_x_val);
    if (LENGTH(s_yv) == n_val && n_val >= 16) {
      rc_fit = tabweave_fit_with_val(h, REAL(s_x_train), REAL(s_y), w_ptr, n_train, d_cols,
                                     REAL(s_x_val), REAL(s_yv), n_val);
    } else {
      rc_fit = tabweave_fit_weighted(h, REAL(s_x_train), REAL(s_y), w_ptr, n_train, d_cols);
    }
    UNPROTECT(1);
  } else {
    rc_fit = tabweave_fit_weighted(h, REAL(s_x_train), REAL(s_y), w_ptr, n_train, d_cols);
  }
  if (rc_fit != 0) {
    UNPROTECT(3);
    error("tabweave_fit_weighted failed with error code %d.", rc_fit);
  }

  int out_dim = tabweave_out_dim(h);
  if (out_dim <= 0) out_dim = (task_type == 2) ? (num_classes > 1 ? num_classes : 2) : 1;
  double temp_scale = tabweave_temp_scale(h);

  SEXP s_imp = PROTECT(allocVector(REALSXP, d_cols));
  int rc_imp = tabweave_importances(h, REAL(s_imp), d_cols);
  if (rc_imp != 0) {
    UNPROTECT(4);
    error("tabweave_importances failed with error code %d.", rc_imp);
  }

  SEXP s_oof;
  int n_oof = tabweave_n_train(h);
  if (n_oof == n_train) {
    s_oof = PROTECT((out_dim == 1) ? allocVector(REALSXP, n_train) : allocMatrix(REALSXP, n_train, out_dim));
    int rc_oof = tabweave_get_oof(h, REAL(s_oof), n_train, out_dim);
    if (rc_oof != 0) {
      UNPROTECT(5);
      error("tabweave_get_oof failed with error code %d.", rc_oof);
    }
  } else {
    s_oof = PROTECT(R_NilValue);
  }

  SEXP s_bw = PROTECT(allocVector(REALSXP, 11));
  int rc_bw = tabweave_blend_weights_ex(h, REAL(s_bw));
  if (rc_bw != 0) {
    UNPROTECT(6);
    error("tabweave_blend_weights_ex failed with error code %d.", rc_bw);
  }
  {
    SEXP s_bw_names = PROTECT(allocVector(STRSXP, 11));
    static const char* kBwNames[11] = {
      "SmoothBase", "SlopeTrees", "ResidualMLP", "DirectTabM",
      "ObliviousTable", "RefineTrees", "GLT", "GLTRes",
      "UncertaintyGate", "NeffGate", "Bias"
    };
    for (int i = 0; i < 11; ++i) {
      SET_STRING_ELT(s_bw_names, i, mkChar(kBwNames[i]));
    }
    setAttrib(s_bw, R_NamesSymbol, s_bw_names);
    UNPROTECT(1);
  }

  SEXP s_preds;
  if (s_x_val != R_NilValue) {
    s_preds = make_preds_sexp(h, s_x_val, d_cols, out_dim, 6);
  } else {
    s_preds = PROTECT(R_NilValue);
  }

  SEXP s_res = PROTECT(allocVector(VECSXP, 9));
  SEXP s_names = PROTECT(allocVector(STRSXP, 9));
  SET_STRING_ELT(s_names, 0, mkChar("handle"));
  SET_STRING_ELT(s_names, 1, mkChar("predictions"));
  SET_STRING_ELT(s_names, 2, mkChar("importances"));
  SET_STRING_ELT(s_names, 3, mkChar("d_cols"));
  SET_STRING_ELT(s_names, 4, mkChar("out_dim"));
  SET_STRING_ELT(s_names, 5, mkChar("task_type"));
  SET_STRING_ELT(s_names, 6, mkChar("temp_scale"));
  SET_STRING_ELT(s_names, 7, mkChar("oof_predictions"));
  SET_STRING_ELT(s_names, 8, mkChar("blend_weights"));
  setAttrib(s_res, R_NamesSymbol, s_names);

  SET_VECTOR_ELT(s_res, 0, s_ptr);
  SET_VECTOR_ELT(s_res, 1, s_preds);
  SET_VECTOR_ELT(s_res, 2, s_imp);
  SET_VECTOR_ELT(s_res, 3, ScalarInteger(d_cols));
  SET_VECTOR_ELT(s_res, 4, ScalarInteger(out_dim));
  SET_VECTOR_ELT(s_res, 5, ScalarInteger(task_type));
  SET_VECTOR_ELT(s_res, 6, ScalarReal(temp_scale));
  SET_VECTOR_ELT(s_res, 7, s_oof);
  SET_VECTOR_ELT(s_res, 8, s_bw);

  UNPROTECT(9);
  return s_res;
}

SEXP r_tabweave_predict(SEXP s_handle, SEXP s_x_test, SEXP s_d_cols, SEXP s_out_dim, SEXP s_n_threads) {
  (void)s_out_dim;
  if (TYPEOF(s_handle) != EXTPTRSXP || R_ExternalPtrTag(s_handle) != install("tabweave_handle")) {
    error("Invalid TabWeave handle (expected tabweave_handle external pointer).");
  }
  tabweave_handle h = R_ExternalPtrAddr(s_handle);
  if (!h) {
    error("TabWeave model handle has already been freed or is NULL.");
  }
  if (!isMatrix(s_x_test) || TYPEOF(s_x_test) != REALSXP) {
    error("X_test must be a numeric double matrix.");
  }

  int d_cols = asInteger(s_d_cols);
  int out_dim = tabweave_out_dim(h);
  if (out_dim <= 0) {
    error("TabWeave model handle is not fitted or has invalid output dimension.");
  }
  int n_threads = (s_n_threads != R_NilValue) ? asInteger(s_n_threads) : 0;
  if (ncols(s_x_test) != d_cols) {
    error("X_test column count (%d) does not match model (%d).", ncols(s_x_test), d_cols);
  }
  if (n_threads > 0) {
    tabweave_set_threads(h, n_threads);
  }

  SEXP s_preds = make_preds_sexp(h, s_x_test, d_cols, out_dim, 0);
  UNPROTECT(1);
  return s_preds;
}

SEXP r_tabweave_predict_uncertainty(SEXP s_handle, SEXP s_x_test, SEXP s_d_cols,
                                    SEXP s_out_dim, SEXP s_n_threads) {
  (void)s_out_dim;
  if (TYPEOF(s_handle) != EXTPTRSXP || R_ExternalPtrTag(s_handle) != install("tabweave_handle")) {
    error("Invalid TabWeave handle (expected tabweave_handle external pointer).");
  }
  tabweave_handle h = R_ExternalPtrAddr(s_handle);
  if (!h) {
    error("TabWeave model handle has already been freed or is NULL.");
  }
  if (!isMatrix(s_x_test) || TYPEOF(s_x_test) != REALSXP) {
    error("X_test must be a numeric double matrix.");
  }

  int d_cols = asInteger(s_d_cols);
  int out_dim = tabweave_out_dim(h);
  if (out_dim <= 0) {
    error("TabWeave model handle is not fitted or has invalid output dimension.");
  }
  int n_threads = (s_n_threads != R_NilValue) ? asInteger(s_n_threads) : 0;
  if (ncols(s_x_test) != d_cols) {
    error("X_test column count (%d) does not match model (%d).", ncols(s_x_test), d_cols);
  }
  if (n_threads > 0) {
    tabweave_set_threads(h, n_threads);
  }

  int n_rows = nrows(s_x_test);
  SEXP s_preds = PROTECT((out_dim == 1) ? allocVector(REALSXP, n_rows) : allocMatrix(REALSXP, n_rows, out_dim));
  SEXP s_tstd = PROTECT(allocVector(REALSXP, n_rows));
  SEXP s_nstd = PROTECT(allocVector(REALSXP, n_rows));

  int rc = tabweave_predict_uncertainty(h, REAL(s_x_test), n_rows, d_cols,
                                        REAL(s_preds), REAL(s_tstd), REAL(s_nstd));
  if (rc != 0) {
    UNPROTECT(3);
    error("tabweave_predict_uncertainty failed with error code %d.", rc);
  }

  SEXP s_res = PROTECT(allocVector(VECSXP, 3));
  SEXP s_names = PROTECT(allocVector(STRSXP, 3));
  SET_STRING_ELT(s_names, 0, mkChar("predictions"));
  SET_STRING_ELT(s_names, 1, mkChar("tree_std"));
  SET_STRING_ELT(s_names, 2, mkChar("nn_std"));
  setAttrib(s_res, R_NamesSymbol, s_names);

  SET_VECTOR_ELT(s_res, 0, s_preds);
  SET_VECTOR_ELT(s_res, 1, s_tstd);
  SET_VECTOR_ELT(s_res, 2, s_nstd);

  UNPROTECT(5);
  return s_res;
}

SEXP r_tabweave_predict_se(SEXP s_handle, SEXP s_x_test, SEXP s_d_cols,
                           SEXP s_out_dim, SEXP s_n_threads) {
  (void)s_out_dim;
  if (TYPEOF(s_handle) != EXTPTRSXP || R_ExternalPtrTag(s_handle) != install("tabweave_handle")) {
    error("Invalid TabWeave handle (expected tabweave_handle external pointer).");
  }
  tabweave_handle h = R_ExternalPtrAddr(s_handle);
  if (!h) {
    error("TabWeave model handle has already been freed or is NULL.");
  }
  if (!isMatrix(s_x_test) || TYPEOF(s_x_test) != REALSXP) {
    error("X_test must be a numeric double matrix.");
  }

  int d_cols = asInteger(s_d_cols);
  int out_dim = tabweave_out_dim(h);
  if (out_dim <= 0) {
    error("TabWeave model handle is not fitted or has invalid output dimension.");
  }
  int n_threads = (s_n_threads != R_NilValue) ? asInteger(s_n_threads) : 0;
  if (ncols(s_x_test) != d_cols) {
    error("X_test column count (%d) does not match model (%d).", ncols(s_x_test), d_cols);
  }
  if (n_threads > 0) {
    tabweave_set_threads(h, n_threads);
  }

  int n_rows = nrows(s_x_test);
  SEXP s_preds = PROTECT((out_dim == 1) ? allocVector(REALSXP, n_rows) : allocMatrix(REALSXP, n_rows, out_dim));
  SEXP s_se = PROTECT(allocVector(REALSXP, n_rows));

  int rc = tabweave_predict_se(h, REAL(s_x_test), n_rows, d_cols,
                               REAL(s_preds), REAL(s_se));
  if (rc != 0) {
    UNPROTECT(2);
    error("tabweave_predict_se failed with error code %d.", rc);
  }

  SEXP s_res = PROTECT(allocVector(VECSXP, 2));
  SEXP s_names = PROTECT(allocVector(STRSXP, 2));
  SET_STRING_ELT(s_names, 0, mkChar("predictions"));
  SET_STRING_ELT(s_names, 1, mkChar("se"));
  setAttrib(s_res, R_NamesSymbol, s_names);

  SET_VECTOR_ELT(s_res, 0, s_preds);
  SET_VECTOR_ELT(s_res, 1, s_se);

  UNPROTECT(4);
  return s_res;
}

SEXP r_tabweave_is_null_ptr(SEXP s_handle) {
  if (TYPEOF(s_handle) != EXTPTRSXP || R_ExternalPtrTag(s_handle) != install("tabweave_handle")) {
    return ScalarLogical(TRUE);
  }
  return ScalarLogical(R_ExternalPtrAddr(s_handle) == nullptr ? TRUE : FALSE);
}

SEXP r_tabweave_serialize(SEXP s_handle) {
  if (TYPEOF(s_handle) != EXTPTRSXP || R_ExternalPtrTag(s_handle) != install("tabweave_handle")) {
    error("Invalid TabWeave handle (expected tabweave_handle external pointer).");
  }
  tabweave_handle h = R_ExternalPtrAddr(s_handle);
  if (!h) {
    error("TabWeave model handle has already been freed or is NULL.");
  }
  uint8_t* buf = nullptr;
  size_t len = 0;
  int rc = tabweave_serialize(h, &buf, &len);
  if (rc != 0 || !buf || len == 0) {
    if (buf) tabweave_free_buffer(buf);
    error("tabweave_serialize failed with error code %d.", rc);
  }
  SEXP s_raw = PROTECT(allocVector(RAWSXP, static_cast<R_xlen_t>(len)));
  std::memcpy(RAW(s_raw), buf, len);
  tabweave_free_buffer(buf);
  UNPROTECT(1);
  return s_raw;
}

SEXP r_tabweave_deserialize(SEXP s_raw) {
  if (TYPEOF(s_raw) != RAWSXP || XLENGTH(s_raw) < 16) {
    error("Serialized TabWeave blob must be a non-empty raw vector (>= 16 bytes).");
  }
  tabweave_handle h = tabweave_deserialize(RAW(s_raw), static_cast<size_t>(XLENGTH(s_raw)));
  if (!h) {
    error("tabweave_deserialize failed (corrupt or incompatible serialized model).");
  }
  SEXP s_ptr = PROTECT(R_MakeExternalPtr(h, install("tabweave_handle"), R_NilValue));
  R_RegisterCFinalizerEx(s_ptr, r_tabweave_finalizer, TRUE);
  UNPROTECT(1);
  return s_ptr;
}

SEXP r_tabweave_destroy(SEXP s_handle) {
  if (TYPEOF(s_handle) != EXTPTRSXP || R_ExternalPtrTag(s_handle) != install("tabweave_handle")) {
    return R_NilValue;
  }
  r_tabweave_finalizer(s_handle);
  return R_NilValue;
}

SEXP r_glt_fit_predict(SEXP s_x_train, SEXP s_y_train, SEXP s_x_test,
                       SEXP s_task, SEXP s_num_classes,
                       SEXP s_n_threads, SEXP s_seed, SEXP s_use_ts,
                       SEXP s_verbose, SEXP s_cat_cols) {
  if (!isMatrix(s_x_train) || TYPEOF(s_x_train) != REALSXP) {
    error("X_train must be a numeric double matrix.");
  }
  if (!isMatrix(s_x_test) || TYPEOF(s_x_test) != REALSXP) {
    error("X_test must be a numeric double matrix.");
  }
  SEXP s_y = PROTECT(coerceVector(s_y_train, REALSXP));
  int n_train = nrows(s_x_train), d_cols = ncols(s_x_train);
  int n_test = nrows(s_x_test), d_test = ncols(s_x_test);
  if (d_test != d_cols) {
    UNPROTECT(1);
    error("X_test column count (%d) does not match X_train (%d).", d_test, d_cols);
  }
  if (LENGTH(s_y) != n_train) {
    UNPROTECT(1);
    error("y_train length (%d) does not match nrow(X_train) (%d).", LENGTH(s_y), n_train);
  }

  int task_type = asInteger(s_task);
  int num_classes = asInteger(s_num_classes);
  int n_threads = asInteger(s_n_threads);
  int seed = asInteger(s_seed);
  int use_ts = (s_use_ts != R_NilValue) ? asInteger(s_use_ts) : 1;
  int verbose_val = (s_verbose != R_NilValue) ? asInteger(s_verbose) : 0;
  int out_dim = (task_type == 2) ? (num_classes > 1 ? num_classes : 2) : 1;

  SEXP s_out = PROTECT((out_dim == 1) ? allocVector(REALSXP, n_test) : allocMatrix(REALSXP, n_test, out_dim));
  glt_handle h = glt_create(task_type, num_classes, n_threads, seed);
  if (!h) {
    UNPROTECT(2);
    error("glt_create failed.");
  }
  if (s_cat_cols != R_NilValue) {
    SEXP s_cc = PROTECT(coerceVector(s_cat_cols, INTSXP));
    if (LENGTH(s_cc) > 0) glt_set_categorical_cols(h, INTEGER(s_cc), LENGTH(s_cc));
    UNPROTECT(1);
  }
  glt_set_metric(h, use_ts);
  glt_set_verbose(h, verbose_val, (verbose_val > 0) ? r_tabweave_log_cb : nullptr);
  int rc = glt_fit(h, REAL(s_x_train), REAL(s_y), n_train, d_cols);
  if (rc == 0) rc = glt_predict(h, REAL(s_x_test), n_test, d_cols, REAL(s_out));
  glt_destroy(h);
  UNPROTECT(2);
  if (rc != 0) error("glt_fit_predict failed with error code %d.", rc);
  return s_out;
}

SEXP r_glt_train(SEXP s_x_train, SEXP s_y_train, SEXP s_x_val,
                 SEXP s_task, SEXP s_num_classes,
                 SEXP s_n_threads, SEXP s_seed, SEXP s_params,
                 SEXP s_verbose, SEXP s_use_ts, SEXP s_weights,
                 SEXP s_cat_cols, SEXP s_y_val, SEXP s_extra_opts) {
  if (!isMatrix(s_x_train) || TYPEOF(s_x_train) != REALSXP) {
    error("X_train must be a numeric double matrix.");
  }
  SEXP s_y = PROTECT(coerceVector(s_y_train, REALSXP));
  SEXP s_w = PROTECT((s_weights != R_NilValue) ? coerceVector(s_weights, REALSXP) : R_NilValue);
  int n_train = nrows(s_x_train), d_cols = ncols(s_x_train);
  if (LENGTH(s_y) != n_train) {
    UNPROTECT(2);
    error("y_train length (%d) does not match nrow(X_train) (%d).", LENGTH(s_y), n_train);
  }
  if (s_w != R_NilValue && LENGTH(s_w) != n_train) {
    UNPROTECT(2);
    error("weights length (%d) does not match nrow(X_train) (%d).", LENGTH(s_w), n_train);
  }
  if (s_x_val != R_NilValue) {
    if (!isMatrix(s_x_val) || TYPEOF(s_x_val) != REALSXP || ncols(s_x_val) != d_cols) {
      UNPROTECT(2);
      error("X_val must be a numeric double matrix matching ncol(X_train).");
    }
  }

  int p_n_landmarks = -1, p_top_k = -1, p_tangent_dim = -1, p_emb_dim = -1;
  int p_hidden_dim = -1, p_max_steps = -1, p_max_cliffs = -1, p_n_heads = -1;
  double p_metric_lr = -1.0, p_weight_decay = -1.0, p_lambda_0 = -1.0, p_bw_mult = -1.0;
  int p_preset = 0, p_k_folds = -1, p_surrogate_mode = 0, p_active_folds = -1;
  double p_time_limit_sec = 0.0;
  if (s_params != R_NilValue) {
    SEXP s_p = PROTECT(coerceVector(s_params, REALSXP));
    auto safe_i = [](double v) -> int {
      if (!std::isfinite(v) || v < -1.0 || v > 1e7) return -1;
      return static_cast<int>(v);
    };
    if (LENGTH(s_p) >= 12) {
      const double* pv = REAL(s_p);
      p_n_landmarks = safe_i(pv[0]);
      p_top_k = safe_i(pv[1]);
      p_tangent_dim = safe_i(pv[2]);
      p_emb_dim = safe_i(pv[3]);
      p_hidden_dim = safe_i(pv[4]);
      p_max_steps = safe_i(pv[5]);
      p_metric_lr = std::isfinite(pv[6]) ? pv[6] : -1.0;
      p_weight_decay = std::isfinite(pv[7]) ? pv[7] : -1.0;
      p_lambda_0 = std::isfinite(pv[8]) ? pv[8] : -1.0;
      p_bw_mult = std::isfinite(pv[9]) ? pv[9] : -1.0;
      p_max_cliffs = safe_i(pv[10]);
      p_n_heads = safe_i(pv[11]);
      if (LENGTH(s_p) >= 16) {
        p_preset = safe_i(pv[12]);
        p_k_folds = safe_i(pv[13]);
        p_time_limit_sec = std::isfinite(pv[14]) ? pv[14] : 0.0;
        p_surrogate_mode = safe_i(pv[15]);
      }
      if (LENGTH(s_p) >= 17) {
        p_active_folds = safe_i(pv[16]);
      }
    }
    UNPROTECT(1);
  }

  int task_type = asInteger(s_task);
  int num_classes = asInteger(s_num_classes);
  int n_threads = asInteger(s_n_threads);
  int seed = asInteger(s_seed);
  int verbose_val = asInteger(s_verbose);
  int use_ts = (s_use_ts != R_NilValue) ? asInteger(s_use_ts) : 1;

  glt_handle h = glt_create(task_type, num_classes, n_threads, seed);
  if (!h) {
    UNPROTECT(2);
    error("glt_create failed.");
  }
  SEXP s_ptr = PROTECT(R_MakeExternalPtr(h, install("glt_handle"), R_NilValue));
  R_RegisterCFinalizerEx(s_ptr, r_glt_finalizer, TRUE);

  if (s_params != R_NilValue) {
    glt_set_params(h, p_n_landmarks, p_top_k, p_tangent_dim, p_emb_dim,
                   p_hidden_dim, p_max_steps, p_metric_lr, p_weight_decay,
                   p_lambda_0, p_bw_mult, p_max_cliffs, p_n_heads);
    glt_set_runtime_options(h, p_preset, p_k_folds, p_time_limit_sec, p_surrogate_mode);
    glt_set_active_folds(h, p_active_folds);
  }
  if (s_cat_cols != R_NilValue) {
    SEXP s_cc = PROTECT(coerceVector(s_cat_cols, INTSXP));
    if (LENGTH(s_cc) > 0) glt_set_categorical_cols(h, INTEGER(s_cc), LENGTH(s_cc));
    UNPROTECT(1);
  }
  glt_set_metric(h, use_ts);
  glt_set_verbose(h, verbose_val, (verbose_val > 0) ? r_tabweave_log_cb : nullptr);
  {
    char err_buf[256] = {};
    if (!apply_extra_options(s_extra_opts, true, h, err_buf, sizeof(err_buf))) {
      UNPROTECT(3);
      error("%s", err_buf);
    }
  }

  const double* w_ptr = (s_w != R_NilValue) ? REAL(s_w) : nullptr;
  int rc_fit = 0;
  if (s_x_val != R_NilValue && s_y_val != R_NilValue) {
    SEXP s_yv = PROTECT(coerceVector(s_y_val, REALSXP));
    int n_val = nrows(s_x_val);
    if (LENGTH(s_yv) == n_val && n_val >= 16) {
      rc_fit = glt_fit_with_val(h, REAL(s_x_train), REAL(s_y), w_ptr, n_train, d_cols,
                                REAL(s_x_val), REAL(s_yv), n_val);
    } else {
      rc_fit = glt_fit_weighted(h, REAL(s_x_train), REAL(s_y), w_ptr, n_train, d_cols);
    }
    UNPROTECT(1);
  } else {
    rc_fit = glt_fit_weighted(h, REAL(s_x_train), REAL(s_y), w_ptr, n_train, d_cols);
  }
  if (rc_fit != 0) {
    UNPROTECT(3);
    error("glt_fit_weighted failed with error code %d.", rc_fit);
  }

  int out_dim = glt_out_dim(h);
  if (out_dim <= 0) out_dim = (task_type == 2) ? (num_classes > 1 ? num_classes : 2) : 1;
  double temp_scale = glt_temp_scale(h);

  SEXP s_imp = PROTECT(allocVector(REALSXP, d_cols));
  if (glt_importances(h, REAL(s_imp), d_cols) != 0) {
    UNPROTECT(4);
    error("glt_importances failed.");
  }

  SEXP s_oof;
  SEXP s_oof_neff;
  int n_oof = glt_n_train(h);
  if (n_oof == n_train) {
    s_oof = PROTECT((out_dim == 1) ? allocVector(REALSXP, n_train) : allocMatrix(REALSXP, n_train, out_dim));
    if (glt_get_oof(h, REAL(s_oof), n_train, out_dim) != 0) {
      UNPROTECT(5);
      error("glt_get_oof failed.");
    }
    s_oof_neff = PROTECT(allocVector(REALSXP, n_train));
    if (glt_get_oof_neff(h, REAL(s_oof_neff), n_train) != 0) {
      std::fill(REAL(s_oof_neff), REAL(s_oof_neff) + n_train, 0.0);
    }
  } else {
    s_oof = PROTECT(R_NilValue);
    s_oof_neff = PROTECT(R_NilValue);
  }

  SEXP s_preds;
  if (s_x_val != R_NilValue) {
    int n_v = nrows(s_x_val);
    s_preds = PROTECT((out_dim == 1) ? allocVector(REALSXP, n_v) : allocMatrix(REALSXP, n_v, out_dim));
    if (glt_predict(h, REAL(s_x_val), n_v, d_cols, REAL(s_preds)) != 0) {
      UNPROTECT(7);
      error("glt_predict failed on validation matrix.");
    }
  } else {
    s_preds = PROTECT(R_NilValue);
  }

  SEXP s_res = PROTECT(allocVector(VECSXP, 9));
  SEXP s_names = PROTECT(allocVector(STRSXP, 9));
  SET_STRING_ELT(s_names, 0, mkChar("handle"));
  SET_STRING_ELT(s_names, 1, mkChar("predictions"));
  SET_STRING_ELT(s_names, 2, mkChar("importances"));
  SET_STRING_ELT(s_names, 3, mkChar("d_cols"));
  SET_STRING_ELT(s_names, 4, mkChar("out_dim"));
  SET_STRING_ELT(s_names, 5, mkChar("task_type"));
  SET_STRING_ELT(s_names, 6, mkChar("temp_scale"));
  SET_STRING_ELT(s_names, 7, mkChar("oof_predictions"));
  SET_STRING_ELT(s_names, 8, mkChar("oof_neff"));
  setAttrib(s_res, R_NamesSymbol, s_names);

  SET_VECTOR_ELT(s_res, 0, s_ptr);
  SET_VECTOR_ELT(s_res, 1, s_preds);
  SET_VECTOR_ELT(s_res, 2, s_imp);
  SET_VECTOR_ELT(s_res, 3, ScalarInteger(d_cols));
  SET_VECTOR_ELT(s_res, 4, ScalarInteger(out_dim));
  SET_VECTOR_ELT(s_res, 5, ScalarInteger(task_type));
  SET_VECTOR_ELT(s_res, 6, ScalarReal(temp_scale));
  SET_VECTOR_ELT(s_res, 7, s_oof);
  SET_VECTOR_ELT(s_res, 8, s_oof_neff);
  UNPROTECT(9);
  return s_res;
}

SEXP r_glt_predict(SEXP s_handle, SEXP s_x_test, SEXP s_d_cols, SEXP s_out_dim, SEXP s_n_threads) {
  (void)s_out_dim;
  if (TYPEOF(s_handle) != EXTPTRSXP || R_ExternalPtrTag(s_handle) != install("glt_handle")) {
    error("Invalid GLT handle (expected glt_handle external pointer).");
  }
  glt_handle h = R_ExternalPtrAddr(s_handle);
  if (!h) error("GLT model handle is NULL or already destroyed.");
  if (!isMatrix(s_x_test) || TYPEOF(s_x_test) != REALSXP) error("X_test must be a numeric double matrix.");
  int d_cols = asInteger(s_d_cols);
  int out_dim = glt_out_dim(h);
  if (out_dim <= 0) error("GLT model handle is not fitted.");
  int n_threads = (s_n_threads != R_NilValue) ? asInteger(s_n_threads) : 0;
  if (ncols(s_x_test) != d_cols) error("X_test column count (%d) does not match model (%d).", ncols(s_x_test), d_cols);
  if (n_threads > 0) glt_set_threads(h, n_threads);

  int n_rows = nrows(s_x_test);
  SEXP s_preds = PROTECT((out_dim == 1) ? allocVector(REALSXP, n_rows) : allocMatrix(REALSXP, n_rows, out_dim));
  int rc = glt_predict(h, REAL(s_x_test), n_rows, d_cols, REAL(s_preds));
  UNPROTECT(1);
  if (rc != 0) error("glt_predict failed with error code %d.", rc);
  return s_preds;
}

SEXP r_glt_predict_se(SEXP s_handle, SEXP s_x_test, SEXP s_d_cols, SEXP s_out_dim, SEXP s_n_threads) {
  (void)s_out_dim;
  if (TYPEOF(s_handle) != EXTPTRSXP || R_ExternalPtrTag(s_handle) != install("glt_handle")) {
    error("Invalid GLT handle (expected glt_handle external pointer).");
  }
  glt_handle h = R_ExternalPtrAddr(s_handle);
  if (!h) error("GLT model handle is NULL or already destroyed.");
  if (!isMatrix(s_x_test) || TYPEOF(s_x_test) != REALSXP) error("X_test must be a numeric double matrix.");
  int d_cols = asInteger(s_d_cols);
  int out_dim = glt_out_dim(h);
  if (out_dim <= 0) error("GLT model handle is not fitted.");
  int n_threads = (s_n_threads != R_NilValue) ? asInteger(s_n_threads) : 0;
  if (ncols(s_x_test) != d_cols) error("X_test column count (%d) does not match model (%d).", ncols(s_x_test), d_cols);
  if (n_threads > 0) glt_set_threads(h, n_threads);

  int n_rows = nrows(s_x_test);
  SEXP s_preds = PROTECT((out_dim == 1) ? allocVector(REALSXP, n_rows) : allocMatrix(REALSXP, n_rows, out_dim));
  SEXP s_se = PROTECT(allocVector(REALSXP, n_rows));
  SEXP s_neff = PROTECT(allocVector(REALSXP, n_rows));
  int rc = glt_predict_se(h, REAL(s_x_test), n_rows, d_cols, REAL(s_preds), REAL(s_se), REAL(s_neff));
  if (rc != 0) {
    UNPROTECT(3);
    error("glt_predict_se failed with error code %d.", rc);
  }
  SEXP s_res = PROTECT(allocVector(VECSXP, 3));
  SEXP s_names = PROTECT(allocVector(STRSXP, 3));
  SET_STRING_ELT(s_names, 0, mkChar("predictions"));
  SET_STRING_ELT(s_names, 1, mkChar("se"));
  SET_STRING_ELT(s_names, 2, mkChar("neff"));
  setAttrib(s_res, R_NamesSymbol, s_names);
  SET_VECTOR_ELT(s_res, 0, s_preds);
  SET_VECTOR_ELT(s_res, 1, s_se);
  SET_VECTOR_ELT(s_res, 2, s_neff);
  UNPROTECT(5);
  return s_res;
}

SEXP r_glt_is_null_ptr(SEXP s_handle) {
  if (TYPEOF(s_handle) != EXTPTRSXP || R_ExternalPtrTag(s_handle) != install("glt_handle")) {
    return ScalarLogical(TRUE);
  }
  return ScalarLogical(R_ExternalPtrAddr(s_handle) == nullptr ? TRUE : FALSE);
}

SEXP r_glt_serialize(SEXP s_handle) {
  if (TYPEOF(s_handle) != EXTPTRSXP || R_ExternalPtrTag(s_handle) != install("glt_handle")) {
    error("Invalid GLT handle (expected glt_handle external pointer).");
  }
  glt_handle h = R_ExternalPtrAddr(s_handle);
  if (!h) error("GLT model handle is NULL or already destroyed.");
  uint8_t* buf = nullptr;
  size_t len = 0;
  int rc = glt_serialize(h, &buf, &len);
  if (rc != 0 || !buf || len == 0) {
    if (buf) tabweave_free_buffer(buf);
    error("glt_serialize failed with error code %d.", rc);
  }
  SEXP s_raw = PROTECT(allocVector(RAWSXP, static_cast<R_xlen_t>(len)));
  std::memcpy(RAW(s_raw), buf, len);
  tabweave_free_buffer(buf);
  UNPROTECT(1);
  return s_raw;
}

SEXP r_glt_deserialize(SEXP s_raw) {
  if (TYPEOF(s_raw) != RAWSXP || XLENGTH(s_raw) < 16) {
    error("Serialized GLT blob must be a non-empty raw vector (>= 16 bytes).");
  }
  glt_handle h = glt_deserialize(RAW(s_raw), static_cast<size_t>(XLENGTH(s_raw)));
  if (!h) error("glt_deserialize failed (corrupt or incompatible serialized model).");
  SEXP s_ptr = PROTECT(R_MakeExternalPtr(h, install("glt_handle"), R_NilValue));
  R_RegisterCFinalizerEx(s_ptr, r_glt_finalizer, TRUE);
  UNPROTECT(1);
  return s_ptr;
}

SEXP r_glt_destroy(SEXP s_handle) {
  if (TYPEOF(s_handle) != EXTPTRSXP || R_ExternalPtrTag(s_handle) != install("glt_handle")) {
    return R_NilValue;
  }
  r_glt_finalizer(s_handle);
  return R_NilValue;
}

} // extern "C"

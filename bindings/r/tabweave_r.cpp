#include <R.h>
#include <Rinternals.h>
#include <cmath>
#include "tabweave/c_api.h"

namespace {

SEXP make_preds_sexp(tabweave_handle h, SEXP s_x, int d_cols, int out_dim, int n_prot_extra) {
  int n_rows = nrows(s_x);
  SEXP s_preds = PROTECT((out_dim == 1) ? allocVector(REALSXP, n_rows) : allocMatrix(REALSXP, n_rows, out_dim));
  int rc = tabweave_predict(h, REAL(s_x), n_rows, d_cols, REAL(s_preds));
  if (rc != 0) {
    UNPROTECT(1 + n_prot_extra);
    error("tabweave_predict failed with error code %d.", rc);
  }
  return s_preds;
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

} // namespace

extern "C" {

SEXP r_tabweave_fit_predict(SEXP s_x_train, SEXP s_y_train, SEXP s_x_test,
                            SEXP s_task, SEXP s_stage, SEXP s_num_classes,
                            SEXP s_n_threads, SEXP s_seed, SEXP s_use_ts,
                            SEXP s_verbose) {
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
                      SEXP s_verbose, SEXP s_use_ts) {
  if (!isMatrix(s_x_train) || TYPEOF(s_x_train) != REALSXP) {
    error("X_train must be a numeric double matrix.");
  }
  SEXP s_y = PROTECT(coerceVector(s_y_train, REALSXP));

  int n_train = nrows(s_x_train);
  int d_cols = ncols(s_x_train);
  if (LENGTH(s_y) != n_train) {
    UNPROTECT(1);
    error("y_train length (%d) does not match nrow(X_train) (%d).", LENGTH(s_y), n_train);
  }
  if (s_x_val != R_NilValue) {
    if (!isMatrix(s_x_val) || TYPEOF(s_x_val) != REALSXP) {
      UNPROTECT(1);
      error("X_val must be a numeric double matrix when provided.");
    }
    if (ncols(s_x_val) != d_cols) {
      UNPROTECT(1);
      error("X_val column count (%d) does not match X_train (%d).", ncols(s_x_val), d_cols);
    }
  }

  int p_max_depth = -1, p_max_leaves = -1, p_n_rounds = -1, p_hidden_dim = -1;
  double p_tree_lr = -1.0, p_lambda_level = -1.0, p_subsample = -1.0,
         p_colsample = -1.0, p_trunk_lr = -1.0, p_weight_decay = -1.0;
  int p_min_child_cnt = -1, p_enable_regime_gain = -1;
  double p_regime_alpha = -1.0;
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
    UNPROTECT(1);
    error("tabweave_create failed.");
  }

  SEXP s_ptr = PROTECT(R_MakeExternalPtr(h, install("tabweave_handle"), R_NilValue));
  R_RegisterCFinalizerEx(s_ptr, r_tabweave_finalizer, TRUE);

  if (s_params != R_NilValue) {
    tabweave_set_params(h, p_max_depth, p_max_leaves, p_n_rounds, p_tree_lr, p_lambda_level,
                        p_subsample, p_colsample, p_hidden_dim, p_trunk_lr, p_weight_decay);
    tabweave_set_tree_options(h, p_min_child_cnt, p_enable_regime_gain, p_regime_alpha);
  }
  tabweave_set_metric(h, use_ts);
  tabweave_set_verbose(h, verbose_val, (verbose_val > 0) ? r_tabweave_log_cb : nullptr);

  int rc_fit = tabweave_fit(h, REAL(s_x_train), REAL(s_y), n_train, d_cols);
  if (rc_fit != 0) {
    UNPROTECT(2);
    error("tabweave_fit failed with error code %d.", rc_fit);
  }

  int out_dim = tabweave_out_dim(h);
  if (out_dim <= 0) out_dim = (task_type == 2) ? (num_classes > 1 ? num_classes : 2) : 1;
  double temp_scale = tabweave_temp_scale(h);

  SEXP s_imp = PROTECT(allocVector(REALSXP, d_cols));
  int rc_imp = tabweave_importances(h, REAL(s_imp), d_cols);
  if (rc_imp != 0) {
    UNPROTECT(3);
    error("tabweave_importances failed with error code %d.", rc_imp);
  }

  SEXP s_preds;
  if (s_x_val != R_NilValue) {
    s_preds = make_preds_sexp(h, s_x_val, d_cols, out_dim, 3);
  } else {
    s_preds = PROTECT(R_NilValue);
  }

  SEXP s_res = PROTECT(allocVector(VECSXP, 7));
  SEXP s_names = PROTECT(allocVector(STRSXP, 7));
  SET_STRING_ELT(s_names, 0, mkChar("handle"));
  SET_STRING_ELT(s_names, 1, mkChar("predictions"));
  SET_STRING_ELT(s_names, 2, mkChar("importances"));
  SET_STRING_ELT(s_names, 3, mkChar("d_cols"));
  SET_STRING_ELT(s_names, 4, mkChar("out_dim"));
  SET_STRING_ELT(s_names, 5, mkChar("task_type"));
  SET_STRING_ELT(s_names, 6, mkChar("temp_scale"));
  setAttrib(s_res, R_NamesSymbol, s_names);

  SET_VECTOR_ELT(s_res, 0, s_ptr);
  SET_VECTOR_ELT(s_res, 1, s_preds);
  SET_VECTOR_ELT(s_res, 2, s_imp);
  SET_VECTOR_ELT(s_res, 3, ScalarInteger(d_cols));
  SET_VECTOR_ELT(s_res, 4, ScalarInteger(out_dim));
  SET_VECTOR_ELT(s_res, 5, ScalarInteger(task_type));
  SET_VECTOR_ELT(s_res, 6, ScalarReal(temp_scale));

  UNPROTECT(6);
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

SEXP r_tabweave_destroy(SEXP s_handle) {
  if (TYPEOF(s_handle) != EXTPTRSXP || R_ExternalPtrTag(s_handle) != install("tabweave_handle")) {
    return R_NilValue;
  }
  r_tabweave_finalizer(s_handle);
  return R_NilValue;
}

} // extern "C"

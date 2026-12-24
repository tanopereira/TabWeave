#ifndef TABWEAVE_C_API_H
#define TABWEAVE_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  ifdef TABWEAVE_EXPORTS
#    define TABWEAVE_API __declspec(dllexport)
#  else
#    define TABWEAVE_API __declspec(dllimport)
#  endif
#else
#define TABWEAVE_API __attribute__((visibility("default")))
#endif

typedef void* tabweave_handle;
typedef void (*tabweave_log_fn)(const char* msg);

/* task_type: 0 = Regression, 1 = Binary, 2 = Multiclass */
/* ablation_stage: 1 = SmoothBase, 2 = PlainTrees, 3 = SlopeTrees, 4 = ResidualMLP, 5 = FullBlend */
TABWEAVE_API tabweave_handle tabweave_create(int task_type, int ablation_stage, int num_classes, int n_threads, int seed);
TABWEAVE_API int tabweave_set_params(tabweave_handle handle,
                                     int max_depth, int max_leaves, int n_rounds,
                                     double tree_lr, double lambda_level,
                                     double subsample, double colsample,
                                     int hidden_dim, double trunk_lr, double weight_decay);
TABWEAVE_API int tabweave_set_tree_options(tabweave_handle handle,
                                           int min_child_cnt,
                                           int enable_regime_gain,
                                           double regime_alpha);
TABWEAVE_API int tabweave_set_hpo_options(tabweave_handle handle,
                                          double lambda_l1, double min_split_t2,
                                          double colsample_bynode, double nystrom_bw_mult,
                                          int direct_hidden_dim, int k_pathways,
                                          double nn_wd_mult, double nn_dropout_mult,
                                          int obv_depth, int obv_rounds);
TABWEAVE_API int tabweave_set_categorical_cols(tabweave_handle handle,
                                               const int* cat_cols, int n_cat_cols);
/* preset: 0 = balanced, 1 = fast, 2 = best (< 0 keeps default); surrogate_mode: < 0 keep, 0 off, 1 on */
TABWEAVE_API int tabweave_set_runtime_options(tabweave_handle handle,
                                              int preset, int k_folds,
                                              double time_limit_sec,
                                              int surrogate_mode);
TABWEAVE_API int tabweave_set_active_folds(tabweave_handle handle, int active_folds);
TABWEAVE_API int tabweave_set_int_option(tabweave_handle handle, const char* key, int value);
TABWEAVE_API int tabweave_set_double_option(tabweave_handle handle, const char* key, double value);
TABWEAVE_API int tabweave_set_metric(tabweave_handle handle, int use_ts_refinement);
TABWEAVE_API int tabweave_set_verbose(tabweave_handle handle, int verbose, tabweave_log_fn log_fn);
TABWEAVE_API int tabweave_set_threads(tabweave_handle handle, int n_threads);
TABWEAVE_API void tabweave_destroy(tabweave_handle handle);

/* X_train_col_major is (n_train x d_cols) in column-major order */
TABWEAVE_API int tabweave_fit(tabweave_handle handle, const double* X_train_col_major, const double* y_train,
                              int n_train, int d_cols);
TABWEAVE_API int tabweave_fit_weighted(tabweave_handle handle, const double* X_train_col_major, const double* y_train,
                                       const double* sample_weight, int n_train, int d_cols);
TABWEAVE_API int tabweave_fit_with_val(tabweave_handle handle, const double* X_train_col_major, const double* y_train,
                                       const double* sample_weight, int n_train, int d_cols,
                                       const double* X_val_col_major, const double* y_val, int n_val);

/* preds_out_col_major is (n_test x out_dim) in column-major order */
TABWEAVE_API int tabweave_predict(tabweave_handle handle, const double* X_test_col_major,
                                  int n_test, int d_cols, double* preds_out_col_major);
TABWEAVE_API int tabweave_predict_uncertainty(tabweave_handle handle, const double* X_test_col_major,
                                              int n_test, int d_cols, double* preds_out_col_major,
                                              double* tree_std_out, double* nn_std_out);
TABWEAVE_API int tabweave_predict_se(tabweave_handle handle, const double* X_test_col_major,
                                     int n_test, int d_cols, double* preds_out_col_major,
                                     double* se_out);

TABWEAVE_API int tabweave_out_dim(tabweave_handle handle);
TABWEAVE_API int tabweave_n_train(tabweave_handle handle);
TABWEAVE_API int tabweave_get_oof(tabweave_handle handle, double* oof_out_col_major, int n_train, int out_dim);
TABWEAVE_API int tabweave_blend_weights(tabweave_handle handle, double* weights_out_8);
TABWEAVE_API int tabweave_blend_weights_ex(tabweave_handle handle, double* weights_out_11);
TABWEAVE_API const char* tabweave_last_error(void);
TABWEAVE_API int tabweave_importances(tabweave_handle handle, double* imp_out, int d_cols);
TABWEAVE_API double tabweave_temp_scale(tabweave_handle handle);

TABWEAVE_API int tabweave_serialize(tabweave_handle handle, uint8_t** out_buf, size_t* out_len);
TABWEAVE_API void tabweave_free_buffer(uint8_t* buf);
TABWEAVE_API tabweave_handle tabweave_deserialize(const uint8_t* buf, size_t len);

TABWEAVE_API int tabweave_fit_predict(const double* X_train_col_major, const double* y_train,
                                      int n_train, int d_cols,
                                      const double* X_test_col_major, int n_test,
                                      int task_type, int ablation_stage, int num_classes,
                                      int n_threads, int seed, double* preds_out_col_major);

/* Standalone Geodesic Lattice Transport (GLT) C ABI */
typedef void* glt_handle;
typedef void (*glt_log_fn)(const char* msg);

TABWEAVE_API glt_handle glt_create(int task_type, int num_classes, int n_threads, int seed);
TABWEAVE_API int glt_set_params(glt_handle handle,
                                int n_landmarks, int top_k, int tangent_dim,
                                int emb_dim, int hidden_dim, int max_steps,
                                double metric_lr, double weight_decay,
                                double lambda_0, double bw_mult,
                                int max_cliffs, int n_heads);
TABWEAVE_API int glt_set_categorical_cols(glt_handle handle, const int* cat_cols, int n_cat_cols);
TABWEAVE_API int glt_set_runtime_options(glt_handle handle,
                                         int preset, int k_folds,
                                         double time_limit_sec,
                                         int surrogate_mode);
TABWEAVE_API int glt_set_active_folds(glt_handle handle, int active_folds);
TABWEAVE_API int glt_set_int_option(glt_handle handle, const char* key, int value);
TABWEAVE_API int glt_set_double_option(glt_handle handle, const char* key, double value);
TABWEAVE_API int glt_set_metric(glt_handle handle, int use_ts_refinement);
TABWEAVE_API int glt_set_verbose(glt_handle handle, int verbose, glt_log_fn log_fn);
TABWEAVE_API int glt_set_threads(glt_handle handle, int n_threads);
TABWEAVE_API void glt_destroy(glt_handle handle);

TABWEAVE_API int glt_fit(glt_handle handle, const double* X_train_col_major, const double* y_train,
                         int n_train, int d_cols);
TABWEAVE_API int glt_fit_weighted(glt_handle handle, const double* X_train_col_major, const double* y_train,
                                  const double* sample_weight, int n_train, int d_cols);
TABWEAVE_API int glt_fit_with_val(glt_handle handle, const double* X_train_col_major, const double* y_train,
                                  const double* sample_weight, int n_train, int d_cols,
                                  const double* X_val_col_major, const double* y_val, int n_val);

TABWEAVE_API int glt_predict(glt_handle handle, const double* X_test_col_major,
                             int n_test, int d_cols, double* preds_out_col_major);
TABWEAVE_API int glt_predict_se(glt_handle handle, const double* X_test_col_major,
                                int n_test, int d_cols, double* preds_out_col_major,
                                double* se_out, double* neff_out);

TABWEAVE_API int glt_out_dim(glt_handle handle);
TABWEAVE_API int glt_n_train(glt_handle handle);
TABWEAVE_API int glt_get_oof(glt_handle handle, double* oof_out_col_major, int n_train, int out_dim);
TABWEAVE_API int glt_get_oof_neff(glt_handle handle, double* neff_out, int n_train);
TABWEAVE_API int glt_importances(glt_handle handle, double* imp_out, int d_cols);
TABWEAVE_API double glt_temp_scale(glt_handle handle);

TABWEAVE_API int glt_serialize(glt_handle handle, uint8_t** out_buf, size_t* out_len);
TABWEAVE_API glt_handle glt_deserialize(const uint8_t* buf, size_t len);

TABWEAVE_API int glt_fit_predict(const double* X_train_col_major, const double* y_train,
                                 int n_train, int d_cols,
                                 const double* X_test_col_major, int n_test,
                                 int task_type, int num_classes,
                                 int n_threads, int seed, double* preds_out_col_major);

#ifdef __cplusplus
}
#endif

#endif /* TABWEAVE_C_API_H */

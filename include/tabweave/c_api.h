#ifndef TABWEAVE_C_API_H
#define TABWEAVE_C_API_H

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
TABWEAVE_API int tabweave_set_metric(tabweave_handle handle, int use_ts_refinement);
TABWEAVE_API int tabweave_set_verbose(tabweave_handle handle, int verbose, tabweave_log_fn log_fn);
TABWEAVE_API int tabweave_set_threads(tabweave_handle handle, int n_threads);
TABWEAVE_API void tabweave_destroy(tabweave_handle handle);

/* X_train_col_major is (n_train x d_cols) in column-major order */
TABWEAVE_API int tabweave_fit(tabweave_handle handle, const double* X_train_col_major, const double* y_train,
                              int n_train, int d_cols);

/* preds_out_col_major is (n_test x out_dim) in column-major order */
TABWEAVE_API int tabweave_predict(tabweave_handle handle, const double* X_test_col_major,
                                  int n_test, int d_cols, double* preds_out_col_major);

TABWEAVE_API int tabweave_out_dim(tabweave_handle handle);
TABWEAVE_API int tabweave_importances(tabweave_handle handle, double* imp_out, int d_cols);
TABWEAVE_API double tabweave_temp_scale(tabweave_handle handle);

TABWEAVE_API int tabweave_fit_predict(const double* X_train_col_major, const double* y_train,
                                      int n_train, int d_cols,
                                      const double* X_test_col_major, int n_test,
                                      int task_type, int ablation_stage, int num_classes,
                                      int n_threads, int seed, double* preds_out_col_major);

#ifdef __cplusplus
}
#endif

#endif /* TABWEAVE_C_API_H */

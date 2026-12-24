# Native mlr3 & mlr3mbo integration for TabWeave
# Source this file (or source bindings/r/tabweave.R first) to register:
#   - lrn("regr.tabweave", predict_type = "response" | "se")
#   - lrn("classif.tabweave", predict_type = "response" | "prob")
#   - tabweave_mlr3_search_space("mbo" | "tabarena")
#   - tabweave_mlr3mbo_surrogate(...)

if (!exists("tabweave_train", mode = "function")) {
  .tw_mlr3_this_dir <- function() {
    frames <- sys.frames()
    for (i in rev(seq_along(frames))) {
      ofile <- frames[[i]]$ofile
      if (!is.null(ofile) && is.character(ofile) && length(ofile) == 1L && nzchar(ofile)) {
        d <- dirname(normalizePath(ofile, mustWork = FALSE))
        if (file.exists(file.path(d, "tabweave.R"))) return(d)
      }
    }
    for (cand in c(
      file.path(getwd(), "bindings", "r"),
      getwd(),
      Sys.getenv("TABWEAVE_ROOT", unset = "")
    )) {
      if (nzchar(cand) && file.exists(file.path(cand, "tabweave.R"))) return(cand)
      if (nzchar(cand) && file.exists(file.path(cand, "bindings", "r", "tabweave.R"))) {
        return(file.path(cand, "bindings", "r"))
      }
    }
    stop("Cannot locate bindings/r/tabweave.R relative to tabweave_mlr3.R.")
  }
  source(file.path(.tw_mlr3_this_dir(), "tabweave.R"))
}

.tabweave_mlr3_param_set <- function(is_classif = FALSE) {
  if (!requireNamespace("paradox", quietly = TRUE)) {
    stop("Package 'paradox' is required for TabWeave mlr3 integration.")
  }
  args <- list(
    stage = paradox::p_int(lower = 1L, upper = 5L, default = 5L, tags = "train"),
    preset = paradox::p_fct(levels = c("balanced", "fast", "best"), default = "balanced", tags = "train"),
    k_folds = paradox::p_int(lower = -1L, upper = 10L, default = -1L, tags = "train"),
    active_folds = paradox::p_int(lower = -1L, upper = 10L, default = -1L, tags = "train"),
    time_limit_sec = paradox::p_dbl(lower = 0.0, default = 0.0, tags = "train"),
    surrogate_mode = paradox::p_lgl(default = FALSE, tags = "train"),
    n_threads = paradox::p_int(lower = 1L, default = tabweave_default_threads(), tags = c("train", "predict", "threads")),
    seed = paradox::p_int(default = 42L, tags = "train"),
    verbose = paradox::p_int(lower = 0L, upper = 3L, default = 0L, tags = "train"),
    max_depth = paradox::p_int(lower = -1L, upper = 12L, default = -1L, tags = "train"),
    max_leaves = paradox::p_int(lower = -1L, upper = 256L, default = -1L, tags = "train"),
    n_rounds = paradox::p_int(lower = -1L, upper = 5000L, default = -1L, tags = "train"),
    tree_lr = paradox::p_dbl(lower = -1.0, upper = 1.0, default = -1.0, tags = "train"),
    lambda_level = paradox::p_dbl(lower = -1.0, upper = 1e4, default = -1.0, tags = "train"),
    subsample = paradox::p_dbl(lower = -1.0, upper = 1.0, default = -1.0, tags = "train"),
    colsample = paradox::p_dbl(lower = -1.0, upper = 1.0, default = -1.0, tags = "train"),
    hidden_dim = paradox::p_int(lower = -1L, upper = 512L, default = -1L, tags = "train"),
    trunk_lr = paradox::p_dbl(lower = -1.0, upper = 0.2, default = -1.0, tags = "train"),
    weight_decay = paradox::p_dbl(lower = -1.0, upper = 1.0, default = -1.0, tags = "train"),
    min_child_cnt = paradox::p_int(lower = -1L, upper = 5000L, default = -1L, tags = "train"),
    enable_regime_gain = paradox::p_int(lower = -1L, upper = 1L, default = -1L, tags = "train"),
    regime_alpha = paradox::p_dbl(lower = -1.0, upper = 2.0, default = -1.0, tags = "train"),
    lambda_l1 = paradox::p_dbl(lower = -1.0, upper = 20.0, default = -1.0, tags = "train"),
    min_split_t2 = paradox::p_dbl(lower = -1.0, upper = 10.0, default = -1.0, tags = "train"),
    colsample_bynode = paradox::p_dbl(lower = -1.0, upper = 1.0, default = -1.0, tags = "train"),
    nystrom_bw_mult = paradox::p_dbl(lower = -1.0, upper = 4.0, default = -1.0, tags = "train"),
    direct_hidden_dim = paradox::p_int(lower = -1L, upper = 512L, default = -1L, tags = "train"),
    k_pathways = paradox::p_int(lower = -1L, upper = 32L, default = -1L, tags = "train"),
    nn_wd_mult = paradox::p_dbl(lower = -1.0, upper = 10.0, default = -1.0, tags = "train"),
    nn_dropout_mult = paradox::p_dbl(lower = -1.0, upper = 3.0, default = -1.0, tags = "train"),
    obv_depth = paradox::p_int(lower = -1L, upper = 8L, default = -1L, tags = "train"),
    obv_rounds = paradox::p_int(lower = -1L, upper = 4000L, default = -1L, tags = "train"),
    manifold_max_support = paradox::p_int(lower = -1L, upper = 500000L, default = -1L, tags = "train"),
    smooth_nystrom_mult = paradox::p_dbl(lower = -1.0, upper = 4.0, default = -1.0, tags = "train"),
    smooth_force_kernel = paradox::p_int(lower = -1L, upper = 1L, default = -1L, tags = "train"),
    smooth_lambda_mult = paradox::p_dbl(lower = -1.0, upper = 20.0, default = -1.0, tags = "train"),
    smooth_max_pairs = paradox::p_int(lower = -1L, upper = 128L, default = -1L, tags = "train"),
    slope_lr = paradox::p_dbl(lower = -1.0, upper = 1.0, default = -1.0, tags = "train"),
    lambda_slope = paradox::p_dbl(lower = -1.0, upper = 1e4, default = -1.0, tags = "train"),
    min_child_hess = paradox::p_dbl(lower = -1.0, upper = 1000.0, default = -1.0, tags = "train"),
    tree_patience = paradox::p_int(lower = -1L, upper = 200L, default = -1L, tags = "train"),
    allow_dual_stream = paradox::p_int(lower = -1L, upper = 1L, default = -1L, tags = "train"),
    nn_n_layers = paradox::p_int(lower = -1L, upper = 4L, default = -1L, tags = "train"),
    nn_max_epochs = paradox::p_int(lower = -1L, upper = 400L, default = -1L, tags = "train"),
    nn_patience = paradox::p_int(lower = -1L, upper = 400L, default = -1L, tags = "train"),
    nn_batch_size = paradox::p_int(lower = -1L, upper = 4096L, default = -1L, tags = "train"),
    nn_ple_bins = paradox::p_int(lower = -1L, upper = 64L, default = -1L, tags = "train"),
    nn_periodic_k_freq = paradox::p_int(lower = -1L, upper = 32L, default = -1L, tags = "train"),
    nn_label_smoothing = paradox::p_dbl(lower = -1.0, upper = 0.25, default = -1.0, tags = "train"),
    nn_adam_beta2 = paradox::p_dbl(lower = -1.0, upper = 0.9999, default = -1.0, tags = "train"),
    nn_plr_sigma = paradox::p_dbl(lower = -1.0, upper = 10.0, default = -1.0, tags = "train"),
    nn_allow_cycle2 = paradox::p_int(lower = -1L, upper = 1L, default = -1L, tags = "train"),
    nn_use_qnorm = paradox::p_int(lower = -1L, upper = 1L, default = -1L, tags = "train"),
    glt_mode = paradox::p_int(lower = -1L, upper = 2L, default = -1L, tags = "train"),
    glt_n_landmarks = paradox::p_int(lower = -1L, upper = 10000L, default = -1L, tags = "train"),
    glt_r_eval = paradox::p_int(lower = -1L, upper = 32768L, default = -1L, tags = "train"),
    glt_top_k = paradox::p_int(lower = -1L, upper = 512L, default = -1L, tags = "train"),
    glt_tangent_dim = paradox::p_int(lower = -1L, upper = 16L, default = -1L, tags = "train"),
    glt_emb_dim = paradox::p_int(lower = -1L, upper = 64L, default = -1L, tags = "train"),
    glt_hidden_dim = paradox::p_int(lower = -1L, upper = 256L, default = -1L, tags = "train"),
    glt_max_steps = paradox::p_int(lower = -1L, upper = 500L, default = -1L, tags = "train"),
    glt_metric_lr = paradox::p_dbl(lower = -1.0, upper = 1.0, default = -1.0, tags = "train"),
    glt_weight_decay = paradox::p_dbl(lower = -1.0, upper = 1.0, default = -1.0, tags = "train"),
    glt_lambda_0 = paradox::p_dbl(lower = -1.0, upper = 100.0, default = -1.0, tags = "train"),
    glt_bw_mult = paradox::p_dbl(lower = -1.0, upper = 10.0, default = -1.0, tags = "train"),
    glt_max_cliffs = paradox::p_int(lower = -1L, upper = 64L, default = -1L, tags = "train"),
    glt_n_heads = paradox::p_int(lower = -1L, upper = 4L, default = -1L, tags = "train"),
    glt_use_manifold_index = paradox::p_int(lower = -1L, upper = 1L, default = -1L, tags = "train"),
    glt_manifold_max_support = paradox::p_int(lower = -1L, upper = 500000L, default = -1L, tags = "train"),
    refine_n_rounds = paradox::p_int(lower = -1L, upper = 4000L, default = -1L, tags = "train"),
    refine_lr_mult = paradox::p_dbl(lower = -1.0, upper = 10.0, default = -1.0, tags = "train"),
    blend_t_mult = paradox::p_dbl(lower = -1.0, upper = 3.0, default = -1.0, tags = "train"),
    blend_pen_mult = paradox::p_dbl(lower = -1.0, upper = 10.0, default = -1.0, tags = "train"),
    blend_prior_mode = paradox::p_int(lower = -1L, upper = 1L, default = -1L, tags = "train"),
    blend_gate_max = paradox::p_dbl(lower = -1.0, upper = 2.0, default = -1.0, tags = "train"),
    blend_w_max = paradox::p_dbl(lower = -1.0, upper = 4.0, default = -1.0, tags = "train"),
    cal_mode = paradox::p_int(lower = -1L, upper = 2L, default = -1L, tags = "train"),
    eval_metric_code = paradox::p_int(lower = 0L, upper = 4L, default = 0L, tags = "train"),
    target_transform_mode = paradox::p_int(lower = -1L, upper = 1L, default = -1L, tags = "train"),
    nn_arch_mode = paradox::p_int(lower = -1L, upper = 2L, default = -1L, tags = "train"),
    cat_cols = paradox::p_uty(default = NULL, tags = "train")
  )
  if (isTRUE(is_classif)) {
    args$use_ts_refinement <- paradox::p_lgl(default = TRUE, tags = "train")
  }
  do.call(paradox::ps, args)
}

if (requireNamespace("mlr3", quietly = TRUE) && requireNamespace("R6", quietly = TRUE)) {
  LearnerRegrTabWeave <- R6::R6Class(
    "LearnerRegrTabWeave",
    inherit = mlr3::LearnerRegr,
    public = list(
      initialize = function() {
        param_set <- .tabweave_mlr3_param_set(is_classif = FALSE)
        super$initialize(
          id = "regr.tabweave",
          packages = character(),
          feature_types = c("logical", "integer", "numeric", "factor", "character", "ordered"),
          predict_types = c("response", "se"),
          param_set = param_set,
          properties = c("missings", "importance", "weights"),
          label = "TabWeave Hybrid Tabular Regression"
        )
      },
      importance = function() {
        if (is.null(self$model)) {
          stop("Learner 'regr.tabweave' has not been trained yet.")
        }
        imp <- self$model$importances
        if (is.null(imp)) {
          fnames <- self$state$feature_names
          imp <- stats::setNames(numeric(length(fnames)), fnames)
        }
        sort(imp, decreasing = TRUE)
      }
    ),
    private = list(
      .train = function(task) {
        pv <- self$param_set$get_values(tags = "train")
        x_df <- as.data.frame(task$data(cols = task$feature_names))
        y_num <- as.numeric(task$truth())
        w_vec <- if ("weights_learner" %in% task$properties && !is.null(task$weights_learner)) {
          as.numeric(task$weights_learner$weight)
        } else {
          NULL
        }
        do.call(tabweave_train, c(
          list(
            X_train = x_df,
            y_train = y_num,
            task = "regression",
            weights = w_vec,
            serializable = TRUE
          ),
          pv
        ))
      },
      .predict = function(task) {
        pv <- self$param_set$get_values(tags = "predict")
        th <- pv$n_threads %||% self$model$model$n_threads %||% tabweave_default_threads()
        fcols <- self$state$feature_names
        if (is.null(fcols) || length(fcols) == 0L) fcols <- self$model$model$feature_names
        newdata <- as.data.frame(task$data(cols = fcols))
        if (self$predict_type == "se") {
          res <- tabweave_predict_se(self$model$model, newdata, n_threads = th)
          return(list(response = as.numeric(res$predictions), se = as.numeric(res$se)))
        }
        preds <- tabweave_predict(self$model$model, newdata, n_threads = th)
        list(response = as.numeric(preds))
      }
    )
  )

  LearnerClassifTabWeave <- R6::R6Class(
    "LearnerClassifTabWeave",
    inherit = mlr3::LearnerClassif,
    public = list(
      initialize = function() {
        param_set <- .tabweave_mlr3_param_set(is_classif = TRUE)
        super$initialize(
          id = "classif.tabweave",
          packages = character(),
          feature_types = c("logical", "integer", "numeric", "factor", "character", "ordered"),
          predict_types = c("response", "prob"),
          param_set = param_set,
          properties = c("twoclass", "multiclass", "missings", "importance", "weights"),
          label = "TabWeave Hybrid Tabular Classification"
        )
      },
      importance = function() {
        if (is.null(self$model)) {
          stop("Learner 'classif.tabweave' has not been trained yet.")
        }
        imp <- self$model$importances
        if (is.null(imp)) {
          fnames <- self$state$feature_names
          imp <- stats::setNames(numeric(length(fnames)), fnames)
        }
        sort(imp, decreasing = TRUE)
      }
    ),
    private = list(
      .train = function(task) {
        pv <- self$param_set$get_values(tags = "train")
        x_df <- as.data.frame(task$data(cols = task$feature_names))
        cnames <- task$class_names
        is_binary <- (length(cnames) == 2L)
        y_use <- if (is_binary) {
          as.numeric(task$truth() == task$positive)
        } else {
          factor(task$truth(), levels = cnames)
        }
        w_vec <- if ("weights_learner" %in% task$properties && !is.null(task$weights_learner)) {
          as.numeric(task$weights_learner$weight)
        } else {
          NULL
        }
        fit <- do.call(tabweave_train, c(
          list(
            X_train = x_df,
            y_train = y_use,
            task = if (is_binary) "binary" else "multiclass",
            num_classes = if (is_binary) 1L else length(cnames),
            weights = w_vec,
            serializable = TRUE
          ),
          pv
        ))
        fit$.class_names <- cnames
        fit$.positive <- if (is_binary) task$positive else NULL
        fit$.negative <- if (is_binary) task$negative else NULL
        fit
      },
      .predict = function(task) {
        pv <- self$param_set$get_values(tags = "predict")
        th <- pv$n_threads %||% self$model$model$n_threads %||% tabweave_default_threads()
        fcols <- self$state$feature_names
        if (is.null(fcols) || length(fcols) == 0L) fcols <- self$model$model$feature_names
        newdata <- as.data.frame(task$data(cols = fcols))
        cnames <- self$model$.class_names
        preds <- tabweave_predict(self$model$model, newdata, n_threads = th)

        if (!is.null(self$model$.positive)) {
          p1 <- pmin(1.0, pmax(0.0, as.numeric(preds)))
          pos <- self$model$.positive
          neg <- self$model$.negative
          if (self$predict_type == "prob") {
            prob <- cbind(p1, 1.0 - p1)
            colnames(prob) <- c(pos, neg)
            prob <- prob[, cnames, drop = FALSE]
            return(list(prob = prob))
          }
          resp <- factor(ifelse(p1 >= 0.5, pos, neg), levels = cnames)
          return(list(response = resp))
        }

        prob <- as.matrix(preds)
        if (is.null(colnames(prob)) || ncol(prob) != length(cnames)) {
          colnames(prob) <- cnames
        }
        prob <- prob[, cnames, drop = FALSE]
        if (self$predict_type == "prob") {
          return(list(prob = prob))
        }
        resp <- factor(cnames[max.col(prob, ties.method = "first")], levels = cnames)
        list(response = resp)
      }
    )
  )
}

register_tabweave_mlr3 <- function() {
  if (!requireNamespace("mlr3", quietly = TRUE)) {
    stop("Package 'mlr3' must be installed to register TabWeave learners.")
  }
  load_tabweave()
  mlr3::mlr_learners$add("regr.tabweave", LearnerRegrTabWeave)
  mlr3::mlr_learners$add("classif.tabweave", LearnerClassifTabWeave)
  invisible(c("regr.tabweave", "classif.tabweave"))
}

tabweave_mlr3_search_space <- function(space = c("mbo", "tabarena")) {
  if (!requireNamespace("paradox", quietly = TRUE)) {
    stop("Package 'paradox' must be installed to construct TabWeave search spaces.")
  }
  space <- match.arg(space)
  if (space == "mbo") {
    return(paradox::ps(
      tree_lr          = paradox::p_dbl(lower = 0.02, upper = 0.14, logscale = TRUE),
      max_depth        = paradox::p_int(lower = 4L, upper = 10L),
      max_leaves       = paradox::p_int(lower = 16L, upper = 128L),
      lambda_level     = paradox::p_dbl(lower = 0.5, upper = 12.0, logscale = TRUE),
      lambda_l1        = paradox::p_dbl(lower = 0.0, upper = 1.5),
      min_split_t2     = paradox::p_dbl(lower = 0.6, upper = 2.5, logscale = TRUE),
      colsample_bynode = paradox::p_dbl(lower = 0.45, upper = 1.0),
      regime_alpha     = paradox::p_dbl(lower = 0.0, upper = 1.0),
      trunk_lr         = paradox::p_dbl(lower = 3e-3, upper = 2.5e-2, logscale = TRUE),
      nn_wd_mult       = paradox::p_dbl(lower = 0.25, upper = 4.0, logscale = TRUE)
    ))
  }
  paradox::ps(
    tree_lr            = paradox::p_dbl(lower = 0.015, upper = 0.12, logscale = TRUE),
    max_depth          = paradox::p_int(lower = 3L, upper = 9L),
    max_leaves         = paradox::p_int(lower = 12L, upper = 128L),
    lambda_level       = paradox::p_dbl(lower = 0.1, upper = 8.0, logscale = TRUE),
    lambda_l1          = paradox::p_dbl(lower = 0.0, upper = 1.5),
    min_split_t2       = paradox::p_dbl(lower = 0.05, upper = 2.5, logscale = TRUE),
    subsample          = paradox::p_dbl(lower = 0.60, upper = 1.0),
    colsample_bynode   = paradox::p_dbl(lower = 0.50, upper = 1.0),
    enable_regime_gain = paradox::p_int(lower = 0L, upper = 1L),
    regime_alpha       = paradox::p_dbl(lower = 0.0, upper = 0.90),
    nystrom_bw_mult    = paradox::p_dbl(lower = 0.5, upper = 2.0, logscale = TRUE),
    smooth_nystrom_mult = paradox::p_fct(levels = c("0", "0.5", "1", "1.5"),
                                         trafo = function(x) as.numeric(x)),
    smooth_lambda_mult = paradox::p_dbl(lower = 0.25, upper = 4.0, logscale = TRUE),
    direct_hidden_dim  = paradox::p_fct(levels = c("128", "192", "256", "384"),
                                        trafo = function(x) as.integer(x)),
    k_pathways         = paradox::p_fct(levels = c("8", "16", "24", "32"),
                                        trafo = function(x) as.integer(x)),
    nn_n_layers        = paradox::p_fct(levels = c("2", "3"),
                                        trafo = function(x) as.integer(x)),
    nn_ple_bins        = paradox::p_fct(levels = c("8", "12", "16", "24"),
                                        trafo = function(x) as.integer(x)),
    nn_label_smoothing = paradox::p_fct(levels = c("-1", "0"),
                                        trafo = function(x) as.numeric(x)),
    nn_use_qnorm       = paradox::p_int(lower = 0L, upper = 1L),
    nn_plr_sigma       = paradox::p_dbl(lower = 0.03, upper = 1.5, logscale = TRUE),
    trunk_lr           = paradox::p_dbl(lower = 1.5e-3, upper = 1.5e-2, logscale = TRUE),
    nn_wd_mult         = paradox::p_dbl(lower = 0.15, upper = 3.0, logscale = TRUE),
    nn_dropout_mult    = paradox::p_dbl(lower = 0.0, upper = 1.2),
    obv_depth          = paradox::p_int(lower = 4L, upper = 7L),
    glt_r_eval         = paradox::p_fct(levels = c("1024", "2048", "4096"),
                                        trafo = function(x) as.integer(x)),
    glt_top_k          = paradox::p_fct(levels = c("32", "64", "96"),
                                        trafo = function(x) as.integer(x)),
    glt_bw_mult        = paradox::p_dbl(lower = 0.5, upper = 2.0, logscale = TRUE),
    glt_lambda_0       = paradox::p_dbl(lower = 0.15, upper = 6.0, logscale = TRUE),
    glt_tangent_dim    = paradox::p_fct(levels = c("0", "4", "8"),
                                        trafo = function(x) as.integer(x)),
    refine_lr_mult     = paradox::p_dbl(lower = 0.5, upper = 2.0, logscale = TRUE)
  )
}

tabweave_mlr3mbo_surrogate <- function(stage = 3L, preset = "fast", n_threads = 1L, ...) {
  if (!requireNamespace("mlr3mbo", quietly = TRUE)) {
    stop("Package 'mlr3mbo' must be installed to construct a TabWeave MBO surrogate.")
  }
  register_tabweave_mlr3()
  learner <- mlr3::lrn(
    "regr.tabweave",
    predict_type = "se",
    surrogate_mode = TRUE,
    stage = as.integer(stage),
    preset = preset,
    n_threads = as.integer(n_threads),
    ...
  )
  mlr3mbo::srlrn(learner)
}

# ---------------------------------------------------------------------------
# Native mlr3 & mlr3mbo integration for Standalone GLT
# ---------------------------------------------------------------------------

.glt_mlr3_param_set <- function(is_classif = FALSE) {
  if (!requireNamespace("paradox", quietly = TRUE)) {
    stop("Package 'paradox' is required for GLT mlr3 integration.")
  }
  args <- list(
    preset = paradox::p_fct(levels = c("balanced", "fast", "best"), default = "balanced", tags = "train"),
    k_folds = paradox::p_int(lower = -1L, upper = 10L, default = -1L, tags = "train"),
    active_folds = paradox::p_int(lower = -1L, upper = 10L, default = -1L, tags = "train"),
    time_limit_sec = paradox::p_dbl(lower = 0.0, default = 0.0, tags = "train"),
    surrogate_mode = paradox::p_lgl(default = FALSE, tags = "train"),
    n_threads = paradox::p_int(lower = 1L, default = tabweave_default_threads(), tags = c("train", "predict", "threads")),
    seed = paradox::p_int(default = 42L, tags = "train"),
    verbose = paradox::p_int(lower = 0L, upper = 3L, default = 0L, tags = "train"),
    n_landmarks = paradox::p_int(lower = -1L, upper = 10000L, default = -1L, tags = "train"),
    top_k = paradox::p_int(lower = -1L, upper = 512L, default = -1L, tags = "train"),
    tangent_dim = paradox::p_int(lower = -1L, upper = 12L, default = -1L, tags = "train"),
    emb_dim = paradox::p_int(lower = -1L, upper = 64L, default = -1L, tags = "train"),
    hidden_dim = paradox::p_int(lower = -1L, upper = 256L, default = -1L, tags = "train"),
    max_steps = paradox::p_int(lower = -1L, upper = 500L, default = -1L, tags = "train"),
    metric_lr = paradox::p_dbl(lower = -1.0, upper = 1.0, default = -1.0, tags = "train"),
    weight_decay = paradox::p_dbl(lower = -1.0, upper = 1.0, default = -1.0, tags = "train"),
    lambda_0 = paradox::p_dbl(lower = -1.0, upper = 100.0, default = -1.0, tags = "train"),
    bw_mult = paradox::p_dbl(lower = -1.0, upper = 10.0, default = -1.0, tags = "train"),
    max_cliffs = paradox::p_int(lower = -1L, upper = 64L, default = -1L, tags = "train"),
    n_heads = paradox::p_int(lower = -1L, upper = 4L, default = -1L, tags = "train"),
    r_eval = paradox::p_int(lower = -1L, upper = 32768L, default = -1L, tags = "train"),
    manifold_max_support = paradox::p_int(lower = -1L, upper = 500000L, default = -1L, tags = "train"),
    use_manifold_index = paradox::p_int(lower = -1L, upper = 1L, default = -1L, tags = "train"),
    cat_cols = paradox::p_uty(default = NULL, tags = "train")
  )
  if (isTRUE(is_classif)) {
    args$use_ts_refinement <- paradox::p_lgl(default = TRUE, tags = "train")
  }
  do.call(paradox::ps, args)
}

if (requireNamespace("mlr3", quietly = TRUE) && requireNamespace("R6", quietly = TRUE)) {
  LearnerRegrGLT <- R6::R6Class(
    "LearnerRegrGLT",
    inherit = mlr3::LearnerRegr,
    public = list(
      initialize = function() {
        super$initialize(
          id = "regr.glt",
          packages = character(),
          feature_types = c("logical", "integer", "numeric", "factor", "character", "ordered"),
          predict_types = c("response", "se"),
          param_set = .glt_mlr3_param_set(is_classif = FALSE),
          properties = c("missings", "importance", "weights"),
          label = "Geodesic Lattice Transport Regression"
        )
      },
      importance = function() {
        if (is.null(self$model)) stop("Learner 'regr.glt' has not been trained yet.")
        imp <- self$model$importances
        if (is.null(imp)) {
          fnames <- self$state$feature_names
          imp <- stats::setNames(numeric(length(fnames)), fnames)
        }
        sort(imp, decreasing = TRUE)
      }
    ),
    private = list(
      .train = function(task) {
        pv <- self$param_set$get_values(tags = "train")
        x_df <- as.data.frame(task$data(cols = task$feature_names))
        y_num <- as.numeric(task$truth())
        w_vec <- if ("weights_learner" %in% task$properties && !is.null(task$weights_learner)) {
          as.numeric(task$weights_learner$weight)
        } else NULL
        do.call(glt_train, c(list(X_train = x_df, y_train = y_num, task = "regression",
                                  weights = w_vec, serializable = TRUE), pv))
      },
      .predict = function(task) {
        pv <- self$param_set$get_values(tags = "predict")
        th <- pv$n_threads %||% self$model$model$n_threads %||% tabweave_default_threads()
        fcols <- self$state$feature_names
        if (is.null(fcols) || length(fcols) == 0L) fcols <- self$model$model$feature_names
        newdata <- as.data.frame(task$data(cols = fcols))
        if (self$predict_type == "se") {
          res <- glt_predict_se(self$model$model, newdata, n_threads = th)
          return(list(response = as.numeric(res$predictions), se = as.numeric(res$se)))
        }
        list(response = as.numeric(glt_predict(self$model$model, newdata, n_threads = th)))
      }
    )
  )

  LearnerClassifGLT <- R6::R6Class(
    "LearnerClassifGLT",
    inherit = mlr3::LearnerClassif,
    public = list(
      initialize = function() {
        super$initialize(
          id = "classif.glt",
          packages = character(),
          feature_types = c("logical", "integer", "numeric", "factor", "character", "ordered"),
          predict_types = c("response", "prob"),
          param_set = .glt_mlr3_param_set(is_classif = TRUE),
          properties = c("twoclass", "multiclass", "missings", "importance", "weights"),
          label = "Geodesic Lattice Transport Classification"
        )
      },
      importance = function() {
        if (is.null(self$model)) stop("Learner 'classif.glt' has not been trained yet.")
        imp <- self$model$importances
        if (is.null(imp)) {
          fnames <- self$state$feature_names
          imp <- stats::setNames(numeric(length(fnames)), fnames)
        }
        sort(imp, decreasing = TRUE)
      }
    ),
    private = list(
      .train = function(task) {
        pv <- self$param_set$get_values(tags = "train")
        x_df <- as.data.frame(task$data(cols = task$feature_names))
        y_fac <- task$truth()
        w_vec <- if ("weights_learner" %in% task$properties && !is.null(task$weights_learner)) {
          as.numeric(task$weights_learner$weight)
        } else NULL
        is_binary <- ("twoclass" %in% task$properties)
        task_str <- if (is_binary) "binary" else "multiclass"
        y_pass <- if (is_binary) factor(ifelse(as.character(y_fac) == task$positive, task$positive, task$negative),
                                        levels = c(task$negative, task$positive)) else y_fac
        fit <- do.call(glt_train, c(list(X_train = x_df, y_train = y_pass, task = task_str,
                                         num_classes = if (is_binary) 1L else length(task$class_names),
                                         weights = w_vec, serializable = TRUE), pv))
        fit$.class_names <- task$class_names
        fit$.positive <- if (is_binary) task$positive else NULL
        fit$.negative <- if (is_binary) task$negative else NULL
        fit
      },
      .predict = function(task) {
        pv <- self$param_set$get_values(tags = "predict")
        th <- pv$n_threads %||% self$model$model$n_threads %||% tabweave_default_threads()
        fcols <- self$state$feature_names
        if (is.null(fcols) || length(fcols) == 0L) fcols <- self$model$model$feature_names
        newdata <- as.data.frame(task$data(cols = fcols))
        cnames <- self$model$.class_names
        preds <- glt_predict(self$model$model, newdata, n_threads = th)
        if (!is.null(self$model$.positive)) {
          p1 <- pmin(1.0, pmax(0.0, as.numeric(preds)))
          pos <- self$model$.positive; neg <- self$model$.negative
          if (self$predict_type == "prob") {
            prob <- cbind(p1, 1.0 - p1); colnames(prob) <- c(pos, neg)
            return(list(prob = prob[, cnames, drop = FALSE]))
          }
          return(list(response = factor(ifelse(p1 >= 0.5, pos, neg), levels = cnames)))
        }
        prob <- as.matrix(preds)
        if (is.null(colnames(prob)) || ncol(prob) != length(cnames)) colnames(prob) <- cnames
        prob <- prob[, cnames, drop = FALSE]
        if (self$predict_type == "prob") return(list(prob = prob))
        list(response = factor(cnames[max.col(prob, ties.method = "first")], levels = cnames))
      }
    )
  )
}

register_glt_mlr3 <- function() {
  if (!requireNamespace("mlr3", quietly = TRUE)) {
    stop("Package 'mlr3' must be installed to register GLT learners.")
  }
  load_tabweave()
  mlr3::mlr_learners$add("regr.glt", LearnerRegrGLT)
  mlr3::mlr_learners$add("classif.glt", LearnerClassifGLT)
  invisible(c("regr.glt", "classif.glt"))
}

glt_mlr3_search_space <- function(space = c("mbo", "tabarena")) {
  if (!requireNamespace("paradox", quietly = TRUE)) {
    stop("Package 'paradox' must be installed to construct GLT search spaces.")
  }
  space <- match.arg(space)
  if (space == "mbo") {
    return(paradox::ps(
      top_k       = paradox::p_int(lower = 24L, upper = 128L),
      tangent_dim = paradox::p_int(lower = 0L, upper = 8L),
      emb_dim     = paradox::p_int(lower = 4L, upper = 24L),
      hidden_dim  = paradox::p_int(lower = 16L, upper = 64L),
      metric_lr   = paradox::p_dbl(lower = 8e-3, upper = 8e-2, logscale = TRUE),
      lambda_0    = paradox::p_dbl(lower = 0.05, upper = 2.0, logscale = TRUE),
      bw_mult     = paradox::p_dbl(lower = 0.5, upper = 2.0, logscale = TRUE),
      max_cliffs  = paradox::p_int(lower = 4L, upper = 32L)
    ))
  }
  paradox::ps(
    top_k        = paradox::p_int(lower = 24L, upper = 128L),
    tangent_dim  = paradox::p_int(lower = 0L, upper = 8L),
    emb_dim      = paradox::p_int(lower = 4L, upper = 24L),
    hidden_dim   = paradox::p_int(lower = 16L, upper = 64L),
    metric_lr    = paradox::p_dbl(lower = 8e-3, upper = 8e-2, logscale = TRUE),
    weight_decay = paradox::p_dbl(lower = 1e-5, upper = 1e-2, logscale = TRUE),
    lambda_0     = paradox::p_dbl(lower = 0.05, upper = 2.0, logscale = TRUE),
    bw_mult      = paradox::p_dbl(lower = 0.5, upper = 2.0, logscale = TRUE),
    max_cliffs   = paradox::p_int(lower = 4L, upper = 32L),
    n_heads      = paradox::p_int(lower = 1L, upper = 3L),
    r_eval       = paradox::p_fct(levels = c("1024", "2048", "4096"),
                                  trafo = function(x) as.integer(x)),
    use_manifold_index = paradox::p_int(lower = 0L, upper = 1L)
  )
}

glt_mlr3mbo_surrogate <- function(preset = "fast", n_threads = 1L, ...) {
  if (!requireNamespace("mlr3mbo", quietly = TRUE)) {
    stop("Package 'mlr3mbo' must be installed to construct a GLT MBO surrogate.")
  }
  register_glt_mlr3()
  learner <- mlr3::lrn(
    "regr.glt",
    predict_type = "se",
    surrogate_mode = TRUE,
    preset = preset,
    n_threads = as.integer(n_threads),
    ...
  )
  mlr3mbo::srlrn(learner)
}

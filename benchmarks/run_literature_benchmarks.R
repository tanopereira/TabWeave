suppressPackageStartupMessages({
  library(data.table)
  library(xgboost)
  library(lightgbm)
  library(ranger)
})

.find_repo_root <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) >= 1L) {
    cand <- normalizePath(file.path(dirname(sub("^--file=", "", file_arg[1L])), ".."), mustWork = FALSE)
    if (file.exists(file.path(cand, "bindings", "r", "tabweave.R"))) return(cand)
  }
  for (cand in c(".", "..", Sys.getenv("TABWEAVE_ROOT", unset = ""))) {
    if (nzchar(cand) && file.exists(file.path(cand, "bindings", "r", "tabweave.R"))) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }
  stop("Cannot locate TabWeave repository root for benchmarks.")
}

.BENCH_REPO_ROOT <- .find_repo_root()
source(file.path(.BENCH_REPO_ROOT, "bindings", "r", "tabweave.R"))

calc_rmse <- function(y, p) sqrt(mean((y - p)^2))
calc_r2 <- function(y, p) {
  sst <- sum((y - mean(y))^2)
  if (sst < 1e-18) return(0.0)
  1.0 - sum((y - p)^2) / sst
}
calc_logloss <- function(y, p) {
  p <- pmin(pmax(p, 1e-15), 1.0 - 1e-15)
  -mean(y * log(p) + (1.0 - y) * log(1.0 - p))
}
calc_auc <- function(y, s) {
  pos <- y > 0.5
  n1 <- as.numeric(sum(pos))
  n0 <- as.numeric(length(y)) - n1
  if (n1 == 0 || n0 == 0 || !any(is.finite(s))) return(0.5)
  s_clean <- ifelse(is.finite(s), s, min(s[is.finite(s)]) - 1.0)
  r <- rank(s_clean, ties.method = "average")
  (sum(r[pos]) - 0.5 * n1 * (n1 + 1.0)) / (n1 * n0)
}
calc_multiclass_logloss <- function(y, probs) {
  n <- length(y)
  idx <- cbind(seq_len(n), as.integer(round(y)) + 1L)
  p <- pmin(pmax(probs[idx], 1e-15), 1.0)
  -mean(log(p))
}
calc_accuracy <- function(y, probs) {
  pred <- max.col(probs, ties.method = "first") - 1L
  mean(pred == as.integer(round(y)))
}

make_val_split <- function(y_tr, task_id, frac = 0.15) {
  n <- length(y_tr)
  if (n < 2L) return(list(tr = seq_len(n), va = seq_len(n)))
  if (task_id == 0L) {
    n_va <- min(n - 1L, max(1L, min(10L, floor(0.5 * n)), floor(frac * n)))
    va_idx <- sample(seq_len(n), n_va)
  } else {
    va_idx <- unlist(lapply(unique(y_tr), function(c) {
      ci <- which(y_tr == c)
      if (length(ci) <= 1L) return(integer(0))
      sample(ci, max(1L, min(length(ci) - 1L, floor(frac * length(ci)))))
    }))
    if (length(va_idx) == 0L) va_idx <- sample(seq_len(n), 1L)
    if (length(va_idx) >= n) va_idx <- va_idx[seq_len(n - 1L)]
  }
  list(tr = setdiff(seq_len(n), va_idx), va = va_idx)
}

impute_fold_na <- function(X_tr, X_te) {
  has_na <- any(!is.finite(X_tr)) || any(!is.finite(X_te))
  if (!has_na) return(list(X_tr = X_tr, X_te = X_te))
  tr_miss_cols <- which(colSums(!is.finite(X_tr)) > 0L)
  all_miss_cols <- which(colSums(!is.finite(X_tr)) > 0L | colSums(!is.finite(X_te)) > 0L)
  if (length(tr_miss_cols) > 0L) {
    ind_tr <- matrix(0.0, nrow = nrow(X_tr), ncol = length(tr_miss_cols))
    ind_te <- matrix(0.0, nrow = nrow(X_te), ncol = length(tr_miss_cols))
    for (k in seq_along(tr_miss_cols)) {
      j <- tr_miss_cols[k]
      ind_tr[!is.finite(X_tr[, j]), k] <- 1.0
      ind_te[!is.finite(X_te[, j]), k] <- 1.0
    }
  }
  for (j in all_miss_cols) {
    fin <- is.finite(X_tr[, j])
    med <- if (any(fin)) median(X_tr[fin, j]) else 0.0
    if (any(!fin)) X_tr[!fin, j] <- med
    fin_te <- is.finite(X_te[, j])
    if (any(!fin_te)) X_te[!fin_te, j] <- med
  }
  if (length(tr_miss_cols) > 0L) {
    return(list(X_tr = cbind(X_tr, ind_tr), X_te = cbind(X_te, ind_te)))
  }
  list(X_tr = X_tr, X_te = X_te)
}

run_xgb_fold <- function(X_tr, y_tr, X_te, task_id, num_classes, seed = 42L) {
  set.seed(seed)
  n <- nrow(X_tr)
  sp <- make_val_split(y_tr, task_id, 0.15)
  dtr <- xgb.DMatrix(X_tr[sp$tr, , drop = FALSE], label = y_tr[sp$tr], missing = NA)
  dva <- xgb.DMatrix(X_tr[sp$va, , drop = FALSE], label = y_tr[sp$va], missing = NA)
  dte <- xgb.DMatrix(X_te, missing = NA)

  params <- list(
    max_depth = if (n < 500L) 3L else if (n >= 15000L) 6L else 5L,
    eta = 0.05,
    subsample = 0.85,
    colsample_bytree = 0.85,
    min_child_weight = if (n < 500L) 3.0 else 1.0,
    nthread = 4L
  )
  if (task_id == 0L) {
    params$objective <- "reg:squarederror"
    params$eval_metric <- "rmse"
  } else if (task_id == 1L) {
    params$objective <- "binary:logistic"
    params$eval_metric <- "logloss"
  } else {
    params$objective <- "multi:softprob"
    params$num_class <- as.integer(num_classes)
    params$eval_metric <- "mlogloss"
  }

  m <- xgb.train(
    params = params,
    data = dtr,
    nrounds = 600L,
    evals = list(val = dva),
    early_stopping_rounds = 35L,
    verbose = 0L
  )
  predict(m, dte)
}

run_lgb_fold <- function(X_tr, y_tr, X_te, task_id, num_classes, seed = 42L) {
  set.seed(seed)
  n <- nrow(X_tr)
  sp <- make_val_split(y_tr, task_id, 0.15)
  dtr <- lgb.Dataset(X_tr[sp$tr, , drop = FALSE], label = y_tr[sp$tr])
  dva <- lgb.Dataset.create.valid(dtr, X_tr[sp$va, , drop = FALSE], label = y_tr[sp$va])

  params <- list(
    learning_rate = 0.05,
    num_leaves = if (n < 500L) 15L else if (n >= 15000L) 63L else 31L,
    min_data_in_leaf = if (n < 500L) 10L else 15L,
    feature_fraction = 0.85,
    bagging_fraction = 0.85,
    bagging_freq = 1L,
    num_threads = 4L,
    verbose = -1L
  )
  if (task_id == 0L) {
    params$objective <- "regression"
    params$metric <- "rmse"
  } else if (task_id == 1L) {
    params$objective <- "binary"
    params$metric <- "binary_logloss"
  } else {
    params$objective <- "multiclass"
    params$num_class <- as.integer(num_classes)
    params$metric <- "multi_logloss"
  }

  m <- lgb.train(
    params = params,
    data = dtr,
    nrounds = 600L,
    valids = list(val = dva),
    early_stopping_rounds = 35L,
    verbose = -1L
  )
  predict(m, X_te)
}

run_ranger_fold <- function(X_tr, y_tr, X_te, task_id, num_classes, seed = 42L) {
  imp <- impute_fold_na(X_tr, X_te)
  X_tr <- imp$X_tr
  X_te <- imp$X_te

  df_tr <- as.data.frame(X_tr)
  colnames(df_tr) <- paste0("x", seq_len(ncol(df_tr)))
  df_te <- as.data.frame(X_te)
  colnames(df_te) <- colnames(df_tr)
  ntrees <- if (nrow(X_tr) >= 30000L) 200L else 300L

  if (task_id == 0L) {
    df_tr$target <- y_tr
    m <- ranger(target ~ ., data = df_tr, num.trees = ntrees, num.threads = 4L, seed = seed)
    return(predict(m, data = df_te)$predictions)
  } else if (task_id == 1L) {
    df_tr$target <- factor(ifelse(y_tr > 0.5, "1", "0"), levels = c("0", "1"))
    m <- ranger(target ~ ., data = df_tr, num.trees = ntrees, probability = TRUE, num.threads = 4L, seed = seed)
    p <- predict(m, data = df_te)$predictions
    return(p[, "1"])
  } else {
    lv <- as.character(seq_len(num_classes) - 1L)
    df_tr$target <- factor(as.character(as.integer(round(y_tr))), levels = lv)
    m <- ranger(target ~ ., data = df_tr, num.trees = ntrees, probability = TRUE, num.threads = 4L, seed = seed)
    p <- predict(m, data = df_te)$predictions
    return(p[, lv, drop = FALSE])
  }
}

run_realmlp_fold <- function(X_tr, y_tr, X_te, task_id, num_classes, seed = 42L) {
  set.seed(seed)
  n <- nrow(X_tr)
  imp <- impute_fold_na(X_tr, X_te)
  X_tr_i <- imp$X_tr
  X_te_i <- imp$X_te

  sp <- make_val_split(y_tr, task_id, 0.15)
  task_evo <- if (task_id == 0L) "regression" else if (task_id == 1L) "classification" else "multiclass"
  n_ep <- if (n > 25000L) 45L else 64L
  bs <- if (n > 15000L) 256L else 128L
  h_dim <- if (n < 600L) 64L else 128L

  fit <- evoFE:::rcpp_realmlp_train(
    x_train = X_tr_i[sp$tr, , drop = FALSE],
    y_train = as.numeric(y_tr[sp$tr]),
    x_val = X_tr_i[sp$va, , drop = FALSE],
    y_val = as.numeric(y_tr[sp$va]),
    task = task_evo,
    n_epochs = as.integer(n_ep),
    batch_size = as.integer(bs),
    early_stopping_rounds = 10L,
    seed = as.integer(seed),
    num_classes = as.integer(if (task_id == 2L) num_classes else 0L),
    threads = 4L,
    hidden_dim = as.integer(h_dim),
    compute_importances = FALSE
  )
  preds <- evoFE:::rcpp_realmlp_predict(fit$model_state, X_te_i, threads = 4L)
  if (task_id == 2L) as.matrix(preds) else as.numeric(preds)
}

run_tabm_fold <- function(X_tr, y_tr, X_te, task_id, num_classes, seed = 42L) {
  set.seed(seed)
  n <- nrow(X_tr)
  imp <- impute_fold_na(X_tr, X_te)
  X_tr_i <- imp$X_tr
  X_te_i <- imp$X_te

  sp <- make_val_split(y_tr, task_id, 0.15)
  task_evo <- if (task_id == 0L) "regression" else if (task_id == 1L) "classification" else "multiclass"
  n_ep <- if (n > 25000L) 45L else 64L
  bs <- if (n > 15000L) 256L else 128L
  d_blk <- if (n < 600L) 64L else 128L
  n_bins <- as.integer(min(48L, max(8L, floor(n / 20L))))

  fit <- evoFE:::rcpp_tabm_train(
    x_train = X_tr_i[sp$tr, , drop = FALSE],
    y_train = as.numeric(y_tr[sp$tr]),
    x_val = X_tr_i[sp$va, , drop = FALSE],
    y_val = as.numeric(y_tr[sp$va]),
    task = task_evo,
    n_epochs = as.integer(n_ep),
    batch_size = as.integer(bs),
    early_stopping_rounds = 10L,
    seed = as.integer(seed),
    num_classes = as.integer(if (task_id == 2L) num_classes else 0L),
    threads = 4L,
    k_ensemble = 8L,
    d_block = as.integer(d_blk),
    n_blocks = 2L,
    num_emb = "pwl",
    n_bins = n_bins,
    d_embedding = 8L,
    compute_importances = FALSE
  )
  preds <- evoFE:::rcpp_tabm_predict(fit$model_state, X_te_i, threads = 4L)
  if (task_id == 2L) as.matrix(preds) else as.numeric(preds)
}

run_benchmarks <- function(tier_filter = NULL, only_tabweave_cls = FALSE, only_tabweave = FALSE) {
  load_tabweave()
  repo_root <- .get_tabweave_dir()
  manifest <- fread(file.path(repo_root, "benchmarks", "data", "manifest.csv"))
  if (!is.null(tier_filter) && nzchar(tier_filter)) {
    manifest <- manifest[tier == tier_filter]
  }

  models <- if (isTRUE(only_tabweave_cls) || isTRUE(only_tabweave)) {
    c("TabWeave_v0.1", "TabWeave_v0.2", "TabWeave_v0.3", "TabWeave_v0.4", "TabWeave_v0.5")
  } else {
    c("XGBoost", "LightGBM", "Ranger", "RealMLP", "TabM",
      "TabWeave_v0.1", "TabWeave_v0.2", "TabWeave_v0.3", "TabWeave_v0.4", "TabWeave_v0.5")
  }

  all_results <- list()

  for (row_i in seq_len(nrow(manifest))) {
    ds_name <- manifest$name[row_i]
    ds_tier <- if ("tier" %in% names(manifest)) as.character(manifest$tier[row_i]) else "standard"
    task_id <- as.integer(manifest$task[row_i])
    if (isTRUE(only_tabweave_cls) && task_id == 0L) next
    num_classes <- as.integer(manifest$num_classes[row_i])
    csv_path <- manifest$csv_path[row_i]
    if (!file.exists(csv_path)) {
      csv_path <- file.path(repo_root, csv_path)
    }

    dt <- fread(csv_path, na.strings = c("NA", "NaN", ""))
    feat_cols <- setdiff(names(dt), c("target", "fold"))
    X <- as.matrix(dt[, ..feat_cols])
    storage.mode(X) <- "double"
    y <- as.numeric(dt$target)
    folds <- as.integer(dt$fold)
    n <- nrow(X)
    out_dim <- if (task_id == 2L) num_classes else 1L
    task_str <- if (task_id == 0L) "regression" else if (task_id == 1L) "binary" else "multiclass"

    cat(sprintf("\n[%d/%d] %s [%s] (N=%d, D=%d, task=%s, NA=%.2f%%)\n",
                row_i, nrow(manifest), ds_name, ds_tier, n, ncol(X), task_str, 100 * mean(!is.finite(X))))
    flush.console()

    for (m_name in models) {
      oof <- if (out_dim == 1L) numeric(n) else matrix(0.0, nrow = n, ncol = out_dim)
      t0 <- proc.time()[["elapsed"]]

      for (f in sort(unique(folds))) {
        te_idx <- which(folds == f)
        tr_idx <- which(folds != f)
        X_tr <- X[tr_idx, , drop = FALSE]
        y_tr <- y[tr_idx]
        X_te <- X[te_idx, , drop = FALSE]

        preds <- if (m_name == "XGBoost") {
          run_xgb_fold(X_tr, y_tr, X_te, task_id, num_classes, seed = 42L + f)
        } else if (m_name == "LightGBM") {
          run_lgb_fold(X_tr, y_tr, X_te, task_id, num_classes, seed = 42L + f)
        } else if (m_name == "Ranger") {
          run_ranger_fold(X_tr, y_tr, X_te, task_id, num_classes, seed = 42L + f)
        } else if (m_name == "RealMLP") {
          run_realmlp_fold(X_tr, y_tr, X_te, task_id, num_classes, seed = 42L + f)
        } else if (m_name == "TabM") {
          run_tabm_fold(X_tr, y_tr, X_te, task_id, num_classes, seed = 42L + f)
        } else {
          st <- as.integer(sub("TabWeave_v0\\.", "", m_name))
          tabweave_fit_predict(X_tr, y_tr, X_te, task = task_str, stage = st,
                               num_classes = num_classes, n_threads = 4L, seed = 42L + f,
                               metric = if (task_id == 0L) "rmse" else "ts_refinement")
        }

        if (out_dim == 1L) {
          oof[te_idx] <- as.numeric(preds)
        } else {
          oof[te_idx, ] <- as.matrix(preds)
        }
      }

      elapsed <- proc.time()[["elapsed"]] - t0

      if (task_id == 0L) {
        m1 <- calc_rmse(y, oof)
        m2 <- calc_r2(y, oof)
        m1_name <- "RMSE"; m2_name <- "R2"
      } else if (task_id == 1L) {
        m1 <- calc_logloss(y, oof)
        m2 <- calc_auc(y, oof)
        m1_name <- "LogLoss"; m2_name <- "AUC"
      } else {
        m1 <- calc_multiclass_logloss(y, oof)
        m2 <- calc_accuracy(y, oof)
        m1_name <- "MultiLogLoss"; m2_name <- "Accuracy"
      }

      cat(sprintf("  %-12s | %s=%9.4f | %s=%7.4f | %.2fs\n",
                  m_name, m1_name, m1, m2_name, m2, elapsed))
      flush.console()

      all_results[[length(all_results) + 1L]] <- data.frame(
        dataset = ds_name,
        tier = ds_tier,
        task = task_str,
        n = n,
        d = ncol(X),
        model = m_name,
        primary_metric = m1_name,
        primary_val = m1,
        secondary_metric = m2_name,
        secondary_val = m2,
        time_sec = elapsed,
        stringsAsFactors = FALSE
      )
    }
  }

  new_df <- rbindlist(all_results)
  csv_out <- file.path(repo_root, "benchmarks", "results_5fold.csv")
  if ((isTRUE(only_tabweave_cls) || isTRUE(only_tabweave)) && file.exists(csv_out)) {
    old_df <- fread(csv_out)
    old_df[, model := sub("^XGMLP_v0\\.", "TabWeave_v0.", model)]
    keep_old <- old_df[!(dataset %in% unique(new_df$dataset) & model %in% unique(new_df$model))]
    res_df <- rbindlist(list(keep_old, new_df), use.names = TRUE, fill = TRUE)
    ds_ord <- manifest$name
    mod_ord <- c("XGBoost", "LightGBM", "Ranger", "RealMLP", "TabM",
                 "TabWeave_v0.1", "TabWeave_v0.2", "TabWeave_v0.3", "TabWeave_v0.4", "TabWeave_v0.5")
    res_df[, ds_f := factor(dataset, levels = ds_ord)]
    res_df[, mod_f := factor(model, levels = mod_ord)]
    setorder(res_df, ds_f, mod_f)
    res_df[, c("ds_f", "mod_f") := NULL]
  } else {
    res_df <- new_df
  }
  fwrite(res_df, csv_out)
  write_benchmarks_md(res_df)
  invisible(res_df)
}

format_metric_table <- function(res_df, ds_list, models, use_secondary = FALSE) {
  hdr <- paste0("| Dataset | N | D | Task | Metric | ", paste(models, collapse = " | "), " |")
  sep <- paste0("|---|---:|---:|---|---|", paste(rep("---:", length(models)), collapse = "|"), "|")
  out <- c(hdr, sep)

  for (ds in ds_list) {
    sub <- res_df[dataset == ds]
    if (nrow(sub) == 0L) next
    pm <- if (use_secondary) sub$secondary_metric[1] else sub$primary_metric[1]
    tk <- sub$task[1]
    nv <- sub$n[1]
    dv <- sub$d[1]
    vals <- sapply(models, function(m) {
      r <- sub[model == m]
      if (nrow(r) == 0L) NA_real_ else if (use_secondary) r$secondary_val[1] else r$primary_val[1]
    })
    best_i <- if (use_secondary) which.max(vals) else which.min(vals)
    fmt_vals <- sapply(seq_along(vals), function(i) {
      if (!is.finite(vals[i])) return("NA")
      s <- sprintf("%.4f", vals[i])
      if (length(best_i) > 0L && i == best_i) paste0("**", s, "**") else s
    })
    out <- c(out, paste0("| ", ds, " | ", nv, " | ", dv, " | ", tk, " | ", pm, " | ",
                         paste(fmt_vals, collapse = " | "), " |"))
  }
  out
}

compute_rank_summary <- function(res_df, ds_list, compare_models) {
  ranks_pri <- matrix(NA_real_, nrow = length(ds_list), ncol = length(compare_models),
                      dimnames = list(ds_list, compare_models))
  ranks_sec <- matrix(NA_real_, nrow = length(ds_list), ncol = length(compare_models),
                      dimnames = list(ds_list, compare_models))
  for (i in seq_along(ds_list)) {
    sub <- res_df[dataset == ds_list[i] & model %in% compare_models]
    if (nrow(sub) != length(compare_models)) next
    vp <- sapply(compare_models, function(m) sub[model == m]$primary_val[1])
    vs <- sapply(compare_models, function(m) sub[model == m]$secondary_val[1])
    ranks_pri[i, ] <- rank(vp, ties.method = "average")
    ranks_sec[i, ] <- rank(-vs, ties.method = "average")
  }
  data.frame(
    model = compare_models,
    avg_primary_rank = round(colMeans(ranks_pri, na.rm = TRUE), 2),
    avg_secondary_rank = round(colMeans(ranks_sec, na.rm = TRUE), 2),
    wins_primary = colSums(ranks_pri == 1, na.rm = TRUE),
    stringsAsFactors = FALSE
  )
}

write_benchmarks_md <- function(res_df) {
  all_models <- c("XGBoost", "LightGBM", "Ranger", "RealMLP", "TabM",
                  "TabWeave_v0.1", "TabWeave_v0.2", "TabWeave_v0.3", "TabWeave_v0.4", "TabWeave_v0.5")
  head_to_head <- c("XGBoost", "LightGBM", "Ranger", "RealMLP", "TabM", "TabWeave_v0.5")

  datasets <- unique(res_df$dataset)
  large_ds <- unique(res_df[tier == "large"]$dataset)

  lines <- c(
    "# TabWeave Literature Benchmarks & Model Progression (5-Fold CV)",
    "",
    sprintf("Generated: %s", format(Sys.time(), "%Y-%m-%d %H:%M:%S")),
    "",
    "All models are evaluated on identical stratified/quantile-stratified 5-fold cross-validation splits across 16 benchmark datasets (`8` larger datasets with $N \\in [4\\,601, 58\\,000]$ and `8` classic/synthetic datasets with $N \\in [208, 3\\,000]$).",
    "",
    "Baselines include gradient boosted trees (`XGBoost`, `LightGBM`), random forests (`Ranger`), and modern tabular neural networks (`RealMLP` and `TabM` via `evoFE`). `TabWeave` classification runs use TS-Refinement for out-of-fold early stopping, model selection, and final temperature calibration.",
    "",
    "## Ablation Presets (Step-by-Step Progression)",
    "- `TabWeave_v0.1`: Smooth baseline only (`SmoothBase`: cross-validated Ridge / logistic regression over splines, hinges, waves, and feature pairs).",
    "- `TabWeave_v0.2`: `v0.1` + plain histogram gradient boosted trees (constant leaf values, used as a clean baseline against `v0.3`).",
    "- `TabWeave_v0.3`: `v0.1` + slope-aware decision trees (`SlopeTrees`, tilted linear leaves + automatic residual vs. direct tree blend).",
    "- `TabWeave_v0.4`: `v0.3` + cross-fitted residual neural network (`ResidualMLP` with quantile bin encodings and tree context modulation).",
    "- `TabWeave_v0.5`: Full `TabWeave` (`v0.4` + shallow symmetric refinement tables, neural-context residual trees, and out-of-fold ensemble blending + TS-Refinement calibration).",
    ""
  )

  if (length(large_ds) > 0L) {
    lines <- c(
      lines,
      "## Large-Scale Dataset Head-to-Head Comparison (N >= 4,500)",
      "",
      "### Primary Metric (lower is better — RMSE / LogLoss / MultiLogLoss)",
      "",
      format_metric_table(res_df, large_ds, head_to_head, use_secondary = FALSE),
      "",
      "### Secondary Metric (higher is better — R2 / ROC-AUC / Accuracy)",
      "",
      format_metric_table(res_df, large_ds, head_to_head, use_secondary = TRUE),
      ""
    )
  }

  # Average Rank Summary across Final Models
  rk_all <- compute_rank_summary(res_df, datasets, head_to_head)
  rk_all <- rk_all[order(rk_all$avg_primary_rank), ]
  rk_large <- if (length(large_ds) > 0L) compute_rank_summary(res_df, large_ds, head_to_head) else NULL

  lines <- c(
    lines,
    "## Average Rank Summary (Head-to-Head Final Models, Lower Rank = Better)",
    "",
    "| Model | All-16 Primary Rank | All-16 Secondary Rank | All-16 Wins | Large-Tier Primary Rank | Large-Tier Wins |",
    "|---|---:|---:|---:|---:|---:|"
  )
  for (i in seq_len(nrow(rk_all))) {
    m <- rk_all$model[i]
    lr_pri <- if (!is.null(rk_large)) sprintf("%.2f", rk_large[rk_large$model == m, ]$avg_primary_rank[1]) else "-"
    lr_win <- if (!is.null(rk_large)) as.character(rk_large[rk_large$model == m, ]$wins_primary[1]) else "-"
    lines <- c(lines, sprintf("| %s | %.2f | %.2f | %d | %s | %s |",
                              m, rk_all$avg_primary_rank[i], rk_all$avg_secondary_rank[i],
                              rk_all$wins_primary[i], lr_pri, lr_win))
  }

  lines <- c(
    lines,
    "",
    "## Complete 16-Dataset Primary Metrics & Ablation Evolution (lower is better)",
    "",
    format_metric_table(res_df, datasets, all_models, use_secondary = FALSE),
    "",
    "## Complete 16-Dataset Secondary Metrics & Ablation Evolution (higher is better)",
    "",
    format_metric_table(res_df, datasets, all_models, use_secondary = TRUE),
    "",
    "## Wall-Clock Time (5-Fold Total Seconds)",
    "",
    paste0("| Dataset | N | D | ", paste(all_models, collapse = " | "), " |"),
    paste0("|---|---:|---:|", paste(rep("---:", length(all_models)), collapse = "|"), "|")
  )

  for (ds in datasets) {
    sub <- res_df[dataset == ds]
    nv <- sub$n[1]
    dv <- sub$d[1]
    vals <- sapply(all_models, function(m) {
      r <- sub[model == m]
      if (nrow(r) == 0L) "-" else sprintf("%.2fs", r$time_sec[1])
    })
    lines <- c(lines, paste0("| ", ds, " | ", nv, " | ", dv, " | ", paste(vals, collapse = " | "), " |"))
  }

  writeLines(lines, file.path(.get_tabweave_dir(), "BENCHMARKS.md"))
}

if (sys.nframe() == 0L) {
  run_benchmarks()
}

suppressPackageStartupMessages({
  library(mlbench)
  library(mlr3)
  library(ggplot2)
  library(survival)
})

.find_bench_repo_root <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) >= 1L) {
    return(normalizePath(file.path(dirname(sub("^--file=", "", file_arg[1L])), ".."), mustWork = FALSE))
  }
  if (file.exists("include/tabweave/c_api.h")) return(normalizePath(".", mustWork = FALSE))
  if (file.exists("../include/tabweave/c_api.h")) return(normalizePath("..", mustWork = FALSE))
  normalizePath(".", mustWork = FALSE)
}

prepare_all_datasets <- function(out_dir = file.path(.find_bench_repo_root(), "benchmarks", "data"), seed = 42L) {
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  set.seed(seed)

  encode_features <- function(df) {
    cols <- list()
    for (nm in names(df)) {
      v <- df[[nm]]
      if (is.numeric(v) || is.integer(v)) {
        cols[[nm]] <- as.numeric(v)
      } else if (is.logical(v)) {
        cols[[nm]] <- as.numeric(v)
      } else if (is.factor(v) || is.character(v)) {
        fv <- as.factor(v)
        lv <- levels(fv)
        if (length(lv) <= 2L) {
          cols[[nm]] <- ifelse(is.na(fv), NA_real_, as.numeric(fv) - 1.0)
        } else {
          for (k in seq_along(lv)) {
            cname <- paste0(nm, "_", make.names(lv[k]))
            cols[[cname]] <- ifelse(is.na(fv), NA_real_, ifelse(as.integer(fv) == k, 1.0, 0.0))
          }
        }
      }
    }
    as.matrix(as.data.frame(cols, check.names = FALSE))
  }

  make_folds <- function(y, task_type, k = 5L) {
    n <- length(y)
    folds <- integer(n)
    if (task_type == 0L) {
      # Empirical quantile-stratified 5-fold assignment
      ord <- order(y, runif(n))
      blocks <- ceiling(seq_len(n) / k)
      for (b in unique(blocks)) {
        idx <- ord[blocks == b]
        folds[idx] <- sample(seq_len(k), length(idx))
      }
    } else {
      # Class-stratified 5-fold assignment
      for (cls in unique(y)) {
        idx <- sample(which(y == cls))
        folds[idx] <- rep(seq_len(k), length.out = length(idx))
      }
    }
    folds
  }

  save_dataset <- function(name, X, y, task_type, num_classes = 1L) {
    folds <- make_folds(y, task_type, 5L)
    df <- as.data.frame(X)
    colnames(df) <- paste0("f", seq_len(ncol(X)) - 1L)
    df$target <- as.numeric(y)
    df$fold <- as.integer(folds)
    csv_file <- paste0(name, ".csv")
    csv_path <- file.path(out_dir, csv_file)
    write.csv(df, csv_path, row.names = FALSE, na = "NA")
    list(
      name = name,
      tier = if (nrow(X) >= 4500L) "large" else "standard",
      n = nrow(X),
      d = ncol(X),
      task = task_type,
      num_classes = num_classes,
      na_rate = mean(is.na(X)),
      csv_path = file.path("benchmarks", "data", csv_file)
    )
  }

  datasets <- list()

  # === LARGE-SCALE BENCHMARK TIER (N >= 4,500) ===

  # 1. Shuttle (mlbench) — N=58000, D=9, binary (Rad.Flow vs rest)
  data("Shuttle", package = "mlbench", envir = environment())
  y_sh <- ifelse(as.character(Shuttle$Class) == "Rad.Flow", 1.0, 0.0)
  X_sh <- encode_features(Shuttle[, setdiff(names(Shuttle), "Class"), drop = FALSE])
  datasets[["shuttle"]] <- save_dataset("shuttle", X_sh, y_sh, 1L)

  # 2. Diamonds (ggplot2) — N=53940, regression on price
  data("diamonds", package = "ggplot2", envir = environment())
  diam_df <- as.data.frame(diamonds)
  y_dia <- as.numeric(diam_df$price)
  X_dia <- encode_features(diam_df[, setdiff(names(diam_df), "price"), drop = FALSE])
  datasets[["diamonds"]] <- save_dataset("diamonds", X_dia, y_dia, 0L)

  # 3. California Housing (mlr3) — N=20640, D=13, regression
  t_cal <- mlr3::tsk("california_housing")
  d_cal <- as.data.frame(t_cal$data())
  y_cal <- d_cal[[t_cal$target_names]]
  X_cal <- encode_features(d_cal[, t_cal$feature_names, drop = FALSE])
  datasets[["california_housing"]] <- save_dataset("california_housing", X_cal, y_cal, 0L)

  # 4. Letter Recognition Vowels (mlbench) — N=20000, D=16, binary (vowel vs consonant)
  data("LetterRecognition", package = "mlbench", envir = environment())
  y_lr <- ifelse(as.character(LetterRecognition$lettr) %in% c("A", "E", "I", "O", "U"), 1.0, 0.0)
  X_lr <- encode_features(LetterRecognition[, setdiff(names(LetterRecognition), "lettr"), drop = FALSE])
  datasets[["letter_vowels"]] <- save_dataset("letter_vowels", X_lr, y_lr, 1L)

  # 5. Texas Housing Sales (ggplot2) — N=8034, native missingness, regression on log10(sales)
  data("txhousing", package = "ggplot2", envir = environment())
  tx_df <- as.data.frame(txhousing)
  tx_df <- tx_df[is.finite(tx_df$sales) & tx_df$sales > 0, , drop = FALSE]
  y_tx <- log10(as.numeric(tx_df$sales))
  X_tx <- encode_features(tx_df[, setdiff(names(tx_df), "sales"), drop = FALSE])
  datasets[["txhousing"]] <- save_dataset("txhousing", X_tx, y_tx, 0L)

  # 6. FLC Serum Free Light Chain Mortality (survival::flchain) — N=7874, native missingness, binary death
  # Excludes post-outcome futime and chapter to ensure zero target leakage
  data("flchain", package = "survival", envir = environment())
  flc_df <- as.data.frame(flchain)
  flc_preds <- c("age", "sex", "sample.yr", "kappa", "lambda", "flc.grp", "creatinine", "mgus")
  y_flc <- as.numeric(flc_df$death)
  X_flc <- encode_features(flc_df[, flc_preds, drop = FALSE])
  datasets[["flchain"]] <- save_dataset("flchain", X_flc, y_flc, 1L)

  # 7. Landsat Satellite (mlbench) — N=6435, D=36, 6-class multiclass
  data("Satellite", package = "mlbench", envir = environment())
  y_sat <- as.numeric(as.integer(as.factor(Satellite$classes)) - 1L)
  X_sat <- encode_features(Satellite[, setdiff(names(Satellite), "classes"), drop = FALSE])
  datasets[["satellite"]] <- save_dataset("satellite", X_sat, y_sat, 2L, num_classes = 6L)

  # 8. Spam (mlr3) — N=4601, D=57, binary
  t_sp <- mlr3::tsk("spam")
  d_sp <- as.data.frame(t_sp$data())
  y_sp <- ifelse(as.character(d_sp[[t_sp$target_names]]) == t_sp$positive, 1.0, 0.0)
  X_sp <- encode_features(d_sp[, t_sp$feature_names, drop = FALSE])
  datasets[["spam"]] <- save_dataset("spam", X_sp, y_sp, 1L)

  # === STANDARD BENCHMARK TIER (N < 4,500) ===

  # 9. Piecewise-Smooth Slope-Reversal Regime Switch — N=3000, D=16, regression
  n_rx <- 3000L
  X_rx <- matrix(rnorm(n_rx * 16L), nrow = n_rx, ncol = 16L)
  miss4 <- runif(n_rx) < 0.20
  x4_raw <- X_rx[, 5L]
  X_rx[miss4, 5L] <- NA_real_
  y_rx <- 1.8 * X_rx[, 1L] * ifelse(X_rx[, 2L] > 0, 1, -1) +
    1.1 * sin(2.0 * X_rx[, 3L]) +
    0.7 * (X_rx[, 4L]^2 - 1.0) +
    ifelse(miss4, 2.2, 0.4 * x4_raw) +
    rnorm(n_rx, sd = 0.25)
  datasets[["regime_xor_switch"]] <- save_dataset("regime_xor_switch", X_rx, y_rx, 0L)

  # 10. Friedman #1 with 20 noise cols + 8% missingness — N=2500, D=30, regression
  fr <- mlbench::mlbench.friedman1(2500, sd = 1.0)
  X_fr_noise <- matrix(rnorm(2500 * 20), nrow = 2500, ncol = 20)
  X_fr <- cbind(fr$x, X_fr_noise)
  na_mask <- matrix(runif(length(X_fr)) < 0.08, nrow = nrow(X_fr), ncol = ncol(X_fr))
  X_fr[na_mask] <- NA_real_
  datasets[["friedman1_noisy"]] <- save_dataset("friedman1_noisy", X_fr, as.numeric(fr$y), 0L)

  # 11. German Credit (mlr3) — N=1000, mixed features, binary
  t_gc <- mlr3::tsk("german_credit")
  d_gc <- as.data.frame(t_gc$data())
  y_gc <- ifelse(as.character(d_gc[[t_gc$target_names]]) == t_gc$positive, 1.0, 0.0)
  X_gc <- encode_features(d_gc[, t_gc$feature_names, drop = FALSE])
  datasets[["german_credit"]] <- save_dataset("german_credit", X_gc, y_gc, 1L)

  # 12. Vehicle (mlbench) — N=846, D=18, 4-class multiclass
  data("Vehicle", package = "mlbench", envir = environment())
  y_vh <- as.numeric(as.integer(as.factor(Vehicle$Class)) - 1L)
  X_vh <- encode_features(Vehicle[, setdiff(names(Vehicle), "Class"), drop = FALSE])
  datasets[["vehicle"]] <- save_dataset("vehicle", X_vh, y_vh, 2L, num_classes = 4L)

  # 13. Boston Housing (mlbench) — N=506, D=13, regression
  data("BostonHousing", package = "mlbench", envir = environment())
  X_bos <- encode_features(BostonHousing[, setdiff(names(BostonHousing), "medv"), drop = FALSE])
  y_bos <- as.numeric(BostonHousing$medv)
  datasets[["boston_housing"]] <- save_dataset("boston_housing", X_bos, y_bos, 0L)

  # 14. Ozone (mlbench) — N=366, native missingness, regression
  data("Ozone", package = "mlbench", envir = environment())
  keep_oz <- is.finite(Ozone$V4)
  oz_df <- Ozone[keep_oz, , drop = FALSE]
  y_oz <- as.numeric(oz_df$V4)
  X_oz <- encode_features(oz_df[, setdiff(names(oz_df), "V4"), drop = FALSE])
  datasets[["ozone"]] <- save_dataset("ozone", X_oz, y_oz, 0L)

  # 15. Ionosphere (mlbench) — N=351, D=34 (includes constant col V2!), binary
  data("Ionosphere", package = "mlbench", envir = environment())
  y_io <- ifelse(as.character(Ionosphere$Class) == "good", 1.0, 0.0)
  X_io <- encode_features(Ionosphere[, setdiff(names(Ionosphere), "Class"), drop = FALSE])
  datasets[["ionosphere"]] <- save_dataset("ionosphere", X_io, y_io, 1L)

  # 16. Sonar (mlr3) — N=208, D=60, binary
  t_so <- mlr3::tsk("sonar")
  d_so <- as.data.frame(t_so$data())
  y_so <- ifelse(as.character(d_so[[t_so$target_names]]) == t_so$positive, 1.0, 0.0)
  X_so <- encode_features(d_so[, t_so$feature_names, drop = FALSE])
  datasets[["sonar"]] <- save_dataset("sonar", X_so, y_so, 1L)

  meta <- do.call(rbind, lapply(datasets, as.data.frame))
  write.csv(meta, file.path(out_dir, "manifest.csv"), row.names = FALSE)
  invisible(meta)
}

if (sys.nframe() == 0L) {
  meta <- prepare_all_datasets()
  print(meta)
}

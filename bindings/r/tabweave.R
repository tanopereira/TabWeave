.tabweave_env <- new.env(parent = emptyenv())

.is_tabweave_root <- function(path) {
  if (is.null(path) || !is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) {
    return(FALSE)
  }
  file.exists(file.path(path, "include", "tabweave", "c_api.h"))
}

.walk_up_for_tabweave_root <- function(start_path, max_up = 4L) {
  if (is.null(start_path) || !is.character(start_path) || length(start_path) != 1L || is.na(start_path) || !nzchar(start_path)) {
    return(NULL)
  }
  cur <- normalizePath(start_path, mustWork = FALSE)
  if (!dir.exists(cur)) {
    cur <- dirname(cur)
  }
  for (step in seq.int(0L, max_up)) {
    if (.is_tabweave_root(cur)) {
      return(normalizePath(cur, mustWork = TRUE))
    }
    parent <- dirname(cur)
    if (identical(parent, cur) || !nzchar(parent)) break
    cur <- parent
  }
  NULL
}

.detect_tabweave_sourced_root <- function() {
  nf <- sys.nframe()
  if (nf >= 1L) {
    for (i in seq(nf, 1L, by = -1L)) {
      fr <- sys.frame(i)
      for (sym in c("ofile", "file")) {
        if (exists(sym, envir = fr, inherits = FALSE)) {
          val <- tryCatch(get(sym, envir = fr, inherits = FALSE), error = function(e) NULL)
          if (is.character(val) && length(val) >= 1L && !is.na(val[1L]) && nzchar(val[1L])) {
            found <- .walk_up_for_tabweave_root(val[1L], max_up = 4L)
            if (!is.null(found)) return(found)
          }
        }
      }
    }
  }
  src_dir <- tryCatch(utils::getSrcDirectory(.detect_tabweave_sourced_root), error = function(e) "")
  if (is.character(src_dir) && length(src_dir) >= 1L && nzchar(src_dir[1L])) {
    found <- .walk_up_for_tabweave_root(src_dir[1L], max_up = 4L)
    if (!is.null(found)) return(found)
  }
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) >= 1L) {
    found <- .walk_up_for_tabweave_root(sub("^--file=", "", file_arg[1L]), max_up = 4L)
    if (!is.null(found)) return(found)
  }
  NULL
}

.tabweave_env$sourced_root <- .detect_tabweave_sourced_root()

tabweave_set_root <- function(path) {
  found <- .walk_up_for_tabweave_root(path, max_up = 3L)
  if (is.null(found)) {
    stop(sprintf("Invalid TabWeave root '%s': could not find include/tabweave/c_api.h.", as.character(path)[1L]))
  }
  .tabweave_env$root_dir <- found
  .tabweave_env$loaded <- FALSE
  invisible(found)
}

.get_tabweave_dir <- function(root_dir = NULL) {
  if (!is.null(root_dir)) {
    found <- .walk_up_for_tabweave_root(root_dir, max_up = 3L)
    if (is.null(found)) {
      stop(sprintf("Invalid root_dir '%s': could not find include/tabweave/c_api.h.", as.character(root_dir)[1L]))
    }
    .tabweave_env$root_dir <- found
    return(found)
  }

  env_root <- Sys.getenv("TABWEAVE_ROOT", unset = "")
  if (nzchar(env_root)) {
    found <- .walk_up_for_tabweave_root(env_root, max_up = 3L)
    if (is.null(found)) {
      stop(sprintf("TABWEAVE_ROOT='%s' does not point to a valid TabWeave repository (missing include/tabweave/c_api.h).", env_root))
    }
    .tabweave_env$root_dir <- found
    return(found)
  }

  opt_root <- getOption("tabweave.root", NULL)
  if (!is.null(opt_root) && is.character(opt_root) && length(opt_root) >= 1L && nzchar(opt_root[1L])) {
    found <- .walk_up_for_tabweave_root(opt_root[1L], max_up = 3L)
    if (is.null(found)) {
      stop(sprintf("options(tabweave.root = '%s') does not point to a valid TabWeave repository (missing include/tabweave/c_api.h).", opt_root[1L]))
    }
    .tabweave_env$root_dir <- found
    return(found)
  }

  if (!is.null(.tabweave_env$root_dir) && .is_tabweave_root(.tabweave_env$root_dir)) {
    return(.tabweave_env$root_dir)
  }

  if (!is.null(.tabweave_env$sourced_root) && .is_tabweave_root(.tabweave_env$sourced_root)) {
    .tabweave_env$root_dir <- .tabweave_env$sourced_root
    return(.tabweave_env$root_dir)
  }

  cwd_found <- .walk_up_for_tabweave_root(".", max_up = 4L)
  if (!is.null(cwd_found)) {
    .tabweave_env$root_dir <- cwd_found
    return(cwd_found)
  }

  stop(
    "Cannot locate TabWeave root directory (looking for include/tabweave/c_api.h).\n",
    "Fix by doing one of:\n",
    "  1. source('path/to/TabWeave/bindings/r/tabweave.R') directly so the path is auto-detected,\n",
    "  2. tabweave_set_root('path/to/TabWeave'),\n",
    "  3. options(tabweave.root = 'path/to/TabWeave'), or\n",
    "  4. Sys.setenv(TABWEAVE_ROOT = 'path/to/TabWeave')."
  )
}

.find_tabweave_lib <- function(root) {
  env_lib <- Sys.getenv("TABWEAVE_LIB_PATH", unset = "")
  if (nzchar(env_lib) && file.exists(env_lib)) {
    return(normalizePath(env_lib, mustWork = TRUE))
  }
  bdir <- file.path(root, "build")
  candidates <- c(
    file.path(bdir, "libtabweave.dylib"),
    file.path(bdir, "libtabweave.so"),
    file.path(bdir, "tabweave.dll"),
    file.path(bdir, "Release", "tabweave.dll")
  )
  for (p in candidates) {
    if (file.exists(p)) return(p)
  }
  candidates[1L]
}

.tabweave_symbols <- c(
  "r_tabweave_fit_predict",
  "r_tabweave_train",
  "r_tabweave_predict",
  "r_tabweave_predict_uncertainty",
  "r_tabweave_predict_se",
  "r_tabweave_serialize",
  "r_tabweave_deserialize",
  "r_tabweave_is_null_ptr",
  "r_tabweave_destroy",
  "r_glt_fit_predict",
  "r_glt_train",
  "r_glt_predict",
  "r_glt_predict_se",
  "r_glt_serialize",
  "r_glt_deserialize",
  "r_glt_is_null_ptr",
  "r_glt_destroy"
)

.tabweave_parse_preset <- function(preset = "balanced") {
  if (is.null(preset) || length(preset) == 0L || is.na(preset[1L])) return(0L)
  if (is.numeric(preset)) {
    v <- suppressWarnings(as.integer(preset[1L]))
    if (is.na(v) || v < 0L) return(-1L)
    return(min(2L, max(0L, v)))
  }
  p <- tolower(trimws(as.character(preset[1L])))
  switch(
    p,
    balanced = 0L,
    fast = 1L,
    best = 2L,
    stop(sprintf("Unsupported TabWeave preset '%s'. Expected 'balanced', 'fast', or 'best'.", p))
  )
}

.tabweave_so_tag <- function(src_cpp, hdr_c) {
  h_cpp <- substr(unname(tools::md5sum(src_cpp)), 1L, 6L)
  h_hdr <- if (file.exists(hdr_c)) substr(unname(tools::md5sum(hdr_c)), 1L, 6L) else "000000"
  paste0(h_cpp, "_", h_hdr)
}

.tabweave_symbols_ok <- function(pkg = NULL) {
  for (sym in .tabweave_symbols) {
    ok <- if (!is.null(pkg) && nzchar(pkg)) is.loaded(sym, PACKAGE = pkg) else is.loaded(sym)
    if (!isTRUE(ok)) return(FALSE)
  }
  TRUE
}

.tabweave_unload_all <- function() {
  gc(verbose = FALSE)
  dlls <- getLoadedDLLs()
  for (nm in names(dlls)) {
    if (grepl("^tabweave_r", nm)) {
      p <- dlls[[nm]][["path"]]
      if (!is.null(p) && nzchar(p)) {
        try(dyn.unload(p), silent = TRUE)
      }
    }
  }
  .tabweave_env$loaded <- FALSE
  .tabweave_env$dll_name <- NULL
  invisible(TRUE)
}

.tw_call <- function(sym, ...) {
  pkg <- .tabweave_env$dll_name
  if (!is.null(pkg) && nzchar(pkg)) {
    return(do.call(.Call, c(list(sym), list(...), list(PACKAGE = pkg))))
  }
  do.call(.Call, c(list(sym), list(...)))
}

load_tabweave <- function(force_rebuild = FALSE, root_dir = NULL) {
  if (!is.null(root_dir)) {
    tabweave_set_root(root_dir)
  }
  root <- .get_tabweave_dir()
  r_dir <- file.path(root, "bindings", "r")
  src_cpp <- file.path(r_dir, "tabweave_r.cpp")
  hdr_c <- file.path(root, "include", "tabweave", "c_api.h")
  so_tag <- .tabweave_so_tag(src_cpp, hdr_c)
  so_name <- paste0("tabweave_r_", so_tag)
  cache_dir <- tryCatch(
    tools::R_user_dir("tabweave", "cache"),
    error = function(e) file.path(tempdir(), "tabweave_cache")
  )
  if (!dir.exists(cache_dir)) dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
  so_path <- file.path(cache_dir, paste0(so_name, .Platform$dynlib.ext))
  dylib_path <- .find_tabweave_lib(root)

  if (!file.exists(dylib_path)) {
    stop(
      "Shared library not found in ", file.path(root, "build"), ".\n",
      "Build the C++ core first:\n",
      "  cmake -S ", shQuote(root), " -B ", shQuote(file.path(root, "build")), " -DCMAKE_BUILD_TYPE=Release\n",
      "  cmake --build ", shQuote(file.path(root, "build")), " -j"
    )
  }

  pkg_cur <- .tabweave_env$dll_name
  same_dll <- !is.null(pkg_cur) && identical(pkg_cur, so_name)
  symbols_ok <- same_dll && .tabweave_symbols_ok(pkg_cur)

  need_compile <- force_rebuild || !file.exists(so_path) ||
    (file.mtime(src_cpp) > file.mtime(so_path)) ||
    (file.exists(hdr_c) && file.mtime(hdr_c) > file.mtime(so_path)) ||
    (file.mtime(dylib_path) > file.mtime(so_path))

  if (isTRUE(.tabweave_env$loaded) && !need_compile && symbols_ok) {
    return(invisible(TRUE))
  }

  compile_wrapper <- function() {
    .tabweave_unload_all()
    tmp_so <- tempfile(pattern = paste0(so_name, "_"), tmpdir = cache_dir, fileext = .Platform$dynlib.ext)
    old_cppflags <- Sys.getenv("PKG_CPPFLAGS")
    old_libs <- Sys.getenv("PKG_LIBS")
    on.exit({
      Sys.setenv(PKG_CPPFLAGS = old_cppflags, PKG_LIBS = old_libs)
      if (file.exists(tmp_so)) unlink(tmp_so)
    }, add = TRUE)

    Sys.setenv(
      PKG_CPPFLAGS = paste0("-I", shQuote(file.path(root, "include"))),
      PKG_LIBS = paste0(
        "-L", shQuote(dirname(dylib_path)),
        " -ltabweave -Wl,-rpath,", shQuote(dirname(dylib_path))
      )
    )
    r_bin <- file.path(R.home("bin"), "R")
    status <- system2(r_bin, c("CMD", "SHLIB", "-o", tmp_so, src_cpp))
    if (status != 0 || !file.exists(tmp_so)) stop("Failed to compile tabweave_r wrapper.")
    ok_mv <- file.rename(tmp_so, so_path)
    if (!ok_mv) {
      file.copy(tmp_so, so_path, overwrite = TRUE)
    }
  }

  did_compile <- FALSE
  if (need_compile) {
    compile_wrapper()
    did_compile <- TRUE
    symbols_ok <- FALSE
  }

  if (!symbols_ok) {
    .tabweave_unload_all()
    dll <- dyn.load(so_path)
    .tabweave_env$dll_name <- dll[["name"]]
  }

  if (!.tabweave_symbols_ok(.tabweave_env$dll_name)) {
    if (!did_compile) {
      compile_wrapper()
      dll <- dyn.load(so_path)
      .tabweave_env$dll_name <- dll[["name"]]
    }
    if (!.tabweave_symbols_ok(.tabweave_env$dll_name)) {
      stop(
        "Loaded TabWeave R wrapper is missing required C symbols.\n",
        "Rebuild the C++ core (`cmake --build ", shQuote(file.path(root, "build")), " -j`) and restart R."
      )
    }
  }
  .tabweave_env$loaded <- TRUE
  invisible(TRUE)
}

.tabweave_task_id <- function(task) {
  task <- tolower(as.character(task)[1L])
  switch(
    task,
    regression = 0L,
    binary = 1L,
    classification = 1L,
    multiclass = 2L,
    stop(sprintf("Unsupported TabWeave task '%s'. Expected 'regression', 'binary', 'classification', or 'multiclass'.", task))
  )
}

.tabweave_resolve_use_ts <- function(metric = "auto", task_id = 0L, use_ts_refinement = NULL) {
  if (task_id == 0L) return(0L)
  if (!is.null(use_ts_refinement) && length(use_ts_refinement) >= 1L && !is.na(use_ts_refinement[1L])) {
    return(if (isTRUE(as.logical(use_ts_refinement[1L]))) 1L else 0L)
  }
  if (is.function(metric)) return(1L)
  if (is.null(metric) || length(metric) == 0L || is.na(metric[1L])) return(1L)
  m <- tolower(trimws(as.character(metric)[1L]))
  if (m %in% c("raw_logloss", "raw_mlogloss", "no_ts", "none", "off")) {
    return(0L)
  }
  1L
}

.tabweave_resolve_metric_code <- function(metric = "auto", task_id = 0L) {
  if (is.null(metric) || is.function(metric) || !is.character(metric) ||
      length(metric) == 0L || is.na(metric[1L])) {
    return(0L)
  }
  m <- tolower(trimws(metric[1L]))
  if (task_id != 0L) {
    if (m %in% c("auc", "roc_auc", "roc-auc", "auroc", "gini", "pr_auc", "prauc",
                 "average_precision", "ap", "binary_auc", "multiclass_auc",
                 "auc_mu", "classif.auc", "classif.prauc")) {
      return(1L)
    }
    if (m %in% c("logloss", "log_loss", "binary_logloss", "multi_logloss",
                 "mlogloss", "cross_entropy", "xent", "brier", "brier_score",
                 "raw_logloss", "raw_mlogloss", "classif.logloss",
                 "classif.bbrier", "classif.mbrier")) {
      return(2L)
    }
  } else {
    if (m %in% c("mae", "l1", "mean_absolute_error", "median_absolute_error",
                 "medae", "pinball", "mape", "smape", "regr.mae",
                 "regr.medae", "regr.mape", "regr.sae")) {
      return(3L)
    }
  }
  0L
}

.tabweave_prepare_target <- function(y, task_id, num_class = NULL, levels_target = NULL) {
  if (task_id == 0L) {
    yn <- as.double(y)
    if (any(!is.finite(yn))) stop("y_train contains NA/NaN/Inf values.")
    return(list(y_num = yn, levels_target = NULL, num_classes = 1L))
  }
  if (task_id == 1L) {
    if (anyNA(y)) stop("y_train contains NA values.")
    if (is.factor(y) || is.character(y) || is.logical(y)) {
      lv <- if (!is.null(levels_target)) levels_target else levels(as.factor(y))
      if (is.factor(y) && !anyNA(lv)) {
        idx <- match(levels(y), as.character(lv))[as.integer(y)]
        y_num <- as.double(idx >= 2L)
      } else {
        fy <- factor(as.character(y), levels = lv)
        y_num <- ifelse(as.integer(fy) >= 2L, 1.0, 0.0)
      }
      return(list(y_num = as.double(y_num), levels_target = lv, num_classes = 1L))
    }
    yn <- as.numeric(y)
    if (any(!is.finite(yn))) stop("y_train contains NA/NaN/Inf values.")
    u <- sort(unique(yn))
    if (all(u %in% c(0, 1))) {
      y_num <- as.double(yn > 0.5)
      lv <- if (!is.null(levels_target)) levels_target else c("0", "1")
      return(list(y_num = y_num, levels_target = lv, num_classes = 1L))
    }
    lv <- if (!is.null(levels_target)) levels_target else as.character(u)
    fy <- factor(as.character(yn), levels = as.character(lv))
    y_num <- ifelse(as.integer(fy) >= 2L, 1.0, 0.0)
    return(list(y_num = as.double(y_num), levels_target = lv, num_classes = 1L))
  }
  # Multiclass
  if (anyNA(y)) stop("y_train contains NA values.")
  if (is.null(levels_target)) {
    if (is.factor(y)) {
      levels_target <- levels(y)
    } else if (is.character(y)) {
      levels_target <- sort(unique(y[!is.na(y)]))
    } else {
      yn <- as.numeric(y)
      if (any(!is.finite(yn))) stop("y_train contains NA/NaN/Inf values.")
      u_vals <- sort(unique(yn))
      nc_cand <- if (!is.null(num_class) && length(num_class) == 1L && is.finite(num_class) && num_class >= 2L) as.integer(num_class) else NULL
      if (!is.null(nc_cand) && all(u_vals %in% seq(0L, nc_cand - 1L))) {
        levels_target <- as.character(seq(0L, nc_cand - 1L))
      } else if (!is.null(nc_cand) && all(u_vals %in% seq(1L, nc_cand))) {
        levels_target <- as.character(seq(1L, nc_cand))
      } else {
        levels_target <- as.character(u_vals)
      }
    }
  }
  nc <- max(2L, length(levels_target))
  if (!is.null(num_class) && length(num_class) == 1L && is.finite(num_class) && as.integer(num_class) > nc) {
    nc <- as.integer(num_class)
  }
  lv_chr <- as.character(levels_target)
  if (is.factor(y) && !anyNA(lv_chr)) {
    idx <- match(levels(y), lv_chr)[as.integer(y)]
    y_num <- as.double(idx - 1L)
  } else {
    fy <- factor(as.character(y), levels = lv_chr)
    y_num <- as.double(as.integer(fy) - 1L)
  }
  list(y_num = y_num, levels_target = lv_chr, num_classes = nc)
}

.tabweave_prepare_x_matrix <- function(X, feature_names = NULL, cat_levels = NULL) {
  if (is.null(X)) return(list(mat = NULL, cat_levels = cat_levels, cat_cols = integer(0)))
  out_cat_levels <- cat_levels
  schema <- attr(X, "cat_schema", exact = TRUE)
  one_based_cats <- isTRUE(attr(out_cat_levels, "one_based"))
  detected_cat <- integer(0)
  if (is.data.frame(X)) {
    if (inherits(X, "data.table")) {
      X <- as.data.frame(X)
    }
    cn <- names(X)
    if (!is.null(cn) && anyDuplicated(cn)) {
      stop("Input data.frame contains duplicate column names.")
    }
    if (!is.null(feature_names) && length(feature_names) > 0L && !is.null(cn)) {
      overlap <- intersect(feature_names, cn)
      if (length(overlap) == 0L) {
        stop("X_test/X_val column names have zero overlap with training features.")
      }
      missing_cols <- setdiff(feature_names, cn)
      if (length(missing_cols) > 0L) {
        warning("Missing feature columns filled with NA: ", paste(missing_cols, collapse = ", "))
        for (mc in missing_cols) X[[mc]] <- NA_real_
      }
      if (!identical(names(X), feature_names)) {
        X <- X[, feature_names, drop = FALSE]
      }
    }
    if (is.null(out_cat_levels)) {
      out_cat_levels <- vector("list", ncol(X))
      names(out_cat_levels) <- names(X)
      cols_list <- lapply(seq_along(X), function(idx) {
        col <- X[[idx]]
        if (is.factor(col)) {
          lv <- levels(col)
          out_cat_levels[[idx]] <<- lv
          detected_cat <<- c(detected_cat, as.integer(idx - 1L))
          as.double(as.integer(col) - 1L)
        } else if (is.character(col)) {
          fc <- factor(col)
          lv <- levels(fc)
          out_cat_levels[[idx]] <<- lv
          detected_cat <<- c(detected_cat, as.integer(idx - 1L))
          as.double(as.integer(fc) - 1L)
        } else if (is.logical(col)) {
          as.double(col)
        } else {
          as.double(col)
        }
      })
    } else {
      col_names_x <- names(X)
      cols_list <- lapply(seq_along(X), function(idx) {
        col <- X[[idx]]
        cname <- if (!is.null(col_names_x)) col_names_x[idx] else NULL
        lv <- if (!is.null(cname) && cname %in% names(out_cat_levels)) out_cat_levels[[cname]] else if (idx <= length(out_cat_levels)) out_cat_levels[[idx]] else NULL
        if (!is.null(lv)) {
          detected_cat <<- c(detected_cat, as.integer(idx - 1L))
          if (is.factor(col) || is.character(col) || !one_based_cats) {
            offset <- if (one_based_cats) 0L else 1L
            if (is.factor(col) && !anyNA(lv)) {
              as.double(match(levels(col), as.character(lv))[as.integer(col)] - offset)
            } else {
              as.double(match(as.character(col), lv) - offset)
            }
          } else {
            as.double(col)
          }
        } else if (is.factor(col)) {
          detected_cat <<- c(detected_cat, as.integer(idx - 1L))
          as.double(as.integer(col) - 1L)
        } else if (is.character(col)) {
          detected_cat <<- c(detected_cat, as.integer(idx - 1L))
          as.double(as.integer(factor(col)) - 1L)
        } else if (is.logical(col)) {
          as.double(col)
        } else {
          as.double(col)
        }
      })
    }
    mat <- do.call(cbind, cols_list)
    rownames(mat) <- NULL
    colnames(mat) <- names(X)
  } else {
    mat <- if (is.matrix(X)) X else as.matrix(X)
    if (!is.double(mat)) storage.mode(mat) <- "double"
    cn <- colnames(mat)
    if (!is.null(cn) && anyDuplicated(cn)) {
      stop("Input matrix contains duplicate column names.")
    }
    if (!is.null(feature_names) && length(feature_names) > 0L && !is.null(cn)) {
      overlap <- intersect(feature_names, cn)
      if (length(overlap) == 0L) {
        stop("X_test/X_val column names have zero overlap with training features.")
      }
      missing_cols <- setdiff(feature_names, cn)
      if (length(missing_cols) > 0L) {
        warning("Missing feature columns filled with NA: ", paste(missing_cols, collapse = ", "))
        add_mat <- matrix(NA_real_, nrow = nrow(mat), ncol = length(missing_cols))
        colnames(add_mat) <- missing_cols
        mat <- cbind(mat, add_mat)
      }
      if (!identical(colnames(mat), feature_names)) {
        mat <- mat[, feature_names, drop = FALSE]
      }
    }
    if (is.null(out_cat_levels) && !is.null(schema) && is.list(schema$levels) &&
        length(schema$levels) > 0L && !is.null(colnames(mat))) {
      out_cat_levels <- vector("list", ncol(mat))
      names(out_cat_levels) <- colnames(mat)
      for (nm in intersect(names(schema$levels), colnames(mat))) {
        out_cat_levels[[nm]] <- schema$levels[[nm]]
      }
      attr(out_cat_levels, "one_based") <- TRUE
    }
  }
  if (length(detected_cat) == 0L && !is.null(schema)) {
    mat_cn <- colnames(mat)
    if (!is.null(schema$names) && length(schema$names) > 0L && !is.null(mat_cn)) {
      m_idx <- match(as.character(schema$names), mat_cn)
      m_idx <- m_idx[!is.na(m_idx)]
      if (length(m_idx) > 0L) detected_cat <- as.integer(m_idx - 1L)
    } else if (!is.null(schema$cols) && length(schema$cols) > 0L) {
      c_idx <- suppressWarnings(as.integer(schema$cols))
      c_idx <- c_idx[is.finite(c_idx) & c_idx >= 1L & c_idx <= ncol(mat)]
      if (length(c_idx) > 0L) detected_cat <- as.integer(c_idx - 1L)
    }
  }
  list(mat = mat, cat_levels = out_cat_levels, cat_cols = as.integer(detected_cat))
}

.tabweave_resolve_cat_cols <- function(cat_cols, feature_names, detected_cat_cols, d_cols) {
  if (is.null(cat_cols)) {
    res <- detected_cat_cols
  } else if (length(cat_cols) == 0L) {
    res <- integer(0)
  } else if (is.character(cat_cols)) {
    if (is.null(feature_names) || length(feature_names) == 0L) {
      stop("cat_cols was specified by name, but X_train has no column names.")
    }
    idx <- match(cat_cols, feature_names)
    if (anyNA(idx)) {
      stop("Unknown column name(s) in cat_cols: ", paste(cat_cols[is.na(idx)], collapse = ", "))
    }
    res <- as.integer(idx - 1L)
  } else if (is.logical(cat_cols)) {
    if (length(cat_cols) != d_cols) {
      stop(sprintf("Logical cat_cols length (%d) does not match ncol(X_train) (%d).", length(cat_cols), d_cols))
    }
    res <- as.integer(which(!is.na(cat_cols) & cat_cols) - 1L)
  } else {
    idx <- suppressWarnings(as.integer(cat_cols))
    if (any(!is.finite(idx)) || any(idx < 1L) || any(idx > d_cols)) {
      stop(sprintf("Numeric cat_cols must be 1-based column indices in [1, %d].", d_cols))
    }
    res <- as.integer(idx - 1L)
  }
  unique(sort(as.integer(res)))
}

tabweave_default_threads <- function() {
  if (isNamespaceLoaded("evoFE")) {
    ns <- asNamespace("evoFE")
    if (exists("default_threads", envir = ns, inherits = FALSE)) {
      dt <- try(get("default_threads", envir = ns, inherits = FALSE)(), silent = TRUE)
      if (!inherits(dt, "try-error") && is.numeric(dt) && length(dt) == 1L && is.finite(dt) && dt >= 1L) {
        return(as.integer(dt))
      }
    }
  }
  cores <- try(parallel::detectCores(logical = TRUE), silent = TRUE)
  if (inherits(cores, "try-error") || !is.numeric(cores) || length(cores) != 1L || !is.finite(cores) || cores < 1L) {
    return(4L)
  }
  as.integer(cores)
}

.tabweave_opt_num <- function(x, default = -1.0) {
  if (is.null(x) || length(x) == 0L) return(as.double(default))
  v <- if (is.factor(x) || is.character(x)) {
    suppressWarnings(as.numeric(as.character(x)[1L]))
  } else {
    suppressWarnings(as.numeric(x[1L]))
  }
  if (!is.finite(v)) as.double(default) else as.double(v)
}

.tabweave_parse_verbose <- function(val, default = 0L) {
  if (is.null(val) || length(val) == 0L) return(as.integer(default))
  v <- val[1L]
  if (is.na(v)) return(as.integer(default))
  if (is.logical(v)) return(if (isTRUE(v)) 1L else 0L)
  if (is.numeric(v) && is.finite(v)) {
    return(max(0L, min(3L, as.integer(floor(v)))))
  }
  as.integer(default)
}

.tabweave_resolve_verbose <- function(extra = list()) {
  # 1. Explicit call-level tabweave_verbose always takes top precedence
  if (!is.null(extra$tabweave_verbose)) {
    return(.tabweave_parse_verbose(extra$tabweave_verbose, 0L))
  }

  # 2. Explicit caller silence (e.g. evoFE inner GA/CV/MBO candidate evaluations
  #    passing verbose = FALSE or 0) must not be overridden by global options
  if (!is.null(extra$verbose)) {
    v_check <- .tabweave_parse_verbose(extra$verbose, 0L)
    if (v_check == 0L) return(0L)
  }

  # 3. Learner-specific override options / nn_verbose
  for (cand in list(
    getOption("evoFE.tabweave_verbose", NULL),
    extra$nn_verbose,
    getOption("evoFE.nn_verbose", NULL)
  )) {
    if (!is.null(cand)) {
      return(.tabweave_parse_verbose(cand, 0L))
    }
  }

  # 4. Combine caller verbose with global evoFE.verbose consistently so
  #    boolean TRUE (e.g. Stage 5 show_msg) preserves numeric evoFE.verbose >= 2
  opt_level <- .tabweave_parse_verbose(getOption("evoFE.verbose", 0L), 0L)
  if (!is.null(extra$verbose)) {
    arg_level <- .tabweave_parse_verbose(extra$verbose, 0L)
    return(max(arg_level, opt_level))
  }
  opt_level
}

.tabweave_extract_model <- function(model) {
  if (is.list(model) && !inherits(model, "tabweave_model") && inherits(model$model, "tabweave_model")) {
    return(model$model)
  }
  model
}

.tabweave_format_preds <- function(preds, task_id, levels_target = NULL) {
  if (is.null(preds)) return(NULL)
  if (task_id == 2L) {
    preds <- as.matrix(preds)
    if (!is.null(levels_target) && ncol(preds) == length(levels_target)) {
      colnames(preds) <- levels_target
    }
    return(preds)
  }
  as.numeric(preds)
}

.tabweave_oof_mask <- function(oof_preds) {
  if (is.null(oof_preds)) return(NULL)
  if (is.matrix(oof_preds)) {
    return(as.logical(rowSums(!is.finite(oof_preds)) == 0L))
  }
  is.finite(oof_preds)
}

.tabweave_ensure_handle <- function(model) {
  load_tabweave()
  if (is.null(model) || !is.list(model)) {
    stop("Invalid TabWeave model object.")
  }
  if (!is.null(model$handle) && !isTRUE(.tw_call("r_tabweave_is_null_ptr", model$handle))) {
    return(model$handle)
  }
  if (is.environment(model$.cache) && !is.null(model$.cache$handle) &&
      !isTRUE(.tw_call("r_tabweave_is_null_ptr", model$.cache$handle))) {
    return(model$.cache$handle)
  }
  if (!is.null(model$raw_blob) && is.raw(model$raw_blob) && length(model$raw_blob) >= 16L) {
    h_new <- .tw_call("r_tabweave_deserialize", model$raw_blob)
    if (is.environment(model$.cache)) {
      model$.cache$handle <- h_new
    }
    return(h_new)
  }
  stop("TabWeave model handle is NULL and no serialized raw_blob is available (train with serializable = TRUE or use tabweave_pack()).")
}

.tabweave_extra_opt_names <- c(
  "manifold_max_support",
  "smooth_nystrom_mult", "smooth_force_kernel", "smooth_lambda_mult", "smooth_max_pairs",
  "slope_lr", "lambda_slope", "min_child_hess", "tree_patience", "allow_dual_stream",
  "nn_n_layers", "nn_max_epochs", "nn_patience", "nn_batch_size", "nn_ple_bins",
  "nn_periodic_k_freq", "nn_label_smoothing", "nn_adam_beta2", "nn_allow_cycle2", "nn_use_qnorm",
  "glt_mode", "glt_n_landmarks", "glt_r_eval", "glt_top_k", "glt_tangent_dim",
  "glt_emb_dim", "glt_hidden_dim", "glt_max_steps", "glt_metric_lr", "glt_weight_decay",
  "glt_lambda_0", "glt_bw_mult", "glt_max_cliffs", "glt_n_heads",
  "glt_use_manifold_index", "glt_manifold_max_support",
  "refine_n_rounds", "refine_lr_mult",
  "blend_t_mult", "blend_pen_mult", "blend_prior_mode", "blend_gate_max", "blend_w_max",
  "cal_mode", "eval_metric_code", "nn_plr_sigma",
  "target_transform_mode", "nn_arch_mode"
)

.glt_extra_opt_names <- c("r_eval", "manifold_max_support", "use_manifold_index")

.tabweave_merge_extra_opts <- function(extra_opts = NULL, dots = list()) {
  out <- list()
  if (!is.null(extra_opts)) {
    if (!is.list(extra_opts)) stop("extra_opts must be a named list.")
    if (length(extra_opts) > 0L) {
      nms <- names(extra_opts)
      if (is.null(nms) || any(!nzchar(nms))) stop("extra_opts must have non-empty names.")
      for (k in nms) {
        if (!is.null(extra_opts[[k]])) out[[k]] <- extra_opts[[k]]
      }
    }
  }
  if (length(dots) > 0L) {
    dnms <- names(dots)
    if (is.null(dnms) || any(!nzchar(dnms))) stop("All extra named options must have non-empty names.")
    for (k in dnms) {
      if (!is.null(dots[[k]])) out[[k]] <- dots[[k]]
    }
  }
  if (length(out) == 0L) NULL else out
}

tabweave_train <- function(X_train, y_train, X_val = NULL,
                           task = c("regression", "binary", "classification", "multiclass"),
                           stage = 5L, num_classes = 1L,
                           n_threads = tabweave_default_threads(), seed = 42L,
                           verbose = 0L, metric = "auto", use_ts_refinement = NULL,
                           max_depth = -1L, max_leaves = -1L, n_rounds = -1L,
                           tree_lr = -1.0, lambda_level = -1.0,
                           subsample = -1.0, colsample = -1.0,
                           hidden_dim = -1L, trunk_lr = -1.0, weight_decay = -1.0,
                           min_child_cnt = -1L, enable_regime_gain = -1L, regime_alpha = -1.0,
                           lambda_l1 = -1.0, min_split_t2 = -1.0,
                           colsample_bynode = -1.0, nystrom_bw_mult = -1.0,
                           direct_hidden_dim = -1L, k_pathways = -1L,
                           nn_wd_mult = -1.0, nn_dropout_mult = -1.0,
                           obv_depth = -1L, obv_rounds = -1L,
                           preset = "balanced", k_folds = -1L,
                           time_limit_sec = 0.0, surrogate_mode = FALSE,
                           cat_cols = NULL, weights = NULL, serializable = TRUE,
                           y_val = NULL, active_folds = -1L,
                           extra_opts = NULL, ...) {
  load_tabweave()
  task_id <- .tabweave_task_id(task)
  use_ts <- .tabweave_resolve_use_ts(metric, task_id, use_ts_refinement = use_ts_refinement)
  tr_prep <- .tabweave_prepare_x_matrix(X_train)
  X_tr <- tr_prep$mat
  fnames <- colnames(X_tr)
  cat_levels <- tr_prep$cat_levels
  cat_cols_0 <- .tabweave_resolve_cat_cols(cat_cols, fnames, tr_prep$cat_cols, ncol(X_tr))
  X_va <- .tabweave_prepare_x_matrix(X_val, feature_names = fnames, cat_levels = cat_levels)$mat

  w_vec <- NULL
  if (!is.null(weights)) {
    w_vec <- as.double(weights)
    if (length(w_vec) != nrow(X_tr)) {
      stop(sprintf("weights length (%d) does not match nrow(X_train) (%d).", length(w_vec), nrow(X_tr)))
    }
    if (any(!is.finite(w_vec)) || any(w_vec < 0.0)) {
      stop("weights must be finite and non-negative.")
    }
    if (sum(w_vec) <= 0.0) {
      stop("weights sum must be strictly positive.")
    }
  }

  tgt <- .tabweave_prepare_target(y_train, task_id, num_class = num_classes)
  nc_use <- if (task_id == 2L) tgt$num_classes else 1L
  n_threads <- suppressWarnings(as.integer(n_threads[1L]))
  if (is.na(n_threads) || n_threads < 1L) n_threads <- 1L
  verbose_int <- .tabweave_parse_verbose(verbose, 0L)

  params_vec <- as.double(c(
    .tabweave_opt_num(max_depth, -1.0),
    .tabweave_opt_num(max_leaves, -1.0),
    .tabweave_opt_num(n_rounds, -1.0),
    .tabweave_opt_num(tree_lr, -1.0),
    .tabweave_opt_num(lambda_level, -1.0),
    .tabweave_opt_num(subsample, -1.0),
    .tabweave_opt_num(colsample, -1.0),
    .tabweave_opt_num(hidden_dim, -1.0),
    .tabweave_opt_num(trunk_lr, -1.0),
    .tabweave_opt_num(weight_decay, -1.0),
    .tabweave_opt_num(min_child_cnt, -1.0),
    .tabweave_opt_num(enable_regime_gain, -1.0),
    .tabweave_opt_num(regime_alpha, -1.0),
    .tabweave_opt_num(lambda_l1, -1.0),
    .tabweave_opt_num(min_split_t2, -1.0),
    .tabweave_opt_num(colsample_bynode, -1.0),
    .tabweave_opt_num(nystrom_bw_mult, -1.0),
    .tabweave_opt_num(direct_hidden_dim, -1.0),
    .tabweave_opt_num(k_pathways, -1.0),
    .tabweave_opt_num(nn_wd_mult, -1.0),
    .tabweave_opt_num(nn_dropout_mult, -1.0),
    .tabweave_opt_num(obv_depth, -1.0),
    .tabweave_opt_num(obv_rounds, -1.0),
    as.double(.tabweave_parse_preset(preset)),
    .tabweave_opt_num(k_folds, -1.0),
    .tabweave_opt_num(time_limit_sec, 0.0),
    if (isTRUE(surrogate_mode)) 1.0 else 0.0,
    .tabweave_opt_num(active_folds, -1.0)
  ))

  y_va_num <- NULL
  if (!is.null(X_va) && !is.null(y_val) && length(y_val) == nrow(X_va)) {
    y_va_try <- tryCatch({
      if (task_id == 0L) {
        as.double(y_val)
      } else if (task_id == 1L) {
        if (!is.null(tgt$levels_target) && length(tgt$levels_target) == 2L && (is.factor(y_val) || is.character(y_val))) {
          as.double(as.character(y_val) == tgt$levels_target[2L])
        } else {
          as.double(as.numeric(y_val) > 0.5)
        }
      } else {
        if (!is.null(tgt$levels_target) && (is.factor(y_val) || is.character(y_val))) {
          idx <- match(as.character(y_val), tgt$levels_target) - 1L
          if (any(is.na(idx))) NULL else as.double(idx)
        } else {
          as.double(as.integer(y_val))
        }
      }
    }, error = function(e) NULL)
    if (!is.null(y_va_try) && length(y_va_try) == nrow(X_va) && all(is.finite(y_va_try))) {
      y_va_num <- y_va_try
    }
  }

  merged_extra_opts <- .tabweave_merge_extra_opts(extra_opts, list(...))
  m_code <- .tabweave_resolve_metric_code(metric, task_id)
  eff_m_code <- 0L
  if (!is.null(merged_extra_opts) && !is.null(merged_extra_opts$eval_metric_code)) {
    eff_m_code <- as.integer(merged_extra_opts$eval_metric_code[1L])
  } else if (m_code > 0L) {
    if (is.null(merged_extra_opts)) merged_extra_opts <- list()
    merged_extra_opts$eval_metric_code <- as.integer(m_code)
    eff_m_code <- m_code
  }
  if (eff_m_code %in% c(1L, 2L)) {
    if (is.null(merged_extra_opts)) merged_extra_opts <- list()
    ls_cur <- merged_extra_opts$nn_label_smoothing
    if (is.null(ls_cur) || length(ls_cur) == 0L || is.na(ls_cur[1L]) || as.numeric(ls_cur[1L]) < 0.0) {
      merged_extra_opts$nn_label_smoothing <- 0.0
    }
  }
  cat_arg <- if (length(cat_cols_0) > 0L) as.integer(cat_cols_0) else NULL
  raw <- .tw_call("r_tabweave_train",
                  X_tr, tgt$y_num, X_va,
                  as.integer(task_id), as.integer(stage), as.integer(nc_use),
                  as.integer(n_threads), as.integer(seed), params_vec,
                  as.integer(verbose_int), as.integer(use_ts), w_vec, cat_arg, y_va_num,
                  merged_extra_opts)

  imp <- as.numeric(raw$importances)
  if (!is.null(fnames) && length(fnames) == length(imp)) {
    names(imp) <- fnames
  }

  preds <- .tabweave_format_preds(raw$predictions, task_id, tgt$levels_target)
  oof_preds <- .tabweave_format_preds(raw$oof_predictions, task_id, tgt$levels_target)
  oof_mask <- .tabweave_oof_mask(oof_preds)
  blend_weights <- raw$blend_weights
  temp_scale <- as.numeric(raw$temp_scale)
  raw_blob <- if (isTRUE(serializable)) .tw_call("r_tabweave_serialize", raw$handle) else NULL
  cache_env <- new.env(parent = emptyenv())

  model_obj <- list(
    handle = raw$handle,
    raw_blob = raw_blob,
    .cache = cache_env,
    d_cols = as.integer(raw$d_cols),
    out_dim = as.integer(raw$out_dim),
    task_id = as.integer(task_id),
    stage = as.integer(stage),
    n_threads = as.integer(n_threads),
    temp_scale = temp_scale,
    blend_weights = blend_weights,
    feature_names = fnames,
    cat_levels = cat_levels,
    cat_cols = as.integer(cat_cols_0),
    levels_target = tgt$levels_target
  )
  class(model_obj) <- "tabweave_model"

  list(
    model = model_obj,
    predictions = preds,
    oof_predictions = oof_preds,
    oof_mask = oof_mask,
    blend_weights = blend_weights,
    importances = imp,
    temp_scale = temp_scale,
    best_iteration = NA_integer_
  )
}

tabweave_predict <- function(model, X_test, n_threads = NULL) {
  load_tabweave()
  model <- .tabweave_extract_model(model)
  h <- .tabweave_ensure_handle(model)
  th <- if (!is.null(n_threads) && length(n_threads) == 1L && is.finite(n_threads)) {
    max(1L, as.integer(n_threads))
  } else if (!is.null(model$n_threads) && length(model$n_threads) == 1L && is.finite(model$n_threads)) {
    max(1L, as.integer(model$n_threads))
  } else {
    tabweave_default_threads()
  }
  X_te <- .tabweave_prepare_x_matrix(X_test, feature_names = model$feature_names, cat_levels = model$cat_levels)$mat
  d_cols_use <- if (!is.null(model$d_cols)) as.integer(model$d_cols) else as.integer(ncol(X_te))
  out_dim_use <- if (!is.null(model$out_dim)) as.integer(model$out_dim) else 1L
  preds <- .tw_call("r_tabweave_predict",
                    h, X_te,
                    d_cols_use, out_dim_use,
                    as.integer(th))
  .tabweave_format_preds(preds, model$task_id, model$levels_target)
}

predict.tabweave_model <- function(object, newdata, n_threads = NULL, ...) {
  tabweave_predict(object, newdata, n_threads = n_threads)
}

tabweave_predict_uncertainty <- function(model, X_test, n_threads = NULL) {
  load_tabweave()
  model <- .tabweave_extract_model(model)
  h <- .tabweave_ensure_handle(model)
  th <- if (!is.null(n_threads) && length(n_threads) == 1L && is.finite(n_threads)) {
    max(1L, as.integer(n_threads))
  } else if (!is.null(model$n_threads) && length(model$n_threads) == 1L && is.finite(model$n_threads)) {
    max(1L, as.integer(model$n_threads))
  } else {
    tabweave_default_threads()
  }
  X_te <- .tabweave_prepare_x_matrix(X_test, feature_names = model$feature_names, cat_levels = model$cat_levels)$mat
  d_cols_use <- if (!is.null(model$d_cols)) as.integer(model$d_cols) else as.integer(ncol(X_te))
  out_dim_use <- if (!is.null(model$out_dim)) as.integer(model$out_dim) else 1L
  res <- .tw_call("r_tabweave_predict_uncertainty",
                  h, X_te,
                  d_cols_use, out_dim_use,
                  as.integer(th))
  list(
    predictions = .tabweave_format_preds(res$predictions, model$task_id, model$levels_target),
    tree_std = as.numeric(res$tree_std),
    nn_std = as.numeric(res$nn_std)
  )
}

tabweave_predict_se <- function(model, X_test, n_threads = NULL) {
  load_tabweave()
  model <- .tabweave_extract_model(model)
  h <- .tabweave_ensure_handle(model)
  th <- if (!is.null(n_threads) && length(n_threads) == 1L && is.finite(n_threads)) {
    max(1L, as.integer(n_threads))
  } else if (!is.null(model$n_threads) && length(model$n_threads) == 1L && is.finite(model$n_threads)) {
    max(1L, as.integer(model$n_threads))
  } else {
    tabweave_default_threads()
  }
  X_te <- .tabweave_prepare_x_matrix(X_test, feature_names = model$feature_names, cat_levels = model$cat_levels)$mat
  d_cols_use <- if (!is.null(model$d_cols)) as.integer(model$d_cols) else as.integer(ncol(X_te))
  out_dim_use <- if (!is.null(model$out_dim)) as.integer(model$out_dim) else 1L
  res <- .tw_call("r_tabweave_predict_se",
                  h, X_te,
                  d_cols_use, out_dim_use,
                  as.integer(th))
  list(
    predictions = .tabweave_format_preds(res$predictions, model$task_id, model$levels_target),
    se = as.numeric(res$se)
  )
}

tabweave_serialize <- function(model) {
  load_tabweave()
  model <- .tabweave_extract_model(model)
  if (!is.null(model$raw_blob) && is.raw(model$raw_blob) && length(model$raw_blob) >= 16L) {
    return(model$raw_blob)
  }
  h <- .tabweave_ensure_handle(model)
  .tw_call("r_tabweave_serialize", h)
}

tabweave_pack <- function(model) {
  load_tabweave()
  m <- .tabweave_extract_model(model)
  if (is.null(m$raw_blob) || !is.raw(m$raw_blob) || length(m$raw_blob) < 16L) {
    h <- .tabweave_ensure_handle(m)
    m$raw_blob <- .tw_call("r_tabweave_serialize", h)
  }
  if (!is.environment(m$.cache)) {
    m$.cache <- new.env(parent = emptyenv())
  }
  if (is.list(model) && !inherits(model, "tabweave_model") && inherits(model$model, "tabweave_model")) {
    model$model <- m
    return(model)
  }
  m
}

tabweave_deserialize <- function(raw_blob,
                                 task = c("regression", "binary", "classification", "multiclass"),
                                 d_cols = NULL, out_dim = NULL, stage = 5L,
                                 n_threads = tabweave_default_threads(),
                                 feature_names = NULL, cat_levels = NULL, levels_target = NULL) {
  load_tabweave()
  if (!is.raw(raw_blob) || length(raw_blob) < 16L) {
    stop("raw_blob must be a non-empty raw vector (>= 16 bytes).")
  }
  task_id <- .tabweave_task_id(task)
  h <- .tw_call("r_tabweave_deserialize", raw_blob)
  d_use <- if (!is.null(d_cols)) as.integer(d_cols) else if (!is.null(feature_names)) as.integer(length(feature_names)) else NULL
  od_c <- tryCatch(as.integer(.tw_call("r_tabweave_out_dim", h)), error = function(e) NA_integer_)
  od_use <- if (!is.null(out_dim)) {
    as.integer(out_dim)
  } else if (is.finite(od_c) && od_c >= 1L) {
    od_c
  } else if (task_id == 2L && !is.null(levels_target)) {
    as.integer(length(levels_target))
  } else {
    1L
  }
  ts_c <- tryCatch(as.double(.tw_call("r_tabweave_temp_scale", h)), error = function(e) 1.0)
  if (!is.finite(ts_c)) ts_c <- 1.0
  model_obj <- list(
    handle = h,
    raw_blob = raw_blob,
    .cache = new.env(parent = emptyenv()),
    d_cols = d_use,
    out_dim = od_use,
    task_id = as.integer(task_id),
    stage = as.integer(stage),
    n_threads = as.integer(n_threads),
    temp_scale = ts_c,
    blend_weights = NULL,
    feature_names = feature_names,
    cat_levels = cat_levels,
    levels_target = levels_target
  )
  class(model_obj) <- "tabweave_model"
  model_obj
}

tabweave_save <- function(model, path) {
  packed <- tabweave_pack(model)
  saveRDS(packed, file = path)
  invisible(path)
}

tabweave_load <- function(path) {
  m <- readRDS(path)
  load_tabweave()
  inner <- .tabweave_extract_model(m)
  invisible(.tabweave_ensure_handle(inner))
  m
}

tabweave_fit_predict <- function(X_train, y_train, X_test,
                                 task = c("regression", "binary", "classification", "multiclass"),
                                 stage = 5L, num_classes = 1L,
                                 n_threads = tabweave_default_threads(), seed = 42L,
                                 verbose = 0L, metric = "auto", use_ts_refinement = NULL,
                                 preset = "balanced", k_folds = -1L,
                                 time_limit_sec = 0.0, surrogate_mode = FALSE,
                                 cat_cols = NULL, weights = NULL, active_folds = -1L) {
  load_tabweave()
  preset_id <- .tabweave_parse_preset(preset)
  k_folds_int <- suppressWarnings(as.integer(k_folds[1L]))
  if (is.na(k_folds_int)) k_folds_int <- -1L
  active_folds_int <- suppressWarnings(as.integer(active_folds[1L]))
  if (is.na(active_folds_int)) active_folds_int <- -1L
  tl <- suppressWarnings(as.double(time_limit_sec[1L]))
  if (!is.finite(tl) || tl < 0.0) tl <- 0.0
  task_id <- .tabweave_task_id(task)
  m_code <- .tabweave_resolve_metric_code(metric, task_id)
  if (!is.null(weights) || preset_id != 0L || k_folds_int > 0L || tl > 0.0 || isTRUE(surrogate_mode) || active_folds_int > 0L || m_code > 0L) {
    fit <- tabweave_train(
      X_train = X_train,
      y_train = y_train,
      X_val = X_test,
      task = task,
      stage = stage,
      num_classes = num_classes,
      n_threads = n_threads,
      seed = seed,
      verbose = verbose,
      metric = metric,
      use_ts_refinement = use_ts_refinement,
      preset = preset_id,
      k_folds = k_folds_int,
      time_limit_sec = tl,
      surrogate_mode = isTRUE(surrogate_mode),
      cat_cols = cat_cols,
      weights = weights,
      serializable = FALSE,
      active_folds = active_folds_int
    )
    on.exit({
      pkg <- .tabweave_env$dll_name
      has_destroy <- if (!is.null(pkg) && nzchar(pkg)) is.loaded("r_tabweave_destroy", PACKAGE = pkg) else is.loaded("r_tabweave_destroy")
      if (is.list(fit) && is.list(fit$model) && !is.null(fit$model$handle) && isTRUE(has_destroy)) {
        try(.tw_call("r_tabweave_destroy", fit$model$handle), silent = TRUE)
      }
    }, add = TRUE)
    return(fit$predictions)
  }

  use_ts <- .tabweave_resolve_use_ts(metric, task_id, use_ts_refinement = use_ts_refinement)
  verbose_int <- .tabweave_parse_verbose(verbose, 0L)

  tr_prep <- .tabweave_prepare_x_matrix(X_train)
  X_tr <- tr_prep$mat
  fnames <- colnames(X_tr)
  cat_cols_0 <- .tabweave_resolve_cat_cols(cat_cols, fnames, tr_prep$cat_cols, ncol(X_tr))
  X_te <- .tabweave_prepare_x_matrix(X_test, feature_names = fnames, cat_levels = tr_prep$cat_levels)$mat
  tgt <- .tabweave_prepare_target(y_train, task_id, num_class = num_classes)
  nc_use <- if (task_id == 2L) tgt$num_classes else 1L
  th_int <- suppressWarnings(as.integer(n_threads[1L]))
  if (is.na(th_int) || th_int < 1L) th_int <- 1L
  cat_arg <- if (length(cat_cols_0) > 0L) as.integer(cat_cols_0) else NULL

  out <- .tw_call("r_tabweave_fit_predict",
                  X_tr, tgt$y_num, X_te,
                  as.integer(task_id), as.integer(stage), as.integer(nc_use),
                  th_int, as.integer(seed), as.integer(use_ts), as.integer(verbose_int), cat_arg)
  .tabweave_format_preds(out, task_id, tgt$levels_target)
}

register_tabweave_evaluator <- function(name = "tabweave", stage = 5L,
                                        register_stages = TRUE, register_tuners = TRUE) {
  if (!requireNamespace("evoFE", quietly = TRUE)) {
    stop("The 'evoFE' package must be installed to register TabWeave as an evaluator.")
  }
  load_tabweave()

  make_train_fn <- function(default_stage) {
    function(x_train, y_train, x_val = NULL, task = "regression",
             threads = tabweave_default_threads(), num_class = NULL, nrounds = 50, ...) {
      extra <- list(...)
      th <- threads
      for (k in c("threads", "nthreads", "nthread", "num_threads", "n_jobs")) {
        if (!is.null(extra[[k]]) && length(extra[[k]]) == 1L && is.finite(extra[[k]])) th <- as.integer(extra[[k]])
      }
      st <- default_stage
      for (k in c("tabweave_stage", "stage")) {
        if (!is.null(extra[[k]]) && length(extra[[k]]) == 1L && is.finite(extra[[k]])) st <- as.integer(extra[[k]])
      }
      seed_val <- if (!is.null(extra$tabweave_seed) && length(extra$tabweave_seed) == 1L && is.finite(extra$tabweave_seed)) {
        as.integer(extra$tabweave_seed)
      } else if (!is.null(extra$seed) && length(extra$seed) == 1L && is.finite(extra$seed)) {
        as.integer(extra$seed)
      } else {
        42L
      }
      metric_val <- if (!is.null(extra$metric)) extra$metric else "auto"
      use_ts_opt <- extra$use_ts_refinement
      verbose_int <- .tabweave_resolve_verbose(extra)
      w_val <- NULL
      for (wk in c("weights", "sample_weight", "sample_weights", "adv_weights", "obs_weights")) {
        if (!is.null(extra[[wk]])) {
          w_val <- extra[[wk]]
          break
        }
      }
      ser_flag <- if (!is.null(extra$serializable)) isTRUE(extra$serializable) else TRUE
      tw_extra_opts <- if (is.list(extra$extra_opts)) extra$extra_opts else list()
      for (k in .tabweave_extra_opt_names) {
        if (!is.null(extra[[k]])) tw_extra_opts[[k]] <- extra[[k]]
      }
      fit <- tabweave_train(
        X_train = x_train,
        y_train = y_train,
        X_val = x_val,
        task = task,
        stage = st,
        num_classes = if (!is.null(num_class)) as.integer(num_class) else 1L,
        n_threads = max(1L, as.integer(th)),
        seed = seed_val,
        verbose = verbose_int,
        metric = metric_val,
        use_ts_refinement = use_ts_opt,
        max_depth = .tabweave_opt_num(extra$max_depth, -1.0),
        max_leaves = .tabweave_opt_num(extra$max_leaves, -1.0),
        n_rounds = .tabweave_opt_num(extra$n_rounds, -1.0),
        tree_lr = .tabweave_opt_num(extra$tree_lr, -1.0),
        lambda_level = .tabweave_opt_num(extra$lambda_level, -1.0),
        subsample = .tabweave_opt_num(extra$subsample, -1.0),
        colsample = .tabweave_opt_num(extra$colsample, -1.0),
        hidden_dim = .tabweave_opt_num(extra$hidden_dim, -1.0),
        trunk_lr = .tabweave_opt_num(extra$trunk_lr, -1.0),
        weight_decay = .tabweave_opt_num(extra$weight_decay, -1.0),
        min_child_cnt = .tabweave_opt_num(extra$min_child_cnt, -1.0),
        enable_regime_gain = .tabweave_opt_num(extra$enable_regime_gain, -1.0),
        regime_alpha = .tabweave_opt_num(extra$regime_alpha, -1.0),
        lambda_l1 = .tabweave_opt_num(extra$lambda_l1, -1.0),
        min_split_t2 = .tabweave_opt_num(extra$min_split_t2, -1.0),
        colsample_bynode = .tabweave_opt_num(extra$colsample_bynode, -1.0),
        nystrom_bw_mult = .tabweave_opt_num(extra$nystrom_bw_mult, -1.0),
        direct_hidden_dim = .tabweave_opt_num(extra$direct_hidden_dim, -1.0),
        k_pathways = .tabweave_opt_num(extra$k_pathways, -1.0),
        nn_wd_mult = .tabweave_opt_num(extra$nn_wd_mult, -1.0),
        nn_dropout_mult = .tabweave_opt_num(extra$nn_dropout_mult, -1.0),
        obv_depth = .tabweave_opt_num(extra$obv_depth, -1.0),
        obv_rounds = .tabweave_opt_num(extra$obv_rounds, -1.0),
        preset = if (!is.null(extra$preset)) extra$preset else "balanced",
        k_folds = .tabweave_opt_num(extra$k_folds, -1.0),
        time_limit_sec = .tabweave_opt_num(extra$time_limit_sec, 0.0),
        surrogate_mode = isTRUE(extra$surrogate_mode),
        cat_cols = extra$cat_cols,
        weights = w_val,
        serializable = ser_flag,
        y_val = extra$y_val,
        active_folds = .tabweave_opt_num(extra$active_folds, -1.0),
        extra_opts = if (length(tw_extra_opts) > 0L) tw_extra_opts else NULL
      )
      if (isFALSE(extra$compute_importances)) {
        fit$importances <- NULL
      }
      fit
    }
  }

  predict_fn <- function(model, x_new, task, ...) {
    extra <- list(...)
    th <- NULL
    for (k in c("threads", "nthreads", "nthread", "num_threads", "n_jobs")) {
      if (!is.null(extra[[k]]) && length(extra[[k]]) == 1L && is.finite(extra[[k]])) th <- as.integer(extra[[k]])
    }
    tabweave_predict(model, x_new, n_threads = th)
  }

  cleanup_fn <- function(model) {
    m <- .tabweave_extract_model(model)
    pkg <- .tabweave_env$dll_name
    has_destroy <- if (!is.null(pkg) && nzchar(pkg)) is.loaded("r_tabweave_destroy", PACKAGE = pkg) else is.loaded("r_tabweave_destroy")
    if (is.list(m) && isTRUE(has_destroy)) {
      if (!is.null(m$handle)) {
        try(.tw_call("r_tabweave_destroy", m$handle), silent = TRUE)
      }
      if (is.environment(m$.cache) && !is.null(m$.cache$handle)) {
        try(.tw_call("r_tabweave_destroy", m$.cache$handle), silent = TRUE)
        m$.cache$handle <- NULL
      }
    }
    invisible(NULL)
  }

  traits <- list(is_tree = FALSE, iteration_param = NULL, scale_iterations_with_data = FALSE, fidelity_param = "active_folds")

  evoFE::register_evaluator(
    name = name,
    train_func = make_train_fn(as.integer(stage)),
    predict_func = predict_fn,
    cleanup_func = cleanup_fn,
    traits = traits
  )

  if (isTRUE(register_stages)) {
    for (st in 1:5) {
      st_name <- sprintf("%s_v0.%d", name, st)
      if (st_name != name) {
        evoFE::register_evaluator(
          name = st_name,
          train_func = make_train_fn(as.integer(st)),
          predict_func = predict_fn,
          cleanup_func = cleanup_fn,
          traits = traits
        )
      }
    }
  }

  if (isTRUE(register_tuners) && exists("make_tunable", envir = asNamespace("evoFE"), inherits = FALSE)) {
    evoFE::make_tunable(
      base_model_name = name,
      param_ranges = list(
        tree_lr          = list(type = "numeric", lower = 0.02, upper = 0.14, log = TRUE),
        max_depth        = list(type = "integer", lower = 4L, upper = 10L),
        max_leaves       = list(type = "integer", lower = 16L, upper = 128L),
        lambda_level     = list(type = "numeric", lower = 0.5, upper = 12.0, log = TRUE),
        lambda_l1        = list(type = "numeric", lower = 0.0, upper = 1.5),
        min_split_t2     = list(type = "numeric", lower = 0.6, upper = 2.5, log = TRUE),
        colsample_bynode = list(type = "numeric", lower = 0.45, upper = 1.0),
        regime_alpha     = list(type = "numeric", lower = 0.0, upper = 1.0),
        trunk_lr         = list(type = "numeric", lower = 3e-3, upper = 2.5e-2, log = TRUE),
        nn_wd_mult       = list(type = "numeric", lower = 0.25, upper = 4.0, log = TRUE)
      ),
      tuner_name = paste0(name, "_mbo")
    )
    evoFE::make_tunable(
      base_model_name = name,
      param_ranges = list(
        nystrom_bw_mult     = list(type = "numeric", lower = 0.5, upper = 2.0, log = TRUE),
        smooth_nystrom_mult = list(type = "discrete", values = c(0.0, 0.5, 1.0, 1.5)),
        smooth_lambda_mult  = list(type = "numeric", lower = 0.25, upper = 4.0, log = TRUE),
        tree_lr             = list(type = "numeric", lower = 0.015, upper = 0.12, log = TRUE),
        max_depth           = list(type = "integer", lower = 3L, upper = 9L),
        max_leaves          = list(type = "integer", lower = 12L, upper = 128L),
        lambda_level        = list(type = "numeric", lower = 0.1, upper = 8.0, log = TRUE),
        lambda_l1           = list(type = "numeric", lower = 0.0, upper = 1.5),
        min_split_t2        = list(type = "numeric", lower = 0.05, upper = 2.5, log = TRUE),
        min_child_hess      = list(type = "numeric", lower = 0.5, upper = 16.0, log = TRUE),
        subsample           = list(type = "numeric", lower = 0.60, upper = 1.0),
        colsample_bynode    = list(type = "numeric", lower = 0.50, upper = 1.0),
        enable_regime_gain  = list(type = "discrete", values = c(0L, 1L)),
        regime_alpha        = list(type = "numeric", lower = 0.0, upper = 1.0),
        obv_depth           = list(type = "integer", lower = 4L, upper = 7L),
        direct_hidden_dim   = list(type = "discrete", values = c(128L, 192L, 256L, 384L, 512L)),
        k_pathways          = list(type = "discrete", values = c(8L, 16L, 24L, 32L)),
        nn_n_layers         = list(type = "discrete", values = c(2L, 3L)),
        nn_ple_bins         = list(type = "discrete", values = c(8L, 12L, 16L, 24L)),
        nn_label_smoothing  = list(type = "discrete", values = c(0.0, 0.02, 0.05)),
        trunk_lr            = list(type = "numeric", lower = 1e-3, upper = 2.0e-2, log = TRUE),
        nn_wd_mult          = list(type = "numeric", lower = 0.08, upper = 3.0, log = TRUE),
        nn_dropout_mult     = list(type = "numeric", lower = 0.0, upper = 1.4),
        glt_r_eval          = list(type = "discrete", values = c(1024L, 2048L, 4096L, 8192L, 16384L)),
        glt_top_k           = list(type = "discrete", values = c(16L, 32L, 64L, 96L, 128L)),
        glt_bw_mult         = list(type = "numeric", lower = 0.5, upper = 2.0, log = TRUE),
        glt_lambda_0        = list(type = "numeric", lower = 0.1, upper = 8.0, log = TRUE),
        glt_tangent_dim     = list(type = "discrete", values = c(0L, 4L, 8L, 12L)),
        refine_lr_mult      = list(type = "numeric", lower = 0.4, upper = 2.5, log = TRUE),
        blend_t_mult        = list(type = "numeric", lower = 0.25, upper = 1.5, log = TRUE),
        blend_pen_mult      = list(type = "numeric", lower = 0.15, upper = 4.0, log = TRUE),
        blend_prior_mode    = list(type = "discrete", values = c(0L, 1L)),
        blend_gate_max      = list(type = "discrete", values = c(0.0, 0.25, 0.45, 0.75))
      ),
      tuner_name = paste0(name, "_tabarena")
    )
  }

  invisible(evoFE::list_evaluators())
}

# ---------------------------------------------------------------------------
# Standalone Geodesic Lattice Transport (GLT) R API + evoFE Evaluator Registration
# ---------------------------------------------------------------------------

.glt_extract_model <- function(model) {
  if (is.list(model) && !inherits(model, "glt_model") && inherits(model$model, "glt_model")) {
    return(model$model)
  }
  model
}

.glt_ensure_handle <- function(model) {
  load_tabweave()
  if (is.null(model) || !is.list(model)) {
    stop("Invalid GLT model object.")
  }
  if (!is.null(model$handle) && !isTRUE(.tw_call("r_glt_is_null_ptr", model$handle))) {
    return(model$handle)
  }
  if (is.environment(model$.cache) && !is.null(model$.cache$handle) &&
      !isTRUE(.tw_call("r_glt_is_null_ptr", model$.cache$handle))) {
    return(model$.cache$handle)
  }
  if (!is.null(model$raw_blob) && is.raw(model$raw_blob) && length(model$raw_blob) >= 16L) {
    h_new <- .tw_call("r_glt_deserialize", model$raw_blob)
    if (is.environment(model$.cache)) {
      model$.cache$handle <- h_new
    }
    return(h_new)
  }
  stop("GLT model handle is NULL and no serialized raw_blob is available (train with serializable = TRUE or use glt_pack()).")
}

glt_train <- function(X_train, y_train, X_val = NULL,
                      task = c("regression", "binary", "classification", "multiclass"),
                      num_classes = 1L,
                      n_threads = tabweave_default_threads(), seed = 42L,
                      verbose = 0L, metric = "auto", use_ts_refinement = NULL,
                      n_landmarks = -1L, top_k = -1L, tangent_dim = -1L,
                      emb_dim = -1L, hidden_dim = -1L, max_steps = -1L,
                      metric_lr = -1.0, weight_decay = -1.0,
                      lambda_0 = -1.0, bw_mult = -1.0,
                      max_cliffs = -1L, n_heads = -1L,
                      preset = "balanced", k_folds = -1L,
                      time_limit_sec = 0.0, surrogate_mode = FALSE,
                      cat_cols = NULL, weights = NULL, serializable = TRUE,
                      y_val = NULL, active_folds = -1L,
                      extra_opts = NULL, ...) {
  load_tabweave()
  task_id <- .tabweave_task_id(task)
  use_ts <- .tabweave_resolve_use_ts(metric, task_id, use_ts_refinement = use_ts_refinement)
  tr_prep <- .tabweave_prepare_x_matrix(X_train)
  X_tr <- tr_prep$mat
  fnames <- colnames(X_tr)
  cat_levels <- tr_prep$cat_levels
  cat_cols_0 <- .tabweave_resolve_cat_cols(cat_cols, fnames, tr_prep$cat_cols, ncol(X_tr))
  X_va <- .tabweave_prepare_x_matrix(X_val, feature_names = fnames, cat_levels = cat_levels)$mat

  w_vec <- NULL
  if (!is.null(weights)) {
    w_vec <- as.double(weights)
    if (length(w_vec) != nrow(X_tr)) stop(sprintf("weights length (%d) does not match nrow(X_train) (%d).", length(w_vec), nrow(X_tr)))
    if (any(!is.finite(w_vec)) || any(w_vec < 0.0) || sum(w_vec) <= 0.0) stop("weights must be finite, non-negative, with positive sum.")
  }

  tgt <- .tabweave_prepare_target(y_train, task_id, num_class = num_classes)
  nc_use <- if (task_id == 2L) tgt$num_classes else 1L
  n_threads <- suppressWarnings(as.integer(n_threads[1L]))
  if (is.na(n_threads) || n_threads < 1L) n_threads <- 1L
  verbose_int <- .tabweave_parse_verbose(verbose, 0L)

  params_vec <- as.double(c(
    .tabweave_opt_num(n_landmarks, -1.0),
    .tabweave_opt_num(top_k, -1.0),
    .tabweave_opt_num(tangent_dim, -1.0),
    .tabweave_opt_num(emb_dim, -1.0),
    .tabweave_opt_num(hidden_dim, -1.0),
    .tabweave_opt_num(max_steps, -1.0),
    .tabweave_opt_num(metric_lr, -1.0),
    .tabweave_opt_num(weight_decay, -1.0),
    .tabweave_opt_num(lambda_0, -1.0),
    .tabweave_opt_num(bw_mult, -1.0),
    .tabweave_opt_num(max_cliffs, -1.0),
    .tabweave_opt_num(n_heads, -1.0),
    as.double(.tabweave_parse_preset(preset)),
    .tabweave_opt_num(k_folds, -1.0),
    .tabweave_opt_num(time_limit_sec, 0.0),
    if (isTRUE(surrogate_mode)) 1.0 else 0.0,
    .tabweave_opt_num(active_folds, -1.0)
  ))

  y_va_num <- NULL
  if (!is.null(X_va) && !is.null(y_val) && length(y_val) == nrow(X_va)) {
    y_va_try <- tryCatch({
      if (task_id == 0L) as.double(y_val)
      else if (task_id == 1L) {
        if (!is.null(tgt$levels_target) && length(tgt$levels_target) == 2L && (is.factor(y_val) || is.character(y_val))) {
          as.double(as.character(y_val) == tgt$levels_target[2L])
        } else as.double(as.numeric(y_val) > 0.5)
      } else {
        if (!is.null(tgt$levels_target) && (is.factor(y_val) || is.character(y_val))) {
          idx <- match(as.character(y_val), tgt$levels_target) - 1L
          if (any(is.na(idx))) NULL else as.double(idx)
        } else as.double(as.integer(y_val))
      }
    }, error = function(e) NULL)
    if (!is.null(y_va_try) && length(y_va_try) == nrow(X_va) && all(is.finite(y_va_try))) y_va_num <- y_va_try
  }

  merged_extra_opts <- .tabweave_merge_extra_opts(extra_opts, list(...))
  m_code <- .tabweave_resolve_metric_code(metric, task_id)
  eff_m_code <- 0L
  if (!is.null(merged_extra_opts) && !is.null(merged_extra_opts$eval_metric_code)) {
    eff_m_code <- as.integer(merged_extra_opts$eval_metric_code[1L])
  } else if (m_code > 0L) {
    if (is.null(merged_extra_opts)) merged_extra_opts <- list()
    merged_extra_opts$eval_metric_code <- as.integer(m_code)
    eff_m_code <- m_code
  }
  if (eff_m_code %in% c(1L, 2L)) {
    if (is.null(merged_extra_opts)) merged_extra_opts <- list()
    ls_cur <- merged_extra_opts$nn_label_smoothing
    if (is.null(ls_cur) || length(ls_cur) == 0L || is.na(ls_cur[1L]) || as.numeric(ls_cur[1L]) < 0.0) {
      merged_extra_opts$nn_label_smoothing <- 0.0
    }
  }
  cat_arg <- if (length(cat_cols_0) > 0L) as.integer(cat_cols_0) else NULL
  raw <- .tw_call("r_glt_train",
                  X_tr, tgt$y_num, X_va,
                  as.integer(task_id), as.integer(nc_use),
                  as.integer(n_threads), as.integer(seed), params_vec,
                  as.integer(verbose_int), as.integer(use_ts), w_vec, cat_arg, y_va_num,
                  merged_extra_opts)

  imp <- as.numeric(raw$importances)
  if (!is.null(fnames) && length(fnames) == length(imp)) names(imp) <- fnames

  preds <- .tabweave_format_preds(raw$predictions, task_id, tgt$levels_target)
  oof_preds <- .tabweave_format_preds(raw$oof_predictions, task_id, tgt$levels_target)
  oof_mask <- .tabweave_oof_mask(oof_preds)
  oof_neff <- if (!is.null(raw$oof_neff)) as.numeric(raw$oof_neff) else NULL
  temp_scale <- as.numeric(raw$temp_scale)
  raw_blob <- if (isTRUE(serializable)) .tw_call("r_glt_serialize", raw$handle) else NULL

  model_obj <- list(
    handle = raw$handle,
    raw_blob = raw_blob,
    .cache = new.env(parent = emptyenv()),
    d_cols = as.integer(raw$d_cols),
    out_dim = as.integer(raw$out_dim),
    task_id = as.integer(task_id),
    n_threads = as.integer(n_threads),
    temp_scale = temp_scale,
    feature_names = fnames,
    cat_levels = cat_levels,
    cat_cols = as.integer(cat_cols_0),
    levels_target = tgt$levels_target
  )
  class(model_obj) <- "glt_model"

  list(
    model = model_obj,
    predictions = preds,
    oof_predictions = oof_preds,
    oof_mask = oof_mask,
    oof_neff = oof_neff,
    importances = imp,
    temp_scale = temp_scale,
    best_iteration = NA_integer_
  )
}

glt_predict <- function(model, X_test, n_threads = NULL) {
  load_tabweave()
  model <- .glt_extract_model(model)
  h <- .glt_ensure_handle(model)
  th <- if (!is.null(n_threads) && length(n_threads) == 1L && is.finite(n_threads)) max(1L, as.integer(n_threads))
        else if (!is.null(model$n_threads) && length(model$n_threads) == 1L && is.finite(model$n_threads)) max(1L, as.integer(model$n_threads))
        else tabweave_default_threads()
  X_te <- .tabweave_prepare_x_matrix(X_test, feature_names = model$feature_names, cat_levels = model$cat_levels)$mat
  d_cols_use <- if (!is.null(model$d_cols)) as.integer(model$d_cols) else as.integer(ncol(X_te))
  out_dim_use <- if (!is.null(model$out_dim)) as.integer(model$out_dim) else 1L
  preds <- .tw_call("r_glt_predict", h, X_te, d_cols_use, out_dim_use, as.integer(th))
  .tabweave_format_preds(preds, model$task_id, model$levels_target)
}

predict.glt_model <- function(object, newdata, n_threads = NULL, ...) {
  glt_predict(object, newdata, n_threads = n_threads)
}

glt_predict_se <- function(model, X_test, n_threads = NULL) {
  load_tabweave()
  model <- .glt_extract_model(model)
  h <- .glt_ensure_handle(model)
  th <- if (!is.null(n_threads) && length(n_threads) == 1L && is.finite(n_threads)) max(1L, as.integer(n_threads))
        else if (!is.null(model$n_threads) && length(model$n_threads) == 1L && is.finite(model$n_threads)) max(1L, as.integer(model$n_threads))
        else tabweave_default_threads()
  X_te <- .tabweave_prepare_x_matrix(X_test, feature_names = model$feature_names, cat_levels = model$cat_levels)$mat
  d_cols_use <- if (!is.null(model$d_cols)) as.integer(model$d_cols) else as.integer(ncol(X_te))
  out_dim_use <- if (!is.null(model$out_dim)) as.integer(model$out_dim) else 1L
  res <- .tw_call("r_glt_predict_se", h, X_te, d_cols_use, out_dim_use, as.integer(th))
  list(
    predictions = .tabweave_format_preds(res$predictions, model$task_id, model$levels_target),
    se = as.numeric(res$se),
    neff = as.numeric(res$neff)
  )
}

glt_serialize <- function(model) {
  load_tabweave()
  model <- .glt_extract_model(model)
  if (!is.null(model$raw_blob) && is.raw(model$raw_blob) && length(model$raw_blob) >= 16L) {
    return(model$raw_blob)
  }
  .tw_call("r_glt_serialize", .glt_ensure_handle(model))
}

glt_pack <- function(model) {
  load_tabweave()
  m <- .glt_extract_model(model)
  if (is.null(m$raw_blob) || !is.raw(m$raw_blob) || length(m$raw_blob) < 16L) {
    m$raw_blob <- .tw_call("r_glt_serialize", .glt_ensure_handle(m))
  }
  if (!is.environment(m$.cache)) m$.cache <- new.env(parent = emptyenv())
  if (is.list(model) && !inherits(model, "glt_model") && inherits(model$model, "glt_model")) {
    model$model <- m
    return(model)
  }
  m
}

glt_deserialize <- function(raw_blob,
                            task = c("regression", "binary", "classification", "multiclass"),
                            d_cols = NULL, out_dim = NULL,
                            n_threads = tabweave_default_threads(),
                            feature_names = NULL, cat_levels = NULL, levels_target = NULL) {
  load_tabweave()
  if (!is.raw(raw_blob) || length(raw_blob) < 16L) stop("raw_blob must be a non-empty raw vector (>= 16 bytes).")
  task_id <- .tabweave_task_id(task)
  h <- .tw_call("r_glt_deserialize", raw_blob)
  d_use <- if (!is.null(d_cols)) as.integer(d_cols) else if (!is.null(feature_names)) as.integer(length(feature_names)) else NULL
  od_use <- if (!is.null(out_dim)) as.integer(out_dim) else if (task_id == 2L && !is.null(levels_target)) as.integer(length(levels_target)) else 1L
  model_obj <- list(
    handle = h, raw_blob = raw_blob, .cache = new.env(parent = emptyenv()),
    d_cols = d_use, out_dim = od_use, task_id = as.integer(task_id),
    n_threads = as.integer(n_threads), temp_scale = 1.0,
    feature_names = feature_names, cat_levels = cat_levels, levels_target = levels_target
  )
  class(model_obj) <- "glt_model"
  model_obj
}

glt_save <- function(model, path) {
  saveRDS(glt_pack(model), file = path)
  invisible(path)
}

glt_load <- function(path) {
  m <- readRDS(path)
  load_tabweave()
  invisible(.glt_ensure_handle(.glt_extract_model(m)))
  m
}

glt_fit_predict <- function(X_train, y_train, X_test,
                            task = c("regression", "binary", "classification", "multiclass"),
                            num_classes = 1L, n_threads = tabweave_default_threads(), seed = 42L,
                            verbose = 0L, metric = "auto", use_ts_refinement = NULL,
                            preset = "balanced", k_folds = -1L, time_limit_sec = 0.0,
                            surrogate_mode = FALSE, cat_cols = NULL, weights = NULL,
                            active_folds = -1L) {
  load_tabweave()
  preset_id <- .tabweave_parse_preset(preset)
  k_folds_int <- suppressWarnings(as.integer(k_folds[1L]))
  if (is.na(k_folds_int)) k_folds_int <- -1L
  active_folds_int <- suppressWarnings(as.integer(active_folds[1L]))
  if (is.na(active_folds_int)) active_folds_int <- -1L
  tl <- suppressWarnings(as.double(time_limit_sec[1L]))
  if (!is.finite(tl) || tl < 0.0) tl <- 0.0
  if (!is.null(weights) || preset_id != 0L || k_folds_int > 0L || tl > 0.0 || isTRUE(surrogate_mode) || active_folds_int > 0L) {
    fit <- glt_train(
      X_train = X_train, y_train = y_train, X_val = X_test,
      task = task, num_classes = num_classes, n_threads = n_threads, seed = seed,
      verbose = verbose, metric = metric, use_ts_refinement = use_ts_refinement,
      preset = preset_id, k_folds = k_folds_int, time_limit_sec = tl,
      surrogate_mode = isTRUE(surrogate_mode), cat_cols = cat_cols, weights = weights,
      serializable = FALSE, active_folds = active_folds_int
    )
    on.exit({
      pkg <- .tabweave_env$dll_name
      has_destroy <- if (!is.null(pkg) && nzchar(pkg)) is.loaded("r_glt_destroy", PACKAGE = pkg) else is.loaded("r_glt_destroy")
      if (is.list(fit) && is.list(fit$model) && !is.null(fit$model$handle) && isTRUE(has_destroy)) {
        try(.tw_call("r_glt_destroy", fit$model$handle), silent = TRUE)
      }
    }, add = TRUE)
    return(fit$predictions)
  }
  task_id <- .tabweave_task_id(task)
  use_ts <- .tabweave_resolve_use_ts(metric, task_id, use_ts_refinement = use_ts_refinement)
  verbose_int <- .tabweave_parse_verbose(verbose, 0L)
  tr_prep <- .tabweave_prepare_x_matrix(X_train)
  X_tr <- tr_prep$mat
  fnames <- colnames(X_tr)
  cat_cols_0 <- .tabweave_resolve_cat_cols(cat_cols, fnames, tr_prep$cat_cols, ncol(X_tr))
  X_te <- .tabweave_prepare_x_matrix(X_test, feature_names = fnames, cat_levels = tr_prep$cat_levels)$mat
  tgt <- .tabweave_prepare_target(y_train, task_id, num_class = num_classes)
  nc_use <- if (task_id == 2L) tgt$num_classes else 1L
  th_int <- suppressWarnings(as.integer(n_threads[1L]))
  if (is.na(th_int) || th_int < 1L) th_int <- 1L
  cat_arg <- if (length(cat_cols_0) > 0L) as.integer(cat_cols_0) else NULL
  out <- .tw_call("r_glt_fit_predict",
                  X_tr, tgt$y_num, X_te,
                  as.integer(task_id), as.integer(nc_use),
                  th_int, as.integer(seed), as.integer(use_ts), as.integer(verbose_int), cat_arg)
  .tabweave_format_preds(out, task_id, tgt$levels_target)
}

register_glt_evaluator <- function(name = "glt", preset = "balanced",
                                   register_presets = TRUE, register_tuners = TRUE) {
  if (!requireNamespace("evoFE", quietly = TRUE)) {
    stop("The 'evoFE' package must be installed to register GLT as an evaluator.")
  }
  load_tabweave()

  make_train_fn <- function(default_preset) {
    function(x_train, y_train, x_val = NULL, task = "regression",
             threads = tabweave_default_threads(), num_class = NULL, nrounds = 50, ...) {
      extra <- list(...)
      th <- threads
      for (k in c("threads", "nthreads", "nthread", "num_threads", "n_jobs")) {
        if (!is.null(extra[[k]]) && length(extra[[k]]) == 1L && is.finite(extra[[k]])) th <- as.integer(extra[[k]])
      }
      seed_val <- if (!is.null(extra$glt_seed) && length(extra$glt_seed) == 1L && is.finite(extra$glt_seed)) as.integer(extra$glt_seed)
                  else if (!is.null(extra$seed) && length(extra$seed) == 1L && is.finite(extra$seed)) as.integer(extra$seed)
                  else 42L
      metric_val <- if (!is.null(extra$metric)) extra$metric else "auto"
      verbose_int <- .tabweave_resolve_verbose(extra)
      w_val <- NULL
      for (wk in c("weights", "sample_weight", "sample_weights", "adv_weights", "obs_weights")) {
        if (!is.null(extra[[wk]])) { w_val <- extra[[wk]]; break }
      }
      ser_flag <- if (!is.null(extra$serializable)) isTRUE(extra$serializable) else TRUE
      glt_extra_opts <- if (is.list(extra$extra_opts)) extra$extra_opts else list()
      for (k in .glt_extra_opt_names) {
        if (!is.null(extra[[k]])) glt_extra_opts[[k]] <- extra[[k]]
      }
      fit <- glt_train(
        X_train = x_train, y_train = y_train, X_val = x_val, task = task,
        num_classes = if (!is.null(num_class)) as.integer(num_class) else 1L,
        n_threads = max(1L, as.integer(th)), seed = seed_val,
        verbose = verbose_int, metric = metric_val, use_ts_refinement = extra$use_ts_refinement,
        n_landmarks = .tabweave_opt_num(extra$n_landmarks, -1.0),
        top_k = .tabweave_opt_num(extra$top_k, -1.0),
        tangent_dim = .tabweave_opt_num(extra$tangent_dim, -1.0),
        emb_dim = .tabweave_opt_num(extra$emb_dim, -1.0),
        hidden_dim = .tabweave_opt_num(extra$hidden_dim, -1.0),
        max_steps = .tabweave_opt_num(extra$max_steps, -1.0),
        metric_lr = .tabweave_opt_num(extra$metric_lr, -1.0),
        weight_decay = .tabweave_opt_num(extra$weight_decay, -1.0),
        lambda_0 = .tabweave_opt_num(extra$lambda_0, -1.0),
        bw_mult = .tabweave_opt_num(extra$bw_mult, -1.0),
        max_cliffs = .tabweave_opt_num(extra$max_cliffs, -1.0),
        n_heads = .tabweave_opt_num(extra$n_heads, -1.0),
        preset = if (!is.null(extra$preset)) extra$preset else default_preset,
        k_folds = .tabweave_opt_num(extra$k_folds, -1.0),
        time_limit_sec = .tabweave_opt_num(extra$time_limit_sec, 0.0),
        surrogate_mode = isTRUE(extra$surrogate_mode),
        cat_cols = extra$cat_cols, weights = w_val, serializable = ser_flag, y_val = extra$y_val,
        active_folds = .tabweave_opt_num(extra$active_folds, -1.0),
        extra_opts = if (length(glt_extra_opts) > 0L) glt_extra_opts else NULL
      )
      if (isFALSE(extra$compute_importances)) fit$importances <- NULL
      fit
    }
  }

  predict_fn <- function(model, x_new, task, ...) {
    extra <- list(...)
    th <- NULL
    for (k in c("threads", "nthreads", "nthread", "num_threads", "n_jobs")) {
      if (!is.null(extra[[k]]) && length(extra[[k]]) == 1L && is.finite(extra[[k]])) th <- as.integer(extra[[k]])
    }
    glt_predict(model, x_new, n_threads = th)
  }

  cleanup_fn <- function(model) {
    m <- .glt_extract_model(model)
    pkg <- .tabweave_env$dll_name
    has_destroy <- if (!is.null(pkg) && nzchar(pkg)) is.loaded("r_glt_destroy", PACKAGE = pkg) else is.loaded("r_glt_destroy")
    if (is.list(m) && isTRUE(has_destroy)) {
      if (!is.null(m$handle)) try(.tw_call("r_glt_destroy", m$handle), silent = TRUE)
      if (is.environment(m$.cache) && !is.null(m$.cache$handle)) {
        try(.tw_call("r_glt_destroy", m$.cache$handle), silent = TRUE)
        m$.cache$handle <- NULL
      }
    }
    invisible(NULL)
  }

  traits <- list(is_tree = FALSE, iteration_param = NULL, scale_iterations_with_data = FALSE, fidelity_param = "active_folds")
  evoFE::register_evaluator(name = name, train_func = make_train_fn(preset),
                          predict_func = predict_fn, cleanup_func = cleanup_fn, traits = traits)

  if (isTRUE(register_presets)) {
    for (pr_id in c("fast", "best")) {
      pr_name <- paste0(name, "_", pr_id)
      if (pr_name != name) {
        evoFE::register_evaluator(name = pr_name, train_func = make_train_fn(pr_id),
                                predict_func = predict_fn, cleanup_func = cleanup_fn, traits = traits)
      }
    }
  }

  if (isTRUE(register_tuners) && exists("make_tunable", envir = asNamespace("evoFE"), inherits = FALSE)) {
    evoFE::make_tunable(
      base_model_name = name,
      param_ranges = list(
        top_k       = list(type = "integer", lower = 24L, upper = 128L),
        tangent_dim = list(type = "integer", lower = 0L, upper = 8L),
        emb_dim     = list(type = "integer", lower = 4L, upper = 24L),
        hidden_dim  = list(type = "integer", lower = 16L, upper = 64L),
        metric_lr   = list(type = "numeric", lower = 8e-3, upper = 8e-2, log = TRUE),
        lambda_0    = list(type = "numeric", lower = 0.05, upper = 2.0, log = TRUE),
        bw_mult     = list(type = "numeric", lower = 0.5, upper = 2.0, log = TRUE),
        max_cliffs  = list(type = "integer", lower = 4L, upper = 32L)
      ),
      tuner_name = paste0(name, "_mbo")
    )
    evoFE::make_tunable(
      base_model_name = name,
      param_ranges = list(
        top_k                = list(type = "integer", lower = 24L, upper = 128L),
        tangent_dim          = list(type = "integer", lower = 0L, upper = 8L),
        emb_dim              = list(type = "integer", lower = 4L, upper = 24L),
        hidden_dim           = list(type = "integer", lower = 16L, upper = 64L),
        metric_lr            = list(type = "numeric", lower = 8e-3, upper = 8e-2, log = TRUE),
        weight_decay         = list(type = "numeric", lower = 1e-5, upper = 1e-2, log = TRUE),
        lambda_0             = list(type = "numeric", lower = 0.05, upper = 2.0, log = TRUE),
        bw_mult              = list(type = "numeric", lower = 0.5, upper = 2.0, log = TRUE),
        max_cliffs           = list(type = "integer", lower = 4L, upper = 32L),
        n_heads              = list(type = "integer", lower = 1L, upper = 3L),
        r_eval               = list(type = "discrete", values = c(1024L, 2048L, 4096L, 8192L, 16384L)),
        manifold_max_support = list(type = "discrete", values = c(4096L, 8192L, 16384L, 32768L))
      ),
      tuner_name = paste0(name, "_tabarena")
    )
  }

  invisible(evoFE::list_evaluators())
}

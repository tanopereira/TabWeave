# Standalone R entrypoint for Geodesic Lattice Transport (GLT) & evoFE integration.
# Usage:
#   source("bindings/r/glt.R")
#   load_tabweave()
#   register_glt_evaluator()   # registers "glt", "glt_fast", "glt_best", "glt_mbo", "glt_tabarena" in evoFE

if (!exists("glt_train", mode = "function")) {
  .glt_r_this_dir <- function() {
    frames <- sys.frames()
    for (i in rev(seq_along(frames))) {
      for (sym in c("ofile", "file")) {
        if (exists(sym, envir = frames[[i]], inherits = FALSE)) {
          val <- tryCatch(get(sym, envir = frames[[i]], inherits = FALSE), error = function(e) NULL)
          if (is.character(val) && length(val) >= 1L && nzchar(val[1L])) {
            d <- dirname(normalizePath(val[1L], mustWork = FALSE))
            if (file.exists(file.path(d, "tabweave.R"))) return(d)
          }
        }
      }
    }
    args <- commandArgs(trailingOnly = FALSE)
    file_arg <- grep("^--file=", args, value = TRUE)
    if (length(file_arg) >= 1L) {
      d <- dirname(normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE))
      if (file.exists(file.path(d, "tabweave.R"))) return(d)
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
    stop("Cannot locate bindings/r/tabweave.R relative to glt.R.")
  }
  .glt_r_dir <- .glt_r_this_dir()
  source(file.path(.glt_r_dir, "tabweave.R"))
  suppressWarnings(rm(.glt_r_dir))
}

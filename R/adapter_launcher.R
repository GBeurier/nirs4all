.nirs4all_rscript <- function() file.path(R.home("bin"),
  if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript")

# Core runs the operators `r:package::name` of a recipe in a process of this R,
# with these libraries. A program that the user chose stays.
.nirs4all_with_own_r <- function(call) {
  if (nzchar(Sys.getenv("NIRS4ALL_HOST_R"))) return(call)
  libs <- Sys.getenv("R_LIBS", NA)
  on.exit({
    Sys.unsetenv("NIRS4ALL_HOST_R")
    if (is.na(libs)) Sys.unsetenv("R_LIBS") else Sys.setenv(R_LIBS = libs)
  })
  Sys.setenv(NIRS4ALL_HOST_R = .nirs4all_rscript(),
             R_LIBS = paste(.libPaths(), collapse = .Platform$path.sep))
  force(call)
}

# The creating R session supplies the trusted installation and library order.
# This launcher stays local to its work directory.
.nirs4all_write_adapter <- function(path, script, config = character()) {
  windows <- .Platform$OS.type == "windows"
  rscript <- .nirs4all_rscript()
  if (!file.exists(rscript)) stop("Rscript executable is unavailable", call. = FALSE)
  libs <- paste(.libPaths(), collapse = .Platform$path.sep)
  variables <- c(R_LIBS = libs, R_LIBS_SITE = "NULL", R_LIBS_USER = "NULL", config)
  if (windows) {
    # Percent signs are expanded even inside quoted batch arguments.
    escape <- function(x) gsub("%", "%%", x, fixed = TRUE)
    lines <- c("@echo off", "setlocal DisableDelayedExpansion",
      paste0('set "', names(variables), '=', escape(variables), '"'),
      paste(escape(shQuote(rscript, type = "cmd")), "--vanilla",
            escape(shQuote(script, type = "cmd")), "%*"))
  } else {
    lines <- c("#!/bin/sh", paste0("export ", names(variables), "=", shQuote(variables)),
      paste("exec", shQuote(rscript), "--vanilla", shQuote(script), '"$@"'))
  }
  writeLines(lines, path)
  if (!windows) Sys.chmod(path, "0755")
  invisible(path)
}

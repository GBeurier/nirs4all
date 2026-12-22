strict <- identical(Sys.getenv("NIRS4ALL_REQUIRE_FORMATS"), "1")
available <- requireNamespace("nirs4allformats", quietly = TRUE)
if (!available && strict) stop("strict formats integration requires nirs4allformats")

if (available) {
  library(nirs4all)
  path <- system.file("extdata", "formats_integration.csv",
                      package = "nirs4all", mustWork = TRUE)
  raw <- nirs4allformats::nirs4allformats_open_dataset(path)
  dataset <- nirs4all_from_formats(raw, target = "protein")
  stopifnot(identical(dim(dataset$X), c(12L, 8L)),
            identical(dataset$sample_ids, raw$sample_ids),
            identical(rownames(dataset$X), raw$sample_ids),
            identical(unname(dataset$y), raw$targets$protein),
            identical(dataset$wavelengths, raw$wavelengths),
            identical(dataset$axis_kind,
                      if (is.null(raw$axis_kind)) "unspecified" else raw$axis_kind),
            identical(dataset$signal_type, "absorbance"))
  from_path <- nirs4all_from_formats(path, target = "protein")
  stopifnot(identical(from_path, dataset),
            identical(nirs4all_from_formats(path, "protein", "signal"), dataset),
            identical(dataset$metadata, raw$metadata),
            identical(dataset$formats, raw$formats),
            identical(dataset$provenance, raw$provenance))

  # A high-precision object exercises the existing Formats dataset input, with
  # complete per-record metadata and a factor target taking precedence over it.
  precise <- raw
  precise$x[1L, 1L] <- 0.12345678901234567
  precise$wavelengths[1L] <- 1100.1234567890123
  precise$metadata[[1L]]$details <- list(instrument = list(gain = 1.125))
  precise$targets$group <- factor(rep(c("b", "a"), 6L))
  converted <- nirs4all_from_formats(precise, "group")
  stopifnot(identical(converted$X[1L, 1L], precise$x[1L, 1L]),
            identical(converted$wavelengths, precise$wavelengths),
            identical(converted$metadata, precise$metadata),
            identical(converted$y, stats::setNames(as.character(precise$targets$group),
                                                   precise$sample_ids)))
  expect_error <- function(expr, expected) {
    failure <- tryCatch(expr, error = identity)
    stopifnot(inherits(failure, "error"),
              identical(conditionMessage(failure), expected))
  }
  expect_error(nirs4all_from_formats(raw, signal = "signal"),
               "signal can only be selected while reading a file")
  expect_error(nirs4all_from_formats(path, signal = "not-a-channel"),
               "Record does not contain signal 'not-a-channel'")
  invalid <- precise
  invalid$x[1L, 1L] <- Inf
  expect_error(nirs4all_from_formats(invalid), "X must be a non-empty finite numeric matrix")
  pipeline <- nirs4all_pipeline(list(nirs4all_snv()),
                               nirs4all_pls(n_components = 2L))
  fitted <- nirs4all_fit(pipeline, dataset)
  explicit <- nirs4all_fit(pipeline, dataset$X, dataset$y)
  predict_dataset <- nirs4all_from_formats(path)
  stopifnot(isTRUE(all.equal(predict(fitted, predict_dataset),
                             predict(explicit, dataset$X), tolerance = 1e-12)))
  trained_bundle <- nirs4all_export_trained_pipeline(fitted)
  transferred <- nirs4all_import_trained_pipeline(trained_bundle)
  stopifnot(isTRUE(all.equal(predict(transferred, predict_dataset),
                             predict(fitted, predict_dataset), tolerance = 1e-12)))
  changed_axis <- raw
  changed_axis$axis_unit <- "cm-1"
  changed <- nirs4all_from_formats(changed_axis)
  bad <- tryCatch(predict(fitted, changed), error = identity)
  stopifnot(inherits(bad, "error"), grepl("feature names", conditionMessage(bad)))
  bad <- tryCatch(predict(transferred, changed), error = identity)
  stopifnot(inherits(bad, "error"), grepl("feature names", conditionMessage(bad)))
  duplicate <- raw
  duplicate$sample_ids[[2L]] <- duplicate$sample_ids[[1L]]
  bad <- tryCatch(nirs4all_from_formats(duplicate, "protein"), error = identity)
  stopifnot(inherits(bad, "error"), grepl("unique", conditionMessage(bad)))
  bad <- tryCatch(nirs4all_from_formats(raw, "missing"), error = identity)
  stopifnot(inherits(bad, "error"), grepl("not present", conditionMessage(bad)))

  # nirs4allio is optional: a fresh R process without it returns the same dataset.
  if (.Platform$OS.type == "unix" && !dir.exists(file.path(.Library, "nirs4allio"))) {
    directory <- tempfile("without-io-")
    library_path <- file.path(directory, "library")
    dir.create(library_path, recursive = TRUE)
    packages <- list.dirs(.libPaths(), recursive = FALSE)
    packages <- packages[!duplicated(basename(packages)) & basename(packages) != "nirs4allio"]
    stopifnot(all(file.symlink(normalizePath(packages),
                               file.path(library_path, basename(packages)))))
    output <- file.path(directory, "dataset.rds")
    script <- file.path(directory, "read.R")
    writeLines(c("arguments <- commandArgs(TRUE)",
                 "stopifnot(!requireNamespace('nirs4allio', quietly = TRUE))",
                 "saveRDS(nirs4all::nirs4all_from_formats(arguments[1], 'protein'), arguments[2])"),
               script)
    status <- system2(file.path(R.home("bin"), "Rscript"), shQuote(c(script, path, output)),
                      env = c(paste0("R_LIBS=", shQuote(library_path)), "R_LIBS_USER=NULL",
                              "R_LIBS_SITE=NULL", "R_TESTS="))
    stopifnot(identical(status, 0L), identical(readRDS(output), dataset))
  }
  message("nirs4all-formats → nirs4all R matrix/target/axis integration passed")
}

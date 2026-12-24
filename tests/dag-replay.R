library(nirs4all)

refusal <- function(expr, expected) {
  error <- tryCatch({ force(expr); NULL }, error = identity)
  stopifnot(inherits(error, "error"), grepl(expected, conditionMessage(error), fixed = TRUE))
}

refusal(nirs4all_dag_import("absent", NULL, "unused"), "trusted archive SHA-256")
refusal(nirs4all_dag_export(list(), "unused"), "one model")
cli <- Sys.getenv("NIRS4ALL_DAGML_CLI", Sys.which("dag-ml-cli"))
core <- Sys.getenv("NIRS4ALL_CORE_CLI", Sys.which("nirs4all-core-archive"))
available <- file.exists(cli) && file.exists(core) &&
  requireNamespace("dagml", quietly = TRUE) && requireNamespace("mlr3", quietly = TRUE)
if (!available && identical(Sys.getenv("NIRS4ALL_REQUIRE_R_REPLAY"), "1"))
  stop("Replay qualification requires Core and DAG CLIs, dagml and mlr3")

testthat::test_that("a replayed DAG refit equals the run, and a foreign one is refused", {
  testthat::skip_if_not_installed("dagml")
  testthat::skip_if_not_installed("mlr3")
  testthat::skip_if_not(available, "dag-ml-cli and nirs4all-core-archive")
  dir <- tempfile("R DAG replay ")
  dir.create(dir)
  on.exit(unlink(dir, recursive = TRUE))
  X <- cbind(a = 1:15, b = 11:25, c = cos(1:15))
  y <- sin(1:15)
  new_X <- cbind(a = 21:23, b = 23:25, c = cos(21:23))
  # Two branches feed six columns to the model. The replay input still has three.
  branches <- nirs4all_concat(list(scatter = list(nirs4all_snv()),
                                    slope = list(nirs4all_detrend(1L))))
  pipeline <- nirs4all_pipeline(list(branches), nirs4all_mlr3(mlr3::lrn("regr.featureless")))
  outcome <- nirs4all_dag_cv_refit_predict(pipeline, X, y, folds = 3L, cli = cli,
                                           split_steps = TRUE, workdir = file.path(dir, "run"))
  path <- file.path(dir, "model.n4a")
  archive <- nirs4all_dag_export(outcome, path, core_cli = core)
  info <- nirs4all_dag_inspect(path, core_cli = core)
  stopifnot(length(info$refit_artifacts) == 4L,
            identical(info$selected_variant_id, outcome$bundle$selected_variant_id),
            identical(unlist(info$refit$feature_names), colnames(X)))
  unlink(outcome$workdir, recursive = TRUE)
  target <- file.path(dir, "moved")
  sha <- archive$report$archive_sha256
  wrong <- paste0(if (startsWith(sha, "0")) "1" else "0", substring(sha, 2L))
  refusal(nirs4all_dag_import(path, wrong, target, core_cli = core), "archive bytes changed")
  stopifnot(!dir.exists(target))
  restored <- nirs4all_dag_import(path, sha, target, core_cli = core)
  stopifnot(max(abs(nirs4all_dag_predict(restored, new_X) - mean(y))) < 1e-12)
  refusal(nirs4all_dag_predict(restored, new_X[, 3:1]), "feature names or order")
  mismatch <- restored
  copy <- nirs4all_dag_export(restored, file.path(dir, "copy.n4a"), core_cli = core)
  stopifnot(identical(nirs4all_dag_inspect(copy$path, core_cli = core), info))
  mismatch$replay_declaration$runtime$packages$mlr3 <- "0.0.0"
  refusal(nirs4all_dag_predict(mismatch, new_X), "requires mlr3 0.0.0")
  transform <- Filter(function(rec) identical(rec$artifact$kind, "nirs4all_r_transform"),
                      restored$bundle$refit_artifacts)
  cat("changed", file = transform[[1L]]$artifact$uri, append = TRUE)
  refusal(nirs4all_dag_predict(restored, new_X), "identity or content mismatch")

  # An inherited package method does not turn a session class into a package.
  session <- R6::R6Class("SessionOnly", inherit = mlr3::LearnerRegrFeatureless)
  local_fit <- nirs4all_dag_cv_refit_predict(
    nirs4all_pipeline(learner = nirs4all_mlr3(session$new())), X, y, folds = 3L,
    cli = cli, workdir = file.path(dir, "session"))
  refusal(nirs4all_dag_export(local_fit, file.path(dir, "local.n4a"), core_cli = core),
          "packaged mlr3")
  testthat::succeed()
})

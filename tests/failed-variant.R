# A comparison goes on without a variant whose learner fails in cross-validation.
strict <- identical(Sys.getenv("NIRS4ALL_REQUIRE_DAG_PARITY"), "1")
cli <- Sys.getenv("NIRS4ALL_DAGML_CLI", "")
if (!nzchar(cli)) cli <- Sys.which("dag-ml-cli")
available <- nzchar(cli) && file.exists(cli) && requireNamespace("dagml", quietly = TRUE)
if (!available && strict) stop("failed-variant.R requires dagml and dag-ml-cli")

if (available) {
  library(nirs4all)
  X <- outer(seq_len(18L), seq_len(9L), function(i, j) sin(i * j / 11) + cos(i / 3 + j))
  y <- 2 + 0.7 * X[, 2L] - 0.4 * X[, 7L]
  run <- function(...) nirs4all_dag_cv_refit_predict(
    lapply(c(...), function(n) nirs4all_pipeline(learner = nirs4all_pls(n))),
    X, y, folds = 3L, cli = cli)
  messages <- character()
  outcome <- withCallingHandlers(run(two = 2L, forty = 40L), warning = function(w) {
    messages <<- c(messages, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  failed <- outcome$bundle$scores$failed_variants
  stopifnot(length(failed) == 1L, grepl("fold", failed[[1L]]$error, fixed = TRUE),
            identical(failed[[1L]]$choices[[1L]]$label, "forty"),
            length(messages) == 1L, grepl("1 of 2 variants failed", messages, fixed = TRUE))
  # The selected model is the one of a run without the failed variant.
  alone <- nirs4all_dag_cv_refit_predict(nirs4all_pipeline(learner = nirs4all_pls(2L)),
                                         X, y, folds = 3L, cli = cli)
  stopifnot(identical(nirs4all_dag_predict(outcome, X), nirs4all_dag_predict(alone, X)))
  # Without a variant that works the first error stops the run.
  stopped <- tryCatch(run(thirty = 30L, forty = 40L), error = identity)
  stopifnot(inherits(stopped, "error"))
  cat("failed variant: ok\n")
} else {
  cat("NOT RUN: failed-variant.R (needs dagml and dag-ml-cli)\n")
}

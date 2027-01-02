# The tests that run a recipe need the program of Core and the library of Methods.
core_ready <- function() (nzchar(Sys.getenv("NIRS4ALL_CORE_CLI")) || nzchar(Sys.which("nirs4all-core-archive"))) &&
  nzchar(Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")))
skip_without_core <- function() {
  ready <- core_ready()
  if (!ready && identical(Sys.getenv("NIRS4ALL_REQUIRE_CORE"), "1")) stop("this job needs Core and Methods")
  skip_if_not(ready, "nirs4all-core-archive and Methods")
}

# 36 rows of 5 columns: numbers, two targets, and three classes in an order that is not the alphabet's.
example <- local({
  set.seed(20261222)
  X <- matrix(stats::rnorm(36L * 5L), 36L)
  y <- as.vector(X %*% c(2, -1, 0.5, 0, 0)) + stats::rnorm(36L, sd = 0.2)
  list(X = X, y = y, two = cbind(first = y, second = X[, 4L] - X[, 5L] + stats::rnorm(36L, sd = 0.1)),
       label = factor(c("low", "mid", "high"), levels = c("mid", "high", "low"))[as.integer(cut(rank(y), 3L))],
       new = matrix(stats::rnorm(7L * 5L), 7L), ids = sprintf("s%02d", 1:36), weights = rep(c(1, 2, 0.5), 12L))
})

# Three folds, every third row.
example_folds <- lapply(1:3, function(k) {
  held <- seq_len(36L) %% 3L == k - 1L
  list(fold_id = paste0("fold", k), train_sample_ids = example$ids[!held], validation_sample_ids = example$ids[held])
})

quiet_run <- function(pipeline, dataset, ...)
  suppressWarnings(nirs4all_run(pipeline, dataset, save_artifacts = FALSE, save_charts = FALSE, verbose = 0, ...))

example_run <- function(model, y = example$y, ..., before = list(), metadata = NULL)
  quiet_run(c(before, list(list(model = model))), nirs4all_dataset(example$X, y, example$ids, metadata, folds = example_folds), ...)

# The rows that each fold predicts, or learns.
fold_rows <- function(run, role = "predicted") {
  rows <- run$fold_samples
  rows <- rows[rows$role == role, ]
  unname(split(if (is.null(rows$scan_ids)) rows$sample_ids else rows$scan_ids, factor(rows$fold, unique(rows$fold))))
}

ridge <- function(alpha = 1) nirs4all_operator("n4m:models.regularized.ridge", alpha = alpha)

conformance_dir <- function() Sys.getenv("NIRS4ALL_CONFORMANCE", "../../../core/conformance")

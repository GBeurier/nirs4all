# Run in a fresh process: Rscript integer64_cases.R <with|without> <output.rds>.
# Every case is computed from plain doubles and from the same integers held as
# integer64. The bits are written here, so bit64 is not needed to build them.
arguments <- commandArgs(TRUE)
if (arguments[[1L]] == "with") loadNamespace("bit64")
library(nirs4all)
integer64 <- function(x, dim = NULL) {
  high <- floor(x / 2^32)
  low <- x - high * 2^32
  low <- ifelse(low >= 2^31, low - 2^32, low)
  bits <- writeBin(as.integer(rbind(low, high)), raw(), endian = "little")
  structure(readBin(bits, "double", n = length(x), endian = "little"), dim = dim, class = "integer64")
}
above <- structure(readBin(writeBin(c(1L, 2097152L), raw(), endian = "little"), "double",
                           endian = "little"), class = "integer64")  # 2^53 + 1
set.seed(3)
n <- 24L
X <- matrix(as.double(sample(900L, n * 4L, TRUE)), n)
y <- drop(X %*% c(2, -1, 1, 0)) + 2000
wide <- function(x) integer64(as.vector(x), dim(x))
columns <- function(convert) stats::setNames(lapply(1:4, function(j) convert(X[, j])), paste0("x", 1:4))
frame <- function(convert) { out <- as.data.frame(X); out[] <- columns(convert); out }
ids <- sprintf("s%02d", n:1)
ridge <- nirs4all_pipeline(learner = nirs4all_n4m_method("ridge"))
fitted <- nirs4all_fit(ridge, X, y)
split <- nirs4all_native_splitter("spxy_fold", n_splits = 3L)
dense <- function(X, y, ...) nirs4all:::nirs4all_portable_dataset(list(X = X, y = y, ...))
refusal <- function(expr) tryCatch({ expr; "accepted" }, error = conditionMessage)
cases <- list(
  fit_y = list(nirs4all_predict(fitted, X), nirs4all_predict(nirs4all_fit(ridge, X, integer64(y)), X)),
  fit_x = list(nirs4all_predict(fitted, X), nirs4all_predict(nirs4all_fit(ridge, wide(X), y), X)),
  predict_x = list(nirs4all_predict(fitted, X), nirs4all_predict(fitted, wide(X))),
  signed = list(c(-5, 2^40 + 1, NA, 0), nirs4all:::.nirs4all_numbers(
    structure(c(unclass(integer64(c(-5, 2^40 + 1))), -0, 0), class = "integer64"), "x")),
  split = list(nirs4all_native_split(split, X, y, ids), nirs4all_native_split(split, wide(X), integer64(y), ids)),
  portable = list(dense(X, y), dense(wide(X), integer64(y))),
  portable_frame = list(dense(frame(identity), y), dense(frame(integer64), integer64(y))),
  portable_rows = list(dense(X, y), dense(lapply(seq_len(n), function(i) integer64(X[i, ])),
                                          lapply(y, integer64))),
  class_values = list(nirs4all:::nirs4all_portable_dataset(
      list(X = X, y = rep(c(3, 7), 12L)), TRUE),
    nirs4all:::nirs4all_portable_dataset(list(X = X, y = integer64(rep(c(3, 7), 12L))), TRUE)),
  uncertainty = list(nirs4all:::.nirs4all_uncertainty_rows(as.data.frame(X)),
    nirs4all:::.nirs4all_uncertainty_rows(stats::setNames(frame(integer64), paste0("V", 1:4)))),
  ids = list(dense(X, y, sample_ids = 101:124)$sample_ids,
             dense(X, y, sample_ids = lapply(101:124, integer64))$sample_ids),
  refused_target = list("y contains an integer64 of 2^53 or more, which R doubles round",
    refusal(nirs4all_fit(ridge, X, structure(c(unclass(integer64(y))[-1L], unclass(above)), class = "integer64")))))
if (requireNamespace("ranger", quietly = TRUE)) {
  forest <- function(weights) nirs4all_predict(nirs4all_fit(nirs4all_pipeline(
    learner = nirs4all_ranger(10L, case.weights = weights)), X, y), X)
  cases$weights <- list(forest(as.double(seq_len(n))), forest(integer64(seq_len(n))))
}
cli <- Sys.getenv("NIRS4ALL_DAGML_CLI", Sys.which("dag-ml-cli"))
if (file.exists(cli) && requireNamespace("dagml", quietly = TRUE)) {
  campaign <- function(X, y) {
    outcome <- nirs4all_dag_cv_refit_predict(ridge, X, y, folds = 3L, sample_ids = ids, cli = cli)
    list(outcome$oof_average_results[[1L]]$aggregated_predictions[[1L]]$values,
         nirs4all_dag_predict(outcome, X))
  }
  cases$campaign <- list(campaign(X, y), campaign(wide(X), integer64(y)))
}
saveRDS(list(loaded = isNamespaceLoaded("bit64"), cases = cases), arguments[[2L]])

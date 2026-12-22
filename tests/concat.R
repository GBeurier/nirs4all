library(nirs4all)
source(if (file.exists("helpers/reference_models.R"))
  "helpers/reference_models.R" else "tests/helpers/reference_models.R", local = TRUE)

X <- outer(seq_len(12L), seq_len(8L),
           function(i, j) sin(i * j / 7) + i * j / 50)
y <- 2 + X[, 2L] - 0.3 * X[, 5L]
train <- seq_len(8L)
validation <- 9:12
step <- nirs4all_concat(list(
  derivative = list(nirs4all_snv(), nirs4all_savgol(5L)),
  scatter = list(nirs4all_msc(), nirs4all_detrend(1L))))
pipeline <- nirs4all_pipeline(list(step), nirs4all_pls(2L))
fitted <- nirs4all_fit(pipeline, X[train, , drop = FALSE], y[train])

manual_branch <- function(rows) {
  derivative <- ref_savgol(ref_snv(X[rows, , drop = FALSE]), 5L, 2L)
  scatter <- ref_detrend(ref_scatter_correction(
    X[rows, , drop = FALSE], colMeans(X[train, , drop = FALSE])), 1L)
  colnames(derivative) <- paste0("derivative::feature:",
                                sprintf("%08d", seq_len(ncol(derivative))))
  colnames(scatter) <- paste0("scatter::feature:",
                             sprintf("%08d", seq_len(ncol(scatter))))
  cbind(derivative, scatter)
}
transformed_train <- nirs4all:::nirs4all_transform(
  X[train, , drop = FALSE], fitted$steps, fitted$step_states)
transformed_validation <- nirs4all:::nirs4all_transform(
  X[validation, , drop = FALSE], fitted$steps, fitted$step_states)
stopifnot(identical(dim(transformed_train), c(8L, 16L)),
          identical(colnames(transformed_train),
                    colnames(transformed_validation)),
          max(abs(transformed_train - manual_branch(train))) < 1e-10,
          max(abs(transformed_validation - manual_branch(validation))) < 1e-10)

stopifnot(max(abs(predict(fitted, X[validation, , drop = FALSE]) -
  ref_pls_predict(manual_branch(train), y[train],
                  manual_branch(validation), 2L))) < 1e-10)

path <- tempfile(fileext = ".rds")
nirs4all_save(fitted, path)
restored <- nirs4all_load(path)
stopifnot(max(abs(predict(fitted, X[validation, , drop = FALSE]) -
                  predict(restored, X[validation, , drop = FALSE]))) < 1e-12)
stopifnot(inherits(try(nirs4all_concat(list(
  same = list(nirs4all_snv()), same = list(nirs4all_msc()))),
  silent = TRUE), "try-error"))
message("local parallel n4m branch composition and fitted-state replay passed")

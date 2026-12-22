# Both penalties of fused sparse PLS, compared with the same formulas in base R.
library(nirs4all)
source(if (file.exists("helpers/reference_models.R"))
  "helpers/reference_models.R" else "tests/helpers/reference_models.R", local = TRUE)

train <- outer(seq_len(21L), seq_len(12L), function(s, b)
  sin(s * b / 9) + cos(s + b / 7) + s * b / 100)
colnames(train) <- paste0("wl", seq_len(ncol(train)))
y <- 1.3 + 0.7 * train[, 2L] - 0.4 * train[, 6L]
held <- train[c(2L, 8L, 17L), , drop = FALSE] + 0.031

previous <- NULL
for (penalty in list(c(0, 0), c(0, 0.05), c(0.05, 0.05), c(0.05, 0.5))) {
  pipeline <- nirs4all_pipeline(learner = nirs4all_n4m_method("fused_sparse_pls", 2L,
    list(l1_lambda = penalty[[1L]], fusion_lambda = penalty[[2L]])))
  predictions <- predict(nirs4all_fit(pipeline, train, y), held)
  stopifnot(max(abs(predictions - ref_fused_pls_predict(train, y, held, 2L,
    penalty[[1L]], penalty[[2L]]))) < 1e-10)
  # Each change of a penalty changes the predictions.
  if (!is.null(previous)) stopifnot(max(abs(predictions - previous)) > 1e-3)
  previous <- predictions
}

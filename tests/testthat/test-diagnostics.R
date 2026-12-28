test_that("array diagnostics take character labels and numeric probabilities", {
  skip_without_core()
  scores <- nirs4all_diagnostics("classification", truth = c("a", "b"),
    predicted = c(.5, .5), prediction_kind = "probabilities")
  expect_type(scores$roc_auc, "double")
  folds <- list(list(truth = c(1, 2), predicted = c(2, 3)))
  expect_type(nirs4all_diagnostics("regression", metric = "mae", folds = folds)$pooled, "double")
})

test_that("a PLS search names the argument of mvr before any fit", {
  skip_without_core()
  skip_if_not_installed("pls")
  set.seed(51)
  X <- matrix(rnorm(240), 40, 6)
  rows <- nirs4all_dataset(X, X[, 1] * 2 + X[, 2])
  tuning <- list(sampler = "grid", model_params = list(n_components = list(1L, 3L)))
  step <- list(model = nirs4all_operator("pls::plsr"), finetune_params = tuning)
  expect_error(nirs4all_run(list(list(split = "kfold", params = list(n_splits = 3L)), step), rows,
                            random_state = 1L, save_artifacts = FALSE), "n_components.*ncomp")
})

test_that("a configured learner or engine names its parameters before fitting", {
  skip_without_core()
  skip_if_not_installed("mlr3")
  skip_if_not_installed("rpart")
  skip_if_not_installed("parsnip")
  rows <- nirs4all_dataset(example$X, example$y)
  search <- function(model, name) {
    tuning <- list(sampler = "grid", model_params = setNames(list(list(1L, 3L)), name))
    step <- list(model = model, finetune_params = tuning)
    nirs4all_run(list(list(split = "kfold", params = list(n_splits = 3L)), step), rows,
                  random_state = 1L, save_artifacts = FALSE)
  }
  expect_error(search(nirs4all_operator("mlr3::lrn", .key = "regr.rpart"), "min_split"), "min_split.*minsplit")
  expect_error(search(nirs4all_operator("parsnip::linear_reg", engine = "lm"), "n_components"), "n_components.*tol")
})

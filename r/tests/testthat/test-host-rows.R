test_that("a fit reads the axis and its rows, and a prediction reads its own rows", {
  skip_without_core()
  model <- nirs4all_controller(
    fit = function(X, y, groups, metadata, axis, sample_ids) {
      stopifnot(axis$unit == "nm", length(unique(groups)) * 2 == nrow(X), identical(sample_ids, metadata$id))
      mean(y - as.numeric(metadata$offset)) + mean(axis$values)
    },
    predict = function(model, X, metadata) model + as.numeric(metadata$offset))
  data <- nirs4all_dataset(example$X, example$y, example$ids, data.frame(id = example$ids, offset = 1:36),
                           groups = rep(1:18, each = 2L), wavelengths = 501:505)
  run <- quiet_run(list(list(split = "kfold", params = list(n_splits = 3L)), model), data)
  new <- nirs4all_dataset(example$new, metadata = list(offset = 7:1), wavelengths = 501:505)
  expect_equal(nirs4all_predict(run, new)$predicted, mean(example$y - 1:36) + 503 + 7:1)
})

test_that("a transformation can ask for the seed without asking for the target", {
  skip_without_core()
  center <- nirs4all_controller(fit = function(X, seed) colMeans(X) + seed %% 2,
                                transform = function(model, X) sweep(X, 2L, model))
  run <- example_run(ridge(), before = list(center), random_state = 1L)
  expect_equal(nirs4all_predict(run, example$new)$predicted, nirs4all_predict(example_run(ridge()), example$new)$predicted)
})

test_that("two workers fit the folds and refit_params changes the final model", {
  skip_without_core()
  skip_if_not_installed("pls")
  data <- function(y) nirs4all_dataset(example$X, y, example$ids, folds = example_folds)
  step <- list(model = nirs4all_operator("pls::plsr", ncomp = 1L), refit_params = list(ncomp = 2L))
  run <- quiet_run(list(step), data(example$y), n_jobs = 2L)
  direct <- function(X, y) as.numeric(stats::predict(pls::plsr(y ~ X, ncomp = 2L), list(X = example$new), ncomp = 2L))
  expected <- direct(example$X, example$y)
  expect_equal(nirs4all_predict(run, example$new)$predicted, expected)
  why <- suppressWarnings(nirs4all_explain(run, example$new, sample_indices = 0:1, n_permutations = 3L))
  expect_equal(vapply(why$attributions, function(row) sum(unlist(row)), 0) + unlist(why$expected_value), expected[1:2])
  file <- nirs4all_export(run, tempfile(fileext = ".n4a"))
  on.exit(unlink(file))
  other <- nirs4all_retrain(file, data(example$y + 3))
  expect_equal(nirs4all_predict(other, example$new)$predicted, expected + 3)
})

test_that("each source goes through the transformation", {
  skip_without_core()
  sources <- function(X) list(a = X[, 1:2], b = X[, 3:5])
  data <- nirs4all_dataset(sources(example$X), example$y, example$ids, folds = example_folds)
  run <- quiet_run(list(function(X) X / ncol(X), list(model = ridge())), data)
  scaled <- function(X) cbind(X[, 1:2] / 2, X[, 3:5] / 3)
  alone <- quiet_run(list(list(model = ridge())), nirs4all_dataset(scaled(example$X), example$y, example$ids, folds = example_folds))
  expect_equal(nirs4all_predict(run, nirs4all_dataset(sources(example$new)))$predicted, nirs4all_predict(alone, scaled(example$new))$predicted)
})

test_that("models of a stack and a residual predict as their parts do alone", {
  skip_without_core()
  column <- function(k) nirs4all_controller(fit = function(X, y) k, predict = function(model, X) X[, model])
  lm <- nirs4all_operator("stats::lm")
  data <- nirs4all_dataset(example$X, example$y, example$ids, folds = example_folds)
  stack <- list(list(branch = list(list(column(1L)), list(column(2L)))), list(merge = "predictions"), list(model = lm))
  direct <- function(X, y, new) as.vector(cbind(1, new) %*% stats::lm.fit(cbind(1, X), y)$coefficients)
  expect_equal(nirs4all_predict(quiet_run(stack, data), example$new)$predicted,
               direct(example$X[, 1:2], example$y, example$new[, 1:2]))
  residual <- list(list(residual = list(base = column(1L), learner = lm, gate = FALSE)))
  expect_equal(nirs4all_predict(quiet_run(residual, data), example$new)$predicted,
               example$new[, 1L] + direct(example$X, example$y - example$X[, 1L], example$new))
})

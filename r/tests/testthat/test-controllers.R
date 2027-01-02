# Each library of R gives in a recipe what it gives alone: on numbers, classes and several targets, with
# weights, and in the process that reads the model file.
frame <- function(X) stats::setNames(as.data.frame(X), paste0("x", seq_len(ncol(X))))
train <- function(X, y) cbind(frame(X), y = y)
boosted <- function(X, label, new, w, objective, ...) {
  data <- xgboost::xgb.DMatrix(X, label = label, weight = w, nthread = 1L)
  model <- xgboost::xgb.train(params = list(objective = objective, max_depth = 2L, eta = 0.3, seed = 3L, nthread = 1L, ...),
                              data = data, nrounds = 8L)
  stats::predict(model, xgboost::xgb.DMatrix(new, nthread = 1L))
}
path <- 1 / 30 * exp(seq(log(1000), 0, length.out = 32L))
tree <- function(X, y, w, ...) {
  data <- train(X, y)
  data$w <- if (is.null(w)) rep(1, nrow(X)) else w
  rpart::rpart(y ~ . - w, data, weights = w, control = rpart::rpart.control(minsplit = 4L, cp = 0.01, xval = 0L), ...)
}
mixomics <- function(name, X, y, ...) {
  X <- structure(X, dimnames = list(paste0("s", seq_len(nrow(X))), paste0("x", seq_len(ncol(X)))))
  getExportedValue("mixOmics", name)(X, y, ...)
}
named <- function(new) structure(new, dimnames = list(paste0("s", seq_len(nrow(new))), paste0("x", seq_len(ncol(new)))))

test_that("a model for one task learns whole numbers as its task says", {
  skip_without_core()
  # Whole numbers can be classes or quantities. The model decides, as a library for regression alone does.
  data <- nirs4all_dataset(example$X, as.numeric(1:36), example$ids, folds = example_folds)
  average <- nirs4all_controller(fit = function(X, y) mean(y), predict = function(model, X) rep(model, nrow(X)))
  run <- quiet_run(list(list(model = average)), data)
  expect_identical(run$best$metric, "rmse")
  # Each fold holds every third number: its own mean is one below, at, or one above that of the others.
  expected <- unlist(lapply(1:3, function(k) rep(mean(setdiff(1:36, seq(k, 36, 3))), 12L)))
  measured <- unlist(lapply(1:3, function(k) seq(k, 36, 3)))
  expect_equal(run$best$score("cv.rmse"), sqrt(mean((measured - expected)^2)))
  common <- nirs4all_controller(fit = function(X, y) names(which.max(table(y))), predict = function(model, X) rep(model, nrow(X)), task = "classification")
  classes <- nirs4all_dataset(example$X, rep(c(0, 1, 1), 12L), example$ids, folds = lapply(1:2, function(k) list(
    fold_id = paste0("f", k), train_sample_ids = example$ids[-(18L * k - 17:0)], validation_sample_ids = example$ids[18L * k - 17:0])))
  run <- quiet_run(list(list(model = common)), classes)
  expect_identical(run$best$metric, "balanced_accuracy")
  expect_equal(run$best$score("cv.accuracy"), 2 / 3)
})

# `direct` calls the library alone: numbers, or the probabilities in the order of the levels.
libraries <- list(
  "stats::lm" = list(two = TRUE, weights = TRUE, params = list(), direct = function(X, y, new, w) if (is.matrix(y))
    sapply(1:2, function(k) stats::predict(stats::lm(y ~ ., train(X, y[, k]), weights = w), frame(new))) else
      stats::predict(stats::lm(y ~ ., train(X, y), weights = w), frame(new))),
  "pls::plsr" = list(two = TRUE, params = list(ncomp = 3L), direct = function(X, y, new, w)
    stats::predict(pls::plsr(y ~ X, ncomp = 3L), newdata = list(X = new), ncomp = 3L)),
  "pls::pcr" = list(two = TRUE, params = list(ncomp = 3L), direct = function(X, y, new, w)
    stats::predict(pls::pcr(y ~ X, ncomp = 3L), newdata = list(X = new), ncomp = 3L)),
  "mixOmics::pls" = list(two = TRUE, params = list(ncomp = 2L), direct = function(X, y, new, w)
    stats::predict(mixomics("pls", X, y, ncomp = 2L, mode = "regression"), named(new))$predict[, , 2L]),
  "mixOmics::spls" = list(two = TRUE, params = list(ncomp = 2L, keepX = list(3L, 2L)), direct = function(X, y, new, w)
    stats::predict(mixomics("spls", X, y, ncomp = 2L, keepX = c(3L, 2L), mode = "regression"), named(new))$predict[, , 2L]),
  "mixOmics::plsda" = list(classes = TRUE, params = list(ncomp = 2L), direct = function(X, y, new, w)
    unname(stats::predict(mixomics("plsda", X, y, ncomp = 2L), named(new), dist = "max.dist")$class$max.dist[, 2L])),
  "mixOmics::splsda" = list(classes = TRUE, params = list(ncomp = 2L, keepX = list(3L, 2L)), direct = function(X, y, new, w)
    unname(stats::predict(mixomics("splsda", X, y, ncomp = 2L, keepX = c(3L, 2L)), named(new), dist = "max.dist")$class$max.dist[, 2L])),
  "glmnet::glmnet" = list(two = TRUE, weights = TRUE, params = list(lambda = 1 / 30, alpha = 1 / 3), direct = function(X, y, new, w)
    stats::predict(glmnet::glmnet(X, y, if (is.matrix(y)) "mgaussian" else "gaussian", w, alpha = 1 / 3, lambda = path), new, s = 1 / 30)),
  "glmnet::glmnet" = list(classes = TRUE, weights = TRUE, params = list(lambda = 1 / 30), direct = function(X, y, new, w)
    stats::predict(glmnet::glmnet(X, y, "multinomial", w, lambda = path), new, s = 1 / 30, type = "response")[, , 1L]),
  "ranger::ranger" = list(weights = TRUE, params = list(num.trees = 30L, seed = 4L, split.select.weights = list(0.4, 0.3, 0.1, 0.1, 0.1)),
    direct = function(X, y, new, w) stats::predict(ranger::ranger(y ~ ., train(X, y), num.trees = 30L, seed = 4L, case.weights = w,
      split.select.weights = c(0.4, 0.3, 0.1, 0.1, 0.1)), frame(new))$predictions),
  "ranger::ranger" = list(classes = TRUE, weights = TRUE, params = list(num.trees = 30L, seed = 4L), direct = function(X, y, new, w)
    stats::predict(ranger::ranger(y ~ ., train(X, y), num.trees = 30L, seed = 4L, case.weights = w, probability = TRUE), frame(new))$predictions),
  "xgboost::xgb.train" = list(weights = TRUE, params = list(nrounds = 8L, max_depth = 2L, eta = 0.3, seed = 3L, nthread = 1L),
    direct = function(X, y, new, w) boosted(X, y, new, w, "reg:squarederror")),
  "xgboost::xgb.train" = list(classes = TRUE, weights = TRUE, params = list(nrounds = 8L, max_depth = 2L, eta = 0.3, seed = 3L, nthread = 1L),
    direct = function(X, y, new, w) {
      found <- boosted(X, as.integer(y) - 1L, new, w, "multi:softprob", num_class = 3L)
      if (is.matrix(found)) found else matrix(found, ncol = 3L, byrow = TRUE)
    }),
  "mlr3::lrn" = list(package = c("mlr3", "rpart"), weights = TRUE, params = list(.key = "regr.rpart", minsplit = 4L, cp = 0.01),
    direct = function(X, y, new, w) stats::predict(tree(X, y, w), cbind(frame(new), w = 1))),
  "mlr3::lrn" = list(package = c("mlr3", "rpart"), classes = TRUE, weights = TRUE, params = list(.key = "classif.rpart", minsplit = 4L, cp = 0.01),
    direct = function(X, y, new, w) stats::predict(tree(X, y, w, method = "class"), cbind(frame(new), w = 1), type = "prob")),
  "parsnip::linear_reg" = list(weights = TRUE, params = list(engine = "glmnet", penalty = 0.05, mixture = 0.5), package = c("parsnip", "hardhat", "glmnet"),
    direct = function(X, y, new, w) stats::predict(glmnet::glmnet(X, y, weights = w, alpha = 0.5), new, s = 0.05)),
  "parsnip::multinom_reg" = list(classes = TRUE, weights = TRUE, params = list(engine = "glmnet", penalty = 0.05, mixture = 0.5), package = c("parsnip", "hardhat", "glmnet"),
    direct = function(X, y, new, w) stats::predict(glmnet::glmnet(X, y, "multinomial", w, alpha = 0.5), new, s = 0.05, type = "response")[, , 1L]))

host_call <- function(host, action, operator, ..., x = NULL, y = NULL, state = NULL)
  host(c(list(action = action, operator = operator), list(...)), x, y, state)

test_that("the outputs of xgboost keep their rows in both forms that its versions give", {
  expected <- rbind(c(0.7, 0.2, 0.1), c(0.1, 0.3, 0.6))
  rows <- getFromNamespace(".nirs4all_xgboost_rows", "nirs4all")
  expect_identical(rows(c(0.7, 0.2, 0.1, 0.1, 0.3, 0.6), 2L), expected)
  expect_identical(rows(`colnames<-`(expected, c("a", "b", "c")), 2L), expected)
  expect_identical(rows(c(1.5, 2.5), 2L), cbind(c(1.5, 2.5)))
})

for (number in seq_along(libraries)) local({
  operator <- names(libraries)[[number]]
  case <- libraries[[number]]
  classes <- isTRUE(case$classes)
  y <- if (classes) example$label else example$y
  numbers <- function(values) unname(matrix(as.numeric(values), nrow(example$new)))
  packages <- if (is.null(case$package)) sub("::.*", "", operator) else case$package

  test_that(paste(operator, if (classes) "learns classes" else "learns numbers", "as the library alone"), {
    for (package in packages) skip_if_not_installed(package)
    host <- nirs4all:::.nirs4all_host()
    task <- list(role = if (classes) "classifier" else "regressor", seed = 7L)
    predicted <- function(target, w = NULL) suppressWarnings({
      # Core numbers the classes in the order that the dataset declares.
      coded <- if (classes) matrix(as.integer(target) - 1) else as.matrix(target)
      handle <- host_call(host, "fit", operator, params = case$params, task = task, rows = list(sample_weight = as.list(w)),
                          x = example$X, y = coded)$fields$handle
      # The bytes of the model, in a host that did not fit it.
      bytes <- host_call(host, "export", operator, handle = handle)$block
      other <- nirs4all:::.nirs4all_host()
      read <- host_call(other, "load", operator, params = case$params, task = task, state = bytes)$fields$handle
      answer <- function(host, handle) {
        found <- if (classes) host_call(host, "predict_proba", operator, handle = handle, x = example$new)$matrix
        if (is.null(found)) host_call(host, "predict", operator, handle = handle, x = example$new)$matrix else found
      }
      expect_identical(answer(other, read), answer(host, handle))
      unname(answer(host, handle))
    })
    alone <- function(target, w = NULL) {
      found <- suppressWarnings(case$direct(example$X, target, example$new, w))
      if (is.character(found)) numbers(match(found, levels(target)) - 1) else numbers(found)
    }
    expect_equal(predicted(y), alone(y), tolerance = 1e-12)
    if (isTRUE(case$weights)) {
      expect_equal(predicted(y, example$weights), alone(y, example$weights), tolerance = 1e-10)
      expect_false(isTRUE(all.equal(alone(y, example$weights), alone(y))))
    } else expect_error(predicted(y, example$weights), "reads no weights")
    if (isTRUE(case$two)) expect_equal(predicted(example$two), alone(example$two), tolerance = 1e-12)
  })

  test_that(paste(operator, if (classes) "with classes" else "with numbers", "runs in the folds, and its file predicts"), {
    skip_without_core()
    for (package in packages) skip_if_not_installed(package)
    # A run orders the classes by their names.
    if (classes) y <- factor(as.character(y))
    run <- example_run(do.call(nirs4all_operator, c(list(operator), case$params)), y, random_state = 7L)
    expected <- suppressWarnings(case$direct(example$X, y, example$new, NULL))
    file <- tempfile(fileext = ".n4a")
    on.exit(unlink(file))
    nirs4all_export(run, file)
    found <- suppressWarnings(nirs4all_predict(file, example$new))
    held <- seq_len(36L) %% 3L == 0L
    fold <- run$best$predictions("cv", "fold1")
    expect_setequal(fold$sample_ids, example$ids[held])
    fold <- fold$predicted[match(example$ids[held], fold$sample_ids)]
    alone <- suppressWarnings(case$direct(example$X[!held, ], y[!held], example$X[held, ], NULL))
    if (!classes) {
      expect_equal(as.numeric(found$predicted), as.numeric(expected), tolerance = 1e-12)
      expect_equal(as.numeric(fold), as.numeric(alone), tolerance = 1e-12)
    } else {
      winner <- function(values) if (is.character(values)) values else levels(y)[max.col(values, ties.method = "first")]
      expect_identical(as.character(found$predicted), winner(expected))
      expect_identical(as.character(fold), winner(alone))
      if (!is.character(expected))
        expect_equal(unname(found$probabilities[, levels(y)]), unname(expected), tolerance = 1e-12)
    }
  })
})

test_that("a network of torch learns numbers, two targets and classes, and its bytes predict in another process", {
  skip_if_not_installed("torch")
  skip_if_not(torch::torch_is_installed(), "the CPU runtime of torch")
  fit <- function(y, seed = 7L, w = NULL, classes = FALSE) {
    host <- nirs4all:::.nirs4all_host()
    task <- list(role = if (classes) "classifier" else "regressor", seed = seed)
    coded <- if (classes) matrix(as.integer(y) - 1) else as.matrix(y)
    handle <- host_call(host, "fit", "nirs4all::nirs4all_torch", params = list(hidden = 8L, epochs = 200L, learning_rate = 0.02),
                        task = task, rows = list(sample_weight = as.list(w)), x = example$X, y = coded)$fields$handle
    answer <- function(host, handle) unname(host_call(host, if (classes) "predict_proba" else "predict",
                                                      "nirs4all::nirs4all_torch", handle = handle, x = example$X)$matrix)
    other <- nirs4all:::.nirs4all_host()
    read <- host_call(other, "load", "nirs4all::nirs4all_torch", params = list(hidden = 8L), task = task,
                      state = host_call(host, "export", "nirs4all::nirs4all_torch", handle = handle)$block)$fields$handle
    expect_identical(answer(other, read), answer(host, handle))
    answer(host, handle)
  }
  one <- fit(example$y)
  expect_gt(stats::cor(one[, 1L], example$y), 0.95)
  expect_equal(fit(example$y), one, tolerance = 1e-6)
  expect_false(isTRUE(all.equal(fit(example$y, seed = 8L), one)))
  expect_false(isTRUE(all.equal(fit(example$y, w = example$weights), one)))
  expect_gt(min(diag(stats::cor(fit(example$two), example$two))), 0.9)
  classes <- fit(example$label, classes = TRUE)
  expect_equal(rowSums(classes), rep(1, 36L), tolerance = 1e-6)
  expect_gt(mean(max.col(classes) == as.integer(example$label)), 0.8)
})

# Every R library the SDK admits gives the result of the library itself: fitted
# directly, inside a DAG campaign (out-of-fold and refit) and replayed from its
# saved file in a fresh R process.
dag_cli <- Sys.getenv("NIRS4ALL_DAGML_CLI", Sys.which("dag-ml-cli"))
dag_ready <- file.exists(dag_cli) && requireNamespace("dagml", quietly = TRUE)

data <- local({
  set.seed(20261222)
  X <- matrix(stats::rnorm(36L * 5L), 36L)
  y <- as.vector(X %*% c(2, -1, 0.5, 0, 0)) + stats::rnorm(36L, sd = 0.2)
  list(X = X, y = y, label = factor(c("low", "mid", "high"), levels = c("mid", "high", "low"))[
         as.integer(cut(rank(y), 3L))],
       new = matrix(stats::rnorm(7L * 5L), 7L), ids = sprintf("s%02d", 36:1))
})
frame <- function(X) stats::setNames(as.data.frame(X), paste0("x", seq_len(ncol(X))))
train_frame <- function(X, y) cbind(frame(X), y = y)
# A classifier reference is its probability matrix, in the class order of the factor.
xgboost_fit <- function(X, label, new, objective, ...) {
  model <- xgboost::xgb.train(params = list(objective = objective, max_depth = 2L, eta = 0.3,
    seed = 3L, nthread = 1L, ...), data = xgboost::xgb.DMatrix(X, label = label, nthread = 1L), nrounds = 8L)
  stats::predict(model, xgboost::xgb.DMatrix(new, nthread = 1L))
}
weights <- c(0.4, 0.3, 0.1, 0.1, 0.1)

libraries <- list(
  lm = list(package = "stats", controller = function() nirs4all_lm(),
    direct = function(X, y, new) unname(stats::predict(stats::lm(y ~ ., train_frame(X, y)), frame(new)))),
  glmnet = list(package = "glmnet",
    controller = function() nirs4all_glmnet(lambda = 1 / 30, alpha = 1 / 3),
    direct = function(X, y, new) {
      path <- 1 / 30 * exp(seq(log(1000), 0, length.out = 32L))
      as.vector(stats::predict(glmnet::glmnet(X, y, alpha = 1 / 3, lambda = path), new, s = 1 / 30))
    }),
  ranger = list(package = "ranger",
    controller = function() nirs4all_ranger(30L, seed = 4L, split.select.weights = weights),
    direct = function(X, y, new) stats::predict(ranger::ranger(y ~ ., train_frame(X, y),
      num.trees = 30L, seed = 4L, split.select.weights = weights), frame(new))$predictions),
  xgboost = list(package = "xgboost",
    controller = function() nirs4all_xgboost(8L, max_depth = 2L, seed = 3L),
    direct = function(X, y, new) xgboost_fit(X, y, new, "reg:squarederror")),
  parsnip = list(package = c("parsnip", "glmnet"),
    controller = function() nirs4all_parsnip(parsnip::set_engine(
      parsnip::linear_reg(penalty = 0.05, mixture = 0.5), "glmnet")),
    direct = function(X, y, new) as.vector(stats::predict(
      glmnet::glmnet(X, y, alpha = 0.5), new, s = 0.05))),
  mlr3 = list(package = c("mlr3", "rpart"),
    controller = function() nirs4all_mlr3(mlr3::lrn("regr.rpart", minsplit = 4L, cp = 0.01)),
    direct = function(X, y, new) unname(stats::predict(rpart::rpart(y ~ ., train_frame(X, y),
      control = rpart::rpart.control(minsplit = 4L, cp = 0.01, xval = 0L)), frame(new)))),
  ranger_classifier = list(package = "ranger", classification = TRUE,
    controller = function() nirs4all_ranger_classifier(30L, seed = 4L, class.weights = c(1, 2, 3)),
    direct = function(X, y, new) stats::predict(ranger::ranger(y ~ ., train_frame(X, y), num.trees = 30L,
      seed = 4L, class.weights = c(1, 2, 3), probability = TRUE), frame(new))$predictions),
  xgboost_classifier = list(package = "xgboost", classification = TRUE,
    controller = function() nirs4all_xgboost_classifier(8L, max_depth = 2L, seed = 3L),
    direct = function(X, y, new) {
      values <- xgboost_fit(X, as.integer(y) - 1L, new, "multi:softprob", num_class = 3L)
      if (!is.matrix(values)) values <- matrix(values, ncol = 3L, byrow = TRUE)
      unname(values)
    }),
  parsnip_classifier = list(package = c("parsnip", "glmnet"), classification = TRUE,
    controller = function() nirs4all_parsnip_classifier(parsnip::set_engine(
      parsnip::multinom_reg(penalty = 0.05, mixture = 0.5), "glmnet")),
    # glmnet warns about a class of fewer than 8 rows in a fold.
    direct = function(X, y, new) suppressWarnings(stats::predict(glmnet::glmnet(
      X, y, family = "multinomial", alpha = 0.5), new, s = 0.05, type = "response")[, , 1L])),
  mlr3_classifier = list(package = c("mlr3", "rpart"), classification = TRUE,
    controller = function() nirs4all_mlr3_classifier(
      mlr3::lrn("classif.rpart", predict_type = "prob", minsplit = 4L, cp = 0.01)),
    direct = function(X, y, new) stats::predict(rpart::rpart(y ~ ., train_frame(X, y), method = "class",
      control = rpart::rpart.control(minsplit = 4L, cp = 0.01, xval = 0L)), frame(new), type = "prob")))

for (name in names(libraries)) local({
  case <- libraries[[name]]
  classification <- isTRUE(case$classification)
  y <- if (classification) data$label else data$y
  winner <- function(probabilities) factor(levels(y)[apply(probabilities, 1L, which.max)], levels = levels(y))

  test_that(paste(name, "equals the library called directly"), {
    for (package in case$package) skip_if_not_installed(package)
    pipeline <- nirs4all_pipeline(learner = case$controller())
    expected <- case$direct(data$X, y, data$new)
    fitted <- nirs4all_fit(pipeline, data$X, y)
    predicted <- if (classification) unname(nirs4all_predict_proba(fitted, data$new)) else
      nirs4all_predict(fitted, data$new)
    # The same library with the same input: equality, not closeness.
    expect_equal(predicted, unname(expected), tolerance = 1e-14)
    if (classification) expect_identical(nirs4all_predict(fitted, data$new), winner(expected))

    # A fresh process reads the saved fit and nothing else.
    directory <- tempfile("controller-")
    dir.create(directory)
    on.exit(unlink(directory, recursive = TRUE))
    nirs4all_save(fitted, file.path(directory, "model.rds"))
    saveRDS(data$new, file.path(directory, "new.rds"))
    script <- file.path(directory, "replay.R")
    writeLines(c("library(nirs4all)", "setwd(commandArgs(TRUE)[[1L]])", "model <- nirs4all_load('model.rds')",
      sprintf("saveRDS(%s(model, readRDS('new.rds')), 'out.rds')",
              if (classification) "nirs4all_predict_proba" else "nirs4all_predict")), script)
    status <- system2(file.path(R.home("bin"), "Rscript"), shQuote(c("--vanilla", script, directory)),
      stdout = FALSE, stderr = FALSE,
      env = paste0("R_LIBS=", shQuote(paste(.libPaths(), collapse = .Platform$path.sep))))
    expect_identical(status, 0L)
    expect_identical(unname(readRDS(file.path(directory, "out.rds"))), unname(predicted))
  })

  test_that(paste(name, "keeps the library result out of fold and after refit in a DAG campaign"), {
    for (package in case$package) skip_if_not_installed(package)
    skip_if_not(dag_ready, "dagml and dag-ml-cli")
    workdir <- tempfile("campaign-")
    on.exit(unlink(workdir, recursive = TRUE))
    outcome <- nirs4all_dag_cv_refit_predict(nirs4all_pipeline(learner = case$controller()),
      data$X, y, folds = 3L, sample_ids = data$ids, cli = dag_cli, workdir = workdir)
    # A campaign fits its rows in the byte order of their sample IDs, which a
    # library that draws rows (a bootstrap) depends on.
    fit_on <- function(rows, new) {
      rows <- rows[order(data$ids[rows], method = "radix")]
      case$direct(data$X[rows, ], y[rows], new)
    }
    expected <- if (classification) factor(rep(NA, 36L), levels = levels(y)) else numeric(36L)
    for (fold in 0:2) {
      held <- (seq_len(36L) - 1L) %% 3L == fold
      values <- fit_on(which(!held), data$X[held, ])
      expected[held] <- if (classification) winner(values) else values
    }
    names(expected) <- data$ids
    average <- outcome$oof_average_results[[1L]]$aggregated_predictions[[1L]]
    observed <- stats::setNames(vapply(average$values, function(value) as.numeric(value[[1L]]), 1),
                                vapply(average$unit_ids, `[[`, "", "id"))
    expect_setequal(names(observed), data$ids)
    if (classification) expected <- stats::setNames(as.integer(expected) - 1, data$ids)
    expect_equal(observed[data$ids], expected, tolerance = 1e-14)
    refit <- fit_on(seq_len(36L), data$new)
    expect_equal(nirs4all_dag_predict(outcome, data$new),
                 if (classification) winner(refit) else unname(refit), tolerance = 1e-14)
    expect_true(jsonlite::validate(nirs4all_native_json(outcome)))
  })
})

test_that("ranger seed 0 runs and warns that it is not a seed", {
  skip_if_not_installed("ranger")
  # ranger draws a new seed from the system when it receives 0.
  expect_warning(controller <- nirs4all_ranger(20L, seed = 0L), "no seed")
  expect_warning(nirs4all_ranger_classifier(seed = 0L), "no seed")
  expect_warning(nirs4all_r_pipeline_from_recipe(
    '{"pipeline":[{"model":{"class":"r.ranger.regression","params":{"seed":0}}}]}'), "no seed")
  X <- as.matrix(iris[, 2:4])
  fitted <- nirs4all_fit(nirs4all_pipeline(learner = controller), X, iris$Sepal.Length)
  expect_true(all(is.finite(predict(fitted, X))))
  expect_error(nirs4all_ranger(seed = -1L), "non-negative integer")
})

test_that("unnamed ranger arguments reach ranger by position", {
  skip_if_not_installed("ranger")
  X <- as.matrix(iris[, 2:4])
  forest <- function(controller, y) nirs4all_fit(nirs4all_pipeline(learner = controller), X, y)
  frame <- stats::setNames(as.data.frame(X), c("x1", "x2", "x3"))
  # The first free argument of ranger is mtry; its default here is 1.
  direct <- function(y, ...) stats::predict(ranger::ranger(y ~ ., data = cbind(frame, y = y),
    num.trees = 20L, seed = 1L, mtry = 3, ...), data = frame)$predictions
  observed <- predict(forest(nirs4all_ranger(20L, 1L, 3), iris$Sepal.Length), X)
  expect_equal(as.numeric(observed), direct(iris$Sepal.Length), tolerance = 1e-14)
  expect_false(isTRUE(all.equal(observed,
    predict(forest(nirs4all_ranger(20L, 1L), iris$Sepal.Length), X))))
  labels <- forest(nirs4all_ranger_classifier(20L, 1L, 3), iris$Species)
  expect_equal(unname(nirs4all_predict_proba(labels, X)),
               unname(direct(iris$Species, probability = TRUE)), tolerance = 1e-14)
})

test_that("n4m scatter and derivative steps agree with prospectr", {
  skip_if_not_installed("prospectr")
  spectra <- outer(1:6, 1:30, function(i, j) sin(j / 5) * i + j / 40 + cos(i * j / 9) / 7)
  transform <- function(step) nirs4all_preprocess(nirs4all_fit(
    nirs4all_pipeline(list(step), nirs4all_n4m_method("ridge")), spectra, 1:6 + 0), spectra)
  expect_equal(unname(transform(nirs4all_snv(ddof = 1L))),
               unname(prospectr::standardNormalVariate(spectra)), tolerance = 1e-12)
  # prospectr drops the half windows; its interior is the common part.
  expect_equal(unname(transform(nirs4all_savgol(7L, 2L, 1L))[, 4:27]),
               unname(prospectr::savitzkyGolay(spectra, m = 1L, p = 2L, w = 7L)), tolerance = 1e-10)
})

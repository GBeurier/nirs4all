library(nirs4all)

test_that("a function sees the selected scans and their names, groups and metadata", {
  skip_without_core()
  X <- cbind(0:9, 1:10)
  ids <- paste0("row", 0:9)
  groups <- rep(letters[1:5], each = 2)
  data <- nirs4all_dataset(X, X, ids, list(leaf = groups), groups, "leaf", partition = list(train = 1:2, test = 3:10))
  model <- function(x, sample_ids, groups, metadata) {
    expect_equal(nrow(x), 8)
    expect_equal(sample_ids, ids[3:10])
    expect_equal(groups, metadata$leaf)
    expect_equal(groups[1], "b")
    x
  }
  made <- suppressWarnings(nirs4all_calibrate(model, data, 0.6, selector = list(leaf = letters[2:5]), training_ids = "row2"))
  expect_equal(made$guarantee, "invalidated")
  expect_length(made$calibrators, 2)
  expect_length(made$unit_ids, 4)
  offset <- list(kind = "spectral_offset", severity = 1)
  report <- nirs4all_robustness(model, data, list(offset), selector = list(partition = "test"), training_ids = "row2")
  expect_equal(report$reference$trained_samples, 1)
  expect_equal(report$scenarios[[1]]$metrics[[2]]$metrics$rmse, 1)
})

test_that("class probabilities and row numbers stay distinct from names", {
  skip_without_core()
  model <- function(x, numbered_rows) {
    expect_true(numbered_rows)
    list(classes = c("a", "b"), values = matrix(rep(c(.8, .2, .1, .9), 5), ncol = 2, byrow = TRUE))
  }
  data <- list(X = cbind(0:9, 1:10), y = rep(c("a", "b"), 5))
  made <- nirs4all_calibrate(model, data, training_ids = "s0")
  expect_equal(made$guarantee, "active")
  expect_equal(unlist(made$options$classes), c("a", "b"))
  expect_equal(nirs4all_robustness(model, data)$reference$metrics[[1]]$metrics$accuracy, 1)
})

test_that("a fitted R model predicts its own columns on each spectrum", {
  skip_without_core()
  set.seed(71)
  X <- cbind(a = runif(30), b = runif(30))
  y <- X[, 1] + X[, 2]^2
  table <- data.frame(y, X)
  data <- list(X = X, y = y, sample_ids = paste0("a", 1:30))
  check <- function(model, expected) {
    made <- nirs4all_calibrate(model, data, training_ids = character())
    expect_equal(sort(unlist(made$calibrators[[1]][["[]"]]$scores)), sort(abs(y - as.numeric(expected))))
    report <- nirs4all_robustness(model, data)
    expect_equal(report$reference$metrics[[1]]$metrics$rmse, sqrt(mean((y - as.numeric(expected))^2)))
  }
  check(lm(y ~ ., table), fitted(lm(y ~ ., table)))
  check(lm(y ~ X), fitted(lm(y ~ X)))
  if (requireNamespace("pls", quietly = TRUE)) {
    fit <- pls::plsr(y ~ X, ncomp = 1)
    check(fit, predict(fit, X, ncomp = 1))
  }
  if (requireNamespace("ranger", quietly = TRUE)) {
    fit <- ranger::ranger(y ~ ., table, num.trees = 10, num.threads = 1)
    check(fit, predict(fit, table)$predictions)
    table$y <- factor(ifelse(X[, 1] > 0.5, "a", "b"))
    data$y <- rev(as.character(table$y))
    forest <- ranger::ranger(y ~ ., table, probability = TRUE, num.trees = 10, num.threads = 1)
    made <- nirs4all_calibrate(forest, data, training_ids = character())
    expect_equal(unlist(made$options$classes), c("a", "b"))
    probabilities <- predict(forest, table)$predictions
    truth <- probabilities[cbind(1:30, match(data$y, colnames(probabilities)))]
    scores <- rowSums(probabilities * (probabilities > truth))
    expect_equal(sort(unlist(made$calibrators[[1]][["[]"]]$scores)), sort(scores))
  }
})

test_that("a function recalibrates on the changed rows of a separate partition", {
  skip_without_core()
  X <- cbind(0:9, 1:10)
  data <- function(name) nirs4all_dataset(X, X[, 1] + 0.25, paste0(name, 0:9), partition = list(train = 1:2, test = 3:10))
  report <- nirs4all_robustness(function(x) x[, 1], data("new"), list(list(kind = "spectral_offset", severity = 1)),
    mode = "matched_recalibration", training_ids = "held0", calibration = list(data = data("held"), selector = list(partition = "test"), coverages = 0.8))
  expect_equal(report$reference$conformal$results[[1]]$row_metrics$mean_width, 0.5)
  expect_equal(report$scenarios[[1]]$conformal$results[[1]]$row_metrics$mean_width, 1.5)
  expect_equal(report$scenarios[[1]]$conformal$guarantee, "active")
})

test_that("calibration follows the names on each table", {
  skip_without_core()
  p <- data.frame(ash = 1:12, oil = 101:112)
  ids <- paste0("s", 1:12)
  for (columns in list(c("ash", "oil"), c("V1", "V2"))) {
    names(p) <- columns
    truth <- p
    truth[[1]] <- truth[[1]] + 1
    truth[[2]] <- truth[[2]] + 10
    cal <- nirs4all_calibrate_predictions(truth[2:1], p, ids, coverages = .75, training_ids = "other")
    found <- nirs4all_predict_calibrated(cal, nirs4all_predictions(p[1:2, 2:1], c("a", "b")))
    limits <- found$intervals
    expect_identical(unique(limits$target), columns[2:1])
    expect_equal(limits$upper[limits$target == columns[[1L]]], 2:3)
    expect_equal(limits$upper[limits$target == columns[[2L]]], 111:112)
    scores <- nirs4all_conformal_metrics(found, truth[1:2, ])
    expect_equal(vapply(scores, function(s) s$unit_coverage, 0), c(1, 1))
  }
})

test_that("probability headings supply or match the classes", {
  skip_without_core()
  p <- data.frame(b = c(0, 1, 0), a = c(1, 0, 1))
  fit <- function(classes = NULL) nirs4all_calibrate_predictions(
    c("a", "b", "a"), p, letters[1:3], coverages = .75, training_ids = "other", classes = classes)
  expect_equal(unlist(fit()$options$classes), c("b", "a"))
  cal <- fit(c("a", "b"))
  found <- nirs4all_apply_calibration(cal, p, letters[4:6])
  expect_equal(unlist(found$predictions[[1]]), c(1, 0))
  expect_error(fit(c("a", "c")), "must name the classes")
})

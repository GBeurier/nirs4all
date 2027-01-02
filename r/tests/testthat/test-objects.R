# Results, models and predictions on one small dataset whose scores are known by hand. Each model gives one column of
# the spectra as it is. The errors of `first` are 1 and -1 in cross-validation, then 3 and 4 on the two test rows. Those of
# `second` are 2, then 0 and 1.
y <- as.numeric(1:8)
X <- cbind(y + c(1, -1, 1, -1, 1, -1, 3, 4), y + c(2, 2, 2, 2, 2, 2, 0, 1))
ids <- letters[1:8]
site <- rep(c("north", "south"), 4)
pairs <- lapply(1:3, function(k) list(fold_id = paste0("f", k), train_sample_ids = setdiff(ids[1:6], ids[2 * k - 1:0]), validation_sample_ids = ids[2 * k - 1:0]))
column <- function(k) nirs4all_controller(fit = function(X, y) k, predict = function(model, X) X[, model])
two_models <- list(list(`_or_` = list(list(model = column(1L), name = "first"), list(model = column(2L), name = "second"))))
if (core_ready()) {
  data <- nirs4all_dataset(X, y, ids, data.frame(site = site), partition = rep(c("train", "test"), c(6, 2)), folds = pairs, name = "corn")
  result <- quiet_run(two_models, data, random_state = 1L)
}
largest <- function(measured, predicted) max(abs(measured - predicted))
shift <- function(measured, predicted) mean(predicted - measured)
quiet <- suppressMessages

test_that("the results give the chosen model, its scores and the others", {
  skip_without_core()
  best <- result$best
  expect_identical(best$name, "first")
  expect_true(best$chosen && best$refitted)
  expect_identical(best$dataset, "corn")
  expect_equal(best$score(), 1)
  expect_equal(best$score("cv.rmse"), 1)
  expect_identical(best$metric, "rmse")
  expect_equal(best$score("rmse", "test"), sqrt(12.5))
  # The sum of squares around 3.5 is 17.5, and the errors make 6.
  expect_equal(best$score("cv.r2"), 1 - 6 / 17.5)
  expect_equal(best$score_on(unit = "scan")$score("test.rmse"), sqrt(12.5))
  expect_identical(result$random_state, 1L)
  expect_identical(nrow(result$runs), 1L)
  expect_identical(result$datasets$best_name, "first")
  expect_identical(nrow(result$failures), 0L)
  expect_true(result$validate()$valid)
  expect_output(print(result), "first")
  expect_output(print(best), "first")
  expect_error(result$worst, "no `worst` here")
})

test_that("a selection of models filters, sorts and keeps the first ones", {
  skip_without_core()
  models <- result$models
  expect_length(models, 2L)
  ranked <- quiet(models$sort("test_average.rmse")$table(columns = c("name", "test_average.rmse")))
  expect_identical(ranked$name, c("second", "first"))
  expect_equal(ranked$test_average.rmse, sqrt(c(0.5, 12.5)))
  expect_identical(models$top(1)[[1]]$name, "first")
  expect_identical(quiet(models$top(1, by = "test_average.rmse")[[1]]$name), "second")
  # The run refits only the model that it chose: the other one has no `test.rmse`, and a message says why.
  expect_message(refitted <- models$sort("test.rmse")$table(columns = c("name", "test.rmse")), "`second`.*did not refit.*`test_average[.]rmse`")
  expect_identical(refitted$name, "first")
  expect_equal(refitted$test.rmse, sqrt(12.5))
  expect_identical(vapply(as.list(models$sort("cv.rmse")), function(model) model$name, ""), c("first", "second"))
  second <- models$filter(name = "sec*")
  expect_length(second, 1L)
  expect_identical(models$get(second[[1]]$id)$name, "second")
  # Every pair of rows has the same error.
  by_fold <- second$scores(each = "fold")
  expect_equal(by_fold$value[by_fold$metric == "rmse" & by_fold$partition == "cv" & !is.na(by_fold$fold)], c(2, 2, 2))
  expect_identical(nrow(models$folds()), 6L)
  expect_identical(nrow(models$summary(each = "name")), 2L)
  compared <- models$compare(reference = result$best$id, score = "cv.rmse")
  expect_equal(compared$score_model, 2)
  expect_equal(compared$score_reference, 1)
  expect_identical(nrow(as.data.frame(result)), 2L)
  expect_s3_class(as.data.frame(models), "data.frame")
  expect_error(result$models$filter(colour = "red")$table(), "colour")
  file <- tempfile(fileext = ".csv")
  on.exit(unlink(file))
  models$save(file, columns = c("name", "cv.rmse"))
  expect_match(paste(readLines(file), collapse = " "), "second")
})

test_that("predictions have their rows, and a question on some of them", {
  skip_without_core()
  tested <- result$best$predictions("test")
  expect_length(tested, 2L)
  expect_identical(tested$sample_ids, c("g", "h"))
  expect_equal(tested$measured, c(7, 8))
  expect_equal(tested$predicted, c(10, 12))
  expect_equal(tested$residuals, c(3, 4))
  expect_identical(as.integer(tested$positions), 7:8)
  expect_identical(tested$metadata$site, c("north", "south"))
  expect_equal(tested$filter(sample_ids = "h")$score("rmse"), 4)
  expect_equal(tested$filter(metadata = list(site = "north"))$score("rmse"), 3)
  expect_equal(result$models$predictions("test", "average")$filter(sample_ids = "g")$predicted, c(10, 7))
  expect_identical(nrow(result$models$predictions("test", "average")$table("wide")), 2L)
  # Without a refit there is no prediction of the test rows, and the folds do not take its place in silence.
  expect_message(of_refits <- result$models$predictions("test")$predicted, "did not refit this model")
  expect_equal(of_refits, c(10, 12))
  second <- result$models$filter(name = "second")[[1]]
  expect_error(second$predictions("test")$predicted, "did not refit this model.*`average`")
  expect_equal(result$best$predictions("cv", "f2")$sample_ids, c("c", "d"))
  file <- tempfile(fileext = ".csv")
  on.exit(unlink(file))
  tested$save(file)
  expect_identical(nrow(utils::read.csv(file)), 2L)
  expect_gt(length(tested$chart("measured_predicted")), 0L)
})

test_that("a metric of the user is a function or an object, after the run and in its choice", {
  skip_without_core()
  expect_equal(result$best$score(largest, "test"), 4)
  expect_equal(result$best$score(list(name = "largest", score = largest), "test"), 4)
  expect_equal(result$best$predictions("test")$score(largest), 4)
  expect_error(result$best$score(function(measured, predicted) stop("no water in the tank"), "test"), "no water in the tank")
  # The mean errors are 0 and 2: this metric chooses the other model.
  for (metric in list(shift, list(name = "shift", score = shift))) {
    chosen <- quiet_run(two_models, data, selection = list(metric = metric, direction = "maximize"))$best
    expect_identical(chosen$name, "second")
    expect_equal(chosen$score(), 2)
  }
  if (requireNamespace("yardstick", quietly = TRUE)) expect_equal(result$best$score(yardstick::mae, "test"), 3.5)
})

test_that("the predictions and the scores of another program stand beside the models", {
  skip_without_core()
  other <- nirs4all_predictions(y[1:6] + 0.5, ids[1:6])
  all <- result$add(other, name = "laboratory", partition = "cv")
  expect_length(all$models, 3L)
  first <- all$models$sort("cv.rmse")[[1]]
  expect_identical(first$name, "laboratory")
  expect_equal(first$score("cv.rmse"), 0.5)
  published <- result$add(NULL, name = "published", scores = c(test.rmse = 0.31))
  expect_equal(published$models$filter(name = "published")[[1]]$score("test.rmse"), 0.31)
  # The first results stay as they were.
  expect_length(result$models, 2L)
})

test_that("results are saved, opened, joined and closed", {
  skip_without_core()
  place <- tempfile("results-")
  on.exit(unlink(c(place, paste0(place, c(".zip", ".html"))), recursive = TRUE))
  for (path in c(place, paste0(place, ".zip"))) {
    result$save(path)
    opened <- nirs4all_open_results(path)
    expect_equal(opened$best$score("test.rmse"), sqrt(12.5))
    expect_equal(opened$predict(X)$predicted, X[, 1])
  }
  result$save(paste0(place, ".html"))
  expect_match(readLines(paste0(place, ".html"), 1L, warn = FALSE), "<!doctype html", ignore.case = TRUE)
  again <- quiet_run(list(list(model = column(2L), name = "alone")), data)
  both <- again$join(result)
  expect_identical(nrow(both$runs), 2L)
  expect_length(both$models, 3L)
  expect_identical(both$models$top(1, by = "test.rmse")[[1]]$score("test.rmse"), again$best$score("test.rmse"))
  again$close()
  expect_error(again$runs, "closed")
  # The joined results use the same files.
  expect_identical(nrow(both$datasets), 1L)
  expect_equal(both$models$get(both$models$filter(name = "alone")[[1]]$id)$predict(X)$predicted, X[, 2])
})

test_that("each model predicts, and its file holds what the user chose", {
  skip_without_core()
  second <- result$models$filter(name = "second")[[1]]
  refitted <- quiet_run(two_models, data, refit = list(top_k = 2L))$models$filter(name = "second")[[1]]
  expect_equal(refitted$predict(X[1:3, ])$predicted, X[1:3, 2])
  expect_error(second$predict(X), "second")
  files <- replicate(3L, tempfile(fileext = ".n4a"))
  on.exit(unlink(files))
  result$best$export(files[[1L]])
  result$export(files[[2L]], contents = "results")
  nirs4all_export(result$best, files[[3L]], contents = c("model", "scores"))
  for (file in files) {
    model <- nirs4all_load_model(file)
    expect_s3_class(model, "nirs4all_model")
    expect_equal(model$predict(X)$predicted, X[, 1])
    expect_equal(model$score("test.rmse"), sqrt(12.5))
  }
  # Only the second file has the samples of the laboratory.
  expect_identical(nirs4all_load_model(files[[2L]])$predictions("test")$sample_ids, c("g", "h"))
  expect_error(nirs4all_load_model(files[[1L]])$predictions("test")$sample_ids)
  scored <- result$predict(nirs4all_dataset(X, y, paste0("new", 1:8)))
  expect_equal(scored$score("rmse"), sqrt((6 + 25) / 8))
})

test_that("the models of the folds predict, and a fitted model is written alone", {
  skip_without_core()
  average <- nirs4all_controller(fit = function(X, y) mean(y), predict = function(model, X) rep(model, nrow(X)))
  run <- quiet_run(list(list(model = average)), data, keep_models = "all")
  # The fold f1 learns from 3, 4, 5 and 6.
  expect_equal(run$predict(X[1:2, ])$predicted, c(3.5, 3.5))
  expect_equal(run$predict(X[1:2, ], predictor = "f1")$predicted, c(4.5, 4.5))
  expect_equal(run$best$predict(X[1:2, ], predictor = "average")$predicted, c(3.5, 3.5))
  file <- tempfile(fileext = ".rds")
  on.exit(unlink(file))
  run$export_model(file)
  expect_equal(readRDS(file), 3.5)
  run$best$export_model(file, fold = "f1")
  expect_equal(readRDS(file), 4.5)
})

test_that("predictions of several targets have a score for each one", {
  skip_without_core()
  both <- cbind(protein = y, oil = y)
  run <- quiet_run(list(list(model = nirs4all_controller(fit = function(X, y) 0, predict = function(model, X) X, multi_output = TRUE))),
                   nirs4all_dataset(X, both, ids, folds = pairs, partition = rep(c("train", "test"), c(6, 2))))
  expect_equal(run$best$score_on(target = "protein")$score("cv.rmse"), 1)
  expect_equal(run$best$score_on(target = "oil")$score("cv.rmse"), 2)
  tested <- run$best$predictions("test")
  expect_identical(tested$targets, c("protein", "oil"))
  expect_equal(unname(tested$residuals), cbind(c(3, 4), c(0, 1)))
  # A metric has a column for each target, in their order.
  for (k in 1:2) expect_equal(tested$score(eval(substitute(function(measured, predicted) max(abs(measured[, k] - predicted[, k])), list(k = k)))), c(4, 1)[[k]])
})

test_that("a model has the scores of its report and the lines of its partitions", {
  skip_without_core()
  report <- result$best$report()
  expect_identical(names(report), c("scores", "partitions"))
  expect_identical(nrow(report$scores), 1L)
  # The six training rows are 1 to 6, and the two test rows 7 and 8.
  tested <- report$partitions[report$partitions$n == 2, ]
  expect_equal(tested$measured.mean, 7.5)
  expect_equal(unique(report$partitions$measured.mean[report$partitions$n == 6]), 3.5)
  expect_identical(unique(result$best$predictions("cv", predictor = "average")$table()$predictor), "average")
})

test_that("a model is trained again alone, or with the whole search", {
  skip_without_core()
  second <- quiet_run(two_models, data, refit = list(top_k = 2L))$models$filter(name = "second")[[1]]
  alone <- suppressWarnings(nirs4all_retrain(second, data, mode = "model"))
  expect_identical(alone$models$table()$name, "second")
  expect_equal(alone$best$score("cv.rmse"), 2)
  expect_length(suppressWarnings(nirs4all_retrain(second, data))$models, 2L)
})

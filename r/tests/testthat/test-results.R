# The functions on the result of a run, against the answers of the Python binding of Core on the
# same files: `conformance/functions` in Core, whose `derive.py` writes them.
folder <- file.path(conformance_dir(), "functions")
skip_without_core()
skip_if_not(dir.exists(folder), "NIRS4ALL_CONFORMANCE, the Core conformance directory")

text <- function(name) paste(readLines(file.path(folder, paste0(name, ".json"))), collapse = "\n")
cases <- jsonlite::fromJSON(text("cases"), simplifyVector = FALSE)
wanted <- cases$expected
same <- function(found, expected) expect_equal(unname(unlist(found)), unname(unlist(expected)), tolerance = 1e-9)
values <- function(prediction) prediction$predicted
rmse <- function(case) case$metrics[[1L]]$metrics$rmse
record <- jsonlite::fromJSON(text("new"), simplifyVector = FALSE)$dataset
X <- do.call(rbind, lapply(record$sources[[1L]]$array$values, unlist))
ids <- unlist(record$sample_ids)
bands <- "cannot check the bands"

runs <- NULL
expect_warning(runs <- nirs4all_run(unname(cases$recipes), text("train"), save_artifacts = FALSE, verbose = 0), "1 of 2 recipes failed")
ranked <- runs$models$sort()
best <- runs$best

test_that("the results of several recipes have their failures, parameters and notices", {
  expect_match(runs$failures$message, wanted$failed[[1L]]$error, fixed = TRUE, all = FALSE)
  expect_true(all(unlist(wanted$warnings) %in% runs$warnings))
  expect_identical(runs$notices, unlist(wanted$notices))
  same(ranked$table(columns = "cv.rmse")$cv.rmse, lapply(wanted$top, `[[`, "rank_score"))
  for (i in 1:2) {
    expect_identical(ranked[[i]]$name, wanted$top[[i]]$model_name)
    expect_match(ranked[[i]]$operator, wanted$top[[i]]$params$method_id, fixed = TRUE)
    params <- ranked[[i]]$params
    expect_equal(params[order(names(params))], wanted$top[[i]]$params[c("alpha", "scale_x")])
  }
  expect_identical(ranked$provenance()$variant, vapply(wanted$top, `[[`, "", "variant_id"))
  expect_identical(best$id, ranked[[1L]]$id)
  expect_length(ranked[[1L]]$predictions("cv")$predicted, length(ranked[[1L]]$predictions("cv")$sample_ids))
  expect_identical(runs$random_state, wanted$seed)
})

test_that("each final model predicts, and its file predicts the same", {
  expect_warning(same(values(nirs4all_predict(best, X, ids)), wanted$predict$best), bands)
  same(values(nirs4all_predict(runs, text("new"))), wanted$predict$best)
  second <- ranked[[2L]]
  same(values(nirs4all_predict(second, text("new"))), wanted$predict$second)
  for (case in list(list(best, wanted$predict$best), list(second, wanted$predict$second))) {
    file <- tempfile(fileext = ".n4a")
    nirs4all_export(case[[1L]], file)
    for (source in list(file, readBin(file, "raw", file.size(file)), nirs4all_load_model(file)))
      same(values(nirs4all_predict(source, text("new"))), case[[2L]])
    unlink(file)
  }
  # The run keeps the final models alone.
  expect_error(nirs4all_predict(best, text("new"), predictor = "fold0"), "fold0")
  file <- tempfile(fileext = ".n4a")
  nirs4all_export(best, file)
  for (model in list(best, file)) {
    expect_warning(explained <- nirs4all_explain(model, list(X = X, sample_ids = ids), "linear"), bands)
    expect_equal(t(vapply(explained$attributions, function(row) unlist(row), numeric(4L))),
                 t(vapply(wanted$explain, unlist, numeric(4L))), tolerance = 1e-9)
  }
  unlink(file)
  folder <- tempfile()
  runs$save(folder)
  same(values(nirs4all_open_results(folder)$predict(text("new"))), wanted$predict$best)
  unlink(folder, recursive = TRUE)
})

test_that("a transfer keeps the fitted steps, and a model of one fit is read from its file", {
  moved <- nirs4all_retrain(best, text("calibration"), "transfer")
  same(values(nirs4all_predict(moved, text("new"))), wanted$transfer)
  other <- nirs4all_retrain(best, text("calibration"), "transfer", cases$new_model)
  file <- tempfile(fileext = ".n4a")
  nirs4all_export(other, file)
  stored <- nirs4all_load_model(file)
  expect_s3_class(stored, "nirs4all_model")
  expect_warning(same(values(nirs4all_predict(stored, X, ids)), wanted$transfer_new_model), bands)
  same(values(nirs4all_predict(nirs4all_retrain(moved, text("train")), text("new"))), wanted$retrain_fit)
  writeLines("another file", file)
  expect_error(nirs4all_load_model(file))
  unlink(file)
  expect_identical(nirs4all_trained_on(best, text("train")), TRUE)
  expect_identical(nirs4all_trained_on(best, text("calibration")), FALSE)
})

test_that("the columns of the training are found in a wider table, in another order", {
  for (trained in list(best, text("train")))
    expect_warning(expect_identical(nirs4all_training_columns(trained, text("wide"))[[1L]],
                                    unlist(wanted$columns_from_zero) + 1L), "1500", fixed = TRUE)
})

test_that("a model that cuts its target cuts the measured values too", {
  # Points at 10 and 20: a value on a point goes up, and a missing one stays missing.
  y <- rep(c(5, 15, 30), each = 12L) + 0.1 * example$y
  cut <- list(y_processing = nirs4all_operator("n4m:preprocessing.resampling.range_discretizer", edges = list(10, 20)))
  nearest <- nirs4all_controller(fit = function(X, y) as.character(y[[1L]]), predict = function(model, X) rep(model, nrow(X)), task = "classification")
  run <- quiet_run(list(cut, list(model = nearest)), nirs4all_dataset(example$X, y, example$ids, folds = example_folds))
  new <- suppressWarnings(run$predict(example$new[1:4, ]))
  expect_equal(as.numeric(as.character(new$with_measured(c(5, 10, NA, 30))$measured)), c(0, 1, NA, 2))
  # Three rows with a value have the class of the first training row, 0: one of them is right.
  expect_equal(new$with_measured(c(5, 10, NA, 30))$score("accuracy"), 1 / 3)
})

test_that("intervals and robustness have the numbers of Core", {
  expect_no_error(calibration <- suppressWarnings(do.call(nirs4all_calibrate,
    c(list(best, text("calibration")), wanted$calibrate$options))))
  for (site in names(wanted$calibrate$radii))
    same(calibration$calibrators[[1L]][[site]]$radii[[1L]]$value, wanted$calibrate$radii[[site]])
  sites <- lapply(record$metadata["site"], unlist)
  # The groups come from the metadata of the new rows.
  prediction <- nirs4all_predict(best, text("new"))
  expect_identical(prediction$metadata$site, sites$site)
  level <- nirs4all_predict_calibrated(calibration, prediction)$intervals
  same(as.vector(t(level[c("lower", "upper")])), lapply(wanted$intervals$cells, function(row) row[[1L]][c("lower", "upper")]))
  # The repeated scans of a dataset are one unit.
  repeated <- nirs4all_dataset(text("calibration"), repetition = "site")
  expect_identical(suppressWarnings(nirs4all_calibrate(best, repeated, small_sample_policy = "unbounded"))$options$unit, "site")
  # The archive holds the model and its calibration.
  files <- c(tempfile(fileext = ".n4a"), tempfile(fileext = ".n4a"))
  nirs4all_export(best, files[[1L]])
  suppressWarnings(nirs4all_calibrate(files[[1L]], text("calibration"), 0.8, group_by = "site", archive = files[[2L]]))
  expect_identical(nirs4all_predict_calibrated(files[[2L]], prediction)$intervals, level)
  # A model of a run goes in the archive as that of a file, and a file that is there stays.
  expect_error(nirs4all_calibrate(best, text("calibration"), archive = files[[2L]]), "exists")
  files <- c(files, tempfile(fileext = ".n4a"))
  suppressWarnings(nirs4all_calibrate(best, text("calibration"), 0.8, group_by = "site", archive = files[[3L]]))
  expect_identical(nirs4all_predict_calibrated(files[[3L]], prediction)$intervals, level)
  unlink(files)

  report <- do.call(nirs4all_robustness, c(list(best, text("new"), cases$scenarios), wanted$robustness$options))
  same(rmse(report$reference), wanted$robustness$reference)
  same(lapply(report$scenarios, rmse), wanted$robustness$scenarios)
  same(rmse(report$scenarios[[1L]]$slices[[1L]]), wanted$robustness$slice)
  changed <- nirs4all_change_spectra(list(text("new"), text("calibration")), cases$scenarios[[2L]])
  same(lapply(changed, function(item) t(nirs4all_x(item))), wanted$changed)
  expect_no_error(nirs4all_predict(best, changed[[1L]]))
  # Every digit of a matrix goes to Core and comes back.
  exact <- jsonlite::fromJSON(text("new"), simplifyVector = FALSE)
  digits <- c(1 / 3, 1 + 2^-52, 2^-60, pi * 1e-300)
  exact$dataset$sources[[1L]]$array$values <- rep(list(as.list(digits)), 5L)
  back <- nirs4all_change_spectra(list(exact), list(kind = "spectral_offset", severity = 0))
  expect_identical(as.vector(t(nirs4all_x(back[[1L]]))), rep(digits, 5L))
  outside <- cases$outside
  alone <- suppressWarnings(nirs4all_robustness_report(text("new"), outside, list(c(outside["points"], list(scenario = cases$scenarios[[1L]])))))
  same(rmse(alone$reference), wanted$report$reference)
})

test_that("a run keeps its checkpoint and its workspace, whatever the number of workers", {
  place <- tempfile()
  dir.create(place)
  train <- function() nirs4all_run(cases$recipes$search, text("train"), n_jobs = 2,
    checkpoint = file.path(place, "folds.jsonl"), workspace_path = file.path(place, "ws"), verbose = 0)
  first <- train()
  expect_true(file.exists(file.path(place, "folds.jsonl")))
  again <- train()
  expect_match(paste(again$notices, collapse = " "), "folds.jsonl", fixed = TRUE)
  same(again$best$score(), wanted$top[[1L]]$rank_score)
  expect_length(nirs4all_workspace(file.path(place, "ws"), "find_runs", read_only = TRUE), 2L)
  unlink(place, recursive = TRUE)
})

test_that("a recipe gives its variants, and its language its words", {
  page <- nirs4all_expand_recipe(cases$expand)
  expect_equal(lapply(page$variants, `[[`, "value"), wanted$expanded)
  words <- nirs4all_get_keyword_registry()
  expect_true(all(c("pipeline", "_or_", "finetune_params") %in% words$name))
})

test_that("a branch by metadata predicts from the columns of the new rows, in their order", {
  site <- rep(c("north", "south"), each = 3L, length.out = 36L)
  scale_own <- function(X) scale(X, scale = apply(X, 2L, stats::sd) * sqrt(17 / 18))
  run <- example_run(nirs4all_operator("n4m:models.regularized.ridge", alpha = 1, scale_x = FALSE), metadata = data.frame(site = site), before = list(
    list(branch = list(by_metadata = "site", steps = list(nirs4all_operator("n4m:preprocessing.scaling.standard_scale")))), list(merge = "features")))
  # Ridge on the rows that each site scales with its own mean and deviation.
  Z <- example$X
  for (name in unique(site)) Z[site == name, ] <- scale_own(Z[site == name, ])
  beta <- solve(crossprod(Z) + diag(5L), crossprod(Z, example$y - mean(example$y)))
  expected <- as.vector(Z %*% beta) + mean(example$y)
  order <- c(5L, 24L, 1L)
  rows <- list(X = example$X[order, ], sample_ids = example$ids[order], metadata = data.frame(site = factor(site[order]), plot = c("a", "b", NA)))
  found <- suppressWarnings(nirs4all_predict(run, rows))
  expect_equal(found$predicted, expected[order], tolerance = 1e-10)
  expect_identical(found$sample_ids, example$ids[order])
  one <- suppressWarnings(nirs4all_predict(run, list(X = example$X[5L, , drop = FALSE], metadata = list(site = site[5L]))))
  expect_equal(one$predicted, expected[5L], tolerance = 1e-10)
  expect_error(nirs4all_predict(run, example$X[order, ]), "`site`", fixed = TRUE)
})

test_that("the scans of a sample give one score", {
  plant <- rep(sprintf("p%02d", 1:12), each = 3L)
  folds <- lapply(0:1, function(k) list(fold_id = paste0("fold", k), train_sample_ids = example$ids[match(plant, unique(plant)) %% 2L != k],
                                        validation_sample_ids = example$ids[match(plant, unique(plant)) %% 2L == k]))
  run <- quiet_run(list(list(model = ridge())), nirs4all_dataset(example$X, example$y, example$ids, data.frame(plant = plant),
    folds = folds, repetition = "plant", aggregate = list(column = "plant", method = "mean")))
  # Each scan has its prediction, and the mean of three of them is that of the plant.
  scans <- run$best$score_on(unit = "scan")$predictions("cv")
  expect_length(scans$predicted, 36L)
  means <- tapply(scans$predicted, scans$sample_ids, mean)
  truth <- tapply(example$y, plant, mean)
  expected <- sqrt(mean((means[names(truth)] - truth)^2))
  for (model in list(run$best$score_on(unit = "sample"), run$best$average_scans(), run$best$average_scans(by = "plant"))) {
    joined <- model$predictions("cv")
    expect_length(joined$sample_ids, 12L)
    expect_equal(joined$predicted, as.vector(means[joined$sample_ids]))
    expect_equal(as.numeric(joined$n_scans), rep(3, 12L))
    expect_equal(model$score("cv.rmse"), expected)
  }
})

test_that("columns with names are matched to the bands of the training data", {
  skip_without_core()
  named <- function(X) structure(X, dimnames = list(NULL, 1000 + 1:5))
  rows <- named(example$new)
  run <- quiet_run(list(list(model = ridge())), nirs4all_dataset(named(example$X), example$y, example$ids, folds = example_folds))
  fitted <- nirs4all_retrain(run, nirs4all_dataset(named(example$X), example$y, example$ids), mode = "transfer")
  file <- tempfile(fileext = ".n4a")
  on.exit(unlink(file))
  nirs4all_export(run, file)
  for (model in list(run, fitted, file)) {
    expect_no_warning(expected <- nirs4all_predict(model, rows))
    expect_identical(nirs4all_predict(model, rows[, 5:1])$predicted, expected$predicted)
    expect_identical(nirs4all_predict(model, as.data.frame(rows[, 5:1]), sample_ids = letters[1:7])$sample_ids, letters[1:7])
    expect_error(nirs4all_predict(model, rows[, 1:4]), "lacks 1 band")
    expect_warning(without <- nirs4all_predict(model, example$new), "cannot check the bands")
    expect_identical(without$predicted, expected$predicted)
  }
  listed <- nirs4all_inspect_n4a(file)
  expect_type(listed, "list")
  expect_match(nirs4all_native_json(listed), "sha256")
})

test_that("two rows are compared, groups are summed up, and the folds have their weights", {
  run <- example_run(nirs4all_operator("n4m:models.regularized.ridge", alpha = list(`_or_` = list(0.1, 1000))))
  expect_length(run$models, 2L)
  compared <- run$models$compare(reference = run$best$id, score = "cv.rmse")
  expect_identical(nrow(compared), 1L)
  expect_equal(compared$difference, compared$score_model - compared$score_reference)
  summed <- run$models$summary(each = "params.alpha", scores = "cv.rmse")
  expect_setequal(as.numeric(summed$params.alpha), c(0.1, 1000))
  # Several models predict a test row, so their mean has weights.
  tested <- quiet_run(list(list(split = "kfold", params = list(n_splits = 3L)), list(model = ridge())),
    nirs4all_dataset(example$X, example$y, example$ids, partition = rep(c("train", "test"), c(27L, 9L))))
  folds <- tested$best$folds()
  expect_identical(nrow(folds), 3L)
  expect_equal(sum(folds$weight_test), 1, tolerance = 1e-12)
  classes <- example_run(nirs4all_operator("n4m:models.sparse.sparse_pls_da", n_components = 2L), example$label)
  expect_setequal(classes$best$classes, levels(example$label))
})

test_that("new rows go through the fitted steps", {
  center <- nirs4all_controller(fit = function(X) colMeans(X), transform = function(model, X) sweep(X, 2L, model))
  run <- example_run(ridge(), before = list(center))
  table <- suppressWarnings(nirs4all_transform(run, example$new))[[1L]]
  expect_equal(unname(table$values), sweep(example$new, 2L, colMeans(example$X)), tolerance = 1e-12)
  expect_gt(length(run$best$steps), 0L)
})

test_that("full retraining keeps the predictions and scores by sample", {
  y <- rep(0:7, each = 2)
  data <- nirs4all_dataset(matrix(1:32, 16), y, metadata = list(leaf = as.character(y)),
                           repetition = "leaf", aggregate = "leaf")
  run <- nirs4all_run(list(list(model = "n4m:models.regularized.ridge")), data, random_state = 7, save_artifacts = FALSE, verbose = 0)
  again <- nirs4all_retrain(run, data, random_state = 7)
  # The leaves with one name are one sample.
  expect_length(run$best$predictions("cv")$sample_ids, 8L)
  scores <- function(result) result$models$scores(each = "fold")[c("partition", "fold", "unit", "metric", "value")]
  expect_identical(scores(again), scores(run))
  for (partition in c("cv", "train")) expect_identical(again$best$predictions(partition)$predicted, run$best$predictions(partition)$predicted)
})

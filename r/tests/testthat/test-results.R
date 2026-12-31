# The functions on the result of a run, against the answers of the Python binding of Core on the
# same files: `conformance/functions` of nirs4all-core, whose `derive.py` writes them.
folder <- file.path(Sys.getenv("NIRS4ALL_CONFORMANCE"), "functions")
skip_without_core()
skip_if_not(dir.exists(folder), "NIRS4ALL_CONFORMANCE, the folder `conformance` of nirs4all-core")

text <- function(name) paste(readLines(file.path(folder, paste0(name, ".json"))), collapse = "\n")
cases <- jsonlite::fromJSON(text("cases"), simplifyVector = FALSE)
wanted <- cases$expected
same <- function(found, expected) expect_equal(unname(unlist(found)), unname(unlist(expected)), tolerance = 1e-9)
values <- function(prediction) prediction$y_pred
rmse <- function(case) case$metrics[[1L]]$metrics$rmse
record <- jsonlite::fromJSON(text("new"), simplifyVector = FALSE)$dataset
X <- do.call(rbind, lapply(record$sources[[1L]]$array$values, unlist))
ids <- unlist(record$sample_ids)
bands <- "cannot check the bands"

runs <- NULL
expect_warning(runs <- nirs4all_run(unname(cases$recipes), text("train"), save_artifacts = FALSE), "1 of 2 recipes failed")
rows <- nirs4all_results(runs, "top")
best <- nirs4all_model(runs, rows[[1L]])

test_that("the results of several recipes have their failures, parameters and notices", {
  expect_identical(runs$failed[[1L]][c("pipeline", "dataset", "error")], wanted$failed[[1L]])
  expect_identical(runs$warnings, unlist(wanted$warnings))
  notes <- nirs4all_results(runs, "notes")
  expect_identical(notes$notices, unlist(wanted$notices))
  expect_identical(notes$warnings, unlist(wanted$warnings))
  expect_length(notes$failed, 1L)
  same(lapply(rows, `[[`, "rank_score"), lapply(wanted$top, `[[`, "rank_score"))
  for (i in 1:2) expect_identical(rows[[i]][c("model_name", "variant_id", "params")], wanted$top[[i]][c("model_name", "variant_id", "params")])
  expect_length(rows[[1L]]$y_pred, length(rows[[1L]]$sample_ids))
  expect_identical(nirs4all_results(runs, "best")$final$variant_id, wanted$best_variant)
  expect_identical(nirs4all_results(runs, "query", filters = list(partition = "val", fold_id = "avg"), arrays = FALSE)[[1L]]$partition, "val")
  expect_identical(nirs4all_model(runs)$run$random_state$seed, wanted$seed)
  expect_identical(nirs4all_model(runs, runs$run_ids[[1L]])$outcome$selected_variant_id, wanted$best_variant)
})

test_that("each final model predicts, and its record and its archive predict the same", {
  expect_warning(same(values(nirs4all_predict(best, X, ids)), wanted$predict$best), bands)
  same(values(nirs4all_predict(runs, text("new"))), wanted$predict$best)
  archive <- nirs4all_export(runs, tempfile(fileext = ".n4a"))
  for (source in list(archive, readBin(archive, "raw", file.size(archive)))) {
    same(values(nirs4all_predict(nirs4all_model(source, rows[[2L]]), text("new"))), wanted$predict$second)
  }
  second <- nirs4all_model(runs, rows[[2L]])
  same(values(nirs4all_predict(second, text("new"))), wanted$predict$second)
  fold <- nirs4all_results(runs, "query", filters = list(partition = "val", fold_id = "fold0"))[[1L]]
  expect_error(nirs4all_model(runs, fold), "no model of a single fold")
  for (suffix in c(".json", ".n4a")) {
    file <- tempfile(fileext = suffix)
    nirs4all_export(best, file)
    same(values(nirs4all_predict(nirs4all_load_model(file), text("new"))), wanted$predict$best)
    if (suffix == ".n4a") {
      expect_s3_class(nirs4all_load_model(file), "nirs4all_run")
      for (model in list(best, file)) {
        expect_warning(explained <- nirs4all_explain(model, list(X = X, sample_ids = ids), "linear"), bands)
        expect_equal(t(vapply(explained$attributions, function(row) unlist(row), numeric(4L))),
                     t(vapply(wanted$explain, unlist, numeric(4L))), tolerance = 1e-9)
      }
    }
    unlink(file)
  }
  folder <- tempfile()
  expect_true(file.exists(file.path(nirs4all_save_experiment(best, folder)$path, "experiment.json")))
  unlink(folder, recursive = TRUE)
})

test_that("a transfer keeps the fitted steps, and a model of one fit is read from its file", {
  moved <- nirs4all_retrain(best, text("calibration"), "transfer")
  same(values(nirs4all_predict(moved, text("new"))), wanted$transfer)
  other <- nirs4all_retrain(best, text("calibration"), "transfer", cases$new_model)
  file <- tempfile(fileext = ".n4a")
  nirs4all_export(other, file)
  stored <- nirs4all_load_model(file)
  expect_s3_class(stored, "nirs4all_fitted")
  expect_warning(same(values(nirs4all_predict(stored, X, ids)), wanted$transfer_new_model), bands)
  same(values(nirs4all_predict(nirs4all_retrain(moved, text("train")), text("new"))), wanted$retrain_fit)
  writeLines("another file", file)
  expect_error(nirs4all_load_model(file))
  unlink(file)
  expect_identical(nirs4all_trained_on(best, text("train")), TRUE)
  expect_identical(nirs4all_trained_on(best, text("calibration")), FALSE)
  prediction <- structure(list(), native_json = '{"cut_points":[[10,20]]}')
  cut <- nirs4all_scoring_targets(prediction, c(5, 10, NA, 30), c(TRUE, TRUE, TRUE, FALSE))
  expect_equal(cut$values, c(0, 1, NA, NA))
  expect_identical(cut$validity_mask, c(TRUE, TRUE, FALSE, FALSE))
  expect_identical(cut$task_type, "multiclass_classification")
  expect_error(nirs4all_scoring_targets(prediction, 5, NA), "true or false")
  named <- structure(list(), native_json = '{"cut_points":[[11],[189]],"cut_targets":["low","high"]}')
  observed <- cbind(high = c(190, 188), low = c(10, 12))
  mask <- data.frame(low = c(TRUE, FALSE), high = c(FALSE, TRUE))
  cut <- nirs4all_scoring_targets(named, observed, mask)
  expect_equal(cut$values, matrix(c(NA, 0, 0, NA), 2))
  expect_null(nirs4all_scoring_targets(suppressWarnings(nirs4all_predict(best, X, ids)), X[, 1L]))
  for (trained in list(best, text("train")))
    expect_warning(expect_identical(nirs4all_training_columns(trained, text("wide"))[[1L]],
                                    unlist(wanted$columns_from_zero) + 1L), "1500", fixed = TRUE)
})

test_that("intervals and robustness have the numbers of Core", {
  expect_no_error(calibration <- suppressWarnings(do.call(nirs4all_calibrate,
    c(list(best, text("calibration")), wanted$calibrate$options))))
  for (site in names(wanted$calibrate$radii))
    same(calibration$calibrators[[1L]][[site]]$radii[[1L]]$value, wanted$calibrate$radii[[site]])
  sites <- lapply(record$metadata["site"], unlist)
  prediction <- nirs4all_predict(best, text("new"))
  level <- nirs4all_predict_calibrated(calibration, prediction, groups = sites)$intervals
  same(as.vector(t(level[c("lower", "upper")])), lapply(wanted$intervals$cells, function(row) row[[1L]][c("lower", "upper")]))
  # The repeated scans of a dataset are one unit.
  repeated <- nirs4all_dataset(text("calibration"), repetition = "site")
  expect_identical(suppressWarnings(nirs4all_calibrate(best, repeated, small_sample_policy = "unbounded"))$options$unit, "site")
  # The archive holds the model and its calibration.
  files <- c(tempfile(fileext = ".n4a"), tempfile(fileext = ".n4a"))
  nirs4all_export(best, files[[1L]])
  suppressWarnings(nirs4all_calibrate(files[[1L]], text("calibration"), 0.8, group_by = "site", archive = files[[2L]]))
  expect_identical(nirs4all_predict_calibrated(files[[2L]], prediction, groups = sites)$intervals, level)
  expect_error(nirs4all_calibrate(best, text("calibration"), archive = files[[2L]]), "nirs4all_export()", fixed = TRUE)
  unlink(files)

  report <- do.call(nirs4all_robustness, c(list(best, text("new"), cases$scenarios), wanted$robustness$options))
  same(rmse(report$reference), wanted$robustness$reference)
  same(lapply(report$scenarios, rmse), wanted$robustness$scenarios)
  same(rmse(report$scenarios[[1L]]$slices[[1L]]), wanted$robustness$slice)
  changed <- nirs4all_change_spectra(list(text("new"), text("calibration")), cases$scenarios[[2L]])
  same(lapply(changed, function(item) item$dataset$sources[[1L]]$array$values), wanted$changed)
  expect_no_error(nirs4all_predict(best, changed[[1L]]))
  # Every digit of a matrix goes to Core and comes back.
  exact <- jsonlite::fromJSON(text("new"), simplifyVector = FALSE)
  digits <- c(1 / 3, 1 + 2^-52, 2^-60, pi * 1e-300)
  exact$dataset$sources[[1L]]$array$values <- rep(list(as.list(digits)), 5L)
  back <- nirs4all_change_spectra(list(exact), list(kind = "spectral_offset", severity = 0))
  expect_identical(unlist(back[[1L]]$dataset$sources[[1L]]$array$values), rep(digits, 5L))
  outside <- cases$outside
  alone <- suppressWarnings(nirs4all_robustness_report(text("new"), outside, list(c(outside["points"], list(scenario = cases$scenarios[[1L]])))))
  same(rmse(alone$reference), wanted$report$reference)
})

test_that("a run keeps its checkpoint and its workspace, whatever the number of workers", {
  place <- tempfile()
  dir.create(place)
  train <- function() nirs4all_run(cases$recipes$search, text("train"), n_jobs = 2,
    checkpoint = file.path(place, "folds.jsonl"), workspace_path = file.path(place, "ws"))
  first <- train()
  expect_true(file.exists(file.path(place, "folds.jsonl")))
  again <- train()
  expect_match(paste(again$run$notices, collapse = " "), "folds.jsonl", fixed = TRUE)
  same(nirs4all_results(again)[[1L]]$rank_score, wanted$top[[1L]]$rank_score)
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
  expect_equal(found$y_pred, expected[order], tolerance = 1e-10)
  expect_identical(found$sample_ids, example$ids[order])
  one <- suppressWarnings(nirs4all_predict(run, list(X = example$X[5L, , drop = FALSE], metadata = list(site = site[5L]))))
  expect_equal(one$y_pred, expected[5L], tolerance = 1e-10)
  expect_error(nirs4all_predict(run, example$X[order, ]), "`site`", fixed = TRUE)
})

test_that("the scans of a sample give one score", {
  plant <- rep(sprintf("p%02d", 1:12), each = 3L)
  folds <- lapply(0:1, function(k) list(fold_id = paste0("fold", k), train_sample_ids = example$ids[match(plant, unique(plant)) %% 2L != k],
                                        validation_sample_ids = example$ids[match(plant, unique(plant)) %% 2L == k]))
  run <- quiet_run(list(list(model = ridge())), nirs4all_dataset(example$X, example$y, example$ids, data.frame(plant = plant),
    folds = folds, repetition = "plant", aggregate = list(column = "plant", method = "mean")))
  stored <- nirs4all_results(run, "top", aggregated = TRUE)[[1]]
  expect_length(stored$sample_ids, 12L)
  for (by in list(TRUE, "plant")) {
    joined <- nirs4all_results(run, "top", by_repetition = by)[[1]]
    expect_equal(joined$rank_score, stored$rank_score)
    expect_equal(joined$y_pred, stored$y_pred)
  }
  rows <- nirs4all_results(run, "query", filters = list(partition = "val"), by_repetition = "plant")
  by_plant <- Filter(function(row) !is.null(row$aggregation), rows)
  expect_gt(length(by_plant), 0L)
  for (row in by_plant) expect_true(all(unlist(row$aggregation$unit_sizes) == 3L))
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
    expect_identical(nirs4all_predict(model, rows[, 5:1])$y_pred, expected$y_pred)
    expect_identical(nirs4all_predict(model, as.data.frame(rows[, 5:1]), sample_ids = letters[1:7])$sample_ids, letters[1:7])
    expect_error(nirs4all_predict(model, rows[, 1:4]), "lacks 1 band")
    expect_warning(without <- nirs4all_predict(model, example$new), "cannot check the bands")
    expect_identical(without$y_pred, expected$y_pred)
  }
  listed <- nirs4all_inspect_n4a(file)
  expect_type(listed, "list")
  expect_match(nirs4all_native_json(listed), "sha256")
})

test_that("two rows are compared, groups are summed up, and the folds have their weights", {
  run <- example_run(nirs4all_operator("n4m:models.regularized.ridge", alpha = list(`_or_` = list(0.1, 1000))))
  names <- unique(vapply(nirs4all_results(run, "query", filters = list(partition = "val", fold_id = "avg")), `[[`, "", "variant_id"))
  expect_length(names, 2L)
  compared <- nirs4all_results(run, "compare", rows = lapply(names, function(name) list(variant_id = name)), metric = "rmse")
  expect_gt(length(compared), 0L)
  summed <- nirs4all_results(run, "summary", by = "variant_id", metrics = "rmse")
  expect_gt(length(summed), 0L)
  # Several models predict a test row, so their mean has weights.
  tested <- quiet_run(list(list(split = "kfold", params = list(n_splits = 3L)), list(model = ridge())),
    nirs4all_dataset(example$X, example$y, example$ids, partition = rep(c("train", "test"), c(27L, 9L))))
  weighted <- nirs4all_results(tested, "query", filters = list(partition = "test", fold_id = "w_avg"))[[1L]]$weights
  expect_equal(sum(weighted), 1, tolerance = 1e-12)
  expect_length(weighted, 3L)
  expect_length(names(weighted), 3L)
  classes <- example_run(nirs4all_operator("n4m:models.sparse.sparse_pls_da", n_components = 2L), example$label)
  expect_setequal(unlist(nirs4all_results(classes, "classes")), levels(example$label))
})

test_that("new rows go through the fitted steps", {
  center <- nirs4all_controller(fit = function(X) colMeans(X), transform = function(model, X) sweep(X, 2L, model))
  run <- example_run(ridge(), before = list(center))
  table <- suppressWarnings(nirs4all_transform(run, example$new))[[1L]]
  expect_equal(unname(table$values), sweep(example$new, 2L, colMeans(example$X)), tolerance = 1e-12)
  expect_length(nirs4all_results(run, "steps"), 1L)
})

test_that("full retraining keeps the predictions and scores by sample", {
  y <- rep(0:7, each = 2)
  data <- nirs4all_dataset(matrix(1:32, 16), y, metadata = list(leaf = as.character(y)),
                           repetition = "leaf", aggregate = "leaf")
  run <- nirs4all_run(list(list(model = "n4m:models.regularized.ridge")), data, random_state = 7, save_artifacts = FALSE)
  again <- nirs4all_retrain(run, data, random_state = 7)
  rows <- function(result) lapply(nirs4all_results(result, "query"), function(row) row[c("partition", "fold_id", "scores", "y_pred")])
  first <- rows(run)
  expect_true(any(endsWith(vapply(first, `[[`, "", "fold_id"), "_agg")))
  expect_identical(rows(again), first)
})

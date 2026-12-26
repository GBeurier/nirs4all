# The functions on the result of a run, against the answers of the Python binding of Core on the
# same files: `conformance/functions` of nirs4all-core, whose `derive.py` writes them.
source(test_path("..", "helpers", "core_roles.R"), local = TRUE)
folder <- file.path(Sys.getenv("NIRS4ALL_CONFORMANCE"), "functions")
skip_if_not(core_available, "nirs4all-core-archive")
skip_if_not(dir.exists(folder), "NIRS4ALL_CONFORMANCE, the folder `conformance` of nirs4all-core")

text <- function(name) paste(readLines(file.path(folder, paste0(name, ".json"))), collapse = "\n")
cases <- jsonlite::fromJSON(text("cases"), simplifyVector = FALSE)
wanted <- cases$expected
same <- function(found, expected) expect_equal(unname(unlist(found)), unname(unlist(expected)), tolerance = 1e-9)
values <- function(prediction) prediction$outputs[[1L]]$predictions[[1L]]$values
rmse <- function(case) case$metrics[[1L]]$metrics$rmse
record <- jsonlite::fromJSON(text("new"), simplifyVector = FALSE)$dataset
X <- do.call(rbind, lapply(record$sources[[1L]]$array$values, unlist))
ids <- unlist(record$sample_ids)
bands <- "cannot check the bands"

runs <- NULL
expect_warning(runs <- nirs4all_run_pipelines(list(list(dataset = text("train"))), cases$recipes), "1 of 2 recipes failed")
rows <- nirs4all_pipeline_results(runs, "top")
best <- nirs4all_pipeline_model(runs, rows[[1L]])

test_that("the results of several recipes have their failures, parameters and notices", {
  expect_identical(runs$failed[[1L]][c("pipeline", "dataset", "error")], wanted$failed[[1L]])
  expect_identical(runs$warnings, unlist(wanted$warnings))
  notes <- nirs4all_pipeline_results(runs, "notes")
  expect_identical(notes$notices, unlist(wanted$notices))
  expect_identical(notes$warnings, unlist(wanted$warnings))
  expect_length(notes$failed, 1L)
  same(lapply(rows, `[[`, "rank_score"), lapply(wanted$top, `[[`, "rank_score"))
  for (i in 1:2) expect_identical(rows[[i]][c("model_name", "variant_id", "params")], wanted$top[[i]][c("model_name", "variant_id", "params")])
  expect_length(rows[[1L]]$y_pred, length(rows[[1L]]$sample_ids))
  expect_identical(nirs4all_pipeline_results(runs, "best")$final$variant_id, wanted$best_variant)
  expect_identical(nirs4all_pipeline_results(runs, "query", filters = list(partition = "val", fold_id = "avg"), arrays = FALSE)[[1L]]$partition, "val")
  expect_identical(nirs4all_pipeline_model(runs)$run$random_state$seed, wanted$seed)
  expect_identical(nirs4all_pipeline_model(runs, runs$run_ids[[1L]])$outcome$selected_variant_id, wanted$best_variant)
})

test_that("a run gives the classes of its final model", {
  expect_length(nirs4all_pipeline_results(runs, "classes"), 0L)
  file <- file.path(folder, "..", "scenarios", "data", "native_spectra_text_classes.json")
  data <- paste(readLines(file, encoding = "UTF-8"), collapse = "\n")
  recipe <- list(schema = "dag-ml.pipeline-dsl.v1", dsl = list(id = "classes", pipeline = list(list(model = list(
    class = "n4m:models.classification.pls_logistic", params = list(n_components = 1L))))))
  run <- nirs4all_run_pipelines(list(list(dataset = data)), list(recipe))
  names <- unlist(jsonlite::fromJSON(data, simplifyVector = FALSE)$dataset$y$values)
  expect_setequal(nirs4all_pipeline_results(run, "classes"), names)
})

test_that("each final model predicts, and its record and its archive predict the same", {
  expect_warning(same(values(nirs4all_pipeline_predict(best, X, ids)), wanted$predict$best), bands)
  second <- nirs4all_pipeline_model(runs, rows[[2L]])
  same(values(nirs4all_pipeline_predict(second, dataset = text("new"))), wanted$predict$second)
  for (suffix in c(".json", ".n4a")) {
    file <- tempfile(fileext = suffix)
    nirs4all_pipeline_export(best, file)
    same(values(nirs4all_pipeline_predict(nirs4all_pipeline_load(file), dataset = text("new"))), wanted$predict$best)
    if (suffix == ".n4a") {
      expect_s3_class(nirs4all_load_model(file), "nirs4all_native_pipeline")
      for (model in list(best, file)) {
        expect_warning(explained <- nirs4all_pipeline_explain(model, X, ids, list(method = "linear")), bands)
        expect_equal(t(vapply(explained$attributions, function(row) unlist(row), numeric(4L))),
                     t(vapply(wanted$explain, unlist, numeric(4L))), tolerance = 1e-9)
      }
    }
    unlink(file)
  }
  folder <- tempfile()
  expect_true(file.exists(file.path(nirs4all_pipeline_save(best, folder)$path, "experiment.json")))
  unlink(folder, recursive = TRUE)
})

test_that("a transfer keeps the fitted steps, and a model of one fit is read from its file", {
  moved <- nirs4all_transfer(best, text("calibration"))
  same(values(nirs4all_pipeline_predict(moved, dataset = text("new"))), wanted$transfer)
  other <- nirs4all_transfer(best, text("calibration"), cases$new_model)
  file <- tempfile(fileext = ".n4a")
  nirs4all_pipeline_export(other, file)
  stored <- nirs4all_load_model(file)
  expect_s3_class(stored, "nirs4all_fitted_model")
  expect_warning(same(values(nirs4all_pipeline_predict(stored, X, ids)), wanted$transfer_new_model), bands)
  same(values(nirs4all_pipeline_predict(nirs4all_pipeline_retrain(moved, text("train")), dataset = text("new"))), wanted$retrain_fit)
  writeLines("another file", file)
  expect_null(nirs4all_load_model(file))
  unlink(file)
  expect_identical(nirs4all_trained_on(best, text("train")), TRUE)
  expect_identical(nirs4all_trained_on(best, text("calibration")), FALSE)
  for (trained in list(best, text("train")))
    expect_warning(expect_identical(nirs4all_training_columns(text("wide"), trained)[[1L]],
                                    unlist(wanted$columns_from_zero) + 1L), "1500", fixed = TRUE)
})

test_that("intervals and robustness have the numbers of Core", {
  expect_no_error(calibration <- suppressWarnings(do.call(nirs4all_calibrate_pipeline,
    c(list(best, text("calibration")), wanted$calibrate$options))))
  for (site in names(wanted$calibrate$radii))
    same(calibration$calibrators[[1L]][[site]]$radii[[1L]]$value, wanted$calibrate$radii[[site]])
  level <- nirs4all_predict_intervals(best, text("new"), calibration)$results[[1L]]
  same(lapply(level$cells, function(row) row[[1L]][c("lower", "upper")]),
       lapply(wanted$intervals$cells, function(row) row[[1L]][c("lower", "upper")]))
  # The archive holds the model and its calibration.
  files <- c(tempfile(fileext = ".n4a"), tempfile(fileext = ".n4a"))
  nirs4all_pipeline_export(best, files[[1L]])
  suppressWarnings(nirs4all_calibrate_pipeline(files[[1L]], text("calibration"), 0.8, group_by = "site", archive = files[[2L]]))
  expect_identical(nirs4all_predict_intervals(files[[2L]], text("new"))$results[[1L]]$cells, level$cells)
  expect_error(nirs4all_calibrate_pipeline(best, text("calibration"), archive = files[[2L]]), "nirs4all_pipeline_export()", fixed = TRUE)
  unlink(files)

  report <- do.call(nirs4all_pipeline_robustness, c(list(best, text("new"), cases$scenarios), wanted$robustness$options))
  same(rmse(report$reference), wanted$robustness$reference)
  same(lapply(report$scenarios, rmse), wanted$robustness$scenarios)
  same(rmse(report$scenarios[[1L]]$slices[[1L]]), wanted$robustness$slice)
  changed <- nirs4all_change_spectra(list(text("new"), text("calibration")), cases$scenarios[[2L]])
  same(lapply(changed, function(item) item$dataset$sources[[1L]]$array$values), wanted$changed)
  expect_no_error(nirs4all_pipeline_predict(best, dataset = changed[[1L]]))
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
  train <- function() nirs4all_run_pipeline(text("train"), cases$recipes$search, n_jobs = 2,
    checkpoint = file.path(place, "folds.jsonl"), workspace = file.path(place, "ws"))
  first <- train()
  expect_true(file.exists(file.path(place, "folds.jsonl")))
  again <- train()
  expect_match(paste(again$run$notices, collapse = " "), "folds.jsonl", fixed = TRUE)
  same(nirs4all_pipeline_results(again)[[1L]]$rank_score, wanted$top[[1L]]$rank_score)
  expect_length(nirs4all_native_workspace(file.path(place, "ws"), "find_runs", read_only = TRUE)$result, 2L)
  unlink(place, recursive = TRUE)
})

test_that("a recipe gives its variants, and its language its words", {
  page <- nirs4all_expand_recipe(cases$expand)
  expect_equal(lapply(page$variants, `[[`, "value"), wanted$expanded)
  words <- nirs4all_recipe_keywords()
  expect_true(all(c("pipeline", "_or_", "finetune_params") %in% words$name))
})

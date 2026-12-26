# The recipes that R writes: steps of Methods, of R libraries and of your own functions, with their searches, seeds,
# weights and sessions.
best <- function(run) nirs4all_results(run, "best")
own <- nirs4all_controller(
  fit = function(X, y, weights = NULL) stats::lm.fit(cbind(1, X), y)$coefficients,
  predict = function(model, X) cbind(1, X) %*% model)

test_that("a controller says what is wrong", {
  expect_error(nirs4all_controller(fit = 1), "`fit` must be a function")
  expect_error(nirs4all_controller(fit = function(X, y) 1), "a model needs")
  host <- nirs4all:::.nirs4all_host()
  describe <- function(operator, params = NULL, role = NULL)
    host(list(action = "describe", operator = operator, params = params, task = list(role = role)), NULL, NULL, NULL)$fields$operator
  expect_identical(describe("stats::lm")$roles, list("regressor"))
  expect_identical(describe("stats::lm")$library, paste("stats", getRversion()))
  expect_null(describe("stats::no_such_model"))
  expect_null(describe("noSuchPackage::model"))
  expect_error(describe("nirs4all::nirs4all_get_active_workspace", role = "regressor"), "returns no nirs4all_controller")
  expect_error(describe("stats::lm", role = "classifier"), "is for regression")
  expect_error(describe("stats::lm", list(data = 1), "regressor"), "remove it")
})

test_that("a length of a frame keeps its sign and its high bytes", {
  length <- nirs4all:::.nirs4all_host_length
  expect_identical(length(as.raw(rep(255L, 8L))), -1)
  expect_identical(length(as.raw(c(1L, 0L, 0L, 128L, 2L, 0L, 0L, 0L))), 1 + 128 * 256^3 + 2 * 256^4)
})

test_that("your own functions are a model and a transformation, and the file keeps them", {
  skip_without_core()
  half <- function(X) X / 2
  run <- quiet_run(list(half, list(model = own)), nirs4all_dataset(example$X, example$y, example$ids, folds = example_folds))
  direct <- unname(stats::predict(stats::lm(y ~ ., data.frame(y = example$y, example$X)), data.frame(example$new)))
  file <- nirs4all_export(run, tempfile(fileext = ".n4a"))
  on.exit(unlink(file))
  expect_equal(suppressWarnings(nirs4all_predict(file, example$new))$y_pred, direct, tolerance = 1e-10)
  expect_identical(run$run$operators[[1L]]$version, paste("R", getRversion()))
  expect_identical(Sys.getenv("NIRS4ALL_HOST_R"), "")
  # An error of a function comes back with its text.
  broken <- nirs4all_controller(fit = function(X, y) stop("no water in the tank"), predict = function(model, X) X[, 1L])
  expect_error(example_run(broken), "no water in the tank")
})

test_that("the steps of recipes and prospectr change the spectra before a model", {
  skip_without_core()
  skip_if_not_installed("recipes")
  skip_if_not_installed("prospectr")
  scale <- nirs4all_recipes(function(recipe) recipes::step_normalize(recipe, recipes::all_predictors()))
  run <- example_run(ridge(), before = list(nirs4all_operator("prospectr::standardNormalVariate"), scale))
  same <- example_run(ridge(), before = list(nirs4all_operator("n4m:preprocessing.scatter.snv", ddof = 1L),
                                             nirs4all_operator("n4m:preprocessing.scaling.standard_scale", ddof = 1L)))
  predicted <- function(run) suppressWarnings(nirs4all_predict(run, example$new))$y_pred
  expect_equal(predicted(run), predicted(same), tolerance = 1e-10)
})

test_that("a model of parsnip and a learner of mlr3 are steps too", {
  skip_without_core()
  predicted <- function(run) suppressWarnings(nirs4all_predict(run, example$new))$y_pred
  if (requireNamespace("parsnip", quietly = TRUE)) {
    spec <- parsnip::set_engine(parsnip::linear_reg(), "lm")
    direct <- stats::predict(parsnip::fit_xy(spec, as.data.frame(example$X), example$y), as.data.frame(example$new))[[1L]]
    expect_equal(predicted(example_run(spec)), direct, tolerance = 1e-10)
    expect_error(example_run(parsnip::rand_forest()), "mode")
  }
  skip_if_not_installed("mlr3")
  skip_if_not_installed("rpart")
  expect_identical(predicted(example_run(mlr3::lrn("regr.rpart", minsplit = 4L))),
                   predicted(example_run(nirs4all_operator("mlr3::lrn", .key = "regr.rpart", minsplit = 4L))))
})

test_that("a search changes the parameters of an R model", {
  skip_without_core()
  skip_if_not_installed("pls")
  # One component does not describe these columns, and a grid finds more.
  model <- list(model = nirs4all_operator("pls::plsr", ncomp = 1L), finetune_params = list(
    n_trials = 3L, model_params = list(ncomp = list(1L, 2L, 4L))))
  data <- nirs4all_dataset(example$X, example$y, example$ids, folds = example_folds)
  run <- quiet_run(list(model), data, random_state = 1L)
  generated <- quiet_run(list(list(model = list(class = "r:pls::plsr", params = list(ncomp = list(`_or_` = list(1L, 4L)))))), data)
  expect_identical(best(generated)$cv$params$ncomp, 4L)
  expect_lt(best(run)$cv$val_score, 0.5)
  alone <- as.numeric(stats::predict(pls::plsr(example$y ~ example$X, ncomp = 4L), ncomp = 4L, newdata = example$new))
  expect_equal(suppressWarnings(nirs4all_predict(generated, example$new))$y_pred, alone, tolerance = 1e-10)
})

test_that("the seed of the run gives the draws of each model again", {
  skip_without_core()
  draw <- nirs4all_controller(fit = function(X, y) stats::rnorm(1L), predict = function(model, X) rep(model, nrow(X)))
  asked <- nirs4all_controller(fit = function(X, y, seed) seed, predict = function(model, X) rep(model, nrow(X)))
  predicted <- function(model, seed) suppressWarnings(nirs4all_predict(example_run(model, random_state = seed), example$new))$y_pred[[1L]]
  set.seed(8)
  before <- .Random.seed
  first <- predicted(draw, 3L)
  expect_identical(.Random.seed, before)
  kinds <- RNGkind("Wichmann-Hill")
  on.exit(RNGkind(kinds[[1L]]))
  expect_identical(predicted(draw, 3L), first)
  expect_false(predicted(draw, 4L) == first)
  expect_true(predicted(asked, 3L) > 0 && predicted(asked, 3L) < 2^31)
  # A run without a seed gets one, and says which.
  run <- example_run(draw)
  expect_identical(suppressWarnings(nirs4all_predict(example_run(draw, random_state = run$run$random_state$seed), example$new))$y_pred,
                   suppressWarnings(nirs4all_predict(run, example$new))$y_pred)
})

test_that("a metadata column gives the weights of an R model", {
  skip_without_core()
  model <- list(model = nirs4all_operator("stats::lm"), fit_inputs = list(sample_weight = "w"))
  run <- quiet_run(list(model), nirs4all_dataset(example$X, example$y, example$ids, data.frame(w = example$weights), folds = example_folds))
  direct <- stats::predict(stats::lm(y ~ ., data.frame(y = example$y, example$X), weights = example$weights), data.frame(example$new))
  expect_equal(suppressWarnings(nirs4all_predict(run, example$new))$y_pred, unname(direct), tolerance = 1e-10)
  model$fit_inputs$sample_weight <- "missing"
  expect_error(quiet_run(list(model), nirs4all_dataset(example$X, example$y)), "missing")
})

test_that("a recipe is a list, an object of n4m, JSON text, or a JSON or YAML file", {
  skip_without_core()
  skip_if_not_installed("n4m")
  data <- nirs4all_dataset(example$X, example$y, example$ids, folds = example_folds)
  score <- function(recipe) best(quiet_run(recipe, data))$cv$val_score
  expected <- score(list(nirs4all_operator("n4m:preprocessing.scatter.snv"), list(model = ridge(0.5))))
  expect_identical(score(list(n4m::n4m_snv(), list(model = n4m::n4m_ridge(alpha = 0.5)))), expected)
  expect_identical(score(list(n4m::n4m_snv(), n4m::n4m_ridge(alpha = 0.5))), expected)
  text <- '{"pipeline": [{"class": "n4m:preprocessing.scatter.snv"}, {"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": 0.5}}}]}'
  expect_identical(score(text), expected)
  files <- c(tempfile(fileext = ".json"), tempfile(fileext = ".yaml"))
  on.exit(unlink(files))
  writeLines(text, files[[1L]])
  writeLines(c("pipeline:", "  - {class: n4m:preprocessing.scatter.snv}",
               "  - model: {class: n4m:models.regularized.ridge, params: {alpha: 0.5}}"), files[[2L]])
  for (file in files) expect_identical(score(file), expected)
  expect_error(score("no-such-file.yaml"), "no-such-file")
  expect_error(score(list(nirs4all_operator("n4m:no.such.method"))), "no.such.method", fixed = TRUE)
})

test_that("a number of a recipe keeps every digit, and an integer that R rounds is refused", {
  skip_without_core()
  alpha <- 1 / 3 + 2^-54
  run <- example_run(ridge(alpha))
  expect_identical(best(run)$cv$params$alpha, alpha)
  expect_error(nirs4all_generate_variants(list(pipeline = list(nirs4all_operator("n4m:a", seed = 2^53 + 2)))), "2\\^53|integer")
  text <- '{"pipeline": [{"class": "n4m:a", "params": {"seed": 9007199254740993}}]}'
  expect_match(nirs4all_native_json(nirs4all_command("recipe-expand", record = paste0('{"template": ', text, "}"))), "9007199254740993", fixed = TRUE)
})

test_that("generators give the variants", {
  skip_without_core()
  recipe <- list(pipeline = list(list(model = nirs4all_operator("n4m:models.regularized.ridge", alpha = list(`_or_` = list(0.1, 1, 10))))))
  variants <- nirs4all_generate_variants(recipe)
  expect_length(variants, 3L)
  expect_length(nirs4all_generate_variants(recipe, seed = 1L, sample = 2L), 2L)
  expect_true("finetune_params" %in% nirs4all_get_keyword_registry()$name)
})

test_that("several recipes and datasets run together, and refit keeps several models", {
  skip_without_core()
  data <- nirs4all_dataset(example$X, example$y, example$ids, folds = example_folds)
  recipes <- list(list(list(model = ridge(0.1))), list(list(model = ridge(10))))
  runs <- quiet_run(recipes, list(data, nirs4all_dataset(example$X, -example$y, example$ids, folds = example_folds, name = "other")))
  expect_length(runs$run_ids, 4L)
  expect_setequal(vapply(nirs4all_results(runs, "top", n = 4), `[[`, "", "dataset"), c("dataset", "other"))
  expect_s3_class(as.data.frame(runs), "data.frame")
  choice <- list(list(model = nirs4all_operator("n4m:models.regularized.ridge", alpha = list(`_or_` = list(0.1, 1, 10)))))
  expect_length(nirs4all_results(quiet_run(choice, data, refit = list(top_k = 2L)), "query", filters = list(fold_id = "final", partition = "train")), 2L)
  expect_null(best(quiet_run(choice, data, refit = FALSE))$final)
  chosen <- quiet_run(choice, data, selection = list(metric = "r2"))
  expect_gt(best(chosen)$cv$val_score, 0.5)
})

test_that("a session keeps its options and its last model", {
  skip_without_core()
  data <- nirs4all_dataset(example$X, example$y, example$ids, folds = example_folds)
  session <- nirs4all_session(list(list(model = ridge())), name = "ridge", save_artifacts = FALSE, random_state = 11L)
  expect_error(nirs4all_predict(session, example$new), "no model yet")
  suppressWarnings(session$run(data))
  expect_equal(session$model$run$random_state$seed, 11L)
  first <- suppressWarnings(nirs4all_predict(session, example$new))$y_pred
  file <- nirs4all_export(session, tempfile(fileext = ".n4a"))
  on.exit(unlink(file))
  again <- nirs4all_load_session(file)
  expect_identical(suppressWarnings(nirs4all_predict(again, example$new))$y_pred, first)
  suppressWarnings(nirs4all_retrain(session, nirs4all_dataset(example$X, 2 * example$y, example$ids)))
  expect_false(isTRUE(all.equal(suppressWarnings(nirs4all_predict(session, example$new))$y_pred, first)))
  expect_error(nirs4all_session(verbose = 1), "no option `verbose`")
})

test_that("a search keeps its trials, and goes on with them", {
  skip_without_core()
  folder <- tempfile("study-")
  on.exit(unlink(folder, recursive = TRUE))
  data <- nirs4all_dataset(example$X, example$y, example$ids, folds = example_folds)
  search <- function(trials, ...) {
    run <- quiet_run(list(list(model = ridge())), data, tuning = list(n_trials = trials, sampler = "random", seed = 5L,
      space = list(model.alpha = list(type = "float", low = 0.01, high = 10)), ...))
    vapply(run$run$searches[[1L]]$trials, function(trial) c(trial$params$model.alpha, trial$score), c(0, 0))
  }
  whole <- search(6L)
  search(3L, storage = folder)
  expect_length(list.files(folder), 1L)
  expect_identical(search(6L, storage = folder, resume = TRUE), whole)
  expect_error(search(6L, resume = TRUE), "need `storage`")
})

test_that("a run goes on without a variant whose R model fails", {
  skip_without_core()
  fails <- nirs4all_controller(fit = function(X, y) stop("too few rows"), predict = function(model, X) X[, 1L])
  data <- nirs4all_dataset(example$X, example$y, example$ids, folds = example_folds)
  expect_warning(run <- nirs4all_run(list(list(`_or_` = list(list(model = fails), list(model = ridge())))), data, save_artifacts = FALSE), "too few rows")
  alone <- example_run(ridge())
  expect_identical(suppressWarnings(nirs4all_predict(run, example$new))$y_pred, suppressWarnings(nirs4all_predict(alone, example$new))$y_pred)
})

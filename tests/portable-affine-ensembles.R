library(nirs4all)
source(if (file.exists("helpers/reference_models.R"))
  "helpers/reference_models.R" else "tests/helpers/reference_models.R", local = TRUE)

# Boosting and fused sparse PLS are compared with base R. The seeded resampling of
# BaggingPLS and RandomSubspacePLS uses C++ standard library functions whose draws
# may differ between platforms, so those two are compared with a repeated fit and,
# without any random choice, with ordinary PLS.
X <- outer(seq_len(21L), seq_len(12L), function(s, b)
  sin(s * b / 9) + cos(s + b / 7) + s * b / 100)
colnames(X) <- paste0("wl", seq_len(ncol(X)))
y <- 1.3 + 0.7 * X[, 2L] - 0.4 * X[, 6L]
held <- X[c(2L, 8L, 17L), , drop = FALSE] + 0.031
cases <- list(
  fused_sparse_pls = list(params = list(), class = "n4m.FusedSparsePLS",
    expected = ref_fused_pls_predict(X, y, held, 2L, 0.05, 0.05)),
  bagging_pls = list(params = list(n_estimators = 7L, seed = 13L),
    class = "n4m.BaggingPLS"),
  boosting_pls = list(params = list(n_estimators = 7L, learning_rate = 0.3),
    class = "n4m.BoostingPLS",
    expected = ref_boosted_pls_predict(X, y, held, 2L, 7L, 0.3)),
  random_subspace_pls = list(params = list(n_estimators = 7L,
    features_per_subspace = 5L, seed = 13L),
    class = "n4m.RandomSubspacePLS"))

for (method in names(cases)) {
  case <- cases[[method]]
  probe <- nirs4all_fit(nirs4all_pipeline(learner = nirs4all_n4m_method(
    method, 2L, case$params)), X, y)
  actual <- as.numeric(predict(probe, held))
  if (!is.null(case$expected))
    stopifnot(max(abs(actual - case$expected)) < 1e-10)
  cases[[method]]$reference <- if (is.null(case$expected))
    actual else case$expected
}

for (method in names(cases)) {
  case <- cases[[method]]
  pipeline <- nirs4all_pipeline(learner = nirs4all_n4m_method(
    method, 2L, case$params))
  fitted <- nirs4all_fit(pipeline, X, y)
  expected <- case$reference
  actual <- as.numeric(predict(fitted, held))
  max_error <- max(abs(actual - expected))
  if (!is.finite(max_error) || max_error >= 1e-10)
    stop(sprintf("%s native ensemble oracle max_abs=%.17g; actual=%s; expected=%s",
      method, max_error, paste(format(actual, digits = 17L), collapse = ","),
      paste(format(expected, digits = 17L), collapse = ",")))
  stopifnot(max(abs(as.numeric(n4m::n4m_predict(fitted$state$native_model,
    held)) - expected)) < 1e-10)
  bytes <- nirs4all_export_native_model(fitted)
  descriptor <- n4m::n4m_model_descriptor(bytes)
  stopifnot(identical(descriptor$algorithm, 11L),
    identical(descriptor$n_features, as.integer(ncol(X))),
    identical(descriptor$n_targets, 1L))
  imported <- nirs4all_import_native_model(bytes, pipeline, colnames(X))
  stopifnot(max(abs(predict(imported, held) - expected)) < 1e-10)
  file <- tempfile(fileext = ".rds")
  nirs4all_save(fitted, file)
  stopifnot(max(abs(predict(nirs4all_load(file), held) - expected)) < 1e-10)
  unlink(file)
  for (format in c("json", "yaml")) {
    recipe <- nirs4all_export_pipeline(pipeline, format)
    stopifnot(identical(tail(nirs4all_portable_class_names(
      nirs4all_load_pipeline(recipe)), 1L), case$class))
    parsed <- nirs4all_pipeline_from_portable(recipe)
    stopifnot(identical(parsed$learner$spec, pipeline$learner$spec),
      max(abs(predict(nirs4all_fit(parsed, X, y), held) - expected)) < 1e-10)
  }
}

# Native defaults remain the dispatcher defaults when optional fields are
# omitted from the recipe, including deterministic seed zero.
for (method in names(cases)) {
  pipeline <- nirs4all_pipeline(learner = nirs4all_n4m_method(method))
  recipe <- nirs4all_export_pipeline(pipeline)
  parsed <- nirs4all_pipeline_from_portable(recipe)
  stopifnot(identical(parsed$learner$spec, pipeline$learner$spec),
    max(abs(predict(nirs4all_fit(parsed, X, y), held) -
      predict(nirs4all_fit(pipeline, X, y), held))) < 1e-10)
}

bad <- list(
  list("fused_sparse_pls", list(l1_lambda = -0.1)),
  list("fused_sparse_pls", list(fusion_lambda = Inf)),
  list("bagging_pls", list(n_estimators = 0L)),
  list("bagging_pls", list(seed = -1L)),
  list("bagging_pls", list(seed = .Machine$integer.max + 1)),
  list("boosting_pls", list(learning_rate = 0)),
  list("boosting_pls", list(learning_rate = 1.2)),
  list("boosting_pls", list(learning_rate = NaN)),
  list("random_subspace_pls", list(features_per_subspace = 1.5)),
  list("random_subspace_pls", list(features_per_subspace = 0L)),
  list("random_subspace_pls", list(unknown = 1L)))
for (item in bad)
  stopifnot(inherits(try(nirs4all_n4m_method(item[[1L]], 2L,
    item[[2L]]), silent = TRUE), "try-error"))
# Without a value, each model draws half of the columns.
subspace <- function(...) predict(nirs4all_fit(nirs4all_pipeline(
  learner = nirs4all_n4m_method("random_subspace_pls", 2L, list(...))),
  X[, 1:8, drop = FALSE], y), held[, 1:8, drop = FALSE])
stopifnot(identical(subspace(), subspace(features_per_subspace = 4L)),
  inherits(try(nirs4all_fit(nirs4all_pipeline(
    learner = nirs4all_n4m_method("random_subspace_pls", params = list(
      features_per_subspace = 13L))), X, y), silent = TRUE), "try-error"))

# One estimator that sees every variable is unscaled PLS.
stopifnot(max(abs(predict(nirs4all_fit(nirs4all_pipeline(
  learner = nirs4all_n4m_method("random_subspace_pls", 2L, list(n_estimators = 1L,
    features_per_subspace = ncol(X), seed = 13L))), X, y), held) -
    ref_pls_predict(X, y, held, 2L, scale = FALSE))) < 1e-10)

cli <- Sys.getenv("NIRS4ALL_DAGML_CLI")
if (nzchar(cli) && file.exists(cli) && requireNamespace("dagml", quietly = TRUE)) {
  for (method in names(cases)) {
    pipeline <- nirs4all_pipeline(learner = nirs4all_n4m_method(
      method, 2L, cases[[method]]$params))
    outcome <- nirs4all_dag_cv_refit_predict(pipeline, X, y,
      folds = 3L, cli = cli)
    stopifnot(max(abs(nirs4all_dag_predict(outcome, held) -
      predict(nirs4all_fit(pipeline, X, y), held))) < 1e-10)
    expected_oof <- numeric(nrow(X))
    for (fold in 0:2) {
      validation <- seq_len(nrow(X))[(seq_len(nrow(X)) - 1L) %% 3L == fold]
      training <- setdiff(seq_len(nrow(X)), validation)
      expected_oof[validation] <- predict(nirs4all_fit(pipeline,
        X[training, , drop = FALSE], y[training]),
        X[validation, , drop = FALSE])
    }
    ids <- sprintf("sample:%08d", seq_len(nrow(X)))
    for (average in outcome$oof_average_results) {
      block <- average$aggregated_predictions[[1L]]
      block_ids <- vapply(block$unit_ids, `[[`, "", "id")
      values <- vapply(block$values,
        function(value) as.numeric(value[[1L]]), numeric(1))
      stopifnot(length(values) == nrow(X),
        max(abs(values - expected_oof[match(block_ids, ids)])) < 1e-10)
    }
  }
}

# random_state seeds a model that has no seed of its own.
for (method in c("bagging_pls", "random_subspace_pls")) {
  params <- c(list(n_components = 2L), cases[[method]]$params)
  recipe <- function(random_state, params) as.numeric(predict(nirs4all_fit(
    nirs4all_pipeline_from_portable(list(random_state = random_state, pipeline = list(
      list(model = list(class = cases[[method]]$class, params = params))))), X, y), held))
  unseeded <- params[names(params) != "seed"]
  stopifnot(identical(recipe(13L, unseeded), cases[[method]]$reference),
            identical(recipe(7L, params), cases[[method]]$reference),
            !identical(recipe(7L, unseeded), cases[[method]]$reference))
}

# Trained pipelines written by Python and by R, read from a stored file. The
# file records who wrote each envelope; see tests/helpers/make_*_trained_pipelines.
source(test_path("..", "helpers", "reference_models.R"), local = TRUE)
source(test_path("..", "helpers", "core_roles.R"), local = TRUE)
exchange <- jsonlite::fromJSON(test_path("..", "fixtures", "trained_pipelines.json"),
                               simplifyVector = FALSE)
matrix_of <- function(rows, names) {
  values <- do.call(rbind, lapply(rows, function(row) as.numeric(unlist(row))))
  colnames(values) <- unlist(names)
  values
}
datasets <- lapply(exchange$datasets, function(data) {
  y <- unlist(data$y)
  list(train = matrix_of(data$train, data$feature_names),
       held = matrix_of(data$held, data$feature_names),
       y = if (is.character(y)) factor(y) else y)
})
envelope_text <- function(envelope) as.character(jsonlite::toJSON(
  envelope, auto_unbox = TRUE, null = "null", digits = NA))
# The envelopes hold models of n4m 1.10.1, and a retrain uses the defaults of
# 1.10.0. This method itself changed since: its inverse no longer depends on units.
retrained <- list(
  # NumPy, with a the slopes of each band on y: mean(y) + (x - mean(X)) a / (1.000001 a'a).
  # The values of test_r_trained_envelopes.py in the Python SDK.
  mir_pls = c(1.8468929327378063, 2.7639608425040114, -0.14170412935041))
# Fitting SPA and the generic selectors needs Core; replaying them does not.
needs_core <- function(name) grepl("spa|selector", name) && name != "random_subspace_pls"

test_that("the file holds every envelope schema that has fitted R steps", {
  schemas <- vapply(exchange$cases, function(case) case$python$envelope$schema, "")
  expect_setequal(schemas, sprintf("nirs4all.n4m.trained_pipeline.v%d", 1:7))
  expect_identical(schemas,
                   vapply(exchange$cases, function(case) case$r$envelope$schema, ""))
})

for (name in names(exchange$cases)) local({
  case <- exchange$cases[[name]]
  data <- datasets[[case$dataset]]
  test_that(paste("R replays and retrains the Python-trained pipeline:", name), {
    expected <- unlist(case$python$predictions)
    imported <- nirs4all_import_trained_pipeline(envelope_text(case$python$envelope))
    actual <- predict(imported, data$held)
    if (is.factor(actual)) {
      expect_identical(as.character(actual), expected)
      # A column per class, in the order of the factor levels.
      expect_lt(max(abs(nirs4all_predict_proba(imported, data$held)[, levels(data$y)] -
                          matrix_of(case$python$probabilities, levels(actual)))), 1e-10)
    } else expect_lt(max(abs(actual - expected)), 1e-10)
    if (!is.null(colnames(data$held))) {
      expect_error(predict(imported, data$held[, rev(seq_len(ncol(data$held)))]))
      expect_error(predict(imported, unname(data$held)))
    }
    if (needs_core(name)) skip_if_not(core_available)
    refitted <- predict(nirs4all_retrain(imported, data$train, data$y), data$held)
    if (is.factor(refitted)) expect_identical(as.character(refitted), expected)
    else {
      if (!is.null(retrained[[name]])) expected <- retrained[[name]]
      expect_lt(max(abs(refitted - expected)), 1e-10)
    }
  })
  test_that(paste("R still reads the envelope that R wrote:", name), {
    imported <- nirs4all_import_trained_pipeline(envelope_text(case$r$envelope))
    actual <- predict(imported, data$held)
    expected <- unlist(case$r$predictions)
    if (is.factor(actual)) expect_identical(as.character(actual), expected)
    else expect_lt(max(abs(actual - expected)), 1e-10)
  })
})

# The envelope of a case with another recipe; `rewritten`: the installed n4m wrote its model.
edited <- function(name, rewritten, change = identity) {
  envelope <- exchange$cases[[name]]$r$envelope
  manifest <- jsonlite::fromJSON(envelope$manifest_json, simplifyVector = FALSE)
  manifest$recipe$pipeline <- change(manifest$recipe$pipeline)
  envelope$manifest_json <- envelope_text(manifest)
  envelope$manifest_sha256 <- digest::digest(envelope$manifest_json, "sha256", serialize = FALSE)
  bytes <- jsonlite::base64_dec(envelope$model$payload)
  if (rewritten) bytes <- n4m::n4m_model_export(n4m::n4m_model_import(bytes))
  envelope$model$sha256 <- digest::digest(bytes, "sha256", serialize = FALSE)
  envelope$model$payload <- gsub("\n", "", jsonlite::base64_enc(bytes), fixed = TRUE)
  nirs4all_import_trained_pipeline(envelope_text(envelope))
}

test_that("the ABI of the model in the file selects the defaults of a retrain", {
  expect_retrained <- function(imported, name, steps, learner) {
    data <- datasets[[exchange$cases[[name]]$dataset]]
    values <- lapply(list(nirs4all_retrain(imported, data$train, data$y),
                          nirs4all_fit(nirs4all_pipeline(steps, learner), data$train, data$y)),
                     predict, data$held)
    expect_identical(values[[1L]], values[[2L]])
  }
  # Release 1.10.0 took 10 columns; Methods chooses their number since.
  name <- "random_subspace_pls"
  subspace <- function(...) nirs4all_n4m_method(name,
    params = list(n_estimators = 7L, seed = 13L, ...))
  unnamed <- function(steps) {
    steps[[1L]]$model$params$features_per_subspace <- NULL
    steps
  }
  expect_retrained(edited(name, FALSE, unnamed), name, list(),
                   subspace(features_per_subspace = 10L))
  expect_retrained(edited(name, TRUE, unnamed), name, list(), subspace())
  # The file of nirs4all_save() holds the same model and the recipe as written.
  old <- edited(name, FALSE, unnamed)
  old$learner <- subspace()
  old$state <- jsonlite::base64_dec(exchange$cases[[name]]$r$envelope$model$payload)
  file <- tempfile(fileext = ".rds")
  saveRDS(list(schema = 1L, fitted = old), file)
  expect_retrained(nirs4all_load(file), name, list(), subspace(features_per_subspace = 10L))
  # A value that the recipe names is kept.
  expect_retrained(edited(name, FALSE), name, list(), subspace(features_per_subspace = 5L))
  expect_retrained(edited("robust_pls", TRUE), "robust_pls", list(),
                   nirs4all_n4m_method("robust_pls"))
  # Release 1.10.0 took 1 for the VIP threshold of REP, which is 0.5 since.
  rep <- function(steps) {
    steps[[1L]]$params <- list(method = "selection.rep", method_params = list(n_components = 2L))
    steps
  }
  selector <- function(...) list(nirs4all_n4m_selector("selection.rep", 2L, list(...)))
  expect_retrained(edited("selector", FALSE, rep), "selector",
                   selector(vip_threshold = 1), nirs4all_pls(2L))
  expect_retrained(edited("selector", TRUE, rep), "selector",
                   selector(vip_threshold = 0.5), nirs4all_pls(2L))
})

test_that("a role envelope of 1.10 predicts as before and names its values", {
  published <- jsonlite::fromJSON(
    test_path("..", "fixtures", "portable_roles_v8_published_1_10.json"), simplifyVector = FALSE)
  held <- do.call(rbind, lapply(published$x_test, function(row) as.numeric(unlist(row))))
  refits <- jsonlite::fromJSON(
    test_path("..", "fixtures", "portable_roles_v8_published_1_10_refit.json"), simplifyVector = FALSE)
  train <- do.call(rbind, lapply(refits$x_train, function(row) as.numeric(unlist(row))))
  former <- list(robust_pls = list(huber_k = 1.345, max_irls_iter = 5,
                                   preset = "chemometrics_1_4_4", centring = "column_median"),
    sparse_pls_da = list(classifier = "indicator"),
    random_subspace_pls = list(n_estimators = 3, features_per_subspace = 10),
    aom_pls = list(max_components = 3, cv = 3), rep = list(vip_threshold = 1),
    lw_pls = list(n_neighbors = 12, lambda_in_similarity = 0),
    bipls = list(n_intervals = 4, n_components = 2))
  expect_setequal(names(published$cases), names(former))
  for (name in names(former)) {
    case <- published$cases[[name]]
    imported <- nirs4all_import_trained_pipeline(envelope_text(case$envelope))
    actual <- predict(imported, held)
    if (is.factor(actual)) expect_identical(as.character(actual), unlist(case$predictions))
    else expect_lt(max(abs(actual - unlist(case$predictions))), 1e-10)
    expect_equal(imported$recipe$pipeline[[1L]]$params[names(former[[name]])], former[[name]],
                 label = name)
    written <- nirs4all_export_trained_pipeline(imported, allow_training_rows = TRUE)
    expect_equal(nirs4all_import_trained_pipeline(written)$recipe, imported$recipe)

    # nirs4all_save() of 1.10 kept the text of the recipe.
    saved <- imported
    saved$recipe <- list(pipeline = case$envelope$recipe$pipeline)
    nirs4all_save(saved, file <- tempfile(fileext = ".rds"))
    expect_equal(nirs4all_load(file)$recipe, imported$recipe)

    # Refits by the published 1.10; the values of a classifier are its decision function.
    refit <- nirs4all_retrain(imported, train,
                              if (is.factor(actual)) unlist(refits$labels_train) else unlist(refits$y_train))
    actual <- if (is.factor(actual)) t(predict(refit$role_pipeline, held, type = "decision"))
              else predict(refit, held)
    expect_lt(max(abs(as.numeric(actual) - unlist(refits$predictions[[name]]))), 1e-9)

    # JavaScript of 1.11 wrote the states again and kept the text of the recipe.
    again <- jsonlite::fromJSON(written, simplifyVector = FALSE)
    again$recipe <- case$envelope$recipe
    expect_equal(nirs4all_import_trained_pipeline(envelope_text(again))$recipe, imported$recipe)
  }
  # A model of this release keeps the text of its recipe.
  imported$recipe <- list(pipeline = list("n4m:models.regularized.robust_pls"))
  fitted <- nirs4all_retrain(imported, train[, 1:imported$n_features], unlist(refits$y_train))
  written <- nirs4all_export_trained_pipeline(fitted)
  expect_equal(nirs4all_import_trained_pipeline(written)$recipe, fitted$recipe)
})

test_that("stored predictions of both writers equal base R formulas", {
  with_pls <- function(scale = TRUE, ...) function(data)
    ref_pls_predict(data$train, data$y, data$held, 2L, scale)
  prepared <- function(prepare, predict_with) function(data) {
    reference <- colMeans(data$train)
    data$held <- prepare(data$held, reference)
    data$train <- prepare(data$train, reference)
    predict_with(data)
  }
  msc <- function(X, reference) ref_scatter_correction(X, reference)
  fused <- function(data)
    ref_fused_pls_predict(data$train, data$y, data$held, 2L, 0.05, 0.05)
  ridge <- function(data) ref_ridge_predict(data$train, data$y, data$held, 1)
  weights <- rep(1 / sqrt(c(3, 4, 5)), c(3, 4, 5))
  references <- list(
    pls = with_pls(),
    pls_stateless = prepared(function(X, reference) ref_detrend(ref_snv(X), 1L),
                             with_pls()),
    pls_embedded = prepared(function(X, reference) ref_savgol(ref_snv(X), 5L, 2L),
                            with_pls()),
    pls_stateful = function(data) {
      first <- colMeans(data$train)
      train <- msc(data$train, first)
      second <- colMeans(train)
      ref_pls_predict(ref_scatter_correction(train, second, 2L), data$y,
        ref_scatter_correction(msc(data$held, first), second, 2L), 2L)
    },
    pls_branch = prepared(function(X, reference)
      cbind(msc(X, reference), ref_scatter_correction(X, reference, 2L)), with_pls()),
    ridge = ridge, cppls = with_pls(scale = FALSE),
    sparse_simpls = with_pls(scale = FALSE), fused_sparse_pls = fused,
    boosting_pls = function(data)
      ref_boosted_pls_predict(data$train, data$y, data$held, 2L, 7L, 0.3),
    mb_pls = prepared(function(X, reference) sweep(X, 2L, weights, "*"),
                      with_pls(scale = FALSE)),
    msc_fused_sparse_pls = prepared(msc, fused),
    branch_ridge = prepared(function(X, reference)
      cbind(ref_snv(X), msc(X, reference)), ridge))
  for (name in names(references)) {
    case <- exchange$cases[[name]]
    expected <- references[[name]](datasets[[case$dataset]])
    for (writer in c("python", "r"))
      expect_lt(max(abs(unlist(case[[writer]]$predictions) - expected)), 1e-10,
                label = paste(name, "written by", writer))
  }
})

test_that("R reads the bare native models that Python wrote", {
  for (name in c("pls", "ridge", "boosting_pls")) {
    case <- exchange$cases[[name]]
    data <- datasets[[case$dataset]]
    bytes <- jsonlite::base64_dec(case$python$envelope$model$payload)
    restored <- nirs4all_import_native_model(bytes,
      nirs4all_pipeline_from_portable(case$recipe), colnames(data$train))
    expect_lt(max(abs(predict(restored, data$held) -
                        unlist(case$python$predictions))), 1e-10)
  }
})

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
    else expect_lt(max(abs(refitted - expected)), 1e-8)
  })
  test_that(paste("R still reads the envelope that R wrote:", name), {
    imported <- nirs4all_import_trained_pipeline(envelope_text(case$r$envelope))
    actual <- predict(imported, data$held)
    expected <- unlist(case$r$predictions)
    if (is.factor(actual)) expect_identical(as.character(actual), expected)
    else expect_lt(max(abs(actual - expected)), 1e-10)
  })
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

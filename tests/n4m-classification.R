library(nirs4all)
source(if (file.exists("helpers/reference_models.R"))
  "helpers/reference_models.R" else "tests/helpers/reference_models.R", local = TRUE)

# Only the portable owner route needs Core; direct Methods checks stay active.
core_cli <- Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")
if (!nzchar(core_cli)) core_cli <- "nirs4all-core-archive"
if (!file.exists(core_cli)) core_cli <- unname(Sys.which(core_cli))
core_available <- nzchar(core_cli) && file.exists(core_cli) && !dir.exists(core_cli)
if (!core_available) {
  if (identical(Sys.getenv("NIRS4ALL_REQUIRE_CORE_PORTABLE"), "1"))
    stop("n4m-classification.R portable route requires nirs4all-core-archive")
  message("SKIP n4m-classification.R: Core-backed portable route requires ",
          "nirs4all-core-archive (NIRS4ALL_CORE_CLI or PATH); direct Methods checks still run")
}

rows <- as.vector(rbind(1:12, 51:62, 101:112))
X <- as.matrix(iris[rows, 1:4])
y <- iris$Species[rows]
validation <- as.vector(rbind(13:15, 63:65, 113:115))
new_X <- as.matrix(iris[validation, 1:4])
pipeline <- nirs4all_pipeline(list(nirs4all_snv()),
                             nirs4all_sparse_pls_da(2L, 0.05))
for (format in c("json", "yaml")) {
  recipe <- nirs4all_export_pipeline(pipeline, format)
  stopifnot(identical(nirs4all_parse_execution_plan(recipe)$learner,
                      pipeline$learner$spec))
  roundtrip <- nirs4all_pipeline_from_portable(recipe)
  stopifnot(identical(roundtrip$learner$spec, pipeline$learner$spec),
            identical(predict(nirs4all_fit(roundtrip, X, y), new_X),
                      predict(nirs4all_fit(pipeline, X, y), new_X)))
}
portable <- list(name = "native_sparse_pls_da", pipeline = list(
  list(class = "n4m.SNV"),
  list(model = list(class = "n4m.SparsePLSDA",
                    params = list(sparsity_lambda = 0.05)),
       `_range_` = list(1L, 2L, 1L), param = "n_components")))
if (core_available) for (source in list(portable,
                    as.character(jsonlite::toJSON(portable, auto_unbox = TRUE)),
                    yaml::as.yaml(portable))) {
  for (with_holdout in c(FALSE, TRUE)) {
    recipe <- nirs4all_load_pipeline(source)
    if (with_holdout)
      recipe$pipeline <- c(list(list(class = "n4m.KennardStone",
        params = list(test_size = 0.25))), recipe$pipeline)
    result <- nirs4all_run_portable_pipeline(recipe, list(X = X, y = y))
    stopifnot(length(result$variants) == 2L,
              identical(result$targets, as.character(y[result$split$testIndices + 1L])),
              identical(result$selected$accuracy,
                        max(vapply(result$variants, `[[`, numeric(1), "accuracy"))))
    for (index in seq_along(result$variants)) {
      candidate <- nirs4all_pipeline(list(nirs4all_snv()),
        nirs4all_sparse_pls_da(index, 0.05))
      train <- result$split$trainIndices + 1L
      held <- result$split$testIndices + 1L
      reference <- as.character(predict(nirs4all_fit(candidate,
        X[train, , drop = FALSE], y[train]), X[held, , drop = FALSE]))
      stopifnot(identical(result$variants[[index]]$predictions, reference),
                identical(result$variants[[index]]$accuracy,
                          mean(reference == as.character(y[held]))))
    }
  }
}
numeric_classes <- as.integer(y) - 1L
if (core_available) {
  numeric_result <- nirs4all_run_portable_pipeline(portable,
    list(X = X, y = numeric_classes))
  stopifnot(is.integer(numeric_result$targets),
            identical(numeric_result$targets, numeric_classes),
            all(vapply(numeric_result$variants, function(variant)
              is.integer(variant$predictions) &&
                all(variant$predictions %in% unique(numeric_classes)), logical(1))))
}
for (index in if (core_available) seq_along(numeric_result$variants) else
    seq_len(2L)) {
  manual <- nirs4all_fit(nirs4all_pipeline(list(nirs4all_snv()),
    nirs4all_sparse_pls_da(index, 0.05)), X,
    factor(numeric_classes, levels = 0:2))
  if (core_available)
    stopifnot(identical(numeric_result$variants[[index]]$predictions,
                      as.integer(predict(manual, X)) - 1L))
}
stopifnot(inherits(try(nirs4all_run_portable_pipeline(portable,
    list(X = X, y = y[-1L])), silent = TRUE), "try-error"))
formats_available <- requireNamespace("nirs4allformats", quietly = TRUE)
if (identical(Sys.getenv("NIRS4ALL_REQUIRE_FORMATS"), "1") &&
    !(formats_available && core_available))
  stop("strict Methods Formats classification requires nirs4allformats and Core")
if (formats_available) {
  source_path <- system.file("extdata", "formats_classification.csv",
                             package = "nirs4all", mustWork = TRUE)
  formats_data <- nirs4all_from_formats(source_path, target = "species")
  one_model <- list(pipeline = list(list(class = "n4m.SNV"),
    list(model = list(class = "n4m.SparsePLSDA",
                      params = list(n_components = 2L)))))
  if (core_available) {
    formats_result <- nirs4all_run_portable_pipeline(one_model, formats_data)
    stopifnot(identical(formats_result$targets, unname(formats_data$y)),
              length(formats_result$selected$predictions) == nrow(formats_data$X),
              is.finite(formats_result$selected$accuracy))
  }
}
fitted <- nirs4all_fit(pipeline, X, y)
predictions <- predict(fitted, new_X)
probabilities <- nirs4all_predict_proba(fitted, new_X)
native_scores <- n4m::n4m_predict(fitted$state$native_model,
  n4m::snv_transform(new_X))
manual_scores <- n4m::snv_transform(new_X)
manual_scores <- sweep(manual_scores, 2L, fitted$state$x_mean, "-") %*%
  fitted$state$coefficients
manual_scores <- sweep(manual_scores, 2L, fitted$state$y_mean, "+")
stopifnot(max(abs(native_scores - manual_scores)) < 1e-10)
stopifnot(is.factor(predictions), identical(levels(predictions), levels(y)),
          identical(dim(probabilities), c(nrow(new_X), nlevels(y))),
          identical(colnames(probabilities), levels(y)),
          max(abs(rowSums(probabilities) - 1)) < 1e-12,
          all(max.col(probabilities, ties.method = "first") == as.integer(predictions)))
bundle <- tempfile(fileext = ".rds")
nirs4all_save(fitted, bundle)
reloaded <- nirs4all_load(bundle)
stopifnot(identical(predict(reloaded, new_X), predictions),
          identical(nirs4all_predict_proba(reloaded, new_X), probabilities),
          identical(n4m::n4m_model_export(reloaded$state$native_model),
                    n4m::n4m_model_export(fitted$state$native_model)))
tampered <- readRDS(bundle)
tampered$fitted$state$classes <- rev(tampered$fitted$state$classes)
saveRDS(tampered, bundle)
stopifnot(inherits(try(nirs4all_load(bundle), silent = TRUE), "try-error"))
unlink(bundle)
stopifnot(inherits(try(nirs4all_sparse_pls_da(0L), silent = TRUE), "try-error"),
          inherits(try(nirs4all_sparse_pls_da(sparsity_lambda = -1),
                       silent = TRUE), "try-error"),
          inherits(try(nirs4all_fit(nirs4all_pipeline(
            learner = nirs4all_sparse_pls_da(5L)), X, y),
            silent = TRUE), "try-error"))

# SparsePLSDA classifies as spls::splsda: Fisher's linear discriminant (equal class
# covariances, priors of the training rows) on the sparse PLS scores. On these data
# the penalty of 0.05 removes no variable, so the scores are those of SIMPLS on
# scaled spectra and class indicators, from package pls. The discriminant is base R;
# MASS::lda gives the same probabilities within 4e-16.
if (requireNamespace("pls", quietly = TRUE)) {
  discriminant <- function(X, y, newdata) {
    spread <- apply(X, 2L, stats::sd)
    indicators <- vapply(levels(y), function(level) as.numeric(y == level),
                         numeric(length(y)))
    scaled <- function(values)
      sweep(sweep(values, 2L, colMeans(X)), 2L, spread, "/")
    fit <- pls::simpls.fit(scaled(X), sweep(indicators, 2L, colMeans(indicators)), 2L)
    scores <- scaled(X) %*% fit$projection
    centres <- rowsum(scores, y) / as.vector(table(y))
    within <- crossprod(scores - centres[y, ]) / (nrow(X) - nlevels(y))
    slopes <- solve(within, t(centres))
    sweep(scaled(newdata) %*% fit$projection %*% slopes, 2L,
          log(colMeans(indicators)) - colSums(t(centres) * slopes) / 2, "+")
  }
  plain <- nirs4all_fit(nirs4all_pipeline(
    learner = nirs4all_sparse_pls_da(2L, 0.05)), X, y)
  reference <- discriminant(X, y, new_X)
  stopifnot(max(abs(n4m::n4m_predict(plain$state$native_model, new_X) -
                      reference)) < 1e-10,
            identical(as.integer(predict(plain, new_X)), max.col(unname(reference))),
            max(abs(native_scores -
                      discriminant(ref_snv(X), y, ref_snv(new_X)))) < 1e-10)
  # The softmax of these scores is the class probability of the discriminant.
  exponentials <- exp(discriminant(ref_snv(X), y, ref_snv(new_X)))
  stopifnot(max(abs(unname(probabilities) -
                      unname(exponentials / rowSums(exponentials)))) < 1e-10)
  if (core_available)
    stopifnot(identical(numeric_result$variants[[2L]]$predictions,
      max.col(unname(discriminant(ref_snv(X), y, ref_snv(X)))) - 1L))
}

strict <- identical(Sys.getenv("NIRS4ALL_REQUIRE_DAG_PARITY"), "1")
cli <- Sys.getenv("NIRS4ALL_DAGML_CLI")
if (!nzchar(cli)) cli <- Sys.which("dag-ml-cli")
available <- nzchar(cli) && file.exists(cli) &&
  requireNamespace("dagml", quietly = TRUE)
if (!available && strict)
  stop("strict native sparse PLS-DA parity requires dagml and dag-ml-cli")
if (available) {
  outcome <- nirs4all_dag_cv_refit_predict(
    pipeline, X, y, folds = 4L, cli = cli, split_steps = TRUE)
  stopifnot(identical(as.integer(outcome$fit_cv_result_count), 8L),
            identical(as.integer(outcome$refit_result_count), 2L))
  dag_predictions <- nirs4all_dag_predict(outcome, new_X)
  stopifnot(identical(dag_predictions, predictions))
  expected_oof <- numeric(nrow(X))
  for (fold in 0:3) {
    held <- seq_len(nrow(X))[(seq_len(nrow(X)) - 1L) %% 4L == fold]
    train <- setdiff(seq_len(nrow(X)), held)
    train <- train[order(rownames(X)[train])]
    fold_fit <- nirs4all_fit(pipeline, X[train, , drop = FALSE], y[train])
    expected_oof[held] <- as.integer(predict(
      fold_fit, X[held, , drop = FALSE])) - 1L
  }
  for (average in outcome$oof_average_results) {
    block <- average$aggregated_predictions[[1L]]
    ids <- vapply(block$unit_ids, `[[`, "", "id")
    values <- vapply(block$values, function(value)
      as.numeric(value[[1L]]), numeric(1))
    stopifnot(length(values) == nrow(X),
              max(abs(values - expected_oof[match(ids, rownames(X))])) < 1e-10)
  }
}

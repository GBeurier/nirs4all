# The model of a run, in memory or in a file. Core predicts, trains again and explains.

#' The model of one row of the results
#' @param object The result of [nirs4all_run()], a session, an experiment, a workspace or the path or raw bytes of a `.n4a` file.
#' @param row A row of [nirs4all_results()], or a run id. By default the best model; a workspace needs it.
#' @return The run with this final model.
#' @export
nirs4all_model <- function(object, row = NULL) {
  if (is.character(row)) row <- list(run_id = row)
  row <- row[intersect(c("run_id", "variant_id", "model_id", "model_name", "fold_id"), names(row))]
  if (inherits(object, "nirs4all_workspace")) {
    path <- tempfile(fileext = ".n4a")
    on.exit(unlink(path))
    nirs4all_workspace(object, "export_model", run_id = row$run_id, row = row, destination = path, read_only = TRUE)
    return(nirs4all_load_model(path))
  }
  object <- .nirs4all_as_model(if (inherits(object, "nirs4all_experiment")) object$path else object)
  if (!inherits(object, c("nirs4all_run", "nirs4all_runs"))) stop("object must be the result of nirs4all_run()", call. = FALSE)
  .nirs4all_run_of(.nirs4all_call("model", record = .nirs4all_object(
    model = object$native_json, row = if (length(row)) .nirs4all_json(row))))
}

# What a user gives as a model: a run, one fit, a multimodal run, a session, several runs or a file.
.nirs4all_as_model <- function(model) {
  if (inherits(model, "nirs4all_session")) {
    if (is.null(model$model)) stop("this session has no model yet: call session$run(dataset)", call. = FALSE)
    model <- model$model
  }
  if (is.raw(model)) return(.nirs4all_with_archive(model, nirs4all_load_model))
  if (.nirs4all_is_path(model)) return(nirs4all_load_model(model))
  if (!inherits(model, c("nirs4all_run", "nirs4all_runs", "nirs4all_fitted", "nirs4all_multimodal")))
    stop("the model is the result of nirs4all_run(), a session, or the path of a .n4a file", call. = FALSE)
  model
}

.nirs4all_fitted_of <- function(path) structure(list(archive = readBin(path, "raw", file.size(path))), class = "nirs4all_fitted")

.nirs4all_with_archive <- function(model, call) {
  if (inherits(model, "nirs4all_fitted")) model <- model$archive
  if (!is.raw(model)) return(call(NULL))
  path <- tempfile(fileext = ".n4a")
  on.exit(unlink(path))
  writeBin(model, path)
  call(path)
}

#' Write a model to a file, and read it
#'
#' A model with R operators holds R objects. Reading them can run code: open only a file that you trust.
#' @param object What [nirs4all_run()], [nirs4all_retrain()] or [nirs4all_run_multimodal()] returned, or a session.
#' @param path A `.n4a` file, or a `.json` file for the record of a run. A multimodal model has a `.json` file.
#' @return `nirs4all_export()`: the path. `nirs4all_load_model()`: the model.
#' @export
nirs4all_export <- function(object, path) {
  model <- .nirs4all_as_model(object)
  if (inherits(model, "nirs4all_fitted")) {
    writeBin(model$archive, path)
    return(invisible(path))
  }
  written <- .nirs4all_call("export", list(destination = .nirs4all_full_path(path)), model$native_json)
  invisible(if (is.null(written$path)) path else written$path)
}

#' @rdname nirs4all_export
#' @export
nirs4all_load_model <- function(path) {
  path <- normalizePath(path, mustWork = TRUE)
  .nirs4all_model_answer(.nirs4all_call("load_model", list(archive = path)), path)
}

.nirs4all_model_answer <- function(answer, path) {
  if (!is.null(answer$kind) || !is.null(answer$path)) return(.nirs4all_fitted_of(path))
  if (!is.null(answer$target_models)) return(.nirs4all_multimodal_of(answer))
  .nirs4all_run_of(answer)
}

# The new rows of a request: a matrix with the names of its rows, or a dataset.
.nirs4all_new_rows <- function(data, sample_ids = NULL) {
  matrix <- is.matrix(data) || is.data.frame(data)
  if (is.list(data) && !is.data.frame(data) && !is.object(data) && all(names(data) %in% c("X", "sample_ids", "metadata")) &&
      (is.matrix(data$X) || is.data.frame(data$X))) matrix <- TRUE else if (matrix) data <- list(X = data)
  if (!matrix || !is.null(sample_ids) && !is.null(data$sample_ids))
    return(list(dataset = .nirs4all_dataset_text(data), sample_ids = .nirs4all_maybe(sample_ids, function(ids) .nirs4all_quote(as.list(ids)))))
  X <- .nirs4all_matrix(data$X)
  ids <- .nirs4all_prediction_ids(X, if (is.null(sample_ids)) data$sample_ids else sample_ids)
  # Core finds the bands of the training data by the names that a dataset has.
  if (!is.null(colnames(X))) return(list(dataset = .nirs4all_dataset_text(list(X = X, sample_ids = ids, metadata = data$metadata))))
  metadata <- .nirs4all_columns(data$metadata)
  list(x = .nirs4all_values(X), sample_ids = .nirs4all_maybe(ids, function(ids) .nirs4all_quote(as.list(ids))),
       metadata = if (length(metadata)) do.call(.nirs4all_object, lapply(metadata, .nirs4all_values)))
}

.nirs4all_ask <- function(what) list(methods_library = .nirs4all_library(), run_id = .nirs4all_run_id(what))

#' Predict new rows
#' @param model The result of [nirs4all_run()], a session, or the path of a `.n4a` file.
#' @param data The new rows: a matrix, `list(X = X, sample_ids = ids, metadata = columns)`, or a dataset as in
#'   [nirs4all_run()]. Several sources need a dataset, and give it no target. Columns with names are matched to those of
#'   the training data, in any order. A matrix without column names or a file without a header is read by position.
#'   Default names V1 through Vn match reordered column numbers in the training by number. After training
#'   without names, a complete set of column numbers in any order also matches by number.
#'   For a portable neural archive, use a list with `profile = "onnx-neural-regression@1"`,
#'   `X`, `feature_names` in physical order, `input_representation` and `sample_ids`.
#'   This requires the Core CLI built with `onnx-runtime` and an absolute `ORT_DYLIB_PATH`.
#' @param sample_ids The names of the rows of a matrix. By default those of the metadata column `sample_id`, or else
#'   `predict:1`, `predict:2`..., and `s0`, `s1`... for a matrix with names of columns.
#' @return A list with `sample_ids`, `target_names`, the numbers in `raw_values` and the predictions in `y_pred`,
#'   a vector or a matrix with one column for each target. For classes, `y_pred` gives the labels and
#'   `class_names` gives their order in `y_proba` when the model gives probabilities.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(300), 30)
#' y <- X[, 1] - X[, 2]
#' result <- nirs4all_run(list(list(model = nirs4all_operator("stats::lm"))), list(X = X, y = y))
#' model <- tempfile(fileext = ".n4a")
#' nirs4all_export(result, model)
#' nirs4all_predict(model, X)$y_pred
#' }
#' @export
nirs4all_predict <- function(model, data, sample_ids = NULL) {
  profile <- if (is.list(data)) data[["profile"]]
  if (is.character(profile) && length(profile) == 1L && isTRUE(startsWith(profile, "onnx-neural-regression@"))) {
    if (!identical(profile, "onnx-neural-regression@1")) stop("unsupported neural prediction profile", call. = FALSE)
    required <- c("profile", "X", "feature_names", "input_representation")
    if (!setequal(names(data), c(required, if (is.null(sample_ids)) "sample_ids")) || anyDuplicated(names(data)))
      stop("give X, feature_names, input_representation and sample_ids exactly once", call. = FALSE)
    X <- .nirs4all_matrix(data$X)
    if (!is.null(colnames(X)) && !identical(colnames(X), as.character(data$feature_names)))
      stop("feature_names must match the input columns in order", call. = FALSE)
    if (is.null(sample_ids)) sample_ids <- data$sample_ids
    result <- .nirs4all_call("onnx-neural-predict", record = list(
      archive = .nirs4all_full_path(model), values = unname(X), sample_ids = .nirs4all_names(sample_ids),
      feature_names = .nirs4all_names(data$feature_names), input_representation = data$input_representation))
    result$y_pred <- result$raw_values <- .nirs4all_bound(result$values)
    result$values <- NULL
    result$sample_ids <- unlist(result$sample_ids)
    result$target_names <- unlist(result$target_names)
    return(structure(result, class = "nirs4all_prediction"))
  }
  model <- .nirs4all_as_model(model)
  rows <- c(list(model = model$native_json), .nirs4all_new_rows(data, sample_ids))
  answer <- .nirs4all_warn(.nirs4all_with_archive(model, function(archive)
    .nirs4all_call("predict", c(.nirs4all_ask("predict"), archive = archive), do.call(.nirs4all_object, rows))))
  .nirs4all_prediction(answer)
}

.nirs4all_bound <- function(rows) {
  rows <- lapply(rows, function(row) unlist(lapply(row, function(cell) if (is.null(cell)) NA else cell)))
  if (length(rows) && all(lengths(rows) == 1L)) unlist(rows) else do.call(rbind, rows)
}

.nirs4all_prediction <- function(answer) {
  classes <- answer$class_names
  if (is.list(classes[[1L]])) classes <- lapply(classes, unlist) else classes <- unlist(classes)
  scores <- function(rows) do.call(rbind, lapply(rows, unlist))
  proba <- if (is.list(classes) && length(answer$y_proba)) lapply(answer$y_proba, scores) else scores(answer$y_proba)
  if (is.matrix(proba) && ncol(proba) == length(classes)) colnames(proba) <- classes
  structure(list(y_pred = .nirs4all_bound(answer$y_pred), raw_values = .nirs4all_bound(answer$raw_values),
                 sample_ids = as.character(unlist(answer$sample_ids)), target_names = as.character(unlist(answer$target_names)),
                 y_proba = proba, class_names = classes, row_identity = answer$row_identity),
            class = "nirs4all_prediction", native_json = attr(answer, "native_json"), unnamed_targets = answer$unnamed_targets)
}

#' @export
as.data.frame.nirs4all_prediction <- function(x, ...) {
  values <- as.data.frame(x$y_pred)
  names(values) <- if (length(x$target_names) == ncol(values)) x$target_names else paste0("y", seq_len(ncol(values)))
  values <- cbind(data.frame(sample_id = x$sample_ids), values)
  if (is.null(x$y_proba)) values else cbind(values, as.data.frame(x$y_proba))
}

#' @export
print.nirs4all_prediction <- function(x, ...) {
  print(as.data.frame(x))
  invisible(x)
}

#' New rows after the fitted steps of a model
#'
#' The rows are those that a prediction of the model makes: nothing is fitted.
#' @param model The result of [nirs4all_run()], a session, or the path of a `.n4a` file.
#' @param data The new rows, as in [nirs4all_predict()].
#' @param step The name of a step, as `"snv"`, or its `node`: `nirs4all_results(model, "steps")` lists them. By default the
#'   rows as the model reads them.
#' @inheritParams nirs4all_predict
#' @return A list with one table for each place that the rows come from: one for a plain recipe, one for each model of a
#'   stack, and one for each branch that has the step. `values` is a matrix with the names of the rows and those of the columns. `node`,
#'   `name` and `branch` say where the rows come from, and `sources` has the names and the positions of the columns of each source.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(300), 30)
#' recipe <- list(n4m::n4m_snv(), list(model = n4m::n4m_pls_regression(n_components = 2L)))
#' result <- nirs4all_run(recipe, list(X = X, y = X[, 1]))
#' nirs4all_transform(result, X[1:3, ], "snv")[[1]]$values
#' }
#' @export
nirs4all_transform <- function(model, data, step = NULL, sample_ids = NULL) {
  model <- .nirs4all_as_model(model)
  rows <- c(.nirs4all_new_rows(data, sample_ids), list(step = .nirs4all_maybe(step, .nirs4all_quote)))
  answer <- .nirs4all_warn(.nirs4all_with_archive(model, function(archive) .nirs4all_call(
    "transform", c(.nirs4all_ask("transform"), archive = archive), do.call(.nirs4all_object, c(list(model = model$native_json), rows)))))
  lapply(answer$tables, function(table) {
    names <- unlist(lapply(table$sources, function(source) {
      names <- if (length(source$feature_names)) source$feature_names else rep(list(NULL), source$columns)
      vapply(names, function(name) if (is.null(name)) "" else name, "")
    }))
    table$sample_ids <- as.character(unlist(table$sample_ids))
    table$values <- matrix(.nirs4all_result_numbers(unlist(table$values, recursive = FALSE)), length(table$sample_ids), byrow = TRUE,
                           dimnames = list(table$sample_ids, if (any(nzchar(names))) names))
    table$sources <- lapply(table$sources, function(source) {
      for (part in c("feature_names", "coordinates")) source[part] <- list(unlist(source[[part]]))
      source
    })
    table
  })
}

#' Train a model again on new data
#' @param source The result of [nirs4all_run()], a session, or the path of a `.n4a` file.
#' @param data The new data, with its target. Full training uses its folds, repetition and aggregate settings.
#' @param mode `"full"` trains the whole recipe with its folds. `"transfer"` keeps the fitted steps before the model and
#'   fits the last model once on all the rows, without scores.
#' @param new_model Another model for a transfer, as a step.
#' @param random_state The seed of a full training. By default the one of the recipe.
#' @return A result as the one of [nirs4all_run()], or after a transfer a model that predicts and that [nirs4all_export()] writes.
#' @export
nirs4all_retrain <- function(source, data, mode = "full", new_model = NULL, random_state = NULL) {
  model <- .nirs4all_as_model(source)
  seed <- .nirs4all_maybe(random_state, .nirs4all_json)
  data <- .nirs4all_dataset_members(data)
  record <- do.call(.nirs4all_object, c(data, list(mode = .nirs4all_quote(mode), model = model$native_json,
    new_model = if (!is.null(new_model)) .nirs4all_json(.nirs4all_write(new_model, "model")),
    random_state = seed)))
  destination <- tempfile(fileext = ".n4a")
  on.exit(unlink(destination))
  answer <- .nirs4all_with_archive(model, function(archive) .nirs4all_call("retrain",
    c(.nirs4all_ask("retrain"), destination = destination, archive = archive), record))
  made <- .nirs4all_model_answer(answer, destination)
  if (inherits(source, "nirs4all_session")) source$model <- made
  made
}

#' How much each column moves the predictions
#'
#' Row explanations follow the whole recipe back to the columns of the data you give. Nothing is
#' fitted, and no target is read.
#' @param model The result of [nirs4all_run()], a session, or the path of a `.n4a` file.
#' @param data The rows to explain, as in [nirs4all_predict()].
#' @param method `"auto"`, `"linear"` (affine steps), `"permutation"`, `"kernel"`, `"exact"`, `"lime"` or `"occlusion"`. For one native regressor use `"vip"` (all targets), `"selectivity_ratio"` or `"coefficients"`.
#' @param n_background Number of background rows.
#' @param background_indices,sample_indices Background and explained rows, from zero.
#' @param output Target or class name or index, from zero.
#' @param feature_names Column names.
#' @param group_width,group_ranges Width or ranges of column groups, from zero with the end excluded.
#' @param baseline One of `"background"`, `"mean"` or `"interpolate"`.
#' @param n_permutations,n_coalitions Numbers of permutations and coalitions to draw.
#' @param lime_kernel_width,lime_ridge Width and penalty of the local regression.
#' @param random_state Seed of the draws.
#' @param engine The explainer library, by default `"n4m"`.
#' @param include_rows Keep the input rows.
#' @param sample_ids Names of the rows of a matrix.
#' @param visualizations Names of the charts to return in `visualizations`: `spectral`, `beeswarm` or `waterfall`.
#' @param bin_size,bin_stride,bin_aggregation,max_display One value or a named list by chart.
#'   A waterfall uses disjoint sums and ignores a shared stride or aggregation.
#' @return Row explanations have `attributions` and `expected_value`. A fitted profile gives `values` and supports only the spectral chart. Affine slopes use measured bands. Other profiles use model inputs. Groups give mean absolute values. Infinite ratios are described in `settings`.
#' @export
nirs4all_explain <- function(model, data, method = "auto", n_background = 100, background_indices = NULL, sample_indices = NULL,
                             output = NULL, feature_names = NULL, group_width = NULL, group_ranges = NULL, baseline = "background",
                             n_permutations = NULL, n_coalitions = NULL, lime_kernel_width = NULL, lime_ridge = NULL,
                             random_state = NULL, engine = "n4m", include_rows = FALSE, sample_ids = NULL,
                             visualizations = NULL, bin_size = NULL, bin_stride = NULL, bin_aggregation = NULL, max_display = NULL) {
  model <- .nirs4all_as_model(model)
  if (!inherits(model, c("nirs4all_run", "nirs4all_runs"))) stop("only the model of a run has an explanation", call. = FALSE)
  keys <- setdiff(names(formals()), c("model", "data", "sample_ids"))
  options <- Filter(Negate(is.null), mget(keys, inherits = FALSE))
  for (name in intersect(c("sample_indices", "background_indices", "feature_names", "group_ranges", "visualizations"), names(options)))
    options[[name]] <- as.list(options[[name]])
  .nirs4all_warn(.nirs4all_call("explain", .nirs4all_ask("explain"), do.call(.nirs4all_object, c(
    list(model = model$native_json), .nirs4all_new_rows(data, sample_ids), list(options = if (length(options)) .nirs4all_json(options) else "{}")))))
}

#' Compare new data with the training of a model
#' @param object The result of [nirs4all_run()], or the path of its `.n4a` file. For `nirs4all_training_columns()`, also a dataset.
#' @param data The new dataset.
#' @return `nirs4all_trained_on()`: whether the run trained on this dataset. `nirs4all_training_columns()`: for each source, the
#'   columns of the new data that hold the bands of the training.
#' @export
nirs4all_trained_on <- function(object, data)
  .nirs4all_call("trained_on", record = .nirs4all_object(
    model = .nirs4all_as_model(object)$native_json, dataset = .nirs4all_dataset_text(data)))$trained_on

#' @rdname nirs4all_trained_on
#' @export
nirs4all_training_columns <- function(object, data) {
  trained <- if (.nirs4all_is_path(object) && is.null(.nirs4all_record_text(object))) list(trained = .nirs4all_quote(.nirs4all_full_path(object))) else
    if (inherits(object, c("nirs4all_run", "nirs4all_runs", "nirs4all_session"))) list(model = .nirs4all_as_model(object)$native_json) else
      list(trained = .nirs4all_dataset_text(object))
  answer <- .nirs4all_warn(.nirs4all_call("training_columns", record = do.call(.nirs4all_object, c(
    list(given = .nirs4all_dataset_text(data)), trained))))
  lapply(answer$columns, function(columns) as.integer(unlist(columns)) + 1L)
}

#' The classes of new measured values
#'
#' For a score of predictions whose model cuts its target into classes. The points of the cut are those of the training.
#' @param prediction The result of [nirs4all_predict()].
#' @param values The measured values of the predicted rows, in their order: a vector, or a matrix with one column for each target.
#' @param validity_mask `FALSE` for the values to leave out, as a missing one is.
#' @return A list with `values`, the class numbers with `NA` for a value left out, `validity_mask` and `task_type`. `NULL` when no step
#'   cuts the target.
#' @export
nirs4all_scoring_targets <- function(prediction, values, validity_mask = NULL) {
  rows <- function(table) .nirs4all_json(unname(as.matrix(table)))
  labels <- .nirs4all_column_names(values)
  mask <- .nirs4all_column_names(validity_mask)
  scoring <- .nirs4all_warn(.nirs4all_call("scoring_targets", record = .nirs4all_object(
    prediction = attr(prediction, "native_json"), values = rows(values), target_names = labels$names, counted_targets = labels$counted,
    validity_mask = .nirs4all_maybe(validity_mask, rows), mask_names = mask$names, counted_mask = mask$counted)))$scoring
  if (is.null(scoring)) return(NULL)
  scoring[c("values", "validity_mask")] <- lapply(scoring[c("values", "validity_mask")], .nirs4all_bound)
  scoring
}

#' What a .n4a file holds
#' @param path The file.
#' @return Its format, its members and the parts of its model. No model is loaded.
#' @export
nirs4all_inspect_n4a <- function(path) .nirs4all_call("inspect_n4a", list(archive = normalizePath(path, mustWork = TRUE)))

# Several sources in one model ------------------------------------------------------------------

.nirs4all_multimodal_of <- function(answer) structure(list(
  native_json = attr(answer, "native_json"), config = answer$config,
  outcomes = lapply(answer$target_models, function(entry) entry$model$training_outcome)), class = "nirs4all_multimodal")

#' Train on several sources with a policy for each of them
#'
#' [nirs4all_run()] also reads several sources. This function is for sources that some samples do not have: each policy says how a
#' source is aligned and what replaces a missing one.
#' @param data A dataset with several sources, as in [nirs4all_run()].
#' @param pipeline The recipe: a list with `steps` and `candidates`, or its JSON text.
#' @param source_policies For each source, `list(source_id =, encoder =, missing_policy =)`. The encoder is `"identity"`, or
#'   `"ragged_summary"` for series of different lengths. The policy is `"reject"` or `"zero_with_indicator"`.
#' @return A model for [nirs4all_predict()], [nirs4all_retrain()] and [nirs4all_export()].
#' @export
nirs4all_run_multimodal <- function(data, pipeline, source_policies)
  .nirs4all_multimodal_of(.nirs4all_call("run_multimodal", .nirs4all_ask("multimodal"), .nirs4all_object(
    dataset = .nirs4all_dataset_text(data), pipeline = .nirs4all_recipe(pipeline),
    source_policies = .nirs4all_json(unname(source_policies)))))

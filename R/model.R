# The model of a run, in memory or in a file. Core predicts, trains again and explains.

#' The model of one row of the results
#' @param object The result of [nirs4all_run()] or a session, or a workspace.
#' @param row A row of [nirs4all_results()], or a run id. By default the best model; a workspace needs it.
#' @return The run with this final model.
#' @export
nirs4all_model <- function(object, row = NULL) {
  if (is.character(row)) row <- list(run_id = row)
  if (inherits(object, "nirs4all_workspace")) {
    path <- tempfile(fileext = ".n4a")
    on.exit(unlink(path))
    nirs4all_workspace(object, "export_model", run_id = row$run_id, destination = path, read_only = TRUE)
    return(nirs4all_load_model(path))
  }
  if (inherits(object, "nirs4all_session")) object <- object$model
  if (!inherits(object, c("nirs4all_run", "nirs4all_runs"))) stop("object must be the result of nirs4all_run()", call. = FALSE)
  row <- row[intersect(c("run_id", "variant_id", "model_id", "model_name", "fold_id"), names(row))]
  .nirs4all_run_of(.nirs4all_call("pipeline-model", record = .nirs4all_object(
    model = object$native_json, row = if (length(row)) .nirs4all_json(row))))
}

# What a user gives as a model: a run, one fit, a multimodal run, a session, several runs or a file.
.nirs4all_as_model <- function(model) {
  if (inherits(model, "nirs4all_session")) {
    if (is.null(model$model)) stop("this session has no model yet: call session$run(dataset)", call. = FALSE)
    model <- model$model
  }
  if (inherits(model, "nirs4all_runs")) return(nirs4all_model(model))
  if (.nirs4all_is_path(model)) return(nirs4all_load_model(model))
  if (!inherits(model, c("nirs4all_run", "nirs4all_fitted", "nirs4all_multimodal")))
    stop("the model is the result of nirs4all_run(), a session, or the path of a .n4a file", call. = FALSE)
  model
}

.nirs4all_fitted_of <- function(path) structure(list(archive = readBin(path, "raw", file.size(path))), class = "nirs4all_fitted")

.nirs4all_with_archive <- function(model, call) {
  if (!inherits(model, "nirs4all_fitted")) return(call(NULL))
  path <- tempfile(fileext = ".n4a")
  on.exit(unlink(path))
  writeBin(model$archive, path)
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
  command <- if (inherits(model, "nirs4all_multimodal")) "native-multimodal-export" else "pipeline-export"
  written <- .nirs4all_call(command, list(destination = .nirs4all_full_path(path)), model$native_json)
  invisible(if (is.null(written$path)) path else written$path)
}

#' @rdname nirs4all_export
#' @export
nirs4all_load_model <- function(path) {
  path <- normalizePath(path, mustWork = TRUE)
  if (grepl("\\.json$", path, ignore.case = TRUE)) {
    text <- .nirs4all_read_text(path)
    if (!is.null(.nirs4all_decode(text)$target_models))
      return(.nirs4all_multimodal_of(.nirs4all_call("native-multimodal-load", record = text)))
    return(.nirs4all_run_of(.nirs4all_call("pipeline-load", record = text)))
  }
  kind <- .nirs4all_call("model-file", list(archive = path))$kind
  if (identical(kind, "run")) return(.nirs4all_run_of(.nirs4all_call("pipeline-load", list(archive = path))))
  if (identical(kind, "fit")) return(.nirs4all_fitted_of(path))
  stop("`", path, "` holds no model of a run: nirs4all_inspect_n4a() lists what a .n4a file has", call. = FALSE)
}

# The new rows of a request: a matrix with the names of its rows, or a dataset.
.nirs4all_new_rows <- function(data) {
  matrix <- is.matrix(data) || is.data.frame(data)
  if (is.list(data) && !is.data.frame(data) && !is.object(data) && all(names(data) %in% c("X", "sample_ids", "metadata")) &&
      (is.matrix(data$X) || is.data.frame(data$X))) matrix <- TRUE else if (matrix) data <- list(X = data)
  if (!matrix) return(list(dataset = .nirs4all_dataset_text(data)))
  X <- .nirs4all_matrix(data$X)
  ids <- .nirs4all_prediction_ids(X, data$sample_ids)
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
#'   the training data, in any order. Without names they are read by position.
#' @param sample_ids The names of the rows of a matrix. By default those of the metadata column `sample_id`, or else
#'   `predict:1`, `predict:2`..., and `s0`, `s1`... for a matrix with names of columns.
#' @return A list: `y_pred`, a vector, or a matrix with one column for each target; `sample_ids`; `target_names`; and
#'   for classes that have them the probabilities `y_proba`, with one column for each of `class_names`.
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
  model <- .nirs4all_as_model(model)
  if (!is.null(sample_ids)) {
    if (!is.matrix(data) && !is.data.frame(data)) stop("`sample_ids` names the rows of a matrix: this dataset has its own", call. = FALSE)
    data <- list(X = data, sample_ids = sample_ids)
  }
  if (inherits(model, "nirs4all_multimodal")) return(.nirs4all_multimodal_predict(model, data))
  rows <- .nirs4all_new_rows(data)
  answer <- .nirs4all_warn(.nirs4all_with_archive(model, function(archive) if (is.null(archive))
    .nirs4all_call("pipeline-predict", .nirs4all_ask("predict"), do.call(.nirs4all_object, c(list(model = model$native_json), rows))) else
    .nirs4all_call("model-predict", c(.nirs4all_ask("predict"), archive = archive), do.call(.nirs4all_object, rows))))
  .nirs4all_prediction(answer)
}

.nirs4all_bound <- function(rows) {
  rows <- lapply(rows, function(row) unlist(lapply(row, function(cell) if (is.null(cell)) NA else cell)))
  if (length(rows) && all(lengths(rows) == 1L)) unlist(rows) else do.call(rbind, rows)
}

.nirs4all_prediction <- function(answer) {
  block <- answer$outputs[[1L]]$predictions[[1L]]
  scores <- if (length(answer$classification_probabilities)) answer$classification_probabilities[[1L]]
  classes <- if (!is.null(scores)) unlist(answer$class_labels)
  proba <- if (!is.null(scores)) do.call(rbind, lapply(scores$values, unlist))
  if (!is.null(proba) && ncol(proba) == length(classes)) colnames(proba) <- classes
  structure(list(y_pred = .nirs4all_bound(if (length(answer$labels)) answer$labels else block$values),
                 sample_ids = as.character(unlist(block$sample_ids)), target_names = as.character(unlist(block$target_names)),
                 y_proba = proba, class_names = classes, row_identity = answer$row_identity),
            class = "nirs4all_prediction", native_json = attr(answer, "native_json"))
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
nirs4all_transform <- function(model, data, step = NULL) {
  model <- .nirs4all_as_model(model)
  if (inherits(model, "nirs4all_multimodal")) stop("a multimodal model has no steps to show", call. = FALSE)
  rows <- c(.nirs4all_new_rows(data), list(step = .nirs4all_maybe(step, .nirs4all_quote)))
  answer <- .nirs4all_warn(.nirs4all_with_archive(model, function(archive) .nirs4all_call(
    "pipeline-transform", c(.nirs4all_ask("transform"), archive = archive), do.call(.nirs4all_object, c(list(model = model$native_json), rows)))))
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
#' @param data The new data, with its target.
#' @param mode `"full"` trains the whole recipe with its folds. `"transfer"` keeps the fitted steps before the model and
#'   fits the last model once on all the rows, without scores.
#' @param new_model Another model for a transfer, as a step.
#' @param random_state The seed of a full training. By default the one of the recipe.
#' @return A result as the one of [nirs4all_run()], or after a transfer a model that predicts and that [nirs4all_export()] writes.
#' @export
nirs4all_retrain <- function(source, data, mode = c("full", "transfer"), new_model = NULL, random_state = NULL) {
  mode <- match.arg(mode)
  model <- .nirs4all_as_model(source)
  seed <- .nirs4all_maybe(random_state, .nirs4all_json)
  if (inherits(model, "nirs4all_multimodal")) {
    if (mode == "transfer") stop("a multimodal model has no transfer", call. = FALSE)
    if (!is.null(seed)) stop("a multimodal model takes no random_state", call. = FALSE)
    made <- .nirs4all_multimodal_retrain(model, data)
  } else if (mode == "full" && is.null(new_model) && inherits(model, "nirs4all_run")) {
    data <- .nirs4all_dataset_members(data)
    made <- .nirs4all_run_of(.nirs4all_call("pipeline-retrain", .nirs4all_ask("retrain"), .nirs4all_object(
      model = model$native_json, dataset = data$dataset, operands = data$operands, random_state = seed)))
  } else {
    destination <- tempfile(fileext = ".n4a")
    on.exit(unlink(destination))
    record <- .nirs4all_object(mode = .nirs4all_quote(mode), dataset = .nirs4all_dataset_text(data), model = model$native_json,
      new_model = if (!is.null(new_model)) .nirs4all_json(.nirs4all_write(new_model, "model")),
      random_state = seed)
    .nirs4all_with_archive(model, function(archive) .nirs4all_call("model-retrain",
      c(.nirs4all_ask("retrain"), destination = destination, archive = archive), record))
    made <- .nirs4all_fitted_of(destination)
  }
  if (inherits(source, "nirs4all_session")) source$model <- made
  made
}

#' How much each column moves the predictions
#'
#' The columns are those of the data that you give: the explanation goes through every step of the recipe. Nothing is
#' fitted, and no target is read.
#' @param model The result of [nirs4all_run()], a session, or the path of a `.n4a` file.
#' @param data The rows to explain, as in [nirs4all_predict()].
#' @param method `"auto"`, `"linear"` (exact, when every step is affine) or `"permutation"` (sampled, for any model).
#' @param ... The other options of Core, as `n_samples` (rows of the background), `background_indices` and `sample_indices` (from 0),
#'   `feature_names` and `group_ranges`.
#' @return `attributions`, with one row for each explained sample, `base_values`, and the method and the rows that Core used.
#' @export
nirs4all_explain <- function(model, data, method = NULL, ...) {
  model <- .nirs4all_as_model(model)
  if (!inherits(model, "nirs4all_run")) stop("only the model of a run has an explanation", call. = FALSE)
  options <- list(...)
  options$method <- method
  for (name in intersect(c("sample_indices", "background_indices", "feature_names", "group_ranges"), names(options)))
    options[[name]] <- as.list(options[[name]])
  .nirs4all_warn(.nirs4all_call("pipeline-explain", .nirs4all_ask("explain"), do.call(.nirs4all_object, c(
    list(model = model$native_json), .nirs4all_new_rows(data), list(options = if (length(options)) .nirs4all_json(options) else "{}")))))
}

#' Compare new data with the training of a model
#' @param object The result of [nirs4all_run()], or the path of its `.n4a` file. For `nirs4all_training_columns()`, also a dataset.
#' @param data The new dataset.
#' @return `nirs4all_trained_on()`: whether the run trained on this dataset. `nirs4all_training_columns()`: for each source, the
#'   columns of the new data that hold the bands of the training.
#' @export
nirs4all_trained_on <- function(object, data)
  .nirs4all_call("pipeline-trained-on", record = .nirs4all_object(
    model = .nirs4all_as_model(object)$native_json, dataset = .nirs4all_dataset_text(data)))$trained_on

#' @rdname nirs4all_trained_on
#' @export
nirs4all_training_columns <- function(object, data) {
  trained <- if (inherits(object, c("nirs4all_run", "nirs4all_runs", "nirs4all_session")) || .nirs4all_is_path(object) && endsWith(object, ".n4a"))
    list(model = .nirs4all_as_model(object)$native_json) else list(trained = .nirs4all_dataset_text(object))
  answer <- .nirs4all_warn(.nirs4all_call("training-columns", record = do.call(.nirs4all_object, c(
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
  scoring <- .nirs4all_call("scoring-targets", record = .nirs4all_object(
    prediction = attr(prediction, "native_json"), values = rows(values), validity_mask = .nirs4all_maybe(validity_mask, rows)))$scoring
  if (is.null(scoring)) return(NULL)
  scoring[c("values", "validity_mask")] <- lapply(scoring[c("values", "validity_mask")], .nirs4all_bound)
  scoring
}

#' What a .n4a file holds
#' @param path The file.
#' @return Its format, its members and the parts of its model. No model is loaded.
#' @export
nirs4all_inspect_n4a <- function(path) .nirs4all_call("n4a-inspect", list(archive = normalizePath(path, mustWork = TRUE)))

# Several sources in one model ------------------------------------------------------------------

.nirs4all_multimodal_of <- function(answer) structure(list(
  native_json = attr(answer, "native_json"), config = answer$config,
  outcomes = lapply(answer$target_models, function(entry) entry$model$training_outcome)), class = "nirs4all_multimodal")

#' Train on several sources with a policy for each of them
#'
#' [nirs4all_run()] also reads several sources. This function is for sources that some samples do not have: each policy says how a
#' source is aligned and what replaces a missing one.
#' @param dataset A dataset with several sources, as in [nirs4all_run()].
#' @param pipeline The recipe: a list with `steps` and `candidates`, or its JSON text.
#' @param source_policies For each source, `list(source_id =, encoder =, missing_policy =)`. The encoder is `"identity"`, or
#'   `"ragged_summary"` for series of different lengths. The policy is `"reject"` or `"zero_with_indicator"`.
#' @return A model for [nirs4all_predict()], [nirs4all_retrain()] and [nirs4all_export()].
#' @export
nirs4all_run_multimodal <- function(dataset, pipeline, source_policies)
  .nirs4all_multimodal_of(.nirs4all_call("native-multimodal-run", .nirs4all_ask("multimodal"), .nirs4all_object(
    dataset = .nirs4all_dataset_text(dataset), pipeline = .nirs4all_recipe(pipeline),
    source_policies = .nirs4all_json(unname(source_policies)))))

.nirs4all_multimodal_predict <- function(model, data) {
  answer <- .nirs4all_call("native-multimodal-predict", .nirs4all_ask("predict"), .nirs4all_object(
    model = model$native_json, dataset = .nirs4all_dataset_text(data)))
  # One model for each target.
  parts <- lapply(answer$target_results, function(result) .nirs4all_prediction(result$replay))
  found <- parts[[1L]]
  if (length(parts) > 1L) found$y_pred <- do.call(cbind, lapply(parts, `[[`, "y_pred"))
  found$target_names <- vapply(answer$target_results, `[[`, "", "target_name")
  structure(found, native_json = attr(answer, "native_json"))
}

.nirs4all_multimodal_retrain <- function(model, data)
  .nirs4all_multimodal_of(.nirs4all_call("native-multimodal-retrain", .nirs4all_ask("retrain"), .nirs4all_object(
    model = model$native_json, dataset = .nirs4all_dataset_text(data))))

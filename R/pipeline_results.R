# The results of `nirs4all_run_pipeline()` and the models of its runs. Core reads the exact
# text of a run: R gives the rows their shape, and nothing else.

.nirs4all_run_id <- function(what) paste0("run:r:", what, ":", basename(tempfile()))

#' Run each recipe on each dataset, and rank them together
nirs4all_run_pipelines <- function(datasets, pipelines, source_id = NULL,
    methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
    run_id = .nirs4all_run_id("pipelines"),
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"),
    n_jobs = NULL, checkpoint = NULL, workspace = NULL, results_path = NULL) {
  known <- c("dataset", "folds", "operands", "aggregate", "refit_scope")
  items <- vapply(datasets, function(item) {
    if (!is.list(item) || is.null(item$dataset) || !all(names(item) %in% known))
      stop("each item of datasets is a list with `dataset`, and optional `folds`, `operands`, `aggregate` and `refit_scope`",
           call. = FALSE)
    more <- lapply(item[intersect(names(item), c("operands", "aggregate", "refit_scope"))], .nirs4all_json)
    paste0('{"dataset":', .nirs4all_json(.nirs4all_pipeline_dataset(item$dataset)),
           do.call(.nirs4all_members, c(list(folds = .nirs4all_folds_json(item$folds)), more)), "}")
  }, character(1))
  request <- paste0('{"datasets":[', paste(items, collapse = ","), '],"pipelines":[',
    paste(vapply(pipelines, .nirs4all_pipeline_recipe_json, character(1)), collapse = ","), "]",
    .nirs4all_run_options(n_jobs, checkpoint, workspace, results_path), "}")
  options <- list(methods_library = methods_library, run_id = run_id)
  options$source_id <- source_id
  result <- .nirs4all_workflow_native_call("pipeline-run", options, .nirs4all_pipeline_record(request), cli)
  structure(list(native_json = attr(result, "native_json"),
                 run_ids = vapply(result$runs, function(run) run$results$manifest$run_id, character(1)),
                 failed = result$failed, warnings = as.character(unlist(result$warnings)),
                 cli = cli, methods_library = methods_library), class = "nirs4all_pipeline_runs")
}

.nirs4all_has_results <- function(object) {
  if (!inherits(object, c("nirs4all_native_pipeline", "nirs4all_pipeline_runs")))
    stop("object must come from nirs4all_run_pipeline() or nirs4all_run_pipelines()", call. = FALSE)
}

# The arrays of a row, by samples and targets or classes. A row without a target has NA.
.nirs4all_result_row <- function(row) {
  if (!is.list(row)) return(row)
  numbers <- function(values) vapply(values, function(value) if (is.null(value)) NA_real_ else as.numeric(value), 0)
  for (name in intersect(c("y_true", "y_pred", "y_proba"), names(row))) {
    values <- numbers(row[[name]])
    if (name == "y_true" && !is.null(row$y_true_mask)) values[!unlist(row$y_true_mask)] <- NA_real_
    shape <- unlist(row[[paste0(name, "_shape")]])
    if (length(shape) == 2L && (shape[[2L]] > 1L || name == "y_proba"))
      values <- matrix(values, shape[[1L]], shape[[2L]], byrow = TRUE)
    row[[name]] <- values
  }
  row
}

#' Read the scored rows of one or several runs
nirs4all_pipeline_results <- function(object,
    name = c("top", "best", "query", "report", "models", "notes", "validate", "classes"), ...) {
  .nirs4all_has_results(object)
  request <- c(list(name = match.arg(name)), list(...))
  if (!is.null(request$group_by)) request$group_by <- as.list(request$group_by)
  request <- request[!vapply(request, is.null, logical(1))]
  if (request$name %in% c("top", "query") && is.null(request$arrays)) request$arrays <- TRUE
  rows <- .nirs4all_workflow_native_call("results-read", list(), .nirs4all_pipeline_record(
    paste0('{"model":', object$native_json, ',"request":', .nirs4all_json(request), "}")), object$cli)$rows
  switch(request$name,
    best = lapply(rows[[1L]], .nirs4all_result_row),
    notes = list(warnings = as.character(unlist(rows[[1L]]$warnings)),
                 notices = as.character(unlist(rows[[1L]]$notices)), failed = rows[[1L]]$failed),
    validate = rows[[1L]],
    classes = unlist(rows[[1L]]$classes),
    models = lapply(rows, function(entry) {
      for (part in c("cv_entry", "final_entry")) entry[part] <- list(.nirs4all_result_row(entry[[part]]))
      entry
    }),
    lapply(rows, .nirs4all_result_row))
}

#' The final model of the pipeline that a row of the results names
nirs4all_pipeline_model <- function(object, row = NULL) {
  .nirs4all_has_results(object)
  row <- if (is.character(row)) list(run_id = row) else row[intersect(c("run_id", "variant_id", "model_id", "model_name"), names(row))]
  result <- .nirs4all_workflow_native_call("pipeline-model", list(), .nirs4all_pipeline_record(
    paste0('{"model":', object$native_json, .nirs4all_members(row = if (length(row)) .nirs4all_json(row)), "}")), object$cli)
  .nirs4all_native_pipeline(result, object$cli, object$methods_library)
}

#' Save the results and the model of a run as an experiment
nirs4all_pipeline_save <- function(object, directory) {
  stopifnot(inherits(object, "nirs4all_native_pipeline"))
  .nirs4all_workflow_native_call("pipeline-save", list(destination = normalizePath(directory, mustWork = FALSE)),
    .nirs4all_pipeline_record(object$native_json), object$cli)
}

#' Explain how much each group of columns moves the prediction of each row
nirs4all_pipeline_explain <- function(object, X = NULL, sample_ids = NULL, options = list(),
    methods_library = NULL, cli = NULL, metadata = NULL, dataset = NULL) {
  model <- .nirs4all_model_source(object, methods_library, cli)
  for (name in intersect(c("sample_indices", "background_indices", "feature_names", "group_ranges"), names(options)))
    options[[name]] <- as.list(options[[name]])
  if (!length(options)) options <- .nirs4all_role_empty()
  .nirs4all_warn(.nirs4all_workflow_native_call("pipeline-explain",
    c(model$flags, list(run_id = .nirs4all_run_id("explain"))), .nirs4all_pipeline_record(paste0(
      "{", model$member, .nirs4all_new_rows(X, sample_ids, metadata, dataset),
      ',"options":', .nirs4all_json(options), "}")), model$cli))
}

# A run, or the path of the `.n4a` file of one, for a command that reads both.
.nirs4all_model_source <- function(object, methods_library, cli) {
  if (inherits(object, "nirs4all_pipeline_runs")) object <- nirs4all_pipeline_model(object)
  stored <- is.character(object)
  if (!stored && !inherits(object, "nirs4all_native_pipeline"))
    stop("the model is the result of nirs4all_run_pipeline(), or the path of its .n4a file", call. = FALSE)
  if (is.null(methods_library))
    methods_library <- .nirs4all_pipeline_runtime(if (stored) list() else object)
  if (is.null(cli)) cli <- if (stored) Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive") else object$cli
  list(member = if (stored) "" else paste0('"model":', object$native_json, ","), cli = cli,
       flags = list(archive = if (stored) normalizePath(object, mustWork = TRUE), methods_library = methods_library))
}

.nirs4all_fitted_model <- function(path, cli, methods_library)
  structure(list(archive = readBin(path, "raw", file.size(path)), cli = cli, methods_library = methods_library),
            class = "nirs4all_fitted_model")

.nirs4all_with_archive <- function(object, call) {
  path <- tempfile(fileext = ".n4a")
  on.exit(unlink(path))
  writeBin(object$archive, path)
  call(path)
}

#' Read the `.n4a` file of a run or of one fit
nirs4all_load_model <- function(path, cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"),
    methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH"))) {
  path <- normalizePath(path, mustWork = TRUE)
  kind <- .nirs4all_workflow_native_call("model-file", list(archive = path), cli = cli)$kind
  if (identical(kind, "run")) return(nirs4all_pipeline_load(path, cli, methods_library))
  if (identical(kind, "fit")) .nirs4all_fitted_model(path, cli, methods_library)
}

.nirs4all_model_retrain <- function(object, dataset, mode, new_model, methods_library, run_id, cli) {
  destination <- tempfile(fileext = ".n4a")
  on.exit(unlink(destination))
  fitted <- inherits(object, "nirs4all_fitted_model")
  record <- .nirs4all_pipeline_record(paste0('{"mode":"', mode, '","dataset":',
    .nirs4all_json(.nirs4all_pipeline_dataset(dataset)),
    .nirs4all_members(model = if (!fitted) object$native_json, new_model = .nirs4all_maybe_json(new_model)), "}"))
  train <- function(archive) .nirs4all_workflow_native_call("model-retrain", list(archive = archive,
    destination = destination, methods_library = methods_library, run_id = run_id), record, cli)
  if (fitted) .nirs4all_with_archive(object, train) else train(NULL)
  .nirs4all_fitted_model(destination, cli, methods_library)
}

#' Keep the fitted steps of a model and fit its last model on new data
nirs4all_transfer <- function(model, dataset, new_model = NULL, methods_library = NULL,
    run_id = .nirs4all_run_id("transfer"), cli = NULL) {
  if (inherits(model, "nirs4all_pipeline_runs")) model <- nirs4all_pipeline_model(model)
  if (is.character(model)) model <- nirs4all_load_model(model)
  if (!inherits(model, c("nirs4all_native_pipeline", "nirs4all_fitted_model")))
    stop("the model is a run, or what nirs4all_load_model() reads", call. = FALSE)
  if (is.null(methods_library)) methods_library <- .nirs4all_pipeline_runtime(model)
  .nirs4all_model_retrain(model, dataset, "transfer", new_model, methods_library, run_id,
                          if (is.null(cli)) model$cli else cli)
}

#' Whether a run trained on a dataset
nirs4all_trained_on <- function(object, dataset) {
  stopifnot(inherits(object, "nirs4all_native_pipeline"))
  .nirs4all_workflow_native_call("pipeline-trained-on", list(), .nirs4all_pipeline_record(
    paste0('{"model":', object$native_json, ',"dataset":', .nirs4all_json(.nirs4all_pipeline_dataset(dataset)), "}")),
    object$cli)$trained_on
}

#' The columns of new data that hold the bands of a training
nirs4all_training_columns <- function(data, trained, cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  run <- inherits(trained, "nirs4all_native_pipeline")
  text <- function(dataset) .nirs4all_json(.nirs4all_pipeline_dataset(dataset))
  answer <- .nirs4all_warn(.nirs4all_workflow_native_call("training-columns", list(), .nirs4all_pipeline_record(paste0(
    '{"given":', text(data), if (run) ',"model":' else ',"trained":', if (run) trained$native_json else text(trained), "}")), cli))
  lapply(answer$columns, function(columns) as.integer(unlist(columns)) + 1L)
}

#' Expand the generators of a recipe
nirs4all_expand_recipe <- function(recipe, seed = NULL, sample = NULL, start = 0L, stop = NULL,
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  if (!is.character(recipe)) .nirs4all_refuse_rounded(recipe, "; give the recipe as JSON text to keep it")
  whole <- function(value) if (!is.null(value)) .nirs4all_json(value)
  .nirs4all_warn(.nirs4all_workflow_native_call("recipe-expand", list(), .nirs4all_pipeline_record(paste0(
    '{"template":', .nirs4all_json(recipe), ',"recipe":true',
    .nirs4all_members(seed = whole(seed), sample = whole(sample), start = whole(start), stop = whole(stop)), "}")), cli))
}

#' The words of the recipe language, with their place, status and meaning
nirs4all_recipe_keywords <- function(cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  words <- .nirs4all_workflow_native_call("recipe-keywords", list(), cli = cli)
  attr(words, "native_json") <- NULL
  as.data.frame(do.call(rbind, lapply(words, function(word) unlist(word))), stringsAsFactors = FALSE)
}

.nirs4all_pipeline_runtime <- function(object) {
  if (!is.null(object$methods_library) && nzchar(object$methods_library)) return(object$methods_library)
  Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH"))
}

.nirs4all_json <- function(value) {
  if (is.character(value) && length(value) == 1L) return(value)
  as.character(jsonlite::toJSON(value, auto_unbox = TRUE, digits = I(17L), null = "null", na = "null"))
}

.nirs4all_pipeline_object <- function(x) {
  if (!length(x)) return(.nirs4all_role_empty())
  .nirs4all_role_map(x, "Pipeline parameters")
}

.nirs4all_pipeline_step <- function(x) {
  x$params <- .nirs4all_pipeline_object(x$params)
  x
}

.nirs4all_pipeline_recipe_json <- function(pipeline) {
  # DAG-ML reads a DSL recipe, which names its schema.
  if (is.character(pipeline)) return(pipeline)
  .nirs4all_refuse_rounded(pipeline, "; give the recipe as JSON text to keep it")
  if (!is.null(pipeline$schema)) return(.nirs4all_json(pipeline))
  object <- .nirs4all_pipeline_object
  step <- .nirs4all_pipeline_step
  if (!is.null(pipeline$bases)) {
    pipeline$bases <- lapply(pipeline$bases, step)
  } else {
    if (!setequal(names(pipeline), c("steps", "candidates")))
      stop("Pipeline requires exactly steps and candidates")
    pipeline$steps <- lapply(pipeline$steps, step)
    pipeline$candidates <- lapply(pipeline$candidates, object)
  }
  .nirs4all_json(pipeline)
}

.nirs4all_pipeline_dataset <- function(value) {
  if (inherits(value, "nirs4all_dataset")) value <- value$record
  if (is.null(value) || is.character(value) && !startsWith(trimws(value[[1L]]), "{"))
    stop("dataset must be an IO dataset record: use nirs4all_dataset(\"train.json\") or its JSON text. ",
         "nirs4all_from_formats() gives data for nirs4all_fit()", call. = FALSE)
  value
}

# Product transport over native DAG pipeline recipes; no numerical operations.
.nirs4all_pipeline_record <- function(value) structure(value, class = "nirs4all_native_json")

#' Run a catalog-native pipeline with CV, OOF selection and full refit
nirs4all_run_pipeline <- function(dataset, pipeline, source_id = NULL,
    methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
    run_id = paste0("run:r:pipeline:", basename(tempfile())),
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"),
    operands = NULL, prediction_names = NULL, folds = NULL, aggregate = NULL,
    search_checkpoint = NULL) {
  dataset <- .nirs4all_pipeline_dataset(dataset)
  recipe <- .nirs4all_pipeline_recipe_json(pipeline)
  stack <- !is.null(if (is.character(pipeline))
    jsonlite::fromJSON(recipe, simplifyVector = FALSE)$bases else pipeline$bases)
  # One sample ID stays a JSON array.
  if (!is.null(folds)) for (side in c("train_sample_ids", "validation_sample_ids"))
    folds <- lapply(folds, function(fold) replace(fold, side, list(as.list(unname(fold[[side]])))))
  request <- paste0('{"dataset":', .nirs4all_json(dataset),
    if (stack) ',"stack":' else ',"pipeline":', recipe,
    if (!is.null(operands)) paste0(',"operands":', .nirs4all_json(operands)),
    if (!is.null(prediction_names)) paste0(',"prediction_names":',
      .nirs4all_json(as.list(prediction_names))),
    if (!is.null(folds)) paste0(',"folds":', .nirs4all_json(folds)),
    if (!is.null(aggregate)) paste0(',"aggregate":', .nirs4all_json(aggregate)),
    if (!is.null(search_checkpoint)) paste0(',"search_checkpoint":', jsonlite::toJSON(
      normalizePath(search_checkpoint, mustWork = FALSE), auto_unbox = TRUE)), '}')
  options <- list(methods_library = methods_library, run_id = run_id)
  options$source_id <- source_id
  result <- .nirs4all_workflow_native_call("pipeline-run", options, .nirs4all_pipeline_record(request), cli)
  if (!is.null(result$blocks)) return(result)
  structure(list(native_json = attr(result, "native_json"), config = result$config,
                 outcome = result$training_outcome, cli = cli, methods_library = methods_library), class = "nirs4all_native_pipeline")
}

#' Run a typed operation or chart DSL with a binary64 source matrix
nirs4all_run_procedure_charts <- function(X, sample_ids, operation = NULL, axis = NULL,
    recipe = NULL, training_envelope = NULL, bindings = list(),
    package_id = paste0("package:r:", basename(tempfile())),
    methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
    methods_library_sha256 = Sys.getenv("N4M_EXPECTED_LIBRARY_SHA256"),
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  X <- .nirs4all_numbers(X, "X")
  if (!is.matrix(X) || !is.numeric(X) || nrow(X) != length(sample_ids))
    stop("Expected a numeric matrix and one sample ID per row")
  sample_ids <- .nirs4all_id_strings(sample_ids, nrow(X))
  .nirs4all_check_row_names(X, sample_ids, "X")
  if (!is.null(operation) && (!is.null(recipe) || !is.null(training_envelope) || length(bindings)))
    stop("An operation and chart recipe are mutually exclusive")
  if (!all(names(.nirs4all_role_map(bindings, "Chart bindings")) %in%
           c("targets", "paired", "references", "independent_operators", "procedure_references")))
    stop("Unknown chart binding")
  path <- tempfile()
  on.exit(unlink(path))
  writeBin(as.double(t(X)), path, size = 8L, endian = "little")
  record <- c(list(sample_ids = as.list(sample_ids), cols = ncol(X), package_id = package_id),
              bindings)
  if (!is.null(axis)) record$axis <- as.list(axis)
  payload <- .nirs4all_json(record)
  if (!is.null(operation)) {
    if (is.list(operation) && !length(operation$params)) operation$params <- .nirs4all_role_empty()
    payload <- paste0(sub("}$", "", payload), ',"operation":', .nirs4all_json(operation), '}')
  }
  .nirs4all_workflow_native_call("procedure-charts-run",
    list(matrix = path, recipe = recipe, training_envelope = training_envelope,
         methods_library = methods_library, methods_library_sha256 = methods_library_sha256),
    .nirs4all_pipeline_record(payload), cli)
}

#' Execute a structured analysis over keyed source rows
nirs4all_run_numerical_procedure <- function(request,
    methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  .nirs4all_workflow_native_call("numerical-procedure-run", list(methods_library = methods_library),
    .nirs4all_pipeline_record(.nirs4all_json(request)), cli)
}

#' Predict from a portable native pipeline without fitting
nirs4all_pipeline_predict <- function(object, X = NULL, sample_ids = NULL,
    methods_library = NULL,
    cli = object$cli, metadata = NULL, dataset = NULL) {
  if (is.null(methods_library)) methods_library <- .nirs4all_pipeline_runtime(object)
  stopifnot(inherits(object, "nirs4all_native_pipeline"))
  if (!is.null(dataset)) {
    if (!is.null(X) || !is.null(sample_ids) || !is.null(metadata))
      stop("dataset holds the rows, the sample names and the metadata", call. = FALSE)
    rows <- paste0(',"dataset":', .nirs4all_json(.nirs4all_pipeline_dataset(dataset)))
  } else {
    X <- nirs4all_matrix(X)
    sample_ids <- .nirs4all_prediction_ids(X, sample_ids)
    if (!is.null(metadata)) metadata <- lapply(as.list(metadata), function(column)
      as.list(if (is.factor(column)) as.character(column) else column))
    rows <- paste0(',"x":', jsonlite::toJSON(X, digits = I(17L)), ',"sample_ids":',
      jsonlite::toJSON(as.list(sample_ids), auto_unbox = TRUE),
      if (!is.null(metadata)) paste0(',"metadata":', .nirs4all_json(metadata)))
  }
  payload <- paste0('{"model":', object$native_json, rows, '}')
  .nirs4all_workflow_native_call("pipeline-predict", list(methods_library = methods_library,
    run_id = paste0("run:r:predict:", basename(tempfile()))), .nirs4all_pipeline_record(payload), cli)
}

#' Export the exact native JSON package without re-encoding its fingerprints
nirs4all_pipeline_export <- function(object, path) {
  stopifnot(inherits(object, "nirs4all_native_pipeline"))
  .nirs4all_workflow_native_call("pipeline-export", list(destination = path),
    .nirs4all_pipeline_record(object$native_json), object$cli)
  invisible(path)
}

#' Load a native-validated portable pipeline package
nirs4all_pipeline_load <- function(path,
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"),
    methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH"))) {
  payload <- paste(readLines(path, warn = FALSE), collapse = "\n")
  result <- .nirs4all_workflow_native_call("pipeline-load", list(), .nirs4all_pipeline_record(payload), cli)
  structure(list(native_json = attr(result, "native_json"), config = result$config,
                 outcome = result$training_outcome, cli = cli, methods_library = methods_library), class = "nirs4all_native_pipeline")
}

#' Retrain a portable native pipeline in a fresh campaign
nirs4all_pipeline_retrain <- function(object, dataset,
    methods_library = NULL,
    run_id = paste0("run:r:retrain:", basename(tempfile())), cli = object$cli, operands = NULL) {
  if (is.null(methods_library)) methods_library <- .nirs4all_pipeline_runtime(object)
  stopifnot(inherits(object, "nirs4all_native_pipeline"))
  dataset <- .nirs4all_pipeline_dataset(dataset)
  payload <- paste0('{"model":', object$native_json, ',"dataset":', .nirs4all_json(dataset),
    if (!is.null(operands)) paste0(',"operands":', .nirs4all_json(operands)), '}')
  result <- .nirs4all_workflow_native_call("pipeline-retrain",
    list(methods_library = methods_library, run_id = run_id), .nirs4all_pipeline_record(payload), cli)
  structure(list(native_json = attr(result, "native_json"), config = result$config,
    outcome = result$training_outcome, cli = cli, methods_library = methods_library), class = "nirs4all_native_pipeline")
}

#' Fit or apply a role pipeline on a single authorized view
nirs4all_role_operation <- function(request, operation = c("fit", "apply", "select"),
    methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  .nirs4all_workflow_native_call(paste0("role-", match.arg(operation)),
    list(methods_library = methods_library), .nirs4all_pipeline_record(.nirs4all_json(request)), cli)
}


#' Export a scalar affine stack as native N4MM bytes
nirs4all_stack_export_affine <- function(object, methods_library = NULL, cli = object$cli) {
  stopifnot(inherits(object, "nirs4all_native_pipeline"))
  if (is.null(methods_library)) methods_library <- .nirs4all_pipeline_runtime(object)
  value <- .nirs4all_workflow_native_call("stack-export-affine", list(methods_library = methods_library),
    .nirs4all_pipeline_record(object$native_json), cli)
  as.raw(unlist(value$n4mm, use.names = FALSE))
}

# Native calibrated archives are shared with the Rust/Python/WASM aggregate.
nirs4all_calibrate <- function(model, data, coverages = c(0.9),
                               small_sample_policy = "error", source_id = "spectra",
                               archive = tempfile(fileext = ".n4a"),
                               methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
                               cli = Sys.getenv("NIRS4ALL_CORE_CLI")) {
  if (missing(cli) && is.list(model) && !is.null(model$cli)) cli <- model$cli
  cli <- .nirs4all_native_cli(cli)
  original <- if (is.character(model)) model else model$archive
  if (is.null(original)) stop("model requires a native archive", call. = FALSE)
  result <- .nirs4all_workflow_native_call("conformal-calibrate", list(
    archive = normalizePath(original, mustWork = TRUE), destination = archive,
    source_id = source_id, methods_library = normalizePath(methods_library, mustWork = TRUE),
    run_id = paste0("run:calibrate:", basename(tempfile())),
    coverages = jsonlite::toJSON(unname(as.numeric(coverages)), auto_unbox = FALSE, digits = I(17L)),
    small_sample_policy = jsonlite::toJSON(small_sample_policy, auto_unbox = TRUE)),
    record = if (inherits(data, "nirs4all_dataset")) data$record else nirs4all_dataset(data, core_cli = cli)$record, cli = cli)
  structure(list(archive = normalizePath(archive, mustWork = TRUE),
                 calibration = result$calibration, cli = cli), class = "nirs4all_calibrated",
            native_json = attr(result, "native_json"))
}

.nirs4all_uncertainty_rows <- function(X, ids = NULL, what = "X") {
  X <- .nirs4all_numbers(X, what)
  .nirs4all_check_row_names(X, ids, what)
  if (is.list(X) && !is.data.frame(X) && all(lengths(X) == 1L)) X <- unlist(X)
  X <- as.matrix(X)
  if (!is.numeric(X) || !nrow(X) || any(!is.finite(X)))
    stop(what, " must hold finite numeric values", call. = FALSE)
  lapply(seq_len(nrow(X)), function(i) as.list(unname(X[i, ])))
}

.nirs4all_uncertainty_input <- function(X, sample_ids, source_id, cli) {
  if (is.data.frame(X)) X <- as.matrix(.nirs4all_numbers(X, "X"))
  structured <- inherits(X, "nirs4all_dataset") || is.list(X) || is.character(X)
  if (structured) {
    if (!is.null(sample_ids)) stop("structured uncertainty uses Dataset sample IDs; omit sample_ids", call. = FALSE)
    data <- if (inherits(X, "nirs4all_dataset")) X$record else nirs4all_dataset(X, core_cli = cli)$record
    result <- list(dataset = data)
    if (!is.null(source_id)) result$source_id <- source_id
    result
  } else {
    if (is.null(sample_ids)) stop("positional uncertainty requires sample_ids", call. = FALSE)
    if (!is.null(source_id)) stop("source_id requires a structured Dataset", call. = FALSE)
    ids <- .nirs4all_id_strings(sample_ids, NROW(X))
    list(x = .nirs4all_uncertainty_rows(X, ids), sample_ids = as.list(ids))
  }
}

nirs4all_predict_calibrated <- function(model, X, sample_ids = NULL,
                                        methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
                                        cli = Sys.getenv("NIRS4ALL_CORE_CLI"), source_id = NULL) {
  if (missing(cli) && is.list(model) && !is.null(model$cli)) cli <- model$cli
  archive <- if (is.character(model)) model else model$archive
  .nirs4all_workflow_native_call("conformal-predict", list(
    archive = normalizePath(archive, mustWork = TRUE),
    methods_library = normalizePath(methods_library, mustWork = TRUE),
    run_id = paste0("run:calibrated:predict:", basename(tempfile()))),
    record = .nirs4all_uncertainty_input(X, sample_ids, source_id, cli), cli = cli)
}

nirs4all_conformal_metrics <- function(model, prediction, y, sample_ids,
                                      cli = Sys.getenv("NIRS4ALL_CORE_CLI")) {
  if (missing(cli) && !is.null(model$cli)) cli <- model$cli
  calibration_json <- attr(model, "native_json")
  prediction_json <- attr(prediction, "native_json")
  if (is.null(calibration_json) || is.null(prediction_json))
    stop("metrics requires untouched native calibration and prediction JSON", call. = FALSE)
  ids <- .nirs4all_id_strings(sample_ids, NROW(y))
  .nirs4all_workflow_native_call("conformal-metrics", list(),
    record = list(calibration_json = calibration_json, prediction_json = prediction_json,
                  truth = list(sample_ids = as.list(ids),
                               values = .nirs4all_uncertainty_rows(y, ids, "y"))), cli = cli)
}

nirs4all_export_calibrated <- function(model, path) {
  if (file.exists(path)) stop("destination exists", call. = FALSE)
  if (!file.copy(model$archive, path, overwrite = FALSE)) stop("archive copy failed", call. = FALSE)
  invisible(path)
}

nirs4all_load_calibrated <- function(path, cli = Sys.getenv("NIRS4ALL_CORE_CLI")) {
  cli <- .nirs4all_native_cli(cli)
  path <- normalizePath(path, mustWork = TRUE)
  result <- .nirs4all_workflow_native_call("conformal-load", list(archive = path), cli = cli)
  structure(list(archive = path, calibration = result$calibration, cli = cli), class = "nirs4all_calibrated",
            native_json = attr(result, "native_json"))
}

# One entry per row in every column. Repeated scans of a sample repeat its ID.
.nirs4all_conformal_rows <- function(y_pred, sample_ids, y_true = NULL, classes = NULL,
                                     unit_ids = NULL, groups = NULL, origin_ids = NULL, augmented = NULL) {
  predictions <- .nirs4all_uncertainty_rows(y_pred, what = "y_pred")
  n <- length(predictions)
  names_of <- function(ids, label) if (!is.null(ids)) as.list(.nirs4all_id_strings(ids, n, label, unique = FALSE))
  cells <- function(values, label) if (is.numeric(values) && !is.object(values)) as.list(unname(values)) else names_of(values, label)
  rows <- list(sample_ids = names_of(sample_ids, "sample_ids"), predictions = predictions,
               unit_ids = names_of(unit_ids, "unit_ids"), origin_ids = names_of(origin_ids, "origin_ids"))
  if (!is.null(y_true)) rows$truth <- if (is.null(classes)) .nirs4all_uncertainty_rows(y_true, what = "y_true") else
    lapply(cells(if (is.null(dim(y_true))) y_true else y_true[, 1L], "y_true"), list)
  if (!is.null(augmented)) rows$augmented <- as.list(as.logical(augmented))
  if (length(groups)) rows$groups <- Map(cells, as.list(groups), names(groups))
  rows[!vapply(rows, is.null, logical(1))]
}

#' Calibrate intervals or class sets from the held-out predictions of any model
nirs4all_calibrate_predictions <- function(y_true, y_pred, sample_ids, coverages = 0.9,
                                           multi_target_policy = "marginal", small_sample_policy = "error",
                                           unit = NULL, unit_ids = NULL, group_by = names(groups), groups = NULL,
                                           classes = NULL, origin_ids = NULL, augmented = NULL,
                                           training_ids = NULL, training_unit_ids = NULL,
                                           model = NULL, archive = NULL, cli = Sys.getenv("NIRS4ALL_CORE_CLI")) {
  known <- function(ids, label) if (!is.null(ids)) {
    if (length(ids)) as.list(.nirs4all_id_strings(ids, length(ids), label, unique = FALSE)) else list()
  }
  options <- list(coverages = as.list(unname(as.numeric(coverages))), multi_target_policy = multi_target_policy,
                  small_sample_policy = small_sample_policy, unit = unit, group_by = as.list(group_by),
                  classes = if (is.numeric(classes)) as.list(classes) else as.list(as.character(classes)),
                  training_ids = known(training_ids, "training_ids"),
                  training_unit_ids = known(training_unit_ids, "training_unit_ids"))
  rows <- .nirs4all_conformal_rows(y_pred, sample_ids, y_true, classes, unit_ids, groups, origin_ids, augmented)
  calibration <- .nirs4all_workflow_native_call("conformal-predictions", list(
    archive = if (!is.null(model)) normalizePath(if (is.character(model)) model else model$archive, mustWork = TRUE),
    destination = archive), record = list(rows = rows, options = options), cli = cli)
  for (message in unlist(calibration$warnings)) warning(message, call. = FALSE)
  calibration
}

#' Apply a calibration to new predictions of its model
nirs4all_apply_calibration <- function(calibration, y_pred, sample_ids, y_true = NULL, unit_ids = NULL,
                                       groups = NULL, origin_ids = NULL, cli = Sys.getenv("NIRS4ALL_CORE_CLI")) {
  stored <- is.character(calibration)
  classes <- if (!stored && length(calibration$options$classes)) calibration$options$classes
  if (stored && !is.numeric(y_true)) classes <- y_true
  rows <- .nirs4all_conformal_rows(y_pred, sample_ids, y_true, classes, unit_ids, groups, origin_ids)
  record <- list(rows = rows)
  if (stored) flags <- list(archive = normalizePath(calibration, mustWork = TRUE)) else {
    flags <- list()
    text <- attr(calibration, "native_json")
    if (is.null(text)) stop("calibration must be the untouched result of nirs4all_calibrate_predictions()", call. = FALSE)
    rows_text <- jsonlite::toJSON(rows, auto_unbox = TRUE, null = "null", digits = I(17L), force = TRUE)
    record <- structure(paste0("{\"rows\":", rows_text, ",\"calibration\":", text, "}"), class = "nirs4all_native_json")
  }
  .nirs4all_workflow_native_call("conformal-predictions", flags, record = record, cli = cli)
}

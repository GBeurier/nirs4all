# Generic n4m role recipes (steps "n4m:<catalog method id>") and their trained
# envelope, version 8. The pipeline is n4m's native role pipeline (ABI 2.14):
# recipe validation, fit-input routing, feature-name checks, the per-step N4ME
# states, their consistency with the recipe and the training-row export policy
# are owned by n4m, identically in Python, R, JS/WASM and Rust. This file only
# writes and reads the envelope JSON: schema, recipe tokens, base64 states and
# their SHA-256, class names, and the additive feature names and training-row
# flags.

.nirs4all_role_prefix <- "n4m:"
.nirs4all_role_schema <- "nirs4all.n4m.trained_pipeline.v8"

# The recipe of a fitted role pipeline, as n4m role-pipeline steps. Only
# "n4m:<method id>" tokens are portable envelope steps.
nirs4all_role_steps <- function(pipeline) {
  lapply(pipeline, function(step) {
    token <- if (is.list(step)) step$class else step
    if (!is.character(token) || length(token) != 1L ||
        !startsWith(token, .nirs4all_role_prefix))
      stop("portable n4m role recipes contain n4m:<method id> steps only", call. = FALSE)
    params <- if (is.list(step) && !is.null(step$params)) step$params else list()
    method_id <- .nirs4all_migrate_method_id(substring(token, nchar(.nirs4all_role_prefix) + 1L), params)
    list(method_id = method_id, params = params)
  })
}

#' Fit a recipe of generic n4m role steps
#'
#' Steps are `"n4m:<catalog method id>"` tokens (or `list(class = token,
#' params = list(...))`): sample filters (they drop training rows), then
#' transformers and selectors, then one regressor or classifier. The recipe is
#' an n4m native role pipeline: n4m validates it, fits every step, routes every
#' response column to the supervised steps, and stores the column names of `X`
#' (a matrix without column names is positional). The result predicts with
#' [nirs4all_predict()] and exports with [nirs4all_export_trained_pipeline()]
#' as a version 8 envelope.
#' @param recipe A recipe list, or JSON/YAML text or file (see
#'   [nirs4all_load_pipeline()]).
#' @param X Numeric samples-by-features matrix. Missing values are passed to
#'   n4m, whose role steps determine whether they are supported.
#' @param y Responses (a numeric vector, or a matrix with one row per sample)
#'   for a final regressor, or class labels for a final classifier. Their
#'   length must equal `nrow(X)`: nothing is recycled.
#' @param sample_ids Unique sample IDs of the rows of `X`, used to align
#'   `row_inputs`; defaults to the row names of `X`.
#' @param row_inputs Named per-sample inputs keyed by sample ID, routed by n4m
#'   to the steps that declare them: `external_parameter = list(sample_ids,
#'   values)`, the measured value of each row (n4m ABI 2.28, the external d of
#'   EPO). Its `sample_ids` must be the sample IDs of the rows in the same
#'   order: a misaligned input is refused, never reordered.
#' @return A fitted pipeline.
#' @export
nirs4all_fit_role_recipe <- function(recipe, X, y, sample_ids = NULL, row_inputs = list()) {
  definition <- nirs4all_load_pipeline(recipe)
  steps <- nirs4all_role_steps(definition$pipeline)
  if (!length(steps)) stop("A role recipe requires at least one step")
  ids <- nirs4all_role_sample_ids(sample_ids, X)
  aligned <- nirs4all_role_row_inputs(row_inputs, ids)
  X <- nirs4all_matrix(X, allow_missing = TRUE)
  y <- .nirs4all_numbers(y, "y")
  n <- nrow(X)
  .nirs4all_check_row_names(X, ids, "X")
  .nirs4all_check_row_names(y, ids, "y")
  if (is.null(ids)) ids <- paste0("row:", seq_len(n))
  terminal <- .nirs4all_method_manifest(steps[[length(steps)]]$method_id)
  roles <- unlist(terminal$roles)
  if (!any(roles %in% c("regressor", "classifier")))
    stop(sprintf("step %d (%s): a role pipeline ends with one regressor or classifier",
                 length(steps) - 1L, terminal$method_id), call. = FALSE)
  # Local V8 state stays private, equivalent to the R binding's in-memory
  # checkpoint. The separate artifact export still requires explicit opt-in.
  request <- list(recipe = .nirs4all_role_recipe(steps), sample_ids = as.list(ids),
                  x = unname(X), allow_training_rows = TRUE)
  if (!is.null(colnames(X))) request$feature_names <- as.list(colnames(X))
  if (length(aligned)) request$external_parameter <- list(
    sample_ids = as.list(ids), values = as.list(aligned$external_parameter))
  labels <- NULL
  if ("classifier" %in% roles) {
    if (!is.null(dim(y)) || length(y) != n || anyNA(y))
      stop(sprintf("class labels must be a vector of %d values", n))
    if (is.factor(y) || is.character(y)) {
      y <- as.character(y)
      labels <- sort(unique(y), method = "radix")
    } else {
      if (!is.numeric(y) || any(!is.finite(y))) stop("Expected finite class labels")
      if (any(y != floor(y))) labels <- sort(unique(y))
    }
    request$labels <- as.list(if (is.null(labels)) unname(y) else match(y, labels) - 1L)
  } else {
    if (!is.numeric(y) || !(is.matrix(y) || is.null(dim(y))))
      stop("Expected a numeric response vector or matrix")
    if (NROW(y) != n)
      stop(sprintf("y has %d %s; X has %d rows", NROW(y),
        if (is.matrix(y)) "rows" else "values", n))
    request$y <- unname(as.matrix(y))
  }
  fitted <- nirs4all_role_operation(request)
  # Preserve the existing R replay and trained-envelope API over Core's
  # N4ME states. No fitting occurs during import.
  model <- n4m::n4m_role_pipeline_import(steps,
    lapply(fitted$states, function(state) jsonlite::base64_dec(state$n4me_base64)),
    colnames(X), labels)
  model$state$y_vector <- is.null(dim(y))
  nirs4all_role_fitted(definition, model)
}

# Named row inputs aligned to `sample_ids` (the IDs of the rows, in order), as
# n4m fit or transform inputs. Only external_parameter is a row input; n4m
# validates the values and refuses an input that no step of the recipe declares.
nirs4all_role_row_inputs <- function(row_inputs, sample_ids) {
  if (!is.list(row_inputs)) stop("row_inputs must be a named list", call. = FALSE)
  if (!length(row_inputs)) return(list())
  keys <- names(row_inputs)
  if (is.null(keys) || !all(keys %in% "external_parameter") || anyDuplicated(keys))
    stop("row_inputs takes external_parameter only", call. = FALSE)
  input <- row_inputs$external_parameter
  if (is.null(sample_ids))
    stop("row_inputs are keyed by sample ID: give the sample_ids of the rows", call. = FALSE)
  ids <- if (is.list(input)) input$sample_ids
  if (!is.character(ids) || length(ids) != length(sample_ids) ||
      anyNA(ids) || any(unname(ids) != sample_ids))
    stop(paste0("external_parameter is not aligned to the rows: its sample_ids must be the ",
                "sample IDs of the rows, in the same order"), call. = FALSE)
  values <- .nirs4all_numbers(input$values, "external_parameter")
  if (!is.numeric(values) || !is.null(dim(values)) || length(values) != length(sample_ids))
    stop("external_parameter needs one number per sample ID", call. = FALSE)
  list(external_parameter = as.double(values))
}

# Unique, non-empty sample IDs, one per row of X (default: its row names).
nirs4all_role_sample_ids <- function(sample_ids, X) {
  if (is.null(sample_ids) && !is.null(rownames(X))) sample_ids <- rownames(X)
  if (is.null(sample_ids)) return(NULL)
  if (!is.character(sample_ids) || length(sample_ids) != NROW(X) || anyNA(sample_ids) ||
      any(!nzchar(sample_ids)) || anyDuplicated(sample_ids))
    stop("sample_ids must be one unique, non-empty string per row of X", call. = FALSE)
  unname(sample_ids)
}

nirs4all_role_fitted <- function(definition, pipeline) {
  steps <- n4m::n4m_role_pipeline_steps(pipeline)
  classification <- identical(steps$role[nrow(steps)], "classifier")
  info <- n4m::n4m_role_pipeline_info(pipeline)
  classes <- if (classification) as.character(info$classes)
  structure(list(
    recipe = list(pipeline = definition$pipeline), role_pipeline = pipeline,
    learner = NULL, state = NULL, steps = list(), step_states = list(),
    preprocessing_owner = "n4m_roles",
    task = if (classification) "classification" else "regression",
    classes = classes, n_features = as.integer(info$n_features),
    feature_names = info$feature_names),
    class = "nirs4all_fitted")
}

# Class labels, a numeric vector (one response) or a matrix (several).
nirs4all_role_predict <- function(object, X) {
  out <- stats::predict(object$role_pipeline, X)
  if (identical(object$task, "classification"))
    return(factor(as.character(out), levels = object$classes))
  out
}

nirs4all_export_trained_roles <- function(object, file, allow_training_rows) {
  steps <- n4m::n4m_role_pipeline_steps(object$role_pipeline)
  retained <- steps$method_id[steps$contains_training_rows]
  if (length(retained) && !isTRUE(allow_training_rows))
    stop(sprintf(paste0("the fitted state of %s keeps training rows; export it with ",
                        "allow_training_rows = TRUE only if those rows may be shared"),
                 paste(retained, collapse = ", ")), call. = FALSE)
  exported <- n4m::n4m_role_pipeline_export(object$role_pipeline, allow_training_rows)
  states <- lapply(exported, function(state) list(
    method_id = state$method_id,
    n4me_base64 = gsub("\n", "", jsonlite::base64_enc(state$n4me), fixed = TRUE),
    sha256 = digest::digest(state$n4me, algo = "sha256", serialize = FALSE),
    contains_training_rows = state$contains_training_rows))
  # Label names travel in the envelope (N4ME holds integer class ids only).
  labels <- n4m::n4m_role_pipeline_info(object$role_pipeline)$label_names
  if (!is.null(labels))
    states[[length(states)]]$class_names <- as.list(nirs4all_role_check_labels(
      as.list(labels), nirs4all_role_class_ids(nirs4all_role_steps(object$recipe$pipeline),
                                               exported)))
  document <- list(schema = .nirs4all_role_schema, recipe = object$recipe,
                   n_features = object$n_features)
  if (!is.null(object$feature_names)) document$feature_names <- as.list(object$feature_names)
  document$states <- states
  # 17 significant digits: every double (numeric labels, recipe parameters)
  # reads back exactly.
  value <- as.character(jsonlite::toJSON(document, auto_unbox = TRUE,
                                         null = "null", digits = I(17L), pretty = TRUE))
  if (!is.null(file)) {
    writeLines(value, file, useBytes = TRUE)
    return(invisible(value))
  }
  value
}

# `exact` is the same envelope parsed with big integers kept as text: jsonlite
# otherwise rounds an integer label beyond 2^53 to a neighbouring double.
nirs4all_import_trained_roles <- function(document, exact) {
  definition <- nirs4all_load_pipeline(document$recipe)
  # A JSON integer (jsonlite reads it as an R integer): never a fraction, a
  # string or a boolean, and compared exactly to the native width.
  n_features <- document$n_features
  if (!is.integer(n_features) || length(n_features) != 1L || is.na(n_features) ||
      n_features < 1L)
    stop("a v8 envelope needs n_features as a positive JSON integer", call. = FALSE)
  states <- document$states
  if (!is.list(states) || !length(states) || !all(vapply(states, is.list, logical(1))))
    stop("a v8 envelope lists one state per stateful recipe step", call. = FALSE)
  payloads <- lapply(states, function(state) {
    bytes <- jsonlite::base64_dec(state$n4me_base64)
    if (!identical(digest::digest(bytes, algo = "sha256", serialize = FALSE), state$sha256))
      stop(sprintf("N4ME state of %s fails its checksum", state$method_id), call. = FALSE)
    bytes
  })
  feature_names <- document$feature_names
  if (!is.null(feature_names)) {
    feature_names <- unlist(feature_names)
    if (!is.character(feature_names) || length(feature_names) != n_features)
      stop("envelope feature_names must name each of the n_features columns", call. = FALSE)
  }
  steps <- nirs4all_role_steps(definition$pipeline)
  class_names <- states[[length(states)]]$class_names
  if (!is.null(class_names)) {
    written <- exact$states[[length(states)]]$class_names
    rounded <- which(vapply(seq_along(class_names), function(k)
      is.numeric(class_names[[k]]) && is.character(written[[k]]), logical(1)))
    if (length(rounded))
      stop(sprintf(paste0("envelope class_names entry %d (%s) is an integer beyond 2^53, ",
                          "not exactly representable as a number"),
                   rounded[1L], written[[rounded[1L]]]), call. = FALSE)
    class_names <- nirs4all_role_check_labels(class_names,
                                              nirs4all_role_class_ids(steps, payloads))
  }
  pipeline <- n4m::n4m_role_pipeline_import(steps, payloads, feature_names, class_names)
  # The native import checks the states against the recipe; the envelope's own
  # fields must describe those states too.
  steps <- n4m::n4m_role_pipeline_steps(pipeline)
  stateful <- steps[steps$state_index >= 0L, , drop = FALSE]
  for (k in seq_along(states)) {
    stored_id <- states[[k]]$method_id
    if (identical(stored_id, "preprocessing.scatter.vsn")) {
      source_step <- definition$pipeline[[which(steps$state_index == k - 1L)]]
      if (is.list(source_step) && identical(source_step$class, "n4m:preprocessing.scatter.vsn"))
        stored_id <- .nirs4all_migrate_method_id(stored_id, source_step$params)
    }
    if (!identical(stored_id, stateful$method_id[k]))
      stop(sprintf("envelope state %d is labelled %s but holds %s", k,
                   states[[k]]$method_id, stateful$method_id[k]), call. = FALSE)
    flag <- states[[k]]$contains_training_rows
    if (!is.null(flag) && !identical(flag, stateful$contains_training_rows[k]))
      stop(sprintf("envelope state %d (%s) misreports its training rows", k,
                   stateful$method_id[k]), call. = FALSE)
  }
  info <- n4m::n4m_role_pipeline_info(pipeline)
  if (!identical(n_features, info$n_features))
    stop("envelope n_features differs from its states", call. = FALSE)
  definition$pipeline <- nirs4all_role_former_values(definition$pipeline, steps, payloads)
  nirs4all_role_fitted(definition, pipeline)
}

# Names in the recipe what the states written before n4m 1.11 (ABI 2.32, bytes
# 13 to 16) hold for an unset parameter whose default changed since, as Python does.
nirs4all_role_former_values <- function(pipeline, steps, payloads) {
  for (index in which(steps$state_index >= 0L)) {
    state <- payloads[[steps$state_index[index] + 1L]]
    if (readBin(state[13:16], "integer", endian = "little") >= 32L) next
    step <- if (is.list(pipeline[[index]])) pipeline[[index]] else list(class = pipeline[[index]])
    held <- n4m::n4m_estimator_import(state)$params
    for (spec in .nirs4all_method_manifest(steps$method_id[index])$params) {
      value <- held[[spec$name]]
      if (spec$name %in% names(step$params) || is.null(spec$default) || is.null(value) ||
          isTRUE(all.equal(unlist(spec$default), value, tolerance = 0))) next
      step$params[[spec$name]] <- if (endsWith(spec$type, "_array")) as.list(value) else value
      pipeline[[index]] <- step
    }
  }
  pipeline
}

# The native class IDs of a fitted classifier pipeline (NULL for a regressor):
# its states imported without a label table report them unmapped.
nirs4all_role_class_ids <- function(steps, states)
  n4m::n4m_role_pipeline_info(n4m::n4m_role_pipeline_import(steps, states))$classes

# The class label table of a v8 envelope, checked on import and export (shared
# label contract): a non-empty list of unique strings or finite numbers indexed
# by the native class IDs, every one of which names a slot. The table may hold
# more labels than the fitted classes (labels whose rows a filter removed).
# Numbers stay numbers, exactly representable (no integer beyond 2^53), and
# are compared by value, never through a string form. Returns the typed table:
# a character or a double vector.
nirs4all_role_check_labels <- function(labels, ids) {
  if (is.null(ids))
    stop("envelope class_names label a pipeline that does not end with a classifier",
         call. = FALSE)
  if (!is.list(labels) || !length(labels))
    stop("envelope class_names must be a non-empty list of labels", call. = FALSE)
  valid <- vapply(labels, function(label) length(label) == 1L &&
    ((is.character(label) && !is.na(label)) || (is.numeric(label) && is.finite(label))),
    logical(1))
  if (!all(valid))
    stop(sprintf("envelope class_names entry %d is not a string or a finite number",
                 which(!valid)[1L]), call. = FALSE)
  if (length(unique(vapply(labels, is.character, logical(1)))) > 1L)
    stop("envelope class_names mixes strings and numbers", call. = FALSE)
  table <- if (is.character(labels[[1L]])) unlist(labels) else
    vapply(labels, as.double, double(1))
  inexact <- if (is.double(table)) which(abs(table) > 2^53 & table == floor(table))
  if (length(inexact))
    stop(sprintf(paste0("envelope class_names entry %d (%s) is an integer beyond 2^53, ",
                        "not exactly representable as a number"),
                 inexact[1L], format(table[inexact[1L]], digits = 17L)), call. = FALSE)
  if (anyDuplicated(table))
    stop(sprintf("envelope class_names repeat the label '%s'",
                 format(table[anyDuplicated(table)], digits = 17L)), call. = FALSE)
  outside <- ids[ids < 0 | ids >= length(table) | ids != floor(ids)]
  if (length(outside))
    stop(sprintf("the classifier has class id %s but envelope class_names has %d labels",
                 format(outside[1L]), length(table)), call. = FALSE)
  table
}

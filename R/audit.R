# Prediction intervals and robustness. Core predicts, changes the spectra and measures the errors.

.nirs4all_names <- function(ids) if (!is.null(ids)) as.list(as.character(ids))

.nirs4all_calibration_options <- function(coverages = 0.9, multi_target_policy = "marginal", small_sample_policy = "error",
                                          unit = NULL, group_by = NULL, training_unit_ids = NULL, training_ids = NULL)
  list(coverages = as.list(unname(as.numeric(coverages))), multi_target_policy = multi_target_policy,
       small_sample_policy = small_sample_policy, unit = unit, group_by = as.list(group_by),
       training_unit_ids = .nirs4all_names(training_unit_ids), training_ids = .nirs4all_names(training_ids))

.nirs4all_untouched <- function(calibration) {
  text <- attr(calibration, "native_json")
  if (is.null(text)) stop("calibration must be the untouched result of the function that made it", call. = FALSE)
  text
}

# The model goes as the file that the user names, or as the record of its run.
.nirs4all_on_dataset <- function(command, model, data, selector, members, destination = NULL) {
  stored <- .nirs4all_is_path(model)
  if (!is.null(destination) && !stored)
    stop("write the model to a .n4a file with nirs4all_export(), and give this file as the model", call. = FALSE)
  if (!stored) {
    model <- .nirs4all_as_model(model)
    if (inherits(model, "nirs4all_fitted"))
      return(.nirs4all_with_archive(model, function(path) .nirs4all_on_dataset(command, path, data, selector, members)))
    if (!inherits(model, "nirs4all_run")) stop("this needs the model of a run", call. = FALSE)
  }
  flags <- c(.nirs4all_ask("audit"), list(archive = if (stored) normalizePath(model, mustWork = TRUE), destination = .nirs4all_full_path(destination)))
  .nirs4all_warn(.nirs4all_call(command, flags, do.call(.nirs4all_object, c(
    list(model = if (!stored) model$native_json, dataset = .nirs4all_dataset_text(data),
         selector = .nirs4all_maybe(selector, .nirs4all_json)), members))))
}

# Predict in this R process. Core supplies the selected rows, also after a change of spectra.
.nirs4all_foreign <- function(model) is.function(model) || inherits(model, c("lm", "ranger", "mvr"))

.nirs4all_points <- function(model, rows) {
  X <- as.matrix(.nirs4all_bound(rows$x))
  colnames(X) <- unlist(rows$feature_names)
  classes <- NULL
  if (is.function(model)) {
    values <- .nirs4all_asked(model, list(X), list(numbered_rows = rows$numbered_rows), rows)
    if (is.list(values) && !is.data.frame(values)) {
      classes <- values$classes
      values <- values$values
    }
  } else if (inherits(model, "ranger")) {
    if (is.null(colnames(X))) colnames(X) <- model$forest$independent.variable.names
    values <- stats::predict(model, data = as.data.frame(X))$predictions
    if (identical(model$treetype, "Probability estimation")) classes <- colnames(values)
    if (is.factor(values)) stop("fit ranger with probability = TRUE for classes", call. = FALSE)
  } else if (inherits(model, "mvr")) {
    values <- matrix(stats::predict(model, newdata = X, ncomp = model$ncomp), nrow(X))
  } else {
    terms <- stats::delete.response(stats::terms(model))
    variables <- all.vars(terms)
    if (length(variables) == 1L && startsWith(attr(terms, "dataClasses")[[variables]], "nmatrix")) {
      data <- stats::setNames(list(X), variables)
    } else {
      if (is.null(colnames(X))) colnames(X) <- variables
      data <- as.data.frame(X)
    }
    values <- stats::predict(model, newdata = data)
  }
  answer <- list(sample_ids = rows$sample_ids, values = .nirs4all_rows(unname(values), "predictions"))
  if (!is.null(classes)) answer$classes <- as.list(classes)
  answer
}

.nirs4all_case <- function(model, data, selector, scenario = NULL, sources = NULL, calibration = NULL, random_state = 0) {
  records <- .nirs4all_dataset_text(data)
  parts <- list(selector)
  if (is.list(calibration) && !is.null(calibration$data)) {
    records <- c(records, .nirs4all_dataset_text(calibration$data))
    parts <- list(selector, calibration$selector)
  }
  rows <- .nirs4all_call("change_spectra", list(methods_library = .nirs4all_library()),
    .nirs4all_object(datasets = .nirs4all_list(records), selectors = .nirs4all_json(parts), random_state = .nirs4all_json(random_state),
                     scenario = .nirs4all_maybe(scenario), sources = .nirs4all_maybe(sources, function(x) .nirs4all_json(as.list(x)))))
  made <- lapply(rows$datasets, function(batch) .nirs4all_points(model, batch))
  list(scenario = scenario, points = made[[1L]], calibration = if (length(made) > 1L) made[[2L]])
}

#' Calibrate the prediction intervals of a model
#'
#' The labelled rows must be new for the model. The intervals of new samples then hold the measured value with the
#' requested frequency, when these samples come from the same population.
#' @param model A result of [nirs4all_run()], session, transfer, `.n4a` file, fitted `lm`, `ranger` or `plsr`, or a function
#'   of a matrix. A function can also name `sample_ids`, `numbered_rows`, `groups` and `metadata`. Return a vector,
#'   a matrix of targets, or `list(values = probabilities, classes = names)` with a column per class.
#'   Fit a `ranger` classifier with `probability = TRUE`. Core selects the rows before prediction.
#'   Unnamed rows have numbers within this dataset. Scans of one sample give one calibration score.
#' @param data The rows to calibrate with, and their target.
#' @param coverages One coverage or several, as `0.9`.
#' @param unit A metadata column of a unit larger than the sample, as the plot, when the rows of one unit are not
#'   independent. Each unit gives one score. By default the `repetition` of `data`.
#' @param group_by Metadata columns whose values have their own intervals.
#' @param multi_target_policy `"marginal"` promises the coverage for each target alone, and `"joint_max"` for all targets of a
#'   sample together.
#' @param small_sample_policy `"error"`, or `"unbounded"` for infinite intervals when there are too few units.
#' @param training_ids Names of the samples that trained a model fitted outside a recipe.
#' @param training_unit_ids The units of the training, when the model does not know them.
#' @param selector Conditions on partition, sample or metadata as in [nirs4all_rows()].
#' @param archive A new `.n4a` file for the model and its calibration, when `model` is a `.n4a` file.
#' @return The calibration, for [nirs4all_predict_calibrated()]. `guarantee` is `"invalidated"` when some of its samples trained
#'   or chose the model.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(300), 30)
#' y <- X[, 1] - X[, 2]
#' result <- nirs4all_run(list(list(model = nirs4all_operator("stats::lm"))), list(X = X, y = y))
#' X_new <- matrix(rnorm(200), 20)
#' new <- list(X = X_new, y = X_new[, 1] - X_new[, 2], sample_ids = 101:120)
#' calibration <- nirs4all_calibrate(result, new, coverages = 0.8)
#' prediction <- nirs4all_predict(result, X)
#' nirs4all_predict_calibrated(calibration, prediction)$intervals
#' }
#' @export
nirs4all_calibrate <- function(model, data, coverages = 0.9, unit = NULL, group_by = NULL, multi_target_policy = "marginal",
                               small_sample_policy = "error", training_ids = NULL, training_unit_ids = NULL, selector = NULL, archive = NULL) {
  data <- .nirs4all_as_dataset(data)
  options <- .nirs4all_json(.nirs4all_calibration_options(
    coverages, multi_target_policy, small_sample_policy, unit, group_by, training_unit_ids, training_ids))
  if (is.null(archive) && .nirs4all_foreign(model)) {
    points <- .nirs4all_case(model, data, selector)$points
    return(.nirs4all_warn(.nirs4all_call("calibrate", .nirs4all_ask("audit"),
      .nirs4all_object(options = options, dataset = data$record, repetition = data$repetition, points = .nirs4all_json(points)))))
  }
  .nirs4all_on_dataset("calibrate", if (is.null(archive)) .nirs4all_as_model(model) else model, data, selector,
    list(options = options, repetition = data$repetition), archive)
}

# The rows of a matrix as lists of numbers.
.nirs4all_rows <- function(values, what, ids = NULL) {
  values <- .nirs4all_numbers(values, what)
  .nirs4all_check_row_names(values, ids, what)
  if (is.list(values) && !is.data.frame(values)) values <- unlist(values)
  values <- as.matrix(values)
  if (!is.numeric(values) || !nrow(values) || !all(is.finite(values))) stop(what, " must hold finite numeric values", call. = FALSE)
  lapply(seq_len(nrow(values)), function(i) as.list(unname(values[i, ])))
}

# One entry per row in every column. Repeated scans of a sample repeat its ID.
.nirs4all_conformal_rows <- function(y_pred, sample_ids, y_true = NULL, classes = NULL, unit_ids = NULL, groups = NULL,
                                     origin_ids = NULL, augmented = NULL) {
  n <- NROW(y_pred)
  names_of <- function(ids, label) if (!is.null(ids)) as.list(.nirs4all_id_strings(ids, n, label, unique = FALSE))
  cells <- function(values, label) if (is.numeric(values) && !is.object(values)) as.list(unname(values)) else names_of(values, label)
  ids <- names_of(sample_ids, "sample_ids")
  rows <- list(sample_ids = ids, predictions = .nirs4all_rows(y_pred, "y_pred", unlist(ids)),
               unit_ids = names_of(unit_ids, "unit_ids"), origin_ids = names_of(origin_ids, "origin_ids"))
  if (!is.null(y_true)) rows$truth <- if (is.null(classes)) .nirs4all_rows(y_true, "y_true", unlist(ids)) else
    lapply(cells(if (is.null(dim(y_true))) y_true else y_true[, 1L], "y_true"), list)
  if (!is.null(augmented)) rows$augmented <- as.list(as.logical(augmented))
  if (length(groups)) rows$groups <- Map(cells, as.list(groups), names(groups))
  rows[!vapply(rows, is.null, logical(1))]
}

#' Calibrate from the predictions of any model
#'
#' [nirs4all_calibrate()] predicts for you. These functions take the held-out predictions of any model.
#' @param y_true,y_pred The measured and the predicted values. For classes, the class of each row and the probability of each class.
#' @param sample_ids The names of the rows. Repeated scans of a sample repeat its name.
#' @param coverages,multi_target_policy,small_sample_policy See [nirs4all_calibrate()].
#' @param unit,unit_ids The name of a unit larger than the sample, and the unit of each row.
#' @param groups,group_by Named columns, one value for each row, and the names of those with their own intervals.
#' @param classes The classes, in the order of the columns of `y_pred`.
#' @param origin_ids,augmented For rows made from others: the name of their origin, and whether each row is one.
#' @param training_ids,training_unit_ids The samples and the units of the training, to check the guarantee.
#' @param given_ids Names supplied after the prediction.
#' @param row_identity The `row_identity` of the result of [nirs4all_predict()]. It tells rows without names from the calibration rows.
#' @param model,archive The `.n4a` file of the model, and a new one that also holds the calibration.
#' @param calibration What a function of this page or [nirs4all_calibrate()] returned, or the `.n4a` file that holds it.
#' @return The calibration, or its intervals or sets of classes for each row in `results`.
#' @export
nirs4all_calibrate_predictions <- function(y_true, y_pred, sample_ids, coverages = 0.9, multi_target_policy = "marginal",
                                           small_sample_policy = "error", unit = NULL, unit_ids = NULL, group_by = NULL,
                                           groups = NULL, classes = NULL, origin_ids = NULL, augmented = NULL,
                                           training_ids = NULL, training_unit_ids = NULL, row_identity = NULL, model = NULL, archive = NULL) {
  options <- .nirs4all_calibration_options(coverages, multi_target_policy, small_sample_policy, unit, group_by, training_unit_ids, training_ids)
  options$classes <- if (is.numeric(classes)) as.list(classes) else as.list(as.character(classes))
  rows <- .nirs4all_conformal_rows(y_pred, sample_ids, y_true, classes, unit_ids, groups, origin_ids, augmented)
  rows$row_identity <- row_identity
  .nirs4all_warn(.nirs4all_call("calibrate_predictions",
    list(archive = if (!is.null(model)) normalizePath(model, mustWork = TRUE), destination = .nirs4all_full_path(archive)),
    list(rows = rows, options = options)))
}

#' @rdname nirs4all_calibrate_predictions
#' @export
nirs4all_apply_calibration <- function(calibration, y_pred, sample_ids, y_true = NULL, unit_ids = NULL, groups = NULL,
                                       origin_ids = NULL, row_identity = NULL, given_ids = NULL) {
  if (!is.null(given_ids)) given_ids <- .nirs4all_id_strings(given_ids, NROW(y_pred))
  if (is.null(sample_ids)) {
    if (is.null(given_ids)) stop("give `sample_ids`, the names of the new samples", call. = FALSE)
    sample_ids <- given_ids
    given_ids <- NULL
  }
  stored <- .nirs4all_is_path(calibration)
  classes <- if (!stored && length(calibration$options$classes)) calibration$options$classes
  if (stored && !is.numeric(y_true)) classes <- y_true
  rows <- .nirs4all_conformal_rows(y_pred, sample_ids, y_true, classes, unit_ids, groups, origin_ids)
  rows$row_identity <- row_identity
  .nirs4all_call("apply_calibration", list(archive = if (stored) normalizePath(calibration, mustWork = TRUE)),
    .nirs4all_object(rows = .nirs4all_json(rows), given_ids = .nirs4all_maybe(.nirs4all_names(given_ids)),
                     calibration = if (!stored) .nirs4all_untouched(calibration)))
}

#' Prediction intervals of new samples
#' @param calibration What [nirs4all_calibrate()] returned, or the `.n4a` file that holds it.
#' @param prediction The result of [nirs4all_predict()] for the new samples, or the predicted values.
#' @param sample_ids The names of the samples, when `prediction` has none. They must not be calibration samples.
#' @param unit_ids The unit of each row, when the calibration has a `unit`.
#' @param groups The columns of `group_by`, when the calibration has some.
#' @param y_true The measured values, in the order of the predictions.
#' @return `nirs4all_predict_calibrated()`: the prediction with `intervals`, a data frame with one row for each sample, target and
#'   coverage. `nirs4all_conformal_metrics()`: the coverage and the width of these intervals, one result for each coverage.
#' @export
nirs4all_predict_calibrated <- function(calibration, prediction, sample_ids = NULL, unit_ids = NULL, groups = NULL) {
  if (!inherits(prediction, "nirs4all_prediction")) prediction <- structure(list(y_pred = prediction), class = "nirs4all_prediction")
  applied <- nirs4all_apply_calibration(calibration, prediction$y_pred, prediction$sample_ids, given_ids = sample_ids, unit_ids = unit_ids, groups = groups,
                                        row_identity = prediction$row_identity)
  if (length(applied$classes)) stop("this calibration gives sets of classes: use nirs4all_apply_calibration()", call. = FALSE)
  limit <- function(value, missing) if (is.null(value)) missing else value
  prediction$sample_ids <- ids <- as.character(unlist(applied$sample_ids))
  prediction$row_identity <- applied$row_identity
  prediction$intervals <- do.call(rbind, lapply(applied$results, function(result) do.call(rbind, lapply(seq_along(result$columns), function(i) {
    cells <- lapply(result$cells, `[[`, i)
    data.frame(sample_id = ids, target = result$columns[[i]] + 1L, coverage = result$coverage,
               lower = vapply(cells, function(cell) limit(cell$lower, -Inf), 0), upper = vapply(cells, function(cell) limit(cell$upper, Inf), 0))
  }))))
  prediction$calibration <- calibration
  prediction
}

#' @rdname nirs4all_predict_calibrated
#' @export
nirs4all_conformal_metrics <- function(prediction, y_true, sample_ids = NULL, unit_ids = NULL, groups = NULL) {
  if (is.null(prediction$calibration)) stop("this prediction has no calibration: use the result of nirs4all_predict_calibrated()", call. = FALSE)
  applied <- nirs4all_apply_calibration(prediction$calibration, prediction$y_pred, prediction$sample_ids, given_ids = sample_ids,
                                        y_true = y_true, unit_ids = unit_ids, groups = groups, row_identity = prediction$row_identity)
  lapply(applied$results, function(result) result[names(result) != "cells"])
}

# The members of a robustness request that say how the errors are read.
.nirs4all_audit_members <- function(calibration, slice_by, training_ids) {
  made <- is.list(calibration) && !is.null(calibration$data)
  data <- if (made) .nirs4all_as_dataset(calibration$data)
  plan <- if (made) .nirs4all_object(dataset = data$record, repetition = data$repetition, selector = .nirs4all_maybe(calibration$selector, .nirs4all_json),
    options = .nirs4all_json(do.call(.nirs4all_calibration_options, calibration[setdiff(names(calibration), c("data", "selector"))])))
  list(slice_by = .nirs4all_json(as.list(slice_by)), training_ids = .nirs4all_maybe(.nirs4all_names(training_ids)), calibration = plan,
       calibrated = if (!is.null(calibration) && !made) .nirs4all_untouched(calibration))
}

#' The errors of a model after each change of the spectra
#' @param model A result of [nirs4all_run()], session, transfer, `.n4a` file, fitted `lm`, `ranger` or `plsr`, or a function
#'   of a matrix. A function can also name `sample_ids`, `numbered_rows`, `groups` and `metadata`. Return a vector,
#'   a matrix of targets, or `list(values = probabilities, classes = names)` with a column per class.
#'   Fit a `ranger` classifier with `probability = TRUE`. Core selects the rows before prediction.
#'   Unnamed rows have numbers within this dataset. Scans of one sample give one calibration score.
#' @param data Labelled rows that did not train the model.
#' @param scenarios A list of changes, as `list(kind = "spectral_noise", severity = 0.1, random_state = 1)`. The kinds are `spectral_noise`,
#'   `spectral_offset`, `spectral_slope`, `spectral_scale` and `spectral_shift`. `list(operator = list(class = "n4m:augmentation...", params = ...))`
#'   names any other augmentation of Methods.
#' @param mode `"clean_frozen"` keeps the model and its calibration. `"matched_recalibration"` calibrates again on changed
#'   spectra. `"structural_refit"` trains the recipe again on `training` after the change.
#' @param slice_by Metadata columns whose values have their own results.
#' @param calibration What [nirs4all_calibrate()] returned, or a list with `data`, labelled rows, and the options of that function.
#' @param training Labelled rows to train again.
#' @param training_ids The samples of the training, when the model does not know them.
#' @param selector Conditions on partition, sample or metadata as in [nirs4all_rows()].
#' @param sources The names of the sources to change. By default all of them.
#' @param random_state Seed for changes that do not specify their own.
#' @param operands Inputs of the steps, for a structural refit.
#' @param report A report.
#' @return The report: `reference`, for the unchanged spectra, and `scenarios`, each with `metrics`, `conformal` and `slices`.
#'   `nirs4all_robustness_rows()` gives it as a data frame.
#' @export
nirs4all_robustness <- function(model, data, scenarios = list(), mode = "clean_frozen", slice_by = NULL, calibration = NULL,
                                training = NULL, training_ids = NULL, selector = NULL, sources = NULL, operands = NULL, random_state = 0) {
  if (.nirs4all_foreign(model)) {
    if (!is.null(training) || !is.null(operands) || mode == "structural_refit") stop("structural_refit needs a model of a run", call. = FALSE)
    data <- .nirs4all_as_dataset(data)
    if (is.list(calibration) && !is.null(calibration$data)) calibration$data <- .nirs4all_as_dataset(calibration$data)
    reference <- .nirs4all_case(model, data, selector, calibration = calibration)
    cases <- lapply(scenarios, function(change) .nirs4all_case(model, data, selector, change, sources,
      if (mode == "matched_recalibration") calibration, random_state))
    return(.nirs4all_warn(.nirs4all_call("robustness_report", list(methods_library = .nirs4all_library()), do.call(.nirs4all_object, c(
      list(dataset = data$record, random_state = .nirs4all_json(random_state), mode = .nirs4all_quote(mode), reference = .nirs4all_json(reference), scenarios = .nirs4all_json(unname(cases))),
      .nirs4all_audit_members(calibration, slice_by, training_ids))))))
  }
  .nirs4all_on_dataset("robustness", model, data, selector, c(
    list(mode = .nirs4all_quote(mode), random_state = .nirs4all_json(random_state), scenarios = .nirs4all_json(unname(scenarios)), sources = .nirs4all_maybe(sources, function(names) .nirs4all_json(as.list(names))),
         operands = .nirs4all_maybe(operands), training = .nirs4all_maybe(training, .nirs4all_dataset_text)),
    .nirs4all_audit_members(calibration, slice_by, training_ids)))
}

#' @rdname nirs4all_robustness
#' @export
nirs4all_robustness_rows <- function(report) {
  rows <- .nirs4all_call("robustness_rows", list(format = "json"), .nirs4all_untouched(report))$rows
  columns <- unique(unlist(lapply(rows, names)))
  as.data.frame(stats::setNames(lapply(columns, function(column) unlist(lapply(rows, function(row)
    if (is.null(row[[column]])) NA else if (is.list(row[[column]])) .nirs4all_json(row[[column]]) else row[[column]]))), columns))
}

#' The robustness of a model outside a recipe
#'
#' Change the spectra with `nirs4all_change_spectra()`, predict them with your model, and give the predictions to
#' `nirs4all_robustness_report()`.
#' @param datasets A list of datasets.
#' @param scenario One change of [nirs4all_robustness()].
#' @param data The labelled rows of the report.
#' @param reference The predictions of the unchanged rows: `list(points = list(sample_ids =, values =))`, and `calibration` with the
#'   same fields for the rows of a calibration. Classes add `classes`, and `values` has their probabilities.
#' @param scenarios The same for each change, with the change in `scenario`.
#' @param mode,selector,slice_by,calibration,training_ids,sources See [nirs4all_robustness()].
#' @return The changed datasets, or the report.
#' @export
nirs4all_robustness_report <- function(data, reference, scenarios, mode = "clean_frozen", selector = NULL, slice_by = NULL,
                                       calibration = NULL, training_ids = NULL) {
  points <- function(part) if (!is.null(part)) {
    part$sample_ids <- as.list(as.character(part$sample_ids))
    part$values <- .nirs4all_rows(part$values, "values")
    if (!is.null(part$classes)) part$classes <- as.list(part$classes)
    part
  }
  case <- function(case) Filter(Negate(is.null), list(scenario = case$scenario, points = points(case$points), calibration = points(case$calibration)))
  .nirs4all_warn(.nirs4all_call("robustness_report", list(methods_library = .nirs4all_library()), do.call(.nirs4all_object, c(
    list(dataset = .nirs4all_dataset_text(data), selector = .nirs4all_maybe(selector, .nirs4all_json), mode = .nirs4all_quote(mode),
         reference = .nirs4all_json(case(reference)), scenarios = .nirs4all_json(lapply(scenarios, case))),
    .nirs4all_audit_members(calibration, slice_by, training_ids)))))
}

#' @rdname nirs4all_robustness_report
#' @export
nirs4all_change_spectra <- function(datasets, scenario, sources = NULL)
  .nirs4all_call("change_spectra", list(methods_library = .nirs4all_library()), .nirs4all_object(
    datasets = .nirs4all_list(vapply(datasets, .nirs4all_dataset_text, "")), scenario = .nirs4all_json(scenario),
    sources = .nirs4all_maybe(sources, function(names) .nirs4all_json(as.list(names)))))$datasets

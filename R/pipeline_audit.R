# Intervals and robustness of the model of `nirs4all_run_pipeline()`. Core predicts, changes
# the spectra and measures the errors.

.nirs4all_known_ids <- function(ids) if (!is.null(ids)) as.list(as.character(ids))

.nirs4all_calibration_options <- function(coverages = 0.9, multi_target_policy = "marginal",
    small_sample_policy = "error", unit = NULL, group_by = NULL, training_unit_ids = NULL)
  list(coverages = as.list(unname(as.numeric(coverages))), multi_target_policy = multi_target_policy,
       small_sample_policy = small_sample_policy, unit = unit, group_by = as.list(group_by),
       training_unit_ids = .nirs4all_known_ids(training_unit_ids))

.nirs4all_dataset_json <- function(dataset) .nirs4all_json(.nirs4all_pipeline_dataset(dataset))

.nirs4all_calibration_json <- function(calibration) {
  text <- attr(calibration, "native_json")
  if (is.null(text)) stop("calibration must be the untouched result of the function that made it", call. = FALSE)
  text
}

.nirs4all_on_dataset <- function(command, model, data, partition, methods_library, cli, members, destination = NULL) {
  source <- .nirs4all_model_source(model, methods_library, cli)
  if (!is.null(destination) && is.null(source$flags$archive))
    stop("write the model to a .n4a file with nirs4all_pipeline_export(), and give this file as the model", call. = FALSE)
  .nirs4all_warn(.nirs4all_workflow_native_call(command,
    c(source$flags, list(destination = destination, run_id = .nirs4all_run_id("audit"))),
    .nirs4all_pipeline_record(paste0("{", source$member, '"dataset":', .nirs4all_dataset_json(data),
      .nirs4all_members(partition = if (!is.null(partition)) .nirs4all_text_json(partition)), members, "}")), source$cli))
}

#' Calibrate the intervals or class sets of a model on a labelled dataset that it never saw
nirs4all_calibrate_pipeline <- function(model, data, coverages = 0.9, multi_target_policy = "marginal",
    small_sample_policy = "error", unit = NULL, group_by = NULL, partition = NULL,
    training_unit_ids = NULL, archive = NULL, methods_library = NULL, cli = NULL) {
  options <- .nirs4all_calibration_options(coverages, multi_target_policy, small_sample_policy, unit, group_by,
                                           training_unit_ids)
  .nirs4all_on_dataset("conformal-pipeline", model, data, partition, methods_library, cli,
                       .nirs4all_members(options = .nirs4all_json(options)), archive)
}

#' Intervals or class sets of the predictions of a model
nirs4all_predict_intervals <- function(model, data, calibration = NULL, partition = NULL,
    methods_library = NULL, cli = NULL)
  .nirs4all_on_dataset("conformal-pipeline", model, data, partition, methods_library, cli,
    .nirs4all_members(calibration = if (!is.null(calibration)) .nirs4all_calibration_json(calibration)))

# The members of a robustness request that say how the errors are read.
.nirs4all_audit_members <- function(calibration, slice_by, training_ids) {
  made <- is.list(calibration) && !is.null(calibration$dataset)
  plan <- if (made) paste0('{"dataset":', .nirs4all_dataset_json(calibration$dataset),
    .nirs4all_members(partition = if (!is.null(calibration$partition)) .nirs4all_text_json(calibration$partition),
      options = .nirs4all_json(do.call(.nirs4all_calibration_options,
        calibration[setdiff(names(calibration), c("dataset", "partition"))]))), "}")
  .nirs4all_members(slice_by = .nirs4all_json(as.list(slice_by)),
    training_ids = .nirs4all_maybe_json(.nirs4all_known_ids(training_ids)), calibration = plan,
    calibrated = if (!is.null(calibration) && !made) .nirs4all_calibration_json(calibration))
}

#' Errors of a model on a dataset, as it is and after each change of its spectra
nirs4all_pipeline_robustness <- function(model, data, scenarios, mode = "clean_frozen", partition = NULL,
    slice_by = NULL, calibration = NULL, training = NULL, sources = NULL, training_ids = NULL,
    operands = NULL, methods_library = NULL, cli = NULL)
  .nirs4all_on_dataset("robustness-pipeline", model, data, partition, methods_library, cli, paste0(
    .nirs4all_members(mode = .nirs4all_text_json(mode), scenarios = .nirs4all_json(scenarios),
      sources = if (!is.null(sources)) .nirs4all_json(as.list(sources)),
      operands = .nirs4all_maybe_json(operands),
      training = if (!is.null(training)) .nirs4all_dataset_json(training)),
    .nirs4all_audit_members(calibration, slice_by, training_ids)))

#' The datasets after one change of their spectra
nirs4all_change_spectra <- function(datasets, scenario, sources = NULL,
    methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  texts <- vapply(datasets, .nirs4all_dataset_json, character(1))
  .nirs4all_workflow_native_call("robustness-datasets", list(methods_library = methods_library),
    .nirs4all_pipeline_record(paste0('{"datasets":[', paste(texts, collapse = ","), "]", .nirs4all_members(
      scenario = .nirs4all_json(scenario), sources = if (!is.null(sources)) .nirs4all_json(as.list(sources))),
      "}")), cli)$datasets
}

.nirs4all_audit_points <- function(case) {
  points <- function(part) if (!is.null(part)) {
    part$sample_ids <- as.list(as.character(part$sample_ids))
    part$values <- .nirs4all_uncertainty_rows(part$values, what = "values")
    if (!is.null(part$classes)) part$classes <- as.list(part$classes)
    part
  }
  Filter(Negate(is.null), list(scenario = case$scenario, points = points(case$points),
                               calibration = points(case$calibration)))
}

#' The robustness report of a model outside a recipe, from its predictions
nirs4all_robustness_report <- function(data, reference, scenarios, mode = "clean_frozen", partition = NULL,
    slice_by = NULL, calibration = NULL, training_ids = NULL,
    methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH")),
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"))
  .nirs4all_warn(.nirs4all_workflow_native_call("robustness-predictions", list(methods_library = methods_library),
    .nirs4all_pipeline_record(paste0('{"dataset":', .nirs4all_dataset_json(data),
      .nirs4all_members(partition = if (!is.null(partition)) .nirs4all_text_json(partition), mode = .nirs4all_text_json(mode),
        reference = .nirs4all_json(.nirs4all_audit_points(reference)),
        scenarios = .nirs4all_json(lapply(scenarios, .nirs4all_audit_points))),
      .nirs4all_audit_members(calibration, slice_by, training_ids), "}")), cli))

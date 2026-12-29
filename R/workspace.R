# Workspaces, experiments, charts and runtimes. Core reads and writes all of them.

#' The workspace that the runs use
#'
#' A run is saved only when there is one: the package writes in no folder that you did not name.
#' @param path A folder, or `NULL` for none. The environment variable `NIRS4ALL_WORKSPACE` has the same effect.
#' @return The folder that you set, or `NULL`.
#' @export
nirs4all_get_active_workspace <- function() {
  path <- Sys.getenv("NIRS4ALL_WORKSPACE")
  if (nzchar(path)) .nirs4all_full_path(path)
}

#' @rdname nirs4all_get_active_workspace
#' @export
nirs4all_set_active_workspace <- function(path = NULL) {
  if (is.null(path)) Sys.unsetenv("NIRS4ALL_WORKSPACE") else Sys.setenv(NIRS4ALL_WORKSPACE = .nirs4all_full_path(path))
  invisible(nirs4all_get_active_workspace())
}

#' Open, create and use a workspace
#'
#' A workspace is a folder that keeps runs, models, recipes, calibrations and reports. Python, R, Octave and
#' JavaScript read the same one.
#' @param path The folder for its latest state, or an opened workspace for its revision. Reopen after a write.
#' @param project_id The name of a new workspace.
#' @param archive A file that the operation `pack` wrote.
#' @param operation The operation of Core: `find_runs` (`dataset`), `import_experiment` (`artifact`), `export_model` (`run_id`,
#'   `destination`), `remove_run` (`run_id`, `expected_revision`), `merge` (`source`), `backup` and `pack` (`destination`), `save_recipe`, `read_recipe` and
#'   `remove_recipe` (`recipe_id`), `find_recipes`, `read_record` and `read_records` (`profile`), `query_score_summaries` (`run_id`), and
#'   the others of `nirs4all_command("workspace-capabilities")`.
#' @param ... The fields of the operation. `expected_revision` refuses a workspace that changed since an answer:
#'   `attr(answer, "revision")` has the revision.
#' @param read_only Open the workspace without the right to change it.
#' @return `nirs4all_workspace()`: the answer of Core. The others: the workspace, for [nirs4all_results()], which ranks all its runs
#'   together, and [nirs4all_model()].
#' @examples
#' \dontrun{
#' workspace <- nirs4all_create_workspace(tempfile("workspace-"))
#' X <- matrix(rnorm(300), 30)
#' y <- X[, 1] - X[, 2]
#' result <- nirs4all_run(list(list(model = nirs4all_operator("stats::lm"))), list(X = X, y = y), workspace_path = workspace$path)
#' workspace <- nirs4all_open_workspace(workspace$path)
#' nirs4all_workspace(workspace, "find_runs")
#' nirs4all_results(workspace, "top", n = 5)
#' }
#' @export
nirs4all_workspace <- function(path, operation, ..., read_only = FALSE) {
  fields <- list(...)
  if (inherits(path, "nirs4all_workspace")) {
    pins <- .nirs4all_pins(path)
    fields <- c(fields, pins[setdiff(names(pins), names(fields))])
    path <- path$path
  }
  pins <- intersect(names(fields), c("opened_revision", "expected_revision", "expected_workspace_id", "at_revision"))
  for (name in intersect(names(fields), c("destination", "source", "artifact", "archive"))) fields[[name]] <- .nirs4all_full_path(fields[[name]])
  if (!is.null(fields$pipeline)) fields$pipeline <- .nirs4all_write(fields$pipeline)
  request <- c(list(schema = "nirs4all.native-workspace.v1", read_only = read_only,
                    operation = c(list(name = operation), fields[setdiff(names(fields), pins)])), fields[pins])
  # Only the operations that predict need the library of Methods.
  options <- list(workspace = .nirs4all_full_path(path), methods_library = .nirs4all_library(needed = FALSE))
  answer <- .nirs4all_call("workspace", options, request)
  if (is.list(answer$result)) structure(answer$result, revision = answer$revision, workspace_id = answer$workspace_id) else answer$result
}

#' @rdname nirs4all_workspace
#' @export
nirs4all_open_workspace <- function(path) {
  path <- normalizePath(path, mustWork = TRUE)
  view <- nirs4all_workspace(path, "list", verify_objects = TRUE, read_only = TRUE)
  unread <- view$unsupported
  if (length(unread)) warning("the workspace holds entries of another version of nirs4all that cannot be read: ",
    paste(vapply(unread, function(entry) paste(unlist(entry), collapse = " "), ""), collapse = "; "), call. = FALSE)
  structure(list(path = path, workspace_id = attr(view, "workspace_id"), revision = attr(view, "revision")), class = "nirs4all_workspace")
}

#' @rdname nirs4all_workspace
#' @export
nirs4all_create_workspace <- function(path, project_id = "workspace") {
  nirs4all_workspace(path, "create", project_id = project_id)
  nirs4all_open_workspace(path)
}

#' @rdname nirs4all_workspace
#' @export
nirs4all_import_workspace <- function(archive, path) {
  nirs4all_workspace(path, "unpack", archive = archive)
  nirs4all_open_workspace(path)
}

#' @export
print.nirs4all_workspace <- function(x, ...) {
  cat("<workspace ", x$path, ">\n", sep = "")
  invisible(x)
}

.nirs4all_pins <- function(path) {
  if (inherits(path, "nirs4all_workspace")) list(expected_workspace_id = path$workspace_id, opened_revision = path$revision)
}

# The results of every finished run of a workspace.
.nirs4all_stored_results <- function(workspace) {
  attr(.nirs4all_call("workspace-results", list(workspace = workspace$path), .nirs4all_pins(workspace)), "native_json")
}

.nirs4all_save_record <- function(path, profile, result, name, metadata, record_id) {
  pins <- .nirs4all_pins(path)
  if (!is.null(pins)) path <- path$path
  options <- list(workspace = .nirs4all_full_path(path))
  input <- .nirs4all_object(workspace = .nirs4all_maybe(pins), record_id = .nirs4all_maybe(record_id, .nirs4all_quote), name = .nirs4all_quote(name),
                            metadata = if (length(metadata)) .nirs4all_json(metadata),
                            result = .nirs4all_untouched(result))
  .nirs4all_call(if (profile == "conformal") "save_workspace_calibrated_result" else "save_workspace_robustness_report", options, input)$record_id
}

.nirs4all_load_record <- function(path, profile, record_id) {
  pins <- .nirs4all_pins(path)
  if (!is.null(pins)) path <- path$path
  .nirs4all_call(if (profile == "conformal") "load_workspace_calibrated_result" else "load_workspace_robustness_report", list(workspace = .nirs4all_full_path(path), record_id = record_id), pins)
}

#' Keep calibrations and robustness reports in a workspace
#' @param workspace_path A workspace, or its folder, which is made when it does not exist.
#' @param calibration What [nirs4all_calibrate()] returned.
#' @param report What [nirs4all_robustness()] returned.
#' @param name,metadata A name, and a list of what you want to keep with it.
#' @param conformal_id,robustness_id The identifier. By default a new one.
#' @return The identifier, or the result that it names.
#' @export
nirs4all_save_workspace_calibrated_result <- function(workspace_path, calibration, name = "", conformal_id = NULL, metadata = NULL)
  .nirs4all_save_record(workspace_path, "conformal", calibration, name, metadata, conformal_id)

#' @rdname nirs4all_save_workspace_calibrated_result
#' @export
nirs4all_load_workspace_calibrated_result <- function(workspace_path, conformal_id)
  .nirs4all_load_record(workspace_path, "conformal", conformal_id)

#' @rdname nirs4all_save_workspace_calibrated_result
#' @export
nirs4all_save_workspace_robustness_report <- function(workspace_path, report, name = "", robustness_id = NULL, metadata = NULL)
  .nirs4all_save_record(workspace_path, "robustness", report, name, metadata, robustness_id)

#' @rdname nirs4all_save_workspace_calibrated_result
#' @export
nirs4all_load_workspace_robustness_report <- function(workspace_path, robustness_id)
  .nirs4all_load_record(workspace_path, "robustness", robustness_id)

#' Save the results of a run in a folder, and open it
#' @param object The result of [nirs4all_run()], or a folder with the results of DAG-ML.
#' @param destination,path The folder of the experiment. A new one for `nirs4all_save_experiment()`.
#' @param model_archive For a folder of DAG-ML: the `.n4a` file of its model.
#' @return The experiment, for [nirs4all_results()]: `score_set`, `predictions`, and `model`, the path of its `.n4a` file or `NULL`.
#' @export
nirs4all_save_experiment <- function(object, destination, model_archive = NULL) {
  destination <- .nirs4all_full_path(destination)
  if (.nirs4all_is_path(object)) .nirs4all_call("save_experiment", list(
    input = normalizePath(object, mustWork = TRUE), destination = destination, archive = .nirs4all_full_path(model_archive))) else
    .nirs4all_call("save_experiment", list(destination = destination), .nirs4all_as_model(object)$native_json)
  nirs4all_open_experiment(destination)
}

#' @rdname nirs4all_save_experiment
#' @export
nirs4all_open_experiment <- function(path) {
  path <- normalizePath(path, mustWork = TRUE)
  native <- .nirs4all_call("open_experiment", list(input = path))
  model <- file.path(path, "model.n4a")
  structure(c(unclass(native), list(path = path, model = if (file.exists(model)) model)),
            class = "nirs4all_experiment", native_json = attr(native, "native_json"))
}

#' Compare datasets before and after each preprocessing
#'
#' Keep samples in the same order within each dataset. An improvement is the fraction
#' of the raw distance removed. A zero raw distance has no improvement.
#' @param raw A named list of matrices, one per dataset.
#' @param preprocessed A named list with one such list per preprocessing.
#' @param components Number of principal components to compare.
#' @param neighbors Neighbours for trustworthiness. Each matrix needs more than twice as many rows.
#' @param metric Rank by mean `centroid_improvement` or `spread_improvement`.
#' @return A list with `measures`, `distances`, `planes`, `pairs` and `summary` (means and sample
#'   deviations). Pass it to [nirs4all_chart()] for `preprocessing_planes`, `preprocessing_measures` or `dataset_distances`.
#' @examples
#' \dontrun{
#' a <- matrix(rnorm(120), 30)
#' raw <- list(A = a, B = a + 2)
#' answer <- nirs4all_compare_preprocessings(raw, list(half = lapply(raw, function(x) x / 2)))
#' answer$summary
#' nirs4all_chart("dataset_distances", answer)
#' }
#' @export
nirs4all_compare_preprocessings <- function(raw, preprocessed, components = 10L, neighbors = 10L, metric = "centroid_improvement") {
  entries <- function(sets) lapply(names(sets), function(name) list(name, sets[[name]]))
  request <- list(raw = entries(raw), preprocessed = entries(lapply(preprocessed, entries)),
                  components = components, neighbors = neighbors, metric = metric)
  .nirs4all_call("compare_preprocessings", list(methods_library = .nirs4all_library()), request)
}

#' Draw a chart
#'
#' Core computes and draws the charts of all languages.
#' @param name The chart: `observed_predicted`, `residuals`, `top_models`, `confusion_matrix`, `score_heatmap`, `score_distribution`, `candlestick`,
#'   `branch_summary`, `pipeline_diagram`, `spectra`, `spectral_distribution`, `folds`, `targets` or `exclusion_chart`; or the description of a chart.
#' @param result The result of [nirs4all_run()], an experiment or [nirs4all_compare_preprocessings()].
#' @param dataset A dataset, for a chart of the data; or the name of the one to show.
#' @param file The picture to write: `.png`, `.svg` or another format of Core.
#' @param pipeline For `folds`: the recipe, to see the folds of its run on `dataset` before training.
#' @param random_state The random state of that run.
#' @param renderer A host operator name or a function of one description returning a ggplot or a list with `format` and `content`.
#' @param ... Join scans with `by_repetition`, `repetition_method` and `repetition_exclude_outliers` as in
#'   [nirs4all_results()]. In a heatmap, `aggregate` combines scores in each cell.
#' @return The path of the picture, or without `file` the description of the chart: its numbers, for your own drawing.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(300), 30)
#' y <- X[, 1] - X[, 2]
#' result <- nirs4all_run(list(list(model = nirs4all_operator("stats::lm"))), list(X = X, y = y))
#' nirs4all_chart("observed_predicted", result, file = tempfile(fileext = ".png"))
#' }
#' @export
nirs4all_chart <- function(name, result = NULL, dataset = NULL, file = NULL, pipeline = NULL, random_state = NULL, ..., renderer = NULL) {
  renderer <- .nirs4all_write(renderer, "renderer")
  if (is.list(name)) {
    if (!is.null(renderer)) name$renderer <- renderer
    request <- if (!is.null(renderer) || is.null(attr(name, "native_json"))) .nirs4all_json(name) else attr(name, "native_json")
  } else {
    options <- list(...)
    options$renderer <- renderer
    if (!is.null(pipeline)) options$pipeline <- .nirs4all_recipe(pipeline)
    options$random_state <- random_state
    data <- if (.nirs4all_is_path(dataset) && !startsWith(trimws(dataset), "{")) .nirs4all_quote(dataset) else
      .nirs4all_maybe(dataset, function(data) do.call(.nirs4all_object, .nirs4all_dataset_members(data)))
    if (!is.null(result) && is.null(attr(result, "native_json"))) result <- .nirs4all_as_model(result)
    request <- .nirs4all_object(chart = .nirs4all_quote(name), options = if (length(options)) .nirs4all_json(options) else "{}",
      result = .nirs4all_maybe(result, nirs4all_native_json), dataset = data)
  }
  .nirs4all_picture(request, file)
}

.nirs4all_picture <- function(request, file) {
  flags <- list(methods_library = .nirs4all_library())
  if (is.null(file)) return(.nirs4all_call("chart", flags, request))
  .nirs4all_call("chart", c(flags, format = tolower(tools::file_ext(file))), request, file)
}

# The pictures of the chart steps of a run, in its own folder.
.nirs4all_draw <- function(answer, workspace) {
  if (is.null(workspace) || !length(answer$charts)) return(NULL)
  folder <- file.path(workspace, "charts", gsub(":", "-", answer$results$manifest$run_id, fixed = TRUE))
  dir.create(folder, recursive = TRUE, showWarnings = FALSE)
  vapply(seq_along(answer$charts), function(i) {
    step <- answer$charts[[i]]
    path <- file.path(folder, sprintf("%02d_%s.png", i, step$keyword))
    .nirs4all_call("chart", list(destination = path), step$description)
  }, "")
}

#' Prepare and check the runtimes of other languages
#'
#' A recipe with Python or R operators needs the libraries that trained it. These functions make an installation from
#' local files, and check one before a training. None of them uses the network.
#' @param requirements,lock,request,training_request The records that Core documents, as lists, as JSON text, or for
#'   `training_request` as a file.
#' @param python,uv,wheelhouse The Python program, the program `uv`, and the folder of wheels.
#' @param bundle The folder of an R distribution.
#' @param destination The new installation.
#' @param restore_inventory_sha256 The digest of the installation that is made again.
#' @param workspace The folder of the workspace with the run.
#' @return The answer of Core.
#' @name nirs4all_runtimes
NULL

#' @rdname nirs4all_runtimes
#' @export
nirs4all_resolve_python_runtime <- function(requirements, python, uv, wheelhouse)
  .nirs4all_call("resolve_python_runtime", list(python = python, uv = uv, wheelhouse = wheelhouse), requirements)

#' @rdname nirs4all_runtimes
#' @export
nirs4all_resolve_r_runtime <- function(requirements, bundle) .nirs4all_call("resolve_r_runtime", list(bundle = bundle), requirements)

#' @rdname nirs4all_runtimes
#' @export
nirs4all_prepare_python_runtime <- function(lock, destination, python, uv, wheelhouse, restore_inventory_sha256 = NULL)
  .nirs4all_call("prepare_python_runtime", list(destination = destination, python = python, uv = uv, wheelhouse = wheelhouse,
                                                restore_inventory_sha256 = restore_inventory_sha256), lock)

#' @rdname nirs4all_runtimes
#' @export
nirs4all_prepare_r_runtime <- function(lock, destination, bundle, restore_inventory_sha256 = NULL)
  .nirs4all_call("prepare_r_runtime", list(destination = destination, bundle = bundle, restore_inventory_sha256 = restore_inventory_sha256), lock)

#' @rdname nirs4all_runtimes
#' @export
nirs4all_restore_runtimes <- function(workspace, request, destination)
  .nirs4all_call("restore_runtimes", list(workspace = workspace, destination = destination), request)

#' @rdname nirs4all_runtimes
#' @export
nirs4all_bind_training_runtimes <- function(training_request, request)
  .nirs4all_call("bind_training_runtimes", list(training_request = training_request), request)

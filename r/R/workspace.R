# Workspaces and charts. Core reads and writes all of them.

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
#' A workspace is a folder that keeps runs, models, recipes, predictions, calibrations and reports. Python, R, Octave and
#' JavaScript read the same one. Its methods change it and read it; `nirs4all_workspace()` gives the other operations of Core.
#'
#' @section Fields:
#' `path`, `workspace_id`, and `revision`, the state that the object reads. The methods that write read the new state after it. When another
#' program changed the workspace, they refuse: open it again.
#'
#' @section Methods:
#' * `results(run = NULL, dataset = NULL, status = NULL, project = NULL, started = NULL)`: the [results][nirs4all_results] of the runs with
#'   these values. `started` takes limits, as `list(min = "2027-01-01")`.
#' * `add(results, project = NULL)`: keeps results, or a folder of `results$save()`. The answer is the ids of the runs.
#' * `remove_run(run)`, and `remove_predictions(run, models, dry_run = FALSE)`, which removes the predictions and the files of models but not
#'   their scores, and counts the bytes.
#' * `set_project(run, project)`, `projects()` and `rename_project(project, name)`.
#' * `save_predictions(predictions, name, metadata = NULL)`, `load_predictions(name)` and `saved_predictions()`, for the
#'   [predictions][nirs4all_predictions] of new samples.
#' * `save_recipe(name, recipe, ...)`, with `recipe = NULL` for the one of the run `from_run`, whose answer is the id of the recipe,
#'   `recipe(recipe_id)`, `remove_recipe(recipe_id)` and
#'   `find_recipes(category = NULL, tags = NULL, text = NULL)`. The options are `category`, `description`, `tags`, `from_run` and `replace`.
#' * `record(profile, record_id)` and `records(profile, offset = 0, limit = NULL)`: the other records, by their profile. Calibrations
#'   have `"nirs4all.python.conformal-result.v1"` and reports `"nirs4all.python.robustness-result.v1"`, in every language.
#' * `merge(source, dataset = NULL)`: copies what another workspace has and this one does not.
#' * `backup(path)` copies the workspace to a new folder, and `export(path)` writes it in one file for `nirs4all_import_workspace()`.
#' * `index()`: all the entries. `close()` does nothing more in R: no file stays open.
#' @param path The folder for its latest state, or an opened workspace for its revision. Reopen after a write.
#' @param name The name of a new workspace.
#' @param archive A file that `export()` wrote.
#' @param operation The operation of Core: `nirs4all_command("workspace-capabilities")` lists them.
#' @param ... The fields of the operation, such as `dataset`, a [nirs4all_dataset()], for `register_dataset`. `path` is the new
#'   folder of `backup` and the new file of `pack`. `expected_revision` refuses a workspace that changed since an answer:
#'   `attr(answer, "revision")` has the revision.
#' @param read_only Open the workspace without the right to change it.
#' @return `nirs4all_workspace()`: the answer of Core. The others: the workspace.
#' @examples
#' \dontrun{
#' workspace <- nirs4all_create_workspace(tempfile("workspace-"))
#' X <- matrix(rnorm(300), 30)
#' y <- X[, 1] - X[, 2]
#' result <- nirs4all_run(list(list(model = nirs4all_operator("stats::lm"))), list(X = X, y = y))
#' workspace$add(result, project = "trial")
#' workspace$projects()
#' workspace$results(project = "trial")$models$top(5)$table()
#' nirs4all_workspace(workspace, "find_runs")
#' }
#' @export
nirs4all_workspace <- function(path, operation, ..., read_only = FALSE) {
  fields <- list(...)
  # In nirs4all_workspace(workspace, "backup", path = "copy"), R takes `path` for the first argument of this function.
  if (length(fields) && !nzchar(c(names(fields), "")[[1L]])) {
    fields <- c(list(path = path), fields[-1L])
    named <- "operation" %in% names(sys.call())
    path <- if (named) ..1 else operation
    if (!named) operation <- ..1
  }
  if (inherits(path, "nirs4all_workspace")) {
    pins <- list(expected_workspace_id = path$workspace_id, opened_revision = path$revision)
    fields <- c(fields, pins[setdiff(names(pins), names(fields))])
    path <- path$path
  }
  pins <- intersect(names(fields), c("opened_revision", "expected_revision", "expected_workspace_id", "at_revision"))
  for (name in intersect(names(fields), c("path", "destination", "source", "archive", "results", "predictions", "artifact"))) fields[[name]] <- .nirs4all_full_path(fields[[name]])
  # `$` would also find `recipe_id`.
  if (!is.null(fields[["recipe"]])) fields$recipe <- .nirs4all_write(fields[["recipe"]])
  data <- if (inherits(fields[["dataset"]], "nirs4all_dataset")) list(fields[["dataset"]])
  if (!is.null(data)) fields$dataset <- list(frame = 0L)
  request <- c(list(schema = "nirs4all.native-workspace.v1", read_only = read_only,
                    operation = c(list(name = operation), fields[setdiff(names(fields), pins)])), fields[pins])
  # Only the operations that predict need the library of Methods.
  options <- list(workspace = .nirs4all_full_path(path), methods_library = .nirs4all_library(needed = FALSE))
  answer <- .nirs4all_call("workspace", options, request, data = data)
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
  .nirs4all_opened(path, attr(view, "workspace_id"), attr(view, "revision"))
}

#' @rdname nirs4all_workspace
#' @export
nirs4all_create_workspace <- function(path, name = "workspace") {
  nirs4all_workspace(path, "create", project_id = name)
  nirs4all_open_workspace(path)
}

#' @rdname nirs4all_workspace
#' @export
nirs4all_import_workspace <- function(archive, path) {
  nirs4all_workspace(path, "unpack", archive = archive)
  nirs4all_open_workspace(path)
}

# The object of a workspace. Every call reads or changes the state `revision`, and a write gives the next one.
.nirs4all_opened <- function(path, workspace_id, revision) {
  call <- function(operation, ...) {
    answer <- .nirs4all_call("workspace", list(workspace = path, methods_library = .nirs4all_library(needed = FALSE)), list(
      schema = "nirs4all.native-workspace.v1", operation = .nirs4all_given(name = operation, ...), expected_workspace_id = workspace_id,
      opened_revision = revision))
    revision <<- answer$revision
    assign("revision", revision, envir = .nirs4all_own(self)$known)
    answer$result
  }
  pins <- function() list(expected_workspace_id = workspace_id, at_revision = revision)
  place <- function(...) .nirs4all_place(workspace = path, pins = pins(), ...)
  silent <- function(...) {
    call(...)
    invisible()
  }
  methods <- list(
    results = function(run = NULL, dataset = NULL, status = NULL, project = NULL, started = NULL) {
      filter <- .nirs4all_given(run = run, dataset = dataset, status = status, project = project, started = if (!is.null(started)) as.list(started))
      .nirs4all_results(place(filter = if (length(filter)) filter))
    },
    add = function(results, project = NULL) {
      own <- inherits(results, "nirs4all_results")
      folders <- if (own) .nirs4all_on_disk(.nirs4all_own(results)$place())$paths else .nirs4all_full_path(results)
      unlist(lapply(folders, function(folder) vapply(call("add", results = folder, project = project)$runs, `[[`, "", "run_id")))
    },
    remove_run = function(run) silent("remove_run", run = run),
    remove_predictions = function(run, models, dry_run = FALSE) call("remove_predictions", run = run, models = as.list(models), dry_run = dry_run),
    set_project = function(run, project) silent("set_project", run = run, project = project),
    projects = function() .nirs4all_lines(call("projects")),
    rename_project = function(project, name) silent("rename_project", project = project, new_name = name),
    save_predictions = function(predictions, name, metadata = NULL) {
      given <- .nirs4all_predictions_folder(predictions)
      if (is.list(given$at)) stop("a workspace already keeps these predictions: give those of nirs4all_predict() or nirs4all_predictions()", call. = FALSE)
      silent("save_predictions", predictions = given$at, saved_as = name, metadata = if (length(metadata)) .nirs4all_record(metadata))
    },
    load_predictions = function(name) .nirs4all_predictions(place(saved = name)),
    saved_predictions = function() .nirs4all_lines(call("saved_predictions")),
    save_recipe = function(name, recipe, ...) {
      options <- list(...)
      if (!is.null(options$tags)) options$tags <- as.list(options$tags)
      do.call(call, c(list("save_recipe", recipe_id = name, recipe = if (!is.null(recipe)) .nirs4all_decode(.nirs4all_recipe(recipe))), options))$recipe_id
    },
    recipe = function(recipe_id) call("read_recipe", recipe_id = recipe_id),
    find_recipes = function(category = NULL, tags = NULL, text = NULL)
      .nirs4all_lines(call("find_recipes", category = category, tags = if (!is.null(tags)) as.list(tags), text = text)),
    remove_recipe = function(recipe_id) silent("remove_recipe", recipe_id = recipe_id),
    record = function(profile, record_id) call("read_record", profile = profile, record_id = record_id),
    records = function(profile, offset = 0, limit = NULL) call("read_records", profile = profile, offset = offset, limit = limit),
    merge = function(source, dataset = NULL)
      call("merge", source = if (inherits(source, "nirs4all_workspace")) source$path else .nirs4all_full_path(source), dataset = dataset),
    backup = function(path) {
      call("backup", path = .nirs4all_full_path(path))
      invisible(path)
    },
    export = function(path) {
      call("pack", path = .nirs4all_full_path(path))
      invisible(path)
    },
    index = function() call("list"),
    close = function() invisible())
  self <- .nirs4all_new("workspace", list(path = function() path, workspace_id = function() workspace_id, revision = function() revision), methods)
  self
}

#' @export
format.nirs4all_workspace <- function(x, ...) paste0("<workspace ", x$path, ">")

# A list of records as a data frame. A field that holds several values is text.
.nirs4all_lines <- function(records) {
  columns <- unique(unlist(lapply(records, names)))
  cell <- function(value) if (is.null(value)) NA else if (is.list(value)) .nirs4all_json(value) else value
  as.data.frame(stats::setNames(lapply(columns, function(column) unlist(lapply(records, function(record) cell(record[[column]])))), columns),
                check.names = FALSE)
}

.nirs4all_pins <- function(path) {
  if (inherits(path, "nirs4all_workspace")) list(expected_workspace_id = path$workspace_id, opened_revision = path$revision)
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

#' Draw a chart of a dataset, of a recipe or of an explanation
#'
#' Core computes and draws the charts of all languages. The charts of results are their method `chart`, see [nirs4all_models].
#' @param name The chart: `spectra`, `spectral_distribution`, `folds`, `targets` or `pipeline_diagram` of a dataset;
#'   `exclusion_chart` of a dataset and of the results that left rows out; `spectral`, `beeswarm` or
#'   `waterfall` of an explanation; those of [nirs4all_compare_preprocessings()]. Or the description of a chart.
#' @param explanation The result of [nirs4all_explain()] or of [nirs4all_compare_preprocessings()].
#' @param dataset A dataset.
#' @param results For `exclusion_chart`: the [results][nirs4all_results] of a run on `dataset`.
#' @param file The picture to write: `.png`, `.svg` or another format of Core.
#' @param pipeline For `folds`: the recipe, to see the folds of its run on `dataset` before training.
#' @param random_state The random state of that run.
#' @param renderer A host operator name or a function of one description returning a ggplot or a list with `format` and `content`.
#' @param ... The options of the chart.
#' @return The path of the picture, or without `file` the description of the chart: its numbers, for your own drawing.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(300), 30)
#' data <- nirs4all_dataset(X, X[, 1] - X[, 2])
#' nirs4all_chart("spectra", dataset = data, file = tempfile(fileext = ".png"))
#' result <- nirs4all_run(list(list(model = nirs4all_operator("stats::lm"))), data)
#' result$best$chart("measured_predicted", tempfile(fileext = ".png"))
#' }
#' @export
nirs4all_chart <- function(name, explanation = NULL, dataset = NULL, results = NULL, file = NULL, pipeline = NULL, random_state = NULL, ...,
                           renderer = NULL) {
  renderer <- .nirs4all_write(renderer, "renderer")
  data <- if (!is.null(dataset)) list(.nirs4all_as_dataset(dataset))
  if (is.list(name)) {
    if (!is.null(renderer)) name$renderer <- renderer
    request <- if (!is.null(renderer) || is.null(attr(name, "native_json"))) .nirs4all_json(name) else attr(name, "native_json")
  } else {
    options <- list(...)
    options$renderer <- renderer
    if (!is.null(pipeline)) options$pipeline <- .nirs4all_recipe(pipeline)
    options$random_state <- random_state
    # Core reads the results of one folder.
    shown <- if (!is.null(results)) .nirs4all_together(.nirs4all_own(results)$place())
    request <- .nirs4all_object(chart = .nirs4all_quote(name), options = if (length(options)) .nirs4all_json(options) else "{}",
      result = .nirs4all_maybe(explanation, nirs4all_native_json),
      results = .nirs4all_maybe(shown$path, .nirs4all_quote), dataset = if (!is.null(data)) .nirs4all_frames(1L))
  }
  flags <- list(methods_library = .nirs4all_library())
  if (!is.null(file)) flags$format <- .nirs4all_format(file)
  .nirs4all_call("chart", flags, request, file, data = data)
}

# The pictures of the chart steps of each run, in its own folder.
.nirs4all_draw <- function(runs, workspace) {
  if (is.null(workspace)) return(NULL)
  unlist(lapply(runs, function(run) {
    folder <- file.path(workspace, "charts", gsub(":", "-", run$run, fixed = TRUE))
    dir.create(folder, recursive = TRUE, showWarnings = FALSE)
    vapply(seq_along(run$charts), function(i) {
      step <- run$charts[[i]]
      .nirs4all_call("chart", list(destination = file.path(folder, sprintf("%02d_%s.png", i, step$keyword))), step$description)[[1L]]
    }, "")
  }))
}

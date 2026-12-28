#' Train a recipe on a dataset
#'
#' Core makes the folds, trains each variant of the recipe, chooses the best one on the validation rows,
#' trains the final model on all the training rows, and scores it on the test rows.
#' @param pipeline The recipe: a list of steps (see [nirs4all_operator()]), a list with these steps under `pipeline`, or
#'   the path of a JSON or YAML file or its JSON text. A list of recipes runs each of them on each dataset.
#' @param dataset The data: `list(X = X, y = y)` with the arguments of [nirs4all_dataset()], its result, a file,
#'   or the record of IO. An unnamed list gives several datasets.
#' @param name A name for the recipe in the results.
#' @param session A [nirs4all_session()], whose options apply unless they are given here.
#' @param workspace_path The folder of the workspace that keeps the scores, the predictions and the models. By default the active
#'   one, that you set with [nirs4all_set_active_workspace()]. Without one, the run writes nothing: the result has all of it.
#' @param save_artifacts `FALSE` keeps nothing in the workspace.
#' @param save_charts Draw the chart steps of the recipe, in `charts/` of the workspace.
#' @param random_state The seed. By default the one of the recipe, or else one that Core sets.
#'   `result$run$random_state` has it, and the model file too.
#' @param refit `TRUE` trains the final model on all the training rows, `list(top_k = 3)` one for each of the three best variants,
#'   and `FALSE` none. By default what the recipe says, or `TRUE`.
#' @param selection The score of the validation rows that chooses the variant, as `list(metric = "r2")`. By default
#'   `rmse`, or `balanced_accuracy` for classes.
#' @param tuning A search of the parameters of named steps, with `space`, `metric`, `n_trials` and its other options.
#'   `storage`, a folder, keeps the trials, and `resume = TRUE` goes on with them. `progress_callback`, a function, receives
#'   `list(checkpoint =)` after each trial, with all the finished ones in `checkpoint$trials`: when it returns `FALSE`, the search
#'   stops. The trial that runs at this moment is not kept. `score_data`, a dataset, has the rows that score the trials in
#'   the place of folds, and `calibration_data` those that calibrate their intervals: no model learns from them.
#' @param n_jobs How many folds train at the same time, and -1 for one per processor. The scores do not depend on it.
#' @param checkpoint A file that keeps each finished fold. The same call with the same file goes on after a stop.
#' @param prediction_names Names of the unscored outputs of one fixed model, for each dataset.
#' @param source_id The name of the one source to read. By default a recipe reads every source.
#' @param progress A function that receives each finished task as a list: its step in `node_id`, `phase`, `variant_id`, `fold_id`,
#'   and `folds_done` of `folds_total`. An error of this function stops the run.
#' @param results_path A folder that gets one folder with the scores, the predictions and the model of each run.
#' @return The result: [nirs4all_results()] reads its scores, [nirs4all_predict()] predicts with its model and
#'   [nirs4all_export()] writes it to a file. `run` has the seeds, the searches, the notices and the libraries. For several
#'   recipes or datasets, `failed` has those that did not run.
#' @examples
#' \dontrun{
#' set.seed(1)
#' X <- matrix(rnorm(600), 30)
#' y <- X[, 1] - X[, 2]
#' recipe <- list(
#'   n4m::n4m_snv(),
#'   list(split = "n4m:splitters.spxy_fold", params = list(n_splits = 3)),
#'   list(model = n4m::n4m_pls_regression(n_components = 5L)))
#' result <- nirs4all_run(recipe, list(X = X, y = y))
#' result
#' nirs4all_predict(result, X[1:3, ])$y_pred
#' }
#' @export
nirs4all_run <- function(pipeline, dataset, name = "", session = NULL, save_artifacts = TRUE, workspace_path = NULL,
                         save_charts = TRUE, random_state = NULL, refit = TRUE, selection = NULL, tuning = NULL,
                         n_jobs = NULL, checkpoint = NULL, results_path = NULL, progress = NULL, source_id = NULL, prediction_names = NULL) {
  if (!is.null(session)) for (option in setdiff(names(session$options), names(match.call()))) assign(option, session$options[[option]])
  callback <- tuning[["progress_callback"]]
  for (given in list(progress, callback)) if (!is.null(given) && !is.function(given)) stop("`progress` and `progress_callback` are functions", call. = FALSE)
  if (!is.null(callback)) tuning$progress_callback <- NULL
  follow <- c(if (!is.null(progress)) list(task = progress), if (!is.null(callback)) list(trials = function(found) callback(list(checkpoint = found))))
  apart <- lapply(tuning[intersect(c("score_data", "calibration_data"), names(tuning))], .nirs4all_dataset_text)
  if (length(apart)) tuning[names(apart)] <- NULL
  if (!is.null(tuning$storage)) tuning$storage <- .nirs4all_full_path(tuning$storage)
  recipes <- if (is.null(tuning) && .nirs4all_are_recipes(pipeline)) as.list(pipeline) else list(pipeline)
  datasets <- if (.nirs4all_are_datasets(dataset)) as.list(dataset) else list(dataset)
  recipes <- lapply(recipes, .nirs4all_recipe)
  write <- function(value) .nirs4all_json(.nirs4all_write(value))
  beside <- list(prediction_names = .nirs4all_maybe(prediction_names, function(names) .nirs4all_quote(as.list(names))),
                 name = .nirs4all_quote(name), random_state = .nirs4all_maybe(random_state, write), refit = if (!missing(refit)) if (is.null(refit)) "false" else write(refit),
                 selection = .nirs4all_maybe(selection, write), tuning = .nirs4all_maybe(tuning, write))
  items <- lapply(datasets, .nirs4all_dataset_members)
  workspace <- if (save_artifacts) if (is.null(workspace_path)) nirs4all_get_active_workspace() else .nirs4all_full_path(workspace_path)
  path <- function(value) .nirs4all_maybe(.nirs4all_full_path(value), .nirs4all_quote)
  charts <- if (save_charts && !is.null(workspace)) "true" else "false"
  computing <- list(n_jobs = .nirs4all_maybe(n_jobs), checkpoint = path(checkpoint), workspace = path(workspace),
                    results_path = path(results_path))
  single <- length(recipes) == 1L && length(items) == 1L
  members <- function(item) c(item, apart, list(charts = charts))
  request <- c(if (single) c(members(items[[1L]]), list(pipeline = recipes[[1L]])) else
    list(datasets = .nirs4all_list(lapply(items, function(item) do.call(.nirs4all_object, members(item)))), pipelines = .nirs4all_list(recipes)),
    beside, computing)
  answer <- .nirs4all_call("run", list(source_id = source_id, methods_library = .nirs4all_library(), run_id = .nirs4all_run_id("pipeline")),
                           do.call(.nirs4all_object, request), follow = follow)
  result <- if (single) .nirs4all_run_of(answer) else .nirs4all_runs_of(answer)
  # The run is complete without its pictures.
  draw <- function(run) tryCatch(.nirs4all_draw(run, workspace), error = function(error) {
    warning("The charts are not written: ", conditionMessage(error), call. = FALSE)
    NULL
  })
  drawn <- lapply(if (single) list(answer) else answer$runs, draw)
  result$charts <- unlist(drawn)
  if (!is.null(session)) session$model <- result
  result
}

.nirs4all_list <- function(texts) paste0("[", paste(texts, collapse = ","), "]")

.nirs4all_are_recipes <- function(value) {
  if (is.character(value)) return(length(value) > 1L)
  if (!is.list(value) || !length(value) || !is.null(names(value))) return(FALSE)
  all(vapply(value, function(item) !.nirs4all_is_step(item) &&
    (.nirs4all_is_path(item) || is.list(item) && (is.null(names(item)) || any(c("pipeline", "steps", "schema", "dsl", "candidates", "bases") %in% names(item)))),
    logical(1)))
}

.nirs4all_are_datasets <- function(value) is.character(value) && length(value) > 1L ||
  is.list(value) && !is.object(value) && is.null(names(value)) && length(value) > 0L

# The record of one run. `run` has what Core says of it: warnings, notices, seeds, searches and operators.
.nirs4all_run_of <- function(answer) structure(list(
  native_json = attr(answer, "native_json"), run_id = answer$results$manifest$run_id, config = answer$config,
  outcome = answer$training_outcome, run = answer$results$manifest$run, blocks = answer$blocks), class = "nirs4all_run")

.nirs4all_runs_of <- function(answer) structure(list(
  native_json = attr(answer, "native_json"),
  run_ids = unlist(lapply(answer$runs, function(run) run$results$manifest$run_id)),
  blocks = lapply(answer$runs, `[[`, "blocks"),
  failed = answer$failed, warnings = as.character(unlist(answer$warnings))), class = "nirs4all_runs")

#' A recipe with its options and its last model
#'
#' [nirs4all_run()], [nirs4all_retrain()] and the other functions take a session. A run of the session keeps its
#' model there, and [nirs4all_predict()] and [nirs4all_export()] use it.
#' @param pipeline The recipe.
#' @param name The name of the recipe.
#' @param ... Options of [nirs4all_run()], which apply to each run of the session.
#' @param path A `.n4a` file. It can hold R objects, which run code: open only a file that you trust.
#' @return The session. `session$run(dataset)` trains its recipe, and `session$model` is the last model.
#' @examples
#' \dontrun{
#' session <- nirs4all_session(list(n4m::n4m_pls_regression(n_components = 3L)), n_jobs = 4)
#' X <- matrix(rnorm(300), 30)
#' session$run(list(X = X, y = X[, 1] - X[, 2]))
#' nirs4all_predict(session, X)
#' }
#' @export
nirs4all_session <- function(pipeline = NULL, name = "", ...) {
  options <- list(...)
  wrong <- setdiff(names(options), setdiff(names(formals(nirs4all_run)), c("pipeline", "dataset", "session")))
  if (length(wrong)) stop("nirs4all_run() has no option `", wrong[[1L]], "`", call. = FALSE)
  session <- new.env(parent = emptyenv())
  session$model <- NULL
  session$pipeline <- pipeline
  session$options <- c(list(name = name), options)
  session$run <- function(dataset, ...) {
    if (is.null(session$pipeline)) stop("this session has no recipe: give one to nirs4all_session()", call. = FALSE)
    nirs4all_run(session$pipeline, dataset, session = session, ...)
  }
  structure(session, class = "nirs4all_session")
}

#' @rdname nirs4all_session
#' @export
nirs4all_load_session <- function(path) {
  session <- nirs4all_session()
  session$model <- nirs4all_load_model(path)
  session
}

#' @export
print.nirs4all_session <- function(x, ...) {
  cat("<session ", x$options$name, if (is.null(x$model)) ": no model yet>" else ": trained>", "\n", sep = "")
  invisible(x)
}

# The scores ------------------------------------------------------------------------------------

.nirs4all_result_numbers <- function(values) vapply(values, function(value) if (is.null(value)) NA_real_ else as.numeric(value), 0)

.nirs4all_param_numbers <- function(value) {
  if (!is.list(value)) return(value)
  if (identical(names(value), "float") && is.character(value$float) && value$float %in% c("nan", "inf", "-inf"))
    return(as.numeric(value$float))
  lapply(value, .nirs4all_param_numbers)
}

# The arrays of a row, by samples and targets or classes. A row without a target has NA.
.nirs4all_result_row <- function(row) {
  if (!is.list(row)) return(row)
  for (name in intersect(c("y_true", "y_pred", "y_proba"), names(row))) {
    values <- .nirs4all_result_numbers(row[[name]])
    if (name == "y_true" && !is.null(row$y_true_mask)) values[!unlist(row$y_true_mask)] <- NA_real_
    shape <- unlist(row[[paste0(name, "_shape")]])
    if (length(shape) == 2L && (shape[[2L]] > 1L || name == "y_proba"))
      values <- matrix(values, shape[[1L]], shape[[2L]], byrow = TRUE)
    row[[name]] <- values
  }
  if (!is.null(row$best_params)) row$best_params <- .nirs4all_param_numbers(row$best_params)
  if (!is.null(row$weights)) row$weights <- unlist(row$weights)
  row
}

#' The scores and the predictions of a run
#' @param object The result of [nirs4all_run()], an experiment of [nirs4all_open_experiment()], or a workspace.
#' @param what What to read:
#'   * `"best"`: `final`, the final model that cross-validation chose, and `cv`, the best model in cross-validation. The test
#'     scores take no part.
#'   * `"top"`: the best rows, by the validation score. Its options are `n`, `metric`, `partition`, `scope` (`"cv"`, `"folds"` or
#'     `"refit"`), `ascending`, `group_by`, `aggregated`, `aggregate`, `filters` and `arrays`.
#'   * `"query"`: the rows that have each value of `filters`, as `list(partition = "test")`.
#'   * `"report"`: one row for each model. With `naming = "ml"`, the scores have the names of machine learning.
#'   * `"models"`: for each model name, its row in cross-validation and the one of its final model.
#'   * `"compare"`: for each pair of `rows`, their scores on the samples that both predict, their `difference` and which one is `better`.
#'     `rows` is a list of filters that each name one row, as `list(list(branch_name = "snv"), list(branch_name = "msc"))`. The other
#'     options are `metric`, `partition` and `aggregate`.
#'   * `"summary"`: the mean, the spread and the number of the scores of each group of rows, the best mean first. `by` names the
#'     fields that make a group, by default `"branch_name"`. The other options are `metrics`, `partition`, `scope` and `filters`.
#'   * `"classes"`: the classes of the final model, in the order of its probabilities. `"steps"`: its steps before the models.
#'   * `"notes"`: the `warnings`, and in `notices` what Core set for you. `"validate"`: scores that are no numbers.
#' @param ... The options of this reading.
#' @return A list of rows. A row has the names of its model and dataset, its `scores`, and `sample_ids`, `y_true` and `y_pred`.
#'   In the row of the weighted mean of the folds, `weights` has the weight of each fold.
#'   `as.data.frame(result)` is the report as a table.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(300), 30)
#' y <- X[, 1] - X[, 2]
#' result <- nirs4all_run(list(list(model = nirs4all_operator("stats::lm"))), list(X = X, y = y))
#' nirs4all_results(result, "best")
#' nirs4all_results(result, "top", n = 3, group_by = "dataset")
#' }
#' @export
nirs4all_results <- function(object, what = c("top", "best", "query", "report", "models", "compare", "summary",
                                             "classes", "steps", "notes", "validate"), ...) {
  what <- match.arg(what)
  if (inherits(object, "nirs4all_session")) object <- object$model
  request <- c(list(name = what), list(...))
  for (name in intersect(c("group_by", "by", "metrics", "rows"), names(request))) request[[name]] <- as.list(request[[name]])
  request <- request[!vapply(request, is.null, logical(1))]
  if (what %in% c("top", "query") && is.null(request$arrays)) request$arrays <- TRUE
  read <- list(request = .nirs4all_json(request))
  if (inherits(object, c("nirs4all_run", "nirs4all_runs"))) read$model <- object$native_json else
    if (inherits(object, "nirs4all_experiment")) read$results <- .nirs4all_list(nirs4all_native_json(object)) else
    if (inherits(object, "nirs4all_workspace")) read$results <- .nirs4all_stored_results(object) else
    stop("object must be the result of nirs4all_run(), an experiment or a workspace", call. = FALSE)
  rows <- .nirs4all_call("results", record = do.call(.nirs4all_object, read))$rows
  switch(what,
    best = lapply(rows[[1L]], .nirs4all_result_row),
    notes = list(warnings = as.character(unlist(rows[[1L]]$warnings)), notices = as.character(unlist(rows[[1L]]$notices)),
                 failed = rows[[1L]]$failed),
    validate = rows[[1L]],
    classes = unlist(rows[[1L]]$classes),
    models = lapply(rows, function(entry) {
      for (part in c("cv_entry", "final_entry")) entry[part] <- list(.nirs4all_result_row(entry[[part]]))
      entry
    }),
    lapply(rows, .nirs4all_result_row))
}

#' @export
as.data.frame.nirs4all_run <- function(x, ...) {
  rows <- lapply(nirs4all_results(x, "report"), function(row) {
    names <- row$names
    row <- row[vapply(row, function(value) is.atomic(value) && length(value) == 1L, logical(1))]
    names(row) <- vapply(names(row), function(name) if (is.null(names[[name]])) name else names[[name]], "")
    row
  })
  columns <- unique(unlist(lapply(rows, names)))
  table <- lapply(columns, function(column) unlist(lapply(rows, function(row) if (is.null(row[[column]])) NA else row[[column]])))
  data.frame(stats::setNames(table, columns), check.names = FALSE)
}

#' @export
as.data.frame.nirs4all_runs <- as.data.frame.nirs4all_run

#' @export
print.nirs4all_run <- function(x, ...) {
  if (!is.null(x$blocks)) {
    cat("<the data after the steps of a recipe without a model>\n")
    return(invisible(x))
  }
  table <- as.data.frame(x)
  # Each row has these texts, which are the same for the whole table.
  told <- intersect(c("rank_notice", "rank_warning"), names(table))
  print(table[setdiff(names(table), told)])
  notes <- c(if (length(x$failed)) paste(length(x$failed), "recipes failed"), unlist(x[["run"]]$notices),
             unlist(lapply(table[told], unique)))
  if (length(notes)) cat(paste0("- ", notes, "\n"), sep = "")
  invisible(x)
}

#' @export
print.nirs4all_runs <- print.nirs4all_run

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
#' @param keep_predictions Which predictions the results keep. `"default"`: those of the validation and test rows, and of the
#'   training rows for the final models. `"all"`: also of the training rows of each fold. `"scores"`: of the final models alone, with
#'   the scores of all.
#' @param keep_models `"refits"` keeps the final models. `"all"` also keeps the fitted models of their folds, for the `predictor` of
#'   [nirs4all_predict()], or those of the chosen model with `refit = FALSE`.
#' @param verbose 1 prints the results at the end, and 0 nothing.
#' @param save_charts Draw the chart steps of the recipe, in `charts/` of the workspace.
#' @param random_state The seed. By default the one of the recipe, or else one that Core sets.
#'   `result$random_state` has it, and the model file too.
#' @param refit `TRUE` trains the final model on all the training rows, `list(top_k = 3)` one for each of the three best variants,
#'   and `FALSE` none. By default what the recipe says, or `TRUE`.
#' @param selection The score of the validation rows that chooses the variant, as `list(metric = "r2")`. By default
#'   `rmse`, or `balanced_accuracy` for classes. `metric` is also yours, with its `direction`:
#'   `list(metric = function(measured, predicted) max(abs(measured - predicted)), direction = "minimize")`. It is a function, a metric of
#'   `yardstick`, the name of a function as `"package::name"`, or a list with the function in `score` and its `name`. It receives a
#'   vector of numbers, or a factor for classes, and a table for several targets. `refit`, `tuning` and `finetune_params` take it too.
#' @param tuning A search of the parameters of named steps, with `space`, `metric`, `n_trials` and its other options.
#'   `storage`, a folder, keeps the trials, and `resume = TRUE` goes on with them. `progress_callback`, a function, receives
#'   `list(checkpoint =)` after each trial, with all the finished ones in `checkpoint$trials`: when it returns `FALSE`, the search
#'   stops. The trial that runs at this moment is not kept. `score_data`, a dataset, has the rows that score the trials in
#'   the place of folds, and `calibration_data` those that calibrate their intervals: no model learns from them.
#' @param n_jobs How many folds train at the same time, and -1 for one per processor. The scores do not depend on it.
#' @param checkpoint A file that keeps each finished fold. The same call with the same file goes on after a stop.
#' @param test_data A separate dataset of test rows.
#' @param prediction_names Names of the outputs of one fixed model that no target scores, as `"risk"` for a survival model.
#' @param source_id The name of the one source to read. By default a recipe reads every source.
#' @param progress A function that receives each finished task as a list: its step in `node_id`, `phase`, `variant_id`, `fold_id`,
#'   and `folds_done` of `folds_total`. An error of this function stops the run.
#' @param results_path A folder that gets one folder with the scores, the predictions and the model of each run.
#' @return The [results][nirs4all_results]: `result$best` is the chosen model and `result$models` all of them. [nirs4all_predict()]
#'   predicts with it, and [nirs4all_export()] writes it to a file.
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
#' result$best$score("cv.rmse")
#' result$predict(X[1:3, ])$predicted
#' }
#' @export
nirs4all_run <- function(pipeline, dataset, name = "", session = NULL, save_artifacts = TRUE, workspace_path = NULL,
                         save_charts = TRUE, random_state = NULL, refit = TRUE, selection = NULL, tuning = NULL,
                         n_jobs = NULL, checkpoint = NULL, results_path = NULL, progress = NULL, source_id = NULL,
                         prediction_names = NULL, test_data = NULL, keep_predictions = NULL, keep_models = NULL,
                         verbose = 1) {
  if (!is.null(session)) for (option in setdiff(names(session$options), names(match.call()))) assign(option, session$options[[option]])
  callback <- tuning[["progress_callback"]]
  for (given in list(progress, callback)) if (!is.null(given) && !is.function(given)) stop("`progress` and `progress_callback` are functions", call. = FALSE)
  if (!is.null(callback)) tuning$progress_callback <- NULL
  follow <- c(if (!is.null(progress)) list(task = progress), if (!is.null(callback)) list(trials = function(found) callback(list(checkpoint = found))))
  apart <- lapply(tuning[intersect(c("score_data", "calibration_data"), names(tuning))], .nirs4all_as_dataset)
  if (length(apart)) tuning[names(apart)] <- NULL
  if (!is.null(tuning$storage)) tuning$storage <- .nirs4all_full_path(tuning$storage)
  datasets <- if (.nirs4all_are_datasets(dataset)) as.list(dataset) else list(dataset)
  write <- function(value) .nirs4all_json(.nirs4all_write(value))
  beside <- list(prediction_names = .nirs4all_maybe(prediction_names, function(names) .nirs4all_quote(as.list(names))),
                 name = .nirs4all_quote(name), random_state = .nirs4all_maybe(random_state, write), refit = if (!missing(refit)) if (is.null(refit)) "false" else write(refit),
                 selection = .nirs4all_maybe(selection, write), tuning = .nirs4all_maybe(tuning, write),
                 keep_predictions = .nirs4all_maybe(keep_predictions, .nirs4all_quote), keep_models = .nirs4all_maybe(keep_models, .nirs4all_quote))
  datasets <- lapply(unname(datasets), .nirs4all_as_dataset)
  items <- Map(function(data, frame) .nirs4all_object(dataset = frame, operands = .subset2(data, "operands")), datasets, .nirs4all_frames(length(datasets)))
  if (!is.null(test_data)) apart$test_data <- .nirs4all_as_dataset(test_data)
  beside <- c(stats::setNames(as.list(.nirs4all_frames(length(apart), length(datasets))), names(apart)), beside)
  workspace <- if (save_artifacts) if (is.null(workspace_path)) nirs4all_get_active_workspace() else .nirs4all_full_path(workspace_path)
  path <- function(value) .nirs4all_maybe(.nirs4all_full_path(value), .nirs4all_quote)
  computing <- list(n_jobs = .nirs4all_maybe(n_jobs), checkpoint = path(checkpoint), workspace = path(workspace),
                    results_path = path(results_path))
  request <- c(list(datasets = .nirs4all_list(items), pipeline = .nirs4all_recipe(pipeline, run = TRUE), save_charts = write(save_charts)), beside, computing)
  folder <- .nirs4all_temporary()
  answer <- .nirs4all_call("run", list(source_id = source_id, methods_library = .nirs4all_library(), run_id = .nirs4all_run_id("pipeline"),
                                       destination = folder$path), do.call(.nirs4all_object, request), follow = follow,
                           data = c(datasets, apart))
  # The run is complete without its pictures.
  drawn <- tryCatch(.nirs4all_draw(answer$charts, workspace), error = function(error) {
    warning("The charts are not written: ", conditionMessage(error), call. = FALSE)
    NULL
  })
  result <- .nirs4all_results(.nirs4all_place(own = list(folder)), answer$rows, drawn)
  if (!is.null(session)) session$model <- result
  if (verbose < 1) return(result)
  print(result)
}

.nirs4all_list <- function(texts) paste0("[", paste(texts, collapse = ","), "]")

.nirs4all_are_datasets <- function(value) is.character(value) && length(value) > 1L ||
  is.list(value) && !is.object(value) && is.null(names(value)) && length(value) > 0L

#' A recipe with its options and its last model
#'
#' [nirs4all_run()], [nirs4all_retrain()] and the other functions take a session. A run of the session keeps its
#' model there, and [nirs4all_predict()] and [nirs4all_export()] use it.
#' @param pipeline The recipe.
#' @param name The name of the recipe.
#' @param ... Options of [nirs4all_run()], which apply to each run of the session.
#' @param path A `.n4a` file. It can hold R objects, which run code: open only a file that you trust.
#' @return The session. `session$run(dataset)` trains its recipe, and `session$model` has the last [results][nirs4all_results], or the
#'   model of the file.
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

#' The results of a run
#'
#' [nirs4all_run()] gives these results, and `nirs4all_open_results()` reads them again. Core ranks and scores the
#' models; each field is read once, when you ask for it.
#'
#' Results also have the methods of a [model][nirs4all_models]: `predict`, `transform`, `explain`, `retrain`, `calibrate`,
#' `robustness`, `export` and `export_model`. They use the model that `best` predicts with: when its final training failed, the next
#' model that has one.
#'
#' @section Fields:
#' * `models`: all the [models][nirs4all_models], without the base models of a stack.
#' * `best`: the [model][nirs4all_models] that the run chose. Results that were put together have no choice: take
#'   `models$top(1)`.
#' * `runs`, `datasets`, `failures`, `searches`, `choices`, `fold_samples`: data frames. They have a line for each run, each
#'   dataset with its best model, each failure with its reason, each trial of a search, each choice that a method made
#'   inside a fit, and each sample of each fold.
#' * `warnings`, `notices`, `random_state`: what Core told, what it set for you, and the seed of the first run.
#' * `transformed`: the rows after the steps of a recipe without a model, or `NULL`.
#'
#' @section Methods:
#' * `join(others)`: these results with one other, or with a list of them.
#' * `add(predictions, name = NULL, partition = NULL, dataset = NULL, scores = NULL)`: these results with the
#'   [predictions][nirs4all_predictions] of another program, which are joined by the names of the samples, scored, ranked and drawn
#'   as the others. For published scores without predictions, `predictions` is `NULL`, and `scores` is `c(test.rmse = 0.31)`.
#' * `validate(threshold = 0, raise_on_failure = FALSE)`: whether something is missing. `threshold` is the share that you accept.
#' * `text()`: what `print()` shows.
#' * `save(path)`: writes the results and the models in a folder, or in one `.zip` file. An `.html` file is a page to read.
#' * `close()`: removes the temporary folder of the results. R also does it when nothing uses them.
#'
#' `as.data.frame()` gives the usual table of a calibration, as `models$report()`.
#' @param path The folder or the `.zip` file that `save()` wrote, or a `.n4a` file with results.
#' @return The results.
#' @name nirs4all_results
#' @aliases nirs4all_open_results
#' @examples
#' \dontrun{
#' set.seed(1)
#' X <- matrix(rnorm(300), 30)
#' y <- X[, 1] - X[, 2]
#' result <- nirs4all_run(list(list(model = nirs4all_operator("stats::lm"))), list(X = X, y = y))
#' result$best$score("cv.rmse")
#' result$models$top(3)$table()
#' folder <- tempfile("results-")
#' result$save(folder)
#' nirs4all_open_results(folder)$runs
#' }
#' @export
nirs4all_open_results <- function(path) .nirs4all_results(.nirs4all_place(normalizePath(path, mustWork = TRUE)))

# `answer` has the rows after the steps of each recipe without a model: these results have no place. `drawn` names pictures.
.nirs4all_results <- function(place, answer = NULL, drawn = NULL) {
  for (folder in place$own) folder$users <- folder$users + 1L
  recipes <- if (is.null(answer$runs)) list(answer) else answer$runs
  open <- function() if (is.null(place)) stop("these results are closed", call. = FALSE) else place
  read <- function(...) .nirs4all_ask(open(), .nirs4all_given(...))
  table <- function(what) function() .nirs4all_table(read(what = what))
  facts <- NULL
  told <- function(name) {
    if (is.null(facts)) facts <<- if (is.null(answer)) read(what = "facts")$record else list(
      warnings = c(answer$warnings, unlist(lapply(recipes, `[[`, "warnings"))), notices = unlist(lapply(recipes, `[[`, "notices")),
      runs = lapply(recipes, function(recipe) list(random_state = recipe$config$pipeline$generation)))
    facts[[name]]
  }
  best <- function() read(what = "best")$record
  # The model that predicts: Core finds it in one folder.
  at <- function() {
    if (!is.null(answer)) stop("this recipe has no model", call. = FALSE)
    place <- open()
    if (length(place$paths) == 1L && is.null(place$workspace)) return(list(archive = place$paths, kept = place$own))
    chosen <- best()
    model <- chosen$models[[1L]]
    if (!is.null(chosen$effective)) model <- .nirs4all_ask(place, list(what = "models"), list(list(op = "get", models = list(chosen$effective))))$record$models[[1L]]
    .nirs4all_archive(place, model$run, model$id)
  }
  fields <- list(
    models = function() .nirs4all_models(open()),
    best = function() .nirs4all_model(open(), best()$models[[1L]]),
    runs = table("runs"), datasets = table("datasets"), failures = table("failures"), searches = table("searches"),
    choices = table("choices"), fold_samples = table("fold_samples"),
    warnings = function() as.character(unique(unlist(told("warnings")))),
    notices = function() as.character(unique(c(unlist(told("notices")), if (length(drawn)) paste("the chart", drawn)))),
    random_state = function() told("runs")[[1L]]$random_state$seed,
    transformed = function() if (!is.null(answer)) if (is.null(answer$runs)) answer$blocks else lapply(recipes, `[[`, "blocks"))
  methods <- c(list(
    join = function(others) .nirs4all_join(open(), if (inherits(others, "nirs4all_results")) list(others) else others),
    add = function(predictions, name = NULL, partition = NULL, dataset = NULL, scores = NULL) {
      given <- if (is.null(predictions)) .nirs4all_scores_alone(scores) else .nirs4all_predictions_folder(predictions)
      said <- .nirs4all_given(name = name, partition = partition, dataset = dataset, scores = if (!is.null(scores)) as.list(scores))
      place <- .nirs4all_on_disk(open())
      folder <- .nirs4all_temporary()
      .nirs4all_call("add_predictions", list(destination = folder$path), list(results = as.list(place$paths), predictions = given$path,
        said = if (length(said)) said else .nirs4all_empty()))
      .nirs4all_results(.nirs4all_place(place$given, c(place$own, folder)))
    },
    validate = function(threshold = 0, raise_on_failure = FALSE) {
      found <- read(what = "validate", threshold = threshold)$record
      found$checks <- do.call(rbind, lapply(found$checks, as.data.frame))
      found$notes <- as.character(unlist(found$notes))
      if (raise_on_failure && !found$valid) stop(paste(found$checks$message[!found$checks$valid], collapse = "; "), call. = FALSE)
      found
    },
    text = function() if (is.null(answer)) read(what = "text")$text else "the rows after the steps of a recipe without a model: see `transformed`",
    save = function(path) {
      .nirs4all_call("save", list(destination = .nirs4all_full_path(path)), list(results = as.list(.nirs4all_on_disk(open())$paths)))
      invisible(path)
    },
    close = function() {
      for (folder in place$own) {
        folder$users <- folder$users - 1L
        if (folder$users == 0L) unlink(folder$path, recursive = TRUE)
      }
      place <<- NULL
      rm(list = ls(.nirs4all_own(self)$known), envir = .nirs4all_own(self)$known)
      invisible()
    }), .nirs4all_model_methods(function() self))
  self <- .nirs4all_new("results", fields, methods, at = at, place = open)
  self
}

# Several results as one. The runs of a workspace stay there, and those of a second one come in folders.
.nirs4all_join <- function(place, others) {
  for (other in others) {
    if (!inherits(other, "nirs4all_results")) stop("join() takes the results of nirs4all_run() or nirs4all_open_results()", call. = FALSE)
    other <- .nirs4all_own(other)$place()
    if (!is.null(place$workspace) && !is.null(other$workspace)) other <- .nirs4all_on_disk(other)
    stored <- if (is.null(place$workspace)) other else place
    place <- .nirs4all_place(unique(c(place$given, other$given)), unique(c(place$own, other$own)), stored$workspace, stored$filter, stored$pins)
  }
  .nirs4all_results(place)
}

# The scores of a publication, in the form of predictions without rows.
.nirs4all_scores_alone <- function(scores) {
  folder <- .nirs4all_temporary()
  .nirs4all_call("predictions", list(destination = folder$path), .nirs4all_write_frame(list(scores = as.list(scores))))
  folder
}

#' @export
as.data.frame.nirs4all_results <- function(x, ...) x$models$report()

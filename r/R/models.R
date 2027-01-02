#' The models of a run
#'
#' `result$models` is a selection of models. `filter`, `sort`, `top`, `score_on` and `average_scans` give another
#' selection. They compute nothing, and apply in the order of the calls: the best five models of a branch are not those of this
#' branch among the best five. `result$best`, `models$get()` and [nirs4all_load_model()] give one model.
#'
#' `length(models)` counts the models, `models[[1]]` is the first one, and `as.list(models)` has all of them, for a loop.
#' `as.data.frame(models)` is `models$table()`.
#'
#' The name of a score is a partition and a metric, as `cv.rmse`, `test.r2` or `cv_mean.rmse`, the mean of the folds. Without a name,
#' it is the score that chose the model.
#'
#' @section Methods of a selection that give a selection:
#' * `filter(...)`: the models whose fields have these values, as `filter(branch = "snv", n_features = list(max = 50))`. A
#'   condition is a value, several values, a pattern as `"SNV*"`, limits with `min` and `max`, or `NULL` for none. `params`, `choices` and
#'   `scores` take a list by name.
#' * `sort(by = NULL, descending = NULL)`: in the order of a score.
#' * `top(n, by = NULL, each = NULL)`: the `n` best models, or the `n` best for each value of the fields `each`.
#' * `score_on(unit = NULL, target = NULL, output = NULL)`: counts the scores by `"scan"` or by `"sample"`, or on one target.
#' * `average_scans(by = NULL, method = NULL, exclude_outliers = NULL, outlier_level = NULL, weights = NULL)`: joins the
#'   scans of each sample before the scores. `by` names metadata columns, by default the `repetition` of the dataset. `method` is `"mean"`,
#'   `"median"` or `"vote"`, and `weights` the column that says how much each scan counts.
#'
#' @section Methods of a selection that give an answer:
#' * `get(model)`: one model, by its id or its place from 1.
#' * `table(columns = NULL, offset = 0, limit = NULL)`: a line for each model, with the fields and the scores in `columns`.
#' * `predictions(partition = NULL, predictor = NULL)`: the [predictions][nirs4all_predictions] of these models.
#' * `scores(each = NULL)`, `folds()`, `timings()`, `provenance()`, `sample_errors(partition = NULL)`: all the scores, with a line for
#'   each `"target"`, `"class"` or `"fold"`; the folds; the seconds; the origin and the versions; the errors on each sample. By fold, `seed`
#'   is the one that a library received. The provenance has the `operator`, the `language`, the `library`, its `version` and the
#'   `program` of each step that another library ran.
#' * `compare(reference = NULL, score = NULL, test = NULL, adjust = NULL, group = NULL, level = NULL, random_state = NULL)`:
#'   compares the models with one of them, or `"all"` with each other, on the samples that they share. `test` is `"bootstrap"`, `"t"`,
#'   `"wilcoxon"`, `"corrected_t"`, `"mcnemar"` or `"friedman"`.
#' * `summary(each = NULL, scores = NULL, folds = FALSE, level = NULL)`: the number, the mean and the spread of the scores for each
#'   group of models.
#' * `consensus(by = NULL, over = NULL, method = NULL)`: one rank of the recipes over several datasets.
#' * `report(vocabulary = NULL)`: the usual table of a calibration, with the words of `"nirs"` or of `"ml"`.
#' * `top_preprocessings(n = NULL, by = NULL, exclude = NULL)`: the best chains of preprocessing, as steps for a recipe.
#' * `chart(name, file = NULL, ...)`: the description of a chart, or its picture in `file`. The charts are
#'   `measured_predicted`, `residuals`, `top_models`, `confusion_matrix`, `score_heatmap`, `score_distribution`, `candlestick`,
#'   `branch_summary`, `score_bars`, `pipeline_diagram`, `folds` and `targets`. The options go by name, and `renderer` is one of yours, as in
#'   [nirs4all_chart()].
#' * `save(path, what = "table", caption = NULL, label = NULL, digits = NULL, ...)`: writes the table of the method `what`, with its
#'   options, in a `.csv`, `.parquet`, `.md`, `.tex`, `.html` or `.json` file.
#' * `text()`: what `print()` shows.
#'
#' @section Fields of one model:
#' `id`, `name`, `operator`, `preprocessings`, `steps`, `branch`, `source`, `group`, `params`, `refit_params`, `choices`, `dataset`, `run`,
#' `recipe_id`, `task`, `role`, `input_of`, `targets`, `refitted`, `chosen`, `selected_by`, `metric`, the one of the selection, `state`, `error`, `seconds`,
#' `n_features`, `n_train`, `n_excluded`, `seed`, `search`, `classes`, the names of the classes or `NULL`, and `inputs`, the base models of a stack.
#'
#' @section Methods of one model:
#' * `score(score = NULL, partition = NULL)`: one number. `score` is a name, or a metric of yours: a function of the measured and the
#'   predicted values, or a list with this function in `score`. See `selection` in [nirs4all_run()].
#' * `scores`, `predictions`, `folds`, `timings`, `score_on`, `average_scans`, `chart` and `text`, as above. The `predictor` of
#'   the predictions is `"refit"`, `"average"`, `"weighted_average"` or a fold, and their column `predictor` has it.
#' * `report(vocabulary = NULL)`: two tables, `scores`, the line of this model in the usual table of a calibration, and `partitions`, its
#'   scores on each partition beside the number, the mean and the spread of the measured values.
#' * `predict(data, sample_ids = NULL, predictor = NULL)`, `transform`, `explain`, `retrain`, `calibrate`, `robustness` and `export(path, contents = "model")`: the
#'   functions [nirs4all_predict()] and the others, with this model. They need its final training.
#' * `export_model(path, fold = NULL)`: the fitted model alone, without the steps before it: a `.rds` file with the object of an R library.
#'   `fold` names the model of one fold, that `keep_models = "all"` of [nirs4all_run()] keeps.
#' @name nirs4all_models
#' @aliases nirs4all_model
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(300), 30)
#' y <- X[, 1] - X[, 2]
#' recipe <- list(list(model = list(`_or_` = list(nirs4all_operator("stats::lm"), nirs4all_operator("pls::plsr", ncomp = 2)))))
#' models <- nirs4all_run(recipe, list(X = X, y = y))$models
#' models$sort("cv.rmse")$table(columns = c("name", "cv.rmse", "cv.r2"))
#' models$summary(each = "name")
#' best <- models$top(1)[[1]]
#' best$score(function(measured, predicted) max(abs(measured - predicted)))
#' best$predictions("cv")$table()
#' }
NULL

# The operations `select` on the models of a place.
.nirs4all_models <- function(place, select = list()) {
  read <- function(...) .nirs4all_ask(place, .nirs4all_given(...), select)
  table <- function(...) .nirs4all_table(read(...))
  on <- function(op, ...) .nirs4all_models(place, c(select, list(c(list(op = op), .nirs4all_given(...)))))
  # The scores of one model count what its selection counts.
  one <- function(record) .nirs4all_model(place, record, Filter(function(own) own$op %in% c("score_on", "average_scans"), select))
  records <- NULL
  all <- function() {
    if (is.null(records)) records <<- read(what = "models")$record$models
    records
  }
  methods <- list(
    filter = function(...) .nirs4all_models(place, c(select, list(list(op = "filter", where = .nirs4all_record(list(...)))))),
    sort = function(by = NULL, descending = NULL) on("sort", by = by, descending = descending),
    top = function(n, by = NULL, each = NULL) on("top", n = n, by = by, each = each),
    get = function(model) {
      if (is.numeric(model)) model <- as.integer(model) - 1L
      got <- .nirs4all_ask(place, list(what = "models"), c(select, list(list(op = "get", models = list(model)))))
      one(got$record$models[[1L]])
    },
    score_on = function(unit = NULL, target = NULL, output = NULL) on("score_on", unit = unit, target = target, output = output),
    average_scans = function(by = NULL, method = NULL, exclude_outliers = NULL, outlier_level = NULL, weights = NULL)
      on("average_scans", by = by, method = method, exclude_outliers = exclude_outliers, outlier_level = outlier_level, weights = weights),
    table = function(columns = NULL, offset = 0, limit = NULL)
      table(what = "table", columns = if (!is.null(columns)) as.list(columns), offset = offset, limit = limit),
    predictions = function(partition = NULL, predictor = NULL)
      .nirs4all_predictions(place, select, .nirs4all_given(partition = partition, predictor = predictor)),
    sample_errors = function(partition = NULL) table(what = "sample_errors", partition = partition),
    scores = function(each = NULL) table(what = "scores", each = each),
    folds = function() table(what = "folds"),
    compare = function(reference = NULL, score = NULL, test = NULL, adjust = NULL, group = NULL, level = NULL, random_state = NULL)
      table(what = "compare", reference = reference, score = score, test = test, adjust = adjust, group = group, level = level, random_state = random_state),
    summary = function(each = NULL, scores = NULL, folds = FALSE, level = NULL)
      table(what = "summary", each = each, scores = scores, folds = folds, level = level),
    consensus = function(by = NULL, over = NULL, method = NULL) table(what = "consensus", by = by, over = over, method = method),
    report = function(vocabulary = NULL) table(what = "report", vocabulary = vocabulary),
    top_preprocessings = function(n = NULL, by = NULL, exclude = NULL) read(what = "top_preprocessings", n = n, by = by, exclude = exclude)$record$steps,
    timings = function() table(what = "timings"),
    provenance = function() table(what = "provenance"),
    chart = function(name, file = NULL, ...) .nirs4all_chart_of(function(asked) .nirs4all_ask(place, asked, select), name, file, list(...)),
    save = function(path, what = "table", caption = NULL, label = NULL, digits = NULL, ...) {
      content <- .nirs4all_given(what = what, ...)
      if (!is.null(content$columns)) content$columns <- as.list(content$columns)
      .nirs4all_write_answer(read(what = "save", content = content, format = .nirs4all_format(path), caption = caption, label = label, digits = digits), path)
    },
    text = function() read(what = "text")$text)
  .nirs4all_new("models", list(), methods, all = function() lapply(all(), one), count = function() length(all()))
}

#' @export
length.nirs4all_models <- function(x) .nirs4all_own(x)$count()

#' @export
`[[.nirs4all_models` <- function(x, i, ...) x$get(i)

#' @export
as.list.nirs4all_models <- function(x, ...) .nirs4all_own(x)$all()

#' @export
as.data.frame.nirs4all_models <- function(x, ...) x$table()

.nirs4all_model_fields <- c("id", "name", "operator", "preprocessings", "steps", "branch", "source", "group", "params", "refit_params", "choices",
  "dataset", "run", "recipe_id", "task", "role", "input_of", "targets", "refitted", "chosen", "selected_by", "metric", "state", "error", "seconds", "n_features",
  "n_train", "n_excluded", "seed", "search")

# One model with the record that describes it. `scoring` has what its scores count. `at` says where its file is.
.nirs4all_model <- function(place, record, scoring = list(), at = function() .nirs4all_archive(place, record$id)) {
  select <- c(if (!is.null(record$id)) list(list(op = "get", models = list(record$id))), scoring)
  read <- function(...) .nirs4all_ask(place, .nirs4all_given(...), select)
  table <- function(...) .nirs4all_table(read(...))
  on <- function(op, ...) .nirs4all_model(place, record, c(scoring, list(c(list(op = op), .nirs4all_given(...)))), at)
  fields <- c(.nirs4all_described(record, .nirs4all_model_fields), list(
    classes = function() {
      classes <- Filter(length, lapply(record$targets, function(target) unlist(target$classes)))
      if (length(classes) > 1L) classes else unlist(classes)
    },
    inputs = function() .nirs4all_models(place, list(list(op = "get", models = as.list(unlist(record$inputs)))))))
  methods <- c(list(
    score = function(score = NULL, partition = NULL) .nirs4all_score_of(function(asked) .nirs4all_ask(place, asked, select), score, partition),
    scores = function(each = NULL) table(what = "scores", each = each),
    predictions = function(partition = NULL, predictor = NULL)
      .nirs4all_predictions(place, select, .nirs4all_given(partition = partition, predictor = predictor)),
    folds = function() table(what = "folds"),
    timings = function() table(what = "timings"),
    report = function(vocabulary = NULL) {
      answer <- read(what = "report", vocabulary = vocabulary)
      list(scores = .nirs4all_table(answer), partitions = .nirs4all_table(answer, 2L))
    },
    score_on = function(unit = NULL, target = NULL, output = NULL) on("score_on", unit = unit, target = target, output = output),
    average_scans = function(by = NULL, method = NULL, exclude_outliers = NULL, outlier_level = NULL, weights = NULL)
      on("average_scans", by = by, method = method, exclude_outliers = exclude_outliers, outlier_level = outlier_level, weights = weights),
    chart = function(name, file = NULL, ...) .nirs4all_chart_of(function(asked) .nirs4all_ask(place, asked, select), name, file, list(...)),
    text = function() if (is.null(record$id)) paste0("a fitted model without scores: ", record$name) else read(what = "text")$text),
    .nirs4all_model_methods(function() self))
  self <- .nirs4all_new("model", fields, methods, at = at)
  self
}

# The model of a file or of a folder. A file without results says what its model is, and no more.
.nirs4all_open_model <- function(place) {
  at <- function() list(archive = place$paths, kept = place$own)
  facts <- .nirs4all_call("load_model", list(archive = place$paths))
  models <- if (identical(facts$kind, "run")) Filter(function(model) isTRUE(model$refitted), .nirs4all_ask(place, list(what = "models"))$record$models)
  if (length(models) > 1L) {
    effective <- .nirs4all_ask(place, list(what = "best"))$record$effective
    models <- Filter(function(model) identical(model$id, effective), models)
  }
  classes <- facts$class_names
  if (length(classes) && !is.list(classes[[1L]])) classes <- list(classes)
  record <- if (length(models)) models[[1L]] else list(name = facts$name, targets = lapply(classes, function(names) list(classes = names)))
  .nirs4all_model(place, record, at = at)
}

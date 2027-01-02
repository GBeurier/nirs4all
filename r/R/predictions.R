#' Predicted and measured values
#'
#' [nirs4all_predict()] and the method `predictions` of [results][nirs4all_models] give predictions. `nirs4all_predictions()` makes some
#' from the values of another program: they are then scored, drawn and written as the others, and `result$add()` puts them beside
#' the models of a run. The values come from Core once, when you ask for the first field.
#'
#' `length(predictions)` counts the rows, and `as.data.frame(predictions)` is `predictions$table()`.
#'
#' @section Fields:
#' * `sample_ids`, `scan_ids`, the names of the scans when a sample has several, and `positions`, the numbers of the rows in the dataset.
#' * `measured`, `predicted` and `residuals`, predicted minus measured: a vector, or a table with a column for each target. A missing
#'   value is `NA`.
#' * `probabilities`, a matrix with a column for each class, and `classes` and `targets`, their names.
#' * `model`, `partition`, `fold`, `group`, `repetition`, `n_scans` and `n_excluded`: a value for each row, or `NULL`.
#' * `metadata`: a data frame with the columns of the samples.
#' * `intervals` and `class_sets`: after [nirs4all_predict_calibrated()], data frames with the columns `sample_ids`, `target`,
#'   `coverage`, `lower` and `upper`, or `sample_ids`, `coverage` and `class`, with a line for each class of a set.
#' * `unpredicted`: the rows without a prediction, with the reason. `warnings`: what Core told.
#'
#' @section Methods:
#' * `filter(...)`: the rows with these `sample_ids`, `fold`, `group` or `metadata`, as `filter(metadata = list(site = "north"))`. The
#'   conditions are those of a selection of [models][nirs4all_models].
#' * `average_scans(by = NULL, method = NULL, exclude_outliers = NULL, outlier_level = NULL, weights = NULL)`: one prediction for each
#'   sample.
#' * `with_measured(values)`: the same predictions with measured values that came later, in the order of the rows or by the names of
#'   `values`. Several targets are a matrix or a data frame, with the names of the targets and the samples as the names of its rows.
#' * `score(metric = NULL)`: one number, as `score("rmse")`, or with a metric of yours, as for a model. `scores(each = NULL)`: all of them.
#' * `table(layout = "long")`: a line for each sample and model, or with `"wide"` a column for each model.
#' * `chart(name, file = NULL, ...)`: the description of a chart of these rows, or its picture in `file`.
#' * `save(path, layout = "long", digits = NULL)`: a `.csv`, `.parquet`, `.md`, `.tex`, `.html` or `.json` file.
#' * `text()`: what `print()` shows.
#' @param predicted The predicted values: a vector, or a matrix or a data frame with a column for each target. Text and factors are
#'   classes. `NULL` with `probabilities` takes the most probable class.
#' @param sample_ids The name of each row. A name that comes back is a sample with several scans.
#' @param measured The measured values, in the same form.
#' @param probabilities For classes: a matrix with a column for each class.
#' @param classes The names of the classes, in their order.
#' @param targets The names of the targets, when the columns have none.
#' @param metadata A data frame of what you know of the samples.
#' @param name The name of the model.
#' @return The predictions.
#' @examples
#' \dontrun{
#' given <- nirs4all_predictions(c(11.2, 9.8, 10.4), sample_ids = c("a", "b", "c"), measured = c(11, 10, 10.1))
#' given$score("rmse")
#' given$table()
#' later <- nirs4all_predictions(c(11.2, 9.8))$with_measured(c(11, 10))
#' later$residuals
#' }
#' @export
nirs4all_predictions <- function(predicted, sample_ids = NULL, measured = NULL, probabilities = NULL, classes = NULL, targets = NULL,
                                 metadata = NULL, name = NULL) {
  targets <- if (is.null(targets)) colnames(predicted) else .nirs4all_target_names(predicted, targets)
  if (is.null(classes) && NCOL(predicted) == 1L) for (values in list(predicted, measured))
    if (is.null(classes) && is.factor(values)) classes <- levels(values)
  rows <- c(
    if (!is.null(sample_ids)) list(sample_ids = .nirs4all_id_strings(sample_ids, length(sample_ids), unique = FALSE)),
    .nirs4all_value_columns("predicted", predicted, targets), .nirs4all_value_columns("measured", measured, .nirs4all_target_names(measured, targets)),
    .nirs4all_value_columns("probability", probabilities, if (is.null(colnames(probabilities))) classes else colnames(probabilities)),
    .nirs4all_value_columns("metadata", if (!is.null(metadata)) as.data.frame(metadata), names(metadata)))
  said <- .nirs4all_given(name = name, classes = if (!is.null(classes)) as.list(as.character(classes)))
  given <- .nirs4all_one_table(said, rows)
  folder <- .nirs4all_temporary()
  .nirs4all_call("predictions", list(destination = folder$path), given)
  .nirs4all_predictions(.nirs4all_place(own = list(folder)))
}

# A frame with one table: a line for each row, and a cell of each column.
.nirs4all_one_table <- function(record, columns) {
  sizes <- lengths(columns)
  if (length(unique(sizes)) > 1L) stop("there is not one value for each row: ", paste0("`", names(sizes), "` has ", sizes, collapse = ", "), call. = FALSE)
  .nirs4all_frame_of(record, columns)
}

# The columns of a table under the word of Core, as `predicted`, or `predicted.protein` with a name.
.nirs4all_value_columns <- function(word, values, names = NULL) {
  if (is.null(values)) return(NULL)
  columns <- if (is.data.frame(values)) as.list(values) else if (is.matrix(values)) lapply(seq_len(ncol(values)), function(i) values[, i]) else list(values)
  if (is.null(names) && length(columns) > 1L) stop("name each column of `", word, "`", call. = FALSE)
  if (!is.null(names) && length(names) != length(columns))
    stop("there are ", length(names), " names for the ", length(columns), " columns of `", word, "`", call. = FALSE)
  stats::setNames(columns, if (is.null(names)) word else paste(word, names, sep = "."))
}

# The target of each column. The names of a table stand. Columns without names, or with the names V1, V2... that R gives, are in
# the order of `targets`, and one column is the one target.
.nirs4all_target_names <- function(values, targets) {
  names <- colnames(values)
  if (NCOL(values) == 1L && length(targets) < 2L || is.null(names)) return(targets)
  if (!is.null(.nirs4all_column_names(values)$counted) && !any(names %in% targets)) targets else names
}

# The predictions `of` the models that `select` keeps. `calibration` made their intervals.
.nirs4all_predictions <- function(place, select = list(), of = list(), calibration = NULL) {
  about <- function(asked) .nirs4all_ask(place, asked, select, if (length(of)) of else .nirs4all_empty())
  lines <- function(layout) .nirs4all_ask(place, c(list(what = "predictions"), of, layout = layout), select)
  kept <- NULL
  long <- function() {
    if (is.null(kept)) {
      answer <- lines("long")
      kept <<- list(table = .nirs4all_table(answer), record = answer$record)
    }
    kept
  }
  record <- function(name) long()$record[[name]]
  column <- function(name) function() long()$table[[name]]
  # A column, or the value that all the rows have.
  shared <- function(name) function() {
    table <- long()$table
    if (is.null(table[[name]])) rep(as.character(record(name)), nrow(table)) else table[[name]]
  }
  facts <- NULL
  told <- function() {
    if (is.null(facts)) facts <<- as.character(unlist(.nirs4all_ask(place, list(what = "facts"), select)$record$warnings))
    facts
  }
  targets <- function() vapply(record("targets"), `[[`, "", "name")
  values <- function(word) function() {
    found <- .nirs4all_columns_of(long()$table, word)
    if (is.null(found)) return(NULL)
    if (length(found) == 1L) return(found[[1L]])
    if (all(vapply(found, is.numeric, TRUE))) as.matrix(found) else found
  }
  fields <- list(
    sample_ids = column("sample_ids"), scan_ids = column("scan_ids"), measured = values("measured"), predicted = values("predicted"),
    residuals = values("residual"),
    probabilities = function() {
      found <- .nirs4all_columns_of(long()$table, "probability")
      if (!is.null(found)) as.matrix(found)
    },
    classes = function() unlist(record("classes")), targets = targets,
    model = shared("model"), partition = shared("partition"), fold = column("fold"), group = column("group"), repetition = column("repetition"),
    positions = column("positions"), n_scans = column("n_scans"), n_excluded = column("n_excluded"),
    metadata = function() .nirs4all_columns_of(long()$table, "metadata"),
    intervals = function() .nirs4all_intervals(long()$table, targets()),
    class_sets = function() .nirs4all_class_sets(long()$table, record("class_sets")),
    unpredicted = function() {
      lost <- record("unpredicted")
      table <- data.frame(sample_ids = vapply(lost, `[[`, "", "sample_id"), reason = vapply(lost, `[[`, "", "reason"))
      if (length(lost) && !is.null(lost[[1L]]$model)) table$model <- vapply(lost, `[[`, "", "model")
      table
    },
    warnings = function() unique(c(told(), as.character(unlist(record("not_independent"))))))
  methods <- list(
    filter = function(...) {
      given <- list(...)
      twice <- intersect(names(given), names(of$filter))
      if (length(twice)) stop("give all the conditions on `", twice[[1L]], "` in one filter()", call. = FALSE)
      of$filter <- c(of$filter, .nirs4all_record(given))
      .nirs4all_predictions(place, select, of, calibration)
    },
    average_scans = function(by = NULL, method = NULL, exclude_outliers = NULL, outlier_level = NULL, weights = NULL)
      .nirs4all_predictions(place, c(select, list(c(list(op = "average_scans"), .nirs4all_given(by = by, method = method,
        exclude_outliers = exclude_outliers, outlier_level = outlier_level, weights = weights)))), of, calibration),
    with_measured = function(values) .nirs4all_measure(self, values),
    score = function(metric = NULL) .nirs4all_score_of(about, metric),
    scores = function(each = NULL) .nirs4all_table(about(.nirs4all_given(what = "scores", each = each))),
    table = function(layout = "long") if (identical(layout, "long")) long()$table else .nirs4all_table(lines(layout)),
    chart = function(name, file = NULL, ...) .nirs4all_chart_of(about, name, file, list(...)),
    save = function(path, layout = "long", digits = NULL) .nirs4all_write_answer(.nirs4all_ask(place, .nirs4all_given(what = "save",
      content = c(list(what = "predictions"), of, layout = layout), format = .nirs4all_format(path), digits = digits), select), path),
    text = function() about(list(what = "text"))$text)
  self <- .nirs4all_new("predictions", fields, methods, place = place, whole = !length(select) && !length(of), told = told, calibration = calibration)
  self
}

# What a command wrote in a temporary folder, with its warnings.
.nirs4all_new_predictions <- function(folder, calibration = NULL) {
  made <- .nirs4all_predictions(.nirs4all_place(own = list(folder)), calibration = calibration)
  for (text in .nirs4all_own(made)$told()) warning(text, call. = FALSE)
  made
}

# Where Core reads predictions again: `at` is their folder, or their name in a workspace. `kept` holds a temporary folder.
.nirs4all_predictions_folder <- function(predictions) {
  if (!inherits(predictions, "nirs4all_predictions")) stop("give the result of nirs4all_predict() or nirs4all_predictions()", call. = FALSE)
  own <- .nirs4all_own(predictions)
  place <- own$place
  if (own$whole && !is.null(place$saved)) return(list(at = list(workspace = place$workspace, saved_predictions = place$saved, pins = place$pins)))
  if (!own$whole || length(place$paths) != 1L)
    stop("this needs the predictions that nirs4all_predict() or nirs4all_predictions() gave, before any selection", call. = FALSE)
  list(at = place$paths, kept = place$own)
}

.nirs4all_measure <- function(predictions, values) {
  ids <- if (is.null(dim(values))) names(values) else if (!is.data.frame(values) || is.character(attr(values, "row.names"))) rownames(values)
  # The numbers of the rows of a data frame are no names, but they show rows of another order.
  if (is.null(ids)) .nirs4all_check_row_names(values, predictions$sample_ids, "`measured`")
  given <- .nirs4all_predictions_folder(predictions)
  folder <- .nirs4all_temporary()
  rows <- c(if (!is.null(ids)) list(sample_ids = ids), .nirs4all_value_columns("measured", values, .nirs4all_target_names(values, predictions$targets)))
  .nirs4all_call("with_measured", list(destination = folder$path), .nirs4all_one_table(list(predictions = given$at), rows))
  .nirs4all_new_predictions(folder, .nirs4all_own(predictions)$calibration)
}

# The columns `word` or `word.<name>` of a table, with these names.
.nirs4all_columns_of <- function(table, word) {
  start <- paste0(word, ".")
  found <- names(table) == word | startsWith(names(table), start)
  if (!any(found)) return(NULL)
  columns <- unclass(table)[found]
  names(columns) <- ifelse(names(columns) == word, word, substring(names(columns), nchar(start) + 1L))
  structure(columns, row.names = .set_row_names(nrow(table)), class = "data.frame")
}

# A line for each row, target and coverage. The columns of Core are `lower.0.9`, and `lower.0.9.protein` with several targets.
.nirs4all_intervals <- function(table, targets) {
  lower <- .nirs4all_columns_of(table, "lower")
  if (is.null(lower)) return(NULL)
  upper <- .nirs4all_columns_of(table, "upper")
  coverage <- regmatches(names(lower), regexpr("^[0-9]+([.][0-9]+)?", names(lower)))
  target <- substring(names(lower), nchar(coverage) + 2L)
  do.call(rbind, lapply(seq_along(lower), function(i) data.frame(
    sample_ids = table$sample_ids, target = if (nzchar(target[[i]])) target[[i]] else targets[[1L]], coverage = as.numeric(coverage[[i]]),
    lower = lower[[i]], upper = upper[[names(lower)[[i]]]])))
}

# A line for each class that is in the set of a row. Core has the sets of all its rows, also after a filter.
.nirs4all_class_sets <- function(table, found) {
  if (is.null(found)) return(NULL)
  do.call(rbind, lapply(found, function(one) {
    sets <- one$sets
    if (length(sets) != nrow(table)) sets <- sets[table$positions]
    data.frame(sample_ids = rep(table$sample_ids, lengths(sets)), coverage = rep(one$coverage, sum(lengths(sets))), class = as.character(unlist(sets)))
  }))
}

#' @export
length.nirs4all_predictions <- function(x) nrow(x$table())

#' @export
as.data.frame.nirs4all_predictions <- function(x, ...) x$table()

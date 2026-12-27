# A dataset of R as the record of IO, `nirs4all.dataset.v1`. R turns its values into JSON, and IO has the rules.

#' Name the rows, the target and the metadata of some spectra
#'
#' You rarely need this function: [nirs4all_run()] and [nirs4all_predict()] read a file, a folder, a
#' configuration, or `list(X = X, y = y)` with the arguments below.
#' @param X The spectra: a numeric matrix or data frame with one row for each sample, or a list of them for
#'   several sources. Or files, which IO reads: the path of a table or of a file of an instrument, of a folder, or of a
#'   configuration in YAML or JSON; several paths; or the configuration as a list, as `list(train_x = "X.csv", train_y = "y.csv")`.
#'   Or the record of IO, as a list or as JSON text. `NA` is a missing value, which the `na_policy` of a recipe reads.
#'   The column names become the names of the features.
#' @param y The target: numbers (`NA` when not measured), or the classes as a factor, text or
#'   logical values. A matrix or a data frame has one column for each target.
#' @param sample_ids The names of the rows: unique text or whole numbers. By default those of the metadata column
#'   `sample_id`, or `s0`, `s1`...
#' @param metadata A data frame, or a named list of columns: numbers, text, factors or dates.
#' @param groups The group of each row, which the folds keep together: a vector, or the name of a
#'   metadata column.
#' @param repetition The metadata column that names the sample of each row, when a sample has several scans.
#' @param independent_unit_ids The metadata column of a unit larger than the sample, as the plot. The rows of one unit count
#'   once in the scores.
#' @param partition `"train"`, `"val"` or `"test"`, for all rows or for each of them, or a list with the numbers of the rows of
#'   each partition. The rows of `"val"` choose the variant, in the place of folds. By default all the rows train.
#' @param wavelengths The position of each column, for one source.
#' @param unit The unit of `wavelengths`: `"nm"` or `"cm-1"`.
#' @param task_type `"regression"` or `"classification"`, for a target whose type does not say it.
#' @param folds Your folds: a list of `list(fold_id =, train_sample_ids =, validation_sample_ids =)`.
#' @param aggregate The name of a metadata column, or `list(column =, method =, exclude_outliers =)`: also score the joined
#'   predictions of the rows with the same value in this column. Without `repetition`, the folds keep these rows together too.
#' @param operands Other inputs of the steps, by name, as the recipe language describes them.
#' @param target For one table: the column of the target.
#' @param name The name of the dataset in the results. By default that of the file.
#' @return An object that every function of this package reads as a dataset. With files, the other arguments replace
#'   what the files say.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(40), 10, dimnames = list(NULL, c("1100", "1102", "1104", "1106")))
#' nirs4all_dataset(X, y = rnorm(10), metadata = data.frame(site = rep(c("a", "b"), 5)))
#' file <- tempfile(fileext = ".csv")
#' write.csv(data.frame(X, protein = rnorm(10), check.names = FALSE), file, row.names = FALSE)
#' nirs4all_dataset(file, target = "protein")
#' }
#' @export
nirs4all_dataset <- function(X, y = NULL, sample_ids = NULL, metadata = NULL, groups = NULL, repetition = NULL,
                             partition = NULL, wavelengths = NULL, unit = "nm", task_type = NULL, folds = NULL,
                             aggregate = NULL, operands = NULL, target = NULL, name = NULL, independent_unit_ids = NULL) {
  record <- .nirs4all_record_text(X)
  if (!is.null(record)) {
    if (!is.null(y) || !is.null(sample_ids) || !is.null(metadata) || !is.null(groups) || !is.null(partition) || !is.null(independent_unit_ids))
      stop("this dataset already holds its target, its names, its partitions and its metadata", call. = FALSE)
    return(structure(list(record = record, folds = .nirs4all_maybe(folds, .nirs4all_folds), operands = .nirs4all_maybe(operands),
      aggregate = .nirs4all_maybe(aggregate, .nirs4all_name_or), repetition = .nirs4all_maybe(repetition, .nirs4all_quote)), class = "nirs4all_dataset"))
  }
  files <- .nirs4all_files(X)
  sources <- if (is.null(files)) .nirs4all_sources(X, wavelengths, unit)
  metadata <- .nirs4all_columns(metadata)
  n <- if (is.null(sources)) length(sample_ids) else nrow(sources$matrices[[1L]])
  ids <- if (!is.null(sample_ids)) .nirs4all_id_strings(sample_ids, n)
  for (part in sources$matrices) .nirs4all_check_row_names(part, ids, "X")
  .nirs4all_check_row_names(y, ids, "y")
  known <- .nirs4all_targets(y, task_type)
  quoted <- function(value) .nirs4all_maybe(value, .nirs4all_quote)
  rows <- .nirs4all_object(
    name = quoted(if (is.null(name) && !is.null(sources)) "dataset" else name), sources = sources$described,
    sample_ids = .nirs4all_maybe(ids, .nirs4all_values), targets = known$targets, target_names = known$names, task_type = quoted(known$task),
    metadata = if (length(metadata)) do.call(.nirs4all_object, lapply(metadata, .nirs4all_values)),
    groups = if (.nirs4all_is_path(groups) && n != 1L) quoted(groups) else .nirs4all_maybe(groups, function(groups) .nirs4all_values(.nirs4all_cells(groups, "groups"))),
    partitions = .nirs4all_maybe(partition, .nirs4all_partitions), repetition = quoted(repetition), independent_unit_ids = quoted(independent_unit_ids),
    folds = .nirs4all_maybe(folds, .nirs4all_folds), aggregate = .nirs4all_maybe(aggregate, .nirs4all_name_or))
  text <- tempfile(fileext = ".json")
  on.exit(unlink(text))
  read <- .nirs4all_warn(.nirs4all_call("dataset-read", list(record = text), .nirs4all_object(input = files, target = quoted(target), rows = rows,
    matrices = if (!is.null(sources)) .nirs4all_list(vapply(sources$matrices, .nirs4all_values, "")), operands = .nirs4all_maybe(operands))))
  beside <- lapply(read[intersect(c("folds", "operands", "aggregate", "repetition", "row_numbers"), names(read))],
                   function(part) if (is.character(part)) .nirs4all_quote(part) else .nirs4all_json(part))
  structure(c(list(record = .nirs4all_read_text(text)), beside), class = "nirs4all_dataset")
}

#' @export
print.nirs4all_dataset <- function(x, ...) {
  record <- .nirs4all_decode(x$record)$dataset
  cat("<dataset ", record$name, ": ", length(record$sample_ids), " samples, sources ",
      paste(vapply(record$sources, `[[`, "", "name"), collapse = ", "), ">\n", sep = "")
  invisible(x)
}

.nirs4all_is_path <- function(value) is.character(value) && is.null(dim(value)) && length(value) == 1L

# The text of a record, or NULL for another value.
.nirs4all_record_text <- function(value) {
  if (inherits(value, "nirs4all_dataset")) return(value$record)
  if (is.list(value) && !is.data.frame(value) && !is.null(value$schema) && !is.null(value$dataset)) return(.nirs4all_json(value))
  if (.nirs4all_is_path(value) && grepl("^\\s*[{].*\"nirs4all\\.dataset\\.v[0-9]+\"", value)) value
}

# What IO reads: one path or several, or a configuration. NULL for arrays.
.nirs4all_files <- function(value) {
  if (is.character(value) && is.null(dim(value)))
    return(if (startsWith(trimws(value[[1L]]), "{")) value else .nirs4all_quote(.nirs4all_full_path(value)))
  arrays <- function(part) !is.null(dim(part))
  if (is.list(value) && !is.data.frame(value) && length(value) && !all(vapply(value, arrays, logical(1)))) .nirs4all_json(value)
}

# What a user gives as one dataset: an object of nirs4all_dataset(), its arguments in a list, or its first argument.
.nirs4all_as_dataset <- function(value) {
  if (inherits(value, "nirs4all_dataset")) return(value)
  if (is.list(value) && !is.data.frame(value) && "X" %in% names(value)) return(do.call(nirs4all_dataset, value))
  nirs4all_dataset(value)
}

.nirs4all_dataset_text <- function(value) .nirs4all_as_dataset(value)$record

# The members of a dataset in a run.
.nirs4all_dataset_members <- function(value) {
  value <- unclass(.nirs4all_as_dataset(value))
  c(list(dataset = value$record), value[names(value) != "record"])
}

# One sample name stays a list.
.nirs4all_folds <- function(folds) {
  .nirs4all_json(lapply(folds, function(fold) {
    for (side in c("train_sample_ids", "validation_sample_ids")) fold[[side]] <- as.list(unname(as.character(unlist(fold[[side]]))))
    fold
  }))
}

# The partition of the rows, or the rows of each partition, which IO counts from 0.
.nirs4all_partitions <- function(partition) if (is.list(partition))
  .nirs4all_json(lapply(partition, function(rows) as.list(as.integer(rows) - 1L))) else .nirs4all_values(as.character(partition))

.nirs4all_values <- function(values) as.character(jsonlite::toJSON(unname(values), digits = I(17L), na = "null", auto_unbox = FALSE))

# The matrices and what the user says of their columns.
.nirs4all_sources <- function(X, wavelengths, unit) {
  several <- is.list(X) && !is.data.frame(X)
  if (several && !is.null(wavelengths)) stop("`wavelengths` describes one source: give the positions as column names", call. = FALSE)
  matrices <- lapply(if (several) X else list(X), .nirs4all_matrix)
  names <- if (is.null(names(matrices))) rep("", length(matrices)) else names(matrices)
  described <- Map(function(source, name) {
    bands <- colnames(source)
    .nirs4all_object(name = if (nzchar(name)) .nirs4all_quote(name), unit = if (!is.null(wavelengths)) .nirs4all_quote(unit),
      headers = if (!is.null(wavelengths)) .nirs4all_values(as.numeric(.nirs4all_numbers(wavelengths, "wavelengths"))) else
        if (!is.null(bands) && !anyNA(bands)) .nirs4all_values(bands))
  }, matrices, names)
  list(matrices = unname(matrices), described = .nirs4all_list(described))
}

.nirs4all_matrix <- function(X, what = "X") {
  X <- .nirs4all_numbers(X, what)
  if (is.data.frame(X)) {
    if (!all(vapply(X, is.numeric, logical(1)))) stop(what, " has columns that are no numbers: ",
      paste(names(X)[!vapply(X, is.numeric, logical(1))], collapse = ", "), call. = FALSE)
    X <- as.matrix(X)
  }
  if (is.null(dim(X)) && is.numeric(X)) stop(what, " needs one row for each sample: for one sample, write matrix(x, 1)", call. = FALSE)
  if (!is.numeric(X) || length(dim(X)) != 2L || !length(X)) stop(what, " must be a numeric matrix that is not empty", call. = FALSE)
  if (any(is.infinite(X))) stop(what, " has an infinite value: write NA for a missing one", call. = FALSE)
  storage.mode(X) <- "double"
  X
}

# Metadata cells are numbers, logical values or text.
.nirs4all_cells <- function(values, what) {
  if (is.list(values)) values <- unlist(lapply(values, function(cell) if (is.null(cell)) NA else cell))
  if (inherits(values, "integer64")) return(.nirs4all_numbers(values, what))
  if (is.factor(values) || is.object(values)) values <- as.character(values)
  if (!is.atomic(values) || !is.null(dim(values))) stop(what, " must be a vector", call. = FALSE)
  as.vector(values)
}

.nirs4all_columns <- function(metadata) {
  if (is.null(metadata)) return(NULL)
  metadata <- as.list(metadata)
  if (is.null(names(metadata)) || any(!nzchar(names(metadata)))) stop("metadata needs named columns", call. = FALSE)
  Map(.nirs4all_cells, metadata, paste("the metadata column", names(metadata)))
}

# Numbers are measured values, and factors, text and logical values are classes.
.nirs4all_targets <- function(y, task_type) {
  if (is.null(y)) return(list(task = task_type))
  y <- .nirs4all_numbers(y, "y")
  columns <- if (is.data.frame(y)) as.list(y) else if (is.matrix(y)) asplit(y, 2L) else list(as.vector(y))
  if (is.factor(y)) columns <- list(y)
  classes <- !all(vapply(columns, function(column) is.numeric(column) && !is.object(column), logical(1)))
  if (!classes && any(is.infinite(unlist(columns)))) stop("y has an infinite value: write NA for one that is not measured", call. = FALSE)
  if (classes) columns <- lapply(columns, as.character)
  list(targets = .nirs4all_list(vapply(columns, function(column) .nirs4all_values(as.vector(column)), "")),
       names = if (!is.null(names(columns)) && all(nzchar(names(columns)))) .nirs4all_values(names(columns)),
       task = if (is.null(task_type) && classes) "classification" else task_type)
}

# A dataset of R as the record of IO, `nirs4all.dataset.v1`. Core and IO check it and use it.

#' Name the rows, the target and the metadata of some spectra
#'
#' You rarely need this function: [nirs4all_run()] and [nirs4all_predict()] read
#' `list(X = X, y = y)` with the arguments below, a file, and the datasets of `nirs4allformats`.
#' @param X The spectra: a numeric matrix or data frame with one row for each sample, a named list
#'   of them for several sources, a file of an instrument, an object of `nirs4allformats`, or the record
#'   of IO as a list or as JSON text. `NA` is a missing value, which the `na_policy` of a recipe
#'   reads. The column names become the names of the features.
#' @param y The target: numbers (`NA` when not measured), or the classes as a factor, text or
#'   logical values. A matrix or a data frame has one column for each target.
#' @param sample_ids The names of the rows: unique text or whole numbers. By default `s0`, `s1`...
#' @param metadata A data frame, or a named list of columns: numbers, text, factors or dates.
#' @param groups The group of each row, which the folds keep together: a vector, or the name of a
#'   metadata column.
#' @param repetition The metadata column that names the sample of each row, when a sample has several scans.
#' @param partition `"train"`, `"val"` or `"test"`, for all rows or for each of them.
#' @param wavelengths The position of each column, for one source.
#' @param unit The unit of `wavelengths`: `"nm"` or `"cm-1"`.
#' @param task_type `"regression"` or `"classification"`, for a target whose type does not say it.
#' @param folds Your folds: a list of `list(fold_id =, train_sample_ids =, validation_sample_ids =)`.
#' @param aggregate `list(column =, method =)`: also score the joined predictions of the rows with
#'   the same value in this metadata column.
#' @param operands Other inputs of the steps, by name, as the recipe language describes them.
#' @param target For a file or an object of `nirs4allformats`: the column of the target.
#' @param name The name of the dataset in the results.
#' @return An object that every function of this package reads as a dataset.
#' @examples
#' X <- matrix(rnorm(40), 10, dimnames = list(NULL, c("1100", "1102", "1104", "1106")))
#' nirs4all_dataset(X, y = rnorm(10), metadata = data.frame(site = rep(c("a", "b"), 5)))
#' @export
nirs4all_dataset <- function(X, y = NULL, sample_ids = NULL, metadata = NULL, groups = NULL, repetition = NULL,
                             partition = "train", wavelengths = NULL, unit = "nm", task_type = NULL, folds = NULL,
                             aggregate = NULL, operands = NULL, target = NULL, name = "dataset") {
  made <- list(folds = folds, aggregate = aggregate, operands = operands, repetition = repetition)
  text <- .nirs4all_record_text(X)
  if (is.null(text)) {
    if (.nirs4all_is_path(X) || inherits(X, "nirs4allformats_dataset")) {
      read <- .nirs4all_formats(X, target)
      X <- read$X
      if (is.null(y)) y <- read$y
      if (is.null(sample_ids)) sample_ids <- read$sample_ids
      if (is.null(wavelengths) && read$axis_unit %in% c("nm", "cm-1")) {
        wavelengths <- read$wavelengths
        unit <- read$axis_unit
      }
      colnames(X) <- NULL
    } else if (!is.null(target)) stop("target names a column of a file: give the values in `y`", call. = FALSE)
    text <- .nirs4all_record(X, y, sample_ids, metadata, groups, repetition, partition, wavelengths, unit, task_type, name)
  } else if (!is.null(y) || !is.null(sample_ids) || !is.null(metadata) || !is.null(groups))
    stop("this dataset already holds its target, its names and its metadata", call. = FALSE)
  structure(c(list(record = text), made), class = "nirs4all_dataset")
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
  if (!.nirs4all_is_path(value)) return(NULL)
  if (startsWith(trimws(value), "{")) return(value)
  if (!file.exists(value)) stop("there is no dataset file `", value, "`", call. = FALSE)
  if (grepl("\\.json$", value, ignore.case = TRUE)) {
    text <- .nirs4all_read_text(value)
    if (grepl("\"nirs4all\\.dataset\\.v[0-9]+\"", text)) return(text)
  }
  if (dir.exists(value) || grepl("\\.(ya?ml|json)$", value, ignore.case = TRUE))
    stop("R does not read a folder or a configuration of a dataset yet: read its tables, and give list(X = , y = , metadata = )", call. = FALSE)
}

.nirs4all_formats <- function(source, target) {
  if (!requireNamespace("nirs4allformats", quietly = TRUE) || !requireNamespace("nirs4allio", quietly = TRUE))
    stop("the packages nirs4allformats and nirs4allio read this file: install them", call. = FALSE)
  nirs4allio::nio_from_formats(source, target)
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
  value <- .nirs4all_as_dataset(value)
  list(dataset = value$record, folds = .nirs4all_folds(value$folds), operands = .nirs4all_maybe(value$operands),
       aggregate = .nirs4all_maybe(value$aggregate), repetition = .nirs4all_maybe(value$repetition, .nirs4all_quote))
}

# One sample name stays a list.
.nirs4all_folds <- function(folds) {
  if (is.null(folds)) return(NULL)
  .nirs4all_json(lapply(folds, function(fold) {
    for (side in c("train_sample_ids", "validation_sample_ids")) fold[[side]] <- as.list(unname(as.character(unlist(fold[[side]]))))
    fold
  }))
}

.nirs4all_array <- function(dtype, shape, values)
  .nirs4all_object(dtype = .nirs4all_quote(dtype), shape = .nirs4all_quote(as.list(shape)), values = values)

.nirs4all_values <- function(values) as.character(jsonlite::toJSON(unname(values), digits = I(17L), na = "null", auto_unbox = FALSE))

.nirs4all_record <- function(X, y, sample_ids, metadata, groups, repetition, partition, wavelengths, unit, task_type, name) {
  several <- is.list(X) && !is.data.frame(X)
  if (several && (is.null(names(X)) || any(!nzchar(names(X)))))
    stop("name each source: X = list(nir = ..., vis = ...)", call. = FALSE)
  if (several && !is.null(wavelengths)) stop("`wavelengths` describes one source: give the positions as column names", call. = FALSE)
  sources <- lapply(if (several) X else list(spectra = X), .nirs4all_matrix)
  n <- nrow(sources[[1L]])
  if (any(vapply(sources, nrow, 1L) != n)) stop("all sources must have the same rows", call. = FALSE)
  metadata <- .nirs4all_columns(metadata, n)
  column <- function(name) {
    if (is.null(metadata[[name]])) stop("there is no metadata column `", name, "`", call. = FALSE)
    metadata[[name]]
  }
  ids <- .nirs4all_sample_names(sample_ids, metadata, n)
  # A column that names the rows is no metadata.
  if (is.null(sample_ids) && is.null(repetition) && identical(ids, .nirs4all_cell_text(metadata$sample_id))) metadata$sample_id <- NULL
  for (part in c(sources, list(y))) .nirs4all_check_row_names(part, ids, if (identical(part, y)) "y" else "X")
  names_of <- function(cells) ifelse(is.na(cells), paste(ids, "without a name"), .nirs4all_cell_text(cells))
  origins <- if (is.null(repetition)) ids else names_of(column(repetition))
  if (.nirs4all_is_path(groups) && n > 1L) groups <- column(groups)
  if (!is.null(groups)) {
    groups <- .nirs4all_cell_text(.nirs4all_cells(groups, "groups"))
    if (length(groups) != n || anyNA(groups)) stop("`groups` needs one group for each of the ", n, " rows", call. = FALSE)
  }
  if (!length(partition) %in% c(1L, n)) stop("`partition` needs one value, or one for each of the ", n, " rows", call. = FALSE)
  text <- function(values) .nirs4all_values(as.character(values))
  empty <- "{}"
  blocks <- Map(function(source, name) {
    bands <- colnames(source)
    named <- !is.null(bands) && !anyNA(bands) && all(nzchar(bands)) && !anyDuplicated(bands)
    if (!is.null(wavelengths) && length(wavelengths) != ncol(source))
      stop("`wavelengths` has ", length(wavelengths), " positions for ", ncol(source), " columns", call. = FALSE)
    .nirs4all_object(name = .nirs4all_quote(name), sample_ids = text(ids), representation_id = '"tabular_numeric"',
      axes = '["sample","feature"]', feature_names = if (named) text(bands) else "null",
      axis_units = if (is.null(wavelengths)) empty else .nirs4all_object(feature = .nirs4all_quote(unit)),
      axis_coordinates = if (is.null(wavelengths)) empty else
        .nirs4all_object(feature = .nirs4all_values(as.numeric(.nirs4all_numbers(wavelengths, "wavelengths")))),
      array = .nirs4all_array("float64", dim(source), .nirs4all_values(source)))
  }, sources, names(sources))
  known <- .nirs4all_targets(y, n, task_type)
  dataset <- do.call(.nirs4all_object, c(list(schema = '"nirs4all.multimodal-dataset"', schema_version = "1",
    name = .nirs4all_quote(name), sample_ids = text(ids), sources = paste0("[", paste(blocks, collapse = ","), "]"),
    groups = if (is.null(groups)) "null" else .nirs4all_array(.nirs4all_text_type(groups), n, text(groups)),
    partitions = .nirs4all_array("<U7", n, text(rep_len(partition, n))),
    metadata = if (length(metadata)) do.call(.nirs4all_object, lapply(metadata, .nirs4all_values))), known))
  .nirs4all_object(schema = '"nirs4all.dataset.v1"', schema_version = "1", origin_ids = text(origins),
    fold_ids = .nirs4all_values(rep(NA_character_, n)), dataset = dataset)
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

# The names of the rows, as IO gives them: those of the user, the column `sample_id` when it has another value in each row, or numbers.
.nirs4all_sample_names <- function(sample_ids, metadata, n) {
  if (!is.null(sample_ids)) return(.nirs4all_id_strings(sample_ids, n))
  own <- metadata$sample_id
  if (!is.null(own) && !anyNA(own) && !anyDuplicated(own)) .nirs4all_cell_text(own) else paste0("s", seq_len(n) - 1L)
}

# Metadata cells are numbers, logical values or text. An empty text is missing.
.nirs4all_cells <- function(values, what) {
  if (is.list(values)) values <- unlist(lapply(values, function(cell) if (is.null(cell)) NA else cell))
  if (inherits(values, "integer64")) return(.nirs4all_numbers(values, what))
  if (is.factor(values) || is.object(values)) values <- as.character(values)
  if (!is.atomic(values) || !is.null(dim(values))) stop(what, " must be a vector", call. = FALSE)
  if (is.character(values)) values[!nzchar(trimws(values))] <- NA
  if (is.numeric(values)) values[!is.finite(values)] <- NA
  as.vector(values)
}

.nirs4all_cell_text <- function(cells) if (is.double(cells))
  ifelse(is.na(cells), NA_character_, vapply(cells, format, "", digits = 15L, scientific = FALSE, trim = TRUE)) else
  as.character(cells)

.nirs4all_columns <- function(metadata, n) {
  if (is.null(metadata)) return(NULL)
  metadata <- as.list(metadata)
  if (is.null(names(metadata)) || any(!nzchar(names(metadata)))) stop("metadata needs named columns", call. = FALSE)
  columns <- Map(.nirs4all_cells, metadata, paste("the metadata column", names(metadata)))
  wrong <- lengths(columns) != n
  if (any(wrong)) stop("the metadata column `", names(columns)[wrong][[1L]], "` needs one value for each of the ", n, " rows", call. = FALSE)
  columns
}

.nirs4all_text_type <- function(values) paste0("<U", max(1L, nchar(values, "chars"), na.rm = TRUE))

# Numbers are measured values, and factors, text and logical values are classes. `target_mask` says which are known.
.nirs4all_targets <- function(y, n, task_type) {
  task <- .nirs4all_maybe(task_type, .nirs4all_quote)
  if (is.null(y)) return(list(y = "null", target_names = "[]", task_type = task))
  if (NROW(y) != n) stop("y has ", NROW(y), " values for ", n, " rows", call. = FALSE)
  y <- .nirs4all_numbers(y, "y")
  columns <- if (is.data.frame(y)) as.list(y) else if (is.matrix(y)) asplit(y, 2L) else list(y = y)
  classes <- !all(vapply(columns, function(column) is.numeric(column) && !is.object(column), logical(1)))
  whole <- !classes && identical(task_type, "classification")
  values <- vapply(columns, function(column) if (classes) as.character(column) else as.numeric(column), if (classes) character(n) else numeric(n))
  values <- matrix(values, n)
  known <- !is.na(values)
  if (any(is.infinite(values))) stop("y has an infinite value: write NA for one that is not measured", call. = FALSE)
  if (whole && any(values != round(values) | abs(values) > 2^53, na.rm = TRUE))
    stop("the classes in y must be whole numbers below 2^53, or text", call. = FALSE)
  if (any(known)) values[!known] <- values[known][[1L]] else values[] <- 0
  shape <- if (is.null(dim(y))) n else dim(values)
  flat <- function(cells) if (length(shape) == 1L) cells[, 1L] else cells
  labels <- names(columns)
  if (is.null(labels) || any(!nzchar(labels))) labels <- if (ncol(values) == 1L) "y" else paste0("y", seq_len(ncol(values)) - 1L)
  if (is.null(task) && classes) task <- '"classification"'
  list(y = .nirs4all_array(if (classes) .nirs4all_text_type(values) else if (whole) "int64" else "float64", shape,
                           .nirs4all_values(flat(values))),
       target_mask = if (!all(known)) .nirs4all_array("bool", shape, .nirs4all_values(flat(known))),
       target_names = .nirs4all_values(labels), task_type = task)
}

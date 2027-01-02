# A dataset of R for Core: a frame with the matrices, and a column for what each row has. IO has the rules.
#
# The object keeps the matrices and `view`, what IO knows of their rows. The environment `made` has the file of this dataset that
# each call reads, which is written again when it is no longer there. A record that the user wrote stays in `written`, with
# what stands `beside` it.

#' Name the rows, the target and the metadata of some spectra
#'
#' You rarely need this function: [nirs4all_run()] and [nirs4all_predict()] read a file, a folder, a
#' configuration, or `list(X = X, y = y)` with the arguments below.
#' Use [nirs4all_rows()] to inspect or edit an array or file dataset before training.
#' @param X The spectra: a numeric matrix or data frame with one row for each sample, or a list of them for
#'   several sources. Or files, which IO reads: the path of a table or of a file of an instrument, of a folder, or of a
#'   configuration in YAML or JSON; several paths; or the configuration as a list, as `list(train_x = "X.csv", train_y = "y.csv")`.
#'   The configuration can also hold matrices or data frames in place of files. Or give the record of IO as a list or as JSON text. `NA` is a missing value, which the `na_policy` of a recipe reads.
#'   Numeric column names normally give wavelengths in nm. IO treats V1 through Vn in order as column numbers
#'   for both bands and targets. Other orders keep their names, such as V2, V1.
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
#' @param feature_names Names in place of wavelengths. For several sources, give a list of vectors.
#' @param target_names Names of the columns of the target.
#' @param wavelengths The position of each column, or one vector for each source.
#' @param unit The unit of `wavelengths` or of the names of the columns: `"nm"` or `"cm-1"`. By default the unit that the
#'   names write, and `"nm"` for `wavelengths`. Names that are bare numbers have no unit.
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
                             partition = NULL, wavelengths = NULL, unit = NULL, task_type = NULL, folds = NULL,
                             aggregate = NULL, operands = NULL, target = NULL, name = NULL, independent_unit_ids = NULL,
                             feature_names = NULL, target_names = NULL) {
  if (nargs() == 1L && is.list(X) && !is.data.frame(X) && "X" %in% names(X)) return(.nirs4all_as_dataset(X))
  held <- inherits(X, "nirs4all_dataset")
  if (held && nargs() == 1L) return(X)
  written <- if (!held) .nirs4all_record_text(X)
  if (held || !is.null(written)) {
    if (!is.null(y) || !is.null(sample_ids) || !is.null(metadata) || !is.null(groups) || !is.null(partition) || !is.null(independent_unit_ids) ||
        !is.null(target) || !is.null(feature_names) || !is.null(wavelengths) || !is.null(unit) || !is.null(target_names))
      stop("this dataset already holds its target, its names, its partitions and its metadata", call. = FALSE)
    data <- if (held) X else .nirs4all_new_dataset(written = written)
    settings <- .nirs4all_given(name = name, task_type = task_type, repetition = repetition, aggregate = aggregate)
    if (!missing(folds)) settings["folds"] <- list(folds)
    if (length(settings)) data <- .nirs4all_settle(data, settings)
    if (!missing(operands)) data["operands"] <- list(.nirs4all_maybe(operands))
    return(data)
  }
  tables <- .nirs4all_tables(X)
  files <- .nirs4all_files(tables$X)
  sources <- if (is.null(files)) .nirs4all_sources(X)
  ids <- if (!is.null(sample_ids)) .nirs4all_row_ids(sample_ids)
  for (part in sources$matrices) .nirs4all_check_row_names(part, ids, "X")
  .nirs4all_check_row_names(y, ids, "y")
  targets <- .nirs4all_targets(y)
  labels <- if (!is.null(target_names)) list(names = as.character(target_names)) else if (!is.null(y)) .nirs4all_column_names(y)
  partition <- if (is.list(partition)) lapply(partition, function(rows) as.list(as.integer(rows) - 1L)) else if (!is.null(partition)) as.character(partition)
  rows <- .nirs4all_given(
    name = if (is.null(name) && is.null(files)) "dataset" else name, wavelengths = .nirs4all_listed(.nirs4all_numbers(wavelengths, "wavelengths")),
    unit = unit, feature_names = .nirs4all_listed(feature_names), task_type = task_type,
    target_names = if (!is.null(labels)) as.list(labels$names), counted_targets = labels$counted,
    partitions = if (is.list(partition) || length(partition) == 1L) as.list(partition), groups = if (.nirs4all_is_path(groups)) groups,
    repetition = repetition, independent_unit_ids = independent_unit_ids, aggregate = aggregate, folds = .nirs4all_folds(folds))
  columns <- c(list(row.name = ids, row.partition = if (!is.list(partition) && length(partition) != 1L) partition,
                    row.group = if (!is.null(groups) && !.nirs4all_is_path(groups)) .nirs4all_cells(groups, "groups")),
               .nirs4all_numbered("target.", targets), .nirs4all_metadata_columns(metadata))
  columns <- Filter(Negate(is.null), columns)
  operands <- .nirs4all_maybe(operands)
  if (is.null(files))
    return(.nirs4all_read_dataset(list(), operands, .nirs4all_frame_of(list(rows = rows, sources = sources$described), columns, sources$matrices)))
  beside <- .nirs4all_frame_of(if (length(tables$labels)) list(tables = tables$labels), columns, tables$arrays, tables = tables$tables)
  .nirs4all_read_dataset(list(input = files, target = .nirs4all_maybe(target, .nirs4all_quote), rows = if (length(rows)) .nirs4all_json(rows)),
                         operands, beside)
}

.nirs4all_new_dataset <- function(...) structure(list(..., made = new.env(parent = emptyenv())), class = "nirs4all_dataset")

# The dataset that Core reads: files, which `request` names with the frame `given` beside them, or `given` alone, a frame with the
# matrices of the user or the `path` of a file of Core. Only the answer for files has the matrices.
.nirs4all_read_dataset <- function(request, operands, given) {
  of_files <- length(request) > 0L
  framed <- inherits(given, "nirs4all_frame")
  file <- if (framed) .nirs4all_temporary(".n4f") else given
  answer <- if (of_files) file else .nirs4all_temporary(".n4f")
  if (framed && !of_files) .nirs4all_write_frame(given, file$path)
  request <- do.call(.nirs4all_object, c(request, list(operands = operands, editable = "true")))
  .nirs4all_warn(.nirs4all_call("dataset", stats::setNames(list(answer$path), if (of_files) "output_data" else "output_view"), request,
                                data = list(if (of_files) given else file$path)))
  read <- .nirs4all_read_frame(answer$path)
  holder <- if (of_files) read else if (framed) given else .nirs4all_read_frame(file$path)
  sources <- holder$record[["dataset"]]$dataset$sources
  matrices <- unname(if (is.null(sources)) holder$arrays else holder$arrays[vapply(sources, function(source) source$array$array, 0) + 1])
  # IO puts the rows of one partition together.
  order <- read$tables$order$row
  if (!of_files && !is.null(order)) matrices <- lapply(matrices, function(X) X[order + 1L, , drop = FALSE])
  data <- .nirs4all_new_dataset(view = read$files$view, matrices = matrices, operands = operands)
  made <- .subset2(data, "made")
  made$file <- file
  data
}

# The file of a dataset, which Core reads in each call.
.nirs4all_data_file <- function(data) {
  made <- .subset2(data, "made")
  if (!is.null(made$file) && file.exists(made$file$path)) return(made$file$path)
  file <- .nirs4all_temporary(".n4f")
  written <- .subset2(data, "written")
  if (is.null(written)) .nirs4all_write_frame(.nirs4all_on_view(data, matrices = TRUE), file$path) else
    .nirs4all_warn(.nirs4all_call("dataset", list(output_data = file$path), .nirs4all_object(
      input = written, rows = if (length(.subset2(data, "beside"))) .nirs4all_json(.subset2(data, "beside")))))
  made$file <- file
  file$path
}

# The rows of a record that the user wrote are read when a question or a change needs them.
.nirs4all_editable <- function(data) {
  data <- .nirs4all_as_dataset(data)
  if (is.null(.subset2(data, "written"))) return(data)
  made <- .subset2(data, "made")
  if (is.null(made$editable)) made$editable <- {
    .nirs4all_data_file(data)
    .nirs4all_read_dataset(list(), .subset2(data, "operands"), made$file)
  }
  made$editable
}

# Other declarations. Those of a run stand beside a record that the user wrote.
.nirs4all_settle <- function(data, settings) {
  written <- .subset2(data, "written")
  if (is.null(written) || "task_type" %in% names(settings)) return(.nirs4all_edit(data, "declare", settings))
  beside <- as.list(.subset2(data, "beside"))
  if ("folds" %in% names(settings)) settings["folds"] <- list(.nirs4all_folds(settings$folds))
  beside[names(settings)] <- settings
  .nirs4all_new_dataset(written = written, beside = Filter(Negate(is.null), beside), operands = .subset2(data, "operands"))
}

#' @export
`$.nirs4all_dataset` <- function(x, name) {
  if (name != "record") return(.subset2(x, name))
  if (!is.null(.subset2(x, "written"))) return(.subset2(x, "written"))
  text <- .nirs4all_temporary(".json")
  .nirs4all_call("dataset", list(record = text$path), data = list(x))
  .nirs4all_read_text(text$path)
}

#' @export
print.nirs4all_dataset <- function(x, ...) {
  summary <- .nirs4all_call("dataset", data = list(x))$summary
  cat("<dataset ", summary$name, ": ", summary$samples, " samples, sources ", paste(vapply(summary$sources, `[[`, "", "name"), collapse = ", "),
      ">\n", sep = "")
  invisible(x)
}

.nirs4all_is_path <- function(value) is.character(value) && is.null(dim(value)) && length(value) == 1L

# The text of a record, or NULL for another value.
.nirs4all_record_text <- function(value) {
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

# A configuration can hold tables in place of files. Their cells go in a frame, as `tables` or `arrays`, and the configuration has
# their names there. `labels` says what the user calls their columns.
.nirs4all_tables <- function(X) {
  found <- list(X = X, labels = list(), tables = list(), arrays = list())
  keys <- grep("^((train|val|test)_(x|y|groups?|m|(sample)?meta(data)?)|metadata)$", names(X), value = TRUE)
  if (is.list(X) && !is.data.frame(X)) for (key in keys) {
    value <- X[[key]]
    if (is.character(value) && is.null(dim(value)) || is.null(value)) next
    if (is.list(value) && !is.data.frame(value)) {
      if (is.null(names(value)) || any(names(value) %in% c("input", "path", "file"))) next
      value <- as.data.frame(value, check.names = FALSE)
    }
    value <- .nirs4all_numbers(value, key)
    labels <- .nirs4all_column_names(value)
    name <- paste0("<", key, ">")
    found$X[[key]] <- name
    found$labels[[name]] <- .nirs4all_given(columns = .nirs4all_listed(labels$names), named = !is.null(labels$names), counted = labels$counted)
    if (endsWith(key, "_x") && is.matrix(value) && is.numeric(value)) found$arrays[[name]] <- value else {
      columns <- lapply(unname(.nirs4all_columns(value)), .nirs4all_cells, what = key)
      found$tables[[name]] <- stats::setNames(columns, seq_along(columns) - 1L)
    }
  }
  found
}

# What a user gives as one dataset: an object of nirs4all_dataset(), its arguments in a list, or its first argument.
.nirs4all_as_dataset <- function(value) {
  if (inherits(value, "nirs4all_dataset")) return(value)
  if (is.list(value) && !is.data.frame(value) && "X" %in% names(value)) return(do.call(nirs4all_dataset, value))
  nirs4all_dataset(value)
}

# One sample name stays a list.
.nirs4all_folds <- function(folds) if (!is.null(folds)) lapply(unname(folds), function(fold) {
  for (side in c("train_sample_ids", "validation_sample_ids")) fold[[side]] <- as.list(unname(as.character(unlist(fold[[side]]))))
  fold
})

# A vector, or several, as lists: one value stays a list.
.nirs4all_listed <- function(values) if (is.list(values)) lapply(unname(values), .nirs4all_listed) else if (!is.null(values)) as.list(unname(values))

.nirs4all_numbered <- function(word, values) if (length(values)) stats::setNames(values, paste0(word, seq_along(values) - 1L))

# R displays V1 through Vn on a default data frame. Keep all other labels as written.
.nirs4all_column_names <- function(table) {
  labels <- colnames(table)
  if (length(labels) && identical(labels, paste0("V", seq_along(labels)))) return(list(counted = TRUE))
  list(names = if (length(labels)) labels)
}

# The matrices and what the user says of their columns.
.nirs4all_sources <- function(X) {
  several <- is.list(X) && !is.data.frame(X)
  matrices <- lapply(if (several) X else list(X), .nirs4all_matrix)
  names <- if (is.null(names(matrices))) rep("", length(matrices)) else names(matrices)
  described <- Map(function(source, name, number) {
    labels <- .nirs4all_column_names(source)
    .nirs4all_given(name = if (nzchar(name)) name, columns = .nirs4all_listed(labels$names), counted = labels$counted, values = list(array = number))
  }, matrices, names, seq_along(matrices) - 1L)
  list(matrices = stats::setNames(matrices, seq_along(matrices)), described = unname(described))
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

# Cells of one kind: numbers, logical values or text.
.nirs4all_cells <- function(values, what) {
  if (is.list(values) && !length(values)) return(logical())
  if (is.list(values)) values <- unlist(lapply(values, function(cell) if (is.null(cell)) NA else cell))
  if (inherits(values, "integer64")) {
    .nirs4all_numbers(values, what)
    return(values)
  }
  if (is.factor(values) || is.object(values)) values <- as.character(values)
  if (!is.atomic(values) || !is.null(dim(values))) stop(what, " must be a vector", call. = FALSE)
  as.vector(values)
}

# The names of rows in one vector. Text and whole numbers can stand in one list.
.nirs4all_row_ids <- function(ids) {
  ids <- .nirs4all_id_cells(ids)
  if (is.list(ids)) as.character(unlist(ids)) else ids
}

.nirs4all_columns <- function(table) if (is.data.frame(table)) as.list(table) else
  if (is.matrix(table)) lapply(seq_len(ncol(table)), function(i) table[, i]) else list(if (is.null(dim(table))) table else c(table))

.nirs4all_metadata_columns <- function(metadata) {
  if (!length(metadata)) return(NULL)
  metadata <- as.list(metadata)
  if (is.null(names(metadata)) || any(!nzchar(names(metadata)))) stop("metadata needs named columns", call. = FALSE)
  columns <- Map(.nirs4all_cells, metadata, paste("the metadata column", names(metadata)))
  stats::setNames(columns, paste0("metadata.", names(metadata)))
}

# The cells of each target. Each column of a data frame keeps its type.
.nirs4all_targets <- function(y) if (!is.null(y)) lapply(unname(.nirs4all_columns(.nirs4all_numbers(y, "y"))), function(column) {
  if (is.numeric(column) && any(is.infinite(column))) stop("y has an infinite value: write NA for one that is not measured", call. = FALSE)
  .nirs4all_cells(column, "y")
})

# Questions and changes: R keeps the matrices, and IO knows the rows -----------------------------

# The request on a dataset: its rows, the `options`, and the lists of these options as `columns`.
.nirs4all_on_view <- function(data, options = list(), columns = list(), matrices = FALSE) {
  long <- vapply(options$selector, function(value) !is.null(value) && is.atomic(value) && length(value) != 1L, NA)
  if (any(long)) columns <- c(columns, stats::setNames(options$selector[long], paste0("selector.", names(long)[long])))
  options$selector <- if (!all(long)) options$selector[!long]
  arrays <- if (matrices) stats::setNames(.subset2(data, "matrices"), seq_along(.subset2(data, "matrices")))
  .nirs4all_frame_of(if (length(options)) list(options = options), columns, arrays, list(view = .subset2(data, "view")))
}

# The answer to a question: a `record`, and its lists in `columns`. Cells of several kinds come in the record.
.nirs4all_dataset_ask <- function(data, ask, ...) {
  answer <- .nirs4all_call(ask, record = .nirs4all_on_view(.nirs4all_editable(data), .nirs4all_given(...)))
  listed <- answer$record[grepl("^(target|metadata|values)([.]|$)", names(answer$record))]
  list(record = answer$record, columns = c(.nirs4all_all_columns(answer), lapply(listed, .nirs4all_cells, what = "a column")))
}

.nirs4all_edit <- function(data, change, options = list(), columns = list(), X = NULL) {
  data <- .nirs4all_editable(data)
  matrices <- .subset2(data, "matrices")
  if (!is.null(X)) {
    more <- .nirs4all_sources(X)
    options$sources <- lapply(more$described, function(source) .nirs4all_record(source[names(source) != "values"]))
    options$shapes <- lapply(unname(more$matrices), dim)
  }
  if ("folds" %in% names(options)) {
    folds <- .nirs4all_folds(options$folds)
    options$folds <- lapply(folds, function(fold) fold$fold_id)
    options$fold_repetitions <- .nirs4all_fold_repetitions(folds)
    for (i in seq_along(folds)) for (side in c("train", "validation"))
      columns[[paste("fold", i - 1L, side, sep = ".")]] <- as.character(unlist(folds[[i]][[paste0(side, "_sample_ids")]]))
  }
  made <- .nirs4all_call(change, record = .nirs4all_on_view(data, options, columns))
  for (message in c(made$record$warning, made$record$earlier)) warning(message, call. = FALSE)
  if (!is.null(X)) {
    added <- lapply(made$record$order, function(part) {
      rows <- more$matrices[[part$source + 1L]]
      if (is.null(part$columns)) rows else rows[, unlist(part$columns) + 1L, drop = FALSE]
    })
    matrices <- if (length(matrices)) Map(rbind, matrices, added) else added
  }
  .nirs4all_new_dataset(view = made$files$view, matrices = matrices, operands = .subset2(data, "operands"))
}

# The cross-validation of each fold, when there are several.
.nirs4all_fold_repetitions <- function(folds) {
  numbers <- lapply(folds, function(fold) if (is.null(fold$metadata$repetition)) 0L else as.integer(fold$metadata$repetition))
  if (any(unlist(numbers) != 0L)) numbers
}

#' Read or change the rows of a dataset
#'
#' Positions start at one. Select by partition, sample id, tag or metadata column.
#' Conditions in `selector` must all hold. Use a vector for alternatives, or a comparison
#' such as `">=2"` or `"1..3"` for numbers. Copies follow their originals.
#' @param data A [nirs4all_dataset()].
#' @param selector Named list of conditions.
#' @param settings Named list of settings for `nirs4all_declare` such as
#'   `repetition`, `aggregate`, `groups`, `independent_unit_ids`, `identity`, `task_type`,
#'   `signal_type` or `header_unit`.
#' @param include_augmented Include copies of the selected rows.
#' @param column,name Name of a metadata column or a tag.
#' @param values Values of the column, tag or targets.
#' @param sample_ids Sample ids of the marked or added rows. For `nirs4all_x_rows`, the ids to read in the given order, including any copies.
#' @param X Spectra to append, one matrix or a list of matrices.
#' @param indexes Named list with partition and sample ids in `sample`.
#' @param feature_names Names in place of wavelengths. For several sources, give a list of vectors.
#' @param wavelengths Positions of the columns of `X`, as for [nirs4all_dataset()].
#' @param augmentation Name of the copies.
#' @param count Number of copies per selected row.
#' @param metadata A data frame or a named list of columns, as for [nirs4all_dataset()].
#' @param method Encoding of the column, `"label"` or `"onehot"`.
#' @param folds Folds as for [nirs4all_dataset()].
#' @param unit Band unit (`"nm"` or `"cm-1"`). For `nirs4all_bands()`, `NULL` keeps the original values.
#'   For `nirs4all_add_samples()`, this specifies the unit of `wavelengths`.
#' @param src Source number, starting at one.
#' @return A data frame of rows or metadata, a matrix of spectra or targets, a
#'   vector of bands or tags, or a list for a summary or encoding. Changes return
#'   a new dataset to pass to [nirs4all_run()].
#' @examples
#' \dontrun{
#' d <- nirs4all_dataset(matrix(1:12, 4), metadata = list(site = c("A","A","B","B")))
#' d <- nirs4all_declare(d, list(repetition = "site"))
#' nirs4all_rows(d, list(partition = "train", site = "A"))
#' }
#' @export
nirs4all_rows <- function(data, selector = list(), include_augmented = TRUE) {
  columns <- .nirs4all_dataset_ask(data, "rows", selector = selector, include_augmented = include_augmented)$columns
  columns$position <- as.integer(columns$position) + 1L
  as.data.frame(columns)
}

#' @rdname nirs4all_rows
#' @export
nirs4all_x <- function(data, selector = list(), include_augmented = TRUE) {
  rows <- nirs4all_rows(data, selector, include_augmented = include_augmented)$position
  .nirs4all_spectra(data, rows)
}

#' @rdname nirs4all_rows
#' @export
nirs4all_x_rows <- function(data, sample_ids) {
  options <- list(sample = .nirs4all_row_ids(sample_ids))
  rows <- .nirs4all_call("dataset_places", record = .nirs4all_on_view(.nirs4all_editable(data), columns = options))$tables[[1L]]$position
  .nirs4all_spectra(data, rows + 1L)
}

.nirs4all_spectra <- function(data, rows) {
  blocks <- lapply(.subset2(.nirs4all_editable(data), "matrices"), function(X) X[rows, , drop = FALSE])
  if (length(blocks) == 1L) blocks[[1L]] else do.call(cbind, blocks)
}

#' @rdname nirs4all_rows
#' @export
nirs4all_y <- function(data, selector = list(), include_augmented = TRUE) {
  columns <- .nirs4all_dataset_ask(data, "y", selector = selector, include_augmented = include_augmented)$columns
  if (length(columns)) unname(do.call(cbind, columns[paste0("target.", seq_along(columns) - 1L)])) else matrix(numeric(), 0L, 0L)
}

#' @rdname nirs4all_rows
#' @export
nirs4all_metadata <- function(data, selector = list(), include_augmented = TRUE) {
  columns <- .nirs4all_dataset_ask(data, "metadata", selector = selector, include_augmented = include_augmented)$columns
  as.data.frame(stats::setNames(columns, substring(names(columns), nchar("metadata.") + 1L)), check.names = FALSE)
}

#' @rdname nirs4all_rows
#' @export
nirs4all_metadata_numeric <- function(data, column, selector = list(), method = "label", include_augmented = TRUE) {
  answer <- .nirs4all_dataset_ask(data, "metadata_numeric", column = column, method = method, selector = selector, include_augmented = include_augmented)
  columns <- answer$columns
  how <- answer$record$how
  how$classes <- columns$classes
  # One column for each class with `"onehot"`.
  values <- columns[["values"]]
  if (is.null(values)) values <- unname(do.call(cbind, columns[paste0("values.", seq_along(how$classes) - 1L)]))
  list(values = values, how = how)
}

#' @rdname nirs4all_rows
#' @export
nirs4all_dataset_summary <- function(data) {
  answer <- .nirs4all_dataset_ask(data, "dataset_summary")
  summary <- answer$record
  summary$folds <- lapply(seq_along(summary$folds), function(i) {
    rows <- function(side) as.list(as.character(answer$columns[[paste("fold", i - 1L, side, sep = ".")]]))
    repetition <- summary$fold_repetitions[[i]]
    c(list(fold_id = summary$folds[[i]], train_sample_ids = rows("train"), validation_sample_ids = rows("validation")),
      if (repetition > 0L) list(metadata = list(repetition = repetition)))
  })
  summary[setdiff(names(summary), c("fold_repetitions", "repetitions"))]
}

#' @rdname nirs4all_rows
#' @export
nirs4all_bands <- function(data, unit = NULL, src = 1L) .nirs4all_dataset_ask(data, "bands", unit = unit, src = src - 1L)$columns$bands

#' @rdname nirs4all_rows
#' @export
nirs4all_get_tag <- function(data, name, selector = list()) .nirs4all_dataset_ask(data, "get_tag", name = name, selector = selector)$columns[["values"]]

#' @rdname nirs4all_rows
#' @export
nirs4all_set_tag <- function(data, name, sample_ids, values) {
  values <- .nirs4all_cells(values, name)
  .nirs4all_edit(data, "set_tag", c(list(name = name), if (length(values) == 1L) list(values = values)),
                 c(list(sample = .nirs4all_row_ids(sample_ids)), if (length(values) != 1L) list(values = values)))
}

#' @rdname nirs4all_rows
#' @export
nirs4all_remove_tag <- function(data, name) .nirs4all_edit(data, "remove_tag", list(name = name))

#' @rdname nirs4all_rows
#' @export
nirs4all_set_folds <- function(data, folds) .nirs4all_edit(data, "set_folds", list(folds = folds))

#' @rdname nirs4all_rows
#' @export
nirs4all_declare <- function(data, settings) {
  if (!is.null(settings$src)) settings$src <- settings$src - 1L
  by_row <- !is.null(settings$groups) && !.nirs4all_is_path(settings$groups)
  .nirs4all_edit(data, "declare", if (by_row) settings[names(settings) != "groups"] else settings,
                 if (by_row) list(groups = .nirs4all_cells(settings$groups, "groups")) else list())
}

#' @rdname nirs4all_rows
#' @export
nirs4all_add_metadata <- function(data, metadata) .nirs4all_edit(data, "add_metadata", columns = .nirs4all_metadata_columns(metadata))

#' @rdname nirs4all_rows
#' @export
nirs4all_add_metadata_column <- function(data, column, values)
  .nirs4all_edit(data, "add_metadata_column", list(column = column), list(values = .nirs4all_cells(values, column)))

#' @rdname nirs4all_rows
#' @export
nirs4all_update_metadata <- function(data, column, values, selector = list(), include_augmented = TRUE)
  .nirs4all_edit(data, "update_metadata", list(column = column, selector = selector, include_augmented = include_augmented),
                 list(values = .nirs4all_cells(values, column)))

#' @rdname nirs4all_rows
#' @export
nirs4all_add_targets <- function(data, values) {
  labels <- .nirs4all_column_names(values)
  .nirs4all_edit(data, "add_targets", .nirs4all_given(target_names = .nirs4all_listed(labels$names), counted_targets = labels$counted),
                 .nirs4all_numbered("target.", .nirs4all_targets(values)))
}

#' @rdname nirs4all_rows
#' @export
nirs4all_add_samples <- function(data, X, indexes = list(), wavelengths = NULL, unit = NULL, feature_names = NULL) {
  if (!is.null(indexes$sample)) indexes$sample <- .nirs4all_row_ids(indexes$sample)
  long <- names(indexes) == "sample" | lengths(indexes) != 1L
  options <- .nirs4all_given(wavelengths = .nirs4all_listed(.nirs4all_numbers(wavelengths, "wavelengths")), unit = unit,
                             feature_names = .nirs4all_listed(feature_names))
  .nirs4all_edit(data, "add_samples", c(indexes[!long], options), indexes[long], X)
}

#' @rdname nirs4all_rows
#' @export
nirs4all_augment_samples <- function(data, X, augmentation, selector = list(), count = 1L) {
  one <- length(count) == 1L
  .nirs4all_edit(data, "augment_samples", c(list(augmentation = augmentation, selector = selector), if (one) list(count = count)),
                 if (one) list() else list(count = count), X)
}

#' @rdname nirs4all_rows
#' @param redetect Ask Methods even if the source has a declared signal.
#' @export
nirs4all_signal_type <- function(data, src = 1L, redetect = FALSE)
  .nirs4all_call("signal_type", list(methods_library = .nirs4all_library(needed = FALSE)),
                 .nirs4all_on_view(.nirs4all_editable(data), list(src = src - 1L, redetect = redetect), matrices = TRUE))$record

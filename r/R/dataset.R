# A dataset of R as the record of IO, `nirs4all.dataset.v1`. R turns its values into JSON, and IO has the rules.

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
  record <- if (!held) .nirs4all_record_text(X)
  if (held || !is.null(record)) {
    if (!is.null(y) || !is.null(sample_ids) || !is.null(metadata) || !is.null(groups) || !is.null(partition) || !is.null(independent_unit_ids) ||
        !is.null(target) || !is.null(feature_names) || !is.null(wavelengths) || !is.null(unit) || !is.null(target_names))
      stop("this dataset already holds its target, its names, its partitions and its metadata", call. = FALSE)
    if (!is.null(attr(X, "view"))) {
      fields <- Filter(Negate(is.null), list(name = name, task_type = task_type, repetition = repetition, aggregate = aggregate))
      if (!missing(folds)) fields$folds <- .nirs4all_decode(.nirs4all_folds(folds))
      if (!missing(operands)) attr(X, "inputs") <- .nirs4all_maybe(operands)
      changed <- .nirs4all_edit(X, "declare", fields)
      data <- .nirs4all_as_dataset(changed)
      attr(data, "view") <- attr(changed, "view")
      return(data)
    }
    data <- if (held) X else structure(list(record = record), class = "nirs4all_dataset")
    if (!missing(folds)) data$folds <- .nirs4all_maybe(folds, .nirs4all_folds)
    if (!missing(operands)) data$operands <- .nirs4all_maybe(operands)
    if (!missing(aggregate)) data$aggregate <- .nirs4all_maybe(aggregate, .nirs4all_name_or)
    if (!missing(repetition)) data$repetition <- .nirs4all_maybe(repetition, .nirs4all_quote)
    return(data)
  }
  tables <- list()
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
    columns <- if (is.data.frame(value)) .nirs4all_columns(value) else if (is.matrix(value)) asplit(value, 2L) else list(.nirs4all_cells(value, key))
    rows <- lapply(seq_along(columns[[1L]]), function(i) unname(lapply(columns, `[[`, i)))
    X[[key]] <- paste0("<", key, ">")
    tables[[length(tables) + 1L]] <- .nirs4all_object(name = .nirs4all_quote(X[[key]]), columns = labels$names,
      counted = labels$counted, rows = .nirs4all_json(rows))
  }
  files <- .nirs4all_files(X)
  sources <- if (is.null(files)) .nirs4all_sources(X)
  metadata <- .nirs4all_columns(metadata)
  ids <- if (!is.null(sample_ids)) .nirs4all_id_cells(sample_ids)
  for (part in sources$matrices) .nirs4all_check_row_names(part, ids, "X")
  .nirs4all_check_row_names(y, ids, "y")
  known <- .nirs4all_targets(y)
  quoted <- function(value) .nirs4all_maybe(value, .nirs4all_quote)
  rows <- .nirs4all_object(
    name = quoted(if (is.null(name) && !is.null(sources)) "dataset" else name), sources = sources$described,
    wavelengths = .nirs4all_maybe(.nirs4all_numbers(wavelengths, "wavelengths"), .nirs4all_values), unit = quoted(unit),
    feature_names = .nirs4all_maybe(feature_names, .nirs4all_values),
    sample_ids = .nirs4all_maybe(ids, function(x) .nirs4all_quote(as.list(x))), targets = known$targets,
    counted_targets = if (is.null(target_names)) known$counted, target_names = if (is.null(target_names)) known$names else .nirs4all_values(as.character(target_names)), task_type = quoted(task_type),
    metadata = if (length(metadata)) do.call(.nirs4all_object, lapply(metadata, .nirs4all_values)),
    groups = if (.nirs4all_is_path(groups)) quoted(groups) else .nirs4all_maybe(groups, function(groups) .nirs4all_values(.nirs4all_cells(groups, "groups"))),
    partitions = .nirs4all_maybe(partition, .nirs4all_partitions), repetition = quoted(repetition), independent_unit_ids = quoted(independent_unit_ids),
    folds = .nirs4all_maybe(folds, .nirs4all_folds), aggregate = .nirs4all_maybe(aggregate, .nirs4all_name_or))
  .nirs4all_read_dataset(rows, sources$matrices, .nirs4all_maybe(operands), files, quoted(target), TRUE, tables)
}

.nirs4all_read_dataset <- function(rows, matrices, operands, files = NULL, target = NULL, editable = FALSE, tables = list()) {
  text <- tempfile(fileext = ".json")
  on.exit(unlink(text))
  read <- .nirs4all_warn(.nirs4all_call("dataset", list(record = text), .nirs4all_object(input = files, target = target, rows = rows,
    tables = if (length(tables)) .nirs4all_list(tables), matrices = if (length(matrices)) .nirs4all_list(vapply(matrices, .nirs4all_values, "")), operands = operands, editable = .nirs4all_json(editable))))
  if (length(read$order)) matrices <- lapply(matrices, function(X) X[unlist(read$order) + 1L, , drop = FALSE])
  beside <- lapply(read[intersect(c("folds", "operands", "aggregate", "repetition", "row_numbers"), names(read))],
                   function(part) if (is.character(part)) .nirs4all_quote(part) else .nirs4all_json(part))
  structure(c(list(record = .nirs4all_read_text(text)), beside), class = "nirs4all_dataset", view = read$view, matrices = matrices, inputs = operands)
}

#' @export
print.nirs4all_dataset <- function(x, ...) {
  record <- .nirs4all_decode(.nirs4all_dataset_text(x))$dataset
  cat("<dataset ", record$name, ": ", length(record$sample_ids), " samples, sources ",
      paste(vapply(record$sources, `[[`, "", "name"), collapse = ", "), ">\n", sep = "")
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

# What a user gives as one dataset: an object of nirs4all_dataset(), its arguments in a list, or its first argument.
.nirs4all_as_dataset <- function(value) {
  if (inherits(value, "nirs4all_dataset")) {
    if (!is.null(value$record)) return(value)
    return(.nirs4all_read_dataset(.nirs4all_dataset_ask(value, "dataset_declared"), attr(value, "matrices"), attr(value, "inputs")))
  }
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

# R displays V1 through Vn on a default data frame. Keep all other labels as written.
.nirs4all_column_names <- function(table) {
  labels <- colnames(table)
  if (length(labels) && identical(labels, paste0("V", seq_along(labels)))) return(list(counted = "true"))
  list(names = if (length(labels)) .nirs4all_values(labels))
}

# The matrices and what the user says of their columns.
.nirs4all_sources <- function(X) {
  several <- is.list(X) && !is.data.frame(X)
  matrices <- lapply(if (several) X else list(X), .nirs4all_matrix)
  names <- if (is.null(names(matrices))) rep("", length(matrices)) else names(matrices)
  described <- Map(function(source, name) {
    labels <- .nirs4all_column_names(source)
    .nirs4all_object(name = if (nzchar(name)) .nirs4all_quote(name), columns = labels$names, counted = labels$counted)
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
  if (is.list(values) && !length(values)) return(logical())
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

# Keep the type of each column of a data frame, including factor labels.
.nirs4all_targets <- function(y) {
  if (is.null(y)) return(NULL)
  y <- .nirs4all_numbers(y, "y")
  columns <- if (is.data.frame(y)) as.list(y) else if (is.matrix(y)) asplit(y, 2L) else list(y)
  cells <- function(column) {
    if (is.numeric(column) && any(is.infinite(column))) stop("y has an infinite value: write NA for one that is not measured", call. = FALSE)
    .nirs4all_values(if (is.object(column)) as.character(column) else as.vector(column))
  }
  c(list(targets = .nirs4all_list(vapply(columns, cells, ""))), .nirs4all_column_names(y))
}

# The host keeps the matrices. IO selects row positions and edits the declarations.
.nirs4all_dataset_ask <- function(data, ask, ...) {
  .nirs4all_call(ask, record = list(view = attr(data, "view"), options = list(...)))$answer
}

.nirs4all_matrices <- function(data) {
  matrices <- attr(data, "matrices")
  if (!is.null(matrices)) return(matrices)
  lapply(.nirs4all_decode(data$record)$dataset$sources, function(src)
    do.call(rbind, lapply(src$array$values, .nirs4all_cells, what = "X")))
}

.nirs4all_edit <- function(data, change, options, X = NULL, wavelengths = NULL, unit = NULL, feature_names = NULL) {
  matrices <- .nirs4all_matrices(data)
  if (!is.null(X)) {
    more <- .nirs4all_sources(X)
    options$sources <- .nirs4all_decode(more$described)
    if (!is.null(feature_names)) options$feature_names <- as.list(feature_names)
    if (!is.null(wavelengths)) options$wavelengths <- as.list(.nirs4all_numbers(wavelengths, "wavelengths"))
    if (!is.null(unit)) options$unit <- unit
    options$shapes <- lapply(more$matrices, dim)
  }
  made <- .nirs4all_call(change, record = list(view = attr(data, "view"), options = options))
  for (message in c(made$warning, made$earlier)) warning(message, call. = FALSE)
  if (!is.null(X)) matrices <- Map(function(old, part) {
    rows <- more$matrices[[part$source + 1L]]
    if (length(part$columns)) rows <- rows[, unlist(part$columns) + 1L, drop = FALSE]
    rbind(old, rows)
  }, matrices, made$order)
  structure(list(), class = "nirs4all_dataset", view = made$view, matrices = matrices, inputs = attr(data, "inputs"))
}

.nirs4all_table <- function(columns) as.data.frame(lapply(columns, .nirs4all_cells, what = "column"), check.names = FALSE)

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
  table <- .nirs4all_table(.nirs4all_dataset_ask(data, "rows", selector = selector, include_augmented = include_augmented))
  table$position <- as.integer(table$position) + 1L
  table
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
  rows <- .nirs4all_dataset_ask(data, "dataset_places", sample = as.list(.nirs4all_id_cells(sample_ids)))
  .nirs4all_spectra(data, as.integer(unlist(rows)) + 1L)
}

.nirs4all_spectra <- function(data, rows) {
  blocks <- lapply(.nirs4all_matrices(data), function(X) X[rows, , drop = FALSE])
  if (length(blocks) == 1L) blocks[[1L]] else do.call(cbind, blocks)
}

#' @rdname nirs4all_rows
#' @export
nirs4all_y <- function(data, selector = list(), include_augmented = TRUE) {
  rows <- .nirs4all_dataset_ask(data, "y", selector = selector, include_augmented = include_augmented)
  if (!length(rows)) return(matrix(numeric(), 0, .nirs4all_dataset_ask(data, "dataset_summary")$num_targets))
  do.call(rbind, lapply(rows, .nirs4all_cells, what = "y"))
}

#' @rdname nirs4all_rows
#' @export
nirs4all_metadata <- function(data, selector = list(), include_augmented = TRUE) {
  .nirs4all_table(.nirs4all_dataset_ask(data, "metadata", selector = selector, include_augmented = include_augmented))
}

#' @rdname nirs4all_rows
#' @export
nirs4all_metadata_numeric <- function(data, column, selector = list(), method = "label", include_augmented = TRUE) {
  .nirs4all_dataset_ask(data, "metadata_numeric", column = column, method = method, selector = selector, include_augmented = include_augmented)
}

#' @rdname nirs4all_rows
#' @export
nirs4all_dataset_summary <- function(data) .nirs4all_dataset_ask(data, "dataset_summary")

#' @rdname nirs4all_rows
#' @export
nirs4all_bands <- function(data, unit = NULL, src = 1L) unlist(.nirs4all_dataset_ask(data, "bands", unit = unit, src = src - 1L))

#' @rdname nirs4all_rows
#' @export
nirs4all_get_tag <- function(data, name, selector = list()) .nirs4all_cells(.nirs4all_dataset_ask(data, "get_tag", name = name, selector = selector), name)

#' @rdname nirs4all_rows
#' @export
nirs4all_set_tag <- function(data, name, sample_ids, values) {
  .nirs4all_edit(data, "set_tag", list(name = name, sample = as.list(.nirs4all_id_cells(sample_ids)), values = values))
}

#' @rdname nirs4all_rows
#' @export
nirs4all_remove_tag <- function(data, name) .nirs4all_edit(data, "remove_tag", list(name = name))

#' @rdname nirs4all_rows
#' @export
nirs4all_set_folds <- function(data, folds) .nirs4all_edit(data, "set_folds", list(folds = .nirs4all_decode(.nirs4all_folds(folds))))

#' @rdname nirs4all_rows
#' @export
nirs4all_declare <- function(data, settings) {
  if (!is.null(settings$src)) settings$src <- settings$src - 1L
  .nirs4all_edit(data, "declare", settings)
}

#' @rdname nirs4all_rows
#' @export
nirs4all_add_metadata <- function(data, metadata) .nirs4all_edit(data, "add_metadata", list(columns = lapply(.nirs4all_columns(metadata), as.list)))

#' @rdname nirs4all_rows
#' @export
nirs4all_add_metadata_column <- function(data, column, values) {
  .nirs4all_edit(data, "add_metadata_column", list(column = column, values = as.list(.nirs4all_cells(values, column))))
}

#' @rdname nirs4all_rows
#' @export
nirs4all_update_metadata <- function(data, column, values, selector = list(), include_augmented = TRUE) {
  .nirs4all_edit(data, "update_metadata", list(column = column, values = as.list(.nirs4all_cells(values, column)),
                                             selector = selector, include_augmented = include_augmented))
}

#' @rdname nirs4all_rows
#' @export
nirs4all_add_targets <- function(data, values) {
  known <- .nirs4all_targets(values)
  .nirs4all_edit(data, "add_targets", list(columns = .nirs4all_decode(known$targets), counted_targets = !is.null(known$counted),
                                          target_names = if (!is.null(known$names)) .nirs4all_decode(known$names)))
}

#' @rdname nirs4all_rows
#' @export
nirs4all_add_samples <- function(data, X, indexes = list(), wavelengths = NULL, unit = NULL, feature_names = NULL) {
  if (!is.null(indexes$sample)) indexes$sample <- as.list(.nirs4all_id_cells(indexes$sample))
  .nirs4all_edit(data, "add_samples", indexes, X, wavelengths, unit, feature_names)
}

#' @rdname nirs4all_rows
#' @export
nirs4all_augment_samples <- function(data, X, augmentation, selector = list(), count = 1L) {
  .nirs4all_edit(data, "augment_samples", list(augmentation = augmentation, count = count, selector = selector), X)
}

#' @rdname nirs4all_rows
#' @param redetect Ask Methods even if the source has a declared signal.
#' @export
nirs4all_signal_type <- function(data, src = 1L, redetect = FALSE) {
  info <- .nirs4all_dataset_ask(data, "dataset_signal_info", src = src - 1L, redetect = redetect)
  if (!info$detect) return(info$signal)
  path <- tempfile()
  on.exit(unlink(path))
  X <- .nirs4all_matrices(data)[[src]]
  writeBin(as.double(t(X[unlist(info$position) + 1L, , drop = FALSE])), path, endian = "little")
  .nirs4all_call("dataset-signal", list(matrix = path, methods_library = .nirs4all_library()), info)$signal
}

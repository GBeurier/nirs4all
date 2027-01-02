# The binary form of the tables and of the matrices that Core reads and writes: `N4F1`, a JSON header that places each
# block, then the blocks, little-endian, each one at a multiple of 8 bytes.

.nirs4all_is_frame <- function(path) identical(readBin(path, "raw", 4L), charToRaw("N4F1"))

# What a frame holds: a `record`, and by name `columns`, vectors of any length, `arrays`, matrices, `files`, raw bytes, and `tables`,
# lists of columns.
.nirs4all_frame_of <- function(record = list(), columns = list(), arrays = list(), files = list(), tables = list())
  structure(list(record = record, columns = columns, arrays = arrays, files = files, tables = tables), class = "nirs4all_frame")

# One call of readBin() or writeBin() has a limit of 2^31 bytes: a block goes in parts of `most` cells.
.nirs4all_parts <- function(count, most) lapply(seq_len(ceiling(count / most)), function(i) c((i - 1) * most + 1, min(i * most, count)))

.nirs4all_read_block <- function(input, mode, count, size, most = 2^26) {
  cells <- vector(mode, count)
  for (part in .nirs4all_parts(count, most))
    cells[part[1L]:part[2L]] <- readBin(input, mode, part[2L] - part[1L] + 1, size = size, endian = "little")
  cells
}

# The contents of a frame: `record`, `text`, `tables`, a data frame by name, and by name `files` and `arrays`. Without `arrays`,
# the matrices stay in the file.
.nirs4all_read_frame <- function(path, arrays = TRUE, most = 2^26) {
  input <- file(path, "rb")
  on.exit(close(input))
  size <- readBin(input, "integer", 2L, size = 4L, endian = "little")[[2L]]
  header <- rawToChar(readBin(input, "raw", size))
  Encoding(header) <- "UTF-8"
  header <- .nirs4all_decode(header)
  block <- function(part, mode, count, width) {
    seek(input, 8 + size + part$at)
    .nirs4all_read_block(input, mode, count, width, most)
  }
  named <- function(parts, read) stats::setNames(lapply(parts, read), vapply(parts, `[[`, "", "name"))
  column <- function(part, rows) {
    if (part$type == "bool") return(c(FALSE, TRUE)[as.integer(block(part, "raw", rows, 1L)) + 1L])
    if (part$type == "text") {
      codes <- block(part, "integer", rows, 4L)
      return(as.character(unlist(part$values))[ifelse(codes < 0L, NA, codes + 1L)])
    }
    values <- block(part, "double", rows, 8L)
    values[is.nan(values)] <- NA
    if (part$type == "int" && all(abs(values) <= .Machine$integer.max, na.rm = TRUE)) as.integer(values) else values
  }
  list(
    record = header$record, text = header$text, files = named(header$files, function(part) block(part, "raw", part$size, 1L)),
    tables = named(header$tables, function(table) {
      .nirs4all_say(table$notes)
      structure(named(table$columns, function(part) column(part, table$rows)), row.names = .set_row_names(table$rows),
                class = "data.frame", notes = as.character(unlist(table$notes)))
    }),
    arrays = if (arrays) named(header$arrays, function(part) {
      shape <- unlist(part$shape)
      values <- block(part, "double", prod(shape), 8L)
      values[is.nan(values)] <- NA
      if (part$order == "column") array(values, shape) else aperm(array(values, rev(shape)))
    }))
}

# All the columns of an answer: those of one length are in one table.
.nirs4all_all_columns <- function(answer) do.call(c, lapply(unname(answer$tables), as.list))

.nirs4all_write_frame <- function(frame, path, most = 2^26) {
  # The columns of one length are one table, and the first of these tables is `rows`.
  rows <- lengths(frame$columns)
  counts <- unique(rows)
  tables <- c(stats::setNames(lapply(counts, function(count) frame$columns[rows == count]), ifelse(seq_along(counts) == 1L, "rows", paste(counts, "rows"))),
              frame$tables)
  blocks <- c(lapply(unlist(unname(tables), recursive = FALSE), .nirs4all_column_block),
              lapply(frame$arrays, function(X) list(cells = X, size = 8L, said = paste0(',"shape":[', paste(dim(X), collapse = ","), '],"order":"column"'))),
              lapply(frame$files, function(bytes) list(cells = bytes, size = 1L, said = "")))
  sizes <- vapply(blocks, function(block) as.double(length(block$cells)) * block$size, 0)
  places <- c(0, cumsum(sizes + -sizes %% 8))[seq_along(blocks)]
  heads <- sprintf('"at":%.0f,"size":%.0f', places, sizes)
  heads <- paste0('{"name":', vapply(names(blocks), .nirs4all_quote, ""), ",", heads, vapply(blocks, `[[`, "", "said"), "}", recycle0 = TRUE)
  heads <- split(heads, factor(rep(c("columns", "arrays", "files"), c(sum(lengths(tables)), length(frame$arrays), length(frame$files))), c("columns", "arrays", "files")))
  of_table <- rep(seq_along(tables), lengths(tables))
  tables <- vapply(seq_along(tables), function(i) .nirs4all_object(name = .nirs4all_quote(names(tables)[[i]]), rows = as.character(length(tables[[i]][[1L]])),
                                                                 columns = .nirs4all_list(heads$columns[of_table == i])), "")
  header <- .nirs4all_object(record = if (length(frame$record)) .nirs4all_json(frame$record) else "{}", tables = .nirs4all_list(tables),
                             arrays = .nirs4all_list(heads$arrays), files = .nirs4all_list(heads$files))
  header <- charToRaw(enc2utf8(header))
  header <- c(header, rep(charToRaw(" "), -length(header) %% 8L))
  output <- file(path, "wb")
  on.exit(close(output))
  writeBin(c(charToRaw("N4F1"), writeBin(length(header), raw(), size = 4L, endian = "little"), header), output)
  for (i in seq_along(blocks)) {
    cells <- blocks[[i]]$cells
    for (part in .nirs4all_parts(length(cells), most)) {
      values <- cells[part[1L]:part[2L]]
      # NA is a missing value as any other one.
      if (blocks[[i]]$size == 8L) values <- replace(as.double(values), is.na(values), NaN)
      writeBin(values, output, size = blocks[[i]]$size, endian = "little")
    }
    writeBin(raw(-sizes[[i]] %% 8), output)
  }
}

# The cells of a column as the file has them, with what the header says of them.
.nirs4all_column_block <- function(values) {
  whole <- is.integer(values) || inherits(values, "integer64")
  values <- .nirs4all_numbers(values, "a column")
  if (is.factor(values) || is.character(values) || is.object(values)) {
    values <- enc2utf8(as.character(values))
    known <- unique(values[!is.na(values)])
    return(list(cells = match(values, known, nomatch = 0L) - 1L, size = 4L,
                said = paste0(',"type":"text","values":', as.character(jsonlite::toJSON(known)))))
  }
  if (is.logical(values)) return(list(cells = as.raw(ifelse(is.na(values), 255L, values)), size = 1L, said = ',"type":"bool"'))
  list(cells = values, size = 8L, said = if (whole) ',"type":"int"' else ',"type":"f64"')
}

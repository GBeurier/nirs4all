# Sample identities are strings for every owner. R users also hold them as
# factors, integers or whole doubles, and as.character() turns the double
# 100000 into "1e+05" and rounds integers above 2^53. These helpers convert
# exactly or refuse; they never reorder, invent or deduplicate an identity.

# An integer64 vector stores its 64 bits in a double. Without bit64 loaded, and
# in storage.mode<- and unlist() even with it, base R reads 5 as 2.5e-323.
# These two functions read the bits themselves, so bit64 is never needed.
.nirs4all_integer64_value <- function(value) {
  words <- readBin(writeBin(as.vector(unclass(value)), raw(), endian = "little"),
                   "integer", n = 2L * length(value), size = 4L, endian = "little")
  words[is.na(words)] <- -2^31
  low <- words[c(TRUE, FALSE)]
  high <- words[c(FALSE, TRUE)]
  missing <- high == -2^31 & low == 0
  number <- high * 2^32 + ifelse(low < 0, low + 2^32, low)
  number[missing] <- NA_real_
  number
}

# Numbers given by the user, with every integer64 turned into the equal double:
# a vector, a matrix, a data frame or nested lists. Other values are unchanged.
.nirs4all_numbers <- function(value, what) {
  exact <- function(x) {
    number <- .nirs4all_integer64_value(x)
    if (any(abs(number) >= 2^53, na.rm = TRUE))
      stop(what, " contains an integer64 of 2^53 or more, which R doubles round", call. = FALSE)
    attributes(number) <- attributes(unclass(x))
    number
  }
  if (inherits(value, "integer64")) return(exact(value))
  if (is.list(value)) rapply(value, exact, classes = "integer64", how = "replace") else value
}

.nirs4all_id_cells <- function(ids, label = "sample_ids") {
  if (inherits(ids, "integer64")) {
    if (requireNamespace("bit64", quietly = TRUE)) return(bit64::as.character.integer64(ids))
    ids <- .nirs4all_integer64_value(ids)
  }
  if (is.list(ids)) return(unname(lapply(ids, .nirs4all_id_cells, label)))
  if (is.factor(ids)) return(as.character(ids))
  if (is.double(ids)) {
    if (any(abs(ids) >= 2^53, na.rm = TRUE))
      stop(label, " at or above 2^53 need bit64 integers or text", call. = FALSE)
    if (all(ids == trunc(ids), na.rm = TRUE)) return(ifelse(is.na(ids), NA_character_, sprintf("%.0f", ids)))
  }
  unname(ids)
}

# Calibration and prediction take a vector of strings.
.nirs4all_id_strings <- function(ids, n, label = "sample_ids", unique = TRUE) {
  refuse <- function(why) stop(paste(label, why), call. = FALSE)
  ids <- .nirs4all_id_cells(ids, label)
  if (is.list(ids)) ids <- vapply(ids, function(id) .nirs4all_id_strings(id, 1L, label), "")
  if (is.integer(ids)) ids <- as.character(ids)
  if (!is.character(ids)) refuse("must be strings or integers")
  if (length(ids) != n)
    refuse(sprintf("must have one entry per row (%d for %d rows)", length(ids), n))
  if (anyNA(ids) || any(!nzchar(trimws(ids)))) refuse("must not be missing or empty")
  if (unique && anyDuplicated(ids))
    refuse(sprintf("must be unique ('%s' is repeated)", ids[anyDuplicated(ids)]))
  ids
}

# Row names of a matrix or names of a vector are optional labels, not declared
# identities. A label that names the ID of another row proves misaligned rows.
.nirs4all_check_row_names <- function(value, ids, what) {
  labels <- if (is.null(dim(value))) names(value) else rownames(value)
  # Automatic data frame row names are positions, not labels.
  if (is.data.frame(value) && .row_names_info(value) <= 0L) labels <- NULL
  if (is.null(labels) || is.null(ids)) return(invisible(NULL))
  position <- match(labels, ids)
  wrong <- which(!is.na(position) & position != seq_along(labels))
  if (length(wrong))
    stop(sprintf("%s is not aligned with the sample IDs: row %d is named '%s', the ID of row %d",
                 what, wrong[1L], labels[wrong[1L]], position[wrong[1L]]), call. = FALSE)
  invisible(NULL)
}


# IDs of prediction rows: explicit, else positional within this request.
.nirs4all_prediction_ids <- function(X, sample_ids) {
  if (is.null(sample_ids)) return(NULL)  # Core names the rows.
  ids <- .nirs4all_id_strings(sample_ids, nrow(X))
  .nirs4all_check_row_names(X, ids, "X")
  ids
}

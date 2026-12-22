# Sample identities are strings for every owner. R users also hold them as
# factors, integers or whole doubles, and as.character() turns the double
# 100000 into "1e+05" and rounds integers above 2^53. These helpers convert
# exactly or refuse; they never reorder, invent or deduplicate an identity.

.nirs4all_id_strings <- function(ids, n, label = "sample_ids") {
  refuse <- function(why) stop(paste(label, why), call. = FALSE)
  if (is.list(ids)) {
    scalar <- vapply(ids, function(id) is.atomic(id) && length(id) == 1L, logical(1))
    text <- vapply(ids, is.character, logical(1))
    if (!all(scalar) || (any(text) && !all(text)))
      refuse("must hold one string or one integer per row")
    ids <- unlist(ids, use.names = FALSE)
  }
  if (inherits(ids, "integer64")) {
    if (!isNamespaceLoaded("bit64"))
      refuse("of class integer64 need the 'bit64' package loaded, or strings")
    ids <- as.character(ids)
  } else if (is.factor(ids) || is.integer(ids)) {
    ids <- as.character(ids)
  } else if (is.double(ids) && is.null(attr(ids, "class"))) {
    if (anyNA(ids) || any(!is.finite(ids)) || any(ids != floor(ids)))
      refuse("must be strings or integers without missing values")
    # 2^53 itself may already be a rounded 2^53 + 1.
    if (any(abs(ids) >= 2^53))
      refuse("contain an integer of 2^53 or more, which R doubles round; use strings")
    ids <- sprintf("%.0f", ids)
  }
  if (!is.character(ids)) refuse("must be strings or integers")
  ids <- as.vector(ids)
  names(ids) <- NULL
  if (length(ids) != n)
    refuse(sprintf("must have one entry per row (%d for %d rows)", length(ids), n))
  if (anyNA(ids) || any(!nzchar(trimws(ids)))) refuse("must not be missing or empty")
  if (anyDuplicated(ids))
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
  if (is.null(sample_ids)) return(paste0("predict:", seq_len(nrow(X))))
  ids <- .nirs4all_id_strings(sample_ids, nrow(X))
  .nirs4all_check_row_names(X, ids, "X")
  ids
}

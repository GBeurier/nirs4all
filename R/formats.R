#' Convert a nirs4all-formats spectral dataset for modelling
#'
#' This function requires the optional package `nirs4allformats`, which detects
#' and decodes files. When `nirs4allio` (>= 0.8.0) is installed too, IO checks
#' the rectangular view, preserves sample and spectral-axis identities, and
#' selects the target. Without it, this package does the same work and returns
#' the same dataset.
#'
#' @param source A file path or a `nirs4allformats_dataset`.
#' @param target Name of one numeric or categorical target column, or a
#'   complete categorical metadata field; `NULL` for prediction.
#' @param signal Optional signal name when `source` is a file path.
#' @return A `nirs4all_dataset` with `X`, optional `y`, sample IDs, axis and
#'   source metadata. Pass it directly to [nirs4all_fit()] or [predict()].
#' @export
nirs4all_from_formats <- function(source, target = NULL, signal = NULL) {
  if (!requireNamespace("nirs4allformats", quietly = TRUE))
    stop("Install the optional 'nirs4allformats' package first", call. = FALSE)
  projected <- requireNamespace("nirs4allio", quietly = TRUE) &&
    utils::packageVersion("nirs4allio") >= "0.8.0" &&
    utils::packageVersion("nirs4allformats") >= "0.6.0"
  project <- if (projected) nirs4allio::nio_from_formats else .nirs4all_formats_projection
  structure(project(source, target, signal), class = "nirs4all_dataset")
}

# The projection of version 0.11.1, for an installation without nirs4allio. IO
# owns this work: remove this function when nirs4allio is a required package.
.nirs4all_formats_projection <- function(source, target, signal) {
  if (is.character(source) && length(source) == 1L && !is.na(source)) {
    dataset <- nirs4allformats::nirs4allformats_open_dataset(source, signal = signal)
  } else if (inherits(source, "nirs4allformats_dataset")) {
    if (!is.null(signal))
      stop("signal can only be selected while reading a file", call. = FALSE)
    dataset <- source
  } else {
    stop("source must be a file path or nirs4allformats_dataset", call. = FALSE)
  }
  X <- nirs4all_matrix(as.matrix(dataset))
  ids <- dataset$sample_ids
  wavelengths <- .nirs4all_numbers(dataset$wavelengths, "wavelengths")
  if (!is.character(ids) || length(ids) != nrow(X) || anyNA(ids) ||
      any(!nzchar(trimws(ids))) || anyDuplicated(ids))
    stop("formats sample IDs must be unique non-empty strings", call. = FALSE)
  if (!is.numeric(wavelengths) || length(wavelengths) != ncol(X) ||
      anyNA(wavelengths) || any(!is.finite(wavelengths)))
    stop("formats spectral axis must contain one finite coordinate per feature",
         call. = FALSE)
  unit <- dataset$axis_unit
  kind <- if (is.null(dataset$axis_kind)) "unspecified" else dataset$axis_kind
  signal_type <- dataset$signal_type
  if (!is.character(unit) || length(unit) != 1L || is.na(unit) || !nzchar(unit) ||
      !is.character(kind) || length(kind) != 1L || is.na(kind) || !nzchar(kind) ||
      !is.character(signal_type) || length(signal_type) != 1L ||
      is.na(signal_type) || !nzchar(signal_type))
    stop("formats axis kind, unit and signal type are required", call. = FALSE)
  if (!is.null(target) && (!is.character(target) || length(target) != 1L ||
                          is.na(target) || !nzchar(target)))
    stop("target must name one numeric or categorical field", call. = FALSE)
  y <- NULL
  if (!is.null(target)) {
    if (is.data.frame(dataset$targets) && target %in% names(dataset$targets)) {
      y <- .nirs4all_numbers(dataset$targets[[target]], paste0("target '", target, "'"))
      if (length(y) != nrow(X) || anyNA(y))
        stop("requested formats target must be complete for every sample",
             call. = FALSE)
      if (is.numeric(y)) {
        if (any(!is.finite(y)))
          stop("requested numeric formats target must be finite for every sample",
               call. = FALSE)
        y <- stats::setNames(as.numeric(y), ids)
      } else if (is.character(y) || is.factor(y)) {
        labels <- as.character(y)
        if (anyNA(labels) || any(!nzchar(trimws(labels))))
          stop("requested categorical formats target must be non-empty text for every sample",
               call. = FALSE)
        y <- stats::setNames(labels, ids)
      } else {
        stop("requested formats target must be numeric or categorical text",
             call. = FALSE)
      }
    } else {
      metadata <- dataset$metadata
      if (!is.list(metadata) || length(metadata) != nrow(X) ||
          !all(vapply(metadata, function(record)
            is.list(record) && target %in% names(record), logical(1))))
        stop("requested target is not present for every formats sample",
             call. = FALSE)
      if (!all(vapply(metadata, function(record) {
        label <- record[[target]]
        is.character(label) && length(label) == 1L && !is.na(label) &&
          nzchar(trimws(label))
      }, logical(1))))
        stop("requested categorical formats target must be non-empty text for every sample",
             call. = FALSE)
      labels <- vapply(metadata, function(record) record[[target]], character(1))
      y <- stats::setNames(labels, ids)
    }
  }
  rownames(X) <- ids
  colnames(X) <- paste0("axis:", signal_type, ":", kind, ":", unit, ":",
                        sprintf("%08d", seq_along(wavelengths)), ":",
                        sprintf("%.17g", wavelengths))
  list(X = X, y = y, sample_ids = ids,
       wavelengths = wavelengths, axis_kind = kind, axis_unit = unit,
       signal_type = signal_type, target_name = target,
       metadata = dataset$metadata, formats = dataset$formats,
       provenance = dataset$provenance)
}

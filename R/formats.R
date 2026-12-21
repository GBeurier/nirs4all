#' Convert a nirs4all-formats spectral dataset for modelling
#'
#' This function requires the optional packages `nirs4allformats` (>= 0.5.0)
#' and `nirs4allio` (>= 0.7.0). Formats detects and decodes files.
#' IO checks the rectangular view, preserves
#' sample and spectral-axis identities, and selects the target.
#'
#' @param source A file path or a `nirs4allformats_dataset`.
#' @param target Name of one numeric or categorical target column, or a
#'   complete categorical metadata field; `NULL` for prediction.
#' @param signal Optional signal name when `source` is a file path.
#' @return A `nirs4all_dataset` with `X`, optional `y`, sample IDs, axis and
#'   source metadata. Pass it directly to [nirs4all_fit()] or [predict()].
#' @export
nirs4all_from_formats <- function(source, target = NULL, signal = NULL) {
  if (!requireNamespace("nirs4allio", quietly = TRUE) ||
      utils::packageVersion("nirs4allio") < "0.7.0")
    stop("Install the optional 'nirs4allio' package (>= 0.7.0) first",
         call. = FALSE)
  structure(nirs4allio::nio_from_formats(source, target, signal),
            class = "nirs4all_dataset")
}

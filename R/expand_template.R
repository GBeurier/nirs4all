#' Expand an ordered DAG-ML template through the R SDK
#'
#' @param request A UTF-8 JSON string containing an ordered DAG-ML template request.
#' @param start Zero-based inclusive start ordinal.
#' @param stop Exclusive stop ordinal, or `NULL` for the end of the expansion.
#' @param cli Path to `dag-ml-cli` or a command on `PATH`.
#' @return A UTF-8 JSON string containing the native template page.
#' @export
nirs4all_expand_template <- function(
    request, start = 0L, stop = NULL,
    cli = Sys.getenv("NIRS4ALL_DAGML_CLI", "dag-ml-cli")) {
  if (!requireNamespace("dagml", quietly = TRUE) ||
      !("dagml_expand_template" %in% getNamespaceExports("dagml"))) {
    stop("Ordered template expansion requires dagml with expand-template support",
         call. = FALSE)
  }
  dagml::dagml_expand_template(request, start = start, stop = stop, cli = cli)
}

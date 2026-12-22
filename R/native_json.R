# Decode one owner JSON file and keep its exact text. Integers above 2^53 stay
# text because an R double would round them.
.nirs4all_read_owner_json <- function(path) {
  text <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  value <- jsonlite::fromJSON(text, simplifyVector = FALSE, bigint_as_char = TRUE)
  if (!is.null(value))
    attr(value, "native_json") <- structure(text, class = "nirs4all_native_json")
  value
}

# The retained text would otherwise be printed in full below every result.
#' @export
print.nirs4all_native_json <- function(x, ...) {
  cat("<owner JSON, ", nchar(x, "bytes"), " bytes: nirs4all_native_json() returns it>\n", sep = "")
  invisible(x)
}

#' Read the exact owner JSON behind a nirs4all result
#'
#' Results are ordinary R lists. Decoding JSON into R cannot represent every
#' distinction: a length-one array and a scalar, an integer and a whole double,
#' or an integer above 2^53. This function returns the unchanged JSON text that
#' Core or DAG-ML wrote for the result, for storage, exchange or comparison.
#' Native workspace reads return the complete receipt, whose `result` member is
#' the decoded value.
#' @param object A result of a function that executes in Core or DAG-ML:
#'   portable, native workflow, pipeline, tuning, calibration, multimodal,
#'   archive, workspace, result-view or DAG campaign.
#' @return One JSON string. Objects computed in R only are refused.
#' @export
nirs4all_native_json <- function(object) {
  json <- attr(object, "native_json", exact = TRUE)
  if (is.null(json) && is.list(object)) {
    json <- object[["native_json"]]
    if (is.null(json)) json <- attr(object[["outcome"]], "native_json", exact = TRUE)
    if (is.null(json)) {
      # DAG campaigns and archive replays keep the outcome file in their workdir.
      workdir <- object[["workdir"]]
      if (is.null(workdir) && is.list(object[["outcome"]]))
        workdir <- object[["outcome"]][["workdir"]]
      file <- if (is.character(workdir)) file.path(workdir, "outcome.json") else ""
      if (file.exists(file))
        json <- paste(readLines(file, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
    }
  }
  if (!is.character(json) || length(json) != 1L)
    stop("this object carries no owner JSON", call. = FALSE)
  as.vector(unclass(json))
}

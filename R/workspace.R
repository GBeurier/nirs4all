.nirs4all_workspace_open <- function(object) {
  if (!inherits(object, "nirs4all_workspace") || isTRUE(object$closed))
    stop("workspace is closed or invalid", call. = FALSE)
}

.nirs4all_workspace_read <- function(object, operation, fields = list(), methods_library = NULL) {
  .nirs4all_workspace_open(object)
  fields$expected_revision <- object$revision
  fields$expected_workspace_id <- object$workspace_id
  receipt <- nirs4all_native_workspace(object$path, operation, fields, read_only = TRUE,
                                       methods_library = methods_library, cli = object$cli)
  if (!identical(receipt$workspace_id, object$workspace_id) ||
      !identical(receipt$revision, object$revision))
    stop("workspace identity or revision changed", call. = FALSE)
  result <- receipt$result
  if (is.list(result)) attr(result, "native_json") <- attr(receipt, "native_json", exact = TRUE)
  result
}

#' Open a validated Core workspace at its current revision
#' @param directory Core workspace directory.
#' @param cli Core archive CLI executable.
#' @export
nirs4all_open_workspace <- function(directory,
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  directory <- normalizePath(directory, winslash = "/", mustWork = TRUE)
  catalog <- nirs4all_native_workspace(directory, "list", list(verify_objects = TRUE),
                                       read_only = TRUE, cli = cli)
  if (length(catalog$result$unsupported))
    warning("the workspace holds entries of another version of nirs4all that cannot be read: ",
            paste(vapply(catalog$result$unsupported, function(entry)
              paste(unlist(entry), collapse = " "), character(1)), collapse = "; "), call. = FALSE)
  object <- new.env(parent = emptyenv())
  object$path <- directory
  object$cli <- cli
  object$workspace_id <- catalog$workspace_id
  object$revision <- catalog$revision
  object$closed <- FALSE
  object$sessions <- list()
  class(object) <- "nirs4all_workspace"
  object
}

#' List native runs at the open workspace revision
#' @export
nirs4all_workspace_runs <- function(object) {
  .nirs4all_workspace_read(object, "list")$runs
}

#' Read native linked score summaries at the open workspace revision
#' @export
nirs4all_workspace_score_summaries <- function(object, run_id) {
  .nirs4all_workspace_read(object, "query_score_summaries", list(run_id = run_id))
}

#' Read a verified record at the open workspace revision
#' @export
nirs4all_workspace_record <- function(object, profile, record_id) {
  .nirs4all_workspace_read(object, "read_record", list(profile = profile, record_id = record_id))
}

#' Page verified records at the open workspace revision
#' @export
nirs4all_workspace_records <- function(object, profile, offset = 0L, limit = NULL) {
  .nirs4all_workspace_read(object, "read_records", list(profile = profile, offset = offset, limit = limit))
}

#' Query native prediction blocks at the open workspace revision
#' @export
nirs4all_workspace_predictions <- function(object, run_id) {
  result <- .nirs4all_workspace_read(object, "query", list(run_id = run_id))
  if (!is.list(result$predictions))
    stop("workspace run does not expose native prediction blocks", call. = FALSE)
  result$predictions
}

#' Open a closeable session for a native workspace run
#' @export
nirs4all_workspace_session <- function(object, run_id) {
  runs <- nirs4all_workspace_runs(object)
  if (!any(vapply(runs, function(run) identical(run$run_id, run_id), logical(1))))
    stop("unknown workspace run", call. = FALSE)
  session <- new.env(parent = emptyenv())
  session$workspace <- object
  session$run_id <- run_id
  session$closed <- FALSE
  class(session) <- "nirs4all_workspace_session"
  object$sessions[[length(object$sessions) + 1L]] <- session
  session
}

#' Predict with a retained native workspace model
#' @export
nirs4all_workspace_predict <- function(session, X, sample_ids) {
  if (!inherits(session, "nirs4all_workspace_session") || isTRUE(session$closed))
    stop("workspace session is closed or invalid", call. = FALSE)
  X <- nirs4all_matrix(X)
  if (missing(sample_ids) || is.null(sample_ids))
    stop("workspace prediction requires explicit sample_ids", call. = FALSE)
  sample_ids <- .nirs4all_prediction_ids(X, sample_ids)
  methods_library <- Sys.getenv("N4M_LIBRARY_PATH")
  if (!nzchar(methods_library))
    stop("workspace prediction requires N4M_LIBRARY_PATH", call. = FALSE)
  result <- .nirs4all_workspace_read(session$workspace, "predict_matrix",
    list(run_id = session$run_id, x = lapply(seq_len(nrow(X)), function(index)
      unname(as.list(X[index, ]))), sample_ids = as.list(sample_ids)),
    methods_library = methods_library)
  if (!identical(unlist(result$sample_ids, use.names = FALSE), sample_ids))
    stop("workspace prediction sample IDs do not match the request", call. = FALSE)
  result
}

#' Export an immutable Core workspace snapshot
#' @export
nirs4all_workspace_export <- function(object, destination) {
  .nirs4all_workspace_read(object, "pack", list(destination = destination))
  destination
}

#' Import a Core workspace snapshot into a new directory
#' @export
nirs4all_import_workspace <- function(archive, destination,
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  nirs4all_native_workspace(destination, "unpack", list(archive = archive), cli = cli)
  nirs4all_open_workspace(destination, cli = cli)
}

#' Close a workspace or its native session
#' @export
nirs4all_workspace_close <- function(object) {
  if (inherits(object, "nirs4all_workspace")) {
    for (session in object$sessions) session$closed <- TRUE
    object$sessions <- list()
  } else if (!inherits(object, "nirs4all_workspace_session")) {
    stop("invalid workspace resource", call. = FALSE)
  }
  object$closed <- TRUE
  invisible(NULL)
}

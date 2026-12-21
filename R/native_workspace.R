#' Discover the installed Core workspace operations without opening a project
#' @export
nirs4all_native_workspace_capabilities <- function(
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  .nirs4all_workflow_native_call("workspace-capabilities", list(), cli = cli)
}

#' Access an append-only Core project without the Python snapshot bridge
#' Set fields$expected_revision or fields$expected_workspace_id to pin the catalog.
#' @export
nirs4all_native_workspace <- function(path, operation, fields = list(), read_only = FALSE,
    methods_library = NULL,
    cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  if (!is.list(fields) || (length(fields) && (is.null(names(fields)) ||
      any(!nzchar(names(fields))) || anyDuplicated(names(fields)) || "name" %in% names(fields))))
    stop("Expected named operation fields without name", call. = FALSE)
  request <- list(schema = "nirs4all.native-workspace.v1", read_only = read_only,
                  operation = c(list(name = operation), fields))
  for (precondition in intersect(names(fields), c("expected_revision", "expected_workspace_id"))) {
    request[precondition] <- fields[precondition]
    request$operation[[precondition]] <- NULL
  }
  .nirs4all_workflow_native_call("workspace",
    list(workspace = path, methods_library = methods_library), request, cli)
}

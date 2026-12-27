suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
# The whole receipt of an operation. `pin` has the revision or the identity that the project must have.
workspace <- function(path, name, fields = list(), read_only = FALSE, pin = list())
    nirs4all_command("workspace", list(workspace = path), c(list(schema = "nirs4all.native-workspace.v1",
        read_only = read_only, operation = c(list(name = name), fields)), pin))
write_text <- function(answer, path) writeBin(charToRaw(nirs4all_native_json(answer)), path)
if (identical(commandArgs(trailingOnly = TRUE), "retirement")) {
    request <- jsonlite::fromJSON("retirement.json", simplifyVector = FALSE)
    pin <- list(expected_workspace_id = request$workspace_id, expected_revision = request$revision)
    read <- function(operation, fields, label)
        write_text(workspace("restored", operation, fields, read_only = TRUE, pin = pin), paste0("r-retirement-", label, ".json"))
    read("list", list(), "list")
    read("verify_objects", list(), "verify")
    for (i in seq_along(request$keys)) {
        read("read_record", request$keys[[i]], i - 1L)
    }
    quit(status = 0L)
}
catalog <- workspace("project", "list", read_only = TRUE)
entry <- catalog$result$runs[[1L]]
stopifnot(isTRUE(entry$model_retained), entry$host_refit$requirement$runtime == "python")
pin <- list(expected_revision = catalog$revision)
query <- workspace("project", "query", list(run_id = entry$run_id), read_only = TRUE, pin = pin)
stopifnot(query$result$manifest$selected_variant_id == entry$winner_variant_id)
write_text(catalog, "r-list.json")
write_text(query, "r-query.json")
backup <- workspace("project", "backup", list(destination = file.path(getwd(), "snapshot")), read_only = TRUE, pin = pin)
stopifnot(backup$workspace_id == catalog$workspace_id, backup$revision == catalog$revision)

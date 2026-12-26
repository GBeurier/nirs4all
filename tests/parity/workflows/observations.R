suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
# The whole receipt of an operation. `pin` has the revision or the identity that the project must have.
workspace <- function(path, name, fields = list(), read_only = FALSE, pin = list())
    nirs4all_command("workspace", list(workspace = path), c(list(schema = "nirs4all.native-workspace.v1",
        read_only = read_only, operation = c(list(name = name), fields)), pin))
write_text <- function(answer, path) writeBin(charToRaw(nirs4all_native_json(answer)), path)
for (request in jsonlite::fromJSON("requests.json", simplifyVector = FALSE)) {
    # The revisions are pins of the request, and the other fields are those of the operation.
    pins <- intersect(names(request$fields), c("expected_revision", "at_revision", "expected_workspace_id"))
    raw <- tryCatch(
        nirs4all_native_json(workspace("backup", "query_observations", request$fields[setdiff(names(request$fields), pins)],
                                       read_only = TRUE, pin = request$fields[pins])),
        error = function(e) {
            if (!grepl("revision_conflict", conditionMessage(e), fixed = TRUE)) stop(e)
            '"revision_conflict"'
        })
    writeBin(charToRaw(raw), paste0("r-", request$key, ".json"))
}

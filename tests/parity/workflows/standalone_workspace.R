suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
# The whole receipt of an operation. `pin` has the revision or the identity that the project must have.
workspace <- function(path, name, fields = list(), read_only = FALSE, pin = list())
    nirs4all_command("workspace", list(workspace = path), c(list(schema = "nirs4all.native-workspace.v1",
        read_only = read_only, operation = c(list(name = name), fields)), pin))
write_text <- function(answer, path) writeBin(charToRaw(nirs4all_native_json(answer)), path)
fixture <- jsonlite::fromJSON("fixture.json", simplifyVector = FALSE)
fields <- fixture[c("prediction_id", "prediction", "bounds", "annotation")]
invisible(workspace("r-project", "create", list(project_id = "standalone")))
invisible(workspace("r-project", "append_prediction", fields))
written <- workspace("r-project", "read_prediction", list(prediction_id = fixture$prediction_id), read_only = TRUE)
stopifnot(identical(written$result$prediction$sample_labels, fixture$prediction$sample_labels))
stopifnot("bounds" %in% names(written$result$intervals[[2L]]))
stopifnot(is.null(written$result$intervals[[2L]]$bounds))
write_text(written, "r-write.json")
for (operation in c("list", "read_prediction", "verify_objects")) {
    fields <- if (operation == "read_prediction") {
        list(prediction_id = fixture$prediction_id)
    } else list()
    write_text(workspace("backup", operation, fields, read_only = TRUE), paste0("r-", operation, ".json"))
}
records <- jsonlite::fromJSON("record.json", simplifyVector = FALSE)
write_text(workspace("r-project", "append_record", records$record), "r-append-record.json")
invisible(workspace("r-project", "backup", list(destination = file.path(getwd(), "record-backup")), read_only = TRUE))
stopifnot(file.rename("r-project", "record-offline"))
for (label in names(records$lookups)) {
    view <- workspace("record-backup", "read_record", records$lookups[[label]], read_only = TRUE)
    if (identical(label, "record")) {
        stopifnot(identical(view$result[names(records$record)], records$record))
    } else stopifnot(is.null(view$result))
    write_text(view, paste0("r-", label, ".json"))
}

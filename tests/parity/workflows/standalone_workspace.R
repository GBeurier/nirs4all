suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
fixture <- jsonlite::fromJSON("fixture.json", simplifyVector = FALSE)
fields <- fixture[c("prediction_id", "prediction", "bounds", "annotation")]
invisible(nirs4all_native_workspace("r-project", "create", list(project_id = "standalone")))
invisible(nirs4all_native_workspace("r-project", "append_prediction", fields))
written <- nirs4all_native_workspace(
    "r-project", "read_prediction", list(prediction_id = fixture$prediction_id), read_only = TRUE
)
stopifnot(identical(written$result$prediction$sample_labels, fixture$prediction$sample_labels))
stopifnot("bounds" %in% names(written$result$intervals[[2L]]))
stopifnot(is.null(written$result$intervals[[2L]]$bounds))
writeBin(charToRaw(attr(written, "native_json")), "r-write.json")
for (operation in c("list", "read_prediction", "verify_objects")) {
    fields <- if (operation == "read_prediction") {
        list(prediction_id = fixture$prediction_id)
    } else list()
    view <- nirs4all_native_workspace("backup", operation, fields, read_only = TRUE)
    writeBin(charToRaw(attr(view, "native_json")), paste0("r-", operation, ".json"))
}
records <- jsonlite::fromJSON("record.json", simplifyVector = FALSE)
appended <- nirs4all_native_workspace("r-project", "append_record", records$record)
writeBin(charToRaw(attr(appended, "native_json")), "r-append-record.json")
invisible(nirs4all_native_workspace(
    "r-project", "backup", list(destination = file.path(getwd(), "record-backup")), read_only = TRUE
))
stopifnot(file.rename("r-project", "record-offline"))
for (label in names(records$lookups)) {
    view <- nirs4all_native_workspace(
        "record-backup", "read_record", records$lookups[[label]], read_only = TRUE
    )
    if (identical(label, "record")) {
        stopifnot(identical(view$result[names(records$record)], records$record))
    } else stopifnot(is.null(view$result))
    writeBin(charToRaw(attr(view, "native_json")), paste0("r-", label, ".json"))
}

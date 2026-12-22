# Exercise a real SDK-published Core project without mutating it.
project <- Sys.getenv("NIRS4ALL_WORKSPACE_RETAINED_INPUTS_FIXTURE")
if (nzchar(project)) local({
  output <- Sys.getenv("NIRS4ALL_WORKSPACE_RETAINED_INPUTS_OUTPUT")
  if (!nzchar(output)) {
    output <- tempfile("workspace-retained-inputs-")
    dir.create(output)
    on.exit(unlink(output, recursive = TRUE), add = TRUE)
  }
  library(nirs4all)
  profile <- "nirs4all.python.run.v1"
  original <- nirs4all_open_workspace(project)
  on.exit(nirs4all_workspace_close(original), add = TRUE)
  stopifnot(original$revision == 1L)
  check <- function(handle, destination) {
    runs <- nirs4all_workspace_runs(handle)
    records <- nirs4all_workspace_records(handle, profile)
    stopifnot(length(runs) == 1L, length(records) == 1L)
    record <- nirs4all_workspace_record(handle, profile, records[[1L]]$record_id)
    stopifnot(identical(record, records[[1L]]), length(record$references) == 2L)
    refs <- setNames(record$references, vapply(record$references, function(ref) ref$kind, ""))
    stopifnot(setequal(names(refs), c("run", "dataset")),
              identical(refs$run$run_id, runs[[1L]]$run_id),
              identical(refs$run$sha256, runs[[1L]]$sha256),
              setequal(names(refs$dataset), c("kind", "dataset_id", "sha256")))
    receipt <- nirs4all_native_workspace(handle$path, "export_dataset",
      list(dataset_id = refs$dataset$dataset_id, destination = destination,
        expected_workspace_id = handle$workspace_id, expected_revision = handle$revision),
      read_only = TRUE)
    stopifnot(identical(receipt$workspace_id, handle$workspace_id),
              identical(receipt$revision, handle$revision),
              identical(digest::digest(destination, "sha256", file = TRUE, serialize = FALSE), refs$dataset$sha256))
    cat(refs$run$run_id, refs$run$sha256, refs$dataset$dataset_id, refs$dataset$sha256, "\n")
    record
  }
  first <- check(original, file.path(output, "r-direct.json"))
  dataset <- Filter(function(ref) identical(ref$kind, "dataset"), first$references)[[1L]]
  blocked <- file.path(output, "r-stale.json")
  failure <- try(nirs4all_native_workspace(original$path, "export_dataset",
    list(dataset_id = dataset$dataset_id, destination = blocked,
      expected_workspace_id = original$workspace_id, expected_revision = original$revision - 1L),
    read_only = TRUE), silent = TRUE)
  stopifnot(inherits(failure, "try-error"), grepl("revision_conflict", failure), !file.exists(blocked))
  archive <- nirs4all_workspace_export(original, file.path(output, "r.n4w"))
  copy <- nirs4all_import_workspace(archive, file.path(output, "r-restored"))
  stopifnot(identical(first, check(copy, file.path(output, "r-restored.json"))))
  nirs4all_workspace_close(copy)
  nirs4all_workspace_close(original)
  cat("PASS R", as.character(getRversion()), "SDK", as.character(packageVersion("nirs4all")), "\n")
})

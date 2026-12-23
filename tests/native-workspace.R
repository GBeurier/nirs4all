# The full installed producer/consumer journey lives in Core tests/parity/workflows.
library(nirs4all)

retired_operations <- c("verify_sdk_v5", "copy_sdk_v5", "restore_sdk_v5")

check_capabilities <- function(report) {
  stopifnot(identical(report$schema, "nirs4all.native-workspace-capabilities.v1"),
            identical(report$request_schema, "nirs4all.native-workspace.v1"),
            identical(report$operations$pack$read_only, TRUE),
            identical(report$operations$unpack$read_only, FALSE),
            identical(report$operations$predict_matrix$read_only, TRUE),
            !any(retired_operations %in% names(report$operations)),
            identical(report$operations$create$read_only, FALSE),
            identical(jsonlite::fromJSON(attr(report, "native_json"), simplifyVector = FALSE,
                                         bigint_as_char = TRUE), structure(report, native_json = NULL)))
}

fixture <- Sys.getenv("NIRS4ALL_WORKSPACE_EXPERIMENT_FIXTURE")
if (nzchar(fixture)) local({
  locale <- Sys.getlocale("LC_CTYPE")
  on.exit(Sys.setlocale("LC_CTYPE", locale))
  stopifnot(identical(Sys.setlocale("LC_CTYPE", "C"), "C"))
  root <- tempfile("workspace experiment ")
  dir.create(root)
  on.exit(unlink(root, recursive = TRUE), add = TRUE)
  source <- file.path(root, "project")
  backup <- file.path(root, "backup")
  # The rows and scores that the DAG-ML reader gives.
  opened <- tempfile(fileext = ".json")
  stopifnot(system2(Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive"),
                    c("experiment-open", "--input", shQuote(fixture), "--output", shQuote(opened))) == 0L)
  original <- jsonlite::fromJSON(opened, simplifyVector = FALSE, bigint_as_char = TRUE)
  run_id <- original$manifest$run_id
  created <- nirs4all_native_workspace(source, "create", list(project_id = "experiment"))
  fields <- list(artifact = fixture, expected_revision = created$revision)
  if (!is.null(original$manifest$host_refit)) {
    fields$workspace_id <- created$workspace_id
    nirs4all_native_workspace(source, "import_host_experiment", fields)
  } else {
    nirs4all_native_workspace(source, "import_experiment", fields)
  }
  catalog <- nirs4all_native_workspace(source, "list", read_only = TRUE)
  nirs4all_native_workspace(source, "backup",
    list(destination = backup, expected_revision = catalog$revision), read_only = TRUE)
  unlink(source, recursive = TRUE)
  entry <- catalog$result$runs[[1L]]
  model <- entry$members$host_state
  if (is.null(model)) model <- entry$members[["model.n4a"]]
  stopifnot(isTRUE(entry$model_retained), !is.null(model$sha256))
  model_path <- file.path(backup, "objects", model$sha256)
  stopifnot(file.exists(model_path), unlink(model_path) == 0L)

  view <- nirs4all_open_workspace_experiment(backup, run_id, expected_revision = catalog$revision)
  core_receipt <- jsonlite::fromJSON(attr(view, "native_json", exact = TRUE),
                                     simplifyVector = FALSE, bigint_as_char = TRUE)
  reports <- lapply(nirs4all_result_compare(view), function(report) {
    report$is_winner <- NULL
    report
  })
  stopifnot(identical(view$workspace_id, catalog$workspace_id),
            identical(view$workspace_revision, catalog$revision),
            identical(view$winner_variant_id, entry$winner_variant_id),
            identical(view$view, original), identical(core_receipt$result, original),
            identical(reports, original$score_set$reports),
            identical(nirs4all_result_predictions(view), original$predictions),
            is.null(view$model_archive),
            identical(nirs4all_open_workspace_experiment(backup, run_id)$view, original),
            identical(nirs4all_native_workspace(backup, "list", read_only = TRUE), catalog))
  stale <- try(nirs4all_open_workspace_experiment(backup, run_id,
                    expected_revision = created$revision), silent = TRUE)
  stopifnot(inherits(stale, "try-error"), grepl("revision_conflict", stale, fixed = TRUE))
  message("PASS native workspace experiment projection from backup without fitted state")
})

if (.Platform$OS.type == "unix") local({
  cli <- tempfile("workspace capabilities ")
  on.exit(unlink(cli))
  writeLines(c("#!/bin/sh", "set -eu",
               '[ "$#" -eq 3 ] && [ "$1" = workspace-capabilities ] && [ "$2" = --output ] || exit 1',
               'cat > "$3" <<\'JSON\'',
               '{"schema":"nirs4all.native-workspace-capabilities.v1",',
               ' "request_schema":"nirs4all.native-workspace.v1",',
               ' "operations":{"pack":{"read_only":true},"unpack":{"read_only":false},',
               ' "predict_matrix":{"read_only":true},"create":{"read_only":false}}}',
               "JSON"), cli)
  Sys.chmod(cli, "0755")
  check_capabilities(nirs4all_native_workspace_capabilities(cli))

  # A project that holds a run of another version opens with a warning that names it.
  writeLines(c("#!/bin/sh", 'while [ "$1" != --output ]; do shift; done', 'cat > "$2" <<\'JSON\'',
               '{"workspace_id":"w","revision":1,"result":{"runs":[],"unsupported":[',
               ' {"id":"run:later","kind":"run","profile":"nirs4all.experiment.v3"}]}}', "JSON"), cli)
  named <- tryCatch(nirs4all_open_workspace(tempdir(), cli = cli), warning = conditionMessage)
  stopifnot(is.character(named), grepl("run:later run nirs4all.experiment.v3", named, fixed = TRUE))
})

if (identical(Sys.getenv("NIRS4ALL_TEST_NATIVE_WORKSPACE"), "1")) {
  local({
    check_capabilities(nirs4all_native_workspace_capabilities())
    root <- tempfile("project with spaces ")
    archive <- tempfile(fileext = ".n4w")
    restored <- tempfile("restored project ")
    on.exit(unlink(c(root, archive, restored), recursive = TRUE))
    created <- nirs4all_native_workspace(root, "create", list(project_id = "fruit"))
    requirement <- list(node = "learner", runtime = "r", lock_sha256 = strrep("a", 64))
    fields <- list(artifact_id = "example", controller = "lab.regressor",
                   requirements = list(requirement))
    fields$expected_revision <- created$revision
    saved <- nirs4all_native_workspace(root, "register", fields)
    stale <- try(nirs4all_native_workspace(root, "register", fields), silent = TRUE)
    stopifnot(inherits(stale, "try-error"), grepl("revision_conflict", stale))
    view <- nirs4all_native_workspace(root, "list", list(expected_revision = saved$revision),
                                     read_only = TRUE)
    stopifnot(identical(created$workspace_id, view$workspace_id),
              identical(saved$revision, 1L), identical(view$revision, 1L),
              identical(view$result$unavailable[[1L]]$missing, list(requirement)),
              nzchar(attr(view, "native_json")),
              inherits(try(nirs4all_native_workspace(root, "register", fields,
                read_only = TRUE), silent = TRUE), "try-error"))
    for (operation in retired_operations) {
      refused <- try(nirs4all_native_workspace(root, operation), silent = TRUE)
      stopifnot(inherits(refused, "try-error"), grepl("unknown variant", refused, fixed = TRUE))
    }

    nirs4all_native_workspace(root, "pack", list(destination = archive,
      expected_workspace_id = view$workspace_id, expected_revision = view$revision),
      read_only = TRUE)
    refused <- try(nirs4all_native_workspace(restored, "unpack",
      list(archive = archive), read_only = TRUE), silent = TRUE)
    stopifnot(inherits(refused, "try-error"), grepl("read_only", refused, fixed = TRUE),
              !file.exists(restored))
    unpacked <- nirs4all_native_workspace(restored, "unpack", list(archive = archive))
    restored_view <- nirs4all_native_workspace(restored, "list", read_only = TRUE)
    stopifnot(identical(unpacked$workspace_id, view$workspace_id),
              identical(unpacked$revision, view$revision),
              identical(restored_view, view))
    message("PASS native workspace single requirement and read-only access")
    message("PASS native workspace pack, unpack and retired-operation refusal")
  })

  local({
    locale <- Sys.getlocale("LC_CTYPE")
    on.exit(Sys.setlocale("LC_CTYPE", locale))
    stopifnot(identical(Sys.setlocale("LC_CTYPE", "C"), "C"))
    root <- tempfile("workspace utf8 ")
    on.exit(unlink(root, recursive = TRUE), add = TRUE)
    sample_label <- "Th\u00e9 vert n\u00b0 12"
    target <- "Temp\u00e9rature"
    prediction <- list(
      schema_version = 1L, target_names = list(target),
      sample_labels = list(sample_label), points = list(list(12.5))
    )
    nirs4all_native_workspace(root, "create", list(project_id = "utf8"))
    nirs4all_native_workspace(root, "append_prediction",
                              list(prediction_id = "p1", prediction = prediction))
    read <- nirs4all_native_workspace(root, "read_prediction",
                                      list(prediction_id = "p1"), read_only = TRUE)
    native_json <- attr(read, "native_json")
    stopifnot(identical(read$result$prediction$sample_labels, list(sample_label)),
              identical(read$result$prediction$target_names, list(target)),
              identical(Encoding(native_json), "UTF-8"),
              grepl(sample_label, native_json, fixed = TRUE, useBytes = TRUE),
              grepl(target, native_json, fixed = TRUE, useBytes = TRUE))
    message("PASS native workspace UTF-8 prediction labels under LC_CTYPE=C")
  })
}

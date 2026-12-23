library(nirs4all)

if (identical(Sys.getenv("NIRS4ALL_TEST_NATIVE_WORKSPACE"), "1")) {
  local({
    root <- tempfile("workspace with spaces ")
    replacement <- tempfile("replacement workspace ")
    archive <- tempfile(fileext = ".n4w")
    on.exit(unlink(c(root, replacement, archive), recursive = TRUE))
    nirs4all_native_workspace(root, "create", list(project_id = "first"))
    original <- nirs4all_open_workspace(root)
    stopifnot(length(nirs4all_workspace_runs(original)) == 0L,
              inherits(try(nirs4all_workspace_session(original, "missing"), silent = TRUE), "try-error"))

    nirs4all_native_workspace(replacement, "create", list(project_id = "second"))
    other <- nirs4all_open_workspace(replacement)
    stopifnot(identical(other$revision, original$revision),
              !identical(other$workspace_id, original$workspace_id))
    stopifnot(file.rename(root, paste0(root, "-original")), file.rename(replacement, root))
    on.exit(unlink(paste0(root, "-original"), recursive = TRUE), add = TRUE)
    stopifnot(inherits(try(nirs4all_workspace_runs(original), silent = TRUE), "try-error"),
              inherits(try(nirs4all_workspace_export(original, archive), silent = TRUE), "try-error"),
              !file.exists(archive))
    if (nzchar(Sys.getenv("NIRS4ALL_WORKSPACE_SCORE_SUMMARY_FIXTURE"))) {
      foreign_summary <- try(nirs4all_workspace_score_summaries(original, "missing"), silent = TRUE)
      stopifnot(inherits(foreign_summary, "try-error"),
                grepl("workspace_identity_mismatch", foreign_summary))
    }
    nirs4all_workspace_close(original)
    nirs4all_workspace_close(other)
    cat("PASS Core workspace handle refuses a different workspace at the same revision\n")
  })

  local({
    root <- tempfile("workspace records ")
    on.exit(unlink(root, recursive = TRUE))
    nirs4all_native_workspace(root, "create", list(project_id = "records"))
    references <- list()
    experiment <- Sys.getenv("NIRS4ALL_WORKSPACE_EXPERIMENT_FIXTURE")
    if (nzchar(experiment)) {
      nirs4all_native_workspace(root, "import_experiment", list(artifact = experiment))
      run <- nirs4all_native_workspace(root, "list", read_only = TRUE)$result$runs[[1L]]
      references <- list(list(kind = "run", run_id = run$run_id, sha256 = run$sha256))
    }

    profile <- "test.records.v1"
    record_id <- "caf\u00e9.1"
    payload <- '{"number":987654321098765432109876543210, "label":"caf\u00e9"}'
    append <- function(id, profile, document = "{}", references = list()) {
      fields <- list(profile = profile, record_id = id, fingerprint = "test-fingerprint",
                     payload_json = document)
      if (length(references)) fields$references <- references
      nirs4all_native_workspace(root, "append_record", fields)
    }
    append(record_id, profile, payload, references)
    append("second", profile)
    append(record_id, "test.other.v1")
    append("third", profile)

    # Each answer also holds the exact owner text of its own call (nirs4all_native_json()).
    values <- function(answer) { attr(answer, "native_json") <- NULL; answer }
    workspace <- nirs4all_open_workspace(root)
    record <- nirs4all_workspace_record(workspace, profile, record_id)
    page <- nirs4all_workspace_records(workspace, profile)
    stopifnot(identical(jsonlite::fromJSON(nirs4all_native_json(record))$result$payload_json, payload),
              length(jsonlite::fromJSON(nirs4all_native_json(page), simplifyVector = FALSE)$result) == 3L)
    stopifnot(identical(record$record_id, record_id), identical(record$payload_json, payload),
              identical(record$fingerprint, "test-fingerprint"),
              identical(vapply(page, `[[`, character(1), "record_id"), c("third", "second", record_id)),
              identical(page[[3L]], values(record)),
              identical(values(nirs4all_workspace_records(workspace, profile, offset = 1L, limit = 1L)), page[2L]),
              identical(values(nirs4all_workspace_records(workspace, profile, offset = 1L)), page[2:3]),
              identical(values(nirs4all_workspace_records(workspace, profile, limit = 0L)), list()),
              identical(values(nirs4all_workspace_records(workspace, profile, offset = 10L)), list()),
              identical(values(nirs4all_workspace_records(workspace, "test.absent.v1")), list()),
              identical(nirs4all_workspace_record(workspace, "test.other.v1", record_id)$payload_json, "{}"),
              is.null(nirs4all_workspace_record(workspace, profile, "missing")))
    if (length(references)) {
      stopifnot(identical(record$references[[1L]]$kind, "run"),
                identical(record$references[[1L]]$run_id, run$run_id),
                identical(record$references[[1L]]$sha256, run$sha256))
      cat("PASS Core workspace record retains its imported run reference\n")
    }

    newest <- append("fourth", profile)
    stale_record <- try(nirs4all_workspace_record(workspace, profile, record_id), silent = TRUE)
    stale_page <- try(nirs4all_workspace_records(workspace, profile), silent = TRUE)
    stopifnot(inherits(stale_record, "try-error"), grepl("revision_conflict", stale_record),
              inherits(stale_page, "try-error"), grepl("revision_conflict", stale_page))
    nirs4all_workspace_close(workspace)
    closed_record <- try(nirs4all_workspace_record(workspace, profile, record_id), silent = TRUE)
    closed_page <- try(nirs4all_workspace_records(workspace, profile), silent = TRUE)
    stopifnot(inherits(closed_record, "try-error"), grepl("closed or invalid", closed_record),
              inherits(closed_page, "try-error"), grepl("closed or invalid", closed_page))
    writeBin(charToRaw("damaged"), file.path(root, "objects", newest$result$sha256))
    corrupt <- try(nirs4all_open_workspace(root), silent = TRUE)
    stopifnot(inherits(corrupt, "try-error"), grepl("object_integrity", corrupt))
    cat("PASS Core workspace verified record lookup and pagination\n")
  })
}

score_fixture <- Sys.getenv("NIRS4ALL_WORKSPACE_SCORE_SUMMARY_FIXTURE")
if (nzchar(score_fixture)) {
  local({
    expected <- jsonlite::fromJSON(file.path(score_fixture, "summary.json"), simplifyVector = FALSE)
    workspace <- nirs4all_open_workspace(file.path(score_fixture, "core"))
    on.exit(nirs4all_workspace_close(workspace))
    summaries <- nirs4all_workspace_score_summaries(workspace, expected$run_id)
    stopifnot(length(summaries) == 1L)
    entry <- summaries[[1L]]
    stopifnot(setequal(names(entry), c(
      "variant_id", "producer_node", "producer_port", "metric", "task_type",
      "cv_basis", "cv_fold_count", "cv_scores", "final_scores"
    )), identical(entry[names(expected$summary[[1L]])], expected$summary[[1L]]),
      identical(entry$cv_basis, "fold_mean"), entry$cv_fold_count == 3L,
      abs(entry$cv_scores$val$rmse - 1.347829153981485) < 1e-14,
      abs(entry$final_scores$test$rmse - 1.0902385044310023) < 1e-14)

    destination <- tempfile("workspace linked scores ")
    on.exit(unlink(destination, recursive = TRUE), add = TRUE)
    imported <- nirs4all_import_workspace(file.path(score_fixture, "summary.n4w"), destination)
    on.exit(nirs4all_workspace_close(imported), add = TRUE)
    stopifnot(identical(nirs4all_workspace_score_summaries(imported, expected$run_id), summaries))
    nirs4all_native_workspace(destination, "remove_run", list(
      workspace_id = imported$workspace_id, run_id = expected$run_id, expected_revision = imported$revision))
    stale <- try(nirs4all_workspace_score_summaries(imported, expected$run_id), silent = TRUE)
    stopifnot(inherits(stale, "try-error"), grepl("revision_conflict", stale))
    nirs4all_workspace_close(imported)
    closed <- try(nirs4all_workspace_score_summaries(imported, expected$run_id), silent = TRUE)
    stopifnot(inherits(closed, "try-error"), grepl("closed or invalid", closed))
    cat("PASS Core workspace R linked score summaries across snapshot import and pinned lifecycle\n")
  })
}

fixture <- Sys.getenv("NIRS4ALL_WORKSPACE_FIXTURE")
if (nzchar(fixture)) {
  local({
    workspace <- nirs4all_open_workspace(fixture)
    on.exit(nirs4all_workspace_close(workspace))
    runs <- nirs4all_workspace_runs(workspace)
    run <- runs[[1L]]$run_id
    if (nzchar(score_fixture)) {
      unlinked <- try(nirs4all_workspace_score_summaries(workspace, run), silent = TRUE)
      stopifnot(inherits(unlinked, "try-error"), grepl("score summaries require manifest.score_links", unlinked, fixed = TRUE))
      cat("PASS Core workspace R score summaries refuse an unlinked experiment\n")
    }
    rows <- nirs4all_workspace_predictions(workspace, run)
    native <- nirs4all_native_workspace(fixture, "query",
      list(run_id = run, expected_revision = workspace$revision), read_only = TRUE)
    stopifnot(identical(rows, native$result$predictions), length(rows) == 5L,
              length(rows[[1L]]$sample_ids) > 0L)
    data <- jsonlite::fromJSON(Sys.getenv("NIRS4ALL_WORKSPACE_PREDICT_DATA"))
    oracle <- jsonlite::fromJSON(Sys.getenv("NIRS4ALL_WORKSPACE_PREDICT_ORACLE"))
    session <- nirs4all_workspace_session(workspace, run)
    predicted <- nirs4all_workspace_predict(session, data$x, data$sample_ids)
    observed <- as.numeric(unlist(predicted$y_pred))
    expected <- as.numeric(oracle$y_pred)
    stopifnot(identical(unlist(predicted$sample_ids), data$sample_ids),
              length(expected) == nrow(data$x), length(observed) == length(expected),
              length(expected) > 0L, all(is.finite(expected)), all(is.finite(observed)),
              max(abs(observed - expected)) < 1e-12)
    local({
      locale <- Sys.getlocale("LC_CTYPE")
      on.exit(Sys.setlocale("LC_CTYPE", locale))
      stopifnot(identical(Sys.setlocale("LC_CTYPE", "C"), "C"))
      order <- rev(seq_len(nrow(data$x)))
      ids <- data$sample_ids[order]
      permuted <- nirs4all_workspace_predict(session, data$x[order, , drop = FALSE], ids)
      stopifnot(identical(unlist(permuted$sample_ids), ids),
                length(unlist(permuted$y_pred)) == length(expected),
                max(abs(as.numeric(unlist(permuted$y_pred)) - expected[order])) < 1e-12)
    })

    archive <- tempfile("workspace \u00e9 snapshot ", fileext = ".n4w")
    destination <- tempfile("workspace \u00e9 imported ")
    stale_archive <- tempfile(fileext = ".n4w")
    on.exit(unlink(c(archive, destination, stale_archive), recursive = TRUE), add = TRUE)
    stopifnot(identical(nirs4all_workspace_export(workspace, archive), archive))
    imported <- nirs4all_import_workspace(archive, destination)
    on.exit(nirs4all_workspace_close(imported), add = TRUE)
    stopifnot(identical(nirs4all_workspace_predictions(imported, run), rows))
    imported_session <- nirs4all_workspace_session(imported, run)
    stopifnot(identical(nirs4all_workspace_predict(imported_session, data$x, data$sample_ids), predicted))

    nirs4all_native_workspace(destination, "register", list(
      artifact_id = "workspace-sdk-test", controller = "test.workspace",
      requirements = list(list(node = "learner", runtime = "r", lock_sha256 = strrep("a", 64))),
      expected_revision = imported$revision))
    stale <- try(nirs4all_workspace_predictions(imported, run), silent = TRUE)
    stopifnot(inherits(stale, "try-error"), grepl("revision_conflict", stale),
              inherits(try(nirs4all_workspace_runs(imported), silent = TRUE), "try-error"),
              inherits(try(nirs4all_workspace_predict(imported_session, data$x, data$sample_ids), silent = TRUE), "try-error"),
              inherits(try(nirs4all_workspace_export(imported, stale_archive), silent = TRUE), "try-error"),
              !file.exists(stale_archive))
    nirs4all_workspace_close(imported)
    stopifnot(isTRUE(imported_session$closed))
    nirs4all_workspace_close(workspace)
    stopifnot(isTRUE(session$closed),
              inherits(try(nirs4all_workspace_predictions(workspace, run), silent = TRUE), "try-error"),
              inherits(try(nirs4all_workspace_predict(session, data$x, data$sample_ids), silent = TRUE), "try-error"))
    cat("PASS Core workspace R query/session/native parity/export/import/Unicode/lifecycle and stale revision\n")
  })
}

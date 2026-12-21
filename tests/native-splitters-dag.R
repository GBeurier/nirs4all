strict <- identical(Sys.getenv("NIRS4ALL_REQUIRE_DAG_PARITY"), "1")
cli <- Sys.getenv("NIRS4ALL_DAGML_CLI")
if (!nzchar(cli)) cli <- Sys.which("dag-ml-cli")
available <- nzchar(cli) && file.exists(cli) &&
  requireNamespace("dagml", quietly = TRUE)
if (!available && strict) stop("native splitter DAG test requires dagml and CLI")

{
  library(nirs4all)
  X <- outer(seq_len(30L), seq_len(8L),
             function(i, j) sin(i * j / 11) + cos((i + j) / 7) + i * j / 100)
  sample_ids <- sprintf("sample:%04d", (13L * seq_len(nrow(X))) %% 31L)
  rownames(X) <- sample_ids
  y <- 1.2 + 0.7 * X[, 2L] - 0.3 * X[, 6L]
  names(y) <- sample_ids
  groups <- rep(sprintf("batch:%02d", (7L * seq_len(15L)) %% 17L), each = 2L)
  names(groups) <- sample_ids
  pipeline <- nirs4all_pipeline(learner = nirs4all_pls(2L))
  specs <- list(
    spxy_fold = nirs4all_native_splitter("spxy_fold", n_splits = 3L),
    spxy_group_fold = nirs4all_native_splitter("spxy_group_fold", n_splits = 3L),
    binned_strat_group_fold = nirs4all_native_splitter(
      "binned_strat_group_fold", n_splits = 3L, n_bins = 2L, seed = 42L)
  )
  owner_splits <- lapply(names(specs), function(kind) {
    grouped <- kind != "spxy_fold"
    args <- c(list(kind = kind, X = if (kind == "binned_strat_group_fold") NULL else X,
                   Y = matrix(y, ncol = 1L),
                   groups = if (grouped) match(groups, unique(groups)) else NULL),
              specs[[kind]]$params)
    splits <- lapply(seq_len(3L), function(index)
      do.call(n4m::n4m_splitter_run, c(args, list(fold = index))))
    stopifnot(identical(sort(unlist(lapply(splits, `[[`, "test"),
                                    use.names = FALSE)), seq_len(nrow(X))))
    for (index in seq_len(3L)) {
      split <- splits[[index]]
      actual <- nirs4all_native_split(specs[[kind]], X, y, sample_ids,
        if (grouped) groups else NULL, fold = index)
      stopifnot(identical(actual$train, split$train), identical(actual$test, split$test),
                identical(actual$train_sample_ids, sample_ids[split$train]),
                identical(actual$test_sample_ids, sample_ids[split$test]))
      if (grouped)
        stopifnot(!length(intersect(groups[split$train], groups[split$test])))
    }
    splits
  })
  names(owner_splits) <- names(specs)
  stopifnot(inherits(try(nirs4all_dag_cv_refit_predict(
    pipeline, X, y, folds = 3L, sample_ids = sample_ids,
    splitter = nirs4all_native_splitter("kennard_stone"),
    cli = "not-needed"), silent = TRUE), "try-error"),
    inherits(try(nirs4all_dag_cv_refit_predict(
      pipeline, X, y, folds = 3L, sample_ids = sample_ids,
      splitter = nirs4all_native_splitter("spxy_fold", n_splits = 4L),
      cli = "not-needed"), silent = TRUE), "try-error"),
    inherits(try(nirs4all_dag_cv_refit_predict(
      pipeline, X, y, folds = 3L, sample_ids = sample_ids,
      group_ids = groups, splitter = specs$spxy_fold,
      cli = "not-needed"), silent = TRUE), "try-error"))
  if (available && strict) {
  for (kind in names(specs)) {
    grouped <- kind != "spxy_fold"
    outcome <- nirs4all_dag_cv_refit_predict(
      pipeline, X, y, folds = 3L, sample_ids = sample_ids,
      group_ids = if (grouped) groups else NULL,
      splitter = specs[[kind]], cli = cli, root_seed = 19L)
    dsl <- jsonlite::fromJSON(file.path(outcome$workdir, "dsl.json"),
                              simplifyVector = FALSE)
    stopifnot(identical(dsl$split_invocation$params$kind, "precomputed"),
              identical(dsl$split_invocation$fold_set$id,
                        paste0("folds:nirs4all-r:n4m:", kind)),
              identical(dsl$root_seed, 19L),
              identical(as.integer(outcome$fit_cv_result_count), 3L))
    expected_oof <- stats::setNames(numeric(nrow(X)), sample_ids)
    for (index in seq_len(3L)) {
      native <- owner_splits[[kind]][[index]]
      fold <- dsl$split_invocation$fold_set$folds[[index]]
      train_ids <- as.character(unlist(fold$train_sample_ids, use.names = FALSE))
      valid_ids <- as.character(unlist(fold$validation_sample_ids,
                                       use.names = FALSE))
      stopifnot(identical(fold$fold_id, paste0("fold:", index - 1L)),
                identical(train_ids, sort(sample_ids[native$train])),
                identical(valid_ids, sort(sample_ids[native$test])))
      if (grouped)
        stopifnot(!length(intersect(groups[train_ids], groups[valid_ids])))
      fitted <- nirs4all_fit(pipeline, X[train_ids, , drop = FALSE], y[train_ids])
      expected_oof[valid_ids] <- predict(fitted, X[valid_ids, , drop = FALSE])
    }
    oof <- outcome$oof_average_results[[1L]]$aggregated_predictions[[1L]]
    oof_ids <- vapply(oof$unit_ids, `[[`, "", "id")
    oof_values <- vapply(oof$values,
                         function(value) as.numeric(value[[1L]]), numeric(1))
    stopifnot(length(oof_ids) == nrow(X),
              max(abs(oof_values - expected_oof[oof_ids])) < 1e-10)
    heldout <- X[c(2L, 11L, 25L), , drop = FALSE] + 0.03
    stopifnot(max(abs(nirs4all_dag_predict(outcome, heldout) -
                      predict(nirs4all_fit(pipeline, X, y), heldout))) < 1e-10)
    if (kind == "spxy_fold") {
      # Each fold still partitions the samples, but validation repeats one ID
      # across folds. The DAG compiler owns this campaign-level refusal.
      duplicate_id <- dsl$split_invocation$fold_set$folds[[1L]]$validation_sample_ids[[1L]]
      fold <- dsl$split_invocation$fold_set$folds[[2L]]
      fold$train_sample_ids <- setdiff(fold$train_sample_ids, list(duplicate_id))
      fold$validation_sample_ids <- c(fold$validation_sample_ids, list(duplicate_id))
      dsl$split_invocation$fold_set$folds[[2L]] <- fold
      invalid_dsl <- file.path(outcome$workdir, "overlapping-validation.json")
      jsonlite::write_json(dsl, invalid_dsl, auto_unbox = TRUE, null = "null",
                           digits = 17)
      refusal <- suppressWarnings(system2(cli, c("compile-pipeline-dsl",
        "--dsl", shQuote(invalid_dsl), "--controllers",
        shQuote(file.path(outcome$workdir, "controllers.json"))),
        stdout = TRUE, stderr = TRUE))
      if (is.null(attr(refusal, "status")) ||
          !any(grepl("appears in validation 2 time(s), expected exactly once",
                     refusal, fixed = TRUE)))
        stop("DAG did not refuse repeated validation membership: ",
             paste(refusal, collapse = "\n"), call. = FALSE)
    }
  }
  stopifnot(inherits(try(nirs4all_dag_cv_refit_predict(
    pipeline, X, y, folds = 3L, sample_ids = sample_ids,
    splitter = nirs4all_native_splitter("kennard_stone"), cli = cli),
    silent = TRUE), "try-error"),
    inherits(try(nirs4all_dag_cv_refit_predict(
      pipeline, X, y, folds = 3L, sample_ids = sample_ids,
      splitter = nirs4all_native_splitter("spxy_fold", n_splits = 4L), cli = cli),
      silent = TRUE), "try-error"),
    inherits(try(nirs4all_dag_cv_refit_predict(
      pipeline, X, y, folds = 3L, sample_ids = sample_ids, group_ids = groups,
      splitter = specs$spxy_fold, cli = cli), silent = TRUE), "try-error"))
  message("three native fold kinds drive DAG CV/OOF/refit/replay with exact IDs")
  }
  message("three native fold kinds cover disjoint sample IDs and preserve groups")
}

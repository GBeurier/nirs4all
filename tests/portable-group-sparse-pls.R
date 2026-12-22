library(nirs4all)
source(if (file.exists("helpers/reference_models.R"))
  "helpers/reference_models.R" else "tests/helpers/reference_models.R", local = TRUE)

# Only the portable owner route needs Core; direct Methods checks stay active.
core_cli <- Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")
if (!nzchar(core_cli)) core_cli <- "nirs4all-core-archive"
if (!file.exists(core_cli)) core_cli <- unname(Sys.which(core_cli))
core_available <- nzchar(core_cli) && file.exists(core_cli) && !dir.exists(core_cli)
if (!core_available) {
  if (identical(Sys.getenv("NIRS4ALL_REQUIRE_CORE_PORTABLE"), "1"))
    stop("portable-group-sparse-pls.R portable route requires nirs4all-core-archive")
  message("SKIP portable-group-sparse-pls.R: Core-backed portable route requires ",
          "nirs4all-core-archive (NIRS4ALL_CORE_CLI or PATH); direct Methods checks still run")
}

X <- outer(seq_len(28L), seq_len(8L), function(i, j)
  sin(i * j / 10) + cos(i / 3 + j / 8) + i * j / 110)
colnames(X) <- paste0("wl", seq_len(ncol(X)))
y <- 1.2 + 0.65 * X[, 2L] - 0.3 * X[, 6L]
held <- X[c(3L, 11L, 23L), , drop = FALSE] + 0.047
groups <- stats::setNames(rep(c(2L, 9L), each = 4L), colnames(X))

for (steps in list(list(), list(nirs4all_snv()))) {
  # SNV drops column names; the portable assignment is explicitly positional.
  assignment <- if (length(steps)) unname(groups) else groups
  pipeline <- nirs4all_pipeline(steps,
    nirs4all_group_sparse_pls(2L, assignment, keep_groups = 1L))
  expected <- predict(nirs4all_fit(pipeline, X, y), held)
  prepare <- if (length(steps)) ref_snv else identity
  stopifnot(max(abs(expected - ref_group_pls_predict(prepare(X), y, prepare(held),
    2L, groups, keep = 1L))) < 1e-10)
  for (format in c("json", "yaml")) {
    exported <- nirs4all_export_pipeline(pipeline, format)
    recipe <- if (identical(format, "json"))
      jsonlite::fromJSON(exported, simplifyVector = FALSE) else
      yaml::yaml.load(exported)
    model <- tail(recipe$pipeline, 1L)[[1L]]$model
    stopifnot(identical(model$class, "n4m.GroupSparsePLS"),
      identical(unlist(model$params$group_assignment, use.names = FALSE),
        unname(groups)),
      identical(as.integer(unlist(model$params$keep_groups)), 1L),
      identical(as.integer(model$params$n_components), 2L),
      identical(tail(nirs4all_portable_class_names(
        nirs4all_load_pipeline(exported)), 1L), "n4m.GroupSparsePLS"))
    restored <- nirs4all_pipeline_from_portable(exported)
    stopifnot(identical(restored$learner$spec$params$group_assignment,
        unname(groups)),
      identical(as.integer(restored$learner$spec$params$keep_groups), 1L),
      max(abs(predict(nirs4all_fit(restored, X, y), held) - expected)) < 1e-10)
    if (core_available) stopifnot(
      max(abs(nirs4all_run_portable_pipeline(exported,
        list(X = X, y = y))$selected$predictions -
        predict(nirs4all_fit(restored, X, y), X))) < 1e-10)
    restored_fit <- nirs4all_fit(restored, X, y)
    stopifnot(inherits(try(predict(restored_fit,
      held[, rev(seq_len(ncol(held))), drop = FALSE]),
      silent = TRUE), "try-error"))
  }
}

valid <- list(pipeline = list(list(model = list(
  class = "n4m.GroupSparsePLS", params = list(n_components = 2L,
    group_assignment = as.list(unname(groups)), keep_groups = list(1L), mode = "regression")))))
for (change in list(
  function(recipe) { recipe$pipeline[[1L]]$model$params$group_assignment <- NULL; recipe },
  function(recipe) { recipe$pipeline[[1L]]$model$params$group_assignment <- as.list(unname(groups[-1L])); recipe },
  function(recipe) { recipe$pipeline[[1L]]$model$params$group_assignment <- as.list(groups); recipe },
  function(recipe) { recipe$pipeline[[1L]]$model$params$group_assignment[[1L]] <- -1L; recipe },
  function(recipe) { recipe$pipeline[[1L]]$model$params$group_assignment[[1L]] <- 0.5; recipe },
  function(recipe) { recipe$pipeline[[1L]]$model$params$group_lambda <- -0.1; recipe },
  function(recipe) { recipe$pipeline[[1L]]$model$params$group_lambda <- Inf; recipe },
  function(recipe) { recipe$pipeline[[1L]]$model$params$n_components <- 0L; recipe },
  function(recipe) { recipe$pipeline[[1L]]$model$params$n_components <- "2"; recipe },
  function(recipe) { recipe$pipeline[[1L]]$model$params$extra <- 1L; recipe })) {
  invalid <- change(valid)
  stopifnot(inherits(try(nirs4all_pipeline_from_portable(invalid),
    silent = TRUE), "try-error") ||
    inherits(try(nirs4all_fit(nirs4all_pipeline_from_portable(invalid),
      X, y), silent = TRUE), "try-error"))
}
stopifnot(inherits(try(nirs4all_fit(
  nirs4all_pipeline_from_portable(list(pipeline = list(
    list(class = "n4m.SPA", params = list(profile = "auswahl_0_9", top_k = 4L)),
    valid$pipeline[[1L]]))), X, y), silent = TRUE), "try-error"))

message("portable GroupSparsePLS JSON/YAML round trip passed")

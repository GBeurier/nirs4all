library(nirs4all)
source(if (file.exists("helpers/core_roles.R"))
  "helpers/core_roles.R" else "tests/helpers/core_roles.R", local = TRUE)

X <- outer(seq_len(21L), seq_len(12L), function(s, b)
  sin(s * b / 9) + cos(s + b / 7) + s * b / 100)
colnames(X) <- paste0("wl", seq_len(ncol(X)))
y <- 1.3 + 0.7 * X[, 2L] - 0.4 * X[, 6L]
held <- X[c(2L, 8L, 17L), , drop = FALSE] + 0.031
params <- list(
  ridge = list(), ridge_pls = list(), robust_pls = list(),
  cppls = list(), sparse_simpls = list(), ecr = list(),
  continuum_regression = list(alpha = 0.5), mir_pls = list(),
  fused_sparse_pls = list(),
  bagging_pls = list(n_estimators = 7L, seed = 13L),
  boosting_pls = list(n_estimators = 7L, learning_rate = 0.3),
  random_subspace_pls = list(n_estimators = 7L,
    features_per_subspace = 5L, seed = 13L),
  n_pls = list(mode_j = 3L, mode_k = 4L))

check <- function(pipeline) {
  fitted <- nirs4all_fit(pipeline, X, y)
  bundle_text <- nirs4all_export_trained_pipeline(fitted)
  document <- jsonlite::fromJSON(bundle_text, simplifyVector = FALSE)
  manifest <- jsonlite::fromJSON(document$manifest_json,
    simplifyVector = FALSE)
  expected_class <- tail(nirs4all_portable_class_names(
    nirs4all_load_pipeline(nirs4all_export_pipeline(pipeline))), 1L)
  stopifnot(identical(document$schema,
    "nirs4all.n4m.trained_pipeline.v5"),
    identical(manifest$fit_recipe_assertion,
      list(kind = "affine_recipe", recipe_class = expected_class)),
    identical(manifest$preprocessing_owner, "external"),
    identical(n4m::n4m_model_descriptor(
      jsonlite::base64_dec(document$model$payload))$algorithm, 11L))
  imported <- nirs4all_import_trained_pipeline(bundle_text)
  expected <- predict(fitted, held)
  stopifnot(max(abs(predict(imported, held) - expected)) < 1e-12,
    max(abs(predict(nirs4all_retrain(imported, X, y), held) - expected)) < 1e-8)
  stopifnot(inherits(try(predict(imported, held[, rev(seq_len(ncol(held))),
    drop = FALSE]), silent = TRUE), "try-error"),
    inherits(try(predict(imported, unname(held)), silent = TRUE), "try-error"))
  path <- tempfile(fileext = ".rds")
  nirs4all_save(imported, path)
  stopifnot(max(abs(predict(nirs4all_load(path), held) - expected)) < 1e-12)
  unlink(path)
  list(document = document, manifest = manifest, fitted = fitted)
}

for (method in names(params))
  check(nirs4all_pipeline(learner = nirs4all_n4m_method(
    method, 2L, params[[method]])))

# External train-fitted references and branch widths remain part of the
# manifest; the affine N4MM model only sees the transformed feature width.
profiles <- list(
  msc = nirs4all_pipeline(list(nirs4all_msc()),
    nirs4all_n4m_method("fused_sparse_pls")),
  emsc = nirs4all_pipeline(list(nirs4all_emsc()),
    nirs4all_n4m_method("bagging_pls", params = list(
      n_estimators = 7L, seed = 13L))),
  spa = nirs4all_pipeline(list(nirs4all_spa(profile = "auswahl_0_9", top_k = 5L, n_components = 2L)),
    nirs4all_n4m_method("bagging_pls", params = list(
      n_estimators = 7L, seed = 13L))),
  selector = nirs4all_pipeline(list(nirs4all_n4m_selector(
    "selection.wvc", 2L, list(top_k = 5L))),
    nirs4all_n4m_method("random_subspace_pls", params = list(
      n_estimators = 7L, features_per_subspace = 5L, seed = 13L))),
  branch = nirs4all_pipeline(list(nirs4all_concat(list(
    baseline = list(nirs4all_snv()), native = list(nirs4all_msc())))),
    nirs4all_n4m_method("ridge")),
  npls_branch = nirs4all_pipeline(list(nirs4all_concat(list(
    baseline = list(nirs4all_snv()), native = list(nirs4all_msc())))),
    nirs4all_n4m_method("n_pls", params = list(
      mode_j = 3L, mode_k = 8L))))
for (name in names(profiles)) {
  if (!core_available && name %in% c("spa", "selector")) next
  check(profiles[[name]])
}

original <- check(nirs4all_pipeline(learner = nirs4all_n4m_method(
  "bagging_pls", params = list(n_estimators = 7L, seed = 13L))))
document <- original$document
manifest <- original$manifest
emit <- function(doc) as.character(jsonlite::toJSON(doc, auto_unbox = TRUE,
  null = "null", digits = 17L))
rehash <- function(doc, state) {
  doc$manifest_json <- emit(state)
  doc$manifest_sha256 <- digest::digest(doc$manifest_json,
    algo = "sha256", serialize = FALSE)
  doc
}
different_sha256 <- function(value) paste0(
  if (substring(value, 1L, 1L) == "0") "1" else "0", substring(value, 2L))
bad <- document
bad$manifest_sha256 <- different_sha256(document$manifest_sha256)
stopifnot(!identical(bad$manifest_sha256, document$manifest_sha256))
stopifnot(inherits(try(nirs4all_import_trained_pipeline(emit(bad)),
  silent = TRUE), "try-error"))
bad <- document
bad$model$sha256 <- different_sha256(document$model$sha256)
stopifnot(!identical(bad$model$sha256, document$model$sha256))
stopifnot(inherits(try(nirs4all_import_trained_pipeline(emit(bad)),
  silent = TRUE), "try-error"))
for (alter in list(
  function(state) { state$input_n_features <- 11L; state },
  function(state) { state$fit_recipe_assertion$recipe_class <- "n4m.Ridge"; state },
  function(state) { state$fit_recipe_assertion$kind <- "trained_ensemble"; state },
  function(state) { state$preprocessing_owner <- "embedded_methods"; state })) {
  bad <- rehash(document, alter(manifest))
  stopifnot(inherits(try(nirs4all_import_trained_pipeline(emit(bad)),
    silent = TRUE), "try-error"))
}
bad <- document
bad$schema <- "nirs4all.n4m.trained_pipeline.v1"
stopifnot(inherits(try(nirs4all_import_trained_pipeline(emit(bad)),
  silent = TRUE), "try-error"))
npls <- check(nirs4all_pipeline(learner = nirs4all_n4m_method(
  "n_pls", params = list(mode_j = 3L, mode_k = 4L))))
wrong_modes <- npls$manifest
wrong_modes$recipe$pipeline[[1L]]$model$params$mode_k <- 5L
stopifnot(inherits(try(nirs4all_import_trained_pipeline(emit(
  rehash(npls$document, wrong_modes))), silent = TRUE), "try-error"))
pls <- nirs4all_fit(nirs4all_pipeline(learner = nirs4all_pls(2L)), X, y)
bad <- document
bytes <- nirs4all_export_native_model(pls)
bad$model$payload <- jsonlite::base64_enc(bytes)
bad$model$sha256 <- digest::digest(bytes, algo = "sha256", serialize = FALSE)
stopifnot(inherits(try(nirs4all_import_trained_pipeline(emit(bad)),
  silent = TRUE), "try-error"))

# A valid old assertion and checksums cannot make an obsolete fit recipe current.
for (method in c("continuum_regression", "group_sparse_pls")) {
  spec <- if (identical(method, "continuum_regression")) list(alpha = 0.5) else
    list(group_assignment = rep(0:2, each = 4L), keep_groups = 2L, mode = "regression")
  fit <- nirs4all_fit(nirs4all_pipeline(learner =
    nirs4all_n4m_method(method, params = spec)), X, y)
  doc <- jsonlite::fromJSON(nirs4all_export_trained_pipeline(fit), simplifyVector = FALSE)
  state <- jsonlite::fromJSON(doc$manifest_json, simplifyVector = FALSE)
  legacy <- if (identical(method, "continuum_regression")) "tau" else "group_lambda"
  state$recipe$pipeline[[1L]]$model$params[[legacy]] <- 0.2
  err <- tryCatch(nirs4all_import_trained_pipeline(emit(rehash(doc, state))), error = conditionMessage)
  stopifnot(is.character(err), grepl(paste("Historical", legacy), err, fixed = TRUE) ||
    grepl("Historical continuum tau", err, fixed = TRUE))
}

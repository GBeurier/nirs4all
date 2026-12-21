# The refit worker knows which implementation was fitted. The exporting
# process may use a different installation and must never infer those pins.
.nirs4all_record_mlr3 <- function(fitted, artifact, X) {
  model <- fitted$state
  # A session-only subclass can inherit a package prediction method.
  owner <- topenv(model$.__enclos_env__)
  if (!isNamespace(owner)) return(invisible(NULL))
  predict <- model$.__enclos_env__$private$.predict
  if (!is.function(predict)) return(invisible(NULL))
  ns <- topenv(environment(predict))
  if (!isNamespace(ns)) return(invisible(NULL))
  provider <- getNamespaceName(ns)
  packages <- unique(c("nirs4all", "n4m", "R6", "mlr3", getNamespaceName(owner),
                       provider, model$packages))
  if (nirs4all_has_recipes(fitted$steps)) packages <- unique(c(packages, "recipes"))
  versions <- vapply(packages, .nirs4all_package_version, "")
  if (anyNA(versions)) return(invisible(NULL))
  declaration <- list(
    schema = "nirs4all-r.mlr3-refit.v1", model_sha256 = artifact$content_fingerprint,
    serialization_version = infoRDS(artifact$uri)$version,
    learner = model$id, provider = provider, learner_class = as.list(class(model)),
    n_features = ncol(X), feature_names = as.list(colnames(X)),
    runtime = list(r = as.character(getRversion()), platform = R.version$platform,
                   packages = as.list(versions)))
  jsonlite::write_json(declaration, paste0(artifact$uri, ".replay.json"), auto_unbox = TRUE)
}

.nirs4all_package_version <- function(package) {
  if (package %in% loadedNamespaces())
    return(as.character(getNamespaceVersion(package)))
  tryCatch(as.character(utils::packageVersion(package)), error = function(e) NA_character_)
}

.nirs4all_check_replay_runtime <- function(requirements) {
  if (!identical(requirements$r, as.character(getRversion())) ||
      !identical(requirements$platform, R.version$platform))
    stop("R replay requires the recorded R version and platform", call. = FALSE)
  for (package in names(requirements$packages)) {
    if (!identical(.nirs4all_package_version(package), requirements$packages[[package]]))
      stop("R replay requires ", package, " ", requirements$packages[[package]], call. = FALSE)
  }
}

.nirs4all_replay_model <- function(records) {
  ids <- vapply(records, function(x) x$node_id, "")
  index <- match("model:nirs4all-r", ids)
  if (is.na(index) || anyDuplicated(ids))
    stop("R replay requires one model and unique refit nodes", call. = FALSE)
  for (i in seq_along(records)) {
    a <- records[[i]]$artifact
    model <- i == index
    kinds <- if (model) "nirs4all_r_model" else c("nirs4all_r_transform", "nirs4all_r_concat")
    controller <- if (model) "controller:nirs4all-r" else if (identical(a$kind, "nirs4all_r_concat"))
      "controller:nirs4all-r-concat" else "controller:nirs4all-r-transform"
    if (!identical(a$backend, "rds") || !identical(a$plugin, "nirs4all-r") ||
        !isTRUE(a$kind %in% kinds) || !identical(a$controller_id, controller) ||
        !identical(records[[i]]$controller_id, controller))
      stop("R replay requires RDS refit artifacts from the R adapter", call. = FALSE)
  }
  records[[index]]$artifact
}

.nirs4all_check_declaration <- function(declaration, model) {
  packages <- declaration$runtime$packages
  if (!identical(declaration$schema, "nirs4all-r.mlr3-refit.v1") ||
      !identical(declaration$serialization_version, 3L) ||
      !identical(declaration$model_sha256, model$content_fingerprint) ||
      !isTRUE("LearnerRegr" %in% declaration$learner_class) ||
      !is.list(packages) || anyDuplicated(names(packages)) ||
      !all(vapply(packages, function(version)
        is.character(version) && length(version) == 1L &&
          !is.na(version) && nzchar(version), logical(1))) ||
      !isTRUE(declaration$provider %in% names(packages)) ||
      !all(c("mlr3", "R6", "n4m", "nirs4all") %in% names(packages)) ||
      !identical(packages$nirs4all, model$plugin_version) ||
      !isTRUE(declaration$n_features > 0) ||
      !length(declaration$feature_names) %in% c(0L, declaration$n_features))
    stop("Invalid packaged mlr3 refit declaration", call. = FALSE)
}

.nirs4all_replay_json <- function(path) {
  jsonlite::parse_json(paste(readLines(path, warn = FALSE, encoding = "UTF-8"),
                             collapse = "\n"), simplifyVector = FALSE)
}

#' Package a trusted R DAG refit for replay with its installed learner
#' @export
nirs4all_dag_export <- function(outcome, path,
    core_cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  records <- outcome$bundle$refit_artifacts
  model <- .nirs4all_replay_model(records)
  root <- normalizePath(file.path(outcome$workdir, "artifacts"), mustWork = TRUE)
  stage <- tempfile("nirs4all-r-export-")
  if (!dir.create(stage, mode = "0700")) stop("Cannot stage R replay", call. = FALSE)
  on.exit(unlink(stage, recursive = TRUE), add = TRUE)
  for (i in seq_along(records)) {
    artifact <- records[[i]]$artifact
    original <- normalizePath(artifact$uri, mustWork = TRUE)
    name <- sprintf("refit-%06d.rds", i)
    copy <- file.path(stage, name)
    if (!startsWith(original, paste0(root, .Platform$file.sep)) ||
        !file.copy(original, copy) ||
        !identical(digest::digest(copy, algo = "sha256", file = TRUE),
                   artifact$content_fingerprint) ||
        !isTRUE(file.size(copy) == artifact$size_bytes))
      stop("DAG refit artifact identity or content mismatch", call. = FALSE)
    records[[i]]$artifact$uri <- name
  }
  receipt <- paste0(model$uri, ".replay.json")
  if (!file.exists(receipt))
    stop("Export requires a packaged mlr3 regression refit with recorded versions", call. = FALSE)
  recorded <- .nirs4all_replay_json(receipt)
  .nirs4all_check_declaration(recorded, model)
  declaration <- outcome$replay_declaration
  if (is.null(declaration)) declaration <- recorded else {
    .nirs4all_check_declaration(declaration, model)
    if (!all(names(recorded$runtime$packages) %in% names(declaration$runtime$packages)))
      stop("R replay declaration omits a recorded package requirement", call. = FALSE)
  }
  if (!identical(as.list(outcome$feature_names), declaration$feature_names))
    stop("R replay feature names differ from refit", call. = FALSE)
  portable <- list(schema = "nirs4all-r.dag-replay.v1", refit = declaration,
                   bundle_id = outcome$bundle$bundle_id,
                   selected_variant_id = outcome$bundle$selected_variant_id,
                   refit_artifacts = records)
  jsonlite::write_json(portable, file.path(stage, "replay.json"),
                       auto_unbox = TRUE, digits = NA, null = "null")
  members <- c("replay.json", vapply(records, function(x) x$artifact$uri, ""))
  contents <- lapply(records, function(record) {
    a <- record$artifact
    list(path = a$uri, byte_length = a$size_bytes, sha256 = a$content_fingerprint)
  })
  source <- file.path(stage, "replay.json")
  fingerprint <- digest::digest(source, algo = "sha256", file = TRUE)
  contents <- c(list(list(path = "replay.json", byte_length = file.size(source),
                          sha256 = fingerprint)), contents)
  artifact <- list(
    id = "refit", kind = "model", owner = "nirs4all-r",
    content_type = list(id = "nirs4all-r.dag-replay", version = 1L),
    identity = list(owner = "nirs4all-r", schema = "nirs4all-r.dag-replay",
                    schema_version = 1L, fingerprint_profile = "sha256.raw.v1",
                    fingerprint = fingerprint),
    storage = list(kind = "embedded", root_member = "replay.json",
                   member_paths = as.list(members)), requirements = NULL)
  manifest <- list(schema = "nirs4all.n4a.container.v1", schema_version = 1L,
                   minimum_reader_version = 1L, required_features = list(),
                   physical_profile = "zip-stored.v1",
                   container_id = paste0("container:", fingerprint),
                   members = contents, artifacts = list(artifact),
                   links = list(), entrypoints = list())
  descriptor <- file.path(stage, "manifest.json")
  sources <- file.path(stage, "members.json")
  jsonlite::write_json(manifest, descriptor, auto_unbox = TRUE, null = "null")
  jsonlite::write_json(lapply(members, function(name) list(path = name, file = name)),
                       sources, auto_unbox = TRUE)
  nirs4all_n4a_write(descriptor, sources, path, core_cli = core_cli)
}

.nirs4all_read_replay <- function(extracted) {
  manifest <- .nirs4all_replay_json(extracted$manifest_file)
  members <- extracted$report$members
  paths <- vapply(members, function(x) x$path, "")
  root <- match("replay.json", paths)
  entry <- Filter(function(a) identical(a$id, "refit"), manifest$artifacts)
  if (length(entry) != 1L || is.na(root) ||
      !identical(entry[[1L]]$owner, "nirs4all-r") ||
      !identical(entry[[1L]]$kind, "model") ||
      !identical(entry[[1L]]$content_type$id, "nirs4all-r.dag-replay") ||
      !identical(entry[[1L]]$content_type$version, 1L) ||
      !identical(entry[[1L]]$storage$root_member, "replay.json") ||
      !identical(entry[[1L]]$identity$fingerprint, members[[root]]$sha256))
    stop("Unsupported R DAG replay artifact", call. = FALSE)
  catalog <- vapply(manifest$members, function(x) x$path, "")
  source <- file.path(extracted$directory, members[[root]]$file)
  payload <- .nirs4all_replay_json(source)
  if (!identical(payload$schema, "nirs4all-r.dag-replay.v1"))
    stop("Unsupported R DAG replay schema", call. = FALSE)
  records <- payload$refit_artifacts
  .nirs4all_check_declaration(payload$refit, .nirs4all_replay_model(records))
  expected <- vapply(records, function(x) x$artifact$uri, "")
  if (anyDuplicated(expected) ||
      !setequal(c("replay.json", expected), unlist(entry[[1L]]$storage$member_paths)))
    stop("Incomplete R refit member set", call. = FALSE)
  for (record in records) {
    artifact <- record$artifact
    member <- manifest$members[[match(artifact$uri, catalog)]]
    if (!identical(artifact$content_fingerprint, member$sha256) ||
        !isTRUE(artifact$size_bytes == member$byte_length))
      stop("R replay refit fingerprint mismatch", call. = FALSE)
  }
  payload
}

#' Inspect an R replay declaration without loading model code
#' @export
nirs4all_dag_inspect <- function(path,
    core_cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  scratch <- tempfile("nirs4all-replay-")
  on.exit(unlink(scratch, recursive = TRUE), add = TRUE)
  extracted <- nirs4all_n4a_read(path, scratch, member = "replay.json", core_cli = core_cli)
  .nirs4all_read_replay(extracted)
}

#' Restore an approved R replay archive into a new private directory
#' @export
nirs4all_dag_import <- function(path, expected_sha256, workdir,
    core_cli = Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")) {
  if (missing(expected_sha256) || !is.character(expected_sha256) ||
      length(expected_sha256) != 1L || !grepl("^[0-9a-f]{64}$", expected_sha256))
    stop("Supply the trusted archive SHA-256 before importing R state", call. = FALSE)
  workdir <- .nirs4all_n4a_new_path(workdir, "workdir")
  if (!dir.create(workdir, mode = "0700", showWarnings = FALSE))
    stop("R replay requires a new workdir", call. = FALSE)
  on.exit(unlink(workdir, recursive = TRUE), add = TRUE)
  extracted <- nirs4all_n4a_read(path, file.path(workdir, "artifacts"),
                                 expected_sha256 = expected_sha256,
                                 artifact = "refit", core_cli = core_cli)
  payload <- .nirs4all_read_replay(extracted)
  .nirs4all_check_replay_runtime(payload$refit$runtime)
  members <- extracted$report$members
  paths <- vapply(members, function(x) x$path, "")
  records <- lapply(payload$refit_artifacts, function(record) {
    member <- members[[match(record$artifact$uri, paths)]]
    record$artifact$uri <- file.path(extracted$directory, member$file)
    record
  })
  # Retain the checked package requirements for a later export of this refit.
  model <- .nirs4all_replay_model(records)
  jsonlite::write_json(payload$refit, paste0(model$uri, ".replay.json"),
                       auto_unbox = TRUE, digits = NA, null = "null")
  outcome <- list(workdir = workdir, feature_names = unlist(payload$refit$feature_names),
                  replay_declaration = payload$refit,
                  bundle = list(bundle_id = payload$bundle_id,
                                selected_variant_id = payload$selected_variant_id,
                                refit_artifacts = records))
  on.exit(NULL)
  outcome
}

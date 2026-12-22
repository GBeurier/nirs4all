# Methods-backed process controller for already materialized numeric sources.
# DAG-ML owns all plans, folds, OOF construction, signing and replay validation.
.nirs4all_role_id <- "controller:methods.r.regression"
.nirs4all_role_version <- "1.0.0"
.nirs4all_role_plugin <- "dagml.methods.r.regression"
.nirs4all_role_empty <- function() structure(list(), names = character())
.nirs4all_role_require <- function(ok, message) {
  if (!isTRUE(ok)) stop(message, call. = FALSE)
}
.nirs4all_role_ids <- function(value, label) {
  if (is.list(value)) value <- unlist(value, use.names = FALSE)
  .nirs4all_role_require(is.character(value) && length(value) > 0L &&
    !anyNA(value) && all(nzchar(trimws(value))) && !anyDuplicated(value),
    paste(label, "needs unique nonempty IDs or names"))
  unname(value)
}
.nirs4all_role_map <- function(value, label, nonempty = FALSE) {
  .nirs4all_role_require(is.list(value) && (!nonempty || length(value) > 0L) &&
    (!length(value) || (!is.null(names(value)) && !anyNA(names(value)) &&
      all(nzchar(names(value))) && !anyDuplicated(names(value)))),
    paste(label, "must be a named object"))
  value
}
.nirs4all_role_matrix <- function(value, ids, label) {
  .nirs4all_role_require(is.matrix(value) && is.numeric(value) &&
    nrow(value) == length(ids) && ncol(value) > 0L && !anyNA(value) &&
    all(is.finite(value)), paste(label, "must be a finite numeric matrix aligned to IDs"))
  storage.mode(value) <- "double"
  value
}
.nirs4all_role_equal <- function(a, b) {
  # Structural comparison only. Native DAG-ML remains the fingerprint authority.
  if (is.list(a) && is.list(b)) {
    if (length(a) != length(b) || !setequal(names(a), names(b))) return(FALSE)
    if (!is.null(names(a))) b <- b[names(a)]
    return(all(vapply(seq_along(a), function(i)
      .nirs4all_role_equal(a[[i]], b[[i]]), logical(1))))
  }
  if (is.numeric(a) && is.numeric(b)) return(identical(as.double(a), as.double(b)))
  identical(a, b)
}
.nirs4all_role_namespace <- function(key)
  sub(":(validation|outer|refit|predict|test)$", "", key)
.nirs4all_role_keys <- function(object)
  names(object)[order(.nirs4all_role_namespace(names(object)), names(object), method = "radix")]
.nirs4all_role_steps <- function(node, operator) {
  .nirs4all_role_require(is.list(operator) && is.character(operator$type) &&
    length(operator$type) == 1L, "A current compiled Methods operator is required")
  if (identical(operator$type, "N4mRolePipeline")) {
    steps <- operator$steps
  } else {
    .nirs4all_role_require(startsWith(operator$type, "n4m:"),
      "Operator must be n4m:<method-id> or N4mRolePipeline")
    steps <- list(list(class = operator$type, params = .nirs4all_role_empty()))
  }
  .nirs4all_role_require(is.list(steps) && length(steps) > 0L && length(steps) <= 128L,
    "Methods recipe must contain 1 to 128 steps")
  for (i in seq_along(steps)) {
    step <- steps[[i]]
    .nirs4all_role_require(is.list(step) && !is.null(names(step)) &&
      !anyDuplicated(names(step)) && all(names(step) %in% c("class", "methodId", "params")) &&
      xor(!is.null(step$class), !is.null(step$methodId)), "Invalid native Methods recipe step")
    token <- if (is.null(step$class)) step$methodId else step$class
    .nirs4all_role_ids(token, "Methods step")
    .nirs4all_role_require(length(token) == 1L &&
      (is.null(step$class) || startsWith(token, "n4m:")), "Invalid native Methods method ID")
    steps[[i]]$params <- .nirs4all_role_map(if (is.null(step$params))
      .nirs4all_role_empty() else step$params, "Methods parameters")
  }
  # Exact lookup: `$` would partially match `params_fingerprint` when the plan omits empty params.
  params <- .nirs4all_role_map(if (is.null(node[["params"]]))
    .nirs4all_role_empty() else node[["params"]], "Planned parameters")
  last <- length(steps)
  for (key in names(params)) steps[[last]]$params[key] <- params[key]
  steps
}
.nirs4all_role_native_steps <- function(steps) lapply(steps, function(step) {
  params <- step$params
  params[["fit_inputs_v1"]] <- NULL
  list(method_id = if (is.null(step$class)) step$methodId else
    substring(step$class, 5L), params = params)
})

# The process host extracts the feature layout and the source tables. Core
# resolves keyed operands against the DAG-selected training view.
.nirs4all_role_fit_inputs <- function(steps, train, valid_ids, config, influence) {
  # A single adapter can serve several nodes. Extract only source tables
  # requested by the current operator, using Core's live input declarations.
  declared <- lapply(steps, function(step) {
    id <- if (is.null(step$class)) step$methodId else substring(step$class, 5L)
    uses <- .nirs4all_method_manifest(id)$inputs
    names(Filter(function(use) use != "none", uses))
  })
  keys <- unlist(declared, use.names = FALSE)
  keys[keys == "target_domain"] <- "X_target"
  inputs <- config$fit_inputs[intersect(names(config$fit_inputs), keys)]
  if (identical(influence$mechanism, "sample_weights")) {
    .nirs4all_role_require(is.null(inputs$sample_weight) &&
      length(influence$fit_sample_ids) == length(train$sample_ids),
      "Scheduled weights require a single weight source and must cover the fit rows")
    inputs$sample_weight <- list(sample_ids = influence$fit_sample_ids, values = influence$row_weights)
  }
  reference <- inputs$X_target
  inputs$X_target <- NULL
  for (key in names(inputs)) {
    table <- inputs[[key]]
    table$sample_ids <- as.list(.nirs4all_role_ids(table$sample_ids, key))
    values <- unlist(table$values, use.names = FALSE)
    if (key == "groups" && is.character(values))
      values <- match(values, sort(unique(values), method = "radix")) - 1L
    table$values <- as.list(values)
    inputs[[key]] <- table
  }
  if (!is.null(reference)) {
    source <- config$sources[[reference$source]]
    features <- unlist(lapply(train$blocks, `[[`, "source_feature_names"), use.names = FALSE)
    columns <- match(features, source$feature_names)
    .nirs4all_role_require(!anyNA(columns) && length(columns) == ncol(train$X) &&
      !anyDuplicated(columns), "Methods X_target must align with the fit columns")
    inputs$target_domain <- list(sample_ids = as.list(source$sample_ids),
      values = unname(source$X[, columns, drop = FALSE]))
    if (!is.null(reference$sample_ids)) {
      inputs$reference_ids <- as.list(.nirs4all_role_ids(reference$sample_ids, "Reference IDs"))
      inputs$excluded_ids <- as.list(valid_ids)
    }
  }
  metadata <- .nirs4all_role_empty()
  if (length(train$blocks) > 1L)
    metadata$blocks <- lapply(train$blocks, function(block) ncol(block$X))
  for (key in c("wavelengths", "feature_groups")) {
    values <- lapply(train$blocks, `[[`, key)
    if (all(lengths(values) > 0L))
      metadata[[if (key == "wavelengths") "axis" else key]] <- as.list(unlist(values, use.names = FALSE))
  }
  inputs$columns <- metadata
  for (i in seq_along(steps)) {
    carrier <- steps[[i]]$params[["fit_inputs_v1"]]
    if (is.null(carrier)) next
    .nirs4all_role_map(carrier, "Methods fit_inputs_v1")
    for (name in names(carrier)) {
      .nirs4all_role_require(name %in% intersect(declared[[i]], c("blocks", "feature_groups")) &&
        is.null(inputs[[name]]) && length(carrier[[name]]) > 0L,
        paste("Invalid or repeated Methods fit_inputs_v1 input", name))
      inputs[[name]] <- as.list(carrier[[name]])
    }
  }
  inputs
}

.nirs4all_role_recipe <- function(steps) {
  list(pipeline = lapply(steps, function(step) {
    params <- step$params
    if (!length(params)) params <- .nirs4all_role_empty()
    list(class = paste0("n4m:", step$method_id), params = params)
  }))
}

.nirs4all_role_dispose <- function(model) {
  # Direct comparison models hold external pointers. Core models are plain values.
  if (!is.null(model) && is.environment(model$state)) {
    model$state$pointer <- NULL
    model$state$n4me <- NULL
    invisible(gc())
  }
  invisible(NULL)
}

#' Prepare a native Methods multimodal DAG process adapter
#'
#' Prepares a persistent JSONL controller for an existing native DAG-ML plan.
#' Sources are named numeric projections, not raw N-D encoders. DAG-ML must
#' validate and sign training/replay contracts and compare signed manifests
#' with independently trusted installed manifests before invoking this adapter.
#' This function does not build folds, search spaces, plans or prediction caches.
#' @param sources Named list of lists with finite numeric `X`, explicit unique
#'   `sample_ids`, and optional ordered `feature_names` (otherwise column names
#'   or zero-based positional names). Optional `wavelengths` and
#'   `feature_groups` are ordered by column. Numeric feature headers can
#'   supply wavelengths when the source has no separate wavelength vector.
#' @param operators Named map of node IDs to their current compiled native
#'   operators, using `n4m:<method-id>` or `N4mRolePipeline` recipes.
#' @param controller_manifest Native DAG-ML model controller manifest.
#' @param trusted_manifest Independently trusted current installed manifest;
#'   must equal `controller_manifest`. Use controller:methods.r.regression
#'   version 1.0.0. An optional :name suffix binds a separate regression
#'   worker to model:r:name. Trust cannot be inferred from a package or its hashes.
#' @param targets Optional list with finite numeric `values` and unique
#'   `sample_ids`; values is a vector or samples-by-targets matrix.
#' @param target_names Unique ordered response names, default `"y"`.
#' @param allow_fit Explicitly allow FIT_CV/REFIT. Defaults to FALSE for replay.
#' @param classification Optional classification declaration: a list with
#'   `class_labels`, the ordered class vocabulary (class id `i` names
#'   `class_labels[i + 1]`), and `prediction_ports`, the auxiliary prediction
#'   ports of the DSL model step (`"probabilities"`, `"decision_scores"`). The
#'   terminal Methods step must then be a classifier, targets are one column of
#'   those integral class ids, the scored `oof` port carries the predicted class
#'   ids and each auxiliary port one Methods column per class id. Class ids are
#'   never re-encoded. Without it the controller accepts regressors only.
#' @param workdir New or empty local directory for config and launcher.
#' @param fit_inputs Optional named fit operands. `groups`, `fold_ids`,
#'   `sample_weight` and `external_parameter` each take a table with
#'   `sample_ids` and `values`. `X_target` takes a list with `source`
#'   naming a paired reference source, or explicit `sample_ids` identifying
#'   an independent reference partition from that source.
#' @return List with `adapter` executable path, `manifest`, `workdir`, and
#'   `audit_path` for lifecycle metadata. Run via native DAG-ML process wrappers.
#' @export
nirs4all_dag_role_adapter <- function(sources, operators, controller_manifest,
    trusted_manifest, targets = NULL, target_names = "y", allow_fit = FALSE,
    workdir = tempfile("nirs4all-role-adapter-"), classification = NULL,
    fit_inputs = list()) {
  .nirs4all_role_require(.Platform$OS.type != "windows",
    "The native Methods DAG process adapter currently requires a POSIX shell")
  .nirs4all_role_require(is.logical(allow_fit) && length(allow_fit) == 1L && !is.na(allow_fit),
    "allow_fit must be TRUE or FALSE")
  target_names <- .nirs4all_role_ids(target_names, "Target names")
  sources <- .nirs4all_numbers(.nirs4all_role_map(sources, "Sources", TRUE), "sources")
  targets <- .nirs4all_numbers(targets, "targets")
  fit_inputs <- .nirs4all_numbers(fit_inputs, "fit_inputs")
  leased <- any(vapply(sources, function(source) "x_lease" %in% names(source), logical(1)))
  .nirs4all_role_require(!leased || (length(sources) == 1L && !allow_fit &&
    is.null(targets) && is.null(classification) && !length(fit_inputs)),
    "x_lease requires one dense regression source for replay without fit inputs")
  for (source_id in names(sources)) {
    source <- sources[[source_id]]
    source <- .nirs4all_role_map(source, "Numeric source", TRUE)
    ids <- .nirs4all_role_ids(source$sample_ids, "Source sample IDs")
    if (leased) {
      .nirs4all_role_require(all(names(source) %in% c("x_lease", "sample_ids",
        "feature_names", "wavelengths")), "x_lease prohibits X, masks and feature groups")
      axis <- .nirs4all_mixed_vector(source[["wavelengths"]], is.numeric, "Source wavelengths")
      features <- sprintf("wavelength:%.17g", axis)
      .nirs4all_role_require(is.null(source[["feature_names"]]) ||
        identical(.nirs4all_role_ids(source[["feature_names"]], "Source feature names"), features),
        "Lease feature names must match the ordered wavelengths")
      transport <- .nirs4all_mixed_lease(source[["x_lease"]], source_id, ids, axis)
      sources[[source_id]] <- list(x_lease = as.character(source[["x_lease"]]),
        sample_ids = ids, feature_names = features, wavelengths = axis, transport = transport)
      next
    }
    .nirs4all_role_require(
      all(names(source) %in% c("X", "sample_ids", "feature_names", "wavelengths",
        "feature_groups")), "Invalid named numeric source")
    X <- .nirs4all_role_matrix(source$X, ids, "Source X")
    if (!is.null(rownames(X))) .nirs4all_role_require(identical(rownames(X), ids),
      "Source row names disagree with sample IDs")
    features <- source[["feature_names"]]
    if (is.null(features)) features <- colnames(X)
    wavelengths <- source[["wavelengths"]]
    if (is.null(wavelengths) && !is.null(features)) {
      numeric_headers <- suppressWarnings(as.double(unlist(features, use.names = FALSE)))
      if (all(is.finite(numeric_headers))) wavelengths <- numeric_headers
    }
    if (is.null(features)) features <- as.character(seq_len(ncol(X)) - 1L)
    features <- .nirs4all_role_ids(features, "Source feature names")
    .nirs4all_role_require(length(features) == ncol(X) &&
      (is.null(colnames(X)) || identical(colnames(X), features)),
      "Source feature names disagree with its ordered columns")
    for (value in list(wavelengths, source[["feature_groups"]]))
      .nirs4all_role_require(is.null(value) ||
        (is.numeric(value) && is.null(dim(value)) && length(value) == ncol(X)),
        "Source wavelengths and feature_groups must have one numeric value per column")
    sources[[source_id]] <- list(X = X, sample_ids = ids,
      feature_names = features, wavelengths = wavelengths, feature_groups = source[["feature_groups"]])
  }
  fit_inputs <- .nirs4all_role_map(fit_inputs, "Methods fit inputs")
  .nirs4all_role_require(all(names(fit_inputs) %in% c("groups", "fold_ids",
    "sample_weight", "external_parameter", "X_target")), "Unknown Methods fit input")
  if (!is.null(fit_inputs[["X_target"]])) {
    reference <- .nirs4all_role_map(fit_inputs[["X_target"]], "Methods X_target", TRUE)
    name <- .nirs4all_role_ids(reference[["source"]], "Methods X_target source")
    .nirs4all_role_require(length(name) == 1L && name %in% names(sources) &&
      all(names(reference) %in% c("source", "sample_ids")), "Invalid Methods X_target reference")
    fit_inputs[["X_target"]][["source"]] <- name
  }
  if (!is.null(targets)) {
    targets <- .nirs4all_role_map(targets, "Target table", TRUE)
    .nirs4all_role_require(
      all(names(targets) %in% c("values", "sample_ids")), "Invalid target table")
    ids <- .nirs4all_role_ids(targets$sample_ids, "Target sample IDs")
    values <- targets$values
    if (is.numeric(values) && is.null(dim(values))) values <- matrix(values, ncol = 1L)
    values <- .nirs4all_role_matrix(values, ids, "Targets")
    .nirs4all_role_require(ncol(values) == length(target_names) &&
      (is.null(rownames(values)) || identical(rownames(values), ids)) &&
      (is.null(colnames(values)) || identical(colnames(values), target_names)),
      "Target width or ordered names disagree with target IDs/names")
    targets <- list(values = values, sample_ids = ids)
  }
  if (!is.null(classification)) {
    .nirs4all_role_require(is.list(classification) &&
      setequal(names(classification), c("class_labels", "prediction_ports")) &&
      length(classification) == 2L, "A classification declares class_labels and prediction_ports")
    labels <- .nirs4all_role_ids(classification$class_labels, "Class labels")
    ports <- unlist(classification$prediction_ports, use.names = FALSE)
    if (is.null(ports)) ports <- character()
    .nirs4all_role_require(length(labels) >= 2L && length(target_names) == 1L,
      "Classification requires one categorical target and at least two ordered class labels")
    .nirs4all_role_require(is.character(ports) && !anyNA(ports) && !anyDuplicated(ports) &&
      all(ports %in% c("probabilities", "decision_scores")),
      "Classification auxiliary prediction ports are probabilities and decision_scores")
    if (!is.null(targets)) .nirs4all_role_require(all(targets$values == floor(targets$values) &
      targets$values >= 0 & targets$values < length(labels)),
      "Classification targets must be class ids of the declared vocabulary")
    classification <- list(class_labels = labels, prediction_ports = ports)
  }
  .nirs4all_role_require(!allow_fit || !is.null(targets), "FIT_CV/REFIT requires explicit targets")
  .nirs4all_role_require(allow_fit || is.null(targets), "A replay adapter must not receive target values")
  operators <- .nirs4all_role_map(operators, "Current operators", TRUE)
  for (operator in operators) {
    steps <- .nirs4all_role_native_steps(.nirs4all_role_steps(list(), operator))
    for (step in steps) .nirs4all_method_manifest(step$method_id)
  }
  .nirs4all_role_require(is.list(controller_manifest) && is.list(trusted_manifest) &&
    .nirs4all_role_equal(controller_manifest, trusted_manifest),
    "The signed controller manifest differs from the independently trusted current manifest")
  controller_id <- controller_manifest[["controller_id"]]
  if (!identical(controller_id, .nirs4all_role_id)) {
    prefix <- paste0(.nirs4all_role_id, ":")
    .nirs4all_role_require(is.character(controller_id) && length(controller_id) == 1L &&
      !is.na(controller_id) && startsWith(controller_id, prefix),
      "The current Methods R model manifest identity is invalid")
    name <- substring(controller_id, nchar(prefix) + 1L)
    .nirs4all_role_require(grepl("^[a-z][a-z0-9_]*\\z", name, perl = TRUE) &&
      identical(names(operators), paste0("model:r:", name)) && is.null(classification),
      "A named R regression controller requires one matching model:r:<name> node")
  }
  .nirs4all_role_require(identical(controller_manifest$controller_version, .nirs4all_role_version) &&
    identical(controller_manifest$operator_kind, "model") &&
    "consumes_oof_predictions" %in% unlist(controller_manifest$capabilities),
    "The current Methods R model manifest identity or OOF capability is invalid")
  .nirs4all_role_require(is.character(workdir) && length(workdir) == 1L &&
    !is.na(workdir) && nzchar(workdir), "workdir must be a nonempty directory path")
  .nirs4all_role_require(!dir.exists(workdir) ||
    !length(list.files(workdir, all.files = TRUE, no.. = TRUE)), "workdir must be empty")
  if (!dir.exists(workdir)) dir.create(workdir, recursive = TRUE,
                                      mode = if (leased) "0700" else "0777")
  workdir <- normalizePath(workdir, mustWork = TRUE)
  if (leased)
    .nirs4all_role_require(Sys.chmod(workdir, "0700"), "Cannot secure the lease workdir")
  config <- list(sources = sources, targets = targets, target_names = target_names,
    operators = operators, manifest = controller_manifest, trusted_manifest = trusted_manifest,
    allow_fit = allow_fit, audit_path = file.path(workdir, "lifecycle.jsonl"),
    classification = classification, fit_inputs = fit_inputs)
  config_path <- file.path(workdir, "config.rds")
  saveRDS(config, config_path)
  if (leased)
    .nirs4all_role_require(Sys.chmod(config_path, "0600"), "Cannot secure the lease config")
  source <- system.file("adapters", "nirs4all_role_adapter.R", package = "nirs4all", mustWork = TRUE)
  adapter <- file.path(workdir, "run-r-role-adapter")
  .nirs4all_write_adapter(adapter, source, c(NIRS4ALL_DAG_ROLE_CONFIG = config_path))
  list(adapter = adapter, manifest = controller_manifest, workdir = workdir,
    audit_path = config$audit_path)
}

.nirs4all_role_controller <- function(config) {
  .nirs4all_role_require(.nirs4all_role_equal(config$manifest, config$trusted_manifest),
    "Methods R current trust mismatch")
  controller_id <- config$manifest[["controller_id"]]
  models <- new.env(parent = emptyenv())
  released <- new.env(parent = emptyenv())
  artifacts <- new.env(parent = emptyenv())
  next_handle <- 0L
  closed <- FALSE
  classification <- config$classification
  leased <- length(config$sources) == 1L && !is.null(config$sources[[1L]][["x_lease"]])
  audit <- function(operation, node = NULL, ids = NULL, extra = list()) {
    json <- jsonlite::toJSON(c(list(operation = operation, node_id = node,
      sample_ids = as.list(ids)), extra), auto_unbox = TRUE, null = "null")
    cat(json, "\n", file = config$audit_path, append = TRUE, sep = "")
  }
  dispose <- function(model, node = NULL) {
    .nirs4all_role_dispose(model)
    audit("dispose", node)
  }
  close <- function() {
    for (key in ls(models)) {
      entry <- get(key, envir = models, inherits = FALSE)
      dispose(entry$model, entry$node_id)
      rm(list = key, envir = models)
      assign(key, TRUE, envir = released)
      audit("release", entry$node_id)
    }
    rm(list = ls(artifacts), envir = artifacts)
    closed <<- TRUE
    invisible(NULL)
  }
  join <- function(blocks) {
    .nirs4all_role_require(length(blocks) > 0L, "No current feature blocks were supplied")
    ids <- blocks[[1L]]$sample_ids
    X <- do.call(cbind, lapply(blocks, function(block) {
      .nirs4all_role_require(setequal(block$sample_ids, ids), "Feature block sample coverage mismatch")
      block$X[match(ids, block$sample_ids), , drop = FALSE]
    }))
    features <- .nirs4all_role_ids(unlist(lapply(blocks, `[[`, "feature_names"),
      use.names = FALSE), "Current ordered feature names")
    colnames(X) <- features
    list(sample_ids = ids, X = X, feature_names = features, blocks = blocks)
  }
  features <- function(task, partition) {
    views <- .nirs4all_role_map(task$data_views, "Native data views")
    blocks <- lapply(.nirs4all_role_keys(views), function(key) {
      view <- views[[key]]
      if (!identical(view$partition, partition)) return(NULL)
      # Native NonFit views retain excluded rows for validation/prediction
      # coverage. Their explicit sample IDs are authoritative. Fitting still
      # refuses excluded rows; no host may turn a NonFit view into a fit.
      nonfit <- partition %in% c("fold_validation", "predict")
      .nirs4all_role_require(identical(view$include_augmented, FALSE) &&
        is.logical(view$include_excluded) && length(view$include_excluded) == 1L &&
        !is.na(view$include_excluded) && (nonfit || identical(view$include_excluded, FALSE)),
        "Augmented or excluded fitting views require a specialized controller")
      source_ids <- .nirs4all_role_ids(view$source_ids, "Native view source IDs")
      .nirs4all_role_require(length(source_ids) == 1L && source_ids %in% names(config$sources),
        "Native view must identify one explicitly named current source")
      source <- config$sources[[source_ids]]
      # A PREDICT view that lists no rows (dag-ml-cli session replay) selects every row of the
      # named current source, in source order, as the Octave and Python controllers do.
      ids <- if (identical(partition, "predict") && !length(view[["sample_ids"]])) source$sample_ids else
        .nirs4all_role_ids(view[["sample_ids"]], "Native view sample IDs")
      rows <- match(ids, source$sample_ids)
      .nirs4all_role_require(!anyNA(rows), "Native view requested unknown source sample IDs")
      columns <- seq_len(ncol(source$X))
      if (!is.null(view$columns)) {
        names <- .nirs4all_role_ids(view$columns, "Native view columns")
        columns <- match(names, source$feature_names)
        .nirs4all_role_require(!anyNA(columns), "Native view requested unknown source columns")
      }
      list(sample_ids = ids, X = source$X[rows, columns, drop = FALSE],
        source_feature_names = source$feature_names[columns],
        wavelengths = source[["wavelengths"]][columns],
        feature_groups = source[["feature_groups"]][columns],
        feature_names = paste0(.nirs4all_role_namespace(key), "/", source$feature_names[columns]))
    })
    join(Filter(Negate(is.null), blocks))
  }
  leased_features <- function(task) {
    views <- .nirs4all_role_map(task$data_views, "Lease prediction view", TRUE)
    .nirs4all_role_require(length(views) == 1L && !length(task$prediction_inputs),
      "Lease replay requires one direct prediction view without joins")
    view <- .nirs4all_role_map(views[[1L]], "Lease prediction view", TRUE)
    allowed <- c("partition", "sample_ids", "source_ids", "columns", "include_augmented",
                 "include_excluded", "fold_id", "branch_view", "extra")
    .nirs4all_role_require(all(names(view) %in% allowed) &&
      identical(view$partition, "predict") && identical(view$include_augmented, FALSE) &&
      is.logical(view$include_excluded) && length(view$include_excluded) == 1L &&
      !is.na(view$include_excluded) &&
      is.null(view[["columns"]]) && is.null(view[["fold_id"]]) &&
      is.null(view[["branch_view"]]),
      "Lease replay prohibits slicing, augmentation, masks or branch views")
    source_id <- .nirs4all_mixed_vector(view[["source_ids"]], is.character, "Lease view source IDs")
    .nirs4all_role_require(identical(source_id, names(config$sources)),
      "Lease prediction source ID disagrees with the source")
    extra <- view[["extra"]]
    if (!is.null(extra)) {
      extra <- .nirs4all_role_map(extra, "Lease view metadata")
      .nirs4all_role_require(all(names(extra) %in% c("feature_set_id", "source_index")),
        "Lease replay prohibits masks and extra view controls")
      if ("feature_set_id" %in% names(extra))
        .nirs4all_role_require(length(.nirs4all_role_ids(extra[["feature_set_id"]],
          "Lease feature set ID")) == 1L, "Lease view requires one feature set ID")
      if ("source_index" %in% names(extra)) {
        indices <- .nirs4all_role_map(extra[["source_index"]], "Lease source index")
        .nirs4all_role_require(identical(names(indices), source_id),
          "Lease prediction source index disagrees with the source")
        index <- indices[[1L]]
        .nirs4all_role_require(is.numeric(index) && length(index) == 1L &&
          is.finite(index) && index >= 0 && index == floor(index), "Invalid lease source index")
      }
    }
    source <- config$sources[[1L]]
    .nirs4all_role_require(!is.null(view[["sample_ids"]]),
      "Lease prediction requires explicit sample IDs")
    ids <- .nirs4all_mixed_vector(view[["sample_ids"]], is.character, "Lease view sample IDs")
    prediction_order <- match(ids, source$sample_ids)
    .nirs4all_role_require(length(ids) == length(source$sample_ids) &&
      !anyDuplicated(ids) && !anyNA(prediction_order),
      "Lease prediction requires a complete unique permutation of the source sample IDs")
    list(sample_ids = source$sample_ids, x_lease = source$x_lease, transport = source$transport,
         prediction_order = prediction_order,
         feature_names = paste0(.nirs4all_role_namespace(names(views)), "/", source$feature_names))
  }
  predictions <- function(task, stream) {
    inputs <- .nirs4all_role_map(task$prediction_inputs, "Native prediction inputs")
    keys <- .nirs4all_role_keys(inputs)
    keys <- keys[if (stream == "train") !grepl(":(outer|refit|predict|test)$", keys) else
      endsWith(keys, paste0(":", stream))]
    partitions <- unique(vapply(inputs[keys], `[[`, "", "partition"))
    allowed <- switch(stream, train = "validation", outer = "validation", test = "test",
      refit = c("test", "final"), predict = "final")
    .nirs4all_role_require(length(partitions) == 1L && partitions %in% allowed,
      if (stream == "train") "Meta training must consume native validation OOF" else
        "Unexpected or inconsistent meta prediction partition")
    block <- join(lapply(keys, function(key) {
      input <- inputs[[key]]
      ids <- .nirs4all_role_ids(input$sample_ids, "OOF sample IDs")
      .nirs4all_role_require(identical(input$prediction_level, "sample"),
        "This controller requires sample-level prediction inputs")
      .nirs4all_role_require(is.null(input$feature_validity_masks) && is.null(input$source_presence),
        "Masked prediction features require a specialized controller")
      if (stream == "train" && identical(task$phase, "FIT_CV"))
        .nirs4all_role_require(!(task$fold_id %in% unlist(input$fold_ids)),
          "Outer-fold predictions cannot fit their meta-model")
      width <- input$prediction_width
      .nirs4all_role_require(is.numeric(width) && length(width) == 1L &&
        is.finite(width) && width >= 1 && width == floor(width) &&
        is.list(input$values) && length(input$values) == length(ids) &&
        all(vapply(input$values, function(row) is.list(row) && length(row) == width &&
          all(vapply(row, function(x) is.numeric(x) && length(x) == 1L && is.finite(x), logical(1))),
          logical(1))), "Native prediction feature width or values are inconsistent")
      X <- matrix(unlist(input$values, use.names = FALSE), nrow = length(ids), byrow = TRUE)
      list(sample_ids = ids, X = X,
        feature_names = paste0(.nirs4all_role_namespace(key), "/", seq_len(width) - 1L))
    }))
    block$partition <- partitions[[1L]]
    block
  }
  targets <- function(ids) {
    .nirs4all_role_require(!is.null(config$targets), "Inference must not access target values")
    rows <- match(ids, config$targets$sample_ids)
    .nirs4all_role_require(!anyNA(rows), "Unknown target sample IDs")
    config$targets$values[rows, , drop = FALSE]
  }
  rows_json <- function(X) lapply(seq_len(nrow(X)), function(i) as.list(unname(X[i, ])))
  # The terminal Methods role matches the declared task. A classifier's fitted or imported
  # classes must be exactly the vocabulary ids 0..k-1: never padded or reordered.
  learner <- function(info) {
    if (is.null(classification)) {
      .nirs4all_role_require(is.null(info$classes),
        "Methods R controller accepts regressors unless a classification is declared")
      return(list())
    }
    .nirs4all_role_require(!is.null(info$classes),
      "A declared classification requires a terminal Methods classifier")
    classes <- as.double(unlist(info$classes))
    .nirs4all_role_require(identical(classes, as.double(seq_along(classification$class_labels) - 1L)),
      sprintf("The Methods classifier knows class ids [%s], not the declared vocabulary ids 0..%d",
        paste(classes, collapse = ", "), length(classification$class_labels) - 1L))
    list(class_ids = as.list(classes))
  }
  class_blocks <- function(block, prediction, base) {
    k <- length(classification$class_labels)
    ids <- unlist(prediction$values, use.names = FALSE)
    .nirs4all_role_require(length(ids) == length(block$sample_ids) && !anyNA(ids) &&
      all(ids == floor(ids) & ids >= 0 & ids < k),
      "Native class predictions must be class ids of the declared vocabulary")
    blocks <- list(c(base, list(producer_port = "oof", values = prediction$values,
      target_names = as.list(config$target_names))))
    names <- as.list(paste0(config$target_names, ":", classification$class_labels))
    for (port in classification$prediction_ports) {
      values <- prediction[[port]]
      .nirs4all_role_require(length(values) == length(ids) && all(lengths(values) == k) &&
        all(is.finite(unlist(values))),
        sprintf("Native %s must be one finite row of %d class columns per sample", port, k))
      blocks[[length(blocks) + 1L]] <- c(base, list(producer_port = port,
        values = values, target_names = names))
    }
    blocks
  }
  score_block <- function(task, block, model, partition, fit_ids = NULL) {
    node <- task$node_plan
    base <- list(producer_node = node$node_id, partition = partition,
      fold_id = task$fold_id, sample_ids = as.list(block$sample_ids))
    ports <- classification$prediction_ports
    if (!is.null(block[["x_lease"]])) {
      prediction <- nirs4all_role_operation(list(fitted = model, x_lease = block$x_lease,
        sample_ids = as.list(block$sample_ids), feature_names = as.list(block$feature_names)), "apply")
      receipt <- prediction[["transport"]]
      .nirs4all_role_require(is.list(receipt) &&
        identical(receipt[["profile"]], block$transport$profile) &&
        .nirs4all_role_equal(receipt[["payload_bytes"]], block$transport$payload_bytes) &&
        .nirs4all_role_equal(receipt[["copied_bytes"]], 0) &&
        identical(receipt[["tensor_fingerprint"]], block$transport$tensor_fingerprint),
        "Methods apply did not return the expected sealed_memfd_v1 transport receipt")
      values <- prediction[["values"]]
      .nirs4all_role_require(is.list(values) && is.null(names(values)) &&
        length(values) == length(block$sample_ids) &&
        all(vapply(values, function(row) is.list(row) && is.null(names(row)) &&
          length(row) == length(config$target_names) &&
          all(vapply(row, function(value)
            is.numeric(value) && length(value) == 1L && is.finite(value), logical(1))),
          logical(1))), "Methods lease predictions must be finite rows of the target width")
      if (!is.null(block$prediction_order)) {
        base$sample_ids <- base$sample_ids[block$prediction_order]
        values <- values[block$prediction_order]
      }
      transport <- receipt[c("profile", "payload_bytes", "copied_bytes", "tensor_fingerprint")]
      return(list(blocks = list(c(base, list(values = values,
        target_names = as.list(config$target_names)))), transport = transport))
    }
    prediction <- nirs4all_role_operation(list(fitted = model, x = unname(block$X),
      feature_names = as.list(block$feature_names), probabilities = "probabilities" %in% ports,
      decision_scores = "decision_scores" %in% ports), "apply")
    if (!is.null(fit_ids)) {
      classes <- learner(prediction)
      audit("fit", node$node_id, fit_ids, classes)
    }
    if (is.null(classification)) {
      values <- do.call(rbind, lapply(prediction$values, unlist))
      if (is.numeric(values) && is.null(dim(values))) values <- matrix(values, ncol = 1L)
      values <- .nirs4all_role_matrix(values, block$sample_ids, "Methods predictions")
      .nirs4all_role_require(ncol(values) == length(config$target_names), "Prediction target width mismatch")
      blocks <- list(c(base, list(values = rows_json(values),
        target_names = as.list(config$target_names))))
    } else {
      blocks <- class_blocks(block, prediction, base)
    }
    list(blocks = blocks, transport = NULL)
  }
  truth_block <- function(ids) list(level = "sample",
    unit_ids = lapply(ids, function(id) list(level = "sample", id = id)),
    values = rows_json(targets(ids)), target_names = as.list(config$target_names))
  result <- function(task, block, model, refs = list(), handles = .nirs4all_role_empty(),
      fit_ids = NULL, external = NULL) {
    node <- task$node_plan
    cv <- identical(task$phase, "FIT_CV")
    partition <- if (cv) "validation" else if (identical(block$partition, "test")) "test" else "final"
    scored <- score_block(task, block, model, partition, fit_ids)
    out <- list(node_id = node$node_id, outputs = .nirs4all_role_empty(),
      artifacts = refs, artifact_handles = handles,
      predictions = scored$blocks,
      lineage = list(record_id = paste("lineage:methods-r", task$run_id, node$node_id, task$phase,
          if (is.null(task$variant_id)) "base" else task$variant_id,
          if (is.null(task$fold_id)) "full" else task$fold_id, sep = ":"),
        run_id = task$run_id, node_id = node$node_id, phase = task$phase,
        controller_id = controller_id, controller_version = .nirs4all_role_version,
        variant_id = task$variant_id, fold_id = task$fold_id,
        branch_path = if (is.null(task$branch_path)) list() else task$branch_path,
        input_lineage = list(), artifact_refs = refs, params_fingerprint = node$params_fingerprint,
        data_model_shape_fingerprint = NULL, aggregation_policy_fingerprint = NULL,
        seed = "__DAGML_U64_SEED__", unsafe_flags = list(), metrics = .nirs4all_role_empty(),
        loss_attestations = list(), early_stopping_records = list()))
    if (cv || (identical(task$phase, "REFIT") && is.null(classification)))
      out$regression_targets <- list(truth_block(block$sample_ids))
    if (!is.null(external)) {
      out$predictions <- c(out$predictions, score_block(task, external, model, "test")$blocks)
      out$regression_targets <- c(out$regression_targets, list(truth_block(external$sample_ids)))
    }
    audit(task$phase, node$node_id, block$sample_ids,
      if (is.null(scored$transport)) list() else list(transport = scored$transport))
    out
  }
  hash <- function(bytes) digest::digest(bytes, algo = "sha256", serialize = FALSE)
  wrapper_schema <- if (is.null(classification)) "dagml.methods.regression.v1" else
    "dagml.methods.classification.v1"
  check_artifact <- function(artifact, payload) {
    fingerprint <- hash(payload)
    .nirs4all_role_require(is.list(artifact) &&
      identical(artifact$controller_id, controller_id) &&
      identical(artifact$backend, "raw") && identical(artifact$kind, "methods_role_pipeline") &&
      identical(artifact$plugin, .nirs4all_role_plugin) &&
      identical(artifact$plugin_version, .nirs4all_role_version) &&
      identical(artifact$content_fingerprint, fingerprint) &&
      identical(artifact$uri, paste0("artifacts/", fingerprint, ".json")) &&
      is.numeric(artifact$size_bytes) && length(artifact$size_bytes) == 1L &&
      artifact$size_bytes == length(payload), "Methods RAW artifact identity, hash, size or URI mismatch")
    .nirs4all_role_ids(artifact$id, "Artifact ID")
  }
  keep <- function(entry) {
    .nirs4all_role_require(next_handle < .Machine$integer.max, "Methods R handle space exhausted")
    next_handle <<- next_handle + 1L
    assign(as.character(next_handle), entry, envir = models)
    list(handle = next_handle, kind = "model", owner_controller = controller_id)
  }
  portable <- function(task) {
    .nirs4all_role_require(identical(task$schema_version, 1L), "Unsupported portable bridge schema")
    if (identical(task$operation, "export_artifact_payload")) {
      .nirs4all_role_require(exists(task$artifact_id, envir = artifacts, inherits = FALSE), "Unknown Methods artifact")
      audit("export")
      return(list(operation = "exported_artifact_payload", schema_version = 1L,
        payload = as.list(as.integer(get(task$artifact_id, envir = artifacts, inherits = FALSE)))))
    }
    if (identical(task$operation, "release_hydrated_artifact_payload")) {
      handle <- task$handle
      key <- as.character(handle$handle)
      .nirs4all_role_require(identical(handle$owner_controller, controller_id) &&
        identical(handle$kind, "model") && (exists(key, envir = models, inherits = FALSE) ||
          (closed && exists(key, envir = released, inherits = FALSE))),
        "Unknown or foreign hydrated Methods handle")
      if (exists(key, envir = models, inherits = FALSE)) {
        entry <- get(key, envir = models, inherits = FALSE)
        rm(list = key, envir = models)
        dispose(entry$model, entry$node_id)
        assign(key, TRUE, envir = released)
        audit("release", entry$node_id)
      }
      return(list(operation = "released_hydrated_artifact_payload", schema_version = 1L))
    }
    .nirs4all_role_require(identical(task$operation, "hydrate_artifact_payload"), "Unsupported portable operation")
    request <- task$request
    .nirs4all_role_require(identical(request$controller_id, controller_id) &&
      request$node_id %in% names(config$operators), "Portable Methods controller or node mismatch")
    bytes <- task$payload
    .nirs4all_role_require(is.list(bytes) && length(bytes) > 0L &&
      all(vapply(bytes, function(x) is.numeric(x) && length(x) == 1L &&
        is.finite(x) && x == floor(x) && x >= 0 && x <= 255, logical(1))), "Payload must be a nonempty byte array")
    payload <- as.raw(unlist(bytes, use.names = FALSE))
    check_artifact(request$artifact, payload)
    saved <- jsonlite::fromJSON(rawToChar(payload), simplifyVector = FALSE)
    fields <- c("schema", "node_id", "params_fingerprint", "target_names", "steps", "feature_names", "states")
    if (!is.null(classification)) fields <- c(fields, "class_labels")
    .nirs4all_role_require(is.list(saved) && !anyDuplicated(names(saved)) &&
      setequal(names(saved), fields) && identical(saved$schema, wrapper_schema) &&
      identical(saved$node_id, request$node_id) && identical(saved$params_fingerprint, request$params_fingerprint),
      "Methods RAW wrapper identity or closed schema mismatch")
    .nirs4all_role_require(identical(.nirs4all_role_ids(saved$target_names, "Saved target names"),
      config$target_names), "Saved target names mismatch")
    .nirs4all_role_require(is.null(classification) || identical(.nirs4all_role_ids(saved$class_labels,
      "Saved class labels"), classification$class_labels), "Saved class vocabulary or order mismatch")
    feature_names <- .nirs4all_role_ids(saved$feature_names, "Saved feature names")
    .nirs4all_role_require(is.list(saved$states) && length(saved$states) > 0L &&
      length(saved$states) <= 128L && all(vapply(saved$states, function(state)
        is.list(state) && length(state) > 0L && all(vapply(state, function(x)
          is.numeric(x) && length(x) == 1L && is.finite(x) && x == floor(x) && x >= 0 && x <= 255,
          logical(1))), logical(1))), "Methods states must be nonempty native byte arrays")
    # The materialization request does not carry effective selected parameters.
    # Enforce the full current recipe with those parameters again at PREDICT,
    # before numerical execution; the native package validator owns preflight.
    native_steps <- .nirs4all_role_native_steps(.nirs4all_role_steps(list(),
      list(type = "N4mRolePipeline", steps = saved$steps)))
    model <- NULL
    retained <- FALSE
    on.exit(if (!retained) dispose(model, request$node_id), add = TRUE)
    .nirs4all_role_require(length(native_steps) == length(saved$states), "Unexpected state count")
    model <- list(schema = .nirs4all_role_schema, recipe = .nirs4all_role_recipe(native_steps),
      n_features = length(feature_names), feature_names = as.list(feature_names),
      states = Map(function(step, state) {
        bytes <- as.raw(unlist(state, use.names = FALSE))
        list(method_id = step$method_id, sha256 = hash(bytes),
          n4me_base64 = gsub("\n", "", jsonlite::base64_enc(bytes), fixed = TRUE))
      }, native_steps, saved$states))
    classes <- learner(nirs4all_role_operation(list(fitted = model), "apply"))
    handle <- keep(list(model = model, node_id = saved$node_id,
      params_fingerprint = saved$params_fingerprint, steps = saved$steps,
      feature_names = feature_names, artifact = request$artifact))
    retained <- TRUE
    audit("hydrate", request$node_id, NULL, classes)
    list(operation = "hydrated_artifact_payload", schema_version = 1L, handle = handle)
  }
  invoke <- function(task) {
    .nirs4all_role_require(!closed || identical(task$operation, "release_hydrated_artifact_payload"),
      "Methods R controller is closed")
    if (!is.null(task$operation)) return(portable(task))
    node <- task$node_plan
    .nirs4all_role_require(identical(node$kind, "model") &&
      identical(node$controller_id, controller_id) &&
      identical(node$controller_version, .nirs4all_role_version) &&
      node$node_id %in% names(config$operators), "Methods R current controller or node mismatch")
    .nirs4all_role_require(task$phase %in% c("FIT_CV", "REFIT", "PREDICT"), "Unsupported Methods phase")
    .nirs4all_role_require(!leased || identical(task$phase, "PREDICT"),
      "Lease replay permits only PREDICT")
    influence <- task$fit_influence
    .nirs4all_role_require(!length(task$data_view_receipts) && !length(task$required_loss_attestations) &&
      is.null(task$residual_targets) && (!length(influence) ||
        (!length(influence$target_row_weights) &&
          ((identical(influence$mechanism, "uniform_rows") && !length(influence$row_weights)) ||
            (task$phase != "PREDICT" && identical(influence$mechanism, "sample_weights"))))),
      "Generated views, custom losses, residuals and unsupported fit influence need a specialized controller")
    meta <- length(task$prediction_inputs) > 0L
    expected_steps <- .nirs4all_role_steps(node, config$operators[[node$node_id]])
    if (identical(task$phase, "PREDICT")) {
      inputs <- .nirs4all_role_map(task$artifact_inputs, "Native artifact inputs", TRUE)
      .nirs4all_role_require(length(inputs) == 1L, "PREDICT requires one attested model artifact")
      key <- names(inputs)[[1L]]
      handle <- task$input_handles[[key]]
      .nirs4all_role_require(identical(handle$owner_controller, controller_id) &&
        identical(handle$kind, "model") && exists(as.character(handle$handle), envir = models, inherits = FALSE),
        "PREDICT model handle owner or kind mismatch")
      entry <- get(as.character(handle$handle), envir = models, inherits = FALSE)
      input <- inputs[[key]]
      .nirs4all_role_require(identical(entry$node_id, node$node_id) &&
        identical(entry$params_fingerprint, node$params_fingerprint) &&
        identical(input$params_fingerprint, node$params_fingerprint) &&
        identical(input$node_id, node$node_id) && identical(input$controller_id, controller_id) &&
        .nirs4all_role_equal(input$artifact, entry$artifact) &&
        .nirs4all_role_equal(entry$steps, expected_steps), "PREDICT model binding or current recipe mismatch")
      block <- if (meta) {
        .nirs4all_role_require(!leased || !length(task$data_views),
          "Lease replay requires prediction-only meta inputs without joins")
        predictions(task, "predict")
      } else if (leased) leased_features(task) else features(task, "predict")
      .nirs4all_role_require(identical(entry$feature_names, block$feature_names),
        "Portable Methods feature order disagrees with current resolved inputs")
      return(result(task, block, entry$model))
    }
    .nirs4all_role_require(isTRUE(config$allow_fit), "Fitting is disabled for this replay adapter")
    train <- if (meta) predictions(task, "train") else
      features(task, if (identical(task$phase, "FIT_CV")) "fold_train" else "full_train")
    valid <- if (identical(task$phase, "FIT_CV")) {
      if (meta) predictions(task, "outer") else features(task, "fold_validation")
    } else if (meta && any(endsWith(names(task$prediction_inputs), ":refit"))) predictions(task, "refit") else train
    .nirs4all_role_require(identical(train$feature_names, valid$feature_names), "Fit and validation feature order mismatch")
    if (identical(task$phase, "FIT_CV") || identical(valid$partition, "test"))
      .nirs4all_role_require(!any(train$sample_ids %in% valid$sample_ids),
        "Fit and evaluation sample IDs overlap")
    external <- NULL
    if (any(vapply(task$data_views, function(view) identical(view$partition, "predict"), logical(1)))) {
      .nirs4all_role_require(!meta, "External prediction views require a direct numeric source")
      external <- features(task, "predict")
    } else if (meta && any(endsWith(names(task$prediction_inputs), ":test"))) {
      .nirs4all_role_require(identical(task$phase, "FIT_CV"), "Unexpected meta test stream")
      external <- predictions(task, "test")
    }
    if (!is.null(external)) {
      .nirs4all_role_require(identical(external$feature_names, train$feature_names),
        "Fit and external feature order mismatch")
      .nirs4all_role_require(!any(external$sample_ids %in% c(train$sample_ids, valid$sample_ids)),
        "External sample IDs overlap training or validation")
    }
    model <- NULL
    retained <- FALSE
    on.exit(if (!retained) dispose(model, node$node_id), add = TRUE)
    y <- targets(train$sample_ids)
    # A Methods classifier fits on the integral class ids as one numeric vector, which the n4m
    # binding passes unchanged as `labels`; a regressor fits on the target matrix.
    fit_inputs <- .nirs4all_role_fit_inputs(expected_steps, train,
      c(valid$sample_ids, external$sample_ids), config, influence)
    request <- list(recipe = .nirs4all_role_recipe(.nirs4all_role_native_steps(expected_steps)),
      sample_ids = as.list(train$sample_ids), feature_names = as.list(train$feature_names),
      x = unname(train$X))
    if (is.null(classification)) request$y <- unname(y) else request$labels <- as.list(y[, 1L])
    model <- nirs4all_role_operation(c(request, fit_inputs))
    if (identical(task$phase, "FIT_CV")) return(result(task, valid, model,
      fit_ids = train$sample_ids, external = external))
    states <- model$states
    .nirs4all_role_require(length(states) == length(expected_steps),
      "Portable Methods RAW requires one N4ME state per declared recipe step")
    saved <- list(schema = wrapper_schema, node_id = node$node_id,
      params_fingerprint = node$params_fingerprint, target_names = as.list(config$target_names),
      steps = expected_steps, feature_names = as.list(train$feature_names),
      states = lapply(states, function(state) as.list(as.integer(jsonlite::base64_dec(state$n4me_base64)))))
    # A classifier wrapper also binds the ordered class vocabulary of its class ids.
    if (!is.null(classification)) saved$class_labels <- as.list(classification$class_labels)
    payload <- charToRaw(as.character(jsonlite::toJSON(saved, auto_unbox = TRUE, null = "null", digits = I(17L))))
    fingerprint <- hash(payload)
    artifact_id <- paste("artifact:methods", task$run_id, node$node_id,
      if (is.null(task$variant_id)) "base" else task$variant_id, "refit", sep = ":")
    .nirs4all_role_require(!exists(artifact_id, envir = artifacts, inherits = FALSE), "Duplicate Methods REFIT artifact")
    ref <- list(id = artifact_id, kind = "methods_role_pipeline", controller_id = controller_id,
      backend = "raw", uri = paste0("artifacts/", fingerprint, ".json"), content_fingerprint = fingerprint,
      size_bytes = length(payload), plugin = .nirs4all_role_plugin, plugin_version = .nirs4all_role_version)
    out <- result(task, valid, model, list(ref), fit_ids = train$sample_ids, external = external)
    handle <- keep(list(model = model, node_id = node$node_id, params_fingerprint = node$params_fingerprint,
      steps = expected_steps, feature_names = train$feature_names, artifact = ref))
    out$artifact_handles[[artifact_id]] <- handle
    assign(artifact_id, payload, envir = artifacts)
    retained <- TRUE
    out
  }
  list(invoke = invoke, close = close)
}

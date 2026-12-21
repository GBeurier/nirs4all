library(nirs4all)

if (identical(Sys.info()[["sysname"]], "Linux")) local({
  work <- tempfile("mixed lease ")
  dir.create(work, mode = "0700")
  on.exit(unlink(work, recursive = TRUE))
  fail <- function(expr, expected) {
    error <- tryCatch({ force(expr); NULL }, error = identity)
    stopifnot(inherits(error, "error"), grepl(expected, conditionMessage(error), fixed = TRUE))
  }
  encode <- function(value) as.character(jsonlite::toJSON(value,
    auto_unbox = TRUE, null = "null", digits = I(17L), pretty = TRUE))
  ids <- c("sample:b", "sample:a")
  axis <- c(1100, 1000.5, 987.125)
  source_id <- "nir"
  method <- "models.regularized.ridge"
  fingerprint <- strrep("1", 64L)
  tensor <- list(tensor_id = source_id, representation_id = "signal_1d", container = "dense",
    dtype = "f64", shape = as.list(c(length(ids), length(axis))), observation_ids = as.list(ids),
    row_count = 2L, element_bytes = 8L, data_bytes = 48L, schema_version = 1L,
    tensor_fingerprint = fingerprint)
  descriptor <- list(profile = "sealed_memfd_v1", fd = 173L, device = "1",
    inode = "9223372036854775808", tensor = tensor, axis_unit = "nm", wavelengths = as.list(axis))
  opaque <- paste0(" \n", encode(descriptor), "\n")
  manifest <- list(controller_id = "controller:methods.r.regression",
    controller_version = "1.0.0", operator_kind = "model",
    capabilities = list("consumes_oof_predictions"))
  payload <- list(signed = manifest, trusted = manifest,
    operators = list(model = list(type = paste0("n4m:", method))),
    source_id = source_id, sample_ids = as.list(ids), x_lease = opaque,
    wavelengths = as.list(axis), target_names = list("protein"))
  input <- rawConnection(charToRaw(encode(payload)))
  on.exit(close(input), add = TRUE)
  prepared <- nirs4all_prepare_mixed_role(input, file.path(work, "replay"), "replay")
  config_path <- file.path(prepared$workdir, "config.rds")
  config <- readRDS(config_path)
  stopifnot(identical(config$sources[[source_id]]$x_lease, opaque),
    !"X" %in% names(config$sources[[source_id]]), !config$allow_fit, is.null(config$targets),
    identical(as.integer(file.info(prepared$workdir)$mode), strtoi("0700", 8L)),
    identical(as.integer(file.info(config_path)$mode), strtoi("0600", 8L)))
  reject_payload <- function(value, reason, phase = "replay") {
    dest <- file.path(work, "refused")
    fail(nirs4all_prepare_mixed_role(value, dest, phase), reason)
    stopifnot(!dir.exists(dest))
  }
  reject_payload(c(payload, list(x = list())), "mutually exclusive")
  reject_payload(payload, "requires replay", "training")
  reject_payload(c(payload, list(feature_mask = list())), "one mixed numeric source")
  reject_descriptor <- function(replace, reason) {
    bad <- payload
    bad$x_lease <- encode(replace(descriptor))
    reject_payload(bad, reason)
  }
  reject_descriptor(function(x) { x$fd <- "173"; x }, "descriptor identity")
  reject_descriptor(function(x) { x$device <- 1; x }, "descriptor identity")
  reject_descriptor(function(x) { x$path <- "/tmp/never-opened"; x }, "Invalid sealed_memfd")
  reject_descriptor(function(x) { x$tensor$tensor_id <- "other"; x }, "named dense")
  reject_descriptor(function(x) { x$tensor$observation_ids <- rev(as.list(ids)); x },
                    "ordered observation IDs")
  reject_descriptor(function(x) { x$tensor$shape <- list(2L, 2L); x }, "Lease shape")
  reject_descriptor(function(x) { x$tensor$data_bytes <- 47L; x }, "tensor byte counts")
  reject_descriptor(function(x) { x$wavelengths <- rev(as.list(axis)); x }, "wavelength")

  # Stand in for the Core CLI reply to isolate the R logical contract and the
  # exact JSON wire. The fake descriptor is never checked or mapped by R.
  feature_names <- paste0("x/wavelength:", sprintf("%.17g", axis))
  meta_names <- "upstream/0"
  receipt <- config$sources[[source_id]]$transport
  receipt$copied_bytes <- 0L
  requests <- 0L
  meta_requests <- 0L
  apply_role <- function(request, operation) {
    stopifnot(identical(operation, "apply"))
    if (identical(names(request), "fitted")) return(list())
    if (!is.null(request[["x"]])) {
      stopifnot(!"x_lease" %in% names(request),
                identical(request$x, matrix(c(9, 2), ncol = 1L)),
                identical(request$feature_names, as.list(meta_names)))
      meta_requests <<- meta_requests + 1L
      return(list(values = list(list(13), list(17))))
    }
    requests <<- requests + 1L
    wire <- jsonlite::parse_json(nirs4all:::.nirs4all_json(request), simplifyVector = FALSE)
    stopifnot(setequal(names(wire), c("fitted", "x_lease", "sample_ids", "feature_names")),
      identical(wire$x_lease, opaque), identical(wire$sample_ids, as.list(ids)),
      identical(wire$feature_names, as.list(feature_names)), !"x_lease" %in% names(wire$fitted))
    list(values = list(list(3), list(7)), transport = receipt)
  }
  factory <- nirs4all:::.nirs4all_role_controller
  environment(factory) <- list2env(list(nirs4all_role_operation = apply_role,
    .nirs4all_role_matrix = function(value, ids, label) {
      stopifnot(meta_requests == 1L, identical(label, "Methods predictions"))
      nirs4all:::.nirs4all_role_matrix(value, ids, label)
    }),
    parent = environment(factory))
  controller <- factory(config)
  on.exit(controller$close(), add = TRUE, after = FALSE)
  params_fingerprint <- strrep("2", 64L)
  state <- list(schema = "dagml.methods.regression.v1", node_id = "model",
    params_fingerprint = params_fingerprint, target_names = list("protein"),
    steps = list(list(class = paste0("n4m:", method), params = structure(list(), names = character()))),
    feature_names = as.list(feature_names), states = list(list(42L)))
  bytes <- charToRaw(encode(state))
  hash <- digest::digest(bytes, "sha256", serialize = FALSE)
  artifact <- list(id = "artifact:model", controller_id = manifest$controller_id,
    backend = "raw", kind = "methods_role_pipeline", plugin = "dagml.methods.r.regression",
    plugin_version = "1.0.0", content_fingerprint = hash,
    uri = paste0("artifacts/", hash, ".json"), size_bytes = length(bytes))
  binding <- list(node_id = "model", controller_id = manifest$controller_id,
                  params_fingerprint = params_fingerprint, artifact = artifact)
  handle <- controller$invoke(list(operation = "hydrate_artifact_payload", schema_version = 1L,
    request = binding, payload = as.list(as.integer(bytes))))$handle
  task <- list(phase = "PREDICT", run_id = "run:lease", node_plan = list(kind = "model",
    controller_id = manifest$controller_id, controller_version = "1.0.0", node_id = "model",
    params_fingerprint = params_fingerprint),
    artifact_inputs = list(model = binding), input_handles = list(model = handle),
    data_views = list(x = list(partition = "predict", source_ids = list(source_id),
      sample_ids = as.list(ids), include_augmented = FALSE, include_excluded = TRUE,
      extra = list(feature_set_id = "features:nir", source_index = setNames(list(0L), source_id)))))
  prediction <- controller$invoke(task)$predictions[[1L]]
  stopifnot(identical(prediction$sample_ids, as.list(ids)),
            identical(prediction$values, list(list(3), list(7))))
  whole <- task
  whole$data_views$x["sample_ids"] <- list(NULL)
  fail(controller$invoke(whole), "requires explicit sample IDs")
  permuted <- task
  permuted$data_views$x$sample_ids <- rev(as.list(ids))
  reversed <- controller$invoke(permuted)$predictions[[1L]]
  stopifnot(identical(reversed$sample_ids, rev(prediction$sample_ids)),
            identical(reversed$values, list(list(7), list(3))))
  for (invalid_ids in list(ids[1L], rep(ids[1L], 2L), c(ids[1L], "unknown"))) {
    bad <- task
    bad$data_views$x$sample_ids <- as.list(invalid_ids)
    fail(controller$invoke(bad), "complete unique permutation")
  }
  bad <- task
  bad$data_views$x$columns <- list("wavelength:1100")
  fail(controller$invoke(bad), "prohibits slicing")
  bad <- task
  bad$data_views$x$extra$source_index <- list(other = 0L)
  fail(controller$invoke(bad), "source index disagrees")
  bad <- task
  bad$data_views$x$extra <- list(mask = TRUE)
  fail(controller$invoke(bad), "prohibits masks")
  bad <- task
  bad$prediction_inputs <- list(upstream = list())
  fail(controller$invoke(bad), "without joins")
  bad <- task
  bad$phase <- "REFIT"
  fail(controller$invoke(bad), "only PREDICT")
  stopifnot(identical(requests, 2L))
  for (field in names(receipt)) {
    correct <- receipt[[field]]
    receipt[[field]] <- NULL
    fail(controller$invoke(task), "expected sealed_memfd_v1 transport receipt")
    receipt[[field]] <- correct
  }
  events <- lapply(readLines(prepared$audit_path), jsonlite::parse_json, simplifyVector = FALSE)
  stopifnot(identical(vapply(events, `[[`, "", "operation"), c("hydrate", rep("PREDICT", 2L))),
    identical(events[[2L]]$transport$tensor_fingerprint, fingerprint))

  state$feature_names <- as.list(meta_names)
  bytes <- charToRaw(encode(state))
  hash <- digest::digest(bytes, "sha256", serialize = FALSE)
  artifact$content_fingerprint <- hash
  artifact$uri <- paste0("artifacts/", hash, ".json")
  artifact$size_bytes <- length(bytes)
  binding$artifact <- artifact
  meta <- task
  meta$artifact_inputs$model <- binding
  meta$input_handles$model <- controller$invoke(list(operation = "hydrate_artifact_payload",
    schema_version = 1L, request = binding, payload = as.list(as.integer(bytes))))$handle
  meta$data_views <- list()
  meta$prediction_inputs <- list("upstream:predict" = list(partition = "final",
    prediction_level = "sample", sample_ids = as.list(ids), prediction_width = 1L,
    values = list(list(9), list(2))))
  result <- controller$invoke(meta)$predictions[[1L]]
  stopifnot(identical(result$sample_ids, as.list(ids)), identical(result$values, list(list(13), list(17))),
            meta_requests == 1L)
  event <- jsonlite::parse_json(tail(readLines(prepared$audit_path), 1L), simplifyVector = FALSE)
  stopifnot(identical(event$operation, "PREDICT"), !"transport" %in% names(event))
  meta$data_views <- task$data_views
  fail(controller$invoke(meta), "prediction-only meta inputs without joins")
  stopifnot(meta_requests == 1L)
})

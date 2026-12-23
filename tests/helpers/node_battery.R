# Shared node battery (nodes.v0.json and fixtures/, contract in its README.md):
# one node gives the same result called directly through n4m, inside a
# nirs4all pipeline, and replayed from its .n4a in a fresh R process.
battery_dir <- Sys.getenv("NIRS4ALL_NODE_BATTERIES")
battery_json <- function(...) jsonlite::fromJSON(file.path(battery_dir, ...), simplifyVector = FALSE)

battery_fixture <- local({
  cache <- new.env()
  function(id) {
    if (is.null(cache[[id]])) {
      raw <- battery_json("fixtures", paste0(id, ".json"))
      matrix_of <- function(rows) if (!is.null(rows))
        do.call(rbind, lapply(rows, function(row) as.numeric(unlist(row))))
      cache[[id]] <- list(
        ids = unlist(raw$sample_ids), train = which(unlist(raw$partition) == "train"),
        test = which(unlist(raw$partition) == "test"),
        fold = vapply(raw$fold, function(k) if (is.null(k)) NA_integer_ else as.integer(k), 1L),
        axis = unlist(raw$axis$values), unit = raw$axis$unit, X = matrix_of(raw$x),
        y = matrix_of(raw$y), labels = unlist(raw$labels), groups = unlist(raw$groups),
        weight = unlist(raw$sample_weight), X_target = matrix_of(raw$x_target),
        blocks = as.integer(unlist(raw$blocks)))
    }
    cache[[id]]
  }
})

# Every declared default that is active explicitly, then the values of the case.
battery_params <- function(node, case) {
  declared <- Filter(function(p) !is.null(p$default), node$parameters)
  params <- stats::setNames(lapply(declared, `[[`, "default"), vapply(declared, `[[`, "", "name"))
  params[names(case$parameters)] <- case$parameters
  for (p in node$parameters) if (!is.null(p$active_when) && !p$name %in% names(case$parameters) &&
      !any(params[[p$active_when$parameter]] %in% unlist(p$active_when$values)))
    params[[p$name]] <- NULL
  types <- stats::setNames(vapply(node$parameters, `[[`, "", "type"),
                           vapply(node$parameters, `[[`, "", "name"))
  for (name in names(params)) if (is.list(params[[name]])) {
    values <- unlist(params[[name]])
    params[[name]] <- if (identical(types[[name]], "int_array")) as.integer(values) else as.numeric(values)
  }
  params
}
battery_node <- function(node, case) do.call(n4m::n4m_constructor(node$id), battery_params(node, case))
battery_downstream <- function(X, y, new) {
  model <- n4m::n4m_estimator_fit(n4m::n4m_constructor("models.regularized.ridge")(alpha = 0.01), X, y)
  as.matrix(stats::predict(model, new))
}

# n4m fit inputs of a case for some rows of its fixture.
battery_inputs <- function(case, data, rows) {
  uses <- names(case$inputs)
  inputs <- list()
  if ("y" %in% uses) inputs$y <- if (ncol(data$y) == 1L) data$y[rows, 1L] else data$y[rows, , drop = FALSE]
  if ("labels" %in% uses) inputs$y <- data$codes[rows]
  if ("groups" %in% uses) inputs$groups <- data$groups[rows]
  if ("sample_weight" %in% uses) inputs$sample_weight <- data$weight[rows]
  if ("target_domain" %in% uses) inputs$X_target <- data$X_target[rows, , drop = FALSE]
  if ("axis" %in% uses) inputs$axis <- data$axis
  if ("blocks" %in% uses) inputs$blocks <- data$blocks
  if ("feature_groups" %in% uses)
    inputs$feature_groups <- rep(seq_along(data$blocks) - 1L, data$blocks)
  inputs
}

battery_data <- function(case) {
  data <- battery_fixture(case$fixture)
  # The pipeline carries class codes 0..k-1; label names belong to the host.
  if (!is.null(data$labels)) {
    data$classes <- sort(unique(data$labels), method = "radix")
    data$codes <- match(data$labels, data$classes) - 1L
  }
  data
}

# Reference result composed from direct n4m calls: fit on some rows, predict others.
battery_direct <- function(node, case, data, fit, new) {
  X <- data$X[fit, , drop = FALSE]
  newdata <- data$X[new, , drop = FALSE]
  inputs <- battery_inputs(case, data, fit)
  estimator <- battery_node(node, case)
  if (case$role == "filter") {
    keep <- n4m::n4m_sample_mask(n4m::n4m_estimator_fit(estimator, X, inputs$y), X, inputs$y)
    return(battery_downstream(X[keep, , drop = FALSE], data$y[fit, ][keep], newdata))
  }
  if (case$role == "augmenter") {
    result <- do.call(n4m::n4m_augment, c(list(estimator, X), inputs))
    X_new <- if (is.list(result)) result$X else result
    y_new <- if (is.list(result)) result$Y else data$y[fit, ]
    return(battery_downstream(rbind(X, X_new), c(data$y[fit, ], y_new), newdata))
  }
  model <- do.call(n4m::n4m_estimator_fit, c(list(estimator, X), inputs))
  if (case$role %in% c("regressor", "classifier") || !("transform" %in% unlist(case$compare)))
    return(as.matrix(stats::predict(model, newdata)))
  transform <- function(X) as.matrix(n4m::n4m_estimator_transform(model, X))
  battery_downstream(transform(X), if (ncol(data$y) == 1L) data$y[fit, ] else data$y[fit, ], transform(newdata))
}

battery_features <- function(data) sprintf("f%02d", seq_len(ncol(data$X)))
battery_object <- function(values, names) stats::setNames(as.list(values), names)

# IO record of some rows. Prediction records carry no target. Groups are declared
# only for a node that reads them: declared groups may not cross the folds. With
# `reference`, a second source holds the paired reference spectra, in reverse order.
battery_record <- function(data, rows, partition, folds = NULL, groups = FALSE, reference = FALSE) {
  n <- length(rows)
  ids <- as.list(data$ids[rows])
  matrix_rows <- function(M, at = rows) lapply(at, function(i) as.list(M[i, ]))
  source <- function(name, M, at) list(name = name, sample_ids = as.list(data$ids[at]),
    representation_id = "signal_1d", axes = list("sample", "wavelength"),
    feature_names = as.list(battery_features(data)), axis_units = list(wavelength = data$unit),
    axis_coordinates = list(wavelength = as.list(data$axis)),
    array = list(dtype = "float64", shape = list(n, ncol(M)), values = matrix_rows(M, at)))
  classification <- !is.null(data$codes)
  y <- if (partition != "train") NULL else
    if (classification) list(dtype = "int64", shape = list(n), values = as.list(data$codes[rows])) else
    if (ncol(data$y) == 1L) list(dtype = "float64", shape = list(n), values = as.list(data$y[rows, 1L])) else
      list(dtype = "float64", shape = list(n, ncol(data$y)), values = matrix_rows(data$y))
  list(schema = "nirs4all.dataset.v1", schema_version = 1L, origin_ids = ids,
    fold_ids = if (is.null(folds)) rep(list(NULL), n) else as.list(paste0("fold", folds)),
    dataset = list(schema = "nirs4all.multimodal-dataset", schema_version = 1L, name = "battery",
      sample_ids = ids, sources = c(list(source("spectra", data$X, rows)),
        if (reference) list(source("reference", data$X_target, rev(rows)))),
      y = y, groups = if (groups) list(dtype = "<U8", shape = list(n),
        values = as.list(sprintf("group%02d", data$groups[rows]))),
      partitions = list(dtype = "<U7", shape = list(n), values = rep(list(partition), n)),
      target_names = if (classification) list("y") else as.list(paste0("y", seq_len(ncol(data$y)))),
      task_type = if (classification) "classification" else "regression"))
}

# The pipeline carries the parameters of the case only: the owners apply the
# defaults. A target domain is a table outside the recipe (operands), or with
# `archive`, where no operand can be given, the second source of the record.
battery_recipe <- function(node, case, data, archive = FALSE) {
  empty <- structure(list(), names = character())
  role <- switch(case$role, filter = "sample_filter", case$role)
  if (role %in% c("transform", "multi_source"))
    role <- intersect(c("transformer", "selector", "regressor"), unlist(node$roles))
  if (length(role) > 1L) role <- if ("transform" %in% unlist(case$compare)) role[1L] else "regressor"
  step <- list(method_id = node$id, role = role,
               params = if (length(case$parameters)) case$parameters else empty)
  if (role == "augmenter")
    step$augmentation_policy <- list(sample_scope = "train_only", feature_scope = "none")
  if ("retains_training_rows" %in% unlist(node$capabilities)) step$allow_training_rows_in_artifact <- TRUE
  features <- battery_features(data)
  uses <- names(case$inputs)
  inputs <- list()
  if ("axis" %in% uses) inputs$axis <- list(source = TRUE, unit = data$unit)
  if ("blocks" %in% uses) inputs$blocks <- as.list(data$blocks)
  if ("feature_groups" %in% uses) inputs$feature_groups <- list(features =
    battery_object(rep(seq_along(data$blocks) - 1L, data$blocks), features))
  if ("groups" %in% uses) inputs$groups <- list(relations = TRUE)
  if ("sample_weight" %in% uses)
    inputs$sample_weight <- list(values = battery_object(data$weight[data$train], data$ids[data$train]))
  if ("target_domain" %in% uses) inputs <- c(inputs,
    if (archive) list(target_source = 1L) else list(target_domain = "reference"))
  if (length(inputs)) step$fit_inputs <- inputs
  steps <- if (role %in% c("regressor", "classifier")) list(step) else
    list(step, list(method_id = "models.regularized.ridge", role = "regressor", params = list(alpha = 0.01)))
  list(pipeline = list(steps = steps, candidates = list(empty)),
    operands = if ("target_domain" %in% uses) list(domains = list(reference = list(mode = "paired",
      feature_ids = as.list(features), rows = battery_object(
        lapply(data$train, function(i) as.list(data$X_target[i, ])), data$ids[data$train])))),
    prediction_names = if (case$fixture == "survival") "risk")
}

battery_values <- function(block) {
  ids <- vapply(if (is.null(block$sample_ids)) block$unit_ids else block$sample_ids,
                function(id) if (is.list(id)) id$id else id, "")
  values <- do.call(rbind, lapply(block$values, function(row) as.numeric(unlist(row))))
  dimnames(values) <- list(ids, NULL)
  values
}

# A refusal is a value: the caller compares it with the declared one.
battery_try <- function(expr) tryCatch(expr, error = function(e)
  structure(list(message = gsub("\\s+", " ", conditionMessage(e))), class = "battery_refusal"))
battery_refused <- function(value) inherits(value, "battery_refusal")

battery_write_json <- function(value, path) writeLines(jsonlite::toJSON(value, auto_unbox = TRUE,
  null = "null", digits = I(17L)), path, useBytes = TRUE)

# Reference folds, by position in the fixture. Core gives a splitter the rows in
# the byte order of their sample IDs, so that a split does not depend on the
# order of the file.
battery_folds <- function(node, case, data) {
  train <- data$train
  if (case$role != "splitter") return(lapply(sort(unique(data$fold[train])), function(k)
    list(train = train[data$fold[train] != k], validation = train[data$fold[train] == k])))
  rows <- train[order(data$ids[train], method = "radix")]
  inputs <- battery_inputs(case, data, rows)
  parts <- n4m::n4m_split(battery_node(node, case), data$X[rows, , drop = FALSE], inputs$y, inputs$groups)
  lapply(parts, function(part) list(train = rows[part[[1L]]], validation = rows[part[[2L]]]))
}

battery_reference <- function(node, case, data) {
  predict_rows <- function(fit, new) {
    values <- if (case$role == "splitter")
      battery_downstream(data$X[fit, ], data$y[fit, 1L], data$X[new, ]) else
      battery_direct(node, case, data, fit, new)
    dimnames(values) <- list(data$ids[new], NULL)
    values
  }
  folds <- battery_folds(node, case, data)
  # The refit takes every training row. A holdout stays held out.
  refit <- if (case$role != "splitter") data$train else if (length(folds) == 1L) folds[[1L]]$train else
    data$train[order(data$ids[data$train], method = "radix")]
  list(folds = lapply(folds, lapply, function(rows) sort(data$ids[rows], method = "radix")),
       oof = do.call(rbind, lapply(folds, function(fold) predict_rows(fold$train, fold$validation))),
       refit = predict_rows(refit, data$test))
}

# Everything that happens in the training session for one case. `directory`
# receives the exports and the test rows for the fresh process, nothing else.
battery_run <- function(node, case, directory, methods_sha256) {
  data <- battery_data(case)
  train <- data$train
  recipe <- battery_recipe(node, case, data)
  training_record <- function(reference) battery_record(data, train, "train",
    if (case$role != "splitter") data$fold[train],
    groups = "groups" %in% names(case$inputs), reference = reference)
  record <- training_record(FALSE)
  dir.create(directory)
  file_in <- function(name) file.path(directory, name)
  test <- battery_record(data, data$test, "predict")
  battery_write_json(test, file_in("test.json"))
  battery_write_json(training_record("target_domain" %in% names(case$inputs)),
                     record_path <- tempfile(fileext = ".json"))
  on.exit(unlink(record_path))

  out <- list(reference = battery_try(battery_reference(node, case, data)))
  fitted <- battery_try(nirs4all_run_pipeline(record, recipe$pipeline, operands = recipe$operands,
                                              prediction_names = recipe$prediction_names))
  if (battery_refused(fitted)) return(c(out, list(pipeline = fitted)))
  if (inherits(fitted, "nirs4all_native_pipeline")) {
    out$folds <- fitted$outcome$effective_plan$fold_set$folds
    out$oof <- battery_values(fitted$outcome$oof_averages[[1L]]$predictions)
    out$json <- battery_try(nirs4all_pipeline_export(fitted, file_in("pipeline.json")))
  } else {
    # A terminal operation (survival risk) returns its blocks and no model.
    out$folds <- fitted$split$fold_set$folds
    out$oof <- do.call(rbind, lapply(Filter(function(block) block$phase == "FIT_CV", fitted$blocks),
                                     battery_values))
  }
  out$folds <- lapply(out$folds, function(fold)
    list(train = sort(unlist(fold$train_sample_ids), method = "radix"),
         validation = sort(unlist(fold$validation_sample_ids), method = "radix")))
  out$n4a <- battery_try(nirs4all_n4a_produce(record_path,
    battery_recipe(node, case, data, archive = TRUE)$pipeline, file_in("model.n4a"),
    methods_library_sha256 = methods_sha256))
  out
}

# Run the replay script in a new R process that sees only the exports.
battery_replay <- function(root, methods_sha256, script, workers) {
  status <- system2(file.path(R.home("bin"), "Rscript"),
    shQuote(c("--vanilla", normalizePath(script), root, methods_sha256, workers)),
    env = paste0("R_LIBS=", shQuote(paste(.libPaths(), collapse = .Platform$path.sep))))
  if (status != 0L) stop("the replay process failed", call. = FALSE)
  readRDS(file.path(root, "replay.rds"))
}

# What a case shows, as text; character() when every route agrees bit for bit.
# `declared` holds the refusals of this host; each must happen as declared.
battery_problems <- function(case, run, replay, declared = list()) {
  problems <- character()
  note <- function(...) problems <<- c(problems, paste0(...))
  reference <- run$reference
  if (identical(case$direct$outcome, "refused")) {
    for (route in c("reference", "pipeline"))
      if (!battery_refused(run[[route]])) note(route, " accepted what Methods refuses") else
        if (!grepl(case$direct$detail, run[[route]]$message, fixed = TRUE))
          note(route, " refused with: ", run[[route]]$message)
    return(problems)
  }
  for (route in c("reference", "pipeline")) if (battery_refused(run[[route]]))
    return(paste0(route, " refused: ", run[[route]]$message))
  if (!identical(unname(lapply(run$folds, unname)), unname(lapply(reference$folds, unname)))) note("folds differ")
  if (!setequal(rownames(run$oof), rownames(reference$oof))) note("out-of-fold rows differ") else
    if (!identical(unname(run$oof[rownames(reference$oof), , drop = FALSE]), unname(reference$oof)))
      note("out-of-fold predictions differ")
  stages <- vapply(declared, `[[`, "", "stage")
  for (route in c("n4a", "json")) {
    exported <- run[[route]]
    result <- replay[[route]]
    expected <- declared[stages %in% c(route, paste0(route, "-replay"))]
    if (length(expected)) {
      refusal <- if (expected[[1L]]$stage == route) exported else result
      message <- expected[[1L]]$message
      if (is.null(message)) { if (!is.null(exported)) note(route, " was declared impossible and exists") } else
        if (!battery_refused(refusal) || !grepl(message, refusal$message, fixed = TRUE))
          note(route, " no longer refuses as declared")
    } else if (battery_refused(exported)) note(route, " refused: ", exported$message) else
      if (is.null(result)) note(route, " is missing") else
        if (battery_refused(result)) note(route, " replay refused: ", result$message) else
          if (!identical(result, unname(reference$refit))) note(route, " replay differs")
  }
  problems
}

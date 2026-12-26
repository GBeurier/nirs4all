# Run the shared nirs4all scenarios through the public R API.
#
#   Rscript run_scenarios.R <output-dir>
#
# Reads each <output-dir>/<id>/plan.json and writes the observation next to it.
# The owner JSON goes into the observation unchanged. Nothing is judged here:
# the verifier of the pack does that. No Python is involved. Start it with run.sh.

suppressPackageStartupMessages(library(nirs4all))

host <- "r"
output <- normalizePath(commandArgs(trailingOnly = TRUE)[[1L]])

read_text <- function(path) paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
to_json <- function(value, ...) jsonlite::toJSON(value, auto_unbox = TRUE, digits = I(17), null = "null", ...)
raw <- function(text) structure(text, class = "json")
owner <- function(result) raw(nirs4all_native_json(result))

# A file of an earlier release: each operation answers with JSON text or refuses.
saved_file <- function(plan, work) {
  answers <- vapply(unlist(plan$operations), function(name) tryCatch(
    paste0("{\"status\":\"ok\",\"value\":", saved_operation(name, plan, work), "}"),
    error = function(error) to_json(list(status = "refused", message = conditionMessage(error)))), "")
  list(fit = raw(paste0("{", paste0(vapply(unlist(plan$operations), to_json, ""), ":", answers, collapse = ","), "}")),
       replay = raw("null"))
}

saved_operation <- function(name, plan, work) {
  file <- plan$file
  answer <- function(prediction, model = "null") paste0("{\"model\":", model, ",\"prediction\":", prediction, "}")
  read <- function(path) jsonlite::fromJSON(read_text(path), simplifyVector = FALSE)
  matrix_of <- function(document) do.call(rbind, lapply(document$x, unlist))
  retrain <- identical(name, "retrain")
  if (plan$kind %in% c("recipe", "canonical", "host")) {
    archive <- nirs4all_n4a_inspect(file)
    if (identical(name, "open")) return(owner(archive))
    if (identical(plan$kind, "recipe")) {
      members <- nirs4all_n4a_read(file, file.path(work, paste0(host, ".members")), artifact = "recipe")
      recipe <- file.path(work, paste0(host, ".recipe.json"))
      file.copy(members$member_files, recipe)
      return(owner(nirs4all_run_portable_pipeline(recipe, jsonlite::fromJSON(read_text(plan$data)))))
    }
    model <- "null"
    if (retrain) {
      archive <- nirs4all_n4a_retrain(archive, plan$data, file.path(work, paste0(host, ".retrained.n4a")))
      model <- owner(archive)
    }
    return(answer(owner(nirs4all_n4a_predict(archive, plan$query, "test")), model))
  }
  if (identical(plan$kind, "pipeline")) {
    model <- nirs4all_pipeline_load(file)
    if (identical(name, "open")) return(model$native_json)
    if (retrain) model <- nirs4all_pipeline_retrain(model, read_text(plan$data))
    query <- read(plan$query)
    return(answer(owner(nirs4all_pipeline_predict(model, matrix_of(query), unlist(query$sample_ids))), model$native_json))
  }
  if (identical(plan$kind, "multimodal")) {
    model <- nirs4all_native_multimodal_load(file)
    if (identical(name, "open")) return(model$native_json)
    if (retrain) model <- nirs4all_multimodal_retrain(model, read_text(plan$data))
    return(answer(owner(nirs4all_multimodal_predict(model, read_text(plan$query))), model$native_json))
  }
  if (identical(plan$kind, "roles")) {
    model <- nirs4all_import_trained_pipeline(file)
    if (identical(name, "open")) return(nirs4all_export_trained_pipeline(model))
    if (retrain) {
      new <- read(plan$data)
      model <- nirs4all_retrain(model, matrix_of(new), unlist(new$y))
    }
    query <- read(plan$query)
    values <- as.character(nirs4all_predict(model, matrix_of(query)))
    return(to_json(list(sample_ids = query$sample_ids, values = values)))
  }
  if (identical(plan$kind, "experiment")) return(owner(nirs4all_open_experiment(file)))
  if (retrain) stop("the R SDK has no function that retrains a model of a workspace")
  workspace <- nirs4all_open_workspace(file)
  on.exit(nirs4all_workspace_close(workspace))
  if (identical(name, "predict")) {
    query <- read(plan$query)
    session <- nirs4all_workspace_session(workspace, plan$run_id)
    return(owner(nirs4all_workspace_predict(session, matrix_of(query), unlist(query$sample_ids))))
  }
  group <- nirs4all_workspace_record(workspace, "nirs4all.python.run-group.v1", plan$interrupted_run_id)
  run <- nirs4all_native_workspace(file, "query", list(run_id = plan$run_id), read_only = TRUE)
  paste0("{\"run\":", owner(run), ",\"interrupted\":", owner(group), "}")
}

# The dataset record of a document {sample_ids, x, y} in a file; `folds` validates each row once.
record_file <- function(source, path, partition, folds = list()) {
  data <- jsonlite::fromJSON(read_text(source), simplifyVector = FALSE)
  ids <- data$sample_ids
  rows <- length(ids)
  fold_ids <- vector("list", rows)
  for (fold in folds) fold_ids[ids %in% fold$validation_sample_ids] <- fold$fold_id
  empty <- structure(list(), names = character())
  source <- list(name = "spectra", sample_ids = ids, representation_id = "tabular_numeric",
                 axes = list("sample", "feature"), feature_names = NULL, axis_units = empty, axis_coordinates = empty,
                 array = list(dtype = "float64", shape = list(rows, length(data$x[[1L]])), values = data$x))
  dataset <- list(schema = "nirs4all.multimodal-dataset", schema_version = 1L, name = "scenario", sample_ids = ids,
                  sources = list(source), groups = NULL,
                  target_names = if (is.null(data$y)) list() else list("y"),
                  y = if (!is.null(data$y)) list(dtype = "float64", shape = list(rows), values = data$y),
                  partitions = list(dtype = "<U5", shape = list(rows), values = as.list(rep(partition, rows))))
  record <- list(schema = "nirs4all.dataset.v1", schema_version = 1L, origin_ids = ids, fold_ids = fold_ids,
                 dataset = dataset)
  writeLines(to_json(record), path, useBytes = TRUE)
  path
}

# A saved model that is retrained: {"pipeline": [...], "retrain": options}, with a list
# of options for several retrains in a row.
retrained <- function(plan, work) {
  refusal <- "the R SDK has no public function for this recipe"
  step <- function(role, token) {
    if (!is.character(token$class) || !startsWith(token$class, "n4m:")) stop(refusal)
    list(method_id = substring(token$class, 5L), role = role, params = token$params)
  }
  options <- plan$recipe$retrain
  if (is.null(options)) stop(refusal)
  if (!is.null(names(options))) options <- list(options)
  file <- function(suffix) file.path(work, paste0(host, ".", suffix))
  steps <- lapply(plan$recipe$pipeline, function(token)
    if (is.null(token$model)) step("transformer", token) else step("regressor", token$model))
  folds <- jsonlite::fromJSON(read_text(plan$folds), simplifyVector = FALSE)$folds
  model <- nirs4all_n4a_produce(record_file(plan$data, file("data.json"), "train", folds),
                                list(steps = steps, candidates = list(list())), file("n4a"))
  outcome <- model$training_outcome
  average <- outcome$oof_averages[[1L]]$predictions
  ids <- vapply(average$unit_ids, function(unit) unit$id, "")
  values <- vapply(average$values, function(row) as.numeric(row[[1L]]), 0)
  # Each row is validated once, so its average is the value of its fold.
  block <- function(rows, ...) list(..., sample_ids = as.list(ids[rows]), values = as.list(values[rows]))
  fit <- list(folds = lapply(folds, function(fold)
                block(ids %in% unlist(fold$validation_sample_ids), fold_id = fold$fold_id)),
              average = block(seq_along(ids)),
              rmse = outcome$execution_bundle$selections[["selection:rmse"]]$selected_score)
  data <- record_file(plan$retrain_data, file("retrain.json"), "train")
  for (i in seq_along(options)) {
    new_model <- options[[i]]$new_model
    if (!is.null(new_model)) new_model <- step("regressor", new_model)
    model <- nirs4all_n4a_retrain(model, data, file(paste0("retrained.", i, ".n4a")), mode = options[[i]]$mode,
                                  new_model = new_model)
  }
  predicted <- nirs4all_n4a_predict(model, record_file(plan$query, file("query.json"), "test"), "test")
  replay <- list(sample_ids = as.list(predicted$sample_ids), values = as.list(unname(predicted$values[, 1L])))
  list(fit = to_json(fit), replay = to_json(replay))
}

observe <- function(plan, work) {
  if (identical(plan$route, "archive")) return(saved_file(plan, work))
  data_text <- read_text(plan$data)
  record <- identical(jsonlite::fromJSON(data_text, simplifyVector = FALSE)$schema, "nirs4all.dataset.v1")
  operands <- if (!is.null(plan$operands)) jsonlite::fromJSON(read_text(plan$operands), simplifyVector = FALSE)
  query <- if (!is.null(plan$query)) jsonlite::fromJSON(read_text(plan$query), simplifyVector = FALSE)
  # A JSON null stays a missing cell: unlist() would drop it and shift the row.
  cell <- function(value) if (is.null(value)) NA_real_ else as.numeric(value)
  rows <- function(query) do.call(rbind, lapply(query$x, function(row) vapply(row, cell, 0)))
  if (identical(plan$route, "fold-cv")) {
    # nirs4all_run_pipeline() takes a fold list, for catalog models. This function takes a number of folds.
    fold_set <- jsonlite::fromJSON(read_text(plan$folds), simplifyVector = FALSE)
    data <- jsonlite::fromJSON(data_text)
    pipeline <- nirs4all_pipeline(learner = nirs4all_pls(plan$recipe$params$n_components))
    nirs4all_dag_cv_refit_predict(pipeline, data$x, data$y, folds = fold_set$folds, sample_ids = data$sample_ids,
                                  cli = Sys.getenv("NIRS4ALL_DAGML_CLI"))
    stop("the R launcher does not read the result of a fold list")
  }
  if (identical(plan$route, "host")) return(retrained(plan, work))
  if (identical(plan$route, "portable")) {
    recipe <- plan$recipe_file
    if (is.null(recipe)) {
      recipe <- file.path(work, "recipe.json")
      writeLines(to_json(plan$recipe), recipe, useBytes = TRUE)
    }
    # Declared identities enter R through its IO dataset constructor; a plain
    # list is positional by design.
    dataset <- if (record) nirs4all_dataset(plan$data) else jsonlite::fromJSON(data_text, simplifyVector = TRUE)
    return(list(fit = owner(nirs4all_run_portable_pipeline(recipe, dataset)), replay = raw("null")))
  }
  if (identical(plan$route, "conformal-rows")) {
    data <- jsonlite::fromJSON(data_text, simplifyVector = FALSE)
    options <- plan$recipe
    values <- function(rows) if (!is.null(rows$truth)) {
      if (length(options$classes)) vapply(rows$truth, function(row) as.character(row[[1L]]), "") else do.call(rbind, lapply(rows$truth, unlist))
    }
    points <- function(rows) do.call(rbind, lapply(rows$predictions, unlist))
    columns <- function(rows) c(list(y_true = values(rows), y_pred = points(rows)),
                                lapply(rows[intersect(names(rows), c("sample_ids", "unit_ids", "origin_ids", "groups"))], identity))
    calibrated <- data$calibration
    calibration <- do.call(nirs4all_calibrate_predictions, c(
      columns(calibrated), list(augmented = unlist(calibrated$augmented)), options[names(options) != "coverages"],
      list(coverages = unlist(options$coverages))))
    applied <- do.call(nirs4all_apply_calibration, c(list(calibration), columns(data$query)))
    return(list(fit = owner(calibration), replay = owner(applied)))
  }
  if (identical(plan$route, "native-conformal")) {
    options <- plan$recipe
    archive <- file.path(work, paste0(host, ".n4a"))
    calibrated <- file.path(work, paste0(host, ".calibrated.n4a"))
    nirs4all_native_run(nirs4all_dataset(plan$data), archive, components = as.integer(unlist(options$components)),
                        preprocessing = options$preprocessing)
    receipt <- nirs4all_calibrate(archive, jsonlite::fromJSON(read_text(plan$calibration), simplifyVector = FALSE),
                                  coverages = unlist(options$coverages),
                                  small_sample_policy = options$small_sample_policy, archive = calibrated)
    parts <- c(calibration = owner(receipt))
    if ("predict" %in% plan$operations) {
      model <- nirs4all_load_calibrated(calibrated)
      ids <- unlist(query$sample_ids)
      prediction <- nirs4all_predict_calibrated(model, rows(query), ids)
      parts["prediction"] <- owner(prediction)
      if ("metrics" %in% plan$operations) {
        parts["metrics"] <- owner(nirs4all_conformal_metrics(model, prediction, unlist(query$y), ids))
        reversed <- tryCatch({nirs4all_conformal_metrics(model, prediction, unlist(query$y), rev(ids)); "accepted"},
                             error = conditionMessage)
        parts["reversed_truth_refusal"] <- to_json(reversed)
      }
    }
    fit <- paste0("{", paste0(vapply(names(parts), to_json, ""), ":", parts, collapse = ","), "}")
    return(list(fit = raw(fit), replay = raw("null")))
  }
  if (identical(plan$route, "native-tune")) {
    options <- plan$recipe
    model <- nirs4all_tune(nirs4all_dataset(plan$data), trials = as.integer(options$trials),
                           seed = as.integer(options$seed), metric = options$metric,
                           archive = file.path(work, paste0(host, ".n4a")))
    replay <- raw("null")
    if ("predict" %in% plan$operations) {
      replay <- owner(nirs4all_tuning_predict(model, rows(query), sample_ids = unlist(query$sample_ids)))
    }
    return(list(fit = owner(model), replay = replay))
  }
  if (identical(plan$route, "native-multimodal")) {
    options <- plan$recipe
    model <- nirs4all_run_multimodal(data_text, to_json(options$pipeline), options$source_policies)
    fit <- owner(model)
    if ("export" %in% plan$operations) {
      archive <- file.path(work, paste0(host, ".model.json"))
      nirs4all_native_multimodal_export(model, archive)
      model <- nirs4all_native_multimodal_load(archive)
    }
    retrain <- raw("null")
    if ("retrain" %in% plan$operations) {
      retrain <- owner(nirs4all_multimodal_retrain(model, read_text(plan$retrain_data)))
    }
    replay <- raw("null")
    if ("predict" %in% plan$operations) {
      predicted <- nirs4all_multimodal_predict(model, read_text(plan$query_record))
      replay <- owner(predicted)
    }
    return(list(fit = fit, replay = replay, retrain = retrain))
  }
  if (!plan$route %in% c("native", "native-stack")) stop("unknown route ", plan$route)
  # The R API detects a stack recipe from its content.
  folds <- if (!is.null(plan$folds)) jsonlite::fromJSON(read_text(plan$folds), simplifyVector = FALSE)$folds
  model <- nirs4all_run_pipeline(data_text, to_json(plan$recipe), operands = operands, folds = folds)
  fit <- owner(model)
  if ("export" %in% plan$operations) {
    archive <- file.path(work, paste0(host, ".model.json"))
    nirs4all_pipeline_export(model, archive)
    model <- nirs4all_pipeline_load(archive)
  }
  retrain <- raw("null")
  if ("retrain" %in% plan$operations) {
    retrained <- nirs4all_pipeline_retrain(model, read_text(plan$retrain_data), operands = operands)
    retrain <- owner(retrained)
  }
  replay <- raw("null")
  if ("predict" %in% plan$operations) {
    predicted <- if (!is.null(plan$query_record)) {
      nirs4all_pipeline_predict(model, dataset = read_text(plan$query_record))
    } else {
      nirs4all_pipeline_predict(model, rows(query), unlist(query$sample_ids), metadata = query$metadata)
    }
    replay <- owner(predicted)
  }
  list(fit = fit, replay = replay, retrain = retrain)
}

for (path in sort(Sys.glob(file.path(output, "*", "plan.json")))) {
  plan <- jsonlite::fromJSON(read_text(path), simplifyVector = FALSE)
  work <- dirname(path)
  result <- tryCatch(
    c(list(status = "ok", message = ""), observe(plan, work)),
    error = function(error) list(status = "refused", message = conditionMessage(error), fit = raw("null"),
                                 replay = raw("null"), retrain = raw("null"))
  )
  observation <- paste0(
    "{\"schema\":\"nirs4all.test-observation.v0\",\"scenario\":", to_json(plan$id),
    ",\"host\":", to_json(host),
    ",\"versions\":", to_json(list(nirs4all = as.character(utils::packageVersion("nirs4all")))),
    ",\"status\":", to_json(result$status), ",\"message\":", to_json(result$message),
    ",\"fit\":", result$fit, ",\"replay\":", result$replay,
    ",\"retrain\":", if (is.null(result$retrain)) "null" else result$retrain, "}"
  )
  writeLines(observation, file.path(work, paste0(host, ".observation.json")), useBytes = TRUE)
}

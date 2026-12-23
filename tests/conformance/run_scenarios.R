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

observe <- function(plan, work) {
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
  if (identical(plan$route, "host")) stop("the R SDK has no public function for this recipe")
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
    predicted <- nirs4all_pipeline_predict(model, rows(query), unlist(query$sample_ids))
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

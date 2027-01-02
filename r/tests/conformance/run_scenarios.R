# Run the shared nirs4all scenarios through the public R API.
#
#   Rscript run_scenarios.R <output-dir> <id>...
#
# Reads each <output-dir>/<id>/plan.json and writes the observation next to it, in the forms of
# core/conformance/README.md. Nothing is judged here: the verifier of the pack does that. Start it with run.sh.

suppressPackageStartupMessages(library(nirs4all))

host <- "r"
output <- normalizePath(commandArgs(trailingOnly = TRUE)[[1L]])

read_text <- function(path) paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
json_of <- function(path) jsonlite::fromJSON(read_text(path), simplifyVector = FALSE)
to_json <- function(value) jsonlite::toJSON(value, auto_unbox = TRUE, digits = I(17), null = "null", na = "null", json_verbatim = TRUE)
raw <- function(text) structure(text, class = "json")
owner <- function(result) raw(nirs4all_native_json(result))
recipe_text <- function(recipe) as.character(to_json(recipe))
file_in <- function(work, suffix) file.path(work, paste0(host, ".", suffix))

# A JSON null is a missing cell: unlist() would drop it and shift the row.
cells <- function(values) unlist(lapply(values, function(value) if (is.null(value)) NA else value))
matrix_of <- function(rows) do.call(rbind, lapply(rows, cells))

# The forms of an answer -----------------------------------------------------------------------

columns_of <- function(table) lapply(table, function(column) I(if (is.factor(column)) as.character(column) else column))
# R counts rows from one, and the observation from zero.
rows_of <- function(predictions) {
  table <- predictions$table()
  if (!is.null(table$positions)) table$positions <- table$positions - 1L
  columns_of(table)
}
predictions_of <- function(predictions) list(table = rows_of(predictions), classes = if (!is.null(predictions$classes)) I(predictions$classes))

results_of <- function(results, columns) {
  # An answer that is refused is null.
  or_null <- function(answer) tryCatch(answer, error = function(error) NULL)
  models <- results$models
  scans <- models$score_on(unit = "scan")
  list(
    runs = or_null(columns_of(results$runs)),
    models = or_null(columns_of(models$table(columns = unlist(columns)))),
    ranking = or_null(columns_of(models$sort()$table(columns = c("id", "rank")))),
    facts = or_null(lapply(as.list(models), function(model) list(id = model$id, steps = model$steps, params = model$params,
      classes = if (!is.null(model$classes)) I(model$classes), targets = lapply(model$targets, `[[`, "name")))),
    scores = or_null(columns_of(models$scores(each = c("target", "fold")))),
    folds = or_null(columns_of(models$folds())),
    predictions = or_null(rows_of(scans$predictions(c("cv", "validation", "test", "train")))),
    average = or_null(rows_of(scans$predictions(c("cv", "validation", "test", "train"), predictor = "average"))),
    fold_samples = or_null(columns_of(results$fold_samples)),
    searches = or_null(columns_of(results$searches)),
    failures = or_null(columns_of(results$failures)),
    provenance = or_null(columns_of(models$provenance())),
    transformed = results$transformed,
    warnings = or_null(I(results$warnings)))
}

# The rows of a file: a table of numbers with names, or a dataset record.
query_of <- function(path) {
  query <- json_of(path)
  if (is.null(query$x)) return(nirs4all_dataset(read_text(path)))
  rows <- list(X = matrix_of(query$x), sample_ids = unlist(query$sample_ids))
  if (!is.null(query$metadata)) rows$metadata <- lapply(query$metadata, cells)
  rows
}

quietly <- function(recipe, dataset, ..., save_artifacts = FALSE, save_charts = FALSE)
  nirs4all_run(recipe, dataset, save_artifacts = save_artifacts, save_charts = save_charts, verbose = 0, ...)

# The routes -----------------------------------------------------------------------------------

routes <- list()

routes$native <- function(plan, work) {
  recipe <- plan$recipe
  does <- function(name) name %in% plan$operations
  text <- if (is.null(plan$recipe_file)) recipe_text(recipe) else plan$recipe_file
  if (does("stale")) {
    folder <- file_in(work, "workspace")
    first <- nirs4all_create_workspace(folder)
    second <- nirs4all_open_workspace(folder)
    first$save_recipe("a", text)
    second$remove_recipe("a")
  }
  folds <- if (!is.null(plan$folds)) json_of(plan$folds)$folds
  operands <- if (!is.null(plan$operands)) json_of(plan$operands)
  data <- if (is.null(plan$dataset_files)) nirs4all_dataset(read_text(plan$data), folds = folds, operands = operands) else
    nirs4all_dataset(plan$dataset_files)
  if (!is.null(recipe$datasets)) return(several(plan, work, data))
  replay <- if (does("preview")) owner(nirs4all_chart("folds", dataset = data, pipeline = text))
  space <- if (does("workspace")) file_in(work, "workspace")
  results <- quietly(text, data, save_artifacts = !is.null(space), workspace_path = space)
  fit <- results_of(results, plan$columns)
  model <- results
  if (does("second_names")) nirs4all_transform(results, data, sample_ids = "extra")
  if (does("replacement")) nirs4all_retrain(results, data, mode = "full", new_model = recipe$dsl[[1L]])
  if (does("export")) model <- nirs4all_load_model(results$export(file_in(work, "n4a")))
  if (does("renamed")) {
    path <- file_in(work, "model.json")
    file.rename(results$export(file_in(work, "model.n4a")), path)
    model <- nirs4all_load_model(path)
  }
  if (does("extra_field"))
    nirs4all_command("retrain", list(archive = results$export(file_in(work, "model.n4a")), methods_library = Sys.getenv("N4M_LIBRARY_PATH"), run_id = "run:again"),
                     record = list(dataset = json_of(plan$data), extra = TRUE))
  if (does("save") || does("changed_model")) {
    folder <- file_in(work, "results")
    results$save(folder)
    if (does("changed_model")) {
      for (file in list.files(file.path(folder, "models"), full.names = TRUE, recursive = TRUE)) cat("changed", file = file)
      nirs4all_open_results(folder)$best$predict(data)
    }
    model <- nirs4all_open_results(folder)
  }
  if (!is.null(space)) {
    nirs4all_open_workspace(space)$save_recipe("shared", text)
    folders <- Sys.glob(file.path(work, "*.workspace"))
    replay <- lapply(stats::setNames(folders, sub("[.]workspace$", "", basename(folders))), stored, plan = plan)
  }
  retrained <- if (does("retrain"))
    do.call(nirs4all_retrain, c(list(model, nirs4all_dataset(read_text(plan$retrain_data), operands = operands, folds = folds)), recipe$retrain))
  if (does("predict")) replay <- predictions_of(nirs4all_predict(model, query_of(if (is.null(plan$query_record)) plan$query else plan$query_record)))
  list(fit = fit, replay = replay, retrain = if (!is.null(retrained)) results_of(retrained, plan$columns))
}

# A call with several copies of the dataset.
several <- function(plan, work, data) {
  recipe <- plan$recipe
  results <- do.call(quietly, c(list(recipe_text(recipe$pipeline), rep(list(data), recipe$datasets)), recipe$run))
  if ("export_results" %in% plan$operations) results <- nirs4all_open_results(results$export(file_in(work, "results.n4a"), contents = "results"))
  list(fit = results_of(results, plan$columns), replay = if ("diagram" %in% plan$operations)
    results$models$filter(dataset = recipe$chart_dataset)$chart("pipeline_diagram"))
}

# What a workspace holds, whichever language wrote it.
stored <- function(folder, plan) {
  workspace <- nirs4all_open_workspace(folder)
  list(results = results_of(workspace$results(), plan$columns), recipe = workspace$recipe("shared"))
}

# A recipe of the user on arrays: {"pipeline": [...], "run": options, "retrain": options}, where a list of options
# is for several retrains in a row.
routes$host <- function(plan, work) {
  recipe <- plan$recipe
  folds <- json_of(plan$folds)$folds
  rows <- function(path, folds = NULL) {
    data <- json_of(path)
    size <- length(data$y)
    nirs4all_dataset(matrix_of(data$x), cells(data$y), unlist(data$sample_ids), folds = folds, aggregate = data$aggregate,
      metadata = if (!is.null(data$metadata)) lapply(data$metadata, cells),
      partition = if (is.null(data$train_rows)) "train" else rep(c("train", "test"), c(data$train_rows, size - data$train_rows)))
  }
  splits <- any(vapply(recipe$pipeline, function(step) "split" %in% names(step), TRUE))
  dataset <- if (is.null(recipe$dataset_view)) rows(plan$data, if (!splits) folds) else view_of(json_of(plan$data), recipe$dataset_view)
  results <- do.call(quietly, c(list(recipe$pipeline, dataset), recipe$run))
  answers <- list(fit = results_of(results, plan$columns))
  if ("export" %in% plan$operations) results <- nirs4all_load_model(results$export(file_in(work, "n4a")))
  if ("retrain" %in% plan$operations) {
    options <- if (is.null(names(recipe$retrain))) recipe$retrain else list(recipe$retrain)
    for (i in seq_along(options)) {
      retrained <- do.call(nirs4all_retrain, c(list(results, rows(plan$retrain_data)), options[[i]]))
      results <- nirs4all_load_model(retrained$export(file_in(work, paste0("retrained.", i, ".n4a"))))
    }
    # A transfer gives a model alone.
    if (inherits(retrained, "nirs4all_results")) answers$retrain <- results_of(retrained, plan$columns)
  }
  if ("predict" %in% plan$operations) answers$replay <- predictions_of(nirs4all_predict(results, query_of(plan$query)))
  answers
}

routes$`fold-cv` <- function(plan, work) {
  plan$recipe <- list(pipeline = list(list(model = list(class = paste0("n4m:", plan$recipe$method_id), params = plan$recipe$params))))
  routes$host(plan, work)
}

# The same rows, made in two parts and then edited.
view_of <- function(data, view) {
  X <- matrix_of(data$x)
  bands <- unlist(view$bands)
  colnames(X) <- as.character(bands)
  last <- (nrow(X) - 1L):nrow(X)
  y <- unlist(data$y)
  ids <- unlist(data$sample_ids)
  dataset <- nirs4all_dataset(X[-last, ], y[-last], ids[-last], wavelengths = bands)
  dataset <- nirs4all_add_samples(dataset, X[last, ncol(X):1L], list(sample = ids[last]))
  dataset <- nirs4all_add_targets(dataset, y[last])
  stopifnot(all(nirs4all_x(dataset) == X), all(nirs4all_y(dataset) == y), all(nirs4all_bands(dataset, "nm") == bands))
  dataset <- nirs4all_add_metadata(dataset, lapply(data$metadata, unlist))
  dataset <- nirs4all_declare(dataset, list(repetition = view$column))
  selected <- nirs4all_rows(dataset, stats::setNames(list(view$value), view$column))
  stopifnot(identical(selected$sample, unlist(view$samples)))
  dataset
}

# Calls of functions, and of members of the objects that they give.
routes$calls <- function(plan, work) {
  recipe <- plan$recipe
  data <- nirs4all_dataset(read_text(plan$data), folds = if (!is.null(plan$folds)) json_of(plan$folds)$folds)
  if (!is.null(recipe$datasets)) data <- rep(list(data), recipe$datasets)
  kept <- list(results = do.call(quietly, c(list(recipe_text(recipe$pipeline), data), recipe$run)))
  argument <- function(value) {
    if (!is.list(value) || !length(value)) return(value)
    if (!is.null(names(value))) return(switch(names(value)[[1L]], kept = kept[[value$kept]], file = file_in(work, value$file),
      input = query_of(plan[[value$input]]), lapply(value, argument)))
    if (!any(vapply(value, is.list, TRUE))) return(cells(value))
    if (any(vapply(value, function(one) is.null(one) || !is.null(names(one)), TRUE))) lapply(value, argument) else matrix_of(value)
  }
  follow <- function(step) {
    if (!is.null(step$call)) return(do.call(get(paste0("nirs4all_", step$call)), lapply(step$args, argument)))
    value <- kept[[step$from]]
    for (link in step$chain) {
      member <- do.call(`$`, list(value, link$name))
      # The conditions of a filter are arguments of their own.
      given <- lapply(c(link$args[names(link$args) != "conditions"], link$args$conditions), argument)
      value <- if (is.null(link$args)) member else do.call(member, given)
    }
    value
  }
  answers <- list()
  for (step in recipe$steps) {
    value <- if (isTRUE(step$refusal)) tryCatch({follow(step); "accepted"}, error = conditionMessage) else follow(step)
    if (!is.null(step$keep)) kept[[step$keep]] <- value
    if (!is.null(step$answer)) answers[step$answer] <- list(
      if (inherits(value, "nirs4all_predictions")) predictions_of(value) else
        if (inherits(value, "nirs4all_results")) results_of(value, plan$columns) else
          if (is.data.frame(value)) columns_of(value) else
            if (length(step$chain) && identical(step$chain[[length(step$chain)]]$result, "List")) I(value) else value)
  }
  list(fit = answers)
}

routes$archive <- function(plan, work) {
  # Each operation answers or refuses.
  operations <- list(
    open = function() switch(plan$kind, host = owner(nirs4all_inspect_n4a(plan$file)), workspace = stored(plan$file, plan),
                             results_of(nirs4all_open_results(plan$file), plan$columns)),
    predict = function() predictions_of(nirs4all_predict(if (plan$kind == "results") nirs4all_open_results(plan$file)$best else nirs4all_load_model(plan$file),
                                                         query_of(plan$query))))
  names <- unlist(plan$operations)
  list(fit = lapply(stats::setNames(names, names), function(name) tryCatch(list(status = "ok", value = operations[[name]]()),
    error = function(error) list(status = "refused", message = conditionMessage(error)))))
}

routes$`dataset-calls` <- function(plan, work) {
  recipe <- plan$recipe
  given <- recipe$dataset
  data <- nirs4all_dataset(matrix_of(given$X), unlist(given$y), unlist(given$sample_ids), wavelengths = unlist(given$wavelengths))
  answers <- list()
  for (step in recipe$steps) {
    args <- step$args
    if (!is.null(args$X)) args$X <- matrix_of(args$X)
    if (!is.null(args$values)) args$values <- cells(args$values)
    if (step$call == "chart") args$dataset <- data
    if (step$first == "data") args$data <- data
    if (step$first == "datasets") args$datasets <- list(data)
    value <- do.call(get(paste0("nirs4all_", step$call)), args)
    if (is.null(step$answer)) {
      data <- value
      next
    }
    if (is.data.frame(value)) {
      if (!is.null(value$position)) value$position <- value$position - 1L
      value <- columns_of(value)
    }
    if (step$result == "Datasets") value <- nirs4all_x(value[[1L]])
    if (step$result == "Variants") value <- lapply(value, function(plan) lapply(plan$choices, `[[`, "value"))
    if (!is.null(step$fields)) value <- value[unlist(step$fields)]
    answers[step$answer] <- list(value)
  }
  list(fit = answers, replay = quietly(recipe_text(recipe$pipeline), data)$best$score("cv.rmse"))
}

routes$`dataset-records` <- function(plan, work) {
  recipe <- plan$recipe
  replay <- list()
  records <- list()
  for (name in names(recipe$cases)) {
    case <- recipe$cases[[name]]
    data <- tryCatch(case_dataset(plan, case), error = conditionMessage)
    if (is.character(data)) {
      records[[name]] <- list(refusal = data)
      next
    }
    if (!is.null(case$metadata)) data <- nirs4all_add_metadata(data, lapply(case$metadata, unlist))
    if (!is.null(case$declare)) data <- nirs4all_declare(data, case$declare)
    if (isTRUE(case$append)) {
      more <- recipe$append
      data <- nirs4all_add_samples(data, matrix_of(more$x), list(partition = "test"), feature_names = unlist(more$feature_names))
      data <- nirs4all_add_targets(data, data.frame(b = unlist(more$b), a = unlist(more$a)))
    }
    records[[name]] <- raw(data$record)
    if ("run" %in% plan$operations) {
      rows <- if (isTRUE(case$train_file)) nirs4all_dataset(plan$data) else nirs4all_dataset(matrix_of(recipe$train$x), matrix_of(recipe$train$y))
      results <- quietly(recipe$pipeline, rows, test_data = data)
      search <- quietly(recipe$pipeline[-1L], rows, tuning = c(recipe$tuning, list(score_data = data)))
      calibration <- nirs4all_calibrate(results, data, coverages = .5)
      report <- nirs4all_robustness(results, data)
      replay[[name]] <- c(results$best$score("test.rmse"), search$searches$score, calibration$calibrators[[1L]][["[]"]]$radii[[1L]]$value,
                          report$reference$metrics[[1L]]$metrics$rmse)
    }
  }
  list(fit = records, replay = if (length(replay)) replay)
}

case_dataset <- function(plan, case) {
  if (isTRUE(case$files)) return(nirs4all_dataset(plan$query))
  recipe <- plan$recipe
  options <- lapply(case$options, unlist)
  if (!is.null(case$options$metadata)) options$metadata <- lapply(case$options$metadata, unlist)
  if (!is.null(case$options$sample_ids)) options$sample_ids <- case$options$sample_ids
  if (isTRUE(case$factors)) options$metadata <- data.frame(lot = factor(options$metadata$lot))
  if (isTRUE(case$integer64)) options$sample_ids <- bit64::as.integer64(unlist(options$sample_ids))
  x <- matrix_of(recipe$x)
  if (!is.null(case$columns)) x <- stats::setNames(as.data.frame(x), unlist(case$columns))
  if (isTRUE(case$typed)) storage.mode(x) <- "integer"
  y <- if (is.null(case$targets)) matrix_of(recipe$y) else as.data.frame(lapply(case$targets, cells), stringsAsFactors = TRUE)
  do.call(nirs4all_dataset, c(list(x, y), options))
}

# A file of a user: the recipe holds the options.
routes$dataset <- function(plan, work) {
  said <- character()
  table <- withCallingHandlers(do.call(nirs4all_dataset, c(list(plan$data), plan$recipe)), warning = function(warning) {
    said <<- c(said, conditionMessage(warning))
    invokeRestart("muffleWarning")
  })
  list(fit = list(dataset = raw(table$record), warnings = I(said)))
}

routes$columns <- function(plan, work) list(fit = owner(nirs4all_pipeline_columns(recipe_text(plan$recipe$pipeline), plan$recipe$columns)))

routes$importance <- function(plan, work) {
  recipe <- plan$recipe
  data <- nirs4all_dataset(matrix_of(recipe$x), unlist(recipe$y), sample_ids = unlist(recipe$sample_ids))
  results <- quietly(recipe$pipeline, data)
  methods <- unlist(recipe$methods)
  list(fit = lapply(stats::setNames(methods, methods), function(method) nirs4all_explain(results, data, method = method)$values))
}

routes$`workspace-rows` <- function(plan, work) {
  recipe <- plan$recipe
  query <- recipe$query
  train <- lapply(names(recipe$targets), function(name)
    nirs4all_dataset(matrix_of(recipe$x), unlist(recipe$targets[[name]]), unlist(recipe$sample_ids), name = name))
  data <- nirs4all_dataset(matrix_of(query$x), unlist(query$y), sample_ids = unlist(query$sample_ids))
  folder <- file_in(work, "workspace")
  quietly(recipe$pipeline, train, save_artifacts = TRUE, refit = recipe$refit, workspace_path = folder)
  first <- function(model) nirs4all_predict(model, data)$predicted[[1L]]
  fit <- list()
  for (model in as.list(nirs4all_open_workspace(folder)$results()$models)) {
    key <- paste0(model$dataset, model$params$alpha)
    path <- model$export(file_in(work, paste0(key, ".n4a")))
    fit[[key]] <- c(first(model), first(nirs4all_load_model(path)), model$explain(data, method = "exact")$prediction[[1L]][[1L]],
                    model$calibrate(data, coverages = .5)$calibrators[[1L]][["[]"]]$radii[[1L]]$value,
                    model$robustness(data)$reference$metrics[[1L]]$metrics$rmse, first(model$retrain(data, mode = "transfer")))
  }
  list(fit = fit)
}

routes$`workspace-record` <- function(plan, work) {
  folder <- file_in(work, "workspace")
  saved <- nirs4all_command("recipe-read", list(input = plan$data))
  key <- nirs4all_save_workspace_calibrated_result(folder, saved, metadata = plan$recipe$metadata)
  list(fit = owner(nirs4all_load_workspace_calibrated_result(folder, key)))
}

routes$`native-robustness` <- function(plan, work) {
  recipe <- plan$recipe
  calls <- 0L
  model <- if ("callback" %in% plan$operations) function(X, sample_ids) {
    calls <<- calls + 1L
    values <- rep(calls, nrow(X))
    if ("reversed" %in% plan$operations) list(values = values, sample_ids = rev(sample_ids)) else values
  } else quietly(recipe_text(recipe$pipeline), nirs4all_dataset(read_text(plan$data)))
  held <- if (!is.null(plan$calibration)) list(data = read_text(plan$calibration), coverages = unlist(recipe$coverages))
  given <- recipe[intersect(names(recipe), c("mode", "random_state"))]
  list(fit = owner(do.call(nirs4all_robustness, c(list(model, read_text(plan$query_record), recipe$scenarios, slice_by = unlist(recipe$slice_by),
                                                       calibration = held), given))))
}

routes$`conformal-rows` <- function(plan, work) {
  data <- json_of(plan$data)
  options <- plan$recipe
  columns <- function(rows) c(list(y_true = if (!is.null(rows$truth)) matrix_of(rows$truth), y_pred = matrix_of(rows$predictions)),
                              rows[intersect(names(rows), c("sample_ids", "unit_ids", "origin_ids", "groups"))])
  options$coverages <- unlist(options$coverages)
  calibration <- do.call(nirs4all_calibrate_predictions, c(columns(data$calibration), list(augmented = unlist(data$calibration$augmented)), options))
  query <- columns(data$query)
  if (!"conformal_metrics" %in% plan$operations)
    return(list(fit = owner(calibration), replay = owner(do.call(nirs4all_apply_calibration, c(list(calibration), query)))))
  targets <- paste0("y", seq_len(ncol(query$y_pred)))
  colnames(query$y_true) <- targets
  metadata <- lapply(c(stats::setNames(list(query$unit_ids), options$unit), query$groups), unlist)
  given <- nirs4all_predictions(query$y_pred, unlist(query$sample_ids), targets = targets, metadata = metadata)
  prediction <- nirs4all_predict_calibrated(calibration, given)
  metrics <- nirs4all_conformal_metrics(prediction, query$y_true)
  open <- with(prediction$intervals, lower == -Inf & upper == Inf)
  list(fit = owner(calibration), replay = list(unit_coverage = lapply(metrics, `[[`, "unit_coverage"), unbounded = sum(open)))
}

routes$`native-conformal` <- function(plan, work) {
  options <- plan$recipe
  results <- quietly(recipe_text(options$pipeline), nirs4all_dataset(read_text(plan$data)))
  calibration <- results$calibrate(read_text(plan$calibration), coverages = unlist(options$coverages), small_sample_policy = options$small_sample_policy)
  fit <- list(calibration = owner(calibration))
  if ("predict" %in% plan$operations) {
    prediction <- nirs4all_predict_calibrated(calibration, results$predict(query_of(plan$query_record)))
    fit$prediction <- rows_of(prediction)
  }
  if ("metrics" %in% plan$operations) {
    query <- json_of(plan$query)
    fit$metrics <- nirs4all_conformal_metrics(prediction, unlist(query$y))
    fit$reversed_truth_refusal <- tryCatch({
      nirs4all_apply_calibration(calibration, prediction$predicted, prediction$sample_ids, y_true = unlist(query$y), given_ids = rev(unlist(query$sample_ids)))
      "accepted"
    }, error = conditionMessage)
  }
  list(fit = fit)
}

for (id in commandArgs(trailingOnly = TRUE)[-1L]) {
  work <- file.path(output, id)
  plan <- json_of(file.path(work, "plan.json"))
  result <- tryCatch(c(list(status = "ok", message = ""), routes[[plan$route]](plan, work)),
                     error = function(error) list(status = "refused", message = conditionMessage(error)))
  observation <- list(
    schema = "nirs4all.test-observation.v1", scenario = plan$id, host = host,
    versions = list(nirs4all = as.character(utils::packageVersion("nirs4all"))), status = result$status, message = result$message,
    fit = result$fit, replay = result$replay, retrain = result$retrain)
  if (!is.null(plan$dataset_files) && result$status == "ok") observation$dataset <- raw(nirs4all_dataset(plan$dataset_files)$record)
  writeLines(to_json(observation), file.path(work, paste0(host, ".observation.json")), useBytes = TRUE)
}

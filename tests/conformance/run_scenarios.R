# Run the shared nirs4all scenarios through the public R API.
#
#   Rscript run_scenarios.R <output-dir>
#
# Reads each <output-dir>/<id>/plan.json and writes the observation next to it.
# The owner JSON goes into the observation unchanged. Nothing is judged here:
# the verifier of the pack does that. Start it with run.sh.

suppressPackageStartupMessages(library(nirs4all))

host <- "r"
output <- normalizePath(commandArgs(trailingOnly = TRUE)[[1L]])

read_text <- function(path) paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
to_json <- function(value, ...) jsonlite::toJSON(value, auto_unbox = TRUE, digits = I(17), null = "null", ...)
raw <- function(text) structure(text, class = "json")
owner <- function(result) raw(nirs4all_native_json(result))

json_of <- function(path) jsonlite::fromJSON(read_text(path), simplifyVector = FALSE)
methods <- Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH"))
digest <- Sys.getenv("N4M_EXPECTED_LIBRARY_SHA256")
file_in <- function(work, suffix) file.path(work, paste0(host, ".", suffix))

# A JSON null stays a missing cell: unlist() would drop it and shift the row.
cell <- function(value) if (is.null(value)) NA_real_ else as.numeric(value)
matrix_of <- function(document) do.call(rbind, lapply(document$x, function(row) vapply(row, cell, 0)))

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
  retrain <- identical(name, "retrain")
  answer <- function(prediction, model = "null") paste0("{\"model\":", model, ",\"prediction\":", prediction, "}")
  if (plan$kind %in% c("recipe", "canonical")) {
    if (identical(name, "open")) return(owner(nirs4all_inspect_n4a(file)))
    if (identical(plan$kind, "recipe")) {
      members <- file_in(work, "members")
      nirs4all_command("n4a-read", list(archive = file, directory = members, artifact = "recipe"))
      return(portable(json_of(list.files(members, pattern = "^member-", full.names = TRUE)[[1L]]), json_of(plan$data)))
    }
    model <- "null"
    native <- list(methods_library = methods, methods_library_sha256 = digest, expected_archive_sha256 = plan$sha256)
    if (retrain) {
      retrained <- file_in(work, "retrained.n4a")
      model <- owner(nirs4all_command("n4a-retrain", c(native, list(archive = file, input = plan$data, destination = retrained,
        run_id = "run:retrain", container_id = "retrain"))))
      native$expected_archive_sha256 <- jsonlite::fromJSON(model)$archive_sha256
      file <- retrained
    }
    return(answer(owner(nirs4all_command("n4a-predict", c(native, list(archive = file, entrypoint = "predict-external", input = plan$query,
      source_id = "spectra", partition = "test", request_id = "request", run_id = "run:predict")))), model))
  }
  if (identical(name, "open")) {
    if (identical(plan$kind, "host")) return(owner(nirs4all_inspect_n4a(file)))
    if (identical(plan$kind, "experiment")) return(owner(nirs4all_open_experiment(file)))
    if (identical(plan$kind, "workspace")) return(stored(file))
  }
  if (identical(plan$kind, "roles")) {
    fitted <- raw(read_text(file))
    apply_role <- function(...) owner(nirs4all_command("role-apply", list(methods_library = methods), as.character(to_json(list(fitted = fitted, ...), json_verbatim = TRUE))))
    if (identical(name, "open")) return(paste0('{"envelope":', fitted, ',"loaded":', apply_role(), '}'))
    if (retrain) {
      rows <- json_of(plan$data)
      fitted <- owner(nirs4all_command("role-fit", list(methods_library = methods),
          list(recipe = json_of(file)$recipe, sample_ids = rows$sample_ids, x = rows$x, labels = rows$y)))
    }
    query <- json_of(plan$query)
    applied <- jsonlite::fromJSON(apply_role(x = query$x), simplifyVector = FALSE)
    return(to_json(list(sample_ids = query$sample_ids, values = applied$values)))
  }
  model <- if (identical(plan$kind, "workspace")) nirs4all_model(nirs4all_open_workspace(file), plan$run_id) else nirs4all_load_model(file)
  if (identical(name, "open")) return(owner(model))
  if (retrain) model <- nirs4all_retrain(model, read_text(plan$data))
  query <- json_of(plan$query)
  rows <- if (is.null(query$x)) read_text(plan$query) else list(X = matrix_of(query), sample_ids = unlist(query$sample_ids))
  answer(owner(nirs4all_predict(model, rows)), owner(model))
}

# A holdout recipe goes to its own command of Core, as in the other languages.
portable <- function(recipe, dataset) {
  request <- list(schema_version = 1L, definition = recipe)
  request$profile <- nirs4all_command("portable-pipeline-plan", record = request)$profile
  request$dataset <- dataset
  owner(nirs4all_command("portable-pipeline-run", list(methods_library = methods), request))
}

quietly <- function(recipe, dataset, ..., save_artifacts = FALSE) nirs4all_run(recipe, dataset, save_artifacts = save_artifacts, save_charts = FALSE, ...)

# The out-of-fold rows of the selected variant.
cross_validation <- function(result, folds) {
  selected <- nirs4all_results(result, "best")$cv
  rows <- nirs4all_results(result, "query", filters = list(partition = "val", variant_id = selected$variant_id, model_name = selected$model_name))
  names(rows) <- vapply(rows, `[[`, "", "fold_id")
  block <- function(row, ...) list(..., sample_ids = as.list(unlist(row$sample_ids)), values = as.list(as.numeric(row$y_pred)))
  list(folds = lapply(folds, function(fold) block(rows[[fold$fold_id]], fold_id = fold$fold_id)),
       average = block(rows$avg), rmse = rows$avg$val_score)
}

# The routes of a recipe of the user: {"pipeline": [...], "run": options, "retrain": options}, where a list
# of options is for several retrains in a row; and one model on declared folds.
user_run <- function(plan, work) {
  data <- json_of(plan$data)
  folds <- json_of(plan$folds)$folds
  recipe <- plan$recipe
  pipeline <- if (!is.null(recipe$method_id)) list(list(model = nirs4all_operator(paste0("n4m:", recipe$method_id)))) else recipe$pipeline
  if (!is.null(recipe$method_id)) pipeline[[1L]]$model$params <- recipe$params
  rows <- function(data, folds = NULL) nirs4all_dataset(matrix_of(data), vapply(data$y, cell, 0), unlist(data$sample_ids), folds = folds,
    metadata = if (!is.null(data$metadata)) lapply(data$metadata, unlist), aggregate = data$aggregate,
    partition = if (is.null(data$train_rows)) "train" else rep(c("train", "test"), c(data$train_rows, length(data$y) - data$train_rows)))
  splits <- any(vapply(pipeline, function(step) "split" %in% names(step), logical(1)))
  view <- recipe$dataset_view
  if (is.null(view)) {
    dataset <- rows(data, if (!splits) folds)
  } else {
    X <- matrix_of(data)
    colnames(X) <- as.character(unlist(view$bands))
    last <- (nrow(X) - 1L):nrow(X)
    y <- unlist(data$y)
    ids <- unlist(data$sample_ids)
    dataset <- nirs4all_dataset(X[-last, ], y[-last], ids[-last], wavelengths = unlist(view$bands))
    dataset <- nirs4all_add_samples(dataset, X[last, ncol(X):1L], list(sample = ids[last]))
    dataset <- nirs4all_add_targets(dataset, y[last])
    stopifnot(all(nirs4all_x(dataset) == X), all(nirs4all_y(dataset) == y), all(nirs4all_bands(dataset, "nm") == unlist(view$bands)))
    dataset <- nirs4all_add_metadata(dataset, lapply(data$metadata, unlist))
    dataset <- nirs4all_declare(dataset, list(repetition = view$column))
    selected <- nirs4all_rows(dataset, setNames(list(view$value), view$column))
    stopifnot(identical(selected$sample, unlist(view$samples)))
  }
  result <- do.call(quietly, c(list(pipeline, dataset), recipe$run))
  fit <- cross_validation(result, folds)
  replay <- raw("null")
  if ("predict" %in% plan$operations) {
    file <- nirs4all_export(result, file_in(work, "n4a"))
    options <- recipe$retrain
    if (!is.null(names(options))) options <- list(options)
    for (i in seq_along(options)) {
      model <- do.call(nirs4all_retrain, c(list(file, rows(json_of(plan$retrain_data))), options[[i]]))
      file <- nirs4all_export(model, file_in(work, paste0("retrained.", i, ".n4a")))
    }
    query <- json_of(plan$query)
    predicted <- nirs4all_predict(file, matrix_of(query))
    replay <- to_json(list(sample_ids = query$sample_ids, values = as.list(as.numeric(predicted$y_pred))))
  }
  list(fit = to_json(fit), replay = replay)
}

# The dataset, read from the files of the scenario when it has some.
dataset_text <- function(plan) if (is.null(plan$dataset_files)) read_text(plan$data) else nirs4all_dataset(plan$dataset_files)$record

# A file of a user: the recipe holds the options.
user_table <- function(plan) {
  said <- character()
  table <- withCallingHandlers(do.call(nirs4all_dataset, c(list(plan$data), plan$recipe)), warning = function(warning) {
    said <<- c(said, conditionMessage(warning))
    invokeRestart("muffleWarning")
  })
  list(fit = to_json(list(dataset = raw(table$record), warnings = as.list(said)), json_verbatim = TRUE), replay = raw("null"))
}

# What a workspace holds, whichever language wrote it: its catalog, its run and its recipe.
stored <- function(folder) {
  ask <- function(...) nirs4all_workspace(folder, ..., read_only = TRUE)
  catalog <- ask("list")
  to_json(list(catalog = catalog, results = ask("query", run_id = catalog$runs[[1L]]$run_id), recipe = ask("read_recipe", recipe_id = "shared")))
}

dataset_calls <- function(recipe) {
  matrix_rows <- function(rows) do.call(rbind, lapply(rows, unlist))
  dataset <- function(args) {
    args$X <- matrix_rows(args$X)
    args$y <- unlist(args$y)
    args$wavelengths <- unlist(args$wavelengths)
    do.call(nirs4all_dataset, args)
  }
  data <- dataset(recipe$dataset)
  answers <- list()
  for (step in recipe$steps) {
    args <- step$args
    if (!is.null(args$X)) args$X <- matrix_rows(args$X)
    if (!is.null(args$values)) args$values <- unlist(lapply(args$values, function(v) if (is.null(v)) NA else v))
    if (step$call == "chart") args$dataset <- data
    if (step$first == "data") args$data <- data
    if (step$first == "datasets") args$datasets <- list(data)
    if (step$first == "prediction") {
      run <- quietly(as.character(to_json(recipe$pipeline)), data)
      args$prediction <- nirs4all_predict(run, dataset(args$prediction))
    }
    value <- do.call(get(paste0("nirs4all_", step$call)), args)
    if (is.null(step$answer)) {
      data <- value
      next
    }
    if (is.data.frame(value)) {
      value <- as.list(value)
      if (!is.null(value$position)) value$position <- value$position - 1L
    }
    if (step$result == "Datasets") value <- value[[1L]]$dataset$sources[[1L]]$array$values
    if (step$result == "Variants") value <- lapply(value, function(plan) lapply(plan$choices, `[[`, "value"))
    if (!is.null(step$fields)) value <- value[unlist(step$fields)]
    answers[step$answer] <- list(value)
  }
  list(fit = to_json(answers, na = "null"), replay = to_json(nirs4all_results(run, "best")$cv$rank_score))
}

observe <- function(plan, work) {
  if (identical(plan$route, "archive")) return(saved_file(plan, work))
  if (plan$route %in% c("host", "fold-cv")) return(user_run(plan, work))
  if (identical(plan$route, "importance")) {
    recipe <- plan$recipe
    data <- nirs4all_dataset(matrix_of(recipe), unlist(recipe$y), sample_ids = unlist(recipe$sample_ids))
    model <- nirs4all_run(recipe$pipeline, data, save_artifacts = FALSE, save_charts = FALSE)
    fit <- list()
    for (method in recipe$methods) fit[[method]] <- nirs4all_explain(model, data, method = method)$values
    return(list(fit = to_json(fit), replay = raw("null")))
  }
  if (identical(plan$route, "workspace-rows")) {
    recipe <- plan$recipe
    matrix_of <- function(rows) do.call(rbind, lapply(rows, unlist))
    train <- lapply(names(recipe$targets), function(name) nirs4all_dataset(matrix_of(recipe$x), unlist(recipe$targets[[name]]), unlist(recipe$sample_ids), name = name))
    query <- recipe$query
    data <- nirs4all_dataset(matrix_of(query$x), unlist(query$y), sample_ids = unlist(query$sample_ids))
    folder <- file_in(work, "workspace")
    nirs4all_run(recipe$pipeline, train, refit = recipe$refit, workspace_path = folder, save_charts = FALSE)
    space <- nirs4all_open_workspace(folder)
    fit <- list()
    first <- function(m) nirs4all_predict(m, data)$y_pred[[1]]
    for (row in nirs4all_results(space, "top", group_by = "dataset")) {
      model <- nirs4all_model(space, row)
      key <- paste0(row$dataset, row$params$alpha)
      path <- nirs4all_export(model, file_in(work, paste0(key, ".n4a")))
      why <- nirs4all_explain(model, data, method = "exact")
      cal <- nirs4all_calibrate(model, data, coverages = .5)
      report <- nirs4all_robustness(model, data)
      again <- nirs4all_retrain(model, data, mode = "transfer")
      fit[[key]] <- c(first(model), first(nirs4all_load_model(path)), why$prediction[[1]][[1]],
                      cal$calibrators[[1]][["[]"]]$radii[[1]]$value, report$reference$metrics[[1]]$metrics$rmse, first(again))
    }
    return(list(fit = to_json(fit), replay = raw("null")))
  }
  if (identical(plan$route, "workspace-record")) {
    folder <- file_in(work, "workspace")
    saved <- nirs4all_command("recipe-read", list(input = plan$data))
    key <- nirs4all_save_workspace_calibrated_result(folder, saved, metadata = plan$recipe$metadata)
    return(list(fit = owner(nirs4all_load_workspace_calibrated_result(folder, key)), replay = raw("null")))
  }
  if (identical(plan$route, "dataset-calls")) return(dataset_calls(plan$recipe))
  if (identical(plan$route, "dataset-records")) {
    recipe <- plan$recipe
    matrix_of <- function(rows) do.call(rbind, lapply(rows, unlist))
    replay <- list()
    records <- lapply(names(recipe$cases), function(name) {
      case <- recipe$cases[[name]]
      options <- lapply(case$options, unlist)
      if (!is.null(case$options$metadata)) options$metadata <- lapply(case$options$metadata, unlist)
      if (!is.null(case$options$sample_ids)) options$sample_ids <- case$options$sample_ids
      if (isTRUE(case$factors)) options$metadata <- data.frame(lot = factor(options$metadata$lot))
      if (isTRUE(case$integer64)) options$sample_ids <- bit64::as.integer64(unlist(options$sample_ids))
      x <- matrix_of(recipe$x)
      if (!is.null(case$columns)) x <- setNames(as.data.frame(x), unlist(case$columns))
      if (isTRUE(case$typed)) storage.mode(x) <- "integer"
      column <- function(values) unlist(lapply(values, function(v) if (is.null(v)) NA else v))
      y <- if (is.null(case$targets)) matrix_of(recipe$y) else as.data.frame(lapply(case$targets, column), stringsAsFactors = TRUE)
      data <- if (isTRUE(case$files)) nirs4all_dataset(plan$query) else tryCatch(do.call(nirs4all_dataset, c(list(x, y), options)), error = identity)
      if (inherits(data, "error")) return(list(refusal = conditionMessage(data)))
      if (!is.null(case$metadata)) data <- nirs4all_add_metadata(data, lapply(case$metadata, unlist))
      if (!is.null(case$declare)) data <- nirs4all_declare(data, case$declare)
      if (isTRUE(case$append)) {
        more <- recipe$append
        data <- nirs4all_add_samples(data, matrix_of(more$x), list(partition = "test"), feature_names = unlist(more$feature_names))
        data <- nirs4all_add_targets(data, data.frame(b = unlist(more$b), a = unlist(more$a)))
      }
      if ("run" %in% plan$operations) {
        rows <- if (isTRUE(case$train_file)) nirs4all_dataset(plan$data) else nirs4all_dataset(matrix_of(recipe$train$x), matrix_of(recipe$train$y))
        run <- nirs4all_run(recipe$pipeline, rows, test_data = data, save_artifacts = FALSE, save_charts = FALSE)
        search <- nirs4all_run(recipe$pipeline[-1], rows, tuning = c(recipe$tuning, list(score_data = data)), save_artifacts = FALSE, save_charts = FALSE)
        cal <- nirs4all_calibrate(run, data, coverages = .5)
        report <- nirs4all_robustness(run, data)
        replay[[name]] <<- c(nirs4all_results(run, "best")$final$test_score, search$run$searches[[1]]$trials[[1]]$score,
                            cal$calibrators[[1]][["[]"]]$radii[[1]]$value, report$reference$metrics[[1]]$metrics$rmse)
      }
      raw(nirs4all:::.nirs4all_dataset_text(data))
    })
    names(records) <- names(recipe$cases)
    return(list(fit = to_json(records, json_verbatim = TRUE), replay = if (length(replay)) to_json(replay) else raw("null")))
  }
  if (identical(plan$route, "dataset")) return(user_table(plan))
  if (identical(plan$route, "columns"))
    return(list(fit = owner(nirs4all_pipeline_columns(as.character(to_json(plan$recipe$pipeline)), plan$recipe$columns)), replay = raw("null")))
  data_text <- dataset_text(plan)
  operands <- if (!is.null(plan$operands)) json_of(plan$operands)
  query <- if (!is.null(plan$query)) json_of(plan$query)
  none <- raw("null")
  if (identical(plan$route, "portable")) {
    recipe <- plan$recipe
    if (!is.null(plan$recipe_file)) recipe <- nirs4all_command("recipe-read", list(input = plan$recipe_file))
    return(list(fit = portable(recipe, json_of(plan$data)), replay = none))
  }
  if (identical(plan$route, "native-robustness")) {
    recipe <- plan$recipe
    calls <- 0L
    model <- if ("callback" %in% plan$operations) function(X, sample_ids) {
      calls <<- calls + 1L
      values <- rep(calls, nrow(X))
      if ("reversed" %in% plan$operations) list(values = values, sample_ids = rev(sample_ids)) else values
    } else quietly(as.character(to_json(recipe$pipeline)), data_text, save_artifacts = FALSE)
    held <- if (!is.null(plan$calibration)) list(data = read_text(plan$calibration), coverages = unlist(recipe$coverages))
    report <- nirs4all_robustness(model, read_text(plan$query_record), recipe$scenarios, mode = recipe$mode,
                                  slice_by = unlist(recipe$slice_by), calibration = held, random_state = if (is.null(recipe$random_state)) 0 else recipe$random_state)
    return(list(fit = owner(report), replay = none))
  }
  if (identical(plan$route, "conformal-rows")) {
    data <- json_of(plan$data)
    options <- plan$recipe
    values <- function(rows) if (!is.null(rows$truth)) {
      do.call(rbind, lapply(rows$truth, unlist))
    }
    points <- function(rows) do.call(rbind, lapply(rows$predictions, unlist))
    columns <- function(rows) c(list(y_true = values(rows), y_pred = points(rows)),
                                lapply(rows[intersect(names(rows), c("sample_ids", "unit_ids", "origin_ids", "groups"))], identity))
    calibrated <- data$calibration
    calibration <- do.call(nirs4all_calibrate_predictions, c(
      columns(calibrated), list(augmented = unlist(calibrated$augmented)), options[names(options) != "coverages"],
      list(coverages = unlist(options$coverages))))
    if ("conformal_metrics" %in% plan$operations) {
      query <- columns(data$query)
      prediction <- nirs4all_predict_calibrated(calibration, query$y_pred, query$sample_ids, query$unit_ids, query$groups)
      metrics <- nirs4all_conformal_metrics(prediction, query$y_true)
      open <- with(prediction$intervals, lower == -Inf & upper == Inf)
      return(list(fit = owner(calibration), replay = to_json(list(unit_coverage = lapply(metrics, `[[`, "unit_coverage"), unbounded = sum(open)))))
    }
    applied <- do.call(nirs4all_apply_calibration, c(list(calibration), columns(data$query)))
    return(list(fit = owner(calibration), replay = owner(applied)))
  }
  if (identical(plan$route, "native-conformal")) {
    options <- plan$recipe
    model <- quietly(as.character(to_json(options$pipeline)), nirs4all_dataset(data_text), save_artifacts = FALSE)
    archive <- nirs4all_export(model, file_in(work, "n4a"))
    calibrated <- file_in(work, "calibrated.n4a")
    receipt <- nirs4all_calibrate(archive, read_text(plan$calibration), coverages = unlist(options$coverages),
                                  small_sample_policy = options$small_sample_policy, archive = calibrated)
    parts <- c(calibration = owner(receipt))
    if ("predict" %in% plan$operations) {
      prediction <- nirs4all_command("calibrate", list(archive = calibrated, methods_library = methods, run_id = "run:predict"),
                                    record = list(dataset = json_of(plan$query_record)))
      parts["prediction"] <- owner(prediction)
      if ("metrics" %in% plan$operations) {
        metrics <- function(ids) nirs4all_apply_calibration(calibrated, unlist(prediction$predictions), unlist(prediction$sample_ids),
                                                           y_true = unlist(query$y), given_ids = ids)
        ids <- unlist(query$sample_ids)
        parts["metrics"] <- owner(metrics(ids))
        parts["reversed_truth_refusal"] <- to_json(tryCatch({metrics(rev(ids)); "accepted"}, error = conditionMessage))
      }
    }
    fit <- paste0("{", paste0(vapply(names(parts), to_json, ""), ":", parts, collapse = ","), "}")
    return(list(fit = raw(fit), replay = none))
  }
  if ("stale" %in% plan$operations) {
    opened <- nirs4all_create_workspace(file_in(work, "workspace"))
    nirs4all_workspace(opened$path, "save_recipe", recipe_id = "a", pipeline = plan$recipe)
    nirs4all_workspace(opened, "remove_recipe", recipe_id = "a")
  }
  if (!is.null(plan$recipe$datasets)) {
    items <- rep(list(nirs4all_dataset(data_text)), plan$recipe$datasets)
    runs <- do.call(nirs4all_run, c(list(to_json(plan$recipe$pipeline), items, save_artifacts = FALSE), plan$recipe$run))
    if ("models" %in% plan$operations) {
      best <- nirs4all_results(runs, "best")
      keys <- lapply(nirs4all_results(runs, "models"), function(row) row$model_key)
      diagram <- nirs4all_chart("pipeline_diagram", result = runs, dataset = plan$recipe$chart_dataset)
      return(list(fit = owner(runs), replay = to_json(list(keys = keys, test_missing = is.null(best$final$test_score),
                                                        cv = best$cv$rank_score, diagram = diagram))))
    }
    if ("winner" %in% plan$operations) {
      saved <- nirs4all_export(runs, file_in(work, "winner.json"))
      return(list(fit = raw(paste0('{"runs":[', owner(nirs4all_load_model(saved)), ']}')), replay = none))
    }
    return(list(fit = owner(runs), replay = none))
  }
  several <- identical(plan$route, "native-multimodal")
  shared <- "workspace" %in% plan$operations
  if (!several && !plan$route %in% c("native", "native-stack")) stop("unknown route ", plan$route)
  folds <- if (!is.null(plan$folds)) json_of(plan$folds)$folds
  if ("preview" %in% plan$operations) {
    recipe <- as.character(to_json(plan$recipe))
    data <- nirs4all_dataset(data_text)
    preview <- nirs4all_chart("folds", dataset = data, pipeline = recipe)
    return(list(fit = owner(quietly(recipe, data)), replay = owner(preview)))
  }
  model <- if (several) nirs4all_run_multimodal(data_text, to_json(plan$recipe$pipeline), plan$recipe$source_policies) else
    quietly(if (is.null(plan$recipe_file)) as.character(to_json(plan$recipe)) else plan$recipe_file,
            nirs4all_dataset(data_text, folds = folds, operands = operands),
            save_artifacts = shared, workspace_path = if (shared) file_in(work, "workspace"))
  fit <- owner(model)
  if ("second_names" %in% plan$operations) nirs4all_transform(model, data_text, sample_ids = "extra")
  if ("replacement" %in% plan$operations) nirs4all_retrain(model, data_text, new_model = plan$recipe$dsl[[1L]])
  if ("experiment" %in% plan$operations) {
    path <- file_in(work, "experiment")
    nirs4all_save_experiment(model, path)
    model <- nirs4all_load_model(path)
  }
  if ("renamed" %in% plan$operations) {
    path <- file_in(work, "model.json")
    file.rename(nirs4all_export(model, file_in(work, "model.n4a")), path)
    model <- nirs4all_load_model(path)
  }
  if ("extra_field" %in% plan$operations) {
    request <- paste0('{"model":', nirs4all_native_json(model), ',"dataset":', data_text, ',"extra":true}')
    nirs4all_command("retrain", list(methods_library = Sys.getenv("N4M_LIBRARY_PATH"), run_id = "run:again"), request)
  }
  if ("changed_model" %in% plan$operations) {
    saved <- nirs4all_save_experiment(model, file_in(work, "experiment"))
    writeLines("changed", saved$model)
    nirs4all_open_experiment(saved$path)
  }
  if (shared) {
    nirs4all_workspace(file_in(work, "workspace"), "save_recipe", recipe_id = "shared", pipeline = plan$recipe)
    folders <- Sys.glob(file.path(work, "*.workspace"))
    found <- lapply(stats::setNames(folders, sub("[.]workspace$", "", basename(folders))), stored)
    return(list(fit = fit, replay = to_json(found, json_verbatim = TRUE)))
  }
  if ("write" %in% plan$operations) nirs4all_export(model, file_in(work, "n4a"))
  if ("export" %in% plan$operations)
    model <- nirs4all_load_model(nirs4all_export(model, file_in(work, "model.json")))
  retrain <- if ("retrain" %in% plan$operations)
    owner(do.call(nirs4all_retrain, c(list(model, nirs4all_dataset(read_text(plan$retrain_data), operands = operands, folds = folds)), plan$recipe$retrain))) else none
  replay <- if ("predict" %in% plan$operations) owner(nirs4all_predict(model, if (!is.null(plan$query_record)) read_text(plan$query_record) else
    list(X = matrix_of(query), sample_ids = unlist(query$sample_ids), metadata = query$metadata))) else none
  list(fit = fit, replay = replay, retrain = retrain)
}

for (path in sort(Sys.glob(file.path(output, "*", "plan.json")))) {
  plan <- jsonlite::fromJSON(read_text(path), simplifyVector = FALSE)
  work <- dirname(path)
  result <- tryCatch(
    c(list(status = "ok", message = ""), observe(plan, work), dataset = if (!is.null(plan$dataset_files)) dataset_text(plan)),
    error = function(error) list(status = "refused", message = conditionMessage(error), fit = raw("null"),
                                 replay = raw("null"), retrain = raw("null"))
  )
  observation <- paste0(
    "{\"schema\":\"nirs4all.test-observation.v0\",\"scenario\":", to_json(plan$id),
    ",\"host\":", to_json(host),
    ",\"versions\":", to_json(list(nirs4all = as.character(utils::packageVersion("nirs4all")))),
    ",\"status\":", to_json(result$status), ",\"message\":", to_json(result$message),
    ",\"fit\":", result$fit, ",\"replay\":", result$replay,
    ",\"retrain\":", if (is.null(result$retrain)) "null" else result$retrain,
    if (!is.null(result$dataset)) paste0(",\"dataset\":", result$dataset), "}"
  )
  writeLines(observation, file.path(work, paste0(host, ".observation.json")), useBytes = TRUE)
}

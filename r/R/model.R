# The functions on a fitted model. Core predicts, trains again and explains.

#' Write a model to a file, and read it
#'
#' A model with R operators holds R objects. Reading them can run code: open only a file that you trust.
#' @param model The result of [nirs4all_run()], one of its [models][nirs4all_models], or a session.
#' @param path A `.n4a` file.
#' @param contents What goes in the file. `"model"` is the model with its recipe, without any data of the laboratory,
#'   `"results"` adds the scores and the predictions, and `"all"` every part. Or the names of the parts, as
#'   `c("model", "scores")`, or a list of them with their options: `list(model = TRUE, documents = "protocol.pdf")`.
#' @return `nirs4all_export()`: the path. `nirs4all_load_model()`: the [model][nirs4all_models], with its scores when the file has
#'   them.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(300), 30)
#' result <- nirs4all_run(list(list(model = nirs4all_operator("stats::lm"))), list(X = X, y = X[, 1] - X[, 2]))
#' file <- tempfile(fileext = ".n4a")
#' nirs4all_export(result$best, file, contents = "results")
#' nirs4all_load_model(file)$score("cv.rmse")
#' }
#' @export
nirs4all_export <- function(model, path, contents = "model") {
  # The files of a part are a list, also one alone.
  if (!is.null(names(contents))) contents <- lapply(contents, function(part) if (is.character(part)) as.list(part) else part)
  written <- .nirs4all_on_model("export", model, list(contents = if (.nirs4all_is_path(contents)) .nirs4all_quote(contents) else .nirs4all_json(contents)),
                                list(destination = .nirs4all_full_path(path)))
  invisible(if (is.null(written$path)) path else written$path)
}

#' @rdname nirs4all_export
#' @export
nirs4all_load_model <- function(path) .nirs4all_open_model(.nirs4all_place(normalizePath(path, mustWork = TRUE)))

# The new rows of a request in `data`, a matrix with the names of its rows or a dataset, and what the request says of them.
.nirs4all_new_rows <- function(data, sample_ids = NULL) {
  matrix <- is.matrix(data) || is.data.frame(data)
  if (is.list(data) && !is.data.frame(data) && !is.object(data) && all(names(data) %in% c("X", "sample_ids", "metadata")) &&
      (is.matrix(data$X) || is.data.frame(data$X))) matrix <- TRUE else if (matrix) data <- list(X = data)
  if (!matrix || !is.null(sample_ids) && !is.null(data$sample_ids))
    return(list(data = list(.nirs4all_as_dataset(data)), members = list(
      dataset = .nirs4all_frames(1L), sample_ids = .nirs4all_maybe(sample_ids, function(ids) .nirs4all_quote(as.list(ids))))))
  X <- .nirs4all_matrix(data$X)
  ids <- .nirs4all_prediction_ids(X, if (is.null(sample_ids)) data$sample_ids else sample_ids)
  # Core finds the bands of the training data by the names that a dataset has.
  if (!is.null(colnames(X)))
    return(list(data = list(nirs4all_dataset(X, sample_ids = ids, metadata = data$metadata)), members = list(dataset = .nirs4all_frames(1L))))
  columns <- c(if (!is.null(ids)) list(row.name = ids), .nirs4all_metadata_columns(data$metadata))
  list(data = list(.nirs4all_frame_of(columns = columns, arrays = list(x = X))), members = list(x = .nirs4all_frames(1L)))
}

.nirs4all_running <- function(what) list(methods_library = .nirs4all_library(), run_id = .nirs4all_run_id(what))

#' Predict new rows
#' @param model The result of [nirs4all_run()], one of its [models][nirs4all_models], a session, or the path of a `.n4a` file. Also a
#'   trained model of another program: an `.onnx` or `.rds` file, or [nirs4all_trained()].
#' @param data The new rows: a matrix, `list(X = X, sample_ids = ids, metadata = columns)`, or a dataset as in
#'   [nirs4all_run()]. Several sources need a dataset. A dataset with measured values gives the scores too. Columns with names are matched to those of
#'   the training data, in any order. A matrix without column names or a file without a header is read by position.
#'   Default names V1 through Vn match reordered column numbers in the training by number. After training
#'   without names, a complete set of column numbers in any order also matches by number.
#'   For a portable neural archive, use a list with `profile = "onnx-neural-regression@1"`,
#'   `X`, `feature_names` in physical order, `input_representation` and `sample_ids`.
#'   This and `.onnx` files need `ORT_DYLIB_PATH`, the absolute path of the library of ONNX Runtime.
#' @param sample_ids The names of the rows of a matrix. By default those of the metadata column `sample_id`, or else
#'   `predict:1`, `predict:2`..., and `s0`, `s1`... for a matrix with names of columns.
#' @param predictor What predicts: `"refit"`, the final model, or from the models of the folds `"average"`, `"weighted_average"` or the name of a
#'   fold. The folds need `keep_models = "all"` in [nirs4all_run()].
#' @return The [predictions][nirs4all_predictions]: `predicted`, `probabilities` and the other fields. New rows with measured values
#'   have scores too.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(300), 30)
#' y <- X[, 1] - X[, 2]
#' result <- nirs4all_run(list(list(model = nirs4all_operator("stats::lm"))), list(X = X, y = y))
#' model <- tempfile(fileext = ".n4a")
#' nirs4all_export(result, model)
#' nirs4all_predict(model, X)$predicted
#' }
#' @export
nirs4all_predict <- function(model, data, sample_ids = NULL, predictor = NULL) {
  profile <- if (is.list(data)) data[["profile"]]
  if (is.character(profile) && length(profile) == 1L && isTRUE(startsWith(profile, "onnx-neural-regression@"))) {
    if (!identical(profile, "onnx-neural-regression@1")) stop("unsupported neural prediction profile", call. = FALSE)
    required <- c("profile", "X", "feature_names", "input_representation")
    if (!setequal(names(data), c(required, if (is.null(sample_ids)) "sample_ids")) || anyDuplicated(names(data)))
      stop("give X, feature_names, input_representation and sample_ids exactly once", call. = FALSE)
    X <- .nirs4all_matrix(data$X)
    if (!is.null(colnames(X)) && !identical(colnames(X), as.character(data$feature_names)))
      stop("feature_names must match the input columns in order", call. = FALSE)
    if (is.null(sample_ids)) sample_ids <- data$sample_ids
    result <- .nirs4all_call("onnx-neural-predict", record = list(
      archive = .nirs4all_full_path(model), values = unname(X), sample_ids = .nirs4all_names(sample_ids),
      feature_names = .nirs4all_names(data$feature_names), input_representation = data$input_representation))
    return(nirs4all_predictions(.nirs4all_bound(result$values), unlist(result$sample_ids), targets = unlist(result$target_names)))
  }
  if (.nirs4all_is_trained_file(model)) model <- nirs4all_trained(model)
  if (inherits(model, "nirs4all_trained") && !is.null(predictor)) stop("`predictor` is for a model of nirs4all_run()", call. = FALSE)
  if (inherits(model, "nirs4all_trained")) return(.nirs4all_predict_trained(model, data, sample_ids))
  folder <- .nirs4all_temporary()
  rows <- .nirs4all_new_rows(data, sample_ids)
  .nirs4all_on_model("predict", model, c(rows$members, list(predictor = .nirs4all_maybe(predictor, .nirs4all_quote))),
                     c(.nirs4all_running("predict"), destination = folder$path), rows$data)
  .nirs4all_new_predictions(folder)
}

.nirs4all_bound <- function(rows) {
  rows <- lapply(rows, function(row) unlist(lapply(row, function(cell) if (is.null(cell)) NA else cell)))
  if (length(rows) && all(lengths(rows) == 1L)) unlist(rows) else do.call(rbind, rows)
}

.nirs4all_result_numbers <- function(values) vapply(values, function(value) if (is.null(value)) NA_real_ else as.numeric(value), 0)

#' New rows after the fitted steps of a model
#'
#' The rows are those that a prediction of the model makes: nothing is fitted.
#' @param model The result of [nirs4all_run()], one of its [models][nirs4all_models], a session, or the path of a `.n4a` file.
#' @param data The new rows, as in [nirs4all_predict()].
#' @param step The name of a step, as `"snv"`: the field `steps` of the [model][nirs4all_models] lists them. Or its `node`. By default
#'   the rows as the model reads them.
#' @inheritParams nirs4all_predict
#' @return A list with one table for each place that the rows come from: one for a plain recipe, one for each model of a
#'   stack, and one for each branch that has the step. `values` is a matrix with the names of the rows and those of the columns. `node`,
#'   `name` and `branch` say where the rows come from, and `sources` has the names and the positions of the columns of each source.
#' @examples
#' \dontrun{
#' X <- matrix(rnorm(300), 30)
#' recipe <- list(n4m::n4m_snv(), list(model = n4m::n4m_pls_regression(n_components = 2L)))
#' result <- nirs4all_run(recipe, list(X = X, y = X[, 1]))
#' nirs4all_transform(result, X[1:3, ], "snv")[[1]]$values
#' }
#' @export
nirs4all_transform <- function(model, data, step = NULL, sample_ids = NULL) {
  rows <- .nirs4all_new_rows(data, sample_ids)
  answer <- .nirs4all_on_model("transform", model, c(rows$members, list(step = .nirs4all_maybe(step, .nirs4all_quote))),
                               .nirs4all_running("transform"), rows$data)
  lapply(answer$tables, function(table) {
    names <- unlist(lapply(table$sources, function(source) {
      names <- if (length(source$feature_names)) source$feature_names else rep(list(NULL), source$columns)
      vapply(names, function(name) if (is.null(name)) "" else name, "")
    }))
    table$sample_ids <- as.character(unlist(table$sample_ids))
    table$values <- matrix(.nirs4all_result_numbers(unlist(table$values, recursive = FALSE)), length(table$sample_ids), byrow = TRUE,
                           dimnames = list(table$sample_ids, if (any(nzchar(names))) names))
    table$sources <- lapply(table$sources, function(source) {
      for (part in c("feature_names", "coordinates")) source[part] <- list(unlist(source[[part]]))
      source
    })
    table
  })
}

#' Train a model again on new data
#' @param source The result of [nirs4all_run()], one of its [models][nirs4all_models], a session, or the path of a `.n4a` file.
#' @param data The new data, with its target. Full training uses its folds, repetition and aggregate settings.
#' @param mode `"full"` trains the whole recipe again, with its variants and its search: another variant can win. `"model"` trains the steps
#'   and the parameters of this model alone, on the same folds. `"transfer"` keeps the fitted steps before the model and
#'   fits the last model once on all the rows, without scores.
#' @param new_model Another model for a transfer, as a step.
#' @param random_state The seed of a training with folds. By default the one of the recipe.
#' @return The [results][nirs4all_results]. After a transfer, or for a recipe without folds, a [model][nirs4all_models].
#' @export
nirs4all_retrain <- function(source, data, mode = "full", new_model = NULL, random_state = NULL) {
  data <- .nirs4all_as_dataset(data)
  members <- list(dataset = .nirs4all_frames(1L), operands = .subset2(data, "operands"), mode = .nirs4all_quote(mode),
    new_model = if (!is.null(new_model)) .nirs4all_json(.nirs4all_write(new_model, "model")), random_state = .nirs4all_maybe(random_state))
  # A training with folds writes a folder there, and a transfer a file.
  written <- .nirs4all_temporary(".n4a")
  answer <- .nirs4all_on_model("retrain", source, members, c(.nirs4all_running("retrain"), destination = written$path), list(data))
  place <- .nirs4all_place(own = list(written))
  made <- if (is.null(answer$results)) .nirs4all_open_model(place) else .nirs4all_results(place)
  if (inherits(source, "nirs4all_session")) source$model <- made
  made
}

#' How much each column moves the predictions
#'
#' Row explanations follow the whole recipe back to the columns of the data you give. Nothing is
#' fitted, and no target is read.
#' @param model The result of [nirs4all_run()], one of its [models][nirs4all_models], a session, or the path of a `.n4a` file.
#' @param data The rows to explain, as in [nirs4all_predict()].
#' @param method `"auto"`, `"linear"` (affine steps), `"permutation"`, `"kernel"`, `"exact"`, `"lime"` or `"occlusion"`. For one native regressor use `"vip"` (all targets), `"selectivity_ratio"` or `"coefficients"`.
#' @param n_background Number of background rows.
#' @param background_indices,sample_indices Background and explained rows, from zero.
#' @param output Target or class name or index, from zero.
#' @param feature_names Column names.
#' @param group_width,group_ranges Width or ranges of column groups, from zero with the end excluded.
#' @param baseline One of `"background"`, `"mean"` or `"interpolate"`.
#' @param n_permutations,n_coalitions Numbers of permutations and coalitions to draw.
#' @param lime_kernel_width,lime_ridge Width and penalty of the local regression.
#' @param random_state Seed of the draws.
#' @param engine The explainer library, by default `"n4m"`.
#' @param include_rows Keep the input rows, which the charts `beeswarm`, `waterfall` and `spectral` of rows draw.
#' @param sample_ids Names of the rows of a matrix.
#' @param visualizations Names of the charts to return in `visualizations`: `spectral`, `beeswarm` or `waterfall`.
#' @param bin_size,bin_stride,bin_aggregation,max_display One value or a named list by chart.
#'   A waterfall uses disjoint sums and ignores a shared stride or aggregation.
#' @return Row explanations have `attributions` and `expected_value`. A fitted profile gives `values` and supports only the spectral chart. Affine slopes use measured bands. Other profiles use model inputs. Groups give mean absolute values. Infinite ratios are described in `settings`.
#' @export
nirs4all_explain <- function(model, data, method = "auto", n_background = 100, background_indices = NULL, sample_indices = NULL,
                             output = NULL, feature_names = NULL, group_width = NULL, group_ranges = NULL, baseline = "background",
                             n_permutations = NULL, n_coalitions = NULL, lime_kernel_width = NULL, lime_ridge = NULL,
                             random_state = NULL, engine = "n4m", include_rows = FALSE, sample_ids = NULL,
                             visualizations = NULL, bin_size = NULL, bin_stride = NULL, bin_aggregation = NULL, max_display = NULL) {
  keys <- setdiff(names(formals()), c("model", "data", "sample_ids"))
  options <- Filter(Negate(is.null), mget(keys, inherits = FALSE))
  for (name in intersect(c("sample_indices", "background_indices", "feature_names", "group_ranges", "visualizations"), names(options)))
    options[[name]] <- as.list(options[[name]])
  rows <- .nirs4all_new_rows(data, sample_ids)
  .nirs4all_on_model("explain", model, c(rows$members, list(options = .nirs4all_json(options))), .nirs4all_running("explain"), rows$data)
}

#' Compare new data with the training of a model
#' @param object The result of [nirs4all_run()], one of its [models][nirs4all_models], or the path of a `.n4a` file. For
#'   `nirs4all_training_columns()`, also the dataset of the training.
#' @param data The new dataset.
#' @return `nirs4all_trained_on()`: whether the run trained on this dataset. `nirs4all_training_columns()`: for each source, the
#'   columns of the new data that hold the bands of the training.
#' @export
nirs4all_trained_on <- function(object, data)
  .nirs4all_on_model("trained_on", object, list(dataset = .nirs4all_frames(1L)), data = list(.nirs4all_as_dataset(data)))$trained_on

#' @rdname nirs4all_trained_on
#' @export
nirs4all_training_columns <- function(object, data) {
  data <- list(.nirs4all_as_dataset(data))
  frames <- .nirs4all_frames(2L)
  fitted <- inherits(object, c("nirs4all_object", "nirs4all_session")) || is.raw(object) || .nirs4all_is_path(object) && .nirs4all_format(object) == "n4a"
  answer <- if (fitted) .nirs4all_on_model("training_columns", object, list(given = frames[[1L]]), data = data) else
    .nirs4all_warn(.nirs4all_call("training_columns", record = .nirs4all_object(given = frames[[1L]], trained = frames[[2L]]),
                                  data = c(data, list(.nirs4all_as_dataset(object)))))
  lapply(answer$columns, function(columns) as.integer(unlist(columns)) + 1L)
}

#' What a .n4a file holds
#' @param path The file.
#' @return Its format, its members and the parts of its model. No model is loaded.
#' @export
nirs4all_inspect_n4a <- function(path) .nirs4all_call("inspect_n4a", list(archive = normalizePath(path, mustWork = TRUE)))

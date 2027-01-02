# What the objects of the results have in common. An object is a list with one environment, which has its fields and its
# methods. A field is a function without arguments: `$` calls it once and keeps its value.

.nirs4all_new <- function(kind, fields, methods, ...) {
  own <- list2env(list(..., fields = fields, methods = methods, known = new.env(parent = emptyenv())), parent = emptyenv())
  structure(list(own), class = c(paste0("nirs4all_", kind), "nirs4all_object"))
}

.nirs4all_own <- function(object) .subset2(object, 1L)

#' @export
`$.nirs4all_object` <- function(x, name) {
  own <- .nirs4all_own(x)
  if (!is.null(own$methods[[name]])) return(own$methods[[name]])
  if (is.null(own$fields[[name]])) stop("there is no `", name, "` here. There are ", paste(names(x), collapse = ", "), call. = FALSE)
  if (!exists(name, envir = own$known, inherits = FALSE)) assign(name, own$fields[[name]](), envir = own$known)
  get(name, envir = own$known, inherits = FALSE)
}

#' @export
names.nirs4all_object <- function(x) c(names(.nirs4all_own(x)$fields), names(.nirs4all_own(x)$methods))

#' @export
format.nirs4all_object <- function(x, ...) x$text()

#' @export
print.nirs4all_object <- function(x, ...) {
  cat(format(x), "\n", sep = "")
  invisible(x)
}

# Where results are ----------------------------------------------------------------------------

# A temporary folder or file, which goes when nothing uses it. `users` counts the results that `close()` has to close.
.nirs4all_temporary <- function(suffix = "") {
  folder <- new.env(parent = emptyenv())
  folder$path <- tempfile("nirs4all-results-", fileext = suffix)
  folder$users <- 0L
  reg.finalizer(folder, function(folder) unlink(folder$path, recursive = TRUE))
  folder
}

# Folders of results and model files, `given` by the user or temporary in `own`, or runs of a workspace.
.nirs4all_place <- function(given = character(), own = list(), workspace = NULL, filter = NULL, pins = NULL, saved = NULL)
  list(paths = c(given, vapply(own, `[[`, "", "path")), given = given, own = own, workspace = workspace, filter = filter, pins = pins, saved = saved,
       made = new.env(parent = emptyenv()))

# These places in the request of a command.
.nirs4all_sources_of <- function(place)
  c(list(results = as.list(place$paths)), Filter(Negate(is.null), list(workspace = place$workspace, filter = place$filter, pins = place$pins, saved_predictions = place$saved)))

# The question `ask` on the models that the operations `select` keep. With `predictions`, it is about these predictions.
.nirs4all_ask <- function(place, ask, select = list(), predictions = NULL) {
  question <- list(select = select, ask = ask)
  question$predictions <- predictions
  # Only some answers need the library of Methods.
  .nirs4all_call("ask", list(methods_library = .nirs4all_library(needed = FALSE)), c(.nirs4all_sources_of(place), list(question = question)))
}

# The conditions and the options of a user: a vector with names is a record. One that is NULL stays, as "none".
.nirs4all_record <- function(given) {
  if (!is.list(given) && !is.null(names(given))) given <- as.list(given)
  if (!is.list(given)) return(if (is.factor(given)) as.character(given) else .nirs4all_whole(given))
  if (length(given)) lapply(given, .nirs4all_record) else .nirs4all_empty()
}

.nirs4all_table <- function(answer, number = 1L) {
  table <- answer$tables[[number]]
  if (!is.null(table$positions)) table$positions <- table$positions + 1L
  table
}

# The fields that have the same name in an object and in the record of Core. A list of single values is a vector.
.nirs4all_described <- function(record, names) {
  field <- function(name) function() {
    value <- record[[name]]
    plain <- is.list(value) && is.null(names(value)) && all(vapply(value, function(one) is.atomic(one) && length(one) == 1L, TRUE))
    if (plain) unlist(value) else value
  }
  stats::setNames(lapply(names, field), names)
}

.nirs4all_score_of <- function(ask, score, partition = NULL) {
  own <- !is.null(score) && !is.character(score)
  found <- ask(.nirs4all_given(what = "score", score = if (!own) score, metric = if (own) .nirs4all_metric(score), partition = partition))$record
  .nirs4all_say(found$reason)
  if (is.null(found$value)) NA_real_ else as.numeric(found$value)
}

# A chart as its description, or the picture in `file`.
.nirs4all_chart_of <- function(ask, name, file, options) {
  if (!is.null(options$renderer)) options$renderer <- .nirs4all_write(options$renderer, "renderer")
  asked <- list(what = "chart", name = name, options = .nirs4all_record(options))
  if (is.null(file)) return(ask(asked)$record)
  .nirs4all_write_answer(ask(c(asked, format = .nirs4all_format(file))), file)
}

.nirs4all_format <- function(path) tolower(tools::file_ext(path))

.nirs4all_write_answer <- function(answer, path) {
  writeBin(answer$files[[1L]], path.expand(path))
  invisible(path)
}

# The model of a command ------------------------------------------------------------------------

# One folder or file with all these results. The one of several places, or of a workspace, is written once.
.nirs4all_together <- function(place) {
  if (length(place$paths) == 1L && is.null(place$workspace)) return(list(path = place$paths, kept = place$own))
  if (is.null(place$made$together)) {
    folder <- .nirs4all_temporary()
    .nirs4all_call("save", list(destination = folder$path), .nirs4all_sources_of(place))
    place$made$together <- folder
  }
  list(path = place$made$together$path, kept = place$made$together)
}

# The same results in folders alone.
.nirs4all_on_disk <- function(place) {
  if (is.null(place$workspace)) return(place)
  .nirs4all_place(own = list(.nirs4all_together(place)$kept))
}

# The options of a command for a model: where it is, and its id there. Core reads that of a workspace in the state that the user
# saw. `kept` holds a temporary folder until the command ends.
.nirs4all_archive <- function(place, id) {
  if (!length(place$paths))
    return(list(archive = place$workspace, model = id, at_revision = place$pins$at_revision, workspace_id = place$pins$expected_workspace_id))
  found <- .nirs4all_together(place)
  list(archive = found$path, model = id, kept = found$kept)
}

# What a user gives as a model: results, one model, a session, or a file with its path or its bytes.
.nirs4all_model_at <- function(model) {
  if (inherits(model, "nirs4all_session")) {
    if (is.null(model$model)) stop("this session has no model yet: call session$run(dataset)", call. = FALSE)
    model <- model$model
  }
  if (inherits(model, c("nirs4all_results", "nirs4all_model"))) return(.nirs4all_own(model)$at())
  if (is.raw(model)) {
    file <- .nirs4all_temporary(".n4a")
    writeBin(model, file$path)
    return(list(archive = file$path, kept = file))
  }
  if (.nirs4all_is_path(model)) return(list(archive = normalizePath(model, mustWork = TRUE)))
  stop("the model is a result of nirs4all_run(), one of its models, a session, or the path of a .n4a file", call. = FALSE)
}

# Call a command on a model. `members` are the JSON texts of its request, when it has one, and `data` the datasets beside it.
.nirs4all_on_model <- function(command, model, members = list(), options = list(), data = NULL) {
  at <- .nirs4all_model_at(model)
  .nirs4all_warn(.nirs4all_call(command, c(options, at[setdiff(names(at), "kept")]), if (length(members)) do.call(.nirs4all_object, members), data = data))
}

# The methods that a model and the results have together. `self` gives the object.
.nirs4all_model_methods <- function(self) list(
  predict = function(data, sample_ids = NULL, predictor = NULL) nirs4all_predict(self(), data, sample_ids, predictor),
  transform = function(data, step = NULL, sample_ids = NULL) nirs4all_transform(self(), data, step, sample_ids),
  explain = function(data, ...) nirs4all_explain(self(), data, ...),
  retrain = function(data, mode = "full", new_model = NULL, random_state = NULL) nirs4all_retrain(self(), data, mode, new_model, random_state),
  calibrate = function(data, ...) nirs4all_calibrate(self(), data, ...),
  robustness = function(data, scenarios = list(), ...) nirs4all_robustness(self(), data, scenarios, ...),
  export = function(path, contents = "model") nirs4all_export(self(), path, contents),
  export_model = function(path, fold = NULL) .nirs4all_export_fitted(self(), path, fold))

# The fitted model alone. Core gives the bytes that the host of its library made, which for R are those of `serialize()`.
.nirs4all_export_fitted <- function(model, path, fold) {
  file <- .nirs4all_temporary()
  .nirs4all_on_model("export_model", model, options = list(destination = file$path, fold = fold))
  bytes <- readBin(file$path, "raw", file.size(file$path))
  of_r <- identical(bytes[1:2], charToRaw("X\n"))
  if (of_r != (.nirs4all_format(path) == "rds"))
    stop(if (of_r) "write a model of an R library in a `.rds` file" else "a `.rds` file is for a model of an R library: name the file of its own library", call. = FALSE)
  if (!of_r) writeBin(bytes, path.expand(path)) else {
    fitted <- unserialize(bytes)$state
    saveRDS(if (inherits(fitted, "nirs4all_trained")) fitted$object else fitted, path)
  }
  invisible(path)
}

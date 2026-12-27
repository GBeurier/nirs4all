# A recipe of R in the language of DAG-ML. Core reads it: nothing is interpreted here.

.nirs4all_schema <- "dag-ml.pipeline-dsl.v1"

# The text of a recipe, for a run. A record that names its schema, or that has `candidates` or
# `bases`, is complete, and its text goes unchanged.
.nirs4all_recipe <- function(recipe, name = "", random_state = NULL, refit = TRUE, selection = NULL, tuning = NULL) {
  if (.nirs4all_is_path(recipe)) {
    text <- .nirs4all_recipe_text(recipe)
    recipe <- .nirs4all_decode(text)
    if (.nirs4all_is_complete(recipe)) {
      .nirs4all_no_options(name, random_state, refit, selection, tuning)
      return(structure(text, stack = !is.null(recipe$bases)))
    }
  }
  if (.nirs4all_is_complete(recipe)) {
    .nirs4all_no_options(name, random_state, refit, selection, tuning)
    return(structure(.nirs4all_write_recipe(recipe), stack = !is.null(recipe$bases)))
  }
  root <- list()
  if (!is.null(names(recipe)) && !.nirs4all_is_step(recipe)) {
    if (sum(c("pipeline", "steps") %in% names(recipe)) != 1L)
      stop("a recipe is a list of steps, or has this list under `pipeline`", call. = FALSE)
    root <- recipe[setdiff(names(recipe), c("pipeline", "steps", "name", "_comment"))]
    recipe <- if (is.null(recipe$pipeline)) recipe$steps else recipe$pipeline
  } else if (.nirs4all_is_step(recipe)) recipe <- list(recipe)
  if (is.null(random_state)) random_state <- root$random_state
  if (is.null(selection)) selection <- root$selection
  root <- root[setdiff(names(root), c("random_state", "selection"))]
  if (nzchar(name)) root$id <- name
  if (!is.null(random_state)) root$root_seed <- random_state
  record <- list(schema = .nirs4all_schema, dsl = c(root, list(pipeline = Filter(Negate(is.null), unname(recipe)))),
                 refit = if (is.null(refit)) FALSE else refit)
  record$selection <- selection
  record$tuning <- tuning
  structure(.nirs4all_write_recipe(record), stack = FALSE)
}

.nirs4all_no_options <- function(name, random_state, refit, selection, tuning) {
  if (nzchar(name) || !is.null(random_state) || !isTRUE(refit) || !is.null(selection) || !is.null(tuning))
    stop("this recipe names its schema, so it holds its own name, seed, refit, selection and tuning: write them in it", call. = FALSE)
}

.nirs4all_is_complete <- function(recipe) is.list(recipe) && !is.data.frame(recipe) &&
  (!is.null(recipe[["schema"]]) || !is.null(recipe[["candidates"]]) || !is.null(recipe[["bases"]]))

.nirs4all_recipe_text <- function(recipe) {
  if (grepl("^\\s*[[{]", recipe)) return(recipe)
  if (!file.exists(recipe)) stop("there is no recipe file `", recipe, "`", call. = FALSE)
  if (grepl("\\.json$", recipe, ignore.case = TRUE)) .nirs4all_read_text(recipe) else
    nirs4all_native_json(.nirs4all_call("recipe-read", list(input = .nirs4all_full_path(recipe))))
}

# One step by itself: an object of R, of n4m or of nirs4all_operator(), or a list with its class.
.nirs4all_is_step <- function(value) .nirs4all_is_object(value) ||
  is.list(value) && (inherits(value, "nirs4all_operator") || !is.null(value[["method_id"]]) || !is.null(value[["class"]]))

.nirs4all_write_recipe <- function(record) {
  written <- .nirs4all_write(record)
  if (is.null(record$dsl)) written <- .nirs4all_role_steps(written)
  .nirs4all_json(written)
}

# The same recipe without R objects. A model that stands alone in a list of steps goes under `model`, and folds under `split`.
.nirs4all_write <- function(value, under = "") {
  if (.nirs4all_is_object(value)) {
    kind <- if (under == "model") "model" else .nirs4all_kind(value)
    step <- .nirs4all_save_object(value, kind)
    place <- c(model = "model", splitter = "split")[kind]
    return(if (is.na(place) || under == place) step else stats::setNames(list(step), place))
  }
  if (inherits(value, "nirs4all_operator"))
    return(list(class = value$class, params = .nirs4all_params(value$params)))
  if (is.list(value) && is.character(value[["method_id"]]) && is.null(value[["role"]]))
    return(list(class = paste0("n4m:", value$method_id), params = .nirs4all_params(value$params)))
  if (inherits(value, "integer64")) return(.nirs4all_numbers(value, "a parameter"))
  if (is.factor(value)) return(as.character(value))
  if (is.numeric(value) && any(abs(value) >= 2^53 & abs(value) < 1e17, na.rm = TRUE))
    stop("the recipe contains an integer of 2^53 or more, which R rounds; give the recipe as JSON text to keep it", call. = FALSE)
  if (!is.list(value)) return(if (is.object(value)) as.vector(value) else value)
  names <- names(value)
  written <- lapply(seq_along(value), function(i)
    .nirs4all_write(value[[i]], if (is.null(names) || !names[i] %in% c("model", "new_model", "base", "learner", "split")) under else
      if (names[i] == "split") "split" else "model"))
  if (!is.null(names)) {
    names(written) <- names
    if ("params" %in% names) written$params <- .nirs4all_params(written$params)
  }
  written
}

# The parameters of a step are an object, also without any. One that is NULL keeps its default.
.nirs4all_params <- function(params) {
  params <- lapply(params[!vapply(params, is.null, logical(1))], .nirs4all_write)
  if (length(params)) params else .nirs4all_empty()
}

# The parts of a recipe with candidates that are objects of JSON even when they are empty.
.nirs4all_role_steps <- function(record) {
  object <- function(value) if (length(value)) value else .nirs4all_empty()
  step <- function(value) {
    value$params <- object(value$params)
    value
  }
  for (part in intersect(names(record), c("steps", "bases"))) record[[part]] <- lapply(record[[part]], step)
  if (!is.null(record$candidates)) record$candidates <- lapply(record$candidates, object)
  record
}

#' The variants of a recipe
#'
#' `nirs4all_generate_variants()` gives the values of the generators `_or_`, `_range_` and the others. The
#' variants of [nirs4all_expand_recipe()] are the pipelines of a run, in their order, with the warnings of Core.
#' @param recipe A recipe, as in [nirs4all_run()], or a part of one with generators.
#' @param seed The seed of the generators that draw.
#' @param sample The number of variants to draw.
#' @param start,stop The first variant of the page, from 0, and the one after the last.
#' @param changes Also say in `changes` of each variant what it changes from the first one, as `step 2 (ridge): alpha 10, was 0.1`.
#' @return `nirs4all_generate_variants()`: a list of values. `nirs4all_expand_recipe()`: `total`, `variants` and `warnings`.
#' @examples
#' \dontrun{
#' nirs4all_generate_variants(list(`_range_` = c(1, 10, 3)))
#' }
#' @export
nirs4all_generate_variants <- function(recipe, seed = NULL, sample = NULL)
  lapply(.nirs4all_expand(recipe, seed, sample, 0, NULL, FALSE, FALSE)$variants, `[[`, "value")

#' @rdname nirs4all_generate_variants
#' @export
nirs4all_expand_recipe <- function(recipe, seed = NULL, sample = NULL, start = 0, stop = NULL, changes = FALSE)
  .nirs4all_expand(recipe, seed, sample, start, stop, TRUE, changes)

.nirs4all_expand <- function(recipe, seed, sample, start, stop, whole, changes) {
  text <- if (.nirs4all_is_path(recipe)) .nirs4all_recipe_text(recipe) else .nirs4all_json(.nirs4all_write(recipe))
  .nirs4all_warn(.nirs4all_call("recipe-expand", record = .nirs4all_object(template = text, recipe = if (whole) "true" else "false", changes = if (changes) "true",
    seed = .nirs4all_maybe(seed), sample = .nirs4all_maybe(sample), start = .nirs4all_maybe(start), stop = .nirs4all_maybe(stop))))
}

#' The number of columns after each step of a recipe
#'
#' Nothing is fitted. A step that no language declares is `"unknown"`, and the result of a run has its number. A
#' [nirs4all_controller()] declares it in `columns`.
#' @param recipe A recipe, as in [nirs4all_run()].
#' @param dataset A dataset, a number of columns, or the number of each source, as `c(nir = 200, raman = 900)`.
#' @param source_id The one source to read of a dataset with several.
#' @return `steps`: for each step, its number `step`, its `operators`, and in `reads` and `gives` the `form` `"exact"`,
#'   `"at_most"` or `"unknown"` with the number `columns`. A step that has other numbers in other places has one item for each,
#'   with its `sources`, its `branch` and its `variants`, whose places in the list `variants` start at 0. `refusal`
#'   says why no pipeline of the recipe can be fitted.
#' @examples
#' \dontrun{
#' nirs4all_pipeline_columns(list(n4m::n4m_snv(), n4m::n4m_pls_regression(n_components = 50L)), 20)$refusal
#' }
#' @export
nirs4all_pipeline_columns <- function(recipe, dataset, source_id = NULL) {
  counted <- is.numeric(dataset) && is.null(dim(dataset)) || is.list(dataset) && length(dataset) > 0L && all(vapply(dataset, is.numeric, NA) & lengths(dataset) == 1L)
  given <- if (!counted) .nirs4all_dataset_members(dataset) else
    list(columns = .nirs4all_json(if (is.null(names(dataset))) as.integer(dataset) else lapply(as.list(dataset), as.integer)))
  .nirs4all_call("pipeline-columns", list(source_id = source_id, methods_library = .nirs4all_library()),
                 do.call(.nirs4all_object, c(given, list(pipeline = as.vector(.nirs4all_recipe(recipe))))))
}

#' The words of the recipe language
#' @return A data frame: the place, the status and the meaning of each word.
#' @export
nirs4all_get_keyword_registry <- function() {
  words <- .nirs4all_call("recipe-keywords")
  as.data.frame(do.call(rbind, lapply(words, function(word) unlist(word))))
}

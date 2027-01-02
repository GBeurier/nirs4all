# A recipe of R as JSON. Core reads it: nothing is interpreted here.

.nirs4all_recipe <- function(recipe, run = FALSE) {
  if (.nirs4all_is_path(recipe)) return(.nirs4all_recipe_text(recipe, run))
  .nirs4all_json(.nirs4all_write(if (.nirs4all_is_object(recipe)) list(recipe) else recipe))
}

.nirs4all_recipe_text <- function(recipe, run = FALSE) {
  if (grepl("^\\s*[[{]", recipe)) return(recipe)
  if (run) return(.nirs4all_quote(path.expand(recipe)))
  if (!file.exists(recipe)) stop("there is no recipe file `", recipe, "`", call. = FALSE)
  if (grepl("\\.json$", recipe, ignore.case = TRUE)) .nirs4all_read_text(recipe) else
    nirs4all_native_json(.nirs4all_call("recipe-read", list(input = .nirs4all_full_path(recipe))))
}

# The same recipe without R objects. A model that stands alone in a list of steps goes under `model`, and folds under `split`.
.nirs4all_write <- function(value, under = "") {
  if (.nirs4all_is_object(value)) {
    if (under == "renderer") return(.nirs4all_save_object(value, "renderer"))
    kind <- if (under == "model") "model" else .nirs4all_kind(value)
    step <- .nirs4all_save_object(value, kind)
    place <- c(model = "model", splitter = "split")[kind]
    return(if (is.na(place) || under == place) step else stats::setNames(list(step), place))
  }
  if (inherits(value, "nirs4all_trained")) {
    step <- .nirs4all_write_trained(value)
    place <- if (is.null(.nirs4all_trained_functions(value)$transform)) "model" else "preprocessing"
    return(if (under == "") stats::setNames(list(step), place) else step)
  }
  if (inherits(value, "nirs4all_operator"))
    return(list(class = value$class, params = .nirs4all_params(value$params)))
  if (is.list(value) && is.character(value[["method_id"]]) && is.null(value[["role"]]) && is.null(value[["bases"]]))
    return(list(class = paste0("n4m:", value$method_id), params = .nirs4all_params(value$params)))
  if (inherits(value, "integer64")) return(.nirs4all_numbers(value, "a parameter"))
  if (is.factor(value)) return(as.character(value))
  if (is.numeric(value) && any(abs(value) >= 2^53 & abs(value) < 1e17, na.rm = TRUE))
    stop("the recipe contains an integer of 2^53 or more, which R rounds; give the recipe as JSON text to keep it", call. = FALSE)
  if (!is.list(value)) return(if (is.object(value)) as.vector(value) else value)
  names <- names(value)
  written <- lapply(seq_along(value), function(i)
    .nirs4all_write(value[[i]], if (!is.null(names) && names[i] %in% c("preprocessing", "y_processing")) "transform" else if (is.null(names) || !names[i] %in% c("model", "new_model", "base", "learner", "split", "renderer")) under else
      if (names[i] %in% c("split", "renderer")) names[i] else "model"))
  if (!is.null(names)) {
    names(written) <- names
    if ("params" %in% names) written$params <- .nirs4all_params(written$params)
    if ("candidates" %in% names || "bases" %in% names) written <- .nirs4all_role_steps(written)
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
#' @param random_state The seed of the generators that draw.
#' @param sample The number of variants to draw.
#' @param start,stop The first variant of the page, from 0, and the one after the last.
#' @param changes Also say in `changes` of each variant what it changes from the first one, as `step 2 (ridge): alpha 10, was 0.1`.
#' @return `nirs4all_generate_variants()`: a list of values. `nirs4all_expand_recipe()`: `total`, `variants` and `warnings`.
#' @examples
#' \dontrun{
#' nirs4all_generate_variants(list(`_range_` = c(1, 10, 3)))
#' }
#' @export
nirs4all_generate_variants <- function(recipe, random_state = NULL, sample = NULL, start = 0, stop = NULL)
  lapply(.nirs4all_expand(recipe, random_state, sample, start, stop, FALSE, FALSE)$variants, `[[`, "value")

#' @rdname nirs4all_generate_variants
#' @export
nirs4all_expand_recipe <- function(recipe, random_state = NULL, sample = NULL, start = 0, stop = NULL, changes = FALSE)
  .nirs4all_expand(recipe, random_state, sample, start, stop, TRUE, changes)

.nirs4all_expand <- function(recipe, random_state, sample, start, stop, whole, changes) {
  text <- if (.nirs4all_is_path(recipe)) .nirs4all_recipe_text(recipe) else .nirs4all_json(.nirs4all_write(recipe))
  .nirs4all_warn(.nirs4all_call("expand_recipe", record = .nirs4all_object(template = text, recipe = if (whole) "true" else "false", changes = if (changes) "true",
    random_state = .nirs4all_maybe(random_state), sample = .nirs4all_maybe(sample), start = .nirs4all_maybe(start), stop = .nirs4all_maybe(stop))))
}

#' The number of columns after each step of a recipe
#'
#' Nothing is fitted. A step that no language declares is `"unknown"`, and the result of a run has its number. A
#' [nirs4all_controller()] declares it in `columns`.
#' @param recipe A recipe, as in [nirs4all_run()].
#' @param data A dataset, a number of columns, or the number of each source, as `c(nir = 200, raman = 900)`.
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
nirs4all_pipeline_columns <- function(recipe, data, source_id = NULL) {
  counted <- is.numeric(data) && is.null(dim(data)) || is.list(data) && length(data) > 0L && all(vapply(data, is.numeric, NA) & lengths(data) == 1L)
  # As an integer, 2e+05 is written 200000. Core refuses a number that is not whole.
  whole <- function(n) if (isTRUE(n == trunc(n)) && abs(n) <= .Machine$integer.max) as.integer(n) else n
  widths <- lapply(as.list(data)[counted], whole)
  given <- if (!counted) .nirs4all_dataset_members(data) else
    list(columns = .nirs4all_json(if (is.null(names(data))) unlist(widths) else widths))
  .nirs4all_call("pipeline_columns", list(source_id = source_id, methods_library = .nirs4all_library()),
                 do.call(.nirs4all_object, c(given, list(pipeline = as.vector(.nirs4all_recipe(recipe))))))
}

#' The words of the recipe language
#' @return A data frame: the place, the status and the meaning of each word.
#' @export
nirs4all_get_keyword_registry <- function() {
  words <- .nirs4all_call("get_keyword_registry")
  as.data.frame(do.call(rbind, lapply(words, function(word) unlist(word))))
}

#' Combine lists of parameter values
#' @param choices Named lists of choices.
#' @param strategy How to combine the choices.
#' @param constraints Restrictions on the combinations.
#' @param count Number of draws.
#' @param random_state Seed of the draws.
#' @param max_variants Maximum number of variants.
#' @return The variants with their choices and seeds.
#' @export
nirs4all_generate <- function(choices, strategy = "cartesian", constraints = NULL, count = NULL, random_state = 0, max_variants = 10000) {
  request <- list(choices = lapply(choices, as.list), strategy = strategy, random_state = random_state, max_variants = max_variants)
  request$constraints <- constraints
  request$count <- count
  .nirs4all_call("generate", record = request)$variants
}

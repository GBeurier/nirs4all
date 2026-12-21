#' Normalize named predictors with recipes
#'
#' The `recipes` package estimates column means and sample standard deviations
#' on training rows. Prediction applies the fitted recipe. This constructor
#' accepts a predictor schema and supports only the built-in normalization step.
#' @param predictors Non-empty character vector of unique predictor names,
#'   in exactly the same order as the input matrix columns.
#' @return A composable nirs4all preprocessing step.
#' @export
nirs4all_recipes_normalize <- function(predictors) {
  if (!is.character(predictors) || !is.null(dim(predictors)) ||
      !length(predictors) || anyNA(predictors) ||
      any(!nzchar(predictors)) || anyDuplicated(predictors))
    stop("predictors must be unique non-empty column names; arbitrary recipes are unsupported",
         call. = FALSE)
  structure(list(kind = "recipes_normalize", predictors = unname(predictors)),
            class = "nirs4all_step")
}

nirs4all_has_recipes <- function(steps) {
  any(vapply(steps, function(step) {
    identical(step$kind, "recipes_normalize") ||
      (identical(step$kind, "concat") &&
        any(vapply(step$branches, nirs4all_has_recipes, logical(1))))
  }, logical(1)))
}

nirs4all_recipes_data <- function(X, step) {
  if (!identical(colnames(X), step$predictors))
    stop("recipes normalization requires the declared predictor names and order",
         call. = FALSE)
  if (!requireNamespace("recipes", quietly = TRUE))
    stop("recipes is required for recipes normalization", call. = FALSE)
  # Recipes consumes only columns. Sample identity stays with the host matrix.
  rownames(X) <- NULL
  as.data.frame(X, optional = TRUE)
}

nirs4all_recipes_fit <- function(X, step) {
  data <- nirs4all_recipes_data(X, step)
  recipe <- recipes::recipe(stats::as.formula("~ .", env = baseenv()), data = data)
  # Capture the fixed selector without retaining the caller's training data
  # in its quosure environment. A fixed ID also avoids changing the user's RNG.
  recipe <- do.call(recipes::step_normalize,
    list(recipe, quote(recipes::all_predictors()), id = "nirs4all_normalize"),
    envir = baseenv())
  list(recipe = recipes::prep(recipe, training = data, retain = FALSE),
       version = as.character(getNamespaceVersion("recipes")))
}

nirs4all_recipes_transform <- function(X, step, state) {
  data <- nirs4all_recipes_data(X, step)
  if (!inherits(state$recipe, "recipe"))
    stop("recipes normalization requires fitted training state", call. = FALSE)
  if (!identical(state$version, as.character(getNamespaceVersion("recipes"))))
    stop("recipes normalization requires recipes ", state$version, call. = FALSE)
  baked <- recipes::bake(state$recipe, new_data = data)
  if (!identical(names(baked), step$predictors) || nrow(baked) != nrow(X))
    stop("recipes normalization changed the predictor schema or row count",
         call. = FALSE)
  result <- as.matrix(baked)
  rownames(result) <- rownames(X)
  result
}

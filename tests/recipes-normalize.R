library(nirs4all)

refusal <- function(expr, expected) {
  error <- tryCatch({ force(expr); NULL }, error = identity)
  stopifnot(inherits(error, "error"), grepl(expected, conditionMessage(error), fixed = TRUE))
}

refusal(nirs4all_recipes_normalize(character()), "unique non-empty column names")
refusal(nirs4all_recipes_normalize(c("band", "band")), "unique non-empty column names")
refusal(nirs4all_recipes_normalize(c("band", NA_character_)), "unique non-empty column names")

X <- cbind("band: 1100" = c(1, 2, 4, 8, 14), "band 1300" = c(8, 3, 5, 6, 2))
rownames(X) <- c("r7", "r2", "r19", "r1", "r10")
y <- setNames(c(3, 8, 9, 4, 6), rownames(X))
step <- nirs4all_recipes_normalize(colnames(X))
pipeline <- nirs4all_pipeline(list(step), nirs4all_lm())
stopifnot(!isNamespaceLoaded("recipes"))

if (requireNamespace("recipes", quietly = TRUE)) {
  arbitrary <- recipes::step_normalize(recipes::recipe(~ ., data = as.data.frame(X)),
                                       recipes::all_predictors())
  refusal(nirs4all_recipes_normalize(arbitrary), "arbitrary recipes are unsupported")
  X_test <- X[c(5, 2, 3), , drop = FALSE]
  X_test[1, 1] <- 70
  expected <- sweep(sweep(X_test, 2L, colMeans(X), "-"), 2L, apply(X, 2L, sd), "/")
  set.seed(193L)
  previous_rng <- .Random.seed
  fitted <- nirs4all_fit(pipeline, X, y)
  fitted_recipe <- fitted$step_states[[1L]]$recipe
  transformed <- nirs4all_preprocess(fitted, X_test)
  stopifnot(identical(dimnames(transformed), dimnames(X_test)),
            max(abs(transformed - expected)) < 1e-12,
            identical(fitted_recipe$retained, FALSE), nrow(fitted_recipe$template) == 0L,
            identical(environment(fitted_recipe$steps[[1L]]$terms[[1L]]), baseenv()),
            identical(.Random.seed, previous_rng))
  refusal(nirs4all_preprocess(fitted, X_test[, 2:1]), "feature names or order")
  refusal(nirs4all_fit(pipeline, unname(X), y), "declared predictor names and order")
  refusal(nirs4all_fit(pipeline, cbind(X, group = 1:5), y),
          "declared predictor names and order")
  refusal(nirs4all_fit(pipeline, X, rev(y)), "y sample names differ")
  refusal(nirs4all_export_pipeline(pipeline), "does not support step 'recipes_normalize'")
  refusal(nirs4all_fit(nirs4all_pipeline(list(step), nirs4all_pls(1L)),
    X, y, preprocessing = "native_n4mp"), "does not preserve 'recipes_normalize'")

  path <- tempfile(fileext = ".rds")
  nirs4all_save(fitted, path)
  restored <- nirs4all_load(path)
  stopifnot(identical(nirs4all_preprocess(restored, X_test), transformed),
            identical(nirs4all_predict(restored, X_test), nirs4all_predict(fitted, X_test)))
  unlink(path)
} else {
  refusal(nirs4all_fit(pipeline, X, y), "recipes is required")
}

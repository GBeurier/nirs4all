# The names that Core reads for PLS: `scale` sets both scaling flags, `solver` is
# `algo` without its prefix.
pls_recipe <- function(params, class = "sklearn.cross_decomposition.PLSRegression")
  list(name = "pls", pipeline = list(list(model = list(class = class, params = params))))
pls_spec <- function(...) nirs4all_pipeline_from_portable(pls_recipe(...))$learner$spec

test_that("scale and solver give the native flags and the native algorithm", {
  spec <- pls_spec(list(n_components = 3L, scale = FALSE, solver = "nipals"))
  expect_identical(spec[c("algo", "center_x", "scale_x", "center_y", "scale_y")],
    list(algo = "pls_nipals", center_x = TRUE, scale_x = FALSE, center_y = TRUE, scale_y = FALSE))
  expect_identical(pls_spec(list(n_components = 3L, scale = TRUE, solver = "simpls"), "n4m.PLS"),
                   pls_spec(list(n_components = 3L), "n4m.PLS"))
  expect_identical(pls_spec(list(n_components = 3L, scale = FALSE, scale_x = FALSE))$scale_y, FALSE)
})

test_that("contradictory, invalid and unknown PLS parameters are refused", {
  refused <- function(message, ..., class = "n4m.PLS")
    expect_error(pls_spec(list(n_components = 3L, ...), class), message, fixed = TRUE)
  refused("conflicting PLS scale and native scale flag", scale = TRUE, scale_y = FALSE)
  refused("PLS algo and solver conflict", algo = "pls_nipals", solver = "nipals")
  refused("PLS scale must be TRUE or FALSE", scale = 1)
  refused("unsupported PLS solver", solver = "pls_simpls")
  refused("unsupported or duplicate PLS parameter", scaled = TRUE)
  refused("unsupported or duplicate PLS parameter", scale = TRUE, class = "models.pls.pls_fit_simple")
})

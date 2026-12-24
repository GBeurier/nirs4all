source(test_path("..", "helpers", "core_roles.R"), local = TRUE)

test_that("a portable run accepts the models, selectors and parameters of Core", {
  skip_if_not(core_available, "nirs4all-core-archive")
  X <- outer(1:24, 1:12, function(i, j) sin(i * j / 9) + cos(i + j / 7) + i * j / 100)
  data <- list(X = X, y = 1.3 + 0.7 * X[, 2L] - 0.4 * X[, 6L])
  # Values of nirs4all_core.run_portable_pipeline() in Python: Core 0.11.0, Methods 1.10.1.
  cases <- list(
    list(steps = list(
      list(class = "n4m:selection.uve", params = list(n_components = 2L, noise_features = 12L, noise_seed = 3L)),
      list(model = list(class = "n4m:models.pls.pcr", params = list(n_components = 2L)))),
      predictions = c(1.8503950782794023, 1.4592399368048459, 1.3228394018682033,
                      2.1667393620194395, 1.546810413488904, 1.6719928387813854)),
    list(steps = list(list(model = list(class = "n4m.Ridge", params = list(alpha = 0.5, scale_x = FALSE)))),
      predictions = c(1.595895828482438, 1.1986666373808086, 1.0150298146304417,
                      1.9527771800438525, 1.6169453101265654, 1.385550844096226)))
  for (case in cases) {
    recipe <- list(pipeline = c(list(list(class = "n4m.KennardStone")), case$steps))
    result <- nirs4all_run_portable_pipeline(recipe, data)
    expect_identical(result$split$testIndices, c(0L, 1L, 2L, 4L, 8L, 11L))
    expect_equal(result$selected$predictions, case$predictions, tolerance = 1e-12)
    plan <- nirs4all_parse_execution_plan(recipe, core_cli = "")
    expect_identical(plan$profile$name, "portable_linear_regression.v1")
    expect_length(plan$owner$candidates, 1L)
  }
  expect_error(nirs4all_pipeline_from_portable(list(pipeline = cases[[1L]]$steps[2L])),
               "R has no constructor for this model")
  # A list refuses a rounded integer, as text does.
  recipe <- list(pipeline = cases[[1L]]$steps)
  recipe$pipeline[[1L]]$params$noise_seed <- 9007199254740993
  expect_error(nirs4all_run_portable_pipeline(recipe, data), "integer of 2^53 or more", fixed = TRUE)
})

test_that("a classifier refuses a target of decimal numbers", {
  skip_if_not(core_available, "nirs4all-core-archive")
  X <- outer(1:24, 1:12, function(i, j) sin(i * j / 9) + cos(i + j / 7))
  recipe <- list(pipeline = list(
    list(model = list(class = "n4m.SparsePLSDA", params = list(n_components = 2L)))))
  expect_error(nirs4all_run_portable_pipeline(recipe, list(X = X, y = X[, 2L])), "holds decimal numbers",
               fixed = TRUE)
})

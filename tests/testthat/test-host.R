# The operators of R packages in a pipeline of Core, which calls this R for each fit.
source(test_path("..", "helpers", "core_roles.R"), local = TRUE)

host <- nirs4all:::.nirs4all_host()
call <- function(action, operator, params = list(), role = "regressor", handle = NULL,
                 x = NULL, y = NULL, state = NULL)
  host(list(action = action, operator = operator, params = params, handle = handle,
            task = list(role = role, seed = 7L)), x, y, state)
set.seed(4)
x <- matrix(stats::rnorm(60L), 20L)
y <- cbind(x %*% c(1, -2, 0.5) + stats::rnorm(20L, sd = 0.1))

test_that("a fitted model predicts as its library does, also from its bytes", {
  skip_if_not_installed("pls")
  handle <- call("fit", "pls::plsr", list(ncomp = 2L), x = x, y = y)$fields$handle
  expected <- as.numeric(stats::predict(pls::plsr(y ~ x, ncomp = 2L), ncomp = 2L))
  expect_equal(as.numeric(call("predict", handle = handle, "pls::plsr", x = x)$matrix), expected)
  state <- call("export", "pls::plsr", handle = handle)$block
  call("release", "pls::plsr", handle = handle)
  again <- call("load", "pls::plsr", list(ncomp = 2L), state = state)$fields$handle
  expect_equal(as.numeric(call("predict", handle = again, "pls::plsr", x = x)$matrix), expected)
})

test_that("an operator says what it takes, and a step is checked before a fit", {
  described <- call("describe", "stats::lm", role = NULL)$fields$operator
  expect_identical(described$roles, list("regressor"))
  expect_identical(described$library, paste("stats", getRversion()))
  expect_null(call("describe", "stats::no_such_model", role = NULL)$fields$operator)
  expect_null(call("describe", "noSuchPackage::model", role = NULL)$fields$operator)
  expect_error(call("describe", "stats::sd", list(x = list(1, 2))), "gives no nirs4all_controller")
  expect_error(call("describe", "nirs4all::nirs4all_lm", role = "classifier"), "is a controller for regression")
})

test_that("a length of a frame keeps its sign and its high bytes", {
  length <- nirs4all:::.nirs4all_host_length
  expect_identical(length(as.raw(rep(255L, 8L))), -1)
  expect_identical(length(as.raw(c(1L, 0L, 0L, 128L, 2L, 0L, 0L, 0L))), 1 + 128 * 256^3 + 2 * 256^4)
})

test_that("a pipeline runs an R model with this R, and its file predicts", {
  cli <- Sys.getenv("NIRS4ALL_CORE_CLI")
  skip_if(!nzchar(cli) || !nzchar(Sys.getenv("N4M_LIBRARY_PATH")), "Core and Methods are not set")
  ids <- as.list(sprintf("s%02d", 1:20))
  empty <- structure(list(), names = character())
  data <- nirs4all_dataset(list(schema = "nirs4all.dataset.v1", schema_version = 1L,
    origin_ids = ids, fold_ids = as.list(rep(c("a", "b"), 10L)),
    dataset = list(schema = "nirs4all.multimodal-dataset", schema_version = 1L, name = "spectra",
      task_type = "regression", sample_ids = ids, target_names = list("y"),
      sources = list(list(name = "nir", sample_ids = ids, representation_id = "tabular_numeric",
        axes = list("sample", "feature"), feature_names = NULL, axis_units = empty, axis_coordinates = empty,
        array = list(dtype = "float64", shape = list(20L, 3L),
                     values = lapply(1:20, function(i) as.list(x[i, ]))))),
      y = list(dtype = "float64", shape = list(20L), values = as.list(as.numeric(y))), groups = NULL,
      partitions = list(dtype = "<U5", shape = list(20L), values = as.list(rep("train", 20L))))))
  recipe <- list(schema = "dag-ml.pipeline-dsl.v1", dsl = list(
    list(class = "n4m:preprocessing.scaling.standard_scale"), list(model = list(class = "r:stats::lm"))))
  program <- Sys.getenv("NIRS4ALL_HOST_R", NA)
  if (!is.na(program)) {
    Sys.unsetenv("NIRS4ALL_HOST_R")
    on.exit(Sys.setenv(NIRS4ALL_HOST_R = program))
  }
  model <- nirs4all_run_pipeline(data, recipe)
  found <- nirs4all_pipeline_predict(model, x[1:3, ])
  found <- unlist(found$outputs[[1L]]$predictions[[1L]]$values)
  expect_equal(found, unname(stats::fitted(stats::lm(y ~ x))[1:3]), tolerance = 1e-10)
  ran <- jsonlite::fromJSON(model$native_json, simplifyVector = FALSE)$results$manifest$run$operators
  expect_identical(ran[[1L]]$operator, "r:stats::lm")
  expect_identical(ran[[1L]]$version, paste("R", getRversion()))
  expect_identical(Sys.getenv("NIRS4ALL_HOST_R"), "")
})

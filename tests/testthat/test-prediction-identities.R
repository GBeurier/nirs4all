source(test_path("..", "helpers", "core_roles.R"), local = TRUE)

# The IDs a caller gives with a matrix must name its rows on every native route.
dataset <- function(X, y, ids, folds) {
  empty <- structure(list(), names = character())
  rows <- lapply(seq_len(nrow(X)), function(i) as.list(unname(X[i, ])))
  list(schema = "nirs4all.dataset.v1", schema_version = 1L, origin_ids = as.list(ids),
    fold_ids = folds, dataset = list(schema = "nirs4all.multimodal-dataset", schema_version = 1L,
      name = "identities", sample_ids = as.list(ids), sources = list(list(name = "spectra",
        sample_ids = as.list(ids), representation_id = "tabular_numeric",
        axes = list("sample", "feature"), feature_names = NULL, axis_units = empty,
        axis_coordinates = empty, array = list(dtype = "float64", shape = dim(X), values = rows))),
      y = list(dtype = "float64", shape = list(length(y)), values = as.list(y)), groups = NULL,
      partitions = list(dtype = "<U5", shape = list(length(y)), values = as.list(rep("train", length(y)))),
      target_names = list("y"), task_type = "regression"))
}
fixture <- function(n = 24L) {
  set.seed(7)
  X <- matrix(stats::rnorm(n * 12L), n)
  list(X = X, y = 2 * X[, 1L] - X[, 3L] + stats::rnorm(n) / 10, ids = sprintf("s%02d", n:1))
}
block <- function(prediction) prediction$outputs[[1L]]$predictions[[1L]]
values <- function(prediction) unlist(block(prediction)$values)
named <- function(X, names) { rownames(X) <- names; X }
exact_ids <- c("100000", "9007199254740991", "3")
# expect the same conversions and refusals from every route taking (X, sample_ids).
check_ids <- function(predict_ids, X) {
  expect_identical(predict_ids(X, c(100000, 2^53 - 1, 3)), exact_ids)
  expect_identical(predict_ids(X, 3:1), c("3", "2", "1"))
  expect_error(predict_ids(X, c(9007199254740993, 2, 3)), "2\\^53 or more")
  expect_error(predict_ids(X, c("a", "b", "a")), "'a' is repeated")
  expect_error(predict_ids(X, c("a", NA, "b")), "missing or empty")
  expect_error(predict_ids(X, c("a", "b")), "2 for 3 rows")
  expect_error(predict_ids(named(X, c("a", "b", "c")), c("c", "b", "a")), "X is not aligned")
  expect_identical(predict_ids(named(X, c("a", "b", "c")), c("a", "b", "c")), c("a", "b", "c"))
}

test_that("native archive, calibrated and metric routes keep row identities", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  no_folds <- rep(list(NULL), 24L)
  fitted <- nirs4all_native_run(dataset(data$X, data$y, data$ids, no_folds), tempfile(fileext = ".n4a"))
  check_ids(function(X, ids) unlist(block(nirs4all_native_predict(fitted, X, ids))$sample_ids),
            data$X[1:3, ])

  other <- fixture(40L)
  calibrated <- nirs4all_calibrate(fitted,
    dataset(other$X, other$y, paste0("cal-", other$ids), rep(list(NULL), 40L)), coverages = 0.8)
  check_ids(function(X, ids) unlist(
    nirs4all_predict_calibrated(calibrated, X, ids)$point_prediction$sample_ids), data$X[1:3, ])

  labels <- c("c", "a", "b")
  prediction <- nirs4all_predict_calibrated(calibrated, data$X[1:3, ], labels)
  truth <- data$y[1:3]
  metrics <- nirs4all_conformal_metrics(calibrated, prediction, truth, labels)
  # Split conformal in base R: the radius is the ceiling(41 * 0.8) = 33rd
  # smallest absolute residual of the 40 calibration rows.
  radius <- sort(abs(other$y - values(nirs4all_native_predict(fitted, other$X))))[33L]
  covered <- mean(abs(truth - values(nirs4all_native_predict(fitted, data$X[1:3, ]))) <= radius)
  observed <- metrics$coverages[[1L]]$metrics[[1L]]
  expect_equal(observed$empirical_coverage, covered, tolerance = 1e-12)
  expect_equal(observed$mean_width, 2 * radius, tolerance = 1e-12)
  expect_identical(nirs4all_conformal_metrics(calibrated, prediction,
    stats::setNames(truth, labels), labels), metrics)
  expect_error(nirs4all_conformal_metrics(calibrated, prediction,
    stats::setNames(truth, rev(labels)), labels), "y is not aligned")
  expect_error(nirs4all_conformal_metrics(calibrated, prediction, factor(1:3), labels), "finite numeric")
  expect_error(nirs4all_conformal_metrics(calibrated, prediction, c(truth[1:2], NA), labels), "finite numeric")
})

test_that("pipeline prediction keeps row identities", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  fitted <- nirs4all_run_pipeline(
    dataset(data$X, data$y, data$ids, as.list(rep_len(c("f0", "f1", "f2"), 24L))),
    list(steps = list(list(role = "regressor", method_id = "models.regularized.ridge",
                           params = list(alpha = 1))), candidates = list(list())))
  expect_true(jsonlite::validate(nirs4all_native_json(fitted)))
  check_ids(function(X, ids) unlist(block(nirs4all_pipeline_predict(fitted, X, ids))$sample_ids),
            data$X[1:3, ])

  # The values follow the rows: closed-form ridge, X scaled by its population sd.
  Z <- scale(data$X, scale = apply(data$X, 2L, stats::sd) * sqrt(23 / 24))
  beta <- solve(crossprod(Z) + diag(12L), crossprod(Z, data$y - mean(data$y)))
  expected <- as.vector(Z %*% beta) + mean(data$y)
  order <- c(5L, 24L, 1L)
  result <- nirs4all_pipeline_predict(fitted, data$X[order, ], data$ids[order])
  expect_equal(values(result), expected[order], tolerance = 1e-10)

  # One row stays a list of one in R and an array in the owner JSON.
  single <- nirs4all_pipeline_predict(fitted, data$X[5L, , drop = FALSE], "only")
  expect_match(gsub("\\s", "", nirs4all_native_json(single)), '"sample_ids":["only"]', fixed = TRUE)
  expect_equal(values(single), expected[5L], tolerance = 1e-10)
})

test_that("a branch by metadata predicts from the columns of the new rows", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  record <- dataset(data$X, data$y, data$ids, as.list(rep_len(c("f0", "f1", "f2"), 24L)))
  site <- rep(c("north", "south"), each = 3L, length.out = 24L)
  record$dataset$metadata <- list(site = as.list(site))
  fitted <- nirs4all_run_pipeline(record, list(schema = "dag-ml.pipeline-dsl.v1", dsl = list(
    list(branch = list(by_metadata = "site",
                       steps = list(list(class = "n4m:preprocessing.scaling.standard_scale")))),
    list(merge = "features"),
    list(model = list(class = "n4m:models.regularized.ridge", params = list(alpha = 1, scale_x = FALSE))))))

  # Ridge on the rows that each site scales with its own mean and population sd.
  Z <- data$X
  for (name in unique(site)) {
    own <- site == name
    Z[own, ] <- scale(Z[own, ], scale = apply(Z[own, ], 2L, stats::sd) * sqrt(11 / 12))
  }
  beta <- solve(crossprod(Z) + diag(12L), crossprod(Z, data$y - mean(data$y)))
  expected <- as.vector(Z %*% beta) + mean(data$y)
  order <- c(5L, 24L, 1L)
  X <- data$X[order, ]
  frame <- data.frame(site = factor(site[order]), plot = c("a", "b", NA))
  expect_equal(values(nirs4all_pipeline_predict(fitted, X, metadata = frame)), expected[order], tolerance = 1e-10)
  one <- nirs4all_pipeline_predict(fitted, X[1L, , drop = FALSE], metadata = list(site = site[5L]))
  expect_equal(values(one), expected[5L], tolerance = 1e-10)
  expect_error(nirs4all_pipeline_predict(fitted, X), "`site`", fixed = TRUE)
  expect_error(nirs4all_pipeline_predict(fitted, X, metadata = list(site = 1:3)), "has no group for 3 row(s)", fixed = TRUE)
})

test_that("a role recipe refuses targets named after other rows", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  recipe <- list(pipeline = list(list(class = "n4m:models.regularized.ridge", params = list(alpha = 1))))
  X <- named(data$X, data$ids)
  expect_error(nirs4all_fit_role_recipe(recipe, X, stats::setNames(data$y, rev(data$ids))), "y is not aligned")
  expect_error(nirs4all_fit_role_recipe(recipe, X, named(cbind(data$y), rev(data$ids))), "y is not aligned")
  expect_identical(
    nirs4all_predict(nirs4all_fit_role_recipe(recipe, X, stats::setNames(data$y, data$ids)), X),
    nirs4all_predict(nirs4all_fit_role_recipe(recipe, X, data$y), X))
})

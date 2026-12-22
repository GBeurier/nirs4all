# An exported recipe is refitted elsewhere: every parameter must read back as
# the same double. jsonlite writes 4 decimals and yaml 7 digits by default.
fit_spec <- function(pipeline, format, scope, read)
  read(nirs4all_export_pipeline(pipeline, format, scope = scope))

test_that("exported recipes keep every parameter exactly", {
  sparse <- nirs4all_pipeline(list(nirs4all_robust_snv(k = 1.482602218505602)),
                              nirs4all_sparse_pls_da(2L, sparsity_lambda = 1 / 30000))
  ridge <- nirs4all_pipeline(list(), nirs4all_n4m_method("ridge", params = list(ridge_lambda = 1e-6 / 7)))
  for (format in c("json", "yaml")) {
    read <- fit_spec(sparse, format, "cross_language", nirs4all_pipeline_from_portable)
    expect_identical(read$learner$spec$sparsity_lambda, 1 / 30000)
    expect_identical(read$steps[[1L]]$k, 1.482602218505602)
    read <- fit_spec(ridge, format, "cross_language", nirs4all_pipeline_from_portable)
    expect_identical(read$learner$spec$params$ridge_lambda, 1e-6 / 7)
  }
  # Short decimals stay readable.
  short <- nirs4all_pipeline(list(), nirs4all_sparse_pls_da(2L, sparsity_lambda = 0.05))
  expect_match(nirs4all_export_pipeline(short, "yaml"), "sparsity_lambda: 0.05\n", fixed = TRUE)
})

test_that("R-native recipes keep glmnet penalties and refit identically", {
  skip_if_not_installed("glmnet")
  set.seed(3)
  X <- matrix(stats::rnorm(120), 20); y <- X[, 1L] / 1000 + stats::rnorm(20) / 1e4
  pipeline <- nirs4all_pipeline(list(), nirs4all_glmnet(lambda = 1 / 70000, alpha = 1 / 3))
  # The controller warm-starts along the documented decreasing path to lambda.
  path <- 1 / 70000 * exp(seq(log(1000), 0, length.out = 32L))
  direct <- glmnet::glmnet(X, y, alpha = 1 / 3, lambda = path, standardize = TRUE)
  expected <- as.vector(stats::predict(direct, X, s = 1 / 70000))
  for (format in c("json", "yaml")) {
    read <- fit_spec(pipeline, format, "r_native", nirs4all_r_pipeline_from_recipe)
    expect_identical(read$learner$spec[c("lambda", "alpha")], list(lambda = 1 / 70000, alpha = 1 / 3))
    expect_equal(as.vector(nirs4all_predict(nirs4all_fit(read, X, y), X)), expected, tolerance = 1e-12)
  }
})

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

test_that("a recipe integer that R rounds is refused, a smaller one is exact", {
  json <- function(seed) sprintf('{"pipeline":[{"class":"n4m.SNV"},{"model":{"class":"n4m.PLS","params":{"seed":%s}}}]}', seed)
  yaml <- function(seed, form = "%s") sprintf(paste0("pipeline:\n- class: n4m.SNV\n- model:\n    class: n4m.PLS\n",
                                                     "    params:\n      seed: ", form, "\n"), seed)
  for (text in c(json("9007199254740993"), yaml("9007199254740993"), yaml("9007199254740993", "[1, %s]"),
                 yaml("-9007199254740993"),
                 json("9223372036854775809"), yaml("9223372036854775809")))
    expect_error(nirs4all_load_pipeline(text), "integer of 2^53 or more", fixed = TRUE)
  for (text in c(json("9007199254740991"), yaml("9007199254740991")))
    expect_identical(sprintf("%.0f", nirs4all_load_pipeline(text)$pipeline[[2L]]$model$params$seed),
                     "9007199254740991")
  # A real number of that size is not an integer that lost its last digits.
  for (text in c(json("1e300"), yaml("1.0e+300")))
    expect_identical(nirs4all_load_pipeline(text)$pipeline[[2L]]$model$params$seed, 1e300)
})

test_that("YAML numbers with two readings are refused, texts and Boolean words are kept", {
  load <- function(value) nirs4all_portable_original(sprintf("value: %s\npipeline: []", value))$value
  for (text in c("010", "-010", "+07", "08", "1_000", "1_0.5", "1.0_5", "1:30", "1:30:45", "1:30.5")) {
    for (value in sprintf(c("%s", "[1, %s]", "{a: %s}", "{%s: 1}", "&x %s", "\n  - %s # note"), text))
      expect_error(load(value), sprintf("ambiguous YAML value '%s'", text), fixed = TRUE)
    for (value in sprintf(c("'%s'", '"%s" # exact', "!!str %s"), text)) expect_identical(load(value), text)
  }
  for (text in c("2026-12-24", "10:75", "1.2.3_4")) expect_identical(load(text), text)
  expect_identical(load("[yes, no, on, off]"), list(TRUE, FALSE, TRUE, FALSE))
  # A text of this form is written in quotes.
  text <- nirs4all_export_pipeline(nirs4all_pipeline(list(), nirs4all_pls(2L)), "yaml", name = "2026_12")
  expect_identical(nirs4all_load_pipeline(text)$name, "2026_12")
})

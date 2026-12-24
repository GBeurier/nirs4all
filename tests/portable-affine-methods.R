# Frozen held-out Python Methods predictions, libn4m 2.6.0. The full n4m
# wrappers are used for RidgePLS/RobustPLS/CPPLS/ECR/Continuum; pls4all.sklearn
# supplies Ridge (scale_x=FALSE), SparseSIMPLS and MIRPLS. These are native
# coefficient predictions, not training-set fitted values.
library(nirs4all)

# Only the portable owner route needs Core; direct Methods checks stay active.
core_cli <- Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")
if (!nzchar(core_cli)) core_cli <- "nirs4all-core-archive"
if (!file.exists(core_cli)) core_cli <- unname(Sys.which(core_cli))
core_available <- nzchar(core_cli) && file.exists(core_cli) && !dir.exists(core_cli)
if (!core_available) {
  if (identical(Sys.getenv("NIRS4ALL_REQUIRE_CORE_PORTABLE"), "1"))
    stop("portable-affine-methods.R portable route requires nirs4all-core-archive")
  message("SKIP portable-affine-methods.R: Core-backed portable route requires ",
          "nirs4all-core-archive (NIRS4ALL_CORE_CLI or PATH); direct Methods checks still run")
}

X <- outer(seq_len(21L), seq_len(8L), function(i, j)
  sin(i * j / 9) + cos(i + j / 7) + i * j / 100)
X_test <- X[c(2L, 8L, 17L), , drop = FALSE] + 0.031
y <- 1.3 + 0.7 * X[, 2L] - 0.4 * X[, 6L]
expected <- list(
  ridge = c(1.119585507454503, 2.2247502591042467, 0.8880639379404299),
  ridge_pls = c(1.0183856539647425, 2.164229001896515, 0.9228238984475714),
  robust_pls = c(1.2000108169670543, 1.5460522175157725, 0.7548630520848121),
  cppls = c(0.9908421322688001, 2.2185030364862115, 0.9364520576202219),
  sparse_simpls = c(0.9908421322687999, 2.2185030364862115, 0.9364520576202217),
  ecr = c(1.1953068770625324, 2.0055006340124004, 0.4704252881332379),
  continuum_regression = c(1.0601251478760563, 2.285195247718287, 0.919738050799327),
  mir_pls = c(1.184521178890891, 2.2497913086895096, 0.26128963080778034))
classes <- c(
  ridge = "n4m.Ridge", ridge_pls = "n4m.RidgePLS",
  robust_pls = "n4m.RobustPLS", cppls = "n4m.CPPLS",
  sparse_simpls = "n4m.SparseSIMPLS", ecr = "n4m.ECR",
  continuum_regression = "n4m.ContinuumRegression",
  mir_pls = "n4m.MIRPLS")

# Methods 1.7.0 / ABI 2.29.0, Python pls4all C ABI, binary64. The
# earlier oracle above remains evidence for the historical profiles.
expected$ridge_pls <- c(1.0198316595260775, 2.1663592175515474, 0.9217940505573636)
expected$continuum_regression <- c(0.9908421322688001, 2.21850303648621, 0.9364520576202215)

for (method in names(expected)) {
  original <- nirs4all_pipeline(learner = nirs4all_n4m_method(method, params = if (method == "continuum_regression") list(alpha = 0.5) else list()))
  for (format in c("json", "yaml")) {
    recipe <- nirs4all_export_pipeline(original, format)
    stopifnot(identical(tail(nirs4all_portable_class_names(
      nirs4all_load_pipeline(recipe)), 1L), unname(classes[[method]])))
    imported <- nirs4all_pipeline_from_portable(recipe)
    stopifnot(identical(imported$learner$spec, original$learner$spec))
    prediction <- predict(nirs4all_fit(imported, X, y), X_test)
    stopifnot(max(abs(prediction - expected[[method]])) < 1e-10)
    if (core_available) {
      result <- nirs4all_run_portable_pipeline(recipe, list(X = X, y = y))
      stopifnot(length(result$variants) == 1L,
                length(result$selected$predictions) == nrow(X))
    }
  }
}

ridge <- list(pipeline = list(list(model = list(
  class = "n4m.Ridge", params = list(alpha = 0.5)))))
stopifnot(identical(nirs4all_pipeline_from_portable(ridge)$learner$spec$params,
                    list(ridge_lambda = 0.5)))
bad <- list(pipeline = list(list(model = list(
  class = "n4m.Ridge", params = list(ridge_lambda = 0.5)))))
stopifnot(inherits(try(nirs4all_pipeline_from_portable(bad), silent = TRUE),
                   "try-error"))

# Rust and JavaScript read YAML 1.2, where `no` is a text and not a boolean.
uncentred <- nirs4all_export_pipeline(
  nirs4all_pipeline(list(nirs4all_snv(with_mean = FALSE)), nirs4all_pls(2L)), "yaml")
stopifnot(grepl("with_mean: false", uncentred, fixed = TRUE),
          identical(nirs4all_pipeline_from_portable(uncentred)$steps[[1L]],
                    nirs4all_snv(with_mean = FALSE)))

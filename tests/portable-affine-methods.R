# Frozen held-out Python Methods predictions, libn4m 2.6.0. The full n4m
# wrappers are used for RobustPLS/CPPLS/ECR/Continuum; pls4all.sklearn
# supplies Ridge (scale_x=FALSE) and MIRPLS. These are native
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
  # NumPy, same features: PLS on [X; sqrt(0.1) I] and [y - mean(y); 0].
  ridge_pls = c(1.2145020937342106, 2.3674551871836544, 0.5515941605754373),
  # R chemometrics 1.4.4: prm(X, y, a = 2, fairct = 4, opt = "l1m"), whose line
  # `dt <- T - mt` is `dt <- sweep(T, 2L, mt)` (each score loses its own median, as
  # published) and whose L1 median (pcaPP 2.0.5) is finished by Newton steps.
  # Same reference as Methods: benchmarks/cross_binding/model_references/prm_l1m.R.
  robust_pls = c(1.2314111850379676, 2.1488078167932296, 0.5127906190571911),
  cppls = c(0.9908421322688001, 2.2185030364862115, 0.9364520576202219),
  # NumPy: SIMPLS on features divided by their SD. The sparsity 0.05 keeps all 8.
  sparse_simpls = c(1.2143693341803283, 2.373428054254558, 0.54873537654919),
  ecr = c(1.1953068770625324, 2.0055006340124004, 0.4704252881332379),
  continuum_regression = c(1.0601251478760563, 2.285195247718287, 0.919738050799327),
  # Base R: the slopes a of each column on y, then the inverse of one target,
  # mean(y) + (x - mean(X)) a / (a'a).
  mir_pls = local({
    centre <- colMeans(X)
    a <- crossprod(sweep(X, 2L, centre), y - mean(y)) / sum((y - mean(y))^2)
    mean(y) + drop(sweep(X_test, 2L, centre) %*% a) / sum(a^2)
  }))
# On these data the weights of robust_pls have not settled when it stops: a
# change of 1e-12 in the L1 median of the reference moves the result by 9e-8.
tolerance <- list(robust_pls = 1e-6)
classes <- c(
  ridge = "n4m.Ridge", ridge_pls = "n4m.RidgePLS",
  robust_pls = "n4m.RobustPLS", cppls = "n4m.CPPLS",
  sparse_simpls = "n4m.SparseSIMPLS", ecr = "n4m.ECR",
  continuum_regression = "n4m.ContinuumRegression",
  mir_pls = "n4m.MIRPLS")

# Methods 1.7.0 / ABI 2.29.0, Python pls4all C ABI, binary64. The
# earlier oracle above remains evidence for the historical profiles.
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
    stopifnot(max(abs(prediction - expected[[method]])) <
                max(1e-10, tolerance[[method]]))
    if (core_available) {
      result <- nirs4all_run_portable_pipeline(recipe, list(X = X, y = y))
      stopifnot(length(result$variants) == 1L,
                length(result$selected$predictions) == nrow(X))
    }
  }
}
# The same reference after 5 iterations, where rounding has no such effect.
five <- nirs4all_n4m_method("robust_pls", params = list(max_irls_iter = 5L))
stopifnot(max(abs(predict(nirs4all_fit(nirs4all_pipeline(learner = five), X, y), X_test) -
  c(1.2899055441035057, 2.2282035967655025, 0.57684458114013082))) < 1e-10)

ridge <- list(pipeline = list(list(model = list(
  class = "n4m.Ridge", params = list(alpha = 0.5)))))
stopifnot(identical(nirs4all_pipeline_from_portable(ridge)$learner$spec$params,
                    list(ridge_lambda = 0.5)))
bad <- list(pipeline = list(list(model = list(
  class = "n4m.Ridge", params = list(ridge_lambda = 0.5)))))
stopifnot(inherits(try(nirs4all_pipeline_from_portable(bad), silent = TRUE),
                   "try-error"))

# Ridge and unscaled PLS learners against base R, and the refusal of a native model
# that does not match its recipe. native-affine-16-methods.R covers every method.
library(nirs4all)
source(if (file.exists("helpers/reference_models.R"))
  "helpers/reference_models.R" else "tests/helpers/reference_models.R", local = TRUE)

X <- outer(seq_len(21L), seq_len(8L),
           function(i, j) sin(i * j / 9) + cos(i + j / 7) + i * j / 100)
colnames(X) <- paste0("wl", seq_len(ncol(X)))
X_test <- X[c(2L, 8L, 17L), , drop = FALSE] + 0.031
y <- 1.3 + 0.7 * X[, 2L] - 0.4 * X[, 6L]

ridge <- nirs4all_fit(nirs4all_pipeline(learner = nirs4all_n4m_method("ridge")), X, y)
ridge_bytes <- nirs4all_export_native_model(ridge)
pls_recipe <- nirs4all_pipeline(learner = nirs4all_pls(2L))
stopifnot(inherits(try(nirs4all_import_native_model(ridge_bytes, pls_recipe),
                       silent = TRUE), "try-error"))
with_step <- nirs4all_fit(nirs4all_pipeline(
  list(nirs4all_snv()), nirs4all_n4m_method("ridge")), X, y)
stopifnot(inherits(try(nirs4all_export_native_model(with_step), silent = TRUE),
                   "try-error"))
step_path <- tempfile(fileext = ".rds")
nirs4all_save(with_step, step_path)
stopifnot(max(abs(predict(nirs4all_load(step_path), X_test) -
                  predict(with_step, X_test))) < 1e-10)
unlink(step_path)

ridge_lambda <- nirs4all_fit(nirs4all_pipeline(learner = nirs4all_n4m_method(
  "ridge", params = list(ridge_lambda = 0.5))), X, y)
stopifnot(
  max(abs(predict(ridge, X_test) - ref_ridge_predict(X, y, X_test, 1))) < 1e-10,
  max(abs(predict(ridge_lambda, X_test) -
            ref_ridge_predict(X, y, X_test, 0.5))) < 1e-10,
  max(abs(predict(with_step, X_test) -
            ref_ridge_predict(ref_snv(X), y, ref_snv(X_test), 1))) < 1e-10)
# With one response and their default options, these two are PLS; sparse_simpls scales X.
for (method in c("cppls", "sparse_simpls"))
  stopifnot(max(abs(predict(nirs4all_fit(nirs4all_pipeline(
    learner = nirs4all_n4m_method(method, 2L)), X, y), X_test) -
      ref_pls_predict(X, y, X_test, 2L, scale = method == "sparse_simpls"))) < 1e-10)

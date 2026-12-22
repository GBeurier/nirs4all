# Native PLS models as bare N4MM bytes, with and without embedded preprocessing:
# export, import with the portable recipe, and compare with base R. Models that
# Python wrote are read in testthat/test-trained-pipeline-exchange.R.
library(nirs4all)
source(if (file.exists("helpers/reference_models.R"))
  "helpers/reference_models.R" else "tests/helpers/reference_models.R", local = TRUE)

X <- matrix(seq_len(120) / 37, nrow = 12L, ncol = 10L) +
  outer(seq_len(12L), seq_len(10L), function(i, j) sin(i * j / 7))
y <- 2 + 0.7 * X[, 2L] - 0.3 * X[, 7L]
prepare <- function(spectra) ref_savgol(ref_snv(spectra), 5L, 2L)
profiles <- list(
  embedded = list(
    pipeline = nirs4all_pipeline(list(nirs4all_snv(), nirs4all_savgol(5L)),
                                 nirs4all_pls(2L)),
    owner = "embedded_methods", expected = ref_pls_predict(prepare(X), y, prepare(X), 2L)),
  plain = list(pipeline = nirs4all_pipeline(learner = nirs4all_pls(2L)),
               owner = "external_r", expected = ref_pls_predict(X, y, X, 2L)))
for (profile in profiles) {
  fitted <- nirs4all_fit(profile$pipeline, X, y)
  stopifnot(identical(fitted$preprocessing_owner, profile$owner),
            max(abs(predict(fitted, X) - profile$expected)) < 1e-10)
  bytes <- nirs4all_export_native_model(fitted)
  imported <- nirs4all_import_native_model(bytes,
    nirs4all_export_pipeline(profile$pipeline, "json"))
  stopifnot(max(abs(predict(imported, X) - profile$expected)) < 1e-10,
            identical(nirs4all_export_native_model(imported), bytes))
}

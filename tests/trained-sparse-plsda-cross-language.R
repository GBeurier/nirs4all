library(nirs4all)

rows <- as.vector(rbind(1:12, 51:62, 101:112))
validation <- as.vector(rbind(13:15, 63:65, 113:115))
X <- as.matrix(iris[rows, 1:4])
y <- iris$Species[rows]
held <- as.matrix(iris[validation, 1:4])

for (steps in list(list(), list(nirs4all_snv()), list(nirs4all_msc()))) {
  pipeline <- nirs4all_pipeline(steps, nirs4all_sparse_pls_da(2L, 0.05))
  fitted <- nirs4all_fit(pipeline, X, y)
  bundle <- nirs4all_export_trained_pipeline(fitted)
  document <- jsonlite::fromJSON(bundle, simplifyVector = FALSE)
  stopifnot(identical(document$schema, "nirs4all.n4m.trained_pipeline.v2"))
  imported <- nirs4all_import_trained_pipeline(bundle)
  expected <- predict(fitted, held)
  expected_proba <- nirs4all_predict_proba(fitted, held)
  stopifnot(identical(predict(imported, held), expected),
            identical(nirs4all_predict_proba(imported, held), expected_proba))
  refitted <- nirs4all_retrain(imported, X, y)
  stopifnot(identical(predict(refitted, held), expected))

  tampered <- document
  tampered$model$sha256 <- paste0(
    if (startsWith(document$model$sha256, "0")) "1" else "0",
    substring(document$model$sha256, 2L))
  stopifnot(inherits(try(nirs4all_import_trained_pipeline(as.character(
    jsonlite::toJSON(tampered, auto_unbox = TRUE))), silent = TRUE), "try-error"))
  tampered <- document
  manifest <- jsonlite::fromJSON(tampered$manifest_json, simplifyVector = FALSE)
  manifest$classes <- manifest$classes[-1L]
  tampered$manifest_json <- as.character(jsonlite::toJSON(manifest,
    auto_unbox = TRUE, null = "null", digits = 17L))
  tampered$manifest_sha256 <- digest::digest(tampered$manifest_json,
    algo = "sha256", serialize = FALSE)
  stopifnot(inherits(try(nirs4all_import_trained_pipeline(as.character(
    jsonlite::toJSON(tampered, auto_unbox = TRUE))), silent = TRUE), "try-error"))
}
message("trained sparse PLS-DA replay passed")

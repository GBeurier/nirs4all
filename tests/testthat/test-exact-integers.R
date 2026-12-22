# R doubles are exact up to 2^53. Seeds and lineage of the owners are unsigned
# 64-bit integers: a decoded archive keeps the larger ones as their exact text.
source(test_path("..", "helpers", "core_roles.R"), local = TRUE)

# Every integer of 16 digits or more outside the strings of a JSON text.
integers <- function(text) {
  bare <- gsub('"(?:[^"\\\\]|\\\\.)*+"', '""', text, perl = TRUE)
  found <- regmatches(bare, gregexpr("(?<![-+.0-9eE])-?[0-9]{16,}(?![.0-9eE])", bare, perl = TRUE))[[1L]]
  unique(found[nchar(sub("-", "", found)) > 16L | sub("-", "", found) > "9007199254740992"])
}
expect_exact <- function(object) {
  written <- integers(nirs4all_native_json(object))
  leaves <- unlist(object, use.names = FALSE)
  expect_true(all(written %in% leaves), info = paste(setdiff(written, leaves), collapse = " "))
  written
}

test_that("a saved pipeline, its reload and its prediction keep 64-bit integers", {
  skip_if_not(core_available, "nirs4all-core-archive")
  ids <- sprintf("s%02d", 1:12)
  X <- outer(1:12, 1:4, function(i, j) sin(i * j / 7) + i / 9)
  strings <- function(values) list(dtype = "<U7", shape = list(12L), values = as.list(values))
  dataset <- list(schema = "nirs4all.dataset.v1", schema_version = 1L, origin_ids = as.list(ids),
    fold_ids = as.list(paste0("fold", (0:11) %% 3)),
    dataset = list(schema = "nirs4all.multimodal-dataset", schema_version = 1L, name = "integers",
      sample_ids = as.list(ids),
      sources = list(list(name = "spectra", sample_ids = as.list(ids), representation_id = "signal_1d",
        axes = list("sample", "wavelength"), feature_names = as.list(paste0("f", 1:4)),
        axis_units = list(wavelength = "nm"), axis_coordinates = list(wavelength = as.list(1:4)),
        array = list(dtype = "float64", shape = list(12L, 4L),
                     values = lapply(1:12, function(i) as.list(X[i, ]))))),
      y = list(dtype = "float64", shape = list(12L), values = as.list(2 * X[, 2L])), groups = NULL,
      partitions = strings(rep("train", 12L)), target_names = list("y"), task_type = "regression"))
  recipe <- paste0('{"steps":[{"method_id":"augmentation.noise.gaussian_noise","role":"augmenter",',
    '"params":{"sigma":0.01,"seed":9007199254740993},"augmentation_policy":',
    '{"sample_scope":"train_only","feature_scope":"none"}},{"method_id":"models.regularized.ridge",',
    '"role":"regressor","params":{"alpha":0.01}}],"candidates":[{}]}')
  model <- nirs4all_run_pipeline(dataset, recipe)
  path <- tempfile(fileext = ".json")
  on.exit(unlink(path))
  nirs4all_pipeline_export(model, path)
  loaded <- nirs4all_pipeline_load(path)
  for (object in list(model, loaded)) {
    # The odd neighbour of 2^53 is the first integer that a double cannot hold.
    expect_identical(object$config$pipeline$steps[[1L]]$params$seed, "9007199254740993")
    expect_exact(object)
  }
  expect_gt(length(expect_exact(nirs4all_pipeline_predict(loaded, X, ids))), 0L)
})

test_that("integers above the signed 64-bit range are exact, and only integers become text", {
  decode <- function(text) {
    path <- tempfile(fileext = ".json")
    on.exit(unlink(path))
    writeLines(enc2utf8(text), path, useBytes = TRUE)
    nirs4all:::.nirs4all_decode_json_file(path)
  }
  value <- decode(paste0('{"seeds":[18446744073709551615,-9223372036854775809,9223372036854775807],',
    '"exact":[9007199254740992,-1],"real":[12345678901234567890.5,1.7300000000000000001,17e18],',
    '"text":"\u00e9 : 18446744073709551615, \\"18446744073709551615","18446744073709551615":true}'))
  expect_identical(value$seeds, list("18446744073709551615", "-9223372036854775809", "9223372036854775807"))
  expect_equal(value$exact, list(2^53, -1))
  expect_identical(value$real, list(12345678901234567890.5, 1.73, 17e18))
  expect_identical(value$text, "\u00e9 : 18446744073709551615, \"18446744073709551615")
  expect_true(value[["18446744073709551615"]])
})

test_that("a recipe integer that R rounds is refused in a trained pipeline too", {
  X <- outer(1:37, 1:12, function(i, j) sin(i * j / 11) + cos(i / 3 + j / 7) + i * j / 170)
  text <- nirs4all_export_trained_pipeline(nirs4all_fit(nirs4all_pipeline(list(
    nirs4all_n4m_selector("selection.random_frog", params = list(n_components = 2L, n_iterations = 12L,
      initial_size = 3L, top_k = 5L, seed = 7))), nirs4all_pls(1L)), X, 0.6 * X[, 3L] - 0.4 * X[, 9L]))
  with_seed <- function(seed) {
    envelope <- jsonlite::fromJSON(text, simplifyVector = FALSE)
    envelope$manifest_json <- sub('"seed":7\\b', paste0('"seed":', seed), envelope$manifest_json, perl = TRUE)
    envelope$manifest_sha256 <- digest::digest(envelope$manifest_json, algo = "sha256", serialize = FALSE)
    nirs4all_import_trained_pipeline(as.character(jsonlite::toJSON(envelope, auto_unbox = TRUE)))
  }
  expect_s3_class(with_seed("8"), "nirs4all_fitted")
  for (seed in c("9007199254740993", "9223372036854775809"))
    expect_error(with_seed(seed), "integer of 2^53 or more", fixed = TRUE)
})

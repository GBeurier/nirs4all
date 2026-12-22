library(nirs4all)

# The installed Python SDK produces python.n4a and expected.json by replaying
# the canonical fixture through its public API. The CI-specific fixture selector
# NIRS4ALL_N4A_FIXTURE_DIR still points to the original IO input records.
producer <- Sys.getenv("NIRS4ALL_PYTHON_N4A_EXPORT_DIR")
if (!nzchar(producer)) {
  message("SKIP Python SDK .n4a import: NIRS4ALL_PYTHON_N4A_EXPORT_DIR not set")
} else local({
  fixture <- Sys.getenv("NIRS4ALL_N4A_FIXTURE_DIR")
  stopifnot(nzchar(fixture))
  archive <- file.path(producer, "python.n4a")
  read_json <- function(path) jsonlite::fromJSON(path, simplifyVector = FALSE)
  oracle <- read_json(file.path(producer, "expected.json"))
  targets <- unlist(oracle$target_names, use.names = FALSE)
  sha <- function(path) digest::digest(path, algo = "sha256", file = TRUE)
  stopifnot(identical(targets, c("protein", "moisture")),
            identical(sha(archive), oracle$archive_sha256))
  info <- nirs4all_n4a_inspect(archive, expected_sha256 = oracle$archive_sha256)
  stopifnot(identical(info$executability, "not_evaluated"),
            identical(info$readability$storage, "verified"),
            identical(info$archive_sha256, oracle$archive_sha256),
            identical(info$readability$manifest$schema, "nirs4all.n4a.container.v1"))
  mismatch <- tryCatch(nirs4all_n4a_inspect(archive, expected_sha256 = strrep("0", 64L)),
                       nirs4all_n4a_refusal = identity)
  stopifnot(inherits(mismatch, "nirs4all_n4a_refusal"),
            grepl("archive bytes changed", mismatch$detail, fixed = TRUE))
  results <- list()
  for (name in c("future", "future-permuted")) {
    path <- file.path(fixture, paste0(name, ".json"))
    ids <- unlist(read_json(path)$dataset$sample_ids, use.names = FALSE)
    expected <- oracle$predictions[[name]]
    values <- do.call(rbind, lapply(expected$values, unlist, use.names = FALSE))
    result <- nirs4all_n4a_predict(info, path)
    stopifnot(identical(ids, unlist(expected$sample_ids, use.names = FALSE)),
              identical(result$sample_ids, ids), identical(result$target_names, targets),
              identical(dimnames(result$values), list(ids, targets)),
              identical(dim(result$values), c(5L, 2L)),
              identical(result$partition, "predict"), identical(result$input_mode, "external"),
              identical(result$archive_sha256, oracle$archive_sha256),
              identical(result$replay$phase, "PREDICT"),
              max(abs(result$values - values)) < 1e-12)
    cat(name, "max_abs_delta", max(abs(result$values - values)), "\n")
    results[[name]] <- result$values
  }
  a <- results$future
  b <- results[["future-permuted"]]
  stopifnot(!identical(rownames(a), rownames(b)), max(abs(a - b)) > 1e-6,
            identical(a[rownames(b), , drop = FALSE], b),
            identical(sha(archive), oracle$archive_sha256))
  cat("Python export -> R inspect and CPU multi-target replay passed\n")
})

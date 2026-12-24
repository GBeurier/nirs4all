# R half of canonical_n4a.py: read the archive that Python wrote, then write one
# for Python. No Python runs in this process.
library(nirs4all)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
fixture <- args[[1L]]
output <- args[[2L]]
read_json <- function(path) jsonlite::fromJSON(path, simplifyVector = FALSE)
sha <- function(path) digest::digest(path, algo = "sha256", file = TRUE)
queries <- c("future", "future-permuted")

# Python to R.
archive <- file.path(output, "python.n4a")
expected <- read_json(file.path(output, "expected.json"))
targets <- unlist(expected$target_names, use.names = FALSE)
stopifnot(identical(targets, c("protein", "moisture")),
          identical(sha(archive), expected$archive_sha256))
info <- nirs4all_n4a_inspect(archive, expected_sha256 = expected$archive_sha256)
stopifnot(identical(info$executability, "not_evaluated"),
          identical(info$readability$storage, "verified"),
          identical(info$archive_sha256, expected$archive_sha256),
          identical(info$readability$manifest$schema, "nirs4all.n4a.container.v1"))
mismatch <- tryCatch(nirs4all_n4a_inspect(archive, expected_sha256 = strrep("0", 64L)),
                     nirs4all_n4a_refusal = identity)
stopifnot(inherits(mismatch, "nirs4all_n4a_refusal"),
          grepl("archive bytes changed", mismatch$detail, fixed = TRUE))
results <- list()
for (name in queries) {
  path <- file.path(fixture, paste0(name, ".json"))
  ids <- unlist(read_json(path)$dataset$sample_ids, use.names = FALSE)
  python <- expected$predictions[[name]]
  values <- do.call(rbind, lapply(python$values, unlist, use.names = FALSE))
  result <- nirs4all_n4a_predict(info, path)
  stopifnot(identical(ids, unlist(python$sample_ids, use.names = FALSE)),
            identical(result$sample_ids, ids), identical(result$target_names, targets),
            identical(dimnames(result$values), list(ids, targets)),
            identical(dim(result$values), c(5L, 2L)),
            identical(result$partition, "predict"), identical(result$input_mode, "external"),
            identical(result$archive_sha256, expected$archive_sha256),
            identical(result$replay$phase, "PREDICT"),
            max(abs(result$values - values)) < 1e-12)
  cat(name, "max_abs_delta", max(abs(result$values - values)), "\n")
  results[[name]] <- result$values
}
a <- results[["future"]]
b <- results[["future-permuted"]]
stopifnot(!identical(rownames(a), rownames(b)), max(abs(a - b)) > 1e-6,
          identical(a[rownames(b), , drop = FALSE], b),
          identical(sha(archive), expected$archive_sha256))
cat("Python export -> R inspect and CPU multi-target replay passed\n")

# R to Python: the same recipe and rows, trained and archived by R.
own <- nirs4all_n4a_produce(file.path(fixture, "train.json"), file.path(fixture, "recipe.json"),
                            file.path(output, "r.n4a"))
stopifnot(identical(sha(own$path), own$archive_sha256))
predictions <- lapply(stats::setNames(queries, queries), function(name) {
  result <- nirs4all_n4a_predict(own, file.path(fixture, paste0(name, ".json")))
  list(sample_ids = result$sample_ids, values = unname(result$values))
})
writeLines(jsonlite::toJSON(list(archive_sha256 = jsonlite::unbox(own$archive_sha256),
                                 target_names = targets, predictions = predictions),
                            digits = I(17L)), file.path(output, "r-expected.json"))

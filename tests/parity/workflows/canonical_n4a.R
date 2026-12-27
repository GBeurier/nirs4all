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
methods <- list(methods_library = Sys.getenv("N4M_LIBRARY_PATH"),
                methods_library_sha256 = sha(Sys.getenv("N4M_LIBRARY_PATH")))
replay <- function(archive, sha256, path) {
  found <- nirs4all_command("n4a-predict", c(list(archive = archive, expected_archive_sha256 = sha256,
    entrypoint = "predict-external", input = path, source_id = "spectra", partition = "predict",
    request_id = "req:r:predict", run_id = "run:r:predict"), methods))
  found$sample_ids <- unlist(found$sample_ids)
  found$target_names <- unlist(found$target_names)
  found$values <- matrix(unlist(found$values), length(found$sample_ids), byrow = TRUE,
                         dimnames = list(found$sample_ids, found$target_names))
  found
}
info <- nirs4all_inspect_n4a(archive)
stopifnot(identical(info$executability, "not_evaluated"),
          identical(info$readability$storage, "verified"),
          identical(info$readability$container_sha256, expected$archive_sha256),
          identical(info$readability$manifest$schema, "nirs4all.n4a.container.v1"))
mismatch <- tryCatch(nirs4all_command("n4a-inspect", list(archive = archive, expected_archive_sha256 = strrep("0", 64L))),
                     error = conditionMessage)
stopifnot(grepl("archive bytes changed", mismatch, fixed = TRUE))
results <- list()
for (name in queries) {
  path <- file.path(fixture, paste0(name, ".json"))
  ids <- unlist(read_json(path)$dataset$sample_ids, use.names = FALSE)
  python <- expected$predictions[[name]]
  values <- do.call(rbind, lapply(python$values, unlist, use.names = FALSE))
  result <- replay(archive, expected$archive_sha256, path)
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
path <- file.path(output, "r.n4a")
own <- nirs4all_command("n4a-produce", c(list(input = file.path(fixture, "train.json"), recipe = file.path(fixture, "recipe.json"),
  source_id = "spectra", run_id = "run:r:produce", container_id = "r-n4a", archive = path), methods))
stopifnot(identical(sha(path), own$archive_sha256))
predictions <- lapply(stats::setNames(queries, queries), function(name) {
  result <- replay(path, own$archive_sha256, file.path(fixture, paste0(name, ".json")))
  list(sample_ids = result$sample_ids, values = unname(result$values))
})
writeLines(jsonlite::toJSON(list(archive_sha256 = jsonlite::unbox(own$archive_sha256),
                                 target_names = targets, predictions = predictions),
                            digits = I(17L)), file.path(output, "r-expected.json"))

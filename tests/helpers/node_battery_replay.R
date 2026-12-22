# Fresh process of the node battery: load each exported model and predict the
# test rows. It receives no training data, recipe or expected value.
suppressPackageStartupMessages(library(nirs4all))
arguments <- commandArgs(TRUE)
root <- arguments[[1L]]
attempt <- function(expr) tryCatch(expr, error = function(e)
  structure(list(message = gsub("\\s+", " ", conditionMessage(e))), class = "battery_refusal"))
replay <- parallel::mclapply(list.dirs(root, recursive = FALSE), function(directory) {
  test <- file.path(directory, "test.json")
  source <- jsonlite::fromJSON(test, simplifyVector = FALSE)$dataset$sources[[1L]]
  X <- do.call(rbind, lapply(source$array$values, function(row) as.numeric(unlist(row))))
  out <- list()
  archive <- file.path(directory, "model.n4a")
  if (file.exists(archive)) out$n4a <- attempt({
    prediction <- nirs4all_n4a_predict(nirs4all_n4a_inspect(archive), test,
                                       methods_library_sha256 = arguments[[2L]])
    unname(prediction$values[unlist(source$sample_ids), , drop = FALSE])
  })
  package <- file.path(directory, "pipeline.json")
  if (file.exists(package)) out$json <- attempt({
    prediction <- nirs4all_pipeline_predict(nirs4all_pipeline_load(package), X, unlist(source$sample_ids))
    block <- prediction$outputs[[1L]]$predictions[[1L]]
    values <- do.call(rbind, lapply(block$values, function(row) as.numeric(unlist(row))))
    unname(values[match(unlist(source$sample_ids), unlist(block$sample_ids)), , drop = FALSE])
  })
  out
}, mc.cores = as.integer(arguments[[3L]]))
names(replay) <- list.dirs(root, full.names = FALSE, recursive = FALSE)
saveRDS(replay, file.path(root, "replay.rds"))

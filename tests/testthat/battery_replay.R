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
  ids <- unlist(source$sample_ids)
  out <- list()
  for (route in c("json", "n4a")) if (file.exists(file <- file.path(directory, paste0("model.", route)))) out[[route]] <- attempt({
    prediction <- suppressWarnings(nirs4all_predict(file, X, ids))
    stopifnot(identical(prediction$sample_ids, ids))
    # A model of classes gives their names, and the battery their numbers.
    values <- prediction$y_pred
    unname(as.matrix(if (is.character(values)) as.numeric(values) else values))
  })
  out
}, mc.cores = as.integer(arguments[[2L]]))
names(replay) <- list.dirs(root, full.names = FALSE, recursive = FALSE)
saveRDS(replay, file.path(root, "replay.rds"))

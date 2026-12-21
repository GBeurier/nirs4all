read <- function(name) paste(readLines(paste0(name, ".json"), warn = FALSE, encoding = "UTF-8"), collapse = "\n")
dataset <- read("data")
parse <- function(name) jsonlite::fromJSON(read(name), simplifyVector = FALSE)
recipe <- parse("recipe")
query <- parse("query")
rows <- do.call(rbind, lapply(query$x, unlist))
for (name in c("operands", "zero-role", "origin-fallback")) {
  stem <- if (name == "operands") "r" else paste0("r-", name)
  path <- paste0(stem, "-model.json")
  fitted <- nirs4all::nirs4all_run_pipeline(dataset, recipe, operands = parse(name))
  nirs4all::nirs4all_pipeline_export(fitted, path)
  loaded <- nirs4all::nirs4all_pipeline_load(path)
  replay <- nirs4all::nirs4all_pipeline_predict(loaded, rows, unlist(query$sample_ids))
  writeLines(attr(replay, "native_json", exact = TRUE), paste0(stem, "-replay.json"), useBytes = TRUE)
}
for (name in c("missing", "negative")) {
  result <- tryCatch(nirs4all::nirs4all_run_pipeline(dataset, recipe, operands = parse(name)), error = identity)
  if (!inherits(result, "error")) stop(paste("R accepted the", name, "weight case"))
  writeLines(conditionMessage(result), paste0("r-", name, "-refusal.txt"), useBytes = TRUE)
}

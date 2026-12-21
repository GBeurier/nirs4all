suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
read_text <- function(name) paste(readLines(name, warn = FALSE), collapse = "\n")
inputs <- list(original = read_text("predict.json"),
               fresh = read_text("predict-fresh.json"))
producers <- c("python", "r", "octave", "node")
models <- lapply(setNames(producers, producers), function(producer) {
  nirs4all_native_multimodal_load(sprintf("selected-%s.json", producer))
})
for (producer in producers) {
  for (cohort in names(inputs)) {
    result <- nirs4all_multimodal_predict(models[[producer]], inputs[[cohort]])
    path <- sprintf("r-from-%s-%s.json", producer, cohort)
    writeBin(charToRaw(attr(result, "native_json")), path)
  }
}

training <- read_text("train.json")
for (producer in producers) {
  retrained <- nirs4all_multimodal_retrain(models[[producer]], training,
                                           run_id = sprintf("run:retrain:r:from:%s", producer))
  nirs4all_native_multimodal_export(retrained,
                                    sprintf("retrained-r-from-%s.json", producer))
}

policies <- jsonlite::read_json("policies.json", simplifyVector = FALSE)
for (name in jsonlite::read_json("scope-cases.json")) {
  result <- nirs4all_run_multimodal(read_text(sprintf("scope-%s.json", name)),
                                    read_text("scope-pipeline.json"), policies,
                                    run_id = paste0("run:scope:r:", name))
  nirs4all_native_multimodal_export(result, sprintf("scope-r-%s.json", name))
  if (name == "target_refit") {
    model <- nirs4all_native_multimodal_load("scope-r-target_refit.json")
    prediction <- nirs4all_multimodal_predict(model, inputs$fresh)
    writeBin(charToRaw(attr(prediction, "native_json")), "refit-r.json")
  }
}
for (name in jsonlite::read_json("scope-refusals.json")) {
  refusal <- tryCatch(
    nirs4all_run_multimodal(read_text(sprintf("scope-%s.json", name)),
                            read_text("scope-pipeline.json"), policies,
                            run_id = paste0("run:scope:r:", name)),
    error = identity
  )
  stopifnot(inherits(refusal, "error"))
  writeLines(conditionMessage(refusal), sprintf("scope-r-%s.txt", name))
}

suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
# These functions give the runs their names, which the projects of this test look for.
methods <- Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH"))
read_text <- function(name) paste(readLines(name, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
member <- function(...) paste0("{", paste0('"', ...names(), '":', c(...), collapse = ","), "}")
train <- function(dataset, pipeline, policies, run_id)
  nirs4all_command("native-multimodal-run", list(methods_library = methods, run_id = run_id),
                   member(dataset = dataset, pipeline = pipeline, source_policies = policies))

inputs <- list(original = read_text("predict.json"), fresh = read_text("predict-fresh.json"))
write_text <- function(answer, path) writeBin(charToRaw(nirs4all_native_json(answer)), path)
producers <- c("python", "r", "octave", "node")
models <- lapply(stats::setNames(producers, producers), function(producer) nirs4all_load_model(sprintf("selected-%s.json", producer)))
for (producer in producers) for (cohort in names(inputs))
  write_text(nirs4all_predict(models[[producer]], inputs[[cohort]]), sprintf("r-from-%s-%s.json", producer, cohort))

for (producer in producers) {
  retrained <- nirs4all_command("native-multimodal-retrain",
    list(methods_library = methods, run_id = sprintf("run:retrain:r:from:%s", producer)),
    member(model = nirs4all_native_json(models[[producer]]), dataset = read_text("train.json")))
  write_text(retrained, sprintf("retrained-r-from-%s.json", producer))
}

scope <- function(name) train(read_text(sprintf("scope-%s.json", name)), read_text("scope-pipeline.json"),
                              read_text("policies.json"), paste0("run:scope:r:", name))
for (name in jsonlite::read_json("scope-cases.json")) {
  write_text(scope(name), sprintf("scope-r-%s.json", name))
  if (name == "target_refit")
    write_text(nirs4all_predict(nirs4all_load_model("scope-r-target_refit.json"), inputs$fresh), "refit-r.json")
}
for (name in jsonlite::read_json("scope-refusals.json")) {
  refusal <- tryCatch(scope(name), error = identity)
  stopifnot(inherits(refusal, "error"))
  writeLines(conditionMessage(refusal), sprintf("scope-r-%s.txt", name))
}

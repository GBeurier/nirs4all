suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
read_text <- function(name) paste(readLines(name, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
dataset <- read_text(if (file.exists("record.json")) "record.json" else "dataset.json")
arguments <- commandArgs(trailingOnly = TRUE)
recipe <- nirs4all_command("recipe-read", list(input = if (length(arguments)) arguments[[1L]] else "recipe.json"))
request <- function(...) paste0('{"schema_version":1,"definition":', nirs4all_native_json(recipe), ..., "}")
profile <- nirs4all_command("portable-pipeline-plan", record = request())$profile
result <- nirs4all_command("portable-pipeline-run",
  list(methods_library = Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH"))),
  request(',"profile":"', profile, '","dataset":', dataset))
writeLines(nirs4all_native_json(result), "r.json", useBytes = TRUE)

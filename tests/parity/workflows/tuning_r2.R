suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
methods <- Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH"))
read_text <- function(name) paste(readLines(name, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
tune <- function(dataset, archive) nirs4all_command("tuning-run", list(archive = archive, methods_library = methods,
  run_id = "run:r:tune", trials = 4L, seed = 91L, metric = "r2", source_id = "spectra", sampler = "random"), read_text(dataset))
outcome <- tune("dataset.json", "r.n4a")
replay <- nirs4all_command("workflow-predict", list(archive = "r.n4a", methods_library = methods, run_id = "run:r:tune:predict"),
                           read_text("predict.json"))
bad <- tryCatch(tune("heldout.json", "r-refused.n4a"), error = identity)
stopifnot(inherits(bad, "error"), grepl("only train partition", conditionMessage(bad), fixed = TRUE),
          !file.exists("r-refused.n4a"))
jsonlite::write_json(list(outcome = outcome, replay = replay, refused = "only train partition"),
                     "r.json", digits = I(17L), auto_unbox = TRUE, null = "null")

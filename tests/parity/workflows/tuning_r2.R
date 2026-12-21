suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
cli <- Sys.getenv("NIRS4ALL_CORE_CLI")
input <- jsonlite::read_json("predict.json", simplifyVector = TRUE)
dataset <- nirs4all_dataset("dataset.json", core_cli = cli)
heldout <- nirs4all_dataset("heldout.json", core_cli = cli)
model <- nirs4all_tune(dataset, trials = 4L, seed = 91L, metric = "r2", archive = "r.n4a", cli = cli)
replay <- nirs4all_tuning_predict(model, input$x, sample_ids = input$sample_ids)
bad <- tryCatch(nirs4all_tune(heldout, trials = 4L, seed = 91L, metric = "r2",
                             archive = "r-refused.n4a", cli = cli), error = identity)
stopifnot(inherits(bad, "error"), grepl("only train partition", conditionMessage(bad), fixed = TRUE),
          !file.exists("r-refused.n4a"))
jsonlite::write_json(list(outcome = model$outcome, replay = replay, refused = "only train partition"),
                     "r.json", digits = I(17L), auto_unbox = TRUE, null = "null")

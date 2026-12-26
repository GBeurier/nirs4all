suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
methods <- Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH"))
if (identical(commandArgs(trailingOnly = TRUE), "rank")) {
    calibrate <- function(coverage, archive) nirs4all_command("conformal-calibrate", list(input = "calibration.json",
        archive = "model.n4a", destination = archive, methods_library = methods, source_id = "spectra", run_id = "conformal:rank",
        small_sample_policy = '"error"', coverages = sprintf("[%s]", coverage)))
    finite <- calibrate(0.92, "r-finite.n4a")
    bad <- tryCatch(calibrate(0.93, "r-refused.n4a"), error = identity)
    stopifnot(inherits(bad, "error"), file.exists("r-finite.n4a"), !file.exists("r-refused.n4a"))
    jsonlite::write_json(list(calibration = finite$calibration, refusal = conditionMessage(bad)),
                         "r.json", digits = 17, auto_unbox = TRUE)
    quit(status = 0L)
}
input <- jsonlite::read_json("input.json", simplifyVector = TRUE)
ids <- input$sample_ids
prediction <- nirs4all_command("conformal-predict", list(archive = "calibrated.n4a", methods_library = methods, run_id = "conformal:r"),
                               input[c("x", "sample_ids")])
result <- list(prediction = prediction)
if ("y" %in% names(input)) {
    # The calibration is signed: it goes back as the text that Core wrote.
    text <- sub('(?s)^.*?"calibration"\\s*:\\s*', "", nirs4all_native_json(nirs4all_command("conformal-load", list(archive = "calibrated.n4a"))), perl = TRUE)
    letters <- strsplit(text, "")[[1L]]
    calibration <- substr(text, 1L, which(cumsum((letters == "{") - (letters == "}")) == 0L)[[1L]])
    measure <- function(ids) nirs4all_command("conformal-metrics", record = paste0('{"calibration":', calibration, ',"intervals":',
        jsonlite::toJSON(prediction$interval_block, auto_unbox = TRUE, digits = I(17L), null = "null"), ',"truth":',
        jsonlite::toJSON(list(sample_ids = ids, values = as.matrix(input$y)), digits = I(17L)), "}"))
    result$metrics <- measure(ids)
    bad <- tryCatch(measure(rev(ids)), error = identity)
    stopifnot(inherits(bad, "error"), grepl("identities", conditionMessage(bad)))
    result$refused <- "identities"
}
jsonlite::write_json(result, "r.json", digits = I(17L), auto_unbox = TRUE, null = "null")

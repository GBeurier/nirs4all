suppressPackageStartupMessages(library(nirs4all))
stopifnot(!nzchar(Sys.which("python")), !nzchar(Sys.which("python3")))
if (identical(commandArgs(trailingOnly = TRUE), "rank")) {
    data <- jsonlite::read_json("calibration.json", simplifyVector = FALSE)
    finite <- nirs4all_calibrate("model.n4a", data, 0.92, small_sample_policy = "error", archive = "r-finite.n4a")
    bad <- tryCatch(nirs4all_calibrate("model.n4a", data, 0.93, small_sample_policy = "error",
                                     archive = "r-refused.n4a"), error = identity)
    stopifnot(inherits(bad, "error"), file.exists("r-finite.n4a"), !file.exists("r-refused.n4a"))
    native <- jsonlite::fromJSON(attr(finite, "native_json"), simplifyVector = FALSE)
    jsonlite::write_json(list(calibration = native$calibration, refusal = conditionMessage(bad)),
                         "r.json", digits = 17, auto_unbox = TRUE)
    quit(status = 0L)
}
model <- nirs4all_load_calibrated("calibrated.n4a")
input <- jsonlite::read_json("input.json", simplifyVector = TRUE)
ids <- input$sample_ids
prediction <- nirs4all_predict_calibrated(model, input$x, ids)
result <- list(prediction = prediction)
if ("y" %in% names(input)) {
    result$metrics <- nirs4all_conformal_metrics(model, prediction, input$y, ids)
    bad <- tryCatch(nirs4all_conformal_metrics(model, prediction, input$y, rev(ids)),
                    error = identity)
    stopifnot(inherits(bad, "error"), grepl("identities", conditionMessage(bad)))
    result$refused <- "identities"
}
jsonlite::write_json(result, "r.json", digits = 17, auto_unbox = TRUE)

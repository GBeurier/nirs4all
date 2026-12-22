# Run the node battery alone, and fail if any of it is skipped.
#
#   Rscript run_battery.R
#
# NIRS4ALL_NODE_BATTERIES names nirs4all-core/conformance/batteries and
# NIRS4ALL_CORE_CLI the native command. Without them the battery skips itself,
# which testthat reports as a success.
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))))
library(testthat)
library(nirs4all)
results <- as.data.frame(test_file(file.path(here, "..", "testthat", "test-node-battery.R"),
                                   reporter = "summary", stop_on_failure = FALSE))
cat(sprintf("%d tests, %d failed, %d skipped\n", nrow(results),
            sum(results$failed > 0 | results$error), sum(results$skipped)))
if (!nrow(results) || any(results$skipped) || any(results$failed > 0) || any(results$error)) quit(status = 1L)

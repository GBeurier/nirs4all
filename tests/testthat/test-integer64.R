# integer64 keeps 64 bits in a double. Read as a double, 5 is 2.5e-323: a model
# was fitted on values near zero without any message.
for (state in c("without", "with")) test_that(paste("integer64 inputs equal the same doubles", state, "bit64 loaded"), {
  if (state == "with") skip_if_not_installed("bit64")
  output <- tempfile(fileext = ".rds")
  on.exit(unlink(output))
  log <- system2(file.path(R.home("bin"), "Rscript"),
    shQuote(c("--vanilla", normalizePath(test_path("..", "helpers", "integer64_cases.R")), state, output)),
    stdout = TRUE, stderr = TRUE,
    env = paste0("R_LIBS=", shQuote(paste(.libPaths(), collapse = .Platform$path.sep))))
  expect_true(file.exists(output), info = paste(log, collapse = "\n"))
  result <- readRDS(output)
  expect_identical(result$loaded, state == "with")
  for (name in names(result$cases))
    expect_identical(result$cases[[name]][[2L]], result$cases[[name]][[1L]], info = name)
  skip_if_not_installed("ranger")  # the cases above then have no weights
})

test_that("AOM chooses the first derivative for the slope", {
  skip_without_core()
  path <- file.path(Sys.getenv("NIRS4ALL_CONFORMANCE"), "functions", "choices.json")
  skip_if_not(file.exists(path))
  case <- jsonlite::fromJSON(path)
  run <- nirs4all_run(list(list(model = case$model)), list(X = case$X, y = case$y), save_artifacts = FALSE)
  rows <- nirs4all_results(run, "choices")
  expect_length(rows, 1L)
  entries <- rows[[1L]]$entries
  expect_identical(unlist(entries$operator_names), case$operator_names)
  expect_equal(entries$selected_operator_index, case$selected_operator_index)
  expect_equal(unlist(entries$operator_scores), as.vector(case$operator_scores), tolerance = 1e-10)
})

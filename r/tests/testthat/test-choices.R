test_that("AOM chooses the first derivative for the slope", {
  skip_without_core()
  path <- file.path(Sys.getenv("NIRS4ALL_CONFORMANCE"), "functions", "choices.json")
  skip_if_not(file.exists(path))
  case <- jsonlite::fromJSON(path)
  run <- nirs4all_run(list(list(model = case$model)), list(X = case$X, y = case$y), save_artifacts = FALSE, verbose = 0)
  rows <- run$choices
  entry <- function(name) rows$value[rows$entry == name]
  expect_length(unique(rows$method), 1L)
  read <- function(name) if (is.character(entry(name))) jsonlite::fromJSON(entry(name)) else entry(name)
  expect_identical(entry("operator_names"), paste0("[", paste(case$operator_names, collapse = ", "), "]"))
  expect_equal(as.numeric(read("selected_operator_index")), case$selected_operator_index)
  expect_equal(as.vector(read("operator_scores")), as.vector(case$operator_scores), tolerance = 1e-10)
})

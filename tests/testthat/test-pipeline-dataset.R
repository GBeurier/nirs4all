test_that("a file path or a Formats dataset gives a message that says what to pass", {
  recipe <- list(steps = list(), candidates = list(list()))
  model <- structure(list(native_json = "{}"), class = "nirs4all_native_pipeline")
  formats <- structure(list(X = diag(2), y = 1:2), class = "nirs4all_dataset")
  for (dataset in list("train.json", formats, NULL)) {
    expect_error(nirs4all_run_pipeline(dataset, recipe), "dataset must be an IO dataset record", fixed = TRUE)
    expect_error(nirs4all_pipeline_retrain(model, dataset), "dataset must be an IO dataset record", fixed = TRUE)
  }
  text <- ' {"schema": "nirs4all.dataset.v1"}'
  expect_identical(nirs4all:::.nirs4all_pipeline_dataset(text), text)
})

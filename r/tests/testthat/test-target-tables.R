test_that("the calibration and the partitions follow the named targets", {
  skip_without_core()
  path <- file.path(Sys.getenv("NIRS4ALL_CONFORMANCE"), "functions", "target_tables.json")
  skip_if_not(file.exists(path))
  case <- jsonlite::fromJSON(path)
  cal <- case$calibration
  targets <- as.data.frame(case$targets)
  fit <- function(truth) nirs4all_calibrate_predictions(truth, targets, case$sample_ids, coverages = cal$coverage, training_ids = "other")
  found <- nirs4all_predict_calibrated(fit(as.data.frame(cal$truth)), nirs4all_predictions(as.data.frame(cal$new), c("e", "f")))
  bands <- found$intervals
  expect_equal(bands$upper[bands$target == found$targets[[1L]]], cal$upper[, 1])
  expect_warning(fit(case$position$values), case$position$warning, fixed = TRUE)
  group <- data.frame(site = case$configuration$site)
  X <- as.data.frame(case$X)
  data <- nirs4all_dataset(list(train_x = X, train_y = targets, train_group = group,
                                test_x = X, test_y = as.data.frame(case$configuration$test_y), test_m = group))
  expect_equal(unname(nirs4all_y(data, list(partition = "test"))), case$position$values)
  expect_equal(nirs4all_metadata(data)$site, rep(group$site, 2))
})

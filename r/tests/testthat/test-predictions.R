# The predictions of another program, scored as those of a run.

test_that("given predictions have their scores, and measured values can come later", {
  skip_without_core()
  given <- nirs4all_predictions(c(2, 3, 5), c("a", "b", "c"), measured = c(1, 3, 3), name = "laboratory")
  expect_s3_class(given, "nirs4all_predictions")
  expect_equal(given$score("rmse"), sqrt(5 / 3))
  expect_equal(given$score("mae"), 1)
  expect_equal(given$residuals, c(1, 0, 2))
  scores <- given$scores()
  expect_equal(scores$value[scores$metric == "mae"][[1L]], 1)
  expect_output(print(given), "laboratory")
  later <- nirs4all_predictions(c(2, 3, 5), c("a", "b", "c"))
  expect_null(later$residuals)
  expect_equal(later$with_measured(c(c = 3, a = 1, b = 3))$residuals, c(1, 0, 2))
  expect_equal(later$with_measured(c(1, NA, 3))$score("rmse"), sqrt(5 / 2))
  expect_error(later$with_measured(1:2), "sample_ids")
})

test_that("classes are texts, and probabilities have a column for each", {
  skip_without_core()
  truth <- c("ripe", "green", "ripe", "ripe")
  given <- nirs4all_predictions(c("ripe", "green", "green", "ripe"), measured = truth)
  expect_equal(given$score("accuracy"), 3 / 4)
  # Two of the three ripe ones, and the green one.
  expect_equal(given$score("balanced_accuracy"), (2 / 3 + 1) / 2)
  expect_identical(given$predicted, c("ripe", "green", "green", "ripe"))
  chances <- cbind(ripe = c(0.9, 0.2, 0.4, 0.7), green = c(0.1, 0.8, 0.6, 0.3))
  likely <- nirs4all_predictions(NULL, measured = truth, probabilities = chances)
  expect_identical(as.character(likely$predicted), c("ripe", "green", "green", "ripe"))
  expect_equal(unname(likely$probabilities[, c("ripe", "green")]), unname(chances))
  # Every ripe one has a higher probability than the green one.
  expect_equal(likely$score("roc_auc"), 1)
  even <- nirs4all_predictions(NULL, measured = c("a", "b"), probabilities = cbind(a = c(0.5, 0.5), b = c(0.5, 0.5)))
  expect_equal(even$score("roc_auc"), 0.5)
  wrong <- function(measured, predicted) sum(as.character(measured) != as.character(predicted))
  expect_equal(given$score(wrong), 1)
})

test_that("the scans of a sample are averaged before the scores", {
  skip_without_core()
  scans <- nirs4all_predictions(c(1, 3, 10, 12), c("a", "a", "b", "b"), measured = c(2, 2, 10, 10))
  averaged <- scans$average_scans()
  expect_identical(averaged$sample_ids, c("a", "b"))
  expect_equal(averaged$predicted, c(2, 11))
  expect_equal(as.numeric(averaged$n_scans), c(2, 2))
  expect_equal(averaged$score("rmse"), sqrt(1 / 2))
})

test_that("values with two targets need their names", {
  skip_without_core()
  expect_error(nirs4all_predictions(matrix(1:4, 2)), "name each column of `predicted`")
  expect_error(nirs4all_predictions(matrix(1:4, 2), targets = "oil"), "1 names for the 2 columns")
  named <- nirs4all_predictions(matrix(c(1, 2, 30, 40), 2), targets = c("oil", "ash"), measured = cbind(ash = c(29, 41), oil = c(1, 2)))
  expect_equal(unname(named$residuals), cbind(c(0, 0), c(1, -1)))
})

test_that("the columns of a table become intervals and sets of classes", {
  table <- data.frame(sample_ids = c("a", "b"), lower.0.5 = c(1, 2), upper.0.5 = c(3, 4), lower.0.9 = c(0, -Inf), upper.0.9 = c(5, Inf), check.names = FALSE)
  found <- nirs4all:::.nirs4all_intervals(table, "y")
  expect_identical(found$target, rep("y", 4L))
  expect_identical(found$coverage, c(0.5, 0.5, 0.9, 0.9))
  expect_identical(found$lower, c(1, 2, 0, -Inf))
  names(table)[2:3] <- c("lower.0.5.oil", "upper.0.5.oil")
  expect_identical(nirs4all:::.nirs4all_intervals(table[1:3], c("ash", "oil"))$target, c("oil", "oil"))
  sets <- nirs4all:::.nirs4all_class_sets(data.frame(sample_ids = "b", positions = 2L), list(list(coverage = 0.8, sets = list(list("ripe"), list("ripe", "green")))))
  expect_identical(sets, data.frame(sample_ids = c("b", "b"), coverage = 0.8, class = c("ripe", "green")))
})

test_that("a binary frame keeps every number, text and missing value", {
  columns <- list(n = c(1 / 3, NA, -Inf), k = c(1L, NA, 3L), text = c("\u00e9t\u00e9", NA, ""), kind = factor(c("b", "a", "b")), yes = c(TRUE, FALSE, TRUE))
  back <- nirs4all:::.nirs4all_read_frame(nirs4all:::.nirs4all_write_frame(list(name = "x"), "lines", columns))
  expect_identical(back$record$name, "x")
  table <- back$tables[[1L]]
  expect_identical(table$n, columns$n)
  expect_equal(table$k, columns$k)
  expect_identical(as.character(table$text), columns$text)
  expect_identical(as.character(table$kind), c("b", "a", "b"))
  expect_identical(table$yes, columns$yes)
})

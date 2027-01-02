set.seed(1)
X <- matrix(rnorm(360), 60)
y <- drop(X %*% c(1, -2, 0.5, 0, 1, 3)) + rnorm(60, sd = 0.1)
new <- matrix(rnorm(42), 7)
labels <- c("barley", "rice", "wheat")[findInterval(y, c(-1.5, 1.5)) + 1L]
folds <- nirs4all_controller(split = function(X) split(seq_len(nrow(X)), rep(1:3, length.out = nrow(X))))
frame <- function(M) { M <- as.data.frame(M); names(M) <- paste0("band", seq_len(ncol(M))); M }
run <- function(recipe, target = y) {
  expect_warning(result <- nirs4all_run(recipe, list(X = X, y = target), random_state = 1, verbose = 0), "was trained before this run")
  result
}

test_that("a recipe uses a trained R model as it is, and the exported model holds it", {
  skip_without_core()
  # A model of -y: a run that trains it again would predict y.
  model <- lm(target ~ ., data = cbind(frame(X), target = -y))
  file <- tempfile(fileext = ".rds")
  saveRDS(model, file)
  expected <- unname(predict(model, frame(new)))
  expect_equal(nirs4all_predict(file, new)$predicted, expected)
  for (step in list(file, list(model = file), list(model = nirs4all_trained(model)), nirs4all_trained(file))) {
    result <- run(list(folds, step))
    expect_equal(nirs4all_predict(result, new)$predicted, expected)
  }
  exported <- tempfile(fileext = ".n4a")
  nirs4all_export(run(list(folds, list(model = file))), exported)
  unlink(file)
  expect_equal(nirs4all_predict(exported, new)$predicted, expected)
  expect_warning(again <- nirs4all_retrain(exported, list(X = X[1:40, ], y = y[1:40])), "was trained before this run")
  expect_equal(nirs4all_predict(again, new)$predicted, expected)
})

test_that("a trained transformation prepares the data", {
  skip_without_core()
  pca <- prcomp(X[1:30, ], rank. = 2)
  file <- tempfile(fileext = ".rds")
  saveRDS(pca, file)
  columns <- function(M) frame(unname(predict(pca, M)))
  expected <- unname(predict(lm(y ~ ., data = cbind(columns(X), y = y)), columns(new)))
  for (step in list(nirs4all_trained(pca), list(preprocessing = file)))
    expect_equal(nirs4all_predict(run(list(step, folds, nirs4all_operator("stats::lm"))), new)$predicted, expected)
})

test_that("a trained classifier keeps its classes", {
  skip_without_core()
  skip_if_not_installed("randomForest")
  model <- randomForest::randomForest(frame(X), factor(labels), ntree = 20)
  scores <- predict(model, frame(new), type = "prob")
  result <- run(list(folds, list(model = nirs4all_trained(model))), labels)
  answer <- nirs4all_predict(result, new)
  expect_equal(unname(answer$probabilities), unname(unclass(scores)), ignore_attr = TRUE)
  expect_equal(answer$classes, colnames(scores))
  other <- randomForest::randomForest(frame(X), factor(ifelse(y > 0, "maize", "rice")), ntree = 5)
  expect_error(suppressWarnings(nirs4all_run(list(folds, list(model = nirs4all_trained(other))), list(X = X, y = labels))), "knows the class `maize`")
})

test_that("trained objects of several libraries predict as their library does", {
  skip_without_core()
  trained <- function(object) nirs4all_predict(nirs4all_trained(object), new)$predicted
  data <- cbind(frame(X), y = y)
  if (requireNamespace("pls", quietly = TRUE)) {
    expect_equal(trained(pls::plsr(y ~ X, ncomp = 3)), drop(predict(pls::plsr(y ~ X, ncomp = 3), new, ncomp = 3)), ignore_attr = TRUE)
  }
  if (requireNamespace("rpart", quietly = TRUE)) {
    expect_equal(trained(rpart::rpart(y ~ ., data)), unname(predict(rpart::rpart(y ~ ., data), frame(new))))
    grown <- rpart::rpart(y ~ ., transform(data, y = factor(labels)))
    expect_equal(trained(grown), as.character(predict(grown, frame(new), type = "class")))
  }
  if (requireNamespace("glmnet", quietly = TRUE)) {
    path <- glmnet::glmnet(X, y)
    expect_error(nirs4all_trained(path), "one for each lambda")
    step <- nirs4all_trained(path, predict = function(object, X) predict(object, X, s = 0.1))
    expect_equal(nirs4all_predict(step, new)$predicted, drop(predict(path, new, s = 0.1)), ignore_attr = TRUE)
  }
  if (requireNamespace("parsnip", quietly = TRUE)) {
    fitted <- parsnip::fit(parsnip::set_engine(parsnip::linear_reg(), "lm"), y ~ ., data)
    expect_equal(trained(fitted), predict(fitted, frame(new))[[1L]])
  }
  if (requireNamespace("caret", quietly = TRUE)) {
    fitted <- caret::train(frame(X), y, method = "lm", trControl = caret::trainControl(method = "none"))
    expect_equal(trained(fitted), unname(predict(fitted, frame(new))))
  }
  if (requireNamespace("MASS", quietly = TRUE)) {
    fitted <- MASS::lda(frame(X), labels)
    expect_equal(trained(fitted), as.character(predict(fitted, frame(new))$class))
  }
  positive <- glm(y ~ ., binomial, transform(data, y = factor(ifelse(labels == "rice", "rice", "other"))))
  expect_equal(nirs4all_predict(nirs4all_trained(positive), new)$probabilities[, "rice"], unname(predict(positive, frame(new), type = "response")))
  expect_error(nirs4all_trained(as.Date("2027-01-01")), "has no `predict`")
  expect_error(nirs4all_predict(nirs4all_trained(lm(y ~ ., data)), new[, 1:4]), "trained on 6 columns, and receives 4")
  expect_error(nirs4all_trained("absent.rds"), "no model file")
})

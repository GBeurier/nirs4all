source(test_path("..", "helpers", "core_roles.R"), local = TRUE)

# Kennard-Stone holdout and ridge in base R: the reference for the owner run.
kennard_stone <- function(X, n_train) {
  distance <- as.matrix(stats::dist(X))
  chosen <- as.vector(which(distance == max(distance), arr.ind = TRUE)[1L, ])
  while (length(chosen) < n_train) {
    rest <- setdiff(seq_len(nrow(X)), chosen)
    nearest <- apply(distance[rest, chosen, drop = FALSE], 1L, min)
    chosen <- c(chosen, rest[which.max(nearest)])
  }
  unname(chosen)
}
# Ridge with the defaults of `n4m.Ridge`: X and y centred, X not scaled.
ridge <- function(X, y, X_new, alpha) {
  Z <- scale(X, scale = FALSE)
  beta <- solve(crossprod(Z) + alpha * diag(ncol(X)), crossprod(Z, y - mean(y)))
  as.vector(scale(X_new, attr(Z, "scaled:center"), FALSE) %*% beta) + mean(y)
}

fixture <- function() {
  set.seed(20261222)
  X <- matrix(stats::rnorm(80), 20, 4)
  list(X = X, y = as.vector(X %*% c(1, -2, 0.5, 0.25)) + stats::rnorm(20, sd = 0.1),
       ids = sprintf("scan-%02d", c(20:11, 1:10)))
}
holdout <- list(pipeline = list(
  list(class = "n4m.KennardStone", params = list(test_size = 0.3)),
  list(model = list(class = "n4m.Ridge", params = list(alpha = 0.5)))))
training <- list(pipeline = holdout$pipeline[2L])
refused <- function(dataset, message, source = training)
  expect_error(nirs4all_run_portable_pipeline(source, dataset), message)

test_that("a plain-list dataset keeps its declared sample IDs under row permutation", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  train <- kennard_stone(data$X, 14L)
  held <- setdiff(seq_len(20L), train)
  expected <- setNames(ridge(data$X[train, ], data$y[train], data$X[held, ], 0.5), data$ids[held])

  for (order in list(1:20, c(7:20, 1:6), rev(1:20))) {
    result <- nirs4all_run_portable_pipeline(holdout,
      list(X = data$X[order, ], y = data$y[order], sample_ids = data$ids[order]))
    expect_identical(result$identities$kind, "declared")
    expect_identical(unlist(result$identities$sample_ids), data$ids[order])
    evaluated <- unlist(result$identities$evaluation_sample_ids)
    expect_setequal(evaluated, names(expected))
    expect_setequal(unlist(result$identities$training_sample_ids), data$ids[train])
    expect_equal(unlist(result$variants[[1L]]$predictions), unname(expected[evaluated]),
                 tolerance = 1e-10)
  }
  positional <- nirs4all_run_portable_pipeline(training, list(X = data$X, y = data$y))
  expect_identical(positional$identities$kind, "positional")
})

test_that("names that Core does not take keep the run, with a warning", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  plain <- nirs4all_run_portable_pipeline(holdout, list(X = data$X, y = data$y))
  for (name in c("\u00e9t\u00e9", "scan 1", "plot/1", "a:1", strrep("a", 129L))) {
    dataset <- list(X = data$X, y = data$y, sample_ids = replace(data$ids, 3L, name))
    expect_warning(result <- nirs4all_run_portable_pipeline(holdout, dataset), name, fixed = TRUE)
    expect_identical(result$identities, plain$identities)
    expect_identical(result$variants, plain$variants)
  }
})

test_that("sample IDs are converted exactly or refused", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  declared <- function(ids) unlist(nirs4all_run_portable_pipeline(training,
    list(X = data$X, y = data$y, sample_ids = ids))$identities$sample_ids)
  expect_identical(declared(c(100000, 2^53 - 1, 1:18)),
                   c("100000", "9007199254740991", as.character(1:18)))
  expect_identical(declared(20:1), as.character(20:1))
  expect_identical(declared(factor(data$ids)), data$ids)
  expect_identical(declared(as.list(data$ids)), data$ids)
  expect_identical(declared(c("9007199254740993", data$ids[-1L]))[1L], "9007199254740993")

  bad <- function(ids, message)
    refused(list(X = data$X, y = data$y, sample_ids = ids), message)
  bad(replace(data$ids, 3L, data$ids[1L]), "'scan-20' is repeated")
  bad(replace(data$ids, 3L, NA), "must not be missing or empty")
  bad(replace(data$ids, 3L, " "), "must not be missing or empty")
  bad(data$ids[-1L], "19 for 20 rows")
  # 2^53 + 1 is not a double: it is already rounded to 2^53 here.
  bad(c(9007199254740993, 1:19), "2\\^53 or more")
  bad(c(1.5, 1:19), "strings or integers")
  bad(c(NA, 1:19), "must not be missing or empty")
  bad(c(NA, 1:19 + 0), "without missing values")
  bad(rep(c(TRUE, FALSE), 10L), "strings or integers")
  bad(as.list(replace(as.list(data$ids), 3L, list(NULL))), "one string or one integer")
  if (requireNamespace("bit64", quietly = TRUE))
    expect_identical(declared(c(bit64::as.integer64("9007199254740993"),
      bit64::as.integer64(1:19)))[1L], "9007199254740993")
})

test_that("row names that contradict the declared rows are refused", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  named <- data$X; rownames(named) <- rev(data$ids)
  refused(list(X = named, y = data$y, sample_ids = data$ids), "dataset X is not aligned")
  refused(list(X = data$X, y = setNames(data$y, rev(data$ids)), sample_ids = data$ids),
          "dataset y is not aligned")
  refused(list(X = named, y = setNames(data$y, data$ids)), "dataset y is not aligned")
  # Labels of another kind (a scan name beside a sample ID) are not a conflict.
  rownames(named) <- paste0("file", 1:20)
  expect_length(nirs4all_run_portable_pipeline(training,
    list(X = named, y = data$y, sample_ids = data$ids))$variants, 1L)
})

test_that("dense X layouts agree and malformed ones are refused", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  expected <- ridge(data$X, data$y, data$X, 0.5)
  rows <- lapply(1:20, function(i) data$X[i, ])
  layouts <- list(matrix = data$X, frame = as.data.frame(data$X), rows = rows,
                  json = lapply(rows, as.list))
  for (X in layouts)
    expect_equal(unlist(nirs4all_run_portable_pipeline(training,
      list(X = X, y = data$y, rows = 20L, cols = 4L))$variants[[1L]]$predictions), expected,
      tolerance = 1e-10)
  expect_equal(unlist(nirs4all_run_portable_pipeline(training,
    list(X = as.vector(t(data$X)), y = data$y, rows = 20L, cols = 4L))$variants[[1L]]$predictions),
    expected, tolerance = 1e-10)

  refused(list(X = replace(rows, 5L, list(1:2)), y = data$y), "same number")
  holes <- lapply(rows, as.list); holes[[2L]][3L] <- list(NULL)
  refused(list(X = holes, y = data$y), "same number")
  refused(list(X = data$X, y = data$y, rows = 10L), "rows differs from X")
  refused(list(X = as.vector(t(data$X)), y = data$y, rows = 20L, cols = 3L), "matching rows and cols")
  refused(list(X = cbind(as.data.frame(data$X[, -1L]), label = "a"), y = data$y), "numeric columns")
})

test_that("a target that is not one number per row is refused", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  # as.numeric(factor) returns level codes, not the values.
  refused(list(X = data$X, y = factor(round(data$y, 1))), "must be numeric")
  refused(list(X = data$X, y = as.character(data$y)), "must be numeric")
  refused(list(X = data$X, y = cbind(data$y, data$y)), "one target")
  refused(list(X = data$X, y = matrix(data$y[1:10], 5L, 2L)), "one target")
  refused(list(X = data$X, y = replace(as.list(data$y), 4L, list(NULL))), "one numeric target")
  refused(list(X = data$X, y = replace(data$y, 4L, NA)), "finite")
  refused(list(X = data$X, y = data$y[-1L]), "row-aligned")
  refused(list(X = data$X, yield = data$y), "must contain X and y")
})

test_that("a dataset field without effect is named in a warning", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  expected <- ridge(data$X, data$y, data$X, 0.5)
  # Version 0.11.1 ran this call; the extra field never had an effect.
  expect_warning(result <- nirs4all_run_portable_pipeline(training,
    list(X = data$X, y = data$y, note = "abc")), "without effect: \"note\"", fixed = TRUE)
  expect_equal(unlist(result$variants[[1L]]$predictions), expected, tolerance = 1e-10)
})

test_that("the exact owner JSON of a portable run is available", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  metadata <- lapply(1:20, function(i) list(barcode = i, tags = list("a")))
  result <- nirs4all_run_portable_pipeline(training,
    list(X = data$X, y = data$y, sample_ids = data$ids, metadata = metadata))
  json <- nirs4all_native_json(result)
  expect_true(jsonlite::validate(json))
  # The one-element array and the integer survive in the text.
  expect_match(gsub("\\s", "", json), '"barcode":20,"tags":["a"]', fixed = TRUE)
  exact <- jsonlite::fromJSON(json, simplifyVector = FALSE)
  expect_identical(exact$identities$sample_ids, as.list(data$ids))
  expect_error(nirs4all_native_json(list(a = 1)), "no owner JSON")
})

test_that("a sample filter removes outlying labels from the training rows only", {
  skip_if_not(core_available, "nirs4all-core-archive")
  data <- fixture()
  train <- kennard_stone(data$X, 14L)
  # One outlier on each side of the split.
  data$y[c(train[3L], setdiff(1:20, train)[2L])] <- 30
  recipe <- list(pipeline = append(holdout$pipeline, after = 1L, list(
    list(class = "n4m:filters.y_outlier", params = list(method = "zscore", threshold = 2.5)))))
  result <- nirs4all_run_portable_pipeline(recipe, list(X = data$X, y = data$y))
  held <- result$split$testIndices + 1L
  expect_setequal(held, setdiff(1:20, train))
  kept <- setdiff(train, train[3L])
  expect_equal(result$selected$predictions, ridge(data$X[kept, ], data$y[kept], data$X[held, ], 0.5),
               tolerance = 1e-12)
  expect_equal(result$targets, data$y[held])
  # The owner decides where a filter may stand; a local fitted pipeline has none.
  expect_error(nirs4all_run_portable_pipeline(list(pipeline = recipe$pipeline[c(2L, 1L, 3L)]),
                                              list(X = data$X, y = data$y)), "after the splitter")
  expect_error(nirs4all_pipeline_from_portable(list(pipeline = recipe$pipeline[2:3])), "unsupported portable")
})

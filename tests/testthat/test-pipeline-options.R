# The options of a run that Core reads: scores by sample, the file of a search, and new rows
# in a dataset. R only writes them in the request.
source(test_path("..", "helpers", "core_roles.R"), local = TRUE)

# Ten samples with three scans each, in the sources `vis` and `nir`.
scans <- function(partition = "train") {
  set.seed(3)
  n <- 30L
  sample <- rep(sprintf("p%02d", 1:10), each = 3L)
  level <- rep(stats::rnorm(10L), each = 3L)
  ids <- as.list(sprintf("s%02d", seq_len(n)))
  empty <- setNames(list(), character())
  source <- function(name, columns) {
    x <- outer(level, seq_len(columns)) + matrix(stats::rnorm(n * columns, sd = 0.1), n)
    list(name = name, sample_ids = ids, representation_id = "tabular_numeric",
      axes = list("sample", "feature"), feature_names = NULL, axis_units = empty, axis_coordinates = empty,
      array = list(dtype = "float64", shape = list(n, columns),
                   values = lapply(seq_len(n), function(i) as.list(x[i, ]))))
  }
  dataset <- list(schema = "nirs4all.multimodal-dataset", schema_version = 1L, name = "scans",
    sample_ids = ids, task_type = "regression", target_names = list("y"),
    sources = list(source("vis", 4L), source("nir", 3L)),
    y = list(dtype = "float64", shape = list(n), values = as.list(level)), groups = NULL,
    metadata = list(plant = as.list(sample)),
    partitions = list(dtype = "<U5", shape = list(n), values = as.list(rep(partition, n))))
  list(schema = "nirs4all.dataset.v1", schema_version = 1L, origin_ids = as.list(sample),
       fold_ids = if (partition == "train") as.list(rep(rep(c("a", "b"), each = 3L), 5L)) else rep(list(NULL), n),
       dataset = dataset)
}
ridge <- list(class = "n4m:models.regularized.ridge", params = list(alpha = 1))
recipe <- function(..., tuning = NULL) {
  made <- list(schema = "dag-ml.pipeline-dsl.v1", dsl = list(..., list(model = ridge)))
  if (!is.null(tuning)) made$tuning <- tuning
  made
}
values <- function(prediction) unlist(prediction$outputs[[1L]]$predictions[[1L]]$values)

test_that("a model of two sources predicts the rows of a dataset, and scores by sample", {
  skip_if_not(core_available, "nirs4all-core-archive")
  model <- nirs4all_run_pipeline(scans(), recipe(list(class = "n4m:preprocessing.scaling.standard_scale")),
                                 aggregate = list(column = "plant", method = "mean"))
  rows <- jsonlite::fromJSON(model$native_json, simplifyVector = FALSE)$results$predictions
  by_sample <- Filter(function(row) !is.null(row$aggregation), rows)
  expect_gt(length(by_sample), 0L)
  for (row in by_sample) expect_true(all(unlist(row$aggregation$unit_sizes) == 3L))

  new <- scans("test")
  predicted <- values(nirs4all_pipeline_predict(model, dataset = new))
  expect_length(predicted, 30L)
  expect_gt(stats::cor(predicted, unlist(new$dataset$y$values)), 0.99)
  expect_error(nirs4all_pipeline_predict(model, matrix(0, 1L, 7L)), "reads the sources", fixed = TRUE)
  expect_error(nirs4all_pipeline_predict(model, matrix(0, 1L, 7L), dataset = new),
               "dataset holds the rows, the sample names and the metadata", fixed = TRUE)
})

test_that("a search continues from its file", {
  skip_if_not(core_available, "nirs4all-core-archive")
  file <- tempfile(fileext = ".json")
  on.exit(unlink(file))
  search <- function(trials, ...) {
    tuning <- list(n_trials = trials, sampler = "random", seed = 5L,
                   space = list(model.alpha = list(type = "float", low = 0.01, high = 10)))
    model <- nirs4all_run_pipeline(scans(), recipe(tuning = tuning), ...)
    trials <- jsonlite::fromJSON(model$native_json, simplifyVector = FALSE)$results$manifest$run$searches[[1L]]$trials
    vapply(trials, function(trial) c(trial$params$model.alpha, trial$score), c(0, 0))
  }
  whole <- search(6L)
  search(3L, search_checkpoint = file)
  expect_true(file.exists(file))
  expect_identical(search(6L, search_checkpoint = file), whole)
})

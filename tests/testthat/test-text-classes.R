# Classes given by name: Core numbers them and gives the names back.
source(test_path("..", "helpers", "core_roles.R"), local = TRUE)

# Twelve spectra of three cereals in three bands; the cereal sets the middle band.
cereal_record <- function(classes, partition = "train") {
  n <- length(classes)
  ids <- as.list(sprintf("s%02d", seq_len(n)))
  code <- match(as.character(classes), c("Avoine", "bl\u00e9", "\u00e9peautre"))
  x <- cbind(seq_len(n) / 10, code + seq_len(n) / 100, cos(seq_len(n)))
  dataset <- list(schema = "nirs4all.multimodal-dataset", schema_version = 1L, name = "cereals",
    sample_ids = ids, task_type = "classification", target_names = list("cereal"),
    sources = list(list(name = "spectra", sample_ids = ids, representation_id = "tabular_numeric",
      axes = list("sample", "feature"), feature_names = NULL,
      axis_units = setNames(list(), character()), axis_coordinates = setNames(list(), character()),
      array = list(dtype = "float64", shape = list(n, 3L),
                   values = lapply(seq_len(n), function(i) as.list(x[i, ]))))),
    y = list(dtype = "<U8", shape = list(n), values = classes), groups = NULL,
    partitions = list(dtype = "<U7", shape = list(n), values = as.list(rep(partition, n))))
  list(schema = "nirs4all.dataset.v1", schema_version = 1L, origin_ids = ids,
       fold_ids = as.list(rep(c("a", "b"), each = 3L, length.out = n)), dataset = dataset)
}
names_of <- rep(c("\u00e9peautre", "bl\u00e9", "Avoine"), 4L)

test_that("a factor and a character vector write the names of the classes", {
  text <- nirs4all:::.nirs4all_json(cereal_record(names_of))
  expect_match(enc2utf8(text), "\u00e9peautre", fixed = TRUE)
  expect_identical(nirs4all:::.nirs4all_json(cereal_record(factor(names_of))), text)
})

test_that("a model of named classes gives the names back, also from its file", {
  skip_if_not(core_available)
  recipe <- list(steps = list(list(method_id = "models.classification.pls_lda", role = "classifier",
    params = list(n_components = 2L, solver = "simpls"))), candidates = list(setNames(list(), character())))
  record <- cereal_record(factor(names_of))
  # The three classes are far apart in the middle band.
  model <- nirs4all_run_pipeline(record, recipe)
  x <- do.call(rbind, lapply(record$dataset$sources[[1L]]$array$values, unlist))
  answer <- nirs4all_pipeline_predict(model, x[1:3, ], sample_ids = c("q1", "q2", "q3"))
  expect_identical(unlist(answer$labels), names_of[1:3])
  expect_identical(unlist(answer$class_labels), c("Avoine", "bl\u00e9", "\u00e9peautre"))

  directory <- tempfile("text-classes-")
  dir.create(directory)
  on.exit(unlink(directory, recursive = TRUE))
  path <- file.path(directory, "train.json")
  writeLines(nirs4all:::.nirs4all_json(record), path, useBytes = TRUE)
  produced <- nirs4all_n4a_produce(path, recipe, archive = file.path(directory, "model.n4a"),
                                   embed_training_record = TRUE)
  predicted <- nirs4all_n4a_predict(nirs4all_n4a_inspect(produced$path))
  expect_identical(predicted$labels, names_of)
  expect_identical(predicted$class_labels, c("Avoine", "bl\u00e9", "\u00e9peautre"))
  expect_identical(predicted$class_labels[predicted$values[, 1L] + 1L], predicted$labels)
})

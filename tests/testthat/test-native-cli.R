source(test_path("..", "helpers", "core_roles.R"), local = TRUE)

test_that("a dataset uses NIRS4ALL_CORE_CLI, not another version on PATH", {
  cli <- Sys.getenv("NIRS4ALL_CORE_CLI")
  skip_if(!nzchar(cli), "NIRS4ALL_CORE_CLI is not set")
  skip_on_os("windows")
  directory <- tempfile("other-core-"); dir.create(directory)
  other <- file.path(directory, "nirs4all-core-archive")
  writeLines(c("#!/bin/sh", "echo 'another Core version' >&2", "exit 3"), other)
  Sys.chmod(other, "755")
  path <- Sys.getenv("PATH")
  on.exit({ Sys.setenv(PATH = path); unlink(directory, recursive = TRUE) })
  Sys.setenv(PATH = paste(directory, path, sep = .Platform$path.sep))
  ids <- as.list(c("a", "b", "c"))
  data <- nirs4all_dataset(list(
    schema = "nirs4all.dataset.v1", schema_version = 1L, origin_ids = ids,
    fold_ids = vector("list", 3L),
    dataset = list(
      schema = "nirs4all.multimodal-dataset", schema_version = 1L, name = "spectra",
      task_type = "regression", sample_ids = ids, target_names = list("y"),
      sources = list(list(
        name = "nir", sample_ids = ids, representation_id = "tabular_numeric",
        axes = list("sample", "feature"), feature_names = NULL,
        axis_units = structure(list(), names = character()),
        axis_coordinates = structure(list(), names = character()),
        array = list(dtype = "float64", shape = list(3L, 2L),
                     values = list(list(1, 2), list(3, 4), list(5, 7))))),
      y = list(dtype = "float64", shape = list(3L), values = list(1, 2, 3)),
      groups = NULL,
      partitions = list(dtype = "<U5", shape = list(3L),
                        values = list("train", "train", "train")))))
  expect_identical(data$core_cli, normalizePath(cli))
})

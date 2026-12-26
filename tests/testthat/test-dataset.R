# The values of R and those that Core reads: types, missing values, names and orders.
record <- function(...) jsonlite::fromJSON(nirs4all_dataset(...)$record, simplifyVector = FALSE)$dataset
sent <- function(X) do.call(rbind, lapply(record(X)$sources[[1L]]$array$values, function(row)
  vapply(row, function(cell) if (is.null(cell)) NA_real_ else as.numeric(cell), 0)))
X <- example$X
y <- example$y
ids <- example$ids

test_that("every digit of a matrix goes out, and NA is a missing value", {
  digits <- matrix(c(1 / 3, 1 + 2^-52, 2^-1060, pi * 1e300, -0.1, NA), 2L)
  expect_identical(sent(digits), digits)
  expect_identical(sent(matrix(1:6, 2L)), matrix(as.numeric(1:6), 2L))
  expect_identical(sent(as.data.frame(X)), unname(X))
  expect_error(nirs4all_dataset(replace(X, 3L, Inf)), "infinite value")
  expect_error(nirs4all_dataset(data.frame(a = 1:2, b = c("x", "y"))), "no numbers: b")
  expect_error(nirs4all_dataset(X[1L, ]), "matrix(x, 1)", fixed = TRUE)
  expect_error(nirs4all_dataset(X, y[-1L]), "35 values for 36 rows")
})

test_that("integer64 is read as its number, with and without bit64", {
  five <- structure(c(2.5e-323, 5e-324), class = "integer64")  # The bits of 5 and 1.
  expect_identical(record(matrix(1:2, 2L), five)$y$values, list(5L, 1L))
  expect_identical(record(matrix(1:2, 2L), metadata = list(plot = five))$metadata$plot, list(5L, 1L))
  skip_if_not_installed("bit64")
  expect_identical(record(data.frame(a = bit64::as.integer64(c(5, -7))))$sources[[1L]]$array$values, list(list(5L), list(-7L)))
  expect_error(nirs4all_dataset(matrix(1:2, 2L), bit64::as.integer64(c("9007199254740993", "1"))), "2^53", fixed = TRUE)
  expect_identical(unlist(record(matrix(1:2, 2L), sample_ids = bit64::as.integer64(c("9007199254740993", "1")))$sample_ids), c("9007199254740993", "1"))
})

test_that("sample names are exact, unique, and the same for the rows of X and y", {
  names_of <- function(ids) unlist(record(X[seq_along(ids), ], sample_ids = ids)$sample_ids)
  expect_identical(names_of(c(100000, 2^53 - 1, 3)), c("100000", "9007199254740991", "3"))
  expect_identical(names_of(factor(c("b", "a"))), c("b", "a"))
  expect_identical(names_of(list("\u00e9t\u00e9 1", "plot/2")), c("\u00e9t\u00e9 1", "plot/2"))
  expect_identical(unlist(record(X[1:2, ])$sample_ids), c("s0", "s1"))
  expect_identical(unlist(record(X[1:2, ], metadata = data.frame(sample_id = c("p", "q")))$sample_ids), c("p", "q"))
  refused <- function(ids, text) expect_error(nirs4all_dataset(X[1:3, ], sample_ids = ids), text)
  refused(c("a", "a", "b"), "is repeated")
  refused(c("a", NA, "b"), "missing or empty")
  refused(c("a", "b"), "2 for 3 rows")
  refused(c(2^53, 1, 2), "2\\^53")
  refused(c(1.5, 1, 2), "strings or integers")
  named <- structure(X, dimnames = list(rev(ids), NULL))
  expect_error(nirs4all_dataset(named, y, ids), "X is not aligned")
  expect_error(nirs4all_dataset(X, stats::setNames(y, rev(ids)), ids), "y is not aligned")
  # Names of another kind, as the files of the scans, are not those of the samples.
  rownames(named) <- paste0("file", 1:36)
  expect_identical(unlist(record(named, y, ids)$sample_ids), ids)
})

test_that("factors, text and logical values are classes, and numbers are measured values", {
  known <- record(X, example$label)
  expect_identical(known$task_type, "classification")
  expect_identical(unlist(known$y$values), as.character(example$label))
  expect_identical(record(X, y > 0)$task_type, "classification")
  expect_null(record(X, y)$task_type)
  expect_identical(record(X, rep(1:2, 18L), task_type = "classification")$y$dtype, "int64")
  expect_error(nirs4all_dataset(X, y, task_type = "classification"), "whole numbers")
  expect_identical(unlist(record(X, example$two)$target_names), c("first", "second"))
  part <- record(X, replace(y, 2L, NA))
  expect_identical(which(!unlist(part$target_mask$values)), 2L)
  expect_error(nirs4all_dataset(X, replace(y, 2L, Inf)), "infinite value")
})

test_that("metadata keeps its types, its dates and its missing cells", {
  cells <- record(X[1:3, ], metadata = data.frame(site = factor(c("a", NA, "\u00e9")), day = as.Date("2026-01-02") + 0:2,
    dose = c(0.1, NaN, 2), dry = c(TRUE, NA, FALSE), note = c("x", "", "z")))$metadata
  expect_identical(cells$site, list("a", NULL, "\u00e9"))
  expect_identical(cells$day, list("2026-01-02", "2026-01-03", "2026-01-04"))
  expect_identical(cells$dose, list(0.1, NULL, 2L))
  expect_identical(cells$dry, list(TRUE, NULL, FALSE))
  expect_identical(cells$note, list("x", NULL, "z"))
  expect_error(nirs4all_dataset(X, metadata = list(1:36)), "named columns")
  expect_error(nirs4all_dataset(X, metadata = list(site = 1:3)), "`site` needs one value for each of the 36 rows")
})

test_that("columns keep their names, and wavelengths their unit", {
  bands <- structure(X[, 1:3], dimnames = list(NULL, c("1100", "1102.5", "1105")))
  source <- record(bands, wavelengths = c(1100, 1102.5, 1105), unit = "nm")$sources[[1L]]
  expect_identical(unlist(source$feature_names), colnames(bands))
  expect_identical(source$axis_units$feature, "nm")
  expect_identical(unlist(source$axis_coordinates$feature), c(1100, 1102.5, 1105))
  expect_error(nirs4all_dataset(X, wavelengths = 1:3), "3 positions for 5 columns")
  several <- record(list(nir = X, vis = X[, 1:2]))
  expect_identical(vapply(several$sources, `[[`, "", "name"), c("nir", "vis"))
  expect_error(nirs4all_dataset(list(X, X)), "name each source")
  expect_output(print(nirs4all_dataset(X, y, name = "corn")), "corn: 36 samples, sources spectra")
})

test_that("the names of the classes and of the targets come back", {
  skip_without_core()
  classes <- factor(c(low = "faible", mid = "\u00e9lev\u00e9", high = "tr\u00e8s haut")[as.character(example$label)])
  run <- example_run(nirs4all_operator("n4m:models.sparse.sparse_pls_da", n_components = 2L), classes)
  file <- nirs4all_export(run, tempfile(fileext = ".n4a"))
  on.exit(unlink(file))
  found <- suppressWarnings(nirs4all_predict(file, X[1:4, ], ids[1:4]))
  expect_true(all(found$y_pred %in% levels(classes)))
  expect_identical(found$sample_ids, ids[1:4])
  two <- suppressWarnings(nirs4all_predict(example_run(ridge(), example$two), X[1:4, ]))
  expect_identical(two$target_names, c("first", "second"))
  expect_identical(names(as.data.frame(two)), c("sample_id", "first", "second"))
  expect_identical(two$sample_ids, paste0("predict:", 1:4))
})

test_that("a missing value reaches the step that replaces it, and rows without a target do not train", {
  skip_without_core()
  holes <- replace(X, 5L, NA)
  data <- nirs4all_dataset(holes, replace(y, 4L, NA), ids, folds = example_folds)
  expect_error(quiet_run(list(list(model = ridge())), data), "missing values")
  run <- quiet_run(list(list(preprocessing = nirs4all_operator("n4m:preprocessing.scaling.standard_scale"), na_policy = "replace"), list(model = ridge())), data)
  expect_true(all(is.finite(suppressWarnings(nirs4all_predict(run, holes))$y_pred)))
})

test_that("the partition, the groups and the repetitions reach the scores", {
  skip_without_core()
  part <- rep(c("train", "test"), c(27L, 9L))
  plot <- rep(1:12, each = 3L)
  data <- nirs4all_dataset(X, y, ids, metadata = data.frame(plot = plot), repetition = "plot", partition = part, name = "corn")
  run <- quiet_run(list(list(split = "n4m:splitters.spxy_fold", params = list(n_splits = 3L)), list(model = ridge())), data)
  rows <- nirs4all_results(run, "query", filters = list(partition = "test", fold_id = "final"))
  expect_setequal(rows[[1L]]$sample_ids, ids[part == "test"])
  folds <- run$outcome$effective_plan$fold_set$folds
  for (fold in folds) expect_length(intersect(plot[match(unlist(fold$train_sample_ids), ids)], plot[match(unlist(fold$validation_sample_ids), ids)]), 0L)
  expect_error(nirs4all_dataset(X, repetition = "plot"), "no metadata column `plot`")
})

test_that("a file of an instrument is a dataset, and a missing one is named", {
  expect_error(nirs4all_dataset("no-such-file.spc"), "no-such-file.spc")
  skip_if_not_installed("nirs4allformats")
  skip_if_not_installed("nirs4allio")
  file <- tempfile(fileext = ".csv")
  on.exit(unlink(file))
  utils::write.csv(data.frame(sample_id = paste0("p", 1:4), `1100` = 1:4 / 10, `1102` = 2:5 / 10, `1104` = 3:6 / 10, protein = 9:12 + 0.5, check.names = FALSE),
                   file, row.names = FALSE)
  read <- jsonlite::fromJSON(nirs4all_dataset(file, target = "protein")$record, simplifyVector = FALSE)$dataset
  expect_equal(unlist(read$y$values), 9:12 + 0.5)
  expect_equal(unlist(lapply(read$sources[[1L]]$array$values, `[[`, 1L)), 1:4 / 10, tolerance = 1e-6)
})

# The values of R and those that Core reads: types, missing values, names and orders.
record <- function(...) jsonlite::fromJSON(nirs4all_dataset(...)$record, simplifyVector = FALSE)$dataset
sent <- function(X) do.call(rbind, lapply(record(X)$sources[[1L]]$array$values, function(row)
  vapply(row, function(cell) if (is.null(cell)) NA_real_ else as.numeric(cell), 0)))
X <- example$X
y <- example$y
ids <- example$ids

test_that("every digit of a matrix goes out, and NA is a missing value", {
  skip_without_core()
  digits <- matrix(c(1 / 3, 1 + 2^-52, 2^-1060, pi * 1e300, -0.1, NA), 2L)
  expect_identical(sent(digits), digits)
  expect_identical(sent(matrix(1:6, 2L)), matrix(as.numeric(1:6), 2L))
  expect_identical(sent(as.data.frame(X)), unname(X))
  expect_error(nirs4all_dataset(replace(X, 3L, Inf)), "infinite value")
  expect_error(nirs4all_dataset(data.frame(a = 1:2, b = c("x", "y"))), "no numbers: b")
  expect_error(nirs4all_dataset(X[1L, ]), "matrix(x, 1)", fixed = TRUE)
  expect_error(nirs4all_dataset(X, y[-1L]), "same number of rows")
})

test_that("integer64 is read as its number, with and without bit64", {
  skip_without_core()
  five <- structure(c(2.5e-323, 5e-324), class = "integer64")  # The bits of 5 and 1.
  expect_identical(record(matrix(1:2, 2L), five)$y$values, list(5, 1))
  expect_identical(record(matrix(1:2, 2L), metadata = list(plot = five))$metadata$plot, list(5L, 1L))
  # The bits of 3e9 stay a whole number, as the code of a sample.
  long <- structure(3e9 * 2^-1074, class = "integer64")
  expect_match(nirs4all_dataset(matrix(1, 1L), metadata = list(plot = long))$record, "3000000000[^.]")
  skip_if_not_installed("bit64")
  expect_identical(record(data.frame(a = bit64::as.integer64(c(5, -7))))$sources[[1L]]$array$values, list(list(5), list(-7)))
  expect_error(nirs4all_dataset(matrix(1:2, 2L), bit64::as.integer64(c("9007199254740993", "1"))), "2^53", fixed = TRUE)
  expect_identical(unlist(record(matrix(1:2, 2L), sample_ids = bit64::as.integer64(c("9007199254740993", "1")))$sample_ids), c("9007199254740993", "1"))
})

test_that("sample names are exact, unique, and the same for the rows of X and y", {
  skip_without_core()
  names_of <- function(ids) unlist(record(X[seq_along(ids), ], sample_ids = ids)$sample_ids)
  expect_identical(names_of(c(100000, 2^53 - 1, 3)), c("100000", "9007199254740991", "3"))
  expect_identical(names_of(factor(c("b", "a"))), c("b", "a"))
  expect_identical(names_of(list("\u00e9t\u00e9 1", "plot/2")), c("\u00e9t\u00e9 1", "plot/2"))
  expect_identical(unlist(record(X[1:2, ])$sample_ids), c("s0", "s1"))
  expect_identical(unlist(record(X[1:2, ], metadata = data.frame(sample_id = c("p", "q")))$sample_ids), c("p", "q"))
  expect_error(nirs4all_dataset(X[1:3, ], sample_ids = c(2^53, 1, 2)), "2^53", fixed = TRUE)
  named <- structure(X, dimnames = list(rev(ids), NULL))
  expect_error(nirs4all_dataset(named, y, ids), "X is not aligned")
  expect_error(nirs4all_dataset(X, stats::setNames(y, rev(ids)), ids), "y is not aligned")
  # Names of another kind, as the files of the scans, are not those of the samples.
  rownames(named) <- paste0("file", 1:36)
  expect_identical(unlist(record(named, y, ids)$sample_ids), ids)
})

test_that("factor labels and logical cells reach IO without changing other columns", {
  skip_without_core()
  known <- record(X, example$label)
  expect_identical(unlist(known$y$values), as.character(example$label))
  mixed <- record(X, data.frame(y = y, kind = example$label))$y$values
  expect_identical(mixed[[1L]], list(y[1L], as.character(example$label[1L])))
  expect_equal(unlist(record(X, y > 0)$y$values), as.numeric(y > 0))
  expect_identical(unlist(record(X, example$two)$target_names), c("first", "second"))
  part <- record(X, replace(y, 2L, NA))
  expect_identical(which(vapply(part$y$values, is.null, NA)), 2L)
  expect_error(nirs4all_dataset(X, replace(y, 2L, Inf)), "infinite value")
})

test_that("metadata keeps its types, its dates and its missing cells", {
  skip_without_core()
  cells <- record(X[1:3, ], metadata = data.frame(site = factor(c("a", NA, "\u00e9")), day = as.Date("2026-01-02") + 0:2,
    dose = c(0.1, NaN, 2), dry = c(TRUE, NA, FALSE), note = c("x", "", "z")))$metadata
  expect_identical(cells$site, list("a", NULL, "\u00e9"))
  expect_identical(cells$day, list("2026-01-02", "2026-01-03", "2026-01-04"))
  expect_equal(cells$dose, list(0.1, NULL, 2))
  expect_identical(cells$dry, list(TRUE, NULL, FALSE))
  expect_identical(cells$note, list("x", NULL, "z"))
  expect_error(nirs4all_dataset(X, metadata = list(1:36)), "named columns")
  expect_error(nirs4all_dataset(X, metadata = list(site = 1:3)), "'site' must hold one value for each of the 36 rows")
})

test_that("columns keep their names, and wavelengths their unit", {
  skip_without_core()
  bands <- structure(X[, 1:3], dimnames = list(NULL, c("1100", "1102.5", "1105")))
  source <- record(bands, wavelengths = c(1100, 1102.5, 1105), unit = "nm")$sources[[1L]]
  expect_identical(source$axis_units$feature, "nm")
  expect_identical(unlist(source$axis_coordinates$feature), c(1100, 1102.5, 1105))
  # Numbers without a unit are names, as in a file.
  named <- record(as.data.frame(bands))$sources[[1L]]
  expect_identical(unlist(named$feature_names), colnames(bands))
  expect_length(named$axis_coordinates, 0L)
  waves <- structure(X[, 1:2], dimnames = list(NULL, c("5000", "4000")))
  expect_identical(record(waves, unit = "cm-1")$sources[[1L]]$axis_units$feature, "cm-1")
  expect_identical(record(structure(waves, dimnames = list(NULL, c("5000 cm-1", "4000 cm-1"))))$sources[[1L]]$axis_units$feature, "cm-1")
  expect_error(nirs4all_dataset(nirs4all_dataset(waves), unit = "cm-1"), "already holds")
  several <- record(list(nir = X, vis = X[, 1:2]))
  expect_identical(vapply(several$sources, `[[`, "", "name"), c("nir", "vis"))
  expect_identical(vapply(record(list(X, X))$sources, `[[`, "", "name"), c("source_0", "source_1"))
  expect_output(print(nirs4all_dataset(X, y, name = "corn")), "corn: 36 samples, sources spectra")
})

test_that("the names of the classes and of the targets come back", {
  skip_without_core()
  classes <- factor(c(low = "faible", mid = "\u00e9lev\u00e9", high = "tr\u00e8s haut")[as.character(example$label)])
  run <- example_run(nirs4all_operator("n4m:models.sparse.sparse_pls_da", n_components = 2L), classes)
  file <- nirs4all_export(run, tempfile(fileext = ".n4a"))
  on.exit(unlink(file))
  found <- suppressWarnings(nirs4all_predict(file, X[1:4, ], ids[1:4]))
  expect_true(all(found$predicted %in% levels(classes)))
  expect_identical(found$sample_ids, ids[1:4])
  two <- suppressWarnings(nirs4all_predict(example_run(ridge(), example$two), X[1:4, ]))
  expect_identical(two$targets, c("first", "second"))
  expect_identical(colnames(two$predicted), c("first", "second"))
  expect_true(all(c("sample_ids", "predicted.first", "predicted.second") %in% names(as.data.frame(two))))
  expect_identical(two$sample_ids, paste0("predict:", 1:4))
})

test_that("a missing value reaches the step that replaces it, and rows without a target do not train", {
  skip_without_core()
  holes <- replace(X, 5L, NA)
  data <- nirs4all_dataset(holes, replace(y, 4L, NA), ids, folds = example_folds)
  expect_error(quiet_run(list(list(model = ridge())), data), "missing values")
  run <- quiet_run(list(list(preprocessing = nirs4all_operator("n4m:preprocessing.scaling.standard_scale"), na_policy = "replace"), list(model = ridge())), data)
  expect_true(all(is.finite(suppressWarnings(nirs4all_predict(run, holes))$predicted)))
})

test_that("the partition, the groups and the repetitions reach the scores", {
  skip_without_core()
  part <- rep(c("train", "test"), c(27L, 9L))
  plot <- rep(1:12, each = 3L)
  data <- nirs4all_dataset(X, y, ids, metadata = data.frame(plot = plot), repetition = "plot", partition = part, name = "corn")
  run <- quiet_run(list(list(split = "n4m:splitters.spxy_fold", params = list(n_splits = 3L)), list(model = ridge())), data)
  expect_setequal(run$best$score_on(unit = "scan")$predictions("test")$scan_ids, ids[part == "test"])
  learned <- fold_rows(run, "learned")
  predicted <- fold_rows(run)
  expect_length(predicted, 3L)
  for (k in 1:3) expect_length(intersect(plot[match(learned[[k]], ids)], plot[match(predicted[[k]], ids)]), 0L)
  expect_error(nirs4all_dataset(X, repetition = "plot"), "no metadata column `plot`")
})

test_that("groups, folds and units are those of IO, and refusals say what to change", {
  skip_without_core()
  plot <- rep(1:12, each = 3L)
  named <- nirs4all_dataset(X, y, ids, data.frame(plot = plot, field = rep(1:4, each = 9L)), groups = "plot", independent_unit_ids = "field")
  given <- nirs4all_dataset(X, y, ids, groups = plot)
  group_of <- function(data) vapply(jsonlite::fromJSON(data$record, simplifyVector = FALSE)$dataset$groups$values, as.character, "")
  expect_identical(unname(split(ids, group_of(named))), unname(split(ids, group_of(given))))
  numbered <- nirs4all_dataset(X, y, folds = list(list(fold_id = "mine", train_sample_ids = paste0("s", 0:26), validation_sample_ids = paste0("s", 27:35))))
  fold <- nirs4all_dataset_summary(numbered)$folds[[1L]]
  expect_identical(fold$fold_id, "mine")
  expect_identical(unlist(fold$validation_sample_ids), paste0("s", 27:35))
  expect_error(nirs4all_dataset(X, y, folds = list(list(train_sample_ids = "a", validation_sample_ids = "b"))), "names of its samples")
  held <- nirs4all_dataset(X, y, ids, partition = list(train = 1:20, val = 21:28, test = 29:36))
  run <- quiet_run(list(list(model = ridge())), held)
  expect_setequal(fold_rows(run)[[1L]], ids[21:28])
})

test_that("a table, a folder and a configuration are datasets", {
  skip_without_core()
  expect_error(nirs4all_dataset("no-such-file.spc"), "no-such-file.spc")
  folder <- tempfile("corn-")
  dir.create(folder)
  on.exit(unlink(folder, recursive = TRUE))
  path <- function(name) file.path(folder, name)
  bands <- structure(round(X, 4), dimnames = list(NULL, seq(1100, 1108, 2)))
  write <- function(values, name) utils::write.table(values, path(name), sep = ";", row.names = FALSE, quote = FALSE)
  write(cbind(bands[1:27, ], protein = y[1:27]), "corn.csv")
  dir.create(path("parts"))
  for (part in list(list("train", 1:27), list("test", 28:36))) {
    write(bands[part[[2L]], ], file.path("parts", paste0("X", part[[1L]], ".csv")))
    write(data.frame(protein = y[part[[2L]]]), file.path("parts", paste0("Y", part[[1L]], ".csv")))
  }
  read <- function(...) suppressWarnings(nirs4all_dataset(...))
  dataset_of <- function(data) jsonlite::fromJSON(data$record, simplifyVector = FALSE)$dataset
  table <- dataset_of(read(path("corn.csv"), target = "protein"))
  expect_equal(unlist(table$y$values), y[1:27], tolerance = 1e-12)
  expect_equal(do.call(rbind, lapply(table$sources[[1L]]$array$values, unlist)), unname(bands[1:27, ]), tolerance = 1e-6)
  from_folder <- dataset_of(read(path("parts")))
  expect_length(from_folder$sample_ids, 36L)
  given <- list(train_x = path("parts/Xtrain.csv"), train_y = path("parts/Ytrain.csv"), test_x = path("parts/Xtest.csv"), test_y = path("parts/Ytest.csv"))
  expect_equal(unlist(dataset_of(read(given))$y$values), y, tolerance = 1e-12)
  writeLines(c("train_x: parts/Xtrain.csv", "train_y: parts/Ytrain.csv", "test_x: parts/Xtest.csv", "test_y: parts/Ytest.csv"), path("corn.yaml"))
  from_yaml <- read(path("corn.yaml"))
  expect_equal(dataset_of(from_yaml)$sources[[1L]]$array, from_folder$sources[[1L]]$array)
  run <- quiet_run(list(list(split = "kfold", params = list(n_splits = 3L)), list(model = ridge())), from_yaml)
  expect_length(run$best$predictions("test")$sample_ids, 9L)
  expect_error(nirs4all_run(list(list(model = ridge())), path("absent.yaml")), "absent.yaml")
})

test_that("a row table indexes the original R matrix without dropping dimensions", {
  skip_without_core()
  block <- matrix(c(1 / 3, pi, 1e17, 1e-300), 2L)
  data <- nirs4all_dataset(block, c(1.2, 2.3), metadata = list(site = c("A", "B")))
  marked <- nirs4all_set_tag(data, "checked", "s1", TRUE)
  positions <- nirs4all_rows(marked, list(checked = TRUE))
  expect_s3_class(positions, "data.frame")
  expect_identical(positions$position, 2L)
  expect_identical(nirs4all_x(marked, list(checked = TRUE)), block[2L, , drop = FALSE])
  expect_identical(nirs4all_x_rows(marked, c("s1", "s0")), block[2:1, ])
  expect_length(nirs4all_dataset_summary(nirs4all_remove_tag(marked, "checked"))$tags, 0L)
  expect_identical(dim(nirs4all_x(marked, list(site = "C"))), c(0L, 2L))
})

test_that("a new name keeps the folds and edits match sources and bands", {
  skip_without_core()
  A <- cbind("1000" = 1:2, "1010" = 11:12)
  B <- A + 100
  folds <- list(list(fold_id = "mine", train_sample_ids = "s0", validation_sample_ids = "s1"))
  data <- nirs4all_dataset(list(A = A, B = B), 1:2, folds = folds)
  named <- nirs4all_dataset(data, name = "new")
  summary <- nirs4all_dataset_summary(named)
  expect_equal(summary$name, "new")
  expect_equal(summary$folds, nirs4all_dataset_summary(data)$folds)
  expect_equal(summary$folds[[1L]]$fold_id, "mine")
  more <- list(B = B[, 2:1], A = A[, 2:1])
  added <- nirs4all_add_samples(named, more)
  copy <- nirs4all_augment_samples(added, more, "noise", selector = list(sample = c("s0", "s1")))
  expect_equal(unname(nirs4all_x(copy)), unname(do.call(rbind, rep(list(cbind(A, B)), 3L))))
})

test_that("a list of names keeps its R types until IO reads them", {
  skip_without_core()
  expect_identical(unlist(record(X[1:2, ], sample_ids = list("a", 2L))$sample_ids), c("a", "2"))
})

test_that("R column numbers follow bands, measurements and masks", {
  skip_without_core()
  values <- cbind(V1 = c(10, 12), V2 = c(190, 188))
  mask <- cbind(V1 = c(TRUE, FALSE), V2 = c(FALSE, TRUE))
  new <- c("a", "b")
  found <- nirs4all_predictions(values, new)
  turned <- nirs4all_predictions(values[, 2:1], new)
  bare <- record(unname(values), unname(values))
  expect_null(bare$sources[[1L]]$counted)
  expect_null(bare$counted_targets)
  for (table in list(as.matrix, as.data.frame)) {
    original <- table(values)
    reversed <- original[, 2:1]
    shown <- record(original, original)
    expect_null(shown$sources[[1L]]$feature_names)
    expect_true(shown$sources[[1L]]$counted)
    expect_true(shown$counted_targets)
    read <- record(reversed, reversed)
    expect_identical(unlist(read$sources[[1L]]$feature_names), c("V2", "V1"))
    expect_identical(unlist(read$target_names), c("V2", "V1"))
    # Measured columns go to the target of their name, and a missing cell stays missing.
    holes <- table(ifelse(mask, values, NA))
    for (given in list(holes, holes[, 2:1])) {
      expect_equal(unname(found$with_measured(given)$residuals), matrix(c(0, NA, NA, 0), 2))
      expect_equal(unname(turned$with_measured(given)$residuals), matrix(c(NA, 0, 0, NA), 2))
    }
    trained <- nirs4all_dataset(reversed, reversed, task_type = "regression")
    expect_equal(nirs4all_training_columns(trained, original), list(2:1))
    added <- nirs4all_add_targets(nirs4all_add_samples(trained, original, list(partition = "test")), original)
    expected <- unname(rbind(values, values)[, 2:1])
    expect_equal(unname(nirs4all_x(added)), expected)
    expect_equal(unname(nirs4all_y(added)), expected)
  }
})

test_that("measured columns without names are in the order of the targets", {
  skip_without_core()
  values <- cbind(oil = c(1, 2), ash = c(30, 40))
  found <- nirs4all_predictions(values, c("a", "b"))
  for (given in list(unname(values) - 1, as.data.frame(unname(values) - 1)))
    expect_equal(unname(found$with_measured(given)$residuals), matrix(1, 2, 2))
  # The names of the rows are those of the samples.
  rows <- structure(values[2:1, ] - 1, dimnames = list(c("b", "a"), c("oil", "ash")))
  expect_equal(unname(found$with_measured(rows)$residuals), matrix(1, 2, 2))
})

test_that("a configuration can hold the tables of each partition", {
  skip_without_core()
  spectra <- data.frame(a = 1:4, b = 5:8)
  truth <- data.frame(oil = 11:14 + .25, ash = 111:114 + .25)
  data <- nirs4all_dataset(list(train_x = spectra, train_y = truth, test_x = spectra, test_y = truth[2:1]))
  expect_equal(unname(nirs4all_x(data)), unname(as.matrix(rbind(spectra, spectra))))
  expect_equal(unname(nirs4all_y(data)), unname(as.matrix(rbind(truth, truth))))
})

test_that("a run reads the targets of a configuration of data frames", {
  skip_without_core()
  X <- as.data.frame(example$X)
  y <- as.data.frame(example$two)
  fitted <- quiet_run(list(list(model = ridge())), list(train_x = X, train_y = y))
  prediction <- nirs4all_predict(fitted, X)
  expect_equal(prediction$targets, names(y))
})

test_that("a dataset in its written form keeps its text, and the folds and the name of the user", {
  skip_without_core()
  text <- nirs4all_dataset(X, y, ids, name = "corn")$record
  folds <- list(list(fold_id = "mine", train_sample_ids = ids[1:30], validation_sample_ids = ids[31:36]))
  data <- nirs4all_dataset(text, folds = folds, name = "wheat")
  expect_identical(data$record, text)
  summary <- nirs4all_dataset_summary(data)
  expect_identical(summary$name, "wheat")
  expect_identical(unlist(summary$folds[[1L]]$validation_sample_ids), ids[31:36])
  expect_identical(unname(nirs4all_x(data)), unname(X))
  run <- quiet_run(list(list(model = ridge())), data)
  expect_identical(unique(run$fold_samples$fold), "mine")
  expect_identical(run$datasets$dataset, "wheat")
})

test_that("the folds of several cross-validations keep their number", {
  skip_without_core()
  fold <- function(held, number) c(list(train_sample_ids = ids[-held], validation_sample_ids = ids[held]), list(metadata = list(repetition = number)))
  folds <- list(fold(1:18, 0L), fold(19:36, 0L), fold(seq(1, 35, 2), 1L), fold(seq(2, 36, 2), 1L))
  numbers <- function(data) vapply(nirs4all_dataset_summary(data)$folds, function(fold) if (is.null(fold$metadata)) 0L else fold$metadata$repetition, 0L)
  expect_identical(numbers(nirs4all_dataset(X, y, ids, folds = folds)), c(0L, 0L, 1L, 1L))
  expect_identical(numbers(nirs4all_set_folds(nirs4all_dataset(X, y, ids), folds)), c(0L, 0L, 1L, 1L))
})

test_that("rows of one partition come together, with their own spectra", {
  skip_without_core()
  part <- rep(c("test", "train"), 18L)
  data <- nirs4all_dataset(X, y, ids, partition = part)
  rows <- nirs4all_rows(data)
  expect_identical(unname(nirs4all_x(data)), unname(X[match(rows$sample, ids), ]))
  expect_equal(as.vector(nirs4all_y(data)), y[match(rows$sample, ids)])
  # A lost file is written again from the same rows.
  run <- function() quiet_run(list(list(model = ridge())), data)$best$score("test.rmse")
  before <- run()
  unlink(nirs4all:::.nirs4all_data_file(data))
  expect_identical(run(), before)
})

test_that("values beside files, and tables of several kinds in a configuration, keep their cells", {
  skip_without_core()
  file <- tempfile("bands-", fileext = ".csv")
  on.exit(unlink(file))
  utils::write.table(structure(round(X, 4), dimnames = list(NULL, seq(1100, 1108, 2))), file, sep = ";", row.names = FALSE, quote = FALSE)
  part <- rep(c("train", "test"), c(27L, 9L))
  exact <- replace(y, 2L, NA)
  data <- suppressWarnings(nirs4all_dataset(file, y = exact, sample_ids = ids, metadata = data.frame(site = rep(c("a", NA), 18L), day = 1:36), partition = part))
  rows <- nirs4all_rows(data)
  expect_identical(as.character(rows$sample), ids)
  expect_identical(as.character(rows$partition), part)
  expect_identical(as.vector(nirs4all_y(data)), exact)
  expect_identical(nirs4all_metadata(data)$site, rep(c("a", NA), 18L))
  expect_equal(unname(nirs4all_x(data)), unname(round(X, 4)), tolerance = 1e-6)
  held <- list(train_x = X[1:3, ], train_y = data.frame(oil = y[1:3]), train_m = data.frame(site = c("a", NA, "b"), plot = 1:3))
  mixed <- nirs4all_dataset(held)
  expect_identical(unname(nirs4all_x(mixed)), unname(X[1:3, ]))
  expect_identical(as.vector(nirs4all_y(mixed)), y[1:3])
  expect_identical(nirs4all_metadata(mixed)$site, c("a", NA, "b"))
})

test_that("a dataset of matrices keeps its one file when it is asked and edited", {
  skip_without_core()
  data <- nirs4all_dataset(X, y, ids, partition = rep(c("test", "train"), 18L))
  file <- nirs4all:::.nirs4all_data_file(data)
  before <- file.info(file)
  nirs4all_rows(data)
  expect_identical(nirs4all:::.nirs4all_data_file(data), file)
  expect_identical(file.info(file), before)
  expect_length(nirs4all:::.nirs4all_read_frame(file)$files, 0L)
  # A record of a user has one file too.
  held <- nirs4all_dataset(data$record)
  file <- nirs4all:::.nirs4all_data_file(held)
  nirs4all_rows(held)
  expect_identical(nirs4all:::.nirs4all_data_file(nirs4all:::.nirs4all_editable(held)), file)
  expect_identical(unname(nirs4all_x(held)), unname(nirs4all_x(data)))
})

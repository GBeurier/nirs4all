# The binary files between R and Core, without its program.
written <- function(frame, ...) {
  path <- tempfile()
  nirs4all:::.nirs4all_write_frame(frame, path, ...)
  path
}
read <- function(...) nirs4all:::.nirs4all_read_frame(...)

test_that("a frame keeps every number, text and missing value, block by block", {
  columns <- list(n = c(1 / 3, NA, -Inf), k = c(1L, NA, 3L), large = c(3e9, 1e5, 2^53), text = c("\u00e9t\u00e9", NA, ""),
                  kind = factor(c("b", "a", "b"), levels = c("z", "b", "a")), yes = c(TRUE, NA, FALSE), other = 1:2, none = character())
  arrays <- list(a = matrix(c(1:5, NA) / 3, 2L), b = matrix(c(2^-1060, pi * 1e300, 1 + 2^-52), 1L))
  # Two and three cells at a time, in place of 2^26.
  path <- written(nirs4all:::.nirs4all_frame_of(list(name = "x"), columns, arrays, list(view = as.raw(1:5))), most = 3)
  back <- read(path, most = 2)
  expect_identical(back$record$name, "x")
  expect_identical(vapply(back$tables, nrow, 1L), c(rows = 3L, "2 rows" = 2L, "0 rows" = 0L))
  found <- nirs4all:::.nirs4all_all_columns(back)
  expect_identical(found$kind, c("b", "a", "b"))
  for (name in setdiff(names(columns), "kind")) expect_identical(found[[name]], columns[[name]], info = name)
  expect_identical(back$arrays, arrays)
  expect_identical(back$files, list(view = as.raw(1:5)))
  expect_length(read(path, arrays = FALSE)$arrays, 0L)
  # The blocks do not depend on the size of the parts.
  whole <- written(nirs4all:::.nirs4all_frame_of(list(name = "x"), columns, arrays, list(view = as.raw(1:5))))
  expect_identical(unname(tools::md5sum(path)), unname(tools::md5sum(whole)))
})

test_that("named tables stand beside the columns of any length", {
  tables <- list("<train_y>" = list("0" = 1:3, "1" = c("a", NA, "b")), "<test_y>" = list("0" = c(0.5, 1)))
  back <- read(written(nirs4all:::.nirs4all_frame_of(columns = list(row.name = c("s", "t", "u")), tables = tables)))
  expect_identical(names(back$tables), c("rows", names(tables)))
  expect_identical(lapply(back$tables[-1L], function(table) c(as.list(table))), tables)
})

test_that("a matrix by rows is read as the same matrix", {
  X <- matrix(c(0.5, 1.5, 2.5, 3.5, 4.5, 5.5), 2L)
  path <- written(nirs4all:::.nirs4all_frame_of(arrays = list(x = t(X))))
  # The transposed matrix by columns is this one by rows.
  bytes <- readBin(path, "raw", file.size(path))
  header <- rawToChar(bytes[9:(8 + readBin(bytes[5:8], "integer", size = 4L, endian = "little"))])
  changed <- sub('"shape":[3,2],"order":"column"', '"shape":[2,3],"order":"row"   ', header, fixed = TRUE)
  expect_identical(nchar(changed), nchar(header))
  bytes[8 + seq_len(nchar(header))] <- charToRaw(changed)
  writeBin(bytes, path)
  expect_identical(read(path)$arrays$x, X)
})

test_that("the calls on a dataset share one file, which is written again when it is lost", {
  X <- matrix(c(1, NA, 3, 4), 2L)
  data <- nirs4all:::.nirs4all_new_dataset(view = as.raw(7:9), matrices = list(X), operands = NULL)
  path <- nirs4all:::.nirs4all_data_file(data)
  expect_identical(nirs4all:::.nirs4all_data_file(data), path)
  expect_identical(read(path)$files$view, as.raw(7:9))
  expect_identical(unname(read(path)$arrays), list(X))
  stored <- tempfile()
  saveRDS(data, stored)
  unlink(path)
  again <- nirs4all:::.nirs4all_data_file(readRDS(stored))
  expect_identical(unname(read(again)$arrays), list(X))
})

test_that("a portable neural pipeline needs explicit ordered columns and one set of row names", {
  rows <- list(profile = "onnx-neural-regression@1", X = matrix(1:4, nrow = 2L),
               sample_ids = c("b", "a"), feature_names = c("first", "second"), input_representation = "raw")
  expect_error(nirs4all_predict("unused", rows, c("a", "b")), "exactly once")
  colnames(rows$X) <- rev(rows$feature_names)
  expect_error(nirs4all_predict("unused", rows), "input columns in order")
  rows$profile <- "onnx-neural-regression@2"
  expect_error(nirs4all_predict("unused", rows), "unsupported neural prediction profile")
})

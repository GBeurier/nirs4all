# Run the standalone examples of each page in order in one environment.
page_blocks <- function(lines, fence) {
  first <- which(lines == fence)
  unlist(lapply(first, function(i) lines[seq(i + 1L, i + match("```", lines[-seq_len(i)]) - 1L)]))
}

root <- Filter(function(path) file.exists(file.path(path, "README.md")), c("../..", "../../00_pkg_src/nirs4all"))
pages <- if (length(root)) {
  root <- normalizePath(root[[1L]])
  help <- lapply(list.files(file.path(root, "man"), "[.]Rd$", full.names = TRUE), function(file)
    utils::capture.output(tools::Rd2ex(file, commentDontrun = FALSE)))
  names(help) <- list.files(file.path(root, "man"), "[.]Rd$")
  texts <- lapply(Filter(function(page) file.exists(file.path(root, page)), c("README.md", "docs/README.md")), function(page) {
    lines <- readLines(file.path(root, page), warn = FALSE, encoding = "UTF-8")
    page_blocks(lines, "```r")
  })
  c(stats::setNames(texts, c("README.md", "docs/README.md")[seq_along(texts)]), help[lengths(help) > 0L])
}

for (page in names(pages)) test_that(paste("the examples of", page, "run"), {
  skip_without_core()
  code <- parse(text = pages[[page]], keep.source = FALSE)
  packages <- setdiff(regmatches(pages[[page]], regexpr("[A-Za-z0-9.]+(?=::[a-z])", pages[[page]], perl = TRUE)), "nirs4all")
  for (package in packages) skip_if_not_installed(package)
  directory <- tempfile("page-")
  dir.create(directory)
  old <- setwd(directory)
  on.exit({ setwd(old); unlink(directory, recursive = TRUE) })
  space <- new.env(parent = globalenv())
  utils::capture.output(suppressWarnings(for (call in as.list(code)) if (!is.call(call) || !identical(call[[1L]], quote(install.packages)))
    tryCatch(print(eval(call, space)), error = function(error)
      stop(paste(deparse(call), collapse = "\n"), "\n", conditionMessage(error), call. = FALSE))))
  succeed()
})


test_that("the README neural example predicts from a producer archive", {
  archive <- Sys.getenv("NIRS4ALL_R_NEURAL_EXAMPLE_ARCHIVE")
  skip_if_not(nzchar(archive), "NIRS4ALL_R_NEURAL_EXAMPLE_ARCHIVE is not set")
  archive <- normalizePath(archive, mustWork = TRUE)
  lines <- readLines(file.path(root, "README.md"), warn = FALSE, encoding = "UTF-8")
  code <- parse(text = page_blocks(lines, "```r requires-archive"), keep.source = FALSE)
  directory <- tempfile("neural-page-")
  dir.create(directory)
  old <- setwd(directory)
  on.exit({ setwd(old); unlink(directory, recursive = TRUE) })
  expect_true(file.copy(archive, "pipeline.n4a"))
  space <- new.env(parent = globalenv())
  result <- eval(code, space)
  expect_s3_class(space$prediction, "nirs4all_predictions")
  expect_identical(space$prediction$sample_ids, "sample-1")
  expect_identical(nrow(result), 1L)
  expect_true(all(is.finite(space$prediction$predicted)))
})

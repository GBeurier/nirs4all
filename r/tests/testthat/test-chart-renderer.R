test_that("a renderer of R receives the lines of the chart", {
  skip_without_core()
  draw <- function(chart) {
    file <- tempfile(fileext = ".pdf")
    grDevices::pdf(file, compress = FALSE, useKerning = FALSE)
    graphics::plot.new()
    graphics::text(0.5, 0.5, paste(length(chart$panels[[1]]$series[[1]]$y), "spectra"))
    grDevices::dev.off()
    list(format = "pdf", content = readBin(file, "raw", file.size(file)))
  }
  data <- nirs4all_dataset(example$X, example$y, example$ids, folds = example_folds)
  chart <- nirs4all_chart("spectra", dataset = data, renderer = draw)
  file <- nirs4all_chart(chart, file = tempfile(fileext = ".pdf"))
  expect_true(length(grepRaw("36 spectra", readBin(file, "raw", file.size(file)), fixed = TRUE)) > 0)
  folder <- tempfile()
  run <- nirs4all_run(list(list(chart_2d = list(renderer = draw)), list(model = ridge())), data, workspace_path = folder, verbose = 0)
  expect_length(list.files(file.path(folder, "charts"), "[.]pdf$", recursive = TRUE), 1L)
  expect_match(run$notices, "[.]pdf$", all = FALSE)
})

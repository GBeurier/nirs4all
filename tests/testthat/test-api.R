test_that("the public functions follow the Core table", {
  path <- file.path(Sys.getenv("NIRS4ALL_CONFORMANCE", "../../../nirs4all-core/conformance"), "api.yaml")
  skip_if_not(file.exists(path), "needs the Core conformance folder")
  api <- jsonlite::read_json(path, simplifyVector = TRUE)$functions
  for (name in names(api)) {
    spec <- api[[name]]
    f <- formals(getExportedValue("nirs4all", paste0("nirs4all_", name)))
    actual <- vapply(names(f), function(key) {
      value <- gsub(" +", " ", paste(deparse(f[[key]]), collapse = ""))
      if (nzchar(value)) paste0(key, "=", value) else key
    }, "")
    if (!name %in% c("controller", "operator")) {
      expect_true(all(sub(":.*", "", spec$arguments) %in% names(f)), info = name)
    }
    expected <- if (is.null(spec$r)) sub(":.*", "", spec$arguments) else spec$r
    expect_identical(paste(actual, collapse = " "), paste(expected, collapse = " "), info = name)
  }
  expect_setequal(names(nirs4all_session()), c(api$session$fields, "run"))
  expect_setequal(names(nirs4all_operator("n4m:preprocessing.scatter.snv")), api$operator$fields)
})

test_that("dataset columns and metadata keep their names", {
  skip_without_core()
  X <- matrix(1:8, 4)
  site <- rep(c("a", "b"), 2)
  data <- nirs4all_dataset(X, 1:4, metadata = data.frame(site), feature_names = c("u", "v"), target_names = "protein")
  expect_equal(nirs4all_metadata(data)$site, site)
  other <- nirs4all_add_metadata(nirs4all_dataset(X), list(site = site))
  expect_equal(nirs4all_metadata(data), nirs4all_metadata(other))
  record <- jsonlite::fromJSON(data$record, simplifyVector = FALSE)$dataset
  expect_equal(unlist(record$sources[[1]]$feature_names), c("u", "v"))
  expect_equal(unlist(record$target_names), "protein")
})

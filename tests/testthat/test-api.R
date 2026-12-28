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
    expected <- if (is.null(spec$r)) sub(":.*", "", spec$arguments) else spec$r
    expect_identical(paste(actual, collapse = " "), paste(expected, collapse = " "), info = name)
  }
  expect_setequal(names(nirs4all_session()), c(api$session$fields, "run"))
  expect_setequal(names(nirs4all_operator("n4m:preprocessing.scatter.snv")), api$operator$fields)
})

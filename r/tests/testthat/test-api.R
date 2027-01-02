test_that("the public functions follow the Core table", {
  path <- file.path(conformance_dir(), "api.yaml")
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

test_that("the objects have the fields, the methods and the arguments of the Core table", {
  path <- file.path(conformance_dir(), "api.yaml")
  skip_if_not(file.exists(path), "needs the Core conformance folder")
  objects <- jsonlite::read_json(path, simplifyVector = TRUE)$objects
  nowhere <- nirs4all:::.nirs4all_place()
  made <- list(Results = nirs4all:::.nirs4all_results(nowhere), Models = nirs4all:::.nirs4all_models(nowhere),
               Model = nirs4all:::.nirs4all_model(nowhere, list()), Predictions = nirs4all:::.nirs4all_predictions(nowhere),
               Workspace = nirs4all:::.nirs4all_opened("folder", "workspace", 1L))
  expect_setequal(names(made), names(objects))
  of_r <- function(members) Filter(function(member) is.null(as.list(member)$languages) || "r" %in% member$languages, members)
  for (kind in names(made)) {
    own <- nirs4all:::.nirs4all_own(made[[kind]])
    spec <- objects[[kind]]
    expect_setequal(as.character(names(own$fields)), as.character(names(of_r(spec$properties))))
    expect_setequal(names(own$methods), names(of_r(spec$methods)))
    for (name in names(of_r(spec$methods))) {
      f <- formals(own$methods[[name]])
      actual <- vapply(names(f), function(key) {
        value <- paste(deparse(f[[key]]), collapse = "")
        if (nzchar(value)) paste0(key, "=", value) else key
      }, "")
      # Options and conditions are named arguments, and the texts of the defaults are those of R.
      arguments <- sub("^(options|conditions):.*", "...", unlist(spec$methods[[name]]$arguments))
      expected <- sub("^([a-z_]+):[A-Za-z]+", "\\1", arguments)
      expected <- sub("=null$", "=NULL", expected)
      expected <- sub("=false$", "=FALSE", expected)
      expected <- sub("=0.0$", "=0", expected)
      expected <- sub("=[]", "=list()", expected, fixed = TRUE)
      expect_identical(unname(actual), as.character(expected), info = paste(kind, name))
    }
  }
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

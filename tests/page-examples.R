# Runs the R examples that a user can copy: README.md, docs/ and the \dontrun examples of man/.
#
# The blocks of a page run in order in one environment. `inputs` gives the data that a block takes as known,
# `after` checks what the page says about its result, and `not_run` names the blocks that need inputs that only a
# trusted host has. In those only the function and argument names are checked.
# Run it from the checkout. R CMD check has README.md and man/ but not docs/.
library(nirs4all)
Sys.unsetenv("R_TESTS")  # R CMD check sets a relative path there, which an R process started by an example cannot open

core <- Sys.getenv("NIRS4ALL_CORE_CLI", unname(Sys.which("nirs4all-core-archive")))
dag <- Sys.getenv("NIRS4ALL_DAGML_CLI", unname(Sys.which("dag-ml-cli")))
methods_library <- Sys.getenv("N4M_LIBRARY_PATH")
optional <- c("dagml", "mlr3", "nirs4allformats", "parsnip", "R6", "ranger", "recipes", "rpart", "xgboost")
missing <- c(c("NIRS4ALL_CORE_CLI", "NIRS4ALL_DAGML_CLI", "N4M_LIBRARY_PATH")[!file.exists(c(core, dag, methods_library))],
             optional[!vapply(optional, requireNamespace, NA, quietly = TRUE)])
root <- Filter(function(path) file.exists(file.path(path, "README.md")), c("..", ".", "../00_pkg_src/nirs4all"))
if (!length(root)) missing <- c(missing, "README.md")

example_blocks <- function(root) {
  pages <- c("README.md", "docs/README.md", "docs/examples/packaged-learner/README.md")
  blocks <- lapply(pages[file.exists(file.path(root, pages))], function(page) {
    lines <- readLines(file.path(root, page), warn = FALSE, encoding = "UTF-8")
    first <- grep("^```r$", lines)
    last <- vapply(first, function(i) i + match("```", lines[-seq_len(i)]), 0L)
    Map(function(i, j) list(page = page, line = i, text = lines[seq(i + 1L, j - 1L)]), first, last)
  })
  help <- lapply(list.files(file.path(root, "man"), "[.]Rd$", full.names = TRUE), function(file) {
    code <- utils::capture.output(tools::Rd2ex(file, commentDontrun = FALSE))
    first <- grep("^### [*]* Examples", code)
    if (length(first)) list(list(page = file.path("man", basename(file)), line = 1L, text = code[-seq_len(first)]))
  })
  do.call(c, c(blocks, help))
}

# Every call of a nirs4all function names an exported function and arguments that it has.
check_calls <- function(node) {
  if (is.call(node)) {
    name <- node[[1L]]
    if (is.call(name) && identical(name[[1L]], as.name("::")) && identical(name[[2L]], as.name("nirs4all"))) name <- name[[3L]]
    if (is.name(name) && startsWith(as.character(name), "nirs4all_"))
      match.call(getExportedValue("nirs4all", as.character(name)), node)
  }
  if (is.recursive(node)) for (item in as.list(node)) if (!missing(item)) check_calls(item)
}

io_record <- function(file, ids, X, targets = NULL) {
  array <- function(values, shape) list(dtype = "float64", shape = I(shape), values = values)
  dataset <- list(schema = "nirs4all.multimodal-dataset", schema_version = 1L, name = "example", sample_ids = I(ids),
    sources = list(list(name = "spectra", sample_ids = I(ids), representation_id = "signal_1d", axes = c("sample", "wavelength"),
      feature_names = NULL, axis_units = setNames(list(), character()), axis_coordinates = setNames(list(), character()),
      array = array(unname(X), dim(X)))),
    y = if (!is.null(targets)) array(unname(targets), dim(targets)),
    target_names = if (!is.null(targets)) I(colnames(targets)), groups = NULL,
    partitions = list(dtype = "<U7", shape = I(length(ids)), values = I(rep(if (is.null(targets)) "predict" else "train", length(ids)))))
  record <- list(schema = "nirs4all.dataset.v1", schema_version = 1L, origin_ids = I(ids),
                 fold_ids = I(rep(NA, length(ids))), dataset = dataset)
  writeLines(jsonlite::toJSON(record, auto_unbox = TRUE, null = "null", na = "null", digits = NA), file)
}

spectra <- outer(1:24, 1:10, function(i, j) sin(i * j / 7) + i * j / 50)
dimnames(spectra) <- list(sprintf("s%02d", 1:24), paste0("w", 1:10))
protein <- setNames(2 + spectra[, 2] - 0.3 * spectra[, 5], rownames(spectra))
regression <- quote({ X <- spectra; y <- protein })
n4a_files <- quote({
  verified_methods_sha256 <- Sys.getenv("N4M_EXPECTED_LIBRARY_SHA256")
  targets <- cbind(protein = protein, moisture = 10 - spectra[, 3])
  io_record("train.json", rownames(spectra), spectra, targets)
  io_record("train-v2.json", rownames(spectra), spectra + 0.01, targets)
  io_record("instrument-b.json", rownames(spectra), 1.02 * spectra, targets)
  io_record("future.json", c("new.2", "new.1"), spectra[2:1, ] + 0.02)
  writeLines('{"steps": [{"method_id": "preprocessing.scaling.standard_scale", "role": "transformer", "params": {}},
    {"method_id": "models.regularized.ridge", "role": "regressor", "params": {"scale_x": false}}],
    "candidates": [{"alpha": 0.1}, {"alpha": 1.0}]}', "recipe.json")
  unlink("model.n4a")
})
# The key of an entry is a text that only its block has.
inputs <- list(
  "nirs4all_n4a_retrain(" = n4a_files,
  "nirs4all_n4a_produce(\"train.json\"" = n4a_files,
  "nirs4all_n4a_write(" = quote({
    exact <- as.raw(c(0, 255, 13, 10))
    dir.create("models"); writeBin(exact, "models/host.bin"); writeBin(rev(exact), "models/v2.bin")
    manifest <- function(file, bytes) {
      artifact <- list(id = "model", kind = "model", owner = "host.example", content_type = list(id = "host.example.model", version = 1L),
        identity = list(owner = "host.example", schema = "host.example.model", schema_version = 1L,
          fingerprint_profile = "sha256.raw.v1", fingerprint = digest::digest(bytes, "sha256", serialize = FALSE)),
        storage = list(kind = "embedded", root_member = "models/host.bin", member_paths = I("models/host.bin")), requirements = NULL)
      jsonlite::write_json(list(schema = "nirs4all.n4a.container.v1", schema_version = 1L, minimum_reader_version = 1L,
        container_id = "container:example", required_features = list(), physical_profile = "zip-stored.v1",
        members = list(list(path = "models/host.bin", byte_length = 0L, sha256 = strrep("0", 64L))),
        artifacts = list(artifact), links = list(), entrypoints = list()), file, auto_unbox = TRUE, null = "null")
    }
    manifest("manifest.json", exact)
    writeLines('[{"path": "models/host.bin", "file": "models/host.bin"}]', "members.json")
    writeLines('[{"path": "models/host.bin", "file": "models/v2.bin"}]', "changed-members.json")
  }),
  "nirs4all_from_formats(\"spectra.csv\"" = quote({
    file.copy(system.file("extdata", "formats_integration.csv", package = "nirs4all"), "spectra.csv")
    file.copy("spectra.csv", "new_spectra.csv")
  }),
  "scope = \"r_native\"" = regression,
  "group_ids = batch_id" = quote({ X <- spectra; y <- protein; batch_id <- rep(sprintf("batch-%d", 1:8), each = 3) }),
  "nirs4all_xgboost_classifier(" = quote({ X <- as.matrix(iris[, 1:4]); y <- iris$Species; new_X <- X[c(1, 60, 140), ] }),
  "models.regularized.weighted_pls" = quote({
    ids <- rownames(spectra); io_record("train.json", ids, spectra, cbind(protein = protein))
    weights <- setNames(as.list(seq_along(ids)), rev(ids))
  }),
  "nirs4all_open_workspace(\"workspace-source\")" = quote(
    nirs4all_native_workspace("workspace-source", "create", list(project_id = "source"))),
  "nirs4all_pipeline_export(model, \"ridge.json\")" = quote({
    io_record("train.json", rownames(spectra), spectra, cbind(protein = protein))
    new_ids <- c("new.1", "new.2"); new_x <- unname(spectra[1:2, ] + 0.02)
  }),
  "bandcontrast::band_learner()" = quote({
    dir.create("learner-library")
    utils::install.packages(file.path(checkout, "docs/examples/packaged-learner/bandcontrast"), "learner-library",
                            repos = NULL, type = "source", quiet = TRUE)
    .libPaths(c(normalizePath("learner-library"), .libPaths()))
    X <- cbind(ref = spectra[, 1], sample = spectra[, 2]); y <- protein
  }),
  "approved_sha256" = quote({ approved_sha256 <- saved$report$archive_sha256; new_X <- X[3:1, ] })
)
after <- list(
  "nirs4all_n4a_retrain(" = quote(stopifnot(identical(nirs4all_n4a_inspect("model.n4a")$executability, "not_evaluated"),
    identical(dimnames(prediction$values), list(c("new.2", "new.1"), c("protein", "moisture"))))),
  "nirs4all_n4a_write(" = quote(stopifnot(identical(readBin(r$member_files[[1]], "raw", 9L), exact),
    identical(digest::digest("exchange.n4a", algo = "sha256", file = TRUE), sha))),
  "nirs4all_from_formats(\"spectra.csv\"" = quote(stopifnot(length(predictions) == 12L)),
  "nirs4all_xgboost_classifier(" = quote(stopifnot(identical(colnames(probabilities), levels(y)), length(new_labels) == 3L)),
  "nirs4all_recipes_normalize(" = quote(stopifnot(identical(nirs4all_dag_inspect(archive$path)$refit$runtime$packages$recipes,
    as.character(packageVersion("recipes"))))),
  "nirs4all_pipeline_export(model, \"ridge.json\")" = quote(stopifnot(
    identical(unlist(predictions$outputs[[1L]]$predictions[[1L]]$sample_ids), new_ids))),
  # This block of the page shows a recipe without a run.
  "schema = \"dag-ml.pipeline-dsl.v1\"" = quote(nirs4all_run_pipeline(dataset, recipe))
)
not_run <- c("nirs4all_core_multimodal_adapter(", "nirs4all_core_archive_predict_methods(",
             "nirs4all_prepare_mixed_role(", "nirs4all_prepare_r_runtime(")
known_paths <- c("/installed/lib/libn4m.so" = methods_library, "/path/to/libn4m.so" = methods_library,
                 "<attested sha256>" = Sys.getenv("N4M_EXPECTED_LIBRARY_SHA256"),
                 "/path/to/dag-ml-cli" = dag, "/path/to/nirs4all-core-archive" = core)

run_examples <- function(checkout) {
  force(checkout)   # a relative path, before setwd
  directory <- tempfile("page examples "); dir.create(directory)
  previous <- setwd(directory); libraries <- .libPaths()
  on.exit({ setwd(previous); .libPaths(libraries); unlink(directory, recursive = TRUE) })
  blocks <- example_blocks(checkout)
  used <- character(); page <- ""; failed <- character()
  for (block in blocks) {
    if (block$page != page) {
      page <- block$page
      scope <- new.env(parent = globalenv())
      scope$checkout <- checkout
      scope$install.packages <- function(...) invisible()   # the package under test is installed
    }
    text <- paste(block$text, collapse = "\n")
    for (path in names(known_paths)) text <- gsub(path, known_paths[[path]], text, fixed = TRUE)
    has <- function(keys) keys[vapply(keys, grepl, NA, text, fixed = TRUE)]
    used <- c(used, has(c(names(inputs), names(after), not_run)))
    error <- tryCatch({
      code <- parse(text = text)
      for (call in as.list(code)) check_calls(call)
      if (!length(has(not_run))) {
        for (key in has(names(inputs))) eval(inputs[[key]], scope)
        utils::capture.output(for (call in as.list(code)) {
          result <- withVisible(eval(call, scope))
          if (result$visible) print(result$value)
        })
        for (key in has(names(after))) eval(after[[key]], scope)
      }
      NULL
    }, error = conditionMessage)
    place <- paste0(block$page, ":", block$line)
    cat(place, if (!is.null(error)) paste("FAILED:", error) else if (length(has(not_run))) "names checked" else "ran", "\n")
    if (!is.null(error)) failed <- c(failed, place)
  }
  if (length(failed)) stop("examples that fail: ", paste(failed, collapse = ", "), call. = FALSE)
  if (dir.exists(file.path(checkout, "docs")))
    stopifnot(setequal(used, c(names(inputs), names(after), not_run)))   # no entry without a block
  cat(length(blocks), "examples of the pages: PASS\n")
}

if (length(missing)) {
  message("SKIP page examples: ", paste(missing, collapse = ", "), " not available")
} else {
  set.seed(1)
  run_examples(normalizePath(root[[1L]]))
}

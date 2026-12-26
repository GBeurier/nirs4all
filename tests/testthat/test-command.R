# How R starts the program of Core, and what comes back.
# A program that writes what it received, and answers with `answer`.
stub <- function(answer, env = parent.frame()) {
  folder <- tempfile("core ")
  dir.create(folder)
  program <- file.path(folder, "core program")
  writeLines(c("#!/bin/sh", 'printf "%s\\n" "$@" > "$0.args"', 'while [ $# -gt 0 ]; do',
               '  [ "$1" = --output ] && output="$2"', '  [ "$1" = --input ] && cat "$2" > "$0.input"', "  shift", "done",
               'cat "$0.answer" > "$output"'), program)
  Sys.chmod(program, "755")
  writeLines(answer, paste0(program, ".answer"))
  before <- Sys.getenv("NIRS4ALL_CORE_CLI", NA)
  Sys.setenv(NIRS4ALL_CORE_CLI = program)
  do.call(on.exit, list(bquote({
    if (is.na(.(before))) Sys.unsetenv("NIRS4ALL_CORE_CLI") else Sys.setenv(NIRS4ALL_CORE_CLI = .(before))
    unlink(.(folder), recursive = TRUE)
  }), add = TRUE), envir = env)
  function() {
    args <- readLines(paste0(program, ".args"))
    input <- paste0(program, ".input")
    at <- match(c("--output", "--input"), args)
    list(args = args[-c(at, at + 1L)[!is.na(c(at, at + 1L))]], input = if (file.exists(input)) paste(readLines(input), collapse = "\n"))
  }
}

test_that("the runtime functions give Core their files and their request", {
  skip_on_os("windows")
  seen <- stub('{"schema": "x", "version": "4.4.3"}')
  request <- list(schema = "nirs4all.r-requirements.v1", packages = list(jsonlite = list(min = "1.0")))
  answer <- nirs4all_resolve_r_runtime(request, "approved R bundle")
  expect_identical(answer$version, "4.4.3")
  expect_identical(seen()$args, c("runtime-resolve-r", "--bundle", "approved R bundle"))
  expect_identical(jsonlite::fromJSON(seen()$input, simplifyVector = FALSE), request)
  # Text goes unchanged.
  text <- '{"schema":  "a", "size": 9007199254740993}'
  nirs4all_resolve_python_runtime(text, "python3", "uv", "wheels")
  expect_identical(seen(), list(args = c("runtime-resolve-python", "--python", "python3", "--uv", "uv", "--wheelhouse", "wheels"), input = text))
  nirs4all_prepare_r_runtime(text, "place", "bundle", "abc")
  expect_identical(seen()$args, c("runtime-prepare-r", "--destination", "place", "--bundle", "bundle", "--restore-inventory-sha256", "abc"))
  nirs4all_prepare_python_runtime(text, "place", "python3", "uv", "wheels")
  expect_identical(seen()$args, c("runtime-prepare-python", "--destination", "place", "--python", "python3", "--uv", "uv", "--wheelhouse", "wheels"))
  nirs4all_restore_runtimes("project", text, "place")
  expect_identical(seen()$args, c("runtime-restore", "--workspace", "project", "--destination", "place"))
  expect_identical(Sys.getenv("NIRS4ALL_HOST_R"), "")
})

test_that("each node of a training request gets the installation with the declared lock", {
  skip_without_core()
  root <- tempfile("bind-")
  dir.create(root)
  on.exit(unlink(root, recursive = TRUE))
  executable <- file.path(root, "inert")
  writeLines("must not execute", executable)
  workspace <- nirs4all_create_workspace(file.path(root, "project"))
  training <- test_path("training_request.json")
  nodes <- c("transform:snv", "model:base")
  installations <- lapply(seq_along(nodes), function(i) {
    component <- file.path(root, paste0("component-", i))
    writeLines(nodes[i], component)
    list(runtime = "example", executable = executable, components = list(list(id = "lib", path = component)))
  })
  requirements <- Map(function(node, installation) list(node = node, runtime = "example",
    lock_sha256 = nirs4all_workspace(workspace, "runtime_inventory", installation = installation, read_only = TRUE)$lock_sha256),
    nodes, installations, USE.NAMES = FALSE)
  request <- list(schema = "nirs4all.runtime-bind-training.v1", requirements = requirements, installations = rev(installations))
  bound <- nirs4all_bind_training_runtimes(training, request)
  expect_equal(unlist(bound$installation_indices)[nodes], c("transform:snv" = 1, "model:base" = 0))
  request$schema <- "unknown"
  expect_error(nirs4all_bind_training_runtimes(training, request), "unsupported_training_bindings")
})

test_that("an absent program is named, and its refusal is the error", {
  before <- Sys.getenv("NIRS4ALL_CORE_CLI", NA)
  Sys.setenv(NIRS4ALL_CORE_CLI = "no-such-program")
  expect_error(nirs4all_command("help"), "`no-such-program`, is not there")
  if (is.na(before)) Sys.unsetenv("NIRS4ALL_CORE_CLI") else Sys.setenv(NIRS4ALL_CORE_CLI = before)
  skip_without_core()
  expect_match(nirs4all_command("help"), "pipeline-run")
  expect_error(nirs4all_command("n4a-inspect", list(archive = "no-such-file.n4a")), "no-such-file")
  expect_error(nirs4all_command("no-such-command"), "no-such-command")
})

test_that("the text of an answer keeps the integers that R rounds", {
  skip_on_os("windows")
  text <- '{"seed": 18446744073709551615, "said": "9007199254740993, \\u00e9", "one": [1]}'
  stub(text)
  answer <- nirs4all_command("any")
  expect_identical(nirs4all_native_json(answer), text)
  expect_identical(answer$seed, "18446744073709551615")
  expect_identical(answer$said, "9007199254740993, \u00e9")
  expect_output(print(attr(answer, "native_json")), "bytes")
  expect_error(nirs4all_native_json(list(1)), "no JSON of Core")
})

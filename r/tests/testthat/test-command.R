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

test_that("a command gives Core its options and its record", {
  skip_on_os("windows")
  seen <- stub('{"schema": "x", "version": "4.4.3"}')
  request <- list(schema = "example.v1", packages = list(jsonlite = list(min = "1.0")))
  answer <- nirs4all_command("example", list(model_file = "a name with spaces"), request)
  expect_identical(answer$version, "4.4.3")
  expect_identical(seen()$args, c("example", "--model-file", "a name with spaces"))
  expect_identical(jsonlite::fromJSON(seen()$input, simplifyVector = FALSE), request)
  # Text goes unchanged, and an absent option is left out.
  text <- '{"schema":  "a", "size": 9007199254740993}'
  nirs4all_command("example", list(python = "python3", uv = NULL), text)
  expect_identical(seen(), list(args = c("example", "--python", "python3"), input = text))
})

test_that("an absent program is named, and its refusal is the error", {
  before <- Sys.getenv("NIRS4ALL_CORE_CLI", NA)
  Sys.setenv(NIRS4ALL_CORE_CLI = "no-such-program")
  expect_error(nirs4all_command("help"), "`no-such-program`, is not there")
  if (is.na(before)) Sys.unsetenv("NIRS4ALL_CORE_CLI") else Sys.setenv(NIRS4ALL_CORE_CLI = before)
  skip_without_core()
  expect_match(nirs4all_command("help"), "run")
  expect_error(nirs4all_command("inspect_n4a", list(archive = "no-such-file.n4a")), "no-such-file")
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

test_that("the matrices of a request are files", {
  skip_on_os("windows")
  seen <- stub('{"trained_on": true}')
  X <- matrix(1:4, 2L)
  rows <- nirs4all:::.nirs4all_new_rows(list(X = X, sample_ids = c("a", "b"), metadata = list(site = c("n", NA))))
  expect_identical(rows$members, list(x = '{"frame":0}'))
  expect_identical(names(rows$data[[1L]]$columns), c("row.name", "metadata.site"))
  nirs4all:::.nirs4all_call("predict", record = do.call(nirs4all:::.nirs4all_object, rows$members), data = rows$data)
  expect_identical(seen()$args[1:2], c("predict", "--data"))
  expect_identical(seen()$input, '{"x":{"frame":0}}')
})

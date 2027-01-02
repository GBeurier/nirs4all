# The one way to Core: its program reads a request in a file and writes its answer in another one.

.nirs4all_cli <- function() {
  name <- Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")
  path <- if (file.exists(name)) normalizePath(name) else unname(Sys.which(name))
  if (!nzchar(path))
    stop("the program of Core, `", name, "`, is not there: set NIRS4ALL_CORE_CLI to its path", call. = FALSE)
  path
}

.nirs4all_library <- function(needed = TRUE) {
  path <- Sys.getenv("N4M_LIBRARY_PATH", Sys.getenv("N4M_LIB_PATH"))
  if (!nzchar(path) && !needed) return(NULL)
  if (!nzchar(path)) stop("set N4M_LIBRARY_PATH to the library of nirs4all-methods, `libn4m`", call. = FALSE)
  path
}

# Core runs the operators `r:package::name` of a recipe in a process of this R, with these
# libraries. A program that the user chose stays.
.nirs4all_with_own_r <- function(call) {
  if (nzchar(Sys.getenv("NIRS4ALL_HOST_R"))) return(call)
  libs <- Sys.getenv("R_LIBS", NA)
  on.exit({
    Sys.unsetenv("NIRS4ALL_HOST_R")
    if (is.na(libs)) Sys.unsetenv("R_LIBS") else Sys.setenv(R_LIBS = libs)
  })
  Sys.setenv(NIRS4ALL_HOST_R = file.path(R.home("bin"), if (.Platform$OS.type == "windows") "Rscript.exe" else "Rscript"),
             R_LIBS = paste(.libPaths(), collapse = .Platform$path.sep))
  call
}

.nirs4all_read_text <- function(path) paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")

# `record` is the text of the request, a list, or a frame. `data` has the datasets, the matrices and the files of Core that the
# request names with .nirs4all_frames(). An answer in JSON keeps its exact text, and a frame comes as its tables. With `file`, Core
# writes this file. `follow` has functions that receive the tasks and the trials of a run while it goes on.
.nirs4all_call <- function(command, options = list(), record = NULL, file = NULL, follow = NULL, data = NULL) {
  cli <- .nirs4all_cli()
  directory <- tempfile("nirs4all-")
  dir.create(directory)
  on.exit(unlink(directory, recursive = TRUE))
  output <- if (is.null(file)) file.path(directory, "output") else .nirs4all_full_path(file)
  args <- c(command, "--output", output)
  if (!is.null(record)) {
    input <- file.path(directory, "input")
    if (inherits(record, "nirs4all_frame")) .nirs4all_write_frame(record, input) else writeLines(enc2utf8(.nirs4all_json(record)), input, useBytes = TRUE)
    args <- c(args, "--input", input)
  }
  for (i in seq_along(data)) {
    own <- file.path(directory, paste0("data-", i))
    if (inherits(data[[i]], "nirs4all_frame")) .nirs4all_write_frame(data[[i]], own) else
      own <- if (is.character(data[[i]])) data[[i]] else .nirs4all_data_file(data[[i]])
    args <- c(args, "--data", own)
  }
  options <- options[!vapply(options, is.null, logical(1))]
  for (name in names(options))
    args <- c(args, paste0("--", gsub("_", "-", name, fixed = TRUE)), as.character(options[[name]]))
  if (length(follow)) {
    done <- .nirs4all_with_own_r(.nirs4all_follow(cli, args, follow, file.path(directory, "stop")))
    status <- done$status
    said <- .nirs4all_short(done$said)
  } else {
    log <- file.path(directory, "log")
    status <- .nirs4all_with_own_r(system2(cli, shQuote(args), stdout = FALSE, stderr = log))
    said <- .nirs4all_short(readLines(log, warn = FALSE, encoding = "UTF-8"))
  }
  if (!identical(status, 0L) || !file.exists(output))
    stop(sub("^Core archive refusal: ", "", paste(said, collapse = "\n")), call. = FALSE)
  if (length(said)) warning(paste(said, collapse = "\n"), call. = FALSE)
  if (!is.null(file)) return(file)
  if (.nirs4all_is_frame(output)) return(.nirs4all_read_frame(output))
  text <- .nirs4all_read_text(output)
  if (!grepl("^\\s*[[{\"0-9tfn-]", text) || !jsonlite::validate(text)) return(text)
  .nirs4all_with_text(.nirs4all_decode(text), text)
}

# The names of `count` files of `data` in a request, after the first `from` ones.
.nirs4all_frames <- function(count, from = 0L) sprintf('{"frame":%d}', from + seq_len(count) - 1L)

# Run Core and give each finished task to `follow$task` and the trials to `follow$trials`. An error of these
# functions stops the run, and so does FALSE from `follow$trials`.
.nirs4all_follow <- function(cli, args, follow, stop_file) {
  options <- c(if (!is.null(follow$task)) c("--progress", "stderr"), if (!is.null(follow$trials)) c("--trials", "stderr"), "--stop", stop_file)
  windows <- .Platform$OS.type == "windows"
  call <- paste(c(shQuote(c(cli, args, options)), "2>&1", if (windows) ">NUL" else ">/dev/null"), collapse = " ")
  # `cmd.exe` removes the first and the last quote of a line.
  lines <- pipe(if (windows) paste0("\"", call, "\"") else call, open = "r", encoding = "UTF-8")
  said <- character()
  failure <- NULL
  finished <- FALSE
  on.exit(if (!finished) {
    file.create(stop_file)
    close(lines)
  })
  while (length(line <- readLines(lines, 1L, warn = FALSE))) {
    word <- sub(" .*", "", line)
    if (!word %in% c("nirs4all-task", "nirs4all-trials")) {
      said <- c(said, line)
      next
    }
    if (file.exists(stop_file)) next
    told <- .nirs4all_decode(substring(line, nchar(word) + 2L))
    answer <- tryCatch(if (word == "nirs4all-task") follow$task(told) else follow$trials(told), error = function(error) failure <<- error)
    if (!is.null(failure) || word == "nirs4all-trials" && isFALSE(answer)) file.create(stop_file)
  }
  finished <- TRUE
  status <- close(lines)
  if (!is.null(failure)) stop(failure)
  list(status = if (is.null(status)) 0L else as.integer(status), said = said)
}

# A message that shows the parameters of a step has the bytes of an R object there, which hide the reason.
.nirs4all_short <- function(text) gsub("(\\\\?\"object\\\\?\":\\\\?\")[A-Za-z0-9+/=]+", "\\1...", text)

.nirs4all_with_text <- function(value, text) {
  if (!is.null(value)) attr(value, "native_json") <- structure(text, class = "nirs4all_native_json")
  value
}

.nirs4all_warn <- function(result) {
  for (message in .nirs4all_short(unlist(result$warnings))) warning(message, call. = FALSE)
  result
}

# What a table or an answer tells its reader.
.nirs4all_say <- function(notes) for (note in unlist(notes)) message(note)

.nirs4all_run_id <- function(what) paste0("run:r:", what, ":", basename(tempfile()))

.nirs4all_full_path <- function(path) {
  if (is.null(path)) return(NULL)
  # A relative path that is not there yet stays relative in normalizePath().
  path <- normalizePath(path, mustWork = FALSE)
  ifelse(grepl("^(/|~|[A-Za-z]:|\\\\)", path), path, file.path(getwd(), path))
}

#' Run a command of Core
#'
#' The other functions of this package call the program of Core for you. This one gives you its
#' other commands, such as `workspace-merge` or `n4a-predict`. `nirs4all_command("help")` lists them.
#' @param name The name of the command.
#' @param options A named list of its options: `list(run_id = "a")` is `--run-id a`.
#' @param record What the command reads in `--input`: a list, or JSON text.
#' @return The answer of the command as a list, or as text when it is no JSON.
#' @examples
#' \dontrun{
#' cat(nirs4all_command("help"))
#' recipe <- tempfile(fileext = ".yaml")
#' writeLines("pipeline: [{model: 'n4m:models.pls.pls_regression'}]", recipe)
#' nirs4all_command("recipe-check", list(input = recipe))
#' }
#' @export
nirs4all_command <- function(name, options = list(), record = NULL) .nirs4all_call(name, options, record)

# JSON ----------------------------------------------------------------------------------------

# Text goes as it is. Every number keeps its digits, and a missing one is null.
.nirs4all_json <- function(value) {
  if (is.character(value) && length(value) == 1L && is.null(attributes(value)) || inherits(value, "nirs4all_native_json"))
    return(as.vector(unclass(value)))
  as.character(jsonlite::toJSON(value, auto_unbox = TRUE, digits = I(17L), null = "null", na = "null", force = TRUE))
}

.nirs4all_quote <- function(value) as.character(jsonlite::toJSON(value, auto_unbox = TRUE, null = "null"))

# An object whose members are JSON texts. A member that is NULL is left out.
.nirs4all_object <- function(...) {
  given <- Filter(Negate(is.null), list(...))
  if (!length(given)) return("{}")
  paste0("{", paste0('"', names(given), '":', given, collapse = ","), "}")
}

# A whole number without an exponent: Core refuses 1e+05 as a count.
.nirs4all_whole <- function(n) if (is.double(n) && length(n) == 1L && isTRUE(n == trunc(n)) && abs(n) <= .Machine$integer.max) as.integer(n) else n

# The arguments that the user gave.
.nirs4all_given <- function(...) lapply(Filter(Negate(is.null), list(...)), .nirs4all_whole)

.nirs4all_maybe <- function(value, write = .nirs4all_json) if (!is.null(value)) write(value)

.nirs4all_empty <- function() structure(list(), names = character())

# Every integer above 2^53 becomes text, because an R double would round it. jsonlite does so up
# to 2^63 only, and a seed is an unsigned 64-bit integer: the pattern skips strings and quotes
# the longer integers.
.nirs4all_decode <- function(text) {
  if (grepl("[0-9]{19}", text, useBytes = TRUE)) {
    encoding <- Encoding(text)
    text <- gsub(paste0('"[^"\\\\]*+(?:\\\\.[^"\\\\]*+)*+"(*SKIP)(*FAIL)|',
                        '(?<![-+.0-9eE])(-?[0-9]{19,})(?![.0-9eE])'),
                 '"\\1"', text, perl = TRUE, useBytes = TRUE)
    Encoding(text) <- encoding
  }
  jsonlite::fromJSON(text, simplifyVector = FALSE, bigint_as_char = TRUE)
}

#' The text of the retained answer is not printed
#' @noRd
#' @export
print.nirs4all_native_json <- function(x, ...) {
  cat("<JSON of Core, ", nchar(x, "bytes"), " bytes: nirs4all_native_json() returns it>\n", sep = "")
  invisible(x)
}

#' The exact JSON that Core wrote for an answer
#'
#' An answer, as an explanation or a calibration, is an R list. R cannot keep every distinction of JSON: a list of one number and a
#' number, or an integer above 2^53. This function returns the unchanged text of Core, for storage
#' or exchange.
#' @param object An answer of a function of this package.
#' @return One JSON text.
#' @export
nirs4all_native_json <- function(object) {
  json <- attr(object, "native_json", exact = TRUE)
  if (!is.character(json) || length(json) != 1L) stop("this object holds no JSON of Core", call. = FALSE)
  as.vector(unclass(json))
}

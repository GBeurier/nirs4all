# R as a program that runs operators for Core. The frames are those of
# `docs/host_programs.md` in nirs4all-core.
.nirs4all_host_protocol <- 1L

# The function of a reference `package::name`, or NULL.
.nirs4all_host_function <- function(operator) {
  parts <- strsplit(operator, "::", fixed = TRUE)[[1L]]
  if (length(parts) != 2L || !requireNamespace(parts[[1L]], quietly = TRUE)) return(NULL)
  found <- tryCatch(getExportedValue(parts[[1L]], parts[[2L]]), error = function(e) NULL)
  if (is.function(found)) found
}

# What this package knows of an operator: a library, a model function of parsnip, or nothing.
.nirs4all_host_library <- function(operator) {
  known <- .nirs4all_libraries()[[operator]]
  if (is.null(known) && startsWith(operator, "parsnip::")) .nirs4all_parsnip_function(sub(".*::", "", operator)) else known
}

# A function whose first argument has no default takes the rows. Another one makes a controller.
.nirs4all_takes_rows <- function(found) {
  first <- formals(args(found))[1L]
  length(first) == 1L && !identical(names(first), "...") && is.name(first[[1L]]) && !nzchar(as.character(first[[1L]]))
}

.nirs4all_host_describe <- function(operator, made = NULL) {
  package <- sub("::.*", "", operator)
  both <- c("regressor", "classifier")
  roles_of <- function(tasks) both[match(tasks, c("regression", "classification"))]
  describe <- function(roles, params = list(), open = FALSE, stateless = FALSE, weights = TRUE) list(
    roles = as.list(roles), capabilities = as.list(c(if (open) "open_params", if (stateless) "stateless")),
    inputs = list(y = if (identical(roles, "transformer")) "optional" else "required", sample_weight = if (weights) "optional" else "none"),
    params = params, library = paste(package, utils::packageVersion(package)))
  if (identical(operator, .nirs4all_saved)) {
    roles <- if (is.null(made)) c("transformer", both) else c(if (!is.null(made$transform)) "transformer", if (is.null(made$transform)) roles_of(made$task))
    return(describe(roles, list(list(name = "object", type = "any")), stateless = !is.null(made) && is.null(made$fit)))
  }
  found <- .nirs4all_host_function(operator)
  if (is.null(found)) return(NULL)
  known <- .nirs4all_host_library(operator)
  rows <- is.null(known) && .nirs4all_takes_rows(found)
  parameters <- as.list(formals(args(found)))
  parameters[names(known$defaults)] <- known$defaults
  if (rows) parameters <- parameters[-1L]
  params <- lapply(setdiff(names(parameters), c("...", known$reserved)), function(name) {
    default <- parameters[[name]]
    plain <- !missing(default) && is.atomic(default) && length(default) == 1L && !is.na(default)
    list(name = name, type = "any", default = if (plain) default)
  })
  roles <- if (rows) "transformer" else if (is.null(known)) c(both, "transformer") else
    if (is.null(known$task)) both else roles_of(known$task)
  describe(roles, params, open = isTRUE(known$open) || "..." %in% names(parameters), stateless = rows)
}

# The controller of one step.
.nirs4all_host_controller <- function(call) {
  operator <- call$operator
  # A list of numbers in the recipe is a vector.
  given <- lapply(call$params, function(value)
    if (is.list(value) && is.null(names(value)) && all(lengths(value) == 1L)) unlist(value) else value)
  classifies <- identical(call$task$role, "classifier")
  known <- .nirs4all_host_library(operator)
  if (identical(operator, .nirs4all_saved)) {
    made <- .nirs4all_open_object(given$object)
  } else if (!is.null(known)) {
    wrong <- intersect(names(given), known$reserved)
    if (length(wrong)) stop("Core gives `", wrong[[1L]], "` to `", operator, "`: remove it")
    given <- c(given, known$defaults[setdiff(names(known$defaults), names(given))])
    make <- known$make
    made <- if ("classifies" %in% names(formals(make))) make(given, classifies) else make(given)
  } else {
    found <- .nirs4all_host_function(operator)
    if (is.null(found)) stop("this R has no function `", operator, "`")
    if (.nirs4all_takes_rows(found)) {
      made <- nirs4all_controller(transform = function(X) do.call(found, c(list(X), given)))
    } else made <- do.call(found, given)
  }
  if (!inherits(made, "nirs4all_controller"))
    stop("`", operator, "` returns no nirs4all_controller(): write a function that returns one, or use `mlr3::lrn`")
  if (identical(call$task$role, "transformer")) {
    if (is.null(made$transform)) stop("`", operator, "` is a model: write it under `model`")
  } else if (!is.null(call$task$role)) {
    task <- if (classifies) "classification" else "regression"
    if (is.null(made$predict) && is.null(made$predict_proba)) stop("`", operator, "` is a transformation, and no model")
    if (!task %in% made$task) stop("`", operator, "` is for ", made$task, ", and this step is a ", call$task$role)
  }
  made
}

# Evaluates code from a seed. The kinds are fixed, so that a changed RNGkind() does not change
# the result. This process is only for Core, and nobody else reads its random numbers.
.nirs4all_seeded <- function(seed, code) {
  set.seed(seed, "Mersenne-Twister", "Inversion", "Rejection")
  code
}

.nirs4all_fit <- function(call, made, x, y) {
  operator <- call$operator
  seed <- if (is.null(call$task$seed)) 0L else as.integer(call$task$seed)
  asks <- names(formals(made$fit))
  arguments <- list(x)
  classes <- NULL
  if (!is.null(y)) {
    if (identical(call$task$role, "classifier")) {
      classes <- sort(unique(as.integer(y)))
      y <- factor(as.integer(y), levels = classes)
    } else if (ncol(y) == 1L) {
      y <- as.numeric(y)
    } else if (is.null(made$transform) && !made$multi_output)
      stop("`", operator, "` learns one target, and the dataset has ", ncol(y), ": name one with `fit_inputs`")
    if (length(asks) > 1L) arguments$y <- y
  }
  weights <- unlist(call$rows$sample_weight)
  if ("weights" %in% asks) arguments["weights"] <- list(weights) else
    if (!is.null(weights)) stop("`", operator, "` reads no weights")
  if ("seed" %in% asks) arguments$seed <- seed
  drew <- FALSE
  state <- if (!is.null(made$fit)) .nirs4all_seeded(seed, {
    before <- .Random.seed
    fitted <- do.call(made$fit, arguments)
    drew <- !identical(before, get0(".Random.seed", envir = globalenv()))
    fitted
  })
  list(model = list(controller = made, classes = classes, state = state, seed = seed),
       seeded = as.list(c(if ("seed" %in% asks) "seed", if (drew) "set.seed")))
}

# The numbers of one answer, with a row for each row of x.
.nirs4all_host_numbers <- function(values, x, operator) {
  if (is.data.frame(values)) values <- as.matrix(values)
  if (is.factor(values)) values <- as.character(values)
  if (NROW(values) != nrow(x)) stop("`", operator, "` gives ", NROW(values), " rows for ", nrow(x))
  list(matrix = matrix(as.numeric(values), nrow(x)))
}

# The host of one process: its fitted models, by handle.
.nirs4all_host <- function() {
  fitted <- new.env(parent = emptyenv())
  last <- 0
  keep <- function(model) {
    last <<- last + 1
    assign(format(last, scientific = FALSE), model, envir = fitted)
    list(handle = last, classes = if (!is.null(model$classes)) as.list(model$classes))
  }
  function(call, x, y, state) {
    handle <- if (!is.null(call$handle)) format(call$handle, scientific = FALSE)
    model <- if (!is.null(handle)) get0(handle, envir = fitted, inherits = FALSE)
    made <- model$controller
    ask <- function(f) .nirs4all_seeded(model$seed, if (is.null(made$fit)) f(x) else f(model$state, x))
    scores <- function() {
      found <- ask(made$predict_proba)
      found[, as.character(model$classes), drop = FALSE]
    }
    switch(call$action,
      describe = {
        made <- if (!is.null(call$task$role)) .nirs4all_host_controller(call)
        list(fields = list(operator = .nirs4all_host_describe(call$operator, made)))
      },
      fit = {
        found <- .nirs4all_fit(call, .nirs4all_host_controller(call), x, y)
        list(fields = c(keep(found$model), list(seeded = found$seeded)))
      },
      predict = .nirs4all_host_numbers(if (is.null(made$predict))
        model$classes[max.col(scores(), ties.method = "first")] else ask(made$predict), x, call$operator),
      predict_proba = if (is.null(made$predict_proba)) list() else .nirs4all_host_numbers(scores(), x, call$operator),
      transform = .nirs4all_host_numbers(ask(made$transform), x, call$operator),
      # The controller comes from the recipe again, so the state is what the library made.
      export = list(block = serialize(model[c("classes", "state", "seed")], NULL)),
      load = {
        saved <- unserialize(state)
        saved$controller <- .nirs4all_host_controller(call)
        list(fields = keep(saved))
      },
      release = {
        rm(list = handle, envir = fitted)
        list()
      },
      stop("the R program does not answer `", call$action, "`"))
  }
}

# Lengths are signed 64-bit integers, with the low byte first; -1 is no block.
.nirs4all_host_length <- function(bytes) {
  if (all(bytes == as.raw(255L))) -1 else sum(as.integer(bytes) * 256^(0:7))
}

.nirs4all_host_answer <- function(output, fields = NULL, block = NULL) {
  if (!length(fields)) fields <- structure(list(), names = character())
  text <- charToRaw(enc2utf8(as.character(jsonlite::toJSON(fields, auto_unbox = TRUE,
    digits = I(17L), null = "null"))))
  size <- function(bytes) as.raw((bytes %/% 256^(0:7)) %% 256)
  frame <- c(charToRaw("N4AHOST1"), size(length(text)),
             size(if (is.null(block)) -1 else length(block)), text)
  if (inherits(output, "processx_connection")) {
    left <- c(frame, block)
    while (length(left)) left <- processx::conn_write(output, left)
  } else {
    writeBin(frame, output)
    if (length(block)) writeBin(block, output)
    flush(output)
  }
}

.nirs4all_host_message <- function(error) {
  # Memory and packages belong to the machine; any other error refuses these rows.
  machine <- inherits(error, "packageNotFoundError") ||
    grepl("cannot allocate", conditionMessage(error), fixed = TRUE)
  list(error = list(message = conditionMessage(error), refused = !machine))
}

#' Run R operators for a pipeline of any language
#'
#' Core starts this function in an R process when a recipe names an operator
#' `r:package::name`, and you do not call it yourself. From R, this process uses
#' your R and your libraries. From another language, set the variable
#' `NIRS4ALL_HOST_R` to the path of the `Rscript` to use.
#'
#' [nirs4all_operator()] lists the functions that a recipe can name.
#' @return Nothing. The function ends with its standard input.
#' @export
nirs4all_host <- function() {
  options(warn = 1)
  input <- file("stdin", "rb")
  output <- if (.Platform$OS.type == "windows") processx::conn_create_fd(1L) else
    file("/dev/stdout", "wb", raw = TRUE)
  # What a package prints goes to the error output, and never into an answer.
  sink(stderr())
  on.exit({
    sink()
    close(input)
    close(output)
  })
  host <- .nirs4all_host()
  .nirs4all_host_answer(output, list(protocol = .nirs4all_host_protocol, language = "r",
    version = paste0("R ", getRversion())))
  repeat {
    head <- readBin(input, "raw", 32L)
    if (length(head) < 32L) break
    sizes <- vapply(1:4, function(i) .nirs4all_host_length(head[8L * (i - 1L) + 1:8]), 0)
    fields <- rawToChar(readBin(input, "raw", sizes[[1L]]))
    Encoding(fields) <- "UTF-8"
    call <- jsonlite::fromJSON(fields, simplifyVector = FALSE)
    numbers <- function(size, shape) if (size >= 0) matrix(
      readBin(input, "double", size / 8, size = 8L, endian = "little"),
      nrow = shape[[1L]], ncol = shape[[2L]], byrow = TRUE)
    x <- numbers(sizes[[2L]], call$rows$x)
    y <- numbers(sizes[[3L]], call$rows$y)
    state <- if (sizes[[4L]] >= 0) readBin(input, "raw", sizes[[4L]])
    answer <- tryCatch(host(call, x, y, state),
                       error = function(e) list(fields = .nirs4all_host_message(e)))
    if (!is.null(answer$matrix)) {
      answer$fields <- list(shape = dim(answer$matrix))
      answer$block <- writeBin(as.double(t(answer$matrix)), raw(), size = 8L, endian = "little")
    }
    .nirs4all_host_answer(output, answer$fields, answer$block)
  }
  invisible()
}

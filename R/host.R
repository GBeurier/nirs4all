# R as a program that runs operators for Core. The frames are those of
# `docs/host_programs.md` in nirs4all-core.
.nirs4all_host_protocol <- 1L

# The library functions that have a controller here: what makes it for a role,
# and the function whose parameters a recipe can give.
.nirs4all_host_operators <- function() list(
  "mixOmics::pls" = .nirs4all_host_mixomics("pls", "regressor"),
  "mixOmics::spls" = .nirs4all_host_mixomics("spls", "regressor"),
  "mixOmics::plsda" = .nirs4all_host_mixomics("plsda", "classifier"),
  "mixOmics::splsda" = .nirs4all_host_mixomics("splsda", "classifier"),
  "pls::plsr" = .nirs4all_host_plsr("plsr"),
  "pls::pcr" = .nirs4all_host_plsr("pcr"),
  "stats::lm" = list(roles = "regressor", make = function(role) nirs4all_lm),
  "glmnet::glmnet" = list(roles = "regressor", make = function(role) nirs4all_glmnet),
  "ranger::ranger" = list(roles = c("regressor", "classifier"), make = function(role)
    if (identical(role, "classifier")) nirs4all_ranger_classifier else nirs4all_ranger))

.nirs4all_host_mixomics <- function(name, role) {
  classifies <- identical(role, "classifier")
  make <- function(ncomp = 2L, ...) {
    given <- list(...)
    if (any(c("X", "Y", "mode", "multilevel") %in% names(given)))
      stop("Core gives the rows, and a model that predicts has the mode \"regression\"")
    ncomp <- as.integer(ncomp)
    nirs4all_controller(
      fit = function(X, y) {
        colnames(X) <- paste0("x", seq_len(ncol(X)))
        rownames(X) <- paste0("s", seq_len(nrow(X)))
        if (!classifies) given$mode <- "regression"
        do.call(getExportedValue("mixOmics", name), c(list(X, y, ncomp = ncomp), given))
      },
      predict = function(state, X) {
        colnames(X) <- colnames(state$X)
        rownames(X) <- paste0("s", seq_len(nrow(X)))
        if (classifies) {
          found <- stats::predict(state, X, dist = "max.dist")
          return(factor(found$class$max.dist[, ncomp], levels = levels(state$Y)))
        }
        # Rows, targets and numbers of components.
        found <- stats::predict(state, X)$predict
        matrix(found[, , ncomp], nrow = nrow(X))
      },
      name = paste0("mixOmics:", name), multi_output = !classifies,
      task = if (classifies) "classification" else "regression")
  }
  list(roles = role, make = function(role) make, reads = c("X", "Y", "mode", "multilevel"))
}

.nirs4all_host_plsr <- function(name) {
  make <- function(ncomp = 2L, ...) {
    given <- list(...)
    if (any(c("formula", "data") %in% names(given))) stop("Core gives the rows")
    ncomp <- as.integer(ncomp)
    nirs4all_controller(
      fit = function(X, y) do.call(getExportedValue("pls", name),
        c(list(y ~ X, ncomp = ncomp, data = list(X = X, y = y)), given)),
      predict = function(state, X)
        matrix(stats::predict(state, newdata = list(X = X), ncomp = ncomp), nrow = nrow(X)),
      name = paste0("pls:", name), multi_output = TRUE)
  }
  list(roles = "regressor", make = function(role) make, reads = c("formula", "data"))
}

# The function of a reference `package::name`, or NULL.
.nirs4all_host_function <- function(operator) {
  parts <- strsplit(operator, "::", fixed = TRUE)[[1L]]
  if (length(parts) != 2L || !requireNamespace(parts[[1L]], quietly = TRUE)) return(NULL)
  found <- tryCatch(getExportedValue(parts[[1L]], parts[[2L]]), error = function(e) NULL)
  if (is.function(found)) found
}

.nirs4all_host_describe <- function(operator) {
  found <- .nirs4all_host_function(operator)
  if (is.null(found)) return(NULL)
  known <- .nirs4all_host_operators()[[operator]]
  # The function of a package makes a controller, whose task a step checks.
  roles <- if (is.null(known)) c("regressor", "classifier") else known$roles
  parameters <- if (is.null(known) || !is.null(known$reads)) as.list(formals(args(found)))
  if (!is.null(known)) for (role in roles) {
    own <- as.list(formals(known$make(role)))
    parameters <- c(parameters, own[setdiff(names(own), names(parameters))])
  }
  open <- "..." %in% names(parameters)
  names <- setdiff(names(parameters), c("...", known$reads))
  params <- lapply(names, function(name) {
    default <- parameters[[name]]
    plain <- !missing(default) && is.atomic(default) && length(default) == 1L && !is.na(default)
    list(name = name, type = "any", default = if (plain) default)
  })
  package <- sub("::.*", "", operator)
  list(roles = as.list(roles), capabilities = as.list(if (open) "open_params"),
       inputs = list(y = "required"), params = params,
       library = paste(package, utils::packageVersion(package)))
}

# The controller of one step. `seed` is for an operator that has this parameter
# and whose recipe does not give it.
.nirs4all_host_controller <- function(call) {
  known <- .nirs4all_host_operators()[[call$operator]]
  role <- call$task$role
  make <- if (is.null(known)) .nirs4all_host_function(call$operator) else known$make(role)
  # A list of numbers in the recipe is a vector.
  params <- lapply(call$params, function(value)
    if (is.list(value) && is.null(names(value)) && all(lengths(value) == 1L)) unlist(value) else value)
  seeded <- "seed" %in% names(formals(make)) && is.null(params$seed) && !is.null(call$task$seed)
  if (seeded) params$seed <- call$task$seed
  made <- do.call(make, params)
  if (!inherits(made, "nirs4all_controller"))
    stop("`", call$operator, "` gives no nirs4all_controller(): write a function of a package that returns one")
  if (!identical(made$task, if (identical(role, "classifier")) "classification" else "regression"))
    stop("`", call$operator, "` is a controller for ", made$task, ", and this step is a ", role)
  list(made = made, seeded = if (seeded) "seed" else character())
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
    switch(call$action,
      describe = {
        described <- .nirs4all_host_describe(call$operator)
        if (!is.null(described) && !is.null(call$task$role)) .nirs4all_host_controller(call)
        list(fields = list(operator = described))
      },
      fit = {
        controller <- .nirs4all_host_controller(call)
        classes <- NULL
        if (identical(call$task$role, "classifier")) {
          classes <- sort(unique(as.integer(y)))
          y <- factor(as.integer(y), levels = classes)
        } else if (ncol(y) == 1L) {
          y <- as.numeric(y)
        } else if (!isTRUE(controller$made$multi_output)) {
          stop("`", call$operator, "` learns one target, and the dataset has ", ncol(y))
        }
        kept <- keep(list(controller = controller$made, classes = classes,
                          state = controller$made$fit(x, y)))
        list(fields = c(kept, list(seeded = as.list(controller$seeded))))
      },
      predict = {
        values <- model$controller$predict(model$state, x)
        if (is.factor(values)) values <- as.character(values)
        list(matrix = matrix(as.numeric(values), nrow = nrow(x)))
      },
      predict_proba = if (is.null(model$controller$predict_proba)) list() else {
        values <- model$controller$predict_proba(model$state, x)
        list(matrix = unname(values[, as.character(model$classes), drop = FALSE]))
      },
      # The controller comes from the recipe again, so the state is what the library made.
      export = list(block = serialize(list(classes = model$classes, state = model$state), NULL)),
      load = {
        saved <- unserialize(state)
        saved$controller <- .nirs4all_host_controller(call)$made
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
#' These functions can be the model of a recipe, with their own parameters:
#' `mixOmics::pls`, `mixOmics::spls`, `mixOmics::plsda`, `mixOmics::splsda`,
#' `pls::plsr`, `pls::pcr`, `stats::lm`, `glmnet::glmnet` with one `lambda`, and
#' `ranger::ranger`. So can each exported function of a package that returns a
#' [nirs4all_controller()].
#' @return Nothing. The function ends with its standard input.
#' @export
nirs4all_host <- function() {
  options(warn = 1)
  input <- file("stdin", "rb")
  output <- if (.Platform$OS.type == "windows") processx::conn_create_fd(1L) else
    file("/dev/stdout", "wb", raw = TRUE)
  # What a package prints goes to the error output, and never into an answer.
  sink(stderr())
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

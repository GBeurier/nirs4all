# R runs operators for Core using the frames defined in `core/docs/host_programs.md`.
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
  changes <- c("transformer", "augmenter")
  kinds <- list(transformation = changes, filter = "sample_filter", splitter = "splitter", regressor = "regressor", classifier = "classifier")
  # Core asks for the capabilities of a name before it sends the object or the parameters.
  describe <- function(roles, params = list(), open = FALSE, stateless = FALSE, labels = FALSE) list(
    roles = as.list(roles), capabilities = as.list(c(if (open) "open_params", if (stateless) "stateless", if (labels) "labelled_rows")),
    inputs = .nirs4all_host_inputs(roles, made), columns = made$columns, params = params, library = paste(package, utils::packageVersion(package)))
  if (operator == .nirs4all_trained_class) return(list(
    roles = list("transformer", "regressor", "classifier"), capabilities = list("trained", "stateless"),
    inputs = list(x = "required", y = "optional", sample_weight = "none", groups = "none", metadata = "none"),
    params = lapply(c("file", "name", "sha256", "object"), function(name) list(name = name, type = "any")), library = paste("R", getRversion())))
  if (operator %in% .nirs4all_saved) {
    kind <- names(.nirs4all_saved)[.nirs4all_saved == operator]
    roles <- if (kind != "model") kinds[[kind]] else if (is.null(made)) both else roles_of(made$task)
    return(describe(roles, list(list(name = "object", type = "any")), stateless = !is.null(made$transform) && is.null(made$fit),
                    labels = !kind %in% c("filter", "splitter")))
  }
  found <- .nirs4all_host_function(operator)
  if (is.null(found)) return(NULL)
  known <- .nirs4all_host_library(operator)
  rows <- is.null(known) && .nirs4all_takes_rows(found)
  parameters <- as.list(formals(args(found)))
  if (!is.null(made$engine) && startsWith(operator, "parsnip::")) {
    fits <- parsnip::get_fit(sub(".*::", "", operator))
    fit <- fits$value[fits$engine == made$engine & fits$mode == made$task]
    if (length(fit)) {
      target <- paste(fit[[1L]]$func, collapse = "::")
      engine <- .nirs4all_libraries()[[target]]
      if (!is.null(engine)) {
        known$forwards <- c(target, engine$forwards)
        known$extra <- engine$extra
        known$open <- FALSE
      }
    }
  }
  for (target in known$forwards) {
    extra <- as.list(formals(.nirs4all_host_function(target)))
    parameters <- c(parameters, extra[setdiff(names(extra), names(parameters))])
  }
  parameters[c(known$extra, made$learner_params)] <- list(NULL)
  parameters[names(known$defaults)] <- known$defaults
  if (rows) parameters <- parameters[-1L]
  params <- lapply(setdiff(names(parameters), c("...", known$reserved)), function(name) {
    default <- parameters[[name]]
    plain <- !missing(default) && is.atomic(default) && length(default) == 1L && !is.na(default)
    list(name = name, type = "any", default = if (plain) default)
  })
  roles <- if (rows) changes else if (is.null(known)) c(both, changes, "sample_filter", "splitter") else
    if (is.null(known$task)) both else roles_of(known$task)
  open <- if (is.null(known)) "..." %in% names(parameters) else isTRUE(known$open) && is.null(made$learner_params)
  describe(roles, params, open = open, stateless = rows, labels = is.null(known) && !rows)
}

# What the functions of an operator read beside the rows. Before its parameters are known, it may read all of it.
.nirs4all_host_inputs <- function(roles, made) {
  read <- if (is.null(made$split)) made$keep else made$split
  reads <- function(name) if (is.null(read)) "optional" else if (!name %in% names(formals(read))) "none" else
    if (nzchar(paste(deparse(formals(read)[[name]]), collapse = ""))) "optional" else "required"
  if (identical(roles, "sample_filter")) {
    if (identical(reads("metadata"), "required")) return(list(x = "none", y = "none", metadata = "required"))
    fitted <- !is.null(made$fit) && "y" %in% names(formals(made$fit))
    return(list(y = if (fitted) "required" else reads("y"), sample_weight = if (is.null(made$fit)) "none" else "optional"))
  }
  if (identical(roles, "splitter")) return(list(y = reads("y"), groups = reads("groups")))
  list(y = if ("transformer" %in% roles) "optional" else "required", groups = "optional", sample_weight = "optional")
}

# The controller of one step.
.nirs4all_host_controller <- function(call) {
  operator <- call$operator
  # A list of numbers in the recipe is a vector.
  given <- lapply(call$params, function(value)
    if (is.list(value) && is.null(names(value)) && all(lengths(value) == 1L)) unlist(value) else value)
  classifies <- identical(call$task$role, "classifier")
  known <- .nirs4all_host_library(operator)
  if (operator %in% .nirs4all_saved) {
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
  place <- c(model = "model", transformation = "preprocessing", filter = "exclude", splitter = "split")
  asked <- c(transformer = "transformation", augmenter = "transformation", sample_filter = "filter", splitter = "splitter")
  if (!is.null(call$task$role)) {
    kind <- if (call$task$role %in% names(asked)) asked[[call$task$role]] else "model"
    if (.nirs4all_kind(made) != kind) stop("`", operator, "` is a ", .nirs4all_kind(made), ": write it under `", place[[.nirs4all_kind(made)]], "`")
  }
  if (isTRUE(call$task$role %in% c("regressor", "classifier"))) {
    task <- if (classifies) "classification" else "regression"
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
  asks <- if (!is.null(made$fit)) names(formals(made$fit))
  arguments <- list(x)
  classes <- NULL
  if (!is.null(y)) {
    if (identical(call$task$role, "classifier")) {
      classes <- sort(unique(as.integer(y)))
      y <- factor(as.integer(y), levels = classes)
    } else if (ncol(y) == 1L) {
      y <- as.numeric(y)
    } else if (.nirs4all_kind(made) == "model" && !made$multi_output)
      stop("`", operator, "` learns one target, and the dataset has ", ncol(y), ": name one with `fit_inputs`")
    if ("y" %in% asks || "..." %in% asks) arguments$y <- y
  }
  weights <- unlist(call$rows$sample_weight)
  if ("weights" %in% asks) arguments["weights"] <- list(weights) else
    if (!is.null(weights)) stop("`", operator, "` reads no weights")
  if ("seed" %in% asks) arguments$seed <- seed
  drew <- FALSE
  state <- if (!is.null(made$fit)) .nirs4all_seeded(seed, {
    before <- .Random.seed
    fitted <- .nirs4all_asked(made$fit, arguments, rows = call$rows)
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

# Call `ask` with the arguments that it has among these.
.nirs4all_asked <- function(ask, first, others = list(), rows = NULL) {
  wants <- names(formals(ask))
  if (!is.null(rows)) {
    if ("metadata" %in% wants) first$metadata <- .nirs4all_metadata(rows)
    if ("sample_ids" %in% wants) first$sample_ids <- unlist(rows$sample_ids)
    if ("groups" %in% wants) first["groups"] <- list(unlist(if (is.null(rows$group_names)) rows$groups else rows$group_names))
    if ("axis" %in% wants) first["axis"] <- list(if (!is.null(rows$axis)) list(unit = rows$axis[[1L]], values = unlist(rows$axis[[2L]])))
  }
  do.call(ask, c(first, others[intersect(names(others), wants)]))
}

.nirs4all_metadata <- function(rows) lapply(rows$metadata, function(cells) unlist(lapply(cells, function(cell) if (is.null(cell)) NA else cell)))

# The folds of a splitter of R, whose rows Core counts from 0.
.nirs4all_host_folds <- function(call, x, y) {
  made <- .nirs4all_host_controller(call)
  seed <- if (is.null(call$task$seed)) 0L else as.integer(call$task$seed)
  given <- list(y = if (!is.null(y) && ncol(y) == 1L) as.numeric(y) else y, groups = unlist(call$rows$groups), seed = seed)
  drew <- FALSE
  folds <- .nirs4all_seeded(seed, {
    before <- .Random.seed
    found <- .nirs4all_asked(made$split, list(x), given)
    drew <- !identical(before, get0(".Random.seed", envir = globalenv()))
    found
  })
  # One fold that is not in a list would be read as two: its training rows and its validation rows.
  if (any(c("train", "validation") %in% names(folds)))
    stop("`", call$operator, "` returns a list with one entry for each fold: write `list(list(train = , validation = ))` for one fold")
  rows <- seq_len(nrow(x))
  folds <- lapply(unname(folds), function(fold) {
    held <- if (is.list(fold)) fold$validation else fold
    train <- if (is.list(fold)) fold$train else setdiff(rows, held)
    if (!length(held) || !all(c(held, train) %in% rows)) stop("`", call$operator, "` gives for each fold the numbers of its validation rows, from 1 to ", nrow(x))
    list(train = as.list(as.integer(train) - 1L), validation = as.list(as.integer(held) - 1L))
  })
  list(fields = list(folds = folds, seeded = as.list(c(if ("seed" %in% names(formals(made$split))) "seed", if (drew) "set.seed"))))
}

# The rows that a filter keeps, as 1 and 0.
.nirs4all_host_mask <- function(call, made, model, x, y) {
  kept <- if ("metadata" %in% names(formals(made$keep))) made$keep(.nirs4all_metadata(call$rows)) else
    .nirs4all_asked(made$keep, if (is.null(made$fit)) list(x) else list(model$state, x), list(y = if (!is.null(y) && ncol(y) == 1L) as.numeric(y) else y))
  if (!is.logical(kept) || anyNA(kept)) stop("`", call$operator, "` must say TRUE or FALSE for each row")
  .nirs4all_host_numbers(kept, x, call$operator)
}

.nirs4all_describe_metric <- function(operator) {
  if (operator == .nirs4all_saved_metric) return(list(roles = list(), library = paste("R", getRversion())))
  package <- sub("::.*", "", operator)
  if (!is.null(.nirs4all_host_function(operator))) list(roles = list(), library = paste(package, utils::packageVersion(package)))
}

# What a metric of the user gives for predicted values x and measured values y, or NULL when it is no finite number. Classes
# are factors when the rows have their names.
.nirs4all_host_score <- function(call, x, y) {
  metric <- if (call$operator == .nirs4all_saved_metric) .nirs4all_open_object(call$params$object, renderer = TRUE) else
    .nirs4all_host_function(call$operator)
  if (is.null(metric)) stop("this R has no function `", call$operator, "`")
  classes <- call$rows$class_names
  read <- function(values) {
    if (length(classes)) values <- as.data.frame(Map(function(codes, names) factor(codes, seq_along(names) - 1L, unlist(names)),
      split(values, col(values)), classes), col.names = paste0("y", seq_along(classes)))
    if (ncol(values) == 1L) values[, 1L] else values
  }
  measured <- read(y)
  predicted <- read(x)
  # A metric of yardstick reads the columns of a data frame.
  value <- if (inherits(metric, "metric"))
    metric(data.frame(measured, predicted), truth = "measured", estimate = "predicted")$.estimate else
    do.call(metric, c(list(measured, predicted), call$params[names(call$params) != "object"]))
  if (length(value) != 1L || !is.numeric(value) && !is.logical(value)) stop("a metric gives one number, and yours gave ", length(value), " of class ", class(value)[[1L]])
  if (is.finite(value)) as.numeric(value)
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
    ask <- function(f) .nirs4all_seeded(model$seed, .nirs4all_asked(f,
      if (is.null(made$fit)) list(x) else list(model$state, x), rows = call$rows))
    scores <- function() {
      found <- ask(made$predict_proba)
      found[, as.character(model$classes), drop = FALSE]
    }
    switch(call$action,
      render = {
        draw <- if (call$operator == "nirs4all::saved_renderer") .nirs4all_open_object(call$params$object, renderer = TRUE) else
          .nirs4all_host_function(call$operator)
        if (is.null(draw)) stop("this R has no function `", call$operator, "`")
        picture <- draw(call$params$chart)
        if (inherits(picture, "ggplot")) {
          file <- tempfile(fileext = paste0(".", call$params$format))
          device <- if (call$params$format == "svg") grDevices::svg else call$params$format
          ggplot2::ggsave(file, picture, device = device, width = 8, height = 5)
          picture <- list(format = call$params$format, content = readBin(file, "raw", file.size(file)))
        }
        bytes <- picture$content
        if (is.character(bytes)) bytes <- charToRaw(enc2utf8(bytes))
        if (!is.raw(bytes)) stop("give a list with format and content, or a ggplot")
        list(fields = list(result = picture$format), block = bytes)
      },
      describe = if (identical(call$task$role, "metric")) list(fields = list(operator = .nirs4all_describe_metric(call$operator))) else {
        made <- if (!is.null(call$task$role) && call$operator != .nirs4all_trained_class) .nirs4all_host_controller(call)
        list(fields = list(operator = .nirs4all_host_describe(call$operator, made)))
      },
      fit = {
        if (call$operator == .nirs4all_trained_class) {
          model <- .nirs4all_trained_model(call, x, y, state)
          return(list(fields = keep(c(list(controller = .nirs4all_trained_controller(model)), model))))
        }
        found <- .nirs4all_fit(call, .nirs4all_host_controller(call), x, y)
        list(fields = c(keep(found$model), list(seeded = found$seeded)))
      },
      predict = .nirs4all_host_numbers(if (is.null(made$predict))
        model$classes[max.col(scores(), ties.method = "first")] else ask(made$predict), x, call$operator),
      predict_proba = if (is.null(made$predict_proba)) list() else .nirs4all_host_numbers(scores(), x, call$operator),
      transform = {
        # Each copy of an augmenter has its own seed.
        if (identical(call$task$role, "augmenter") && !is.null(call$task$seed)) model$seed <- as.integer(call$task$seed)
        .nirs4all_host_numbers(ask(made$transform), x, call$operator)
      },
      split = .nirs4all_host_folds(call, x, y),
      mask = .nirs4all_host_mask(call, made, model, x, y),
      score = list(fields = list(result = .nirs4all_host_score(call, x, y))),
      # The controller comes from the recipe again, so the state is what the library made.
      export = list(block = serialize(model[intersect(c("classes", "state", "seed", "own"), names(model))], NULL)),
      load = {
        saved <- unserialize(state)
        saved$controller <- if (call$operator == .nirs4all_trained_class) .nirs4all_trained_controller(saved) else .nirs4all_host_controller(call)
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
  # Packages belong to the machine; any other error refuses these rows. Core knows the texts about memory.
  list(error = list(message = conditionMessage(error), refused = !inherits(error, "packageNotFoundError")))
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

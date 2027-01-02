# R objects that were trained before a run: models and transformations of R libraries, in memory or in a `.rds` file.

.nirs4all_trained_class <- "nirs4all::TrainedOperator"

#' A trained model or transformation in a recipe
#'
#' The run uses the object as it is: no fold and no final training changes it. The path of a file is enough in a recipe, as
#' `list(model = "ridge.rds")`, and [nirs4all_predict()] takes this path too. A recipe of R also takes the trained files that Core
#' reads, `.onnx` and `.n4a`, and those of Python (`.joblib`, `.pkl`, `.h5`, `.keras`, `.pt`...) when `NIRS4ALL_HOST_PYTHON` names a
#' Python with nirs4all.
#'
#' These objects need no function: a model of `lm`, `glm`, `pls`, `ranger`, `randomForest`, `rpart`, `glmnet`, `xgboost`, `mlr3`, `parsnip`,
#' `workflows` or `caret`, the result of `prcomp`, and a prepared recipe of the package `recipes`. So does another model whose `predict()` takes
#' a data frame and gives numbers or classes.
#' @param object A trained object, or the path of its `.rds` file. Reading a file can run code: open only a file that you trust.
#' @param predict For another object: a function of the object and `X`, a numeric matrix, that gives numbers or classes.
#' @param predict_proba For a classifier: a function of the object and `X` that gives a matrix with one column for each class, named as it.
#' @param transform For a transformation: a function of the object and `X` that gives a matrix.
#' @return The step of a recipe.
#' @examples
#' X <- matrix(rnorm(300), 30)
#' recipe <- list(nirs4all_trained(prcomp(X)), nirs4all_operator("stats::lm"))
#' @export
nirs4all_trained <- function(object, predict = NULL, predict_proba = NULL, transform = NULL) {
  name <- class(object)[[1L]]
  if (.nirs4all_is_path(object)) {
    if (!file.exists(object)) stop("There is no model file `", object, "`.", call. = FALSE)
    if (!.nirs4all_is_trained_file(object)) stop("nirs4all_trained() reads `.rds` files. Write the path `", object, "` itself in the recipe.", call. = FALSE)
    name <- basename(object)
    object <- readRDS(object)
  }
  functions <- list(predict = predict, predict_proba = predict_proba, transform = transform)
  held <- if (inherits(object, "nirs4all_trained")) object else
    structure(list(object = object, functions = Filter(Negate(is.null), functions), name = name, packages = .nirs4all_trained_packages(object)), class = "nirs4all_trained")
  .nirs4all_trained_functions(held)
  held
}

.nirs4all_is_trained_file <- function(path) .nirs4all_is_path(path) && grepl("\\.rds$", path, ignore.case = TRUE)

.nirs4all_write_trained <- function(held) list(
  class = paste0("r:", .nirs4all_trained_class),
  params = list(name = held$name, object = gsub("\n", "", jsonlite::base64_enc(memCompress(serialize(held, NULL), "xz")), fixed = TRUE)))

# The trained object that a step names.
.nirs4all_open_trained <- function(params) {
  if (is.null(params$object)) return(nirs4all_trained(params$file))
  unserialize(memDecompress(jsonlite::base64_dec(params$object), "xz"))
}

# The package of each class of models whose package does not have the name of the class.
.nirs4all_trained_homes <- c(mvr = "pls", xgb.Booster = "xgboost", Learner = "mlr3", model_fit = "parsnip", workflow = "workflows", train = "caret",
  recipe = "recipes", cv.glmnet = "glmnet", lda = "MASS", qda = "MASS", svm = "e1071", naiveBayes = "e1071", multinom = "nnet", nnet = "nnet", gam = "mgcv",
  ksvm = "kernlab", cubist = "Cubist", C5.0 = "C50", mixo_pls = "mixOmics", mixo_spls = "mixOmics", mixo_plsda = "mixOmics", mixo_splsda = "mixOmics")

# The packages that hold the `predict()` of an object: another R process has to load them.
.nirs4all_trained_packages <- function(object) {
  classes <- class(object)
  homes <- lapply(classes, function(own) {
    method <- utils::getS3method("predict", own, optional = TRUE)
    if (!is.null(method)) return(environmentName(topenv(environment(method))))
    home <- if (own %in% names(.nirs4all_trained_homes)) .nirs4all_trained_homes[[own]] else own
    if (requireNamespace(home, quietly = TRUE)) home
  })
  found <- unlist(c(homes, attr(classes, "package")))
  setdiff(unique(found), c("", "base", "stats", "R_GlobalEnv", "nirs4all"))
}

# The names of the columns of the training, in their order, or NULL.
.nirs4all_trained_columns <- function(object) {
  found <- if (inherits(object, "ranger")) object$forest$independent.variable.names else
    if (inherits(object, "randomForest")) rownames(object$importance) else
    if (inherits(object, "Learner")) object$state$train_task$feature_names else
    if (inherits(object, "workflow")) names(workflows::extract_mold(object)$predictors) else
    if (inherits(object, "model_fit")) { if (is.null(object$preproc$x_names)) return(.nirs4all_trained_columns(object$fit)) else object$preproc$x_names } else
    if (inherits(object, "train")) setdiff(names(object$trainingData), c(".outcome", ".weights")) else
    if (inherits(object, "prcomp")) rownames(object$rotation) else
    if (inherits(object, "recipe")) object$var_info$variable[object$var_info$role == "predictor"] else
    if (inherits(object, c("glmnet", "cv.glmnet"))) rownames(stats::coef(object))[-1L]
  if (is.null(found)) {
    terms <- tryCatch(stats::terms(object), error = function(e) NULL)
    if (!is.null(terms)) found <- all.vars(stats::delete.response(terms))
  }
  if (length(found)) found
}

# The functions of `X` that a trained object answers, as those of nirs4all_controller().
.nirs4all_trained_functions <- function(held) {
  object <- held$object
  for (package in held$packages) if (!requireNamespace(package, quietly = TRUE)) stop("`", held$name, "` needs the package ", package)
  if (length(held$functions)) return(lapply(held$functions, function(ask) function(X) ask(object, X)))
  columns <- .nirs4all_trained_columns(object)
  named <- function(X) {
    if (is.null(columns)) return(.nirs4all_frame(X))
    # One variable of a formula can hold the whole matrix, as `pls::plsr(y ~ X)`.
    if (length(columns) == 1L && ncol(X) > 1L) return(stats::setNames(list(X), columns))
    if (length(columns) != ncol(X)) stop("`", held$name, "` was trained on ", length(columns), " columns, and receives ", ncol(X))
    stats::setNames(as.data.frame(X), columns)
  }
  table <- function(X) as.matrix(named(X))
  ask <- function(X, ...) stats::predict(object, named(X), ...)
  scored <- function(scores, predict = NULL) list(
    predict = if (is.null(predict)) function(X) { found <- scores(X); colnames(found)[max.col(found, ties.method = "first")] } else predict,
    predict_proba = scores)
  if (inherits(object, "prcomp")) return(list(transform = function(X) unname(stats::predict(object, table(X)))))
  if (inherits(object, "recipe")) return(list(transform = function(X) as.matrix(recipes::bake(object, named(X), recipes::all_predictors()))))
  if (inherits(object, "mvr")) return(list(predict = function(X) matrix(ask(X, ncomp = object$ncomp), nrow(X))))
  if (inherits(object, "ranger")) {
    values <- function(X) stats::predict(object, named(X))$predictions
    return(if (identical(object$treetype, "Probability estimation")) scored(values) else list(predict = values))
  }
  if (inherits(object, c("glmnet", "cv.glmnet"))) {
    if (inherits(object, "glmnet") && length(object$lambda) != 1L)
      stop("this glmnet holds ", length(object$lambda), " models, one for each lambda: give `predict = function(object, X) predict(object, X, s = 0.1)` to nirs4all_trained(), or a cv.glmnet")
    s <- if (inherits(object, "cv.glmnet")) "lambda.min" else object$lambda
    classes <- if (inherits(object, "cv.glmnet")) object$glmnet.fit$classnames else object$classnames
    values <- function(X) stats::predict(object, newx = table(X), s = s, type = "response")
    if (is.null(classes)) return(list(predict = function(X) matrix(values(X), nrow(X))))
    return(scored(function(X) {
      found <- values(X)
      found <- if (length(classes) == 2L) cbind(1 - found[, 1L], found[, 1L]) else matrix(found, nrow(X))
      structure(found, dimnames = list(NULL, classes))
    }))
  }
  if (inherits(object, "xgb.Booster")) return(list(predict = function(X)
    .nirs4all_xgboost_rows(stats::predict(object, xgboost::xgb.DMatrix(X)), nrow(X))))
  if (inherits(object, "Learner")) {
    answer <- function(X) object$predict_newdata(named(X))
    return(if (inherits(object, "LearnerClassif") && "prob" %in% object$predict_type) scored(function(X) answer(X)$prob) else
      list(predict = function(X) as.vector(answer(X)$response)))
  }
  if (inherits(object, c("model_fit", "workflow"))) {
    mode <- if (inherits(object, "workflow")) workflows::extract_spec_parsnip(object)$mode else object$spec$mode
    if (!identical(mode, "classification")) return(list(predict = function(X) as.matrix(ask(X))))
    return(scored(function(X) {
      found <- as.matrix(ask(X, type = "prob"))
      structure(found, dimnames = list(NULL, sub("^\\.pred_", "", colnames(found))))
    }))
  }
  if (inherits(object, "glm") && identical(object$family$family, "binomial")) {
    classes <- levels(stats::model.response(stats::model.frame(object)))
    values <- function(X) as.numeric(ask(X, type = "response"))
    return(if (is.null(classes)) list(predict = values) else
      scored(function(X) { found <- values(X); structure(cbind(1 - found, found), dimnames = list(NULL, classes)) }))
  }
  if (inherits(object, c("lda", "qda"))) return(scored(function(X) ask(X)$posterior))
  classifies <- inherits(object, "randomForest") && identical(object$type, "classification") ||
    inherits(object, "rpart") && identical(object$method, "class") || inherits(object, "train") && identical(object$modelType, "Classification")
  if (classifies) {
    if (!inherits(object, "train") || is.function(object$modelInfo$prob)) return(scored(function(X) as.matrix(ask(X, type = "prob"))))
  }
  if (is.null(utils::getS3method("predict", class(object)[[1L]], optional = TRUE)) &&
      !any(vapply(class(object), function(own) !is.null(utils::getS3method("predict", own, optional = TRUE)), TRUE)))
    stop("a ", class(object)[[1L]], " has no `predict`: give `predict` or `transform` to nirs4all_trained(), or train it first")
  list(predict = function(X) {
    found <- if (inherits(object, "glm")) ask(X, type = "response") else ask(X)
    if (is.factor(found) || is.character(found)) as.character(found) else found
  })
}

# What a run keeps of a trained object: its classes are the numbers of those of the dataset.
.nirs4all_trained_model <- function(call, x, y, state) {
  held <- if (is.null(state)) .nirs4all_open_trained(call$params) else unserialize(state)$state
  model <- list(state = held, seed = 0L)
  if (!identical(call$task$role, "classifier")) return(model)
  functions <- .nirs4all_trained_functions(held)
  known <- unlist(call$rows$class_names[1L])
  few <- x[seq_len(min(64L, nrow(x))), , drop = FALSE]
  own <- if (!is.null(functions$predict_proba)) colnames(functions$predict_proba(few)) else sort(unique(as.character(functions$predict(x))))
  numbers <- if (is.null(known)) suppressWarnings(as.integer(own)) else match(own, known) - 1L
  if (!length(own) || anyNA(numbers)) stop("`", held$name, "` knows the class `", own[is.na(numbers)][1L], "`, which this dataset does not have. Its classes are ",
    paste(own, collapse = ", "), ", and those of the dataset ", if (is.null(known)) "numbers" else paste(known, collapse = ", "))
  # Without probabilities, the model may know classes that no row here shows.
  if (is.null(functions$predict_proba)) {
    own <- if (is.null(known)) as.character(sort(unique(as.integer(y)))) else known
    numbers <- if (is.null(known)) as.integer(own) else seq_along(known) - 1L
  }
  c(model, list(own = own, classes = numbers))
}

.nirs4all_trained_controller <- function(model) {
  functions <- .nirs4all_trained_functions(model$state)
  numbers <- function(found) {
    if (is.null(model$own)) return(found)
    at <- match(as.character(found), model$own)
    if (anyNA(at)) stop("`", model$state$name, "` gives the class `", found[is.na(at)][1L], "`, which this dataset does not have")
    model$classes[at]
  }
  structure(list(
    fit = function(X) NULL,
    predict = if (!is.null(functions$predict) || !is.null(functions$predict_proba)) function(state, X) {
      if (!is.null(functions$predict)) return(numbers(functions$predict(X)))
      found <- functions$predict_proba(X)
      numbers(colnames(found)[max.col(found, ties.method = "first")])
    },
    predict_proba = if (!is.null(functions$predict_proba) && !is.null(model$own)) function(state, X)
      structure(functions$predict_proba(X)[, model$own, drop = FALSE], dimnames = list(NULL, model$classes)),
    # A model gives its predictions or its probabilities as columns.
    transform = function(state, X) if (!is.null(functions$transform)) functions$transform(X) else
      if (!is.null(functions$predict_proba)) functions$predict_proba(X) else functions$predict(X)), class = "nirs4all_controller")
}

# The predictions of a trained object alone, as those of a run.
.nirs4all_predict_trained <- function(held, data, sample_ids = NULL) {
  given <- if (is.matrix(data) || is.data.frame(data)) list(X = data) else data
  if (is.null(given$X)) stop("a trained R object predicts a matrix, or `list(X = X, sample_ids = ids)`", call. = FALSE)
  X <- .nirs4all_matrix(given$X)
  functions <- .nirs4all_trained_functions(held)
  if (is.null(functions$predict) && is.null(functions$predict_proba)) stop("`", held$name, "` is a transformation: use it as a step of a recipe", call. = FALSE)
  scores <- if (!is.null(functions$predict_proba)) functions$predict_proba(X)
  found <- if (!is.null(functions$predict)) functions$predict(X) else colnames(scores)[max.col(scores, ties.method = "first")]
  if (is.matrix(found) && ncol(found) == 1L || !is.matrix(found)) found <- if (is.factor(found)) as.character(found) else as.vector(found) else found <- unname(found)
  ids <- .nirs4all_prediction_ids(X, if (is.null(sample_ids)) given$sample_ids else sample_ids)
  structure(list(y_pred = found, raw_values = found, sample_ids = if (is.null(ids)) paste0("predict:", seq_len(nrow(X))) else as.character(ids),
                 target_names = as.character(seq_len(NCOL(found)) - 1L), y_proba = scores, class_names = colnames(scores)), class = "nirs4all_prediction", unnamed_targets = TRUE)
}

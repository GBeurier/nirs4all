# The operators of R libraries in a recipe. Core gives the rows of each fit and of each
# prediction, and R calls the library.

#' A step of a recipe
#'
#' A recipe is a list of steps, and a step names an operator and its parameters. This function
#' writes one. A list `list(class = "r:ranger::ranger", params = list(num.trees = 100))` is the same.
#'
#' The operators of Methods have the prefix `n4m:`, and the objects of the package `n4m`, such as
#' `n4m::n4m_snv()`, are steps too. The functions of R packages below learn and predict:
#'
#' * `stats::lm`, `pls::plsr`, `pls::pcr`, `mixOmics::pls` and `mixOmics::spls` for numbers.
#' * `mixOmics::plsda` and `mixOmics::splsda` for classes.
#' * `ranger::ranger`, `glmnet::glmnet` with one `lambda`, and `xgboost::xgb.train` for both.
#' * `mlr3::lrn`, whose parameter `.key` names the learner, as `regr.rpart`: the general way to
#'   the models of R.
#' * the models of `parsnip`, as `parsnip::rand_forest`, with the parameter `engine`.
#'
#' So does each function of a package that returns a [nirs4all_controller()]. A function of a package whose
#' first argument is the matrix of the spectra, as `prospectr::standardNormalVariate`, changes the
#' spectra of each row alone. A step can also be an R object: a [nirs4all_controller()], a model of
#' `parsnip`, a learner of `mlr3`, or a function of the matrix. The model file keeps this object.
#' @param name The operator, as `"n4m:models.pls.pls_regression"` or `"ranger::ranger"`.
#' @param ... Its parameters. A search of the recipe can change them.
#' @return The step.
#' @examples
#' nirs4all_operator("ranger::ranger", num.trees = 100)
#' @export
nirs4all_operator <- function(name, ...) {
  if (!grepl("^[a-z0-9]+:[^:]", name)) name <- paste0("r:", name)
  structure(list(class = name, params = list(...)), class = "nirs4all_operator")
}

#' An operator from your own R functions
#'
#' Core calls these functions for each fold, and for the final model. They see the rows of their
#' own fit only. The fitted model goes in the model file as R bytes: open only a file that you trust.
#' A fit can also ask for `axis`, a list with `unit` and `values`, or `NULL` without a known axis.
#' In `fit`, `transform`, `predict` and `predict_proba`, name `sample_ids`, `groups` or `metadata`
#' to receive the names of the rows, their groups or a list of columns for that call.
#' @param fit A function of `X`, a numeric matrix, and `y`, that returns the fitted model: a numeric
#'   vector, a matrix with one column for each target, or a factor. When it has them, it also
#'   receives `weights`, the weights of the rows or `NULL`, and `seed`. R's random numbers start
#'   from this seed in any case. A transformation without `fit` learns nothing.
#' @param predict A function of the fitted model and `X`, for a model: numbers, or classes.
#' @param predict_proba A function of the fitted model and `X`, for a classifier: a matrix with one
#'   column for each class, named as the levels of `y`. `predict` then has a default.
#' @param transform A function of the fitted model and `X`, for a transformation: a matrix with the same
#'   rows. Without `fit`, a function of `X`. Under `sample_augmentation` in a recipe, the function receives the training rows
#'   to copy, and gives the copies: its random numbers start from another seed for each copy.
#' @param keep For a filter, under `exclude` or `tag` in a recipe: a function of the fitted model and `X` that says for each row
#'   whether it stays. Without `fit`, a function of `X`. It can also have the argument `y`. Or a function of `metadata` alone, a
#'   list of columns: its rows then leave the run before the folds.
#' @param split For the folds of a run: a function of `X` that returns a list with one entry for each fold, the numbers of its
#'   validation rows, or `list(train =, validation =)`. One fold is a list too: `list(list(train =, validation =))`. It can also have the arguments `y`, `groups`, a number for each row, and `seed`.
#' @param task `"regression"`, `"classification"`, or both, for a model.
#' @param multi_output Whether the model learns several targets together.
#' @param columns For a transformation, how many columns it gives, for [nirs4all_pipeline_columns()]: `list(form = "exact")` for
#'   as many as it receives, `list(form = "exact", columns = 5)`, or `list(form = "at_most", columns = 5)`. `"exact"` is
#'   a promise for every fit: a recipe that needs more columns is refused before the first one.
#' @return The operator, for a step of a recipe.
#' @examples
#' ridge <- nirs4all_controller(
#'   fit = function(X, y) solve(crossprod(X) + diag(ncol(X)), crossprod(X, y)),
#'   predict = function(model, X) X %*% model)
#' recipe <- list(n4m::n4m_snv(), list(model = ridge))
#'
#' # One fold, whose validation rows are the last quarter.
#' last_quarter <- nirs4all_controller(split = function(X) {
#'   first <- seq_len(floor(0.75 * nrow(X)))
#'   list(list(train = first, validation = setdiff(seq_len(nrow(X)), first)))
#' })
#' recipe <- list(list(split = last_quarter), list(model = ridge))
#' @export
nirs4all_controller <- function(fit = NULL, predict = NULL, predict_proba = NULL, transform = NULL,
                                task = "regression", multi_output = FALSE, keep = NULL, split = NULL, columns = NULL) {
  task <- match.arg(task, c("regression", "classification"), several.ok = TRUE)
  given <- list(fit = fit, predict = predict, predict_proba = predict_proba, transform = transform, keep = keep, split = split)
  for (name in names(given)) if (!is.null(given[[name]]) && !is.function(given[[name]]))
    stop("`", name, "` must be a function", call. = FALSE)
  model <- !is.null(predict) || !is.null(predict_proba)
  if (sum(model, !is.null(transform), !is.null(keep), !is.null(split)) != 1L || model && is.null(fit))
    stop("a model needs `fit`, and `predict` or `predict_proba`; a transformation needs `transform`, a filter `keep`, and folds `split`", call. = FALSE)
  if (!is.null(keep) && "metadata" %in% names(formals(keep)) && (length(formals(keep)) > 1L || !is.null(fit)))
    stop("a filter reads `X`, or `metadata` alone: write two filters", call. = FALSE)
  structure(c(given, list(task = task, multi_output = multi_output, columns = columns)), class = "nirs4all_controller")
}

#' A transformation with the steps of the package recipes
#' @param steps A function that receives a recipe of the package `recipes`, whose predictors are `x1`, `x2`...,
#'   and adds steps to it. In a fit with known values, their columns are the outcomes.
#' @return A [nirs4all_controller()].
#' @examples
#' nirs4all_recipes(function(recipe) recipes::step_pca(recipe, recipes::all_predictors(), num_comp = 5))
#' @export
nirs4all_recipes <- function(steps) nirs4all_controller(
  fit = function(X, y = NULL) {
    data <- .nirs4all_frame(X)
    outcomes <- if (!is.null(y)) as.data.frame(y)
    if (!is.null(outcomes)) names(outcomes) <- paste0("y", seq_along(outcomes))
    roles <- rep(c("predictor", "outcome"), c(ncol(data), length(outcomes)))
    data <- if (is.null(outcomes)) data else cbind(data, outcomes)
    recipes::prep(steps(recipes::recipe(data, vars = names(data), roles = roles)), training = data, retain = FALSE)
  },
  transform = function(model, X) as.matrix(recipes::bake(model, .nirs4all_frame(X), recipes::all_predictors())))

#' A neural network of the package torch
#'
#' Full-batch Adam on the CPU, on spectra and targets that each fit centres and scales. The loss is the
#' squared error, or the cross-entropy for classes.
#' @param hidden The number of units of the hidden layer.
#' @param epochs The number of passes over the training rows.
#' @param learning_rate The learning rate of Adam.
#' @param module Another network: a function of the number of columns of `X` and of the number of outputs
#'   (targets or classes), that returns an untrained `nn_module`. It gives one number, or one score before
#'   softmax, for each output.
#' @return A [nirs4all_controller()]. `nirs4all_operator("nirs4all::nirs4all_torch", hidden = 16)` is the
#'   same network, whose parameters a search can change.
#' @export
nirs4all_torch <- function(hidden = 32, epochs = 100, learning_rate = 0.001, module = NULL) {
  if (is.null(module)) module <- function(columns, outputs)
    torch::nn_sequential(torch::nn_linear(columns, hidden), torch::nn_relu(), torch::nn_linear(hidden, outputs))
  tensor <- function(X) torch::torch_tensor(X, dtype = torch::torch_float())
  output <- function(model, X) {
    network <- torch::torch_load(model$network)
    network$eval()
    X <- sweep(sweep(X, 2L, model$center), 2L, model$scale, "/")
    torch::with_no_grad(as.matrix(torch::as_array(model$read(network(tensor(X))))))
  }
  nirs4all_controller(
    fit = function(X, y, weights = NULL, seed) {
      spread <- function(M) {
        found <- apply(M, 2L, stats::sd)
        replace(found, !is.finite(found) | found <= .Machine$double.eps, 1)
      }
      classes <- is.factor(y)
      Y <- if (!classes) as.matrix(y)
      model <- list(center = colMeans(X), scale = spread(X), y_center = if (!classes) colMeans(Y),
                    y_scale = if (!classes) spread(Y), classes = levels(y),
                    read = if (classes) function(scores) torch::nnf_softmax(scores, dim = 2L) else identity)
      input <- tensor(sweep(sweep(X, 2L, model$center), 2L, model$scale, "/"))
      target <- if (classes) torch::torch_tensor(as.integer(y), dtype = torch::torch_long()) else
        tensor(sweep(sweep(Y, 2L, model$y_center), 2L, model$y_scale, "/"))
      weights <- tensor(if (is.null(weights)) rep(1 / nrow(X), nrow(X)) else weights / sum(weights))
      torch::torch_manual_seed(seed)
      outputs <- if (classes) nlevels(y) else ncol(Y)
      network <- module(ncol(X), outputs)
      optimizer <- torch::optim_adam(network$parameters, lr = learning_rate)
      network$train()
      for (epoch in seq_len(epochs)) {
        optimizer$zero_grad()
        found <- network(input)
        if (!identical(as.integer(found$size()), c(nrow(X), as.integer(outputs))))
          stop("the module must give ", outputs, " numbers for each row")
        errors <- if (classes) torch::nnf_cross_entropy(found, target, reduction = "none") else
          torch::torch_mean((found - target)^2, dim = 2L)
        loss <- torch::torch_sum(errors * weights)
        if (!is.finite(loss$item())) stop("the loss is not finite at epoch ", epoch, ": use a smaller learning_rate")
        loss$backward()
        optimizer$step()
      }
      # A module has pointers, which no R file keeps: its bytes do.
      model$network <- torch::torch_serialize(network)
      model
    },
    predict = function(model, X) {
      found <- output(model, X)
      if (!is.null(model$classes)) return(model$classes[max.col(found, ties.method = "first")])
      sweep(sweep(found, 2L, model$y_scale, "*"), 2L, model$y_center, "+")
    },
    predict_proba = function(model, X) structure(output(model, X), dimnames = list(NULL, model$classes)),
    task = c("regression", "classification"), multi_output = TRUE)
}

# The libraries ---------------------------------------------------------------------------------

.nirs4all_frame <- function(X) {
  frame <- as.data.frame(X)
  names(frame) <- paste0("x", seq_len(ncol(X)))
  frame
}

.nirs4all_one_number <- function(value, name) {
  if (!is.numeric(value) || length(value) != 1L || !is.finite(value) || value <= 0)
    stop("`", name, "` must be one number above zero")
  value
}

.nirs4all_mixomics <- function(name, classifies) list(
  task = if (classifies) "classification" else "regression", defaults = list(ncomp = 2),
  reserved = c("X", "Y", "mode", "multilevel"),
  make = function(given) {
    named <- function(X, columns = paste0("x", seq_len(ncol(X)))) structure(X, dimnames = list(paste0("s", seq_len(nrow(X))), columns))
    if (!classifies) given$mode <- "regression"
    ncomp <- given$ncomp
    nirs4all_controller(
      fit = function(X, y) do.call(getExportedValue("mixOmics", name), c(list(named(X), y), given)),
      predict = function(model, X) {
        X <- named(X, colnames(model$X))
        if (classifies) return(stats::predict(model, X, dist = "max.dist")$class$max.dist[, ncomp])
        # Rows, targets and numbers of components.
        matrix(stats::predict(model, X)$predict[, , ncomp], nrow(X))
      },
      task = if (classifies) "classification" else "regression", multi_output = !classifies)
  })

.nirs4all_plsr <- function(name) list(
  task = "regression", defaults = list(ncomp = 2),
  forwards = c("pls::mvr", "pls::oscorespls.fit", "pls::cppls.fit"),
  # The validation arguments of mvrCv, which pls does not export.
  extra = c("segments", "segment.type", "length.seg", "jackknife", "trace"),
  reserved = c("formula", "data", "X", "Y", "stripped"),
  make = function(given) nirs4all_controller(
    fit = function(X, y) do.call(getExportedValue("pls", name), c(list(y ~ X, data = list(X = X, y = y)), given)),
    predict = function(model, X) matrix(stats::predict(model, newdata = list(X = X), ncomp = given$ncomp), nrow(X)),
    multi_output = TRUE))

.nirs4all_lm <- list(forwards = "stats::lm.fit", task = "regression", reserved = c("formula", "data", "weights"), make = function(given)
  nirs4all_controller(
    fit = function(X, y, weights = NULL) {
      data <- .nirs4all_frame(X)
      data$y <- y
      model <- do.call(stats::lm, c(list(y ~ ., data = data, weights = weights), given))
      if (anyNA(stats::coef(model))) stop("lm needs more rows than columns, and no column that others give: use a PLS")
      model
    },
    predict = function(model, X) stats::predict(model, .nirs4all_frame(X)), multi_output = TRUE))

.nirs4all_ranger <- list(
  reserved = c("formula", "data", "x", "y", "case.weights", "dependent.variable.name", "probability", "classification"),
  make = function(given) {
    values <- function(model, X) stats::predict(model, .nirs4all_frame(X))$predictions
    nirs4all_controller(
      fit = function(X, y, weights = NULL, seed) {
        # ranger reads the seed 0 as no seed, and then takes one from R's random numbers.
        if (is.null(given$seed) && seed > 0) given$seed <- seed
        do.call(ranger::ranger, c(list(x = .nirs4all_frame(X), y = y, case.weights = weights, probability = is.factor(y)), given))
      },
      predict = function(model, X) {
        found <- values(model, X)
        if (is.matrix(found)) colnames(found)[max.col(found, ties.method = "first")] else found
      },
      predict_proba = values, task = c("regression", "classification"))
  })

.nirs4all_glmnet <- list(
  forwards = "glmnet::relax.glmnet", defaults = list(alpha = 1), reserved = c("x", "y", "weights", "family", "fit"), make = function(given) {
    lambda <- .nirs4all_one_number(given$lambda, "lambda")
    # glmnet reaches a lambda with a path of larger ones.
    given$lambda <- lambda * exp(seq(log(1000), 0, length.out = 32L))
    values <- function(model, X) stats::predict(model, newx = X, s = lambda, type = "response")
    nirs4all_controller(
      fit = function(X, y, weights = NULL) {
        family <- if (is.factor(y)) c("multinomial", "binomial")[[1L + (nlevels(y) == 2L)]] else if (is.matrix(y)) "mgaussian" else "gaussian"
        model <- do.call(glmnet::glmnet, c(list(X, y, family = family, weights = weights), given))
        if (min(model$lambda) > lambda * (1 + 1e-9)) stop("glmnet stopped before lambda = ", lambda, ": use a larger one")
        model
      },
      predict = function(model, X) if (is.null(model$classnames)) matrix(values(model, X), nrow(X)) else
        stats::predict(model, newx = X, s = lambda, type = "class")[, 1L],
      predict_proba = function(model, X) {
        found <- values(model, X)
        found <- if (length(model$classnames) == 2L) cbind(1 - found[, 1L], found[, 1L]) else matrix(found, nrow(X))
        structure(found, dimnames = list(NULL, model$classnames))
      },
      task = c("regression", "classification"), multi_output = TRUE)
  })

# Several outputs are a matrix from version 3 of xgboost, and before it one vector, row after row. The version that
# predicts decides, which may not be the one that trained.
.nirs4all_xgboost_rows <- function(found, rows) if (is.matrix(found)) unname(found) else matrix(found, rows, byrow = TRUE)

.nirs4all_xgboost <- list(
  forwards = "xgboost::xgb.params", defaults = list(nrounds = 100), reserved = c("params", "data", "objective", "num_class", "evals", "watchlist"),
  make = function(given) {
    values <- function(model, X) {
      booster <- xgboost::xgb.load.raw(model$booster)
      .nirs4all_xgboost_rows(stats::predict(booster, xgboost::xgb.DMatrix(X)), nrow(X))
    }
    probabilities <- function(model, X) {
      found <- values(model, X)
      if (length(model$classes) == 2L) found <- cbind(1 - found[, 1L], found[, 1L])
      structure(found, dimnames = list(NULL, model$classes))
    }
    nirs4all_controller(
      fit = function(X, y, weights = NULL, seed) {
        classes <- levels(y)
        of_library <- names(given) %in% setdiff(names(formals(xgboost::xgb.train)), "...")
        params <- utils::modifyList(list(seed = seed), given[!of_library])
        params$objective <- if (is.null(classes)) "reg:squarederror" else if (length(classes) == 2L) "binary:logistic" else "multi:softprob"
        if (length(classes) > 2L) params$num_class <- length(classes)
        rows <- xgboost::xgb.DMatrix(X, label = if (is.null(classes)) y else as.integer(y) - 1L, weight = weights)
        booster <- do.call(xgboost::xgb.train, c(list(params = params, data = rows, verbose = 0L), given[of_library]))
        list(booster = xgboost::xgb.save.raw(booster), classes = classes)
      },
      predict = function(model, X) {
        if (is.null(model$classes)) return(values(model, X))
        model$classes[max.col(probabilities(model, X), ties.method = "first")]
      },
      predict_proba = probabilities, task = c("regression", "classification"), multi_output = TRUE)
  })

# A learner of mlr3, or a function that makes one.
.nirs4all_learner <- function(learner) {
  if (!requireNamespace("mlr3", quietly = TRUE)) stop("this recipe needs the package mlr3")
  classifies <- inherits(learner, "LearnerClassif")
  if (!classifies && !inherits(learner, "LearnerRegr")) stop("a learner of mlr3 must be for regression or classification")
  scores <- classifies && "prob" %in% learner$predict_types
  answer <- function(model, X) {
    if (isTRUE(model$marshaled)) model$unmarshal()
    model$predict_newdata(.nirs4all_frame(X))
  }
  nirs4all_controller(
    fit = function(X, y, weights = NULL) {
      model <- learner$clone(deep = TRUE)
      model$predict_type <- if (scores) "prob" else "response"
      data <- .nirs4all_frame(X)
      data$y <- y
      data$row_weight <- weights
      task <- if (classifies) mlr3::as_task_classif(data, target = "y") else mlr3::as_task_regr(data, target = "y")
      if (!is.null(weights)) {
        if (!"weights" %in% model$properties) stop("the learner ", model$id, " of mlr3 reads no weights")
        task$set_col_roles("row_weight", roles = if ("weights_learner" %in% names(task$col_roles)) "weights_learner" else "weight")
      }
      model$train(task)
      if ("marshal" %in% model$properties) model$marshal()
      model
    },
    predict = function(model, X) as.vector(answer(model, X)$response),
    predict_proba = if (scores) function(model, X) answer(model, X)$prob,
    task = if (classifies) "classification" else "regression")
}

.nirs4all_mlr3 <- list(open = TRUE, make = function(given) {
  if (is.null(given$.key)) stop("`mlr3::lrn` needs `.key`, the name of a learner, as \"regr.rpart\"")
  # These packages add their learners to the list of mlr3.
  for (package in c("mlr3learners", "mlr3extralearners")) requireNamespace(package, quietly = TRUE)
  learner <- do.call(mlr3::lrn, given)
  made <- .nirs4all_learner(learner)
  made$learner_params <- unique(c(names(formals(learner$initialize)), learner$param_set$ids(), names(learner)))
  made
})

.nirs4all_parsnip <- function(spec) {
  scores <- identical(spec$mode, "classification")
  nirs4all_controller(
    fit = function(X, y, weights = NULL) {
      if (!is.null(weights)) weights <- hardhat::importance_weights(weights)
      parsnip::fit_xy(spec, x = .nirs4all_frame(X), y = y, case_weights = weights)
    },
    predict = function(model, X) stats::predict(model, .nirs4all_frame(X), type = if (scores) "class" else "numeric")[[1L]],
    predict_proba = if (scores) function(model, X) {
      found <- as.matrix(stats::predict(model, .nirs4all_frame(X), type = "prob"))
      structure(found, dimnames = list(NULL, sub("^\\.pred_", "", colnames(found))))
    },
    task = if (scores) "classification" else "regression")
}

# A model function of parsnip. Its engine takes the parameters that the function does not have.
.nirs4all_parsnip_function <- function(name) list(open = TRUE, reserved = "mode", make = function(given, classifies) {
  build <- getExportedValue("parsnip", name)
  own <- names(given) %in% setdiff(names(formals(build)), "engine")
  spec <- do.call(build, c(list(mode = if (classifies) "classification" else "regression"), given[own]))
  engine <- if (is.null(given$engine)) spec$engine else given$engine
  made <- .nirs4all_parsnip(do.call(parsnip::set_engine, c(list(spec, engine), given[!own & names(given) != "engine"])))
  made$engine <- engine
  made
})

.nirs4all_libraries <- function() list(
  "stats::lm" = .nirs4all_lm, "pls::plsr" = .nirs4all_plsr("plsr"), "pls::pcr" = .nirs4all_plsr("pcr"),
  "mixOmics::pls" = .nirs4all_mixomics("pls", FALSE), "mixOmics::spls" = .nirs4all_mixomics("spls", FALSE),
  "mixOmics::plsda" = .nirs4all_mixomics("plsda", TRUE), "mixOmics::splsda" = .nirs4all_mixomics("splsda", TRUE),
  "ranger::ranger" = .nirs4all_ranger, "glmnet::glmnet" = .nirs4all_glmnet, "xgboost::xgb.train" = .nirs4all_xgboost,
  "mlr3::lrn" = .nirs4all_mlr3)

# R objects as steps ----------------------------------------------------------------------------

# Core asks for the roles of a name before it knows the parameters: each kind of object has its name. A model for both tasks is
# `saved_model`. Core then reads whole numbers as classes, and as quantities for a regressor.
.nirs4all_saved <- c(model = "nirs4all::saved_model", regressor = "nirs4all::saved_regressor", classifier = "nirs4all::saved_classifier",
                     transformation = "nirs4all::saved_transformation", filter = "nirs4all::saved_filter", splitter = "nirs4all::saved_splitter")

# The role of a model that is for one task, or "model".
.nirs4all_model_role <- function(model) {
  task <- if (inherits(model, "nirs4all_controller")) model$task else if (inherits(model, "model_spec")) model$mode else
    if (inherits(model, "LearnerRegr")) "regression" else if (inherits(model, "LearnerClassif")) "classification"
  if (length(task) != 1L) return("model")
  switch(task, regression = "regressor", classification = "classifier", "model")
}

.nirs4all_kind <- function(value) if (!inherits(value, "nirs4all_controller")) if (is.function(value)) "transformation" else "model" else
  if (!is.null(value$split)) "splitter" else if (!is.null(value$keep)) "filter" else if (!is.null(value$transform)) "transformation" else "model"

.nirs4all_is_object <- function(value) is.function(value) || inherits(value, c("nirs4all_controller", "model_spec", "Learner"))

.nirs4all_save_object <- function(value, kind = .nirs4all_kind(value)) {
  # The text of a function is not in the model file: only its code is.
  bare <- function(f) if (is.function(f) && !is.primitive(f)) utils::removeSource(f) else f
  if (kind == "model") kind <- .nirs4all_model_role(value)
  value <- if (inherits(value, "nirs4all_controller")) structure(lapply(value, bare), class = "nirs4all_controller") else bare(value)
  list(class = paste0("r:nirs4all::saved_", kind), params = list(object = gsub("\n", "", jsonlite::base64_enc(memCompress(serialize(value, NULL), "xz")), fixed = TRUE)))
}

.nirs4all_saved_metric <- "nirs4all::saved_metric"

# A metric in a recipe or in a question: the name of one of Core or of an R function, `package::name`, or a function of the user, alone
# or in the field `score` of an object.
.nirs4all_metric <- function(value) {
  if (is.character(value)) return(if (grepl("^[A-Za-z][A-Za-z0-9.]*::", value)) paste0("r:", value) else value)
  object <- !is.function(value) && (is.list(value) || is.environment(value)) && is.function(value[["score"]])
  if (!object && !is.function(value)) return(.nirs4all_write(value))
  saved <- .nirs4all_save_object(if (object) value[["score"]] else value, "metric")
  c(saved, name = if (object && !is.null(value[["name"]])) value[["name"]] else "metric")
}

.nirs4all_open_object <- function(text, renderer = FALSE) {
  value <- unserialize(memDecompress(jsonlite::base64_dec(text), "xz"))
  if (renderer || inherits(value, "nirs4all_controller")) return(value)
  if (inherits(value, "model_spec")) return(.nirs4all_parsnip(value))
  if (inherits(value, "Learner")) return(.nirs4all_learner(value))
  nirs4all_controller(transform = value)
}

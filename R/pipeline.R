#' Define a row-wise standard normal variate step
#' @param ddof Degrees-of-freedom correction, normally zero.
#' @param with_mean Center each spectrum before scaling.
#' @param with_std Scale each spectrum by its standard deviation.
#' @export
nirs4all_snv <- function(ddof = 0L, with_mean = TRUE, with_std = TRUE) {
  if (length(ddof) != 1L || !is.numeric(ddof) || is.na(ddof) ||
      !is.finite(ddof) || ddof < 0L || ddof > .Machine$integer.max ||
      ddof != floor(ddof))
    stop("ddof must be a non-negative integer", call. = FALSE)
  if (!is.logical(with_mean) || length(with_mean) != 1L || is.na(with_mean) ||
      !is.logical(with_std) || length(with_std) != 1L || is.na(with_std))
    stop("with_mean and with_std must be single logical values", call. = FALSE)
  structure(list(kind = "snv", ddof = as.integer(ddof),
                 with_mean = with_mean, with_std = with_std),
            class = "nirs4all_step")
}

#' Define a local standard normal variate step
#' @param window Odd sliding-window length.
#' @param pad_mode One of `"reflect"`, `"edge"`, or `"constant"`.
#' @param constant_value Padding value in constant mode.
#' @export
nirs4all_local_snv <- function(window = 11L, pad_mode = "reflect",
                               constant_value = 0) {
  if (!is.numeric(window) || length(window) != 1L || !is.finite(window) ||
      window < 3L || window > .Machine$integer.max ||
      window != floor(window) || window %% 2L != 1L)
    stop("window must be an odd integer >= 3", call. = FALSE)
  if (!is.character(pad_mode) || length(pad_mode) != 1L || is.na(pad_mode) ||
      !(pad_mode %in% c("reflect", "edge", "constant")))
    stop("unsupported local SNV pad_mode", call. = FALSE)
  constant_value <- .nirs4all_numbers(constant_value, "constant_value")
  if (!is.numeric(constant_value) || length(constant_value) != 1L ||
      !is.finite(constant_value))
    stop("constant_value must be finite", call. = FALSE)
  structure(list(kind = "local_snv", window = as.integer(window),
                 pad_mode = pad_mode, constant_value = constant_value),
            class = "nirs4all_step")
}

#' Define a robust standard normal variate step
#' @param with_center Center by the row median.
#' @param with_scale Scale by robust dispersion.
#' @param k Positive robust scale factor.
#' @export
nirs4all_robust_snv <- function(with_center = TRUE, with_scale = TRUE,
                                k = 1.4826) {
  if (!is.logical(with_center) || length(with_center) != 1L || is.na(with_center) ||
      !is.logical(with_scale) || length(with_scale) != 1L || is.na(with_scale))
    stop("with_center and with_scale must be single logical values", call. = FALSE)
  k <- .nirs4all_numbers(k, "k")
  if (!is.numeric(k) || length(k) != 1L || !is.finite(k) || k <= 0)
    stop("k must be positive and finite", call. = FALSE)
  structure(list(kind = "robust_snv", with_center = with_center,
                 with_scale = with_scale, k = k), class = "nirs4all_step")
}

#' Define an area normalization step
#' @param method One of `"sum"`, `"abs_sum"`, or `"trapz"`.
#' @export
nirs4all_area_normalization <- function(method = "sum") {
  if (!is.character(method) || length(method) != 1L || is.na(method) ||
      !(method %in% c("sum", "abs_sum", "trapz")))
    stop("unsupported area normalization method", call. = FALSE)
  structure(list(kind = "area_normalization", method = method),
            class = "nirs4all_step")
}

#' Define a polynomial detrend step
#' @param polyorder Non-negative baseline polynomial order.
#' @export
nirs4all_detrend <- function(polyorder = 1L) {
  if (!is.numeric(polyorder) || length(polyorder) != 1L ||
      !is.finite(polyorder) || polyorder < 0L ||
      polyorder > .Machine$integer.max || polyorder != floor(polyorder))
    stop("polyorder must be a non-negative integer", call. = FALSE)
  structure(list(kind = "detrend", polyorder = as.integer(polyorder)),
            class = "nirs4all_step")
}

#' Define a train-fitted Multiplicative Scatter Correction step
#'
#' The reference spectrum is learned from the training rows only and saved
#' with the fitted pipeline. Validation and prediction reuse that reference.
#' @export
nirs4all_msc <- function() {
  structure(list(kind = "msc"), class = "nirs4all_step")
}

#' Define a train-fitted Extended Multiplicative Scatter Correction step
#' @param degree Positive polynomial degree; requires at least `degree + 2` features.
#' @export
nirs4all_emsc <- function(degree = 2L) {
  if (length(degree) != 1L || !is.numeric(degree) || !is.finite(degree) ||
      degree < 1L || degree > .Machine$integer.max - 2L ||
      degree != floor(degree))
    stop("degree must be a positive integer", call. = FALSE)
  structure(list(kind = "emsc", degree = as.integer(degree)),
            class = "nirs4all_step")
}

#' Define a train-fitted SPA step
#'
#' Selects on training data with an explicit Methods profile. The published
#' authors profile can return a variable number of features. The auswahl
#' compatibility profile requires an explicit top_k.
#' @param ... Unused. Positional arguments from earlier releases are refused.
#' @param profile Either "authors" or "auswahl_0_9".
#' @param m_min,m_max,autoscaling,elimination Optional authors-profile parameters.
#' @param top_k,n_components,cv,scale Optional auswahl parameters, with top_k required.
#' @export
nirs4all_spa <- function(..., profile, m_min = NULL, m_max = NULL,
    autoscaling = NULL, elimination = NULL, top_k = NULL, n_components = NULL,
    cv = NULL, scale = NULL) {
  # Preserve the R profile argument and accept its serialized Methods form.
  choice <- list(...)
  if (!missing(profile) && !length(choice)) {
    if (identical(profile, "authors")) choice <- list(procedure = "qr_prefix_mlr")
    else if (identical(profile, "auswahl_0_9")) choice <- list(preset = profile)
  } else if (!missing(profile)) stop("Ambiguous SPA profile")
  if (!identical(choice, list(preset = "auswahl_0_9")) &&
      !identical(choice, list(procedure = "qr_prefix_mlr")))
    stop("SPA changed in Methods 1.7. Specify profile and named parameters, e.g. profile = 'auswahl_0_9', top_k = 5L, n_components = 2L",
         call. = FALSE)
  params <- Filter(Negate(is.null), c(choice, list(m_min = m_min, m_max = m_max,
    autoscaling = autoscaling, elimination = elimination, top_k = top_k,
    n_components = n_components, cv = cv, scale = scale)))
  .nirs4all_spa_profile(params)
  params <- .nirs4all_method_params(.nirs4all_method_manifest("selection.spa"), params)
  structure(list(kind = "spa", params = params), class = "nirs4all_step")
}

.nirs4all_spa_profile <- function(params) {
  profile <- params[["profile"]]
  if (identical(params$preset, "auswahl_0_9")) profile <- "auswahl_0_9"
  if (identical(params$procedure, "qr_prefix_mlr")) profile <- "authors"
  authors <- c("m_min", "m_max", "autoscaling", "elimination", "validation_fold")
  auswahl <- c("top_k", "n_components", "cv", "scale")
  if (is.null(profile) || (identical(profile, "authors") && any(auswahl %in% names(params))) ||
      (identical(profile, "auswahl_0_9") &&
       (any(authors %in% names(params)) || is.null(params$top_k) || params$top_k < 1L)))
    stop("SPA requires the explicit authors profile with authors parameters or the auswahl_0_9 profile with positive top_k",
         call. = FALSE)
}

#' Define a train-fitted native n4m variable selector
#'
#' The selector fits on training rows. Its selected indices are stored and
#' projected in input column order. The loaded Methods manifest defines the
#' parameters and the native estimator executes the selection.
#' @param method Exact Methods catalog ID for a selector, e.g. "selection.wvc".
#' @param n_components Optional component count for methods declaring that parameter.
#' @param params Named list of native method parameters.
#' @export
nirs4all_n4m_selector <- function(method, n_components = NULL, params = list()) {
  manifest <- .nirs4all_method_manifest(method)
  if (!"selector" %in% unlist(manifest$roles, use.names = FALSE))
    stop("method must declare the selector role", call. = FALSE)
  .nirs4all_role_map(params, "Selector parameters")
  if (!is.null(n_components)) {
    if ("n_components" %in% names(params))
      stop("Specify n_components only once", call. = FALSE)
    params$n_components <- n_components
  }
  params <- .nirs4all_method_params(manifest, .nirs4all_numbers(params, "params"))
  structure(list(kind = "n4m_selector", method = method, params = params),
            class = "nirs4all_step")
}

#' Define a Savitzky-Golay step
#' @param window_length Odd window length.
#' @param polyorder Polynomial order below the window length.
#' @param deriv Derivative order at most polyorder.
#' @param delta Wavelength spacing.
#' @param mode Boundary mode supported by `n4m`.
#' @param cval Fill value for constant boundary mode.
#' @export
nirs4all_savgol <- function(window_length, polyorder = 2L, deriv = 0L,
                            delta = 1, mode = "interp", cval = 0) {
  integer_scalar <- function(x) length(x) == 1L && is.numeric(x) &&
    is.finite(x) && x >= 0 && x <= .Machine$integer.max && x == floor(x)
  if (!integer_scalar(window_length) || window_length < 3L || window_length %% 2L != 1L)
    stop("window_length must be an odd integer >= 3", call. = FALSE)
  if (!integer_scalar(polyorder) || polyorder < 0L || polyorder >= window_length)
    stop("polyorder must be an integer below window_length", call. = FALSE)
  if (!integer_scalar(deriv) || deriv < 0L || deriv > polyorder)
    stop("deriv must be an integer between zero and polyorder", call. = FALSE)
  delta <- .nirs4all_numbers(delta, "delta")
  cval <- .nirs4all_numbers(cval, "cval")
  if (length(delta) != 1L || !is.numeric(delta) || !is.finite(delta) || delta <= 0)
    stop("delta must be positive and finite", call. = FALSE)
  if (length(mode) != 1L || is.na(mode) ||
      !(mode %in% c("mirror", "constant", "nearest", "wrap", "interp")))
    stop("unsupported Savitzky-Golay boundary mode", call. = FALSE)
  if (length(cval) != 1L || !is.numeric(cval) || !is.finite(cval))
    stop("cval must be finite", call. = FALSE)
  structure(list(kind = "savgol", window_length = as.integer(window_length),
                 polyorder = as.integer(polyorder), deriv = as.integer(deriv),
                 delta = delta, mode = mode, cval = cval), class = "nirs4all_step")
}

#' Concatenate parallel preprocessing branches
#'
#' Each branch starts from the same input matrix. Train-fitted states, such as
#' MSC references, are learned independently on the training rows of their
#' branch. Output columns are prefixed by the branch name.
#'
#' @param branches Named list of at least two non-empty lists of nirs4all steps.
#' @return A composable nirs4all preprocessing step.
#' @export
nirs4all_concat <- function(branches) {
  if (!is.list(branches) || length(branches) < 2L ||
      is.null(names(branches)) || anyNA(names(branches)) ||
      anyDuplicated(names(branches)) ||
      !all(grepl("^[A-Za-z][A-Za-z0-9_.-]*$", names(branches))) ||
      !all(vapply(branches, function(branch)
        is.list(branch) && length(branch) > 0L &&
          all(vapply(branch, inherits, logical(1), "nirs4all_step")), logical(1))))
    stop("branches must be named, non-empty preprocessing step lists", call. = FALSE)
  structure(list(kind = "concat", branches = branches), class = "nirs4all_step")
}

#' Define an R pipeline
#' @param steps List of preprocessing steps, applied in order.
#' @param augmentations Optional ordered list of seeded
#'   [nirs4all_native_augmentation()] specifications. Applied only to
#'   training X during fit, before preprocessing; never to Y or prediction X.
#' @param learner One controller from [nirs4all_pls()], [nirs4all_lm()],
#'   [nirs4all_ranger()] or [nirs4all_controller()].
#' @export
nirs4all_pipeline <- function(steps = list(), learner = nirs4all_pls(),
                             augmentations = list()) {
  # Older fitted portable bundles have no augmentation field. Treat their
  # missing/NULL recipe as the pre-existing empty training policy.
  if (is.null(augmentations)) augmentations <- list()
  if (!is.list(steps) || !all(vapply(steps, inherits, logical(1), "nirs4all_step")))
    stop("steps must be a list of nirs4all preprocessing steps", call. = FALSE)
  if (!inherits(learner, "nirs4all_controller"))
    stop("learner must be a nirs4all controller", call. = FALSE)
  if (!is.list(augmentations) || !all(vapply(augmentations, inherits,
                                           logical(1),
                                           "nirs4all_native_augmentation")))
    stop("augmentations must be native training-only augmentation specifications",
         call. = FALSE)
  structure(list(steps = steps, learner = learner,
                 augmentations = augmentations), class = "nirs4all_pipeline")
}

nirs4all_matrix <- function(X, n_features = NULL, allow_missing = FALSE,
                            allow_infinite = FALSE) {
  X <- .nirs4all_numbers(X, "X")
  if (!is.matrix(X) || !is.numeric(X) || length(dim(X)) != 2L ||
      nrow(X) < 1L || ncol(X) < 1L || (!allow_infinite && any(is.infinite(X))) ||
      (!allow_missing && anyNA(X))) {
    expected <- if (allow_infinite) {
      if (allow_missing) "non-empty numeric matrix" else
        "non-empty numeric matrix without missing values"
    } else if (allow_missing) "non-empty numeric matrix without infinities" else
      "non-empty finite numeric matrix"
    stop("X must be a ", expected, call. = FALSE)
  }
  if (!is.null(n_features) && ncol(X) != n_features)
    stop(sprintf("X has %d features; expected %d", ncol(X), n_features), call. = FALSE)
  storage.mode(X) <- "double"
  X
}

nirs4all_controller_matrix <- function(X, pipeline, n_features = NULL) {
  passthrough <- !length(pipeline$steps) && !length(pipeline$augmentations) &&
    !identical(pipeline$preprocessing_owner, "native_n4mp")
  nirs4all_matrix(X, n_features,
    allow_missing = passthrough && isTRUE(pipeline$learner$allow_missing),
    allow_infinite = passthrough && isTRUE(pipeline$learner$allow_infinite))
}

nirs4all_concat_matrices <- function(matrices) {
  if (!is.list(matrices) || length(matrices) < 2L ||
      is.null(names(matrices)) || anyDuplicated(names(matrices)))
    stop("concat requires named branch matrices", call. = FALSE)
  rows <- vapply(matrices, nrow, integer(1))
  if (length(unique(rows)) != 1L)
    stop("concat branch row counts differ", call. = FALSE)
  labelled <- lapply(names(matrices), function(name) {
    output <- nirs4all_matrix(matrices[[name]])
    columns <- colnames(output)
    if (is.null(columns)) columns <- sprintf("feature:%08d", seq_len(ncol(output)))
    colnames(output) <- paste(name, columns, sep = "::")
    output
  })
  do.call(cbind, labelled)
}

nirs4all_transform <- function(X, steps, step_states = NULL) {
  if (is.null(step_states)) step_states <- rep(list(NULL), length(steps))
  if (!is.list(step_states) || length(step_states) != length(steps))
    stop("fitted preprocessing state does not match pipeline steps", call. = FALSE)
  for (index in seq_along(steps)) {
    step <- steps[[index]]
    input_dimnames <- dimnames(X)
    input_dim <- dim(X)
    if (identical(step$kind, "snv") && step$ddof >= ncol(X))
      stop("SNV ddof must be smaller than the feature count", call. = FALSE)
    X <- switch(step$kind,
      snv = n4m::snv_transform(
        X, with_mean = if (is.null(step$with_mean)) TRUE else step$with_mean,
        with_std = if (is.null(step$with_std)) TRUE else step$with_std,
        ddof = step$ddof),
      local_snv = n4m::local_snv_transform(
        X, window = step$window, pad_mode = step$pad_mode,
        constant_value = step$constant_value),
      robust_snv = n4m::robust_snv_transform(
        X, with_center = step$with_center, with_scale = step$with_scale,
        k = step$k),
      area_normalization = n4m::area_normalization_transform(X, step$method),
      detrend = n4m::detrend_transform(X, step$polyorder),
      msc = {
        reference <- step_states[[index]]
        if (is.null(reference))
          stop("MSC requires a fitted training reference", call. = FALSE)
        n4m::msc_transform(X, reference)
      },
      emsc = {
        reference <- step_states[[index]]
        if (is.null(reference))
          stop("EMSC requires a fitted training reference", call. = FALSE)
        n4m::emsc_transform(X, reference, step$degree)
      },
      recipes_normalize = nirs4all_recipes_transform(X, step, step_states[[index]]),
      spa = ,
      n4m_selector = {
        selected <- step_states[[index]]
        if (!is.integer(selected) || !length(selected) || anyNA(selected) ||
            anyDuplicated(selected) || any(selected < 1L | selected > ncol(X)))
          stop("Selector requires valid fitted feature indices", call. = FALSE)
        X[, sort(selected), drop = FALSE]
      },
      concat = {
        branch_states <- step_states[[index]]
        if (!is.list(branch_states) ||
            !identical(names(branch_states), names(step$branches)))
          stop("concat requires fitted state for each branch", call. = FALSE)
        matrices <- lapply(names(step$branches), function(name)
          nirs4all_transform(X, step$branches[[name]], branch_states[[name]]))
        names(matrices) <- names(step$branches)
        nirs4all_concat_matrices(matrices)
      },
      savgol = n4m::savgol_transform(X, step$window_length,
        step$polyorder, step$deriv, step$delta, step$mode, step$cval),
      stop("unknown preprocessing step", call. = FALSE))
    if (!is.matrix(X) || !is.numeric(X) || anyNA(X) || any(!is.finite(X)))
      stop("preprocessing produced non-finite or invalid data", call. = FALSE)
    if (step$kind %in% c("snv", "local_snv", "robust_snv",
                         "area_normalization", "detrend", "msc", "emsc",
                         "savgol")) {
      if (!identical(dim(X), input_dim))
        stop("width-preserving preprocessing changed the feature shape",
             call. = FALSE)
      dimnames(X) <- input_dimnames
    }
  }
  X
}

nirs4all_fit_transform <- function(X, steps, y = NULL) {
  states <- rep(list(NULL), length(steps))
  for (index in seq_along(steps)) {
    if (identical(steps[[index]]$kind, "msc"))
      states[[index]] <- n4m::msc_fit(X)
    if (identical(steps[[index]]$kind, "emsc"))
      states[[index]] <- n4m::emsc_fit(X, steps[[index]]$degree)
    if (identical(steps[[index]]$kind, "recipes_normalize"))
      states[[index]] <- nirs4all_recipes_fit(X, steps[[index]])
    if (steps[[index]]$kind %in% c("spa", "n4m_selector")) {
      step <- steps[[index]]
      if (!is.numeric(y) || is.matrix(y) || length(y) != nrow(X) ||
          anyNA(y) || any(!is.finite(y)))
        stop("Selector requires a finite numeric training target", call. = FALSE)
      method <- if (identical(step$kind, "spa")) "selection.spa" else step$method
      if (is.null(step$params) || !is.null(step$n_components))
        stop("Refitting this historical selector requires an explicit Methods 1.7 recipe",
             call. = FALSE)
      recipe <- .nirs4all_role_recipe(list(list(method_id = method, params = step$params)))
      ids <- if (!is.null(rownames(X))) rownames(X) else paste0("row:", seq_len(nrow(X)))
      selected <- nirs4all_role_operation(list(recipe = recipe, sample_ids = as.list(ids),
        x = unname(X), y = matrix(y)), "select")
      states[[index]] <- as.integer(unlist(selected$selected_indices)) + 1L
    }
    if (identical(steps[[index]]$kind, "concat")) {
      branch_fits <- lapply(steps[[index]]$branches, function(branch)
        nirs4all_fit_transform(X, branch, y))
      states[[index]] <- lapply(branch_fits, `[[`, "states")
      X <- nirs4all_transform(X, list(steps[[index]]), list(states[[index]]))
      next
    }
    X <- nirs4all_transform(X, list(steps[[index]]), list(states[[index]]))
  }
  list(X = X, states = states)
}

nirs4all_embedded_snv_savgol <- function(pipeline) {
  steps <- pipeline$steps
  spec <- pipeline$learner$spec
  if (length(steps) != 2L || !identical(steps[[1L]]$kind, "snv") ||
      !identical(steps[[1L]]$ddof, 0L) ||
      !identical(steps[[1L]]$with_mean, TRUE) ||
      !identical(steps[[1L]]$with_std, TRUE) ||
      !identical(steps[[2L]]$kind, "savgol") ||
      !identical(steps[[2L]]$deriv, 0L) ||
      !isTRUE(steps[[2L]]$delta == 1) ||
      !identical(steps[[2L]]$mode, "interp") ||
      !isTRUE(steps[[2L]]$cval == 0) ||
      !is.list(spec) || !identical(spec$learner, "pls") ||
      !identical(spec$algo, "pls_simpls") ||
      !all(vapply(spec[c("center_x", "scale_x", "center_y", "scale_y")],
                  identical, logical(1), TRUE)))
    return(NULL)
  c(steps[[2L]]$window_length, steps[[2L]]$polyorder)
}

#' Fit a pipeline on R matrices
#' @param pipeline A [nirs4all_pipeline()] definition.
#' @param X Numeric samples-by-features matrix.
#' @param y Finite numeric target vector for regression, or factor/character
#'   class labels for classification. A controller with `multi_output = TRUE`
#'   also accepts a finite numeric samples-by-responses matrix.
#' @param preprocessing `"legacy"` preserves the existing preprocessing path;
#'   `"native_n4mp"` fits a bounded, linear native N4MP chain for portable
#'   regression. Unsupported step semantics are rejected.
#' @return Fitted pipeline. Use [nirs4all_predict()] or [nirs4all_save()].
#' @export
nirs4all_fit <- function(pipeline, X, y = NULL,
                         preprocessing = c("legacy", "native_n4mp")) {
  preprocessing <- match.arg(preprocessing)
  if (!inherits(pipeline, "nirs4all_pipeline"))
    stop("pipeline must be a nirs4all_pipeline", call. = FALSE)
  if (inherits(X, "nirs4all_dataset")) {
    if (!is.null(y)) stop("y must come from the nirs4all_dataset", call. = FALSE)
    y <- X$y
    X <- X$X
  }
  X <- if (identical(preprocessing, "legacy")) {
    nirs4all_controller_matrix(X, pipeline)
  } else nirs4all_matrix(X)
  y <- .nirs4all_numbers(y, "y")
  task <- pipeline$learner$task
  if (is.null(task)) task <- "regression"
  response_matrix <- is.matrix(y) && isTRUE(pipeline$learner$multi_output)
  if (identical(task, "classification")) {
    if (is.character(y)) y <- factor(y, levels = sort(unique(enc2utf8(y)), method = "radix"))
    if (!is.factor(y) || is.ordered(y) || is.matrix(y) ||
        length(y) != nrow(X) || anyNA(y) || nlevels(y) < 2L ||
        any(tabulate(as.integer(y), nbins = nlevels(y)) == 0L))
      stop("classification y must be a factor or character vector with at least two observed classes", call. = FALSE)
  } else if (response_matrix) {
    if (!is.numeric(y) || nrow(y) != nrow(X) || !ncol(y) || any(!is.finite(y)))
      stop("y must be a finite numeric response matrix with one row per sample", call. = FALSE)
    if (length(pipeline$augmentations) || !identical(preprocessing, "legacy"))
      stop("response matrices require a legacy local pipeline without augmentation", call. = FALSE)
  } else if (!identical(task, "regression") || !is.numeric(y) ||
             is.matrix(y) || length(y) != nrow(X) || anyNA(y) ||
             any(!is.finite(y))) {
    stop("y must be one finite numeric value per row of X", call. = FALSE)
  }
  target_ids <- if (response_matrix) rownames(y) else names(y)
  if (!is.null(rownames(X)) && !is.null(target_ids) &&
      !identical(rownames(X), target_ids))
    stop("X row names and y sample names differ", call. = FALSE)
  di_pls <- identical(pipeline$learner$spec$method, "di_pls")
  if (di_pls && length(pipeline$steps)) {
    if (!identical(preprocessing, "legacy"))
      stop("DI-PLS with preprocessing requires the qualified legacy step path",
           call. = FALSE)
    allowed <- c("snv", "local_snv", "robust_snv", "area_normalization",
                 "detrend", "msc", "emsc", "savgol")
    if (!all(vapply(pipeline$steps, function(step)
        inherits(step, "nirs4all_step") && step$kind %in% allowed,
        logical(1))))
      stop("DI-PLS target cohort cannot share selector or branch preprocessing state",
           call. = FALSE)
    target <- pipeline$learner$spec$params$X_target
    if (ncol(target) != ncol(X) ||
        (!is.null(colnames(target)) &&
         !identical(colnames(target), colnames(X))))
      stop("DI-PLS target cohort feature width, names or order differ from source X",
           call. = FALSE)
  }
  if (identical(preprocessing, "native_n4mp") &&
      (!identical(task, "regression") ||
       !(pipeline$learner$format %in% c("n4mm", "n4mm_affine"))))
    stop("native N4MP currently requires a portable regression learner", call. = FALSE)
  if (di_pls && length(pipeline$augmentations))
    stop("DI-PLS cannot augment source X without a qualified target-domain policy",
         call. = FALSE)
  if (length(pipeline$augmentations))
    X <- nirs4all_augment_training(X, pipeline$augmentations)
  embedded <- if (identical(task, "regression") &&
                  identical(preprocessing, "legacy"))
    nirs4all_embedded_snv_savgol(pipeline) else NULL
  if (identical(preprocessing, "native_n4mp")) {
    native_steps <- nirs4all_n4mp_steps(pipeline$steps)
    native_preprocessing <- n4m::n4m_preprocess_fit(X, native_steps)
    transformed <- nirs4all_n4mp_transform(native_preprocessing, X)
    state <- pipeline$learner$fit(transformed, as.numeric(y))
    states <- rep(list(NULL), length(pipeline$steps))
    owner <- "native_n4mp"
  } else if (!is.null(embedded)) {
    state <- n4m::n4m_fit(X, as.numeric(y), algo = "pls_simpls",
      n_components = pipeline$learner$spec$n_components,
      embedded_snv_savgol = embedded)
    states <- rep(list(NULL), length(pipeline$steps))
    owner <- "embedded_methods"
  } else {
    transformed <- nirs4all_fit_transform(X, pipeline$steps, y)
    fit_learner <- pipeline$learner
    if (di_pls && length(pipeline$steps)) {
      fit_params <- fit_learner$spec$params
      fit_params$X_target <- nirs4all_transform(target, pipeline$steps,
                                                transformed$states)
      fit_learner <- nirs4all_n4m_method("di_pls",
        fit_learner$spec$n_components, fit_params)
    }
    state <- fit_learner$fit(transformed$X,
      if (response_matrix || identical(task, "classification")) y else as.numeric(y))
    states <- transformed$states
    owner <- "external_r"
  }
  fitted <- structure(list(steps = pipeline$steps, learner = pipeline$learner,
                 augmentations = pipeline$augmentations,
                 state = state, step_states = states,
                 native_preprocessing = if (identical(owner, "native_n4mp"))
                   native_preprocessing else NULL,
                 preprocessing_owner = owner,
                 task = task,
                 classes = if (identical(task, "classification")) levels(y) else NULL,
                 n_features = ncol(X),
                 feature_names = colnames(X)), class = "nirs4all_fitted")
  if (response_matrix) {
    fitted$n_responses <- ncol(y)
    fitted$response_names <- colnames(y)
  }
  fitted
}

#' Retrain a fitted pipeline on fresh data
#'
#' Reuses only the recipe (preprocessing steps and learner configuration), not
#' any fitted preprocessing state or model weights. The ordered input feature
#' schema must match the original fit. This also accepts a pipeline imported
#' with [nirs4all_import_trained_pipeline()]. When n4m before 1.11 wrote that
#' pipeline, the values that its recipe does not name are the defaults of 1.10.0.
#' @param object A fitted [nirs4all_fit()] result.
#' @param X Numeric samples-by-features matrix or a [nirs4all_from_formats()]
#'   dataset.
#' @param y Target vector or a matrix for a multi-output controller, or `NULL`
#'   when `X` is a nirs4all dataset.
#' @return A newly fitted pipeline with independent state.
#' @export
nirs4all_retrain <- function(object, X, y = NULL) {
  if (!inherits(object, "nirs4all_fitted"))
    stop("object must be a fitted nirs4all pipeline", call. = FALSE)
  input <- if (inherits(X, "nirs4all_dataset")) X$X else X
  role_pipeline <- identical(object$preprocessing_owner, "n4m_roles")
  input <- if (role_pipeline) {
    nirs4all_matrix(input, object$n_features, allow_missing = TRUE)
  } else nirs4all_controller_matrix(input, object, object$n_features)
  if (!is.null(object$feature_names) &&
      !identical(colnames(input), object$feature_names))
    stop("X feature names or order differ from training", call. = FALSE)
  if (role_pipeline)
    return(nirs4all_fit_role_recipe(object$recipe, input,
      if (is.null(y) && inherits(X, "nirs4all_dataset")) X$y else y))
  nirs4all_fit(nirs4all_pipeline(object$steps, object$learner,
                                augmentations = object$augmentations), X, y,
    preprocessing = if (identical(object$preprocessing_owner, "native_n4mp"))
      "native_n4mp" else "legacy")
}

#' Predict from a fitted pipeline
#' @param object Fitted pipeline.
#' @param X Numeric samples-by-features matrix.
#' @export
nirs4all_predict <- function(object, X) {
  if (!inherits(object, "nirs4all_fitted"))
    stop("object must be a fitted nirs4all pipeline", call. = FALSE)
  if (inherits(X, "nirs4all_dataset")) X <- X$X
  # n4m checks the width and column names of a role pipeline.
  if (identical(object$preprocessing_owner, "n4m_roles"))
    return(nirs4all_role_predict(object, nirs4all_matrix(X, allow_missing = TRUE)))
  X <- nirs4all_controller_matrix(X, object, object$n_features)
  input <- nirs4all_learner_input(object, X)
  # Saved glmnet states rely on the provider's S3 prediction method.
  if (is.list(object$learner$spec) &&
      identical(object$learner$spec$learner, "glmnet") &&
      !requireNamespace("glmnet", quietly = TRUE))
    stop("Install the optional 'glmnet' package first", call. = FALSE)
  out <- object$learner$predict(object$state, input)
  if (identical(object$task, "classification")) {
    if (!is.factor(out) || length(out) != nrow(X) || anyNA(out) ||
        !identical(levels(out), object$classes))
      stop("controller returned invalid class predictions", call. = FALSE)
    return(out)
  }
  if (!is.null(object$n_responses)) {
    if (!is.matrix(out) || !is.numeric(out) || nrow(out) != nrow(X) ||
        ncol(out) != object$n_responses || any(!is.finite(out)))
      stop("controller returned an invalid response matrix", call. = FALSE)
    if (!is.null(object$response_names)) {
      if (!is.null(colnames(out)) && !identical(colnames(out), object$response_names))
        stop("controller prediction columns differ from the fitted responses", call. = FALSE)
      colnames(out) <- object$response_names
    }
    return(out)
  }
  if (!is.numeric(out) || length(out) != nrow(X) || anyNA(out) || any(!is.finite(out)))
    stop("controller returned invalid predictions", call. = FALSE)
  as.numeric(out)
}

# The matrix the learner of a fitted (non-role) pipeline receives for `X`, a
# matrix already checked against the fitted width. Embedded preprocessing runs
# inside the native model, which therefore receives `X` itself.
nirs4all_learner_input <- function(object, X) {
  if (!is.null(object$feature_names) && !identical(colnames(X), object$feature_names))
    stop("X feature names or order differ from training", call. = FALSE)
  if (identical(object$preprocessing_owner, "embedded_methods")) X else
    if (identical(object$preprocessing_owner, "native_n4mp"))
      nirs4all_n4mp_transform(object$native_preprocessing, X) else
        nirs4all_transform(X, object$steps, object$step_states)
}

#' Apply the fitted preprocessing of a pipeline
#'
#' Returns the samples-by-features matrix that the learner of a fitted pipeline
#' receives when [nirs4all_predict()] is called on `X`: the fitted preprocessing
#' and feature selection, without the learner. The owner of the fitted state
#' computes it. An n4m role pipeline ([nirs4all_fit_role_recipe()] or an
#' imported v8 envelope) runs n4m's role-pipeline transform: its transformers
#' and selectors (sample filters act on training rows only). A pipeline from
#' [nirs4all_fit()] or a trained-pipeline import replays its fitted step states
#' (legacy steps or the native N4MP chain). Training-only augmentations are
#' never applied.
#'
#' A pipeline whose preprocessing runs inside its native model (the embedded
#' SNV, Savitzky-Golay and SIMPLS profile) exposes no preprocessing output and
#' is refused, as is any object that is not a fitted local pipeline.
#' @param object A fitted pipeline.
#' @param X Numeric samples-by-features matrix or a [nirs4all_from_formats()]
#'   dataset, with the training width and, when training had column names, the
#'   same names in the same order.
#' @param sample_ids,row_inputs For an n4m role pipeline: the sample IDs of
#'   the rows of `X` (default: its row names) and their named per-sample
#'   inputs, as in [nirs4all_fit_role_recipe()] (`external_parameter`, the
#'   measured d of EPO for each new row; without it EPO applies its
#'   calibration-only transform). Other pipelines refuse `row_inputs`.
#' @return A numeric matrix with one row per row of `X`, in the same order and
#'   with the same row names. Width-preserving legacy and N4MP steps keep the
#'   input column names; legacy selectors keep the names of the selected
#'   columns, and concatenated branches prefix them with the branch name. The
#'   columns of an n4m role-pipeline output are positional (no names).
#' @export
nirs4all_preprocess <- function(object, X, sample_ids = NULL, row_inputs = list()) {
  if (!inherits(object, "nirs4all_fitted"))
    stop("object must be a fitted nirs4all pipeline", call. = FALSE)
  if (inherits(X, "nirs4all_dataset")) X <- X$X
  if (identical(object$preprocessing_owner, "n4m_roles")) {
    aligned <- nirs4all_role_row_inputs(row_inputs,
      if (length(row_inputs)) nirs4all_role_sample_ids(sample_ids, X))
    # n4m checks the width and column names of a role pipeline.
    X <- nirs4all_matrix(X, allow_missing = TRUE)
    out <- if (length(aligned)) {
      n4m::n4m_estimator_transform(object$role_pipeline, X,
                                   external_parameter = aligned$external_parameter)
    } else {
      n4m::n4m_estimator_transform(object$role_pipeline, X)
    }
    rownames(out) <- rownames(X)
    return(out)
  }
  if (!is.list(row_inputs) || length(row_inputs))
    stop("row_inputs reach n4m role pipelines only", call. = FALSE)
  if (identical(object$preprocessing_owner, "embedded_methods"))
    stop(paste("the preprocessing of this pipeline runs inside its native model,",
               "which exposes no preprocessing output"), call. = FALSE)
  nirs4all_learner_input(object, nirs4all_controller_matrix(X, object, object$n_features))
}

#' Predict class probabilities from a fitted classifier
#' @param object Fitted classification pipeline.
#' @param X Numeric samples-by-features matrix.
#' @return A samples-by-classes matrix with columns in training class order,
#'   named by the class labels (the label table of an n4m role pipeline).
#' @export
nirs4all_predict_proba <- function(object, X) {
  roles <- inherits(object, "nirs4all_fitted") &&
    identical(object$preprocessing_owner, "n4m_roles")
  if (!inherits(object, "nirs4all_fitted") ||
      !identical(object$task, "classification") ||
      !(roles || is.function(object$learner$predict_proba)))
    stop("object must be a fitted classifier with probabilities", call. = FALSE)
  if (inherits(X, "nirs4all_dataset")) X <- X$X
  if (roles) {
    # n4m checks the width and column names of a role pipeline.
    X <- nirs4all_matrix(X)
    out <- stats::predict(object$role_pipeline, X, type = "prob")
  } else {
    X <- nirs4all_controller_matrix(X, object, object$n_features)
    if (!is.null(object$feature_names) && !identical(colnames(X), object$feature_names))
      stop("X feature names or order differ from training", call. = FALSE)
    transformed <- nirs4all_transform(X, object$steps, object$step_states)
    out <- object$learner$predict_proba(object$state, transformed)
  }
  if (!is.matrix(out) || !is.numeric(out) ||
      !identical(dim(out), c(nrow(X), length(object$classes))) ||
      !identical(colnames(out), object$classes) || anyNA(out) ||
      any(!is.finite(out)) || any(out < 0) || any(out > 1) ||
      any(abs(rowSums(out) - 1) > 1e-6))
    stop("controller returned invalid class probabilities", call. = FALSE)
  out
}

#' @export
predict.nirs4all_fitted <- function(object, newdata, ...) {
  if (length(list(...))) stop("unused prediction arguments", call. = FALSE)
  nirs4all_predict(object, newdata)
}

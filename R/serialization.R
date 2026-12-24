#' Save a fitted pipeline
#' @param object Fitted pipeline.
#' @param file RDS path. n4m model state is stored as portable N4MM bytes.
#' @export
nirs4all_save <- function(object, file) {
  if (!inherits(object, "nirs4all_fitted"))
    stop("object must be a fitted nirs4all pipeline", call. = FALSE)
  if (!is.character(file) || length(file) != 1L || is.na(file) || !nzchar(file))
    stop("file must be a non-empty path", call. = FALSE)
  saved <- object
  if (identical(saved$preprocessing_owner, "native_n4mp")) {
    expected <- nirs4all_n4mp_steps(saved$steps)
    if (!nirs4all_n4mp_equal_plan(
        n4m::n4m_preprocess_plan(saved$native_preprocessing), expected))
      stop("native preprocessing plan differs from recipe", call. = FALSE)
    saved$native_preprocessing <-
      n4m::n4m_preprocess_export(saved$native_preprocessing)
  }
  if (identical(saved$learner$format, "n4mm"))
    saved$state <- n4m::n4m_model_export(object$state)
  if (identical(saved$learner$format, "n4mm_affine"))
    saved$state <- nirs4all_affine_export(object$state)
  if (identical(saved$learner$format, "n4mm_sparse_pls_da")) {
    if (!is.list(saved$state) ||
        typeof(saved$state$native_model) != "externalptr")
      stop("sparse PLS-DA model lacks native state", call. = FALSE)
    saved$state$native_model <- n4m::n4m_model_export(saved$state$native_model)
  }
  if (identical(saved$learner$format, "torch-r")) {
    if (!requireNamespace("torch", quietly = TRUE))
      stop("torch is required to save this model", call. = FALSE)
    saved$state$module <- torch::torch_serialize(object$state$module)
  }
  saveRDS(list(schema = 1L, fitted = saved), file)
  invisible(file)
}

#' Load a fitted pipeline
#' @param file RDS path previously written by [nirs4all_save()].
#' @export
nirs4all_load <- function(file) {
  saved <- readRDS(file)
  if (!is.list(saved) || !identical(saved$schema, 1L) ||
      !inherits(saved$fitted, "nirs4all_fitted"))
    stop("unsupported nirs4all model bundle", call. = FALSE)
  fitted <- saved$fitted
  if (identical(fitted$preprocessing_owner, "native_n4mp")) {
    if (!is.raw(fitted$native_preprocessing) ||
        !(fitted$learner$format %in% c("n4mm", "n4mm_affine")))
      stop("native preprocessing bundle lacks N4MP bytes", call. = FALSE)
    fitted$native_preprocessing <-
      n4m::n4m_preprocess_import(fitted$native_preprocessing)
    if (!identical(fitted$native_preprocessing$n_features, fitted$n_features) ||
        !nirs4all_n4mp_equal_plan(
          n4m::n4m_preprocess_plan(fitted$native_preprocessing),
          nirs4all_n4mp_steps(fitted$steps)))
      stop("N4MP width or ordered plan differs from saved recipe", call. = FALSE)
  }
  if (identical(fitted$learner$format, "n4mm")) {
    if (!is.raw(fitted$state)) stop("n4m model bundle lacks N4MM bytes", call. = FALSE)
    fitted$state <- n4m::n4m_model_import(fitted$state)
  }
  if (identical(fitted$learner$format, "n4mm_affine")) {
    if (!is.raw(fitted$state)) stop("affine model bundle lacks N4MM bytes", call. = FALSE)
    # RDS also supports R-only preprocessing. Its transformed width need not
    # be expressible by the cross-language state validator; the native model
    # checks that width at prediction time.
    nirs4all_affine_validate(fitted$state,
      if (!length(fitted$steps)) fitted$n_features else NULL)
    fitted$state <- list(native_model = n4m::n4m_model_import(fitted$state))
  }
  if (identical(fitted$learner$format, "n4mm_sparse_pls_da")) {
    state <- fitted$state
    if (!is.list(state) || !is.raw(state$native_model) ||
        !is.character(state$classes) || length(state$classes) < 2L ||
        anyNA(state$classes) || anyDuplicated(state$classes) ||
        !identical(state$classes, fitted$classes))
      stop("sparse PLS-DA bundle lacks coherent native state", call. = FALSE)
    descriptor <- n4m::n4m_model_descriptor(state$native_model)
    if (!identical(descriptor$algorithm, 11L) ||
        !identical(descriptor$n_features, as.integer(fitted$n_features)) ||
        !identical(descriptor$n_targets, as.integer(length(state$classes))))
      stop("sparse PLS-DA native state has incompatible dimensions", call. = FALSE)
    state$native_model <- n4m::n4m_model_import(state$native_model)
    fitted$state <- state
  }
  if (identical(fitted$learner$format, "torch-r")) {
    if (!is.list(fitted$state) || !is.raw(fitted$state$module))
      stop("torch bundle lacks serialized module bytes", call. = FALSE)
    if (!requireNamespace("torch", quietly = TRUE))
      stop("torch is required to load this model", call. = FALSE)
    connection <- rawConnection(fitted$state$module, "rb")
    on.exit(close(connection), add = TRUE)
    fitted$state$module <- torch::torch_load(connection, device = "cpu")
  }
  # The file does not name the defaults of its writer, and a retrain must use them.
  if (isTRUE(fitted$learner$format %in% c("n4mm", "n4mm_affine", "n4mm_sparse_pls_da"))) {
    bytes <- saved$fitted$state
    recipe <- nirs4all_portable_writer_defaults(
      list(steps = fitted$steps, learner = fitted$learner),
      if (is.raw(bytes)) bytes else bytes$native_model)
    fitted$steps <- recipe$steps
    fitted$learner <- recipe$learner
  }
  if (identical(fitted$preprocessing_owner, "n4m_roles"))
    fitted$recipe$pipeline <- nirs4all_role_former_values(
      fitted$recipe$pipeline, n4m::n4m_role_pipeline_steps(fitted$role_pipeline),
      lapply(n4m::n4m_role_pipeline_export(fitted$role_pipeline, allow_training_rows = TRUE),
             `[[`, "n4me"))
  fitted
}

#' Export a fitted native pipeline as portable N4MM bytes
#'
#' Accepts plain SIMPLS (N4MM format 1/3), an affine n4m MethodResult
#' (format 1), or the native SNV → Savitzky-Golay → SIMPLS profile
#' (format 2/3). Export the unfitted recipe separately with
#' [nirs4all_export_pipeline()] when transferring it to another language.
#' These bytes are model state, not a full DAG-ML Archive V2/V3.
#' @param object A fitted [nirs4all_fit()] result.
#' @return Raw N4MM format-1, format-2 or format-3 bytes.
#' @export
nirs4all_export_native_model <- function(object) {
  if (!inherits(object, "nirs4all_fitted") ||
      !isTRUE(object$learner$format %in% c("n4mm", "n4mm_affine")))
    stop("only a native n4m pipeline can be exported", call. = FALSE)
  recipe <- structure(list(steps = object$steps, learner = object$learner),
                      class = "nirs4all_pipeline")
  profile <- nirs4all_native_model_profile(recipe)
  if (is.null(profile) ||
      !identical(object$preprocessing_owner, profile$owner))
    stop("fitted native recipe is unsupported", call. = FALSE)
  if (identical(profile$family, "affine")) {
    bytes <- nirs4all_affine_export(object$state)
    nirs4all_affine_validate(bytes, object$n_features)
    return(bytes)
  }
  bytes <- n4m::n4m_model_export(object$state)
  info <- n4m::n4m_model_pipeline_info(bytes)
  descriptor <- n4m::n4m_model_descriptor(bytes)
  if (!nirs4all_pls_wire_version_matches(descriptor$format_version,
        identical(profile$owner, "embedded_methods")) ||
      !identical(descriptor$algorithm, 0L) ||
      !identical(descriptor$solver, 1L) ||
      !identical(descriptor$deflation, 0L) ||
      !identical(descriptor$n_features, as.integer(object$n_features)) ||
      !identical(descriptor$n_components,
                 as.integer(object$learner$spec$n_components)) ||
      !identical(descriptor$n_targets, 1L) ||
      bitwAnd(as.integer(descriptor$capabilities), profile$capabilities) !=
        profile$capabilities ||
      !nirs4all_native_model_pipeline_matches(info, profile,
                                               descriptor$n_features))
    stop("native N4MM state does not match its R recipe", call. = FALSE)
  bytes
}

#' Import native N4MM pipeline state against an explicit R recipe
#'
#' The n4m decoder validates the bytes and any embedded preprocessing profile.
#' This function refuses a mismatched R recipe or feature width. The caller
#' supplies the recipe and, if relevant, the original ordered feature names.
#' For plain PLS, scaling flags are caller assertions because the
#' validated native descriptor does not expose those training flags. For an
#' affine N4MM, the MethodResult fitting method and parameters are likewise
#' caller assertions: the wire format identifies only the fitted predictor.
#' @param bytes Raw N4MM format-1, format-2 or format-3 bytes.
#' @param pipeline Matching unfitted [nirs4all_pipeline()] definition or its
#'   portable JSON/YAML recipe.
#' @param feature_names Optional ordered feature names from training.
#' @return A fitted pipeline that predicts directly on raw spectra.
#' @export
nirs4all_import_native_model <- function(bytes, pipeline, feature_names = NULL) {
  if (!is.raw(bytes) || !length(bytes))
    stop("bytes must be non-empty raw N4MM state", call. = FALSE)
  if (!inherits(pipeline, "nirs4all_pipeline"))
    pipeline <- nirs4all_pipeline_from_portable(pipeline)
  profile <- nirs4all_native_model_profile(pipeline)
  if (is.null(profile)) stop("R recipe is not a supported native profile", call. = FALSE)
  if (identical(profile$family, "affine")) {
    descriptor <- nirs4all_affine_validate(bytes)
    width <- descriptor$n_features
    if (!is.null(feature_names) &&
        (!is.character(feature_names) || length(feature_names) != width ||
         anyNA(feature_names) || any(!nzchar(feature_names)) ||
         anyDuplicated(feature_names)))
      stop("feature_names must match the native feature width", call. = FALSE)
    state <- n4m::n4m_model_import(bytes)
    if (!identical(attr(state, "n_features"), width) ||
        !identical(attr(state, "n_targets"), 1L))
      stop("imported affine N4MM dimensions do not match the recipe", call. = FALSE)
    return(structure(list(steps = pipeline$steps, learner = pipeline$learner,
      state = list(native_model = state), step_states = list(),
      preprocessing_owner = profile$owner, task = "regression", classes = NULL,
      n_features = width, feature_names = feature_names),
      class = "nirs4all_fitted"))
  }
  info <- n4m::n4m_model_pipeline_info(bytes)
  descriptor <- n4m::n4m_model_descriptor(bytes)
  width <- descriptor$n_features
  if (!nirs4all_pls_wire_version_matches(descriptor$format_version,
        identical(profile$owner, "embedded_methods")) ||
      !identical(descriptor$algorithm, 0L) ||
      !identical(descriptor$solver, 1L) ||
      !identical(descriptor$deflation, 0L) ||
      width < 1L ||
      !identical(descriptor$n_targets, 1L) ||
      !identical(descriptor$n_components,
                 as.integer(pipeline$learner$spec$n_components)) ||
      bitwAnd(as.integer(descriptor$capabilities), profile$capabilities) !=
        profile$capabilities ||
      !nirs4all_native_model_pipeline_matches(info, profile, width))
    stop("N4MM state does not match the native R recipe", call. = FALSE)
  if (!is.null(feature_names) &&
      (!is.character(feature_names) || length(feature_names) != width ||
       anyNA(feature_names) || any(!nzchar(feature_names)) ||
       anyDuplicated(feature_names)))
    stop("feature_names must match the native feature width", call. = FALSE)
  state <- n4m::n4m_model_import(bytes)
  if (!identical(attr(state, "n_features"), width) ||
      !identical(attr(state, "n_targets"), 1L))
    stop("imported N4MM model dimensions do not match the recipe", call. = FALSE)
  structure(list(steps = pipeline$steps, learner = pipeline$learner,
                 state = state, step_states = rep(list(NULL), length(pipeline$steps)),
                 preprocessing_owner = profile$owner,
                 task = "regression", classes = NULL,
                 n_features = width,
                 feature_names = feature_names), class = "nirs4all_fitted")
}

# Methods >= 1.3.7 emits format 3 for PLS with component-resolution state.
# Native inspection validates that extension; ownership still follows the exact
# embedded pipeline checks below. Legacy versions remain readable.
nirs4all_pls_wire_version_matches <- function(version, embedded) {
  is.integer(version) && length(version) == 1L && !is.na(version) &&
    version %in% if (embedded) c(2L, 3L) else c(1L, 3L)
}

nirs4all_native_model_profile <- function(pipeline) {
  if (length(pipeline$augmentations)) return(NULL)
  spec <- pipeline$learner$spec
  if (is.list(spec) && identical(spec$learner, "n4m_method") &&
      identical(pipeline$learner$format, "n4mm_affine") &&
      !length(pipeline$steps))
    return(list(family = "affine", format_version = 1L,
                owner = "external_r", capabilities = 5L))
  defaults <- is.list(spec) && identical(spec$learner, "pls") &&
    identical(spec$algo, "pls_simpls") &&
    all(vapply(spec[c("center_x", "scale_x", "center_y", "scale_y")],
               identical, logical(1), TRUE))
  if (!defaults) return(NULL)
  if (!length(pipeline$steps))
    return(list(format_version = 1L, owner = "external_r",
                capabilities = 1L, embedded = NULL))
  embedded <- nirs4all_embedded_snv_savgol(pipeline)
  if (is.null(embedded)) return(NULL)
  list(format_version = 2L, owner = "embedded_methods",
       capabilities = 9L, embedded = embedded)
}

nirs4all_affine_export <- function(state) {
  if (!is.null(state$native_model))
    return(n4m::n4m_model_export(state$native_model))
  coefficients <- state$coefficients
  intercept <- as.numeric(state$y_mean -
                            drop(state$x_mean %*% coefficients))
  model <- n4m::n4m_model_import_linear_predictor(
    coefficients, intercept, state$source_training_samples)
  n4m::n4m_model_export(model)
}

nirs4all_affine_validate <- function(bytes, width = NULL) {
  descriptor <- n4m::n4m_model_descriptor(bytes)
  info <- n4m::n4m_model_pipeline_info(bytes)
  if (!identical(descriptor$format_version, 1L) ||
      !identical(descriptor$algorithm, 11L) ||
      !identical(descriptor$solver, 0L) ||
      !identical(descriptor$deflation, 0L) ||
      !identical(descriptor$n_components, 0L) ||
      !identical(descriptor$n_targets, 1L) ||
      descriptor$n_features < 1L ||
      (!is.null(width) && !identical(descriptor$n_features, as.integer(width))) ||
      bitwAnd(as.integer(descriptor$capabilities), 5L) != 5L ||
      isTRUE(info$present))
    stop("N4MM state is not a matching single-target affine predictor", call. = FALSE)
  descriptor
}

nirs4all_native_model_pipeline_matches <- function(info, profile, width) {
  if (identical(profile$format_version, 1L)) return(!isTRUE(info$present))
  isTRUE(info$present) && identical(info$semantic_profile, 1L) &&
    identical(info$window_length, as.integer(profile$embedded[[1L]])) &&
    identical(info$polyorder, as.integer(profile$embedded[[2L]])) &&
    identical(info$raw_n_features, width) &&
    identical(info$model_n_features, width)
}

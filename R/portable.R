# Compatibility reader for the historical Python PipelineConfigs JSON/YAML
# subset. Numerical operations still go through n4m via the product pipeline.
.nirs4all_portable_classes <- list(
  kennard_stone = c("nirs4all.operators.splitters.KennardStoneSplitter",
                    "nirs4all.operators.splitters.splitters.KennardStoneSplitter",
                    "n4m.KennardStone", "splitters.kennard_stone",
                    "n4m:splitters.kennard_stone"),
  spxy = c("n4m.SPXY", "splitters.spxy", "n4m:splitters.spxy"),
  snv = c("nirs4all.operators.transforms.SNV",
          "nirs4all.operators.transforms.StandardNormalVariate",
          "nirs4all.operators.transforms.scalers.StandardNormalVariate",
          "n4m.SNV", "preprocessing.snv"),
  savgol = c("nirs4all.operators.transforms.SavitzkyGolay",
             "nirs4all.operators.transforms.nirs.SavitzkyGolay",
             "n4m.SavitzkyGolay", "preprocessing.savgol"),
  local_snv = c("n4m.LSNV", "preprocessing.local_snv"),
  robust_snv = c("n4m.RNV", "preprocessing.robust_snv"),
  area_normalization = c("n4m.AreaNormalization",
                         "preprocessing.area_normalization"),
  detrend = c("n4m.Detrend", "preprocessing.detrend"),
  msc = c("n4m.MSC", "preprocessing.msc"),
  emsc = c("n4m.EMSC", "preprocessing.emsc"),
  spa = "n4m.SPA",
  selector = "n4m.Selector",
  pls = c("sklearn.cross_decomposition.PLSRegression",
          "sklearn.cross_decomposition._pls.PLSRegression",
          "n4m.PLS", "n4m.PLSRegression", "models.pls.pls_regression",
          "models.pls.pls_fit_simple"),
  sparse_pls_da = c("n4m.SparsePLSDA", "pls4all.sklearn.SparsePLSDAClassifier")
)

# Recipe names of the affine regressors that `nirs4all_n4m_method()` fits in R.
# Core decides which models a portable run accepts.
.nirs4all_portable_affine <- c(
  ridge = "n4m.Ridge", ridge_pls = "n4m.RidgePLS", robust_pls = "n4m.RobustPLS",
  cppls = "n4m.CPPLS", sparse_simpls = "n4m.SparseSIMPLS", ecr = "n4m.ECR",
  continuum_regression = "n4m.ContinuumRegression", mir_pls = "n4m.MIRPLS",
  fused_sparse_pls = "n4m.FusedSparsePLS", bagging_pls = "n4m.BaggingPLS",
  boosting_pls = "n4m.BoostingPLS", random_subspace_pls = "n4m.RandomSubspacePLS",
  n_pls = "n4m.NPLS", mb_pls = "n4m.MBPLS", group_sparse_pls = "n4m.GroupSparsePLS")

nirs4all_portable_named <- function(value) {
  is.list(value) && !is.null(names(value)) && any(nzchar(names(value)))
}

nirs4all_portable_or <- function(value, fallback) {
  if (is.null(value)) fallback else value
}

nirs4all_portable_allowed_params <- function(params, allowed, label) {
  if (!is.list(params) || (length(params) &&
      (is.null(names(params)) || anyNA(names(params)) ||
       any(!nzchar(names(params))) || anyDuplicated(names(params)) ||
       !all(names(params) %in% allowed))))
    stop(sprintf("unsupported or duplicate %s parameter", label), call. = FALSE)
  params
}

# Core also reads `scale`, for both scaling flags, and `solver`, the name of
# `algo` without its prefix. It refuses two values for one setting.
nirs4all_portable_pls_params <- function(params) {
  if ("scale" %in% names(params)) {
    scale <- params[["scale"]]
    if (!is.logical(scale) || length(scale) != 1L || is.na(scale))
      stop("PLS scale must be TRUE or FALSE", call. = FALSE)
    for (flag in c("scale_x", "scale_y")) {
      if (flag %in% names(params) && !identical(params[[flag]], scale))
        stop("conflicting PLS scale and native scale flag", call. = FALSE)
      params[[flag]] <- scale
    }
    params[["scale"]] <- NULL
  }
  if ("solver" %in% names(params)) {
    if ("algo" %in% names(params))
      stop("PLS algo and solver conflict", call. = FALSE)
    solver <- params[["solver"]]
    if (!is.character(solver) || length(solver) != 1L ||
        !solver %in% c("nipals", "simpls", "orthogonal_scores", "kernel_algorithm",
                       "wide_kernel", "svd", "power", "randomized_svd"))
      stop("unsupported PLS solver", call. = FALSE)
    params[["solver"]] <- NULL
    params[["algo"]] <- paste0("pls_", solver)
  }
  params
}

nirs4all_portable_selector <- function(method, method_params, n_components = NULL) {
  nirs4all_n4m_selector(method, n_components, method_params)
}

nirs4all_portable_branch_plan <- function(branch_value) {
  if (!is.list(branch_value) || length(branch_value) < 2L)
    stop("portable feature branch needs at least two branches", call. = FALSE)
  if (nirs4all_portable_named(branch_value)) {
    branch_names <- names(branch_value)
  } else {
    branch_names <- character(length(branch_value))
    branch_value <- lapply(seq_along(branch_value), function(index) {
      branch <- branch_value[[index]]
      default_name <- sprintf("branch_%d", index - 1L)
      if (nirs4all_portable_named(branch) && "steps" %in% names(branch)) {
        if (any(!names(branch) %in% c("name", "steps")) ||
            !is.character(branch$name) || length(branch$name) != 1L)
          stop("unsupported named portable feature branch", call. = FALSE)
        branch_names[[index]] <<- branch$name
        return(branch$steps)
      }
      branch_names[[index]] <<- default_name
      if (nirs4all_portable_named(branch) && "class" %in% names(branch))
        return(list(branch))
      branch
    })
  }
  if (anyNA(branch_names) || anyDuplicated(branch_names) ||
      !all(grepl("^[A-Za-z][A-Za-z0-9_.-]*$", branch_names)) ||
      any(branch_names %in% c("parallel", "n_jobs")))
    stop("unsupported portable feature branch name", call. = FALSE)
  branches <- lapply(branch_value, function(branch) {
    if (!is.list(branch) || !length(branch) || nirs4all_portable_named(branch) ||
        !all(vapply(branch, function(step)
          nirs4all_portable_named(step) &&
            is.character(step$class) && length(step$class) == 1L &&
            all(names(step) %in% c("class", "params", "name")), logical(1))))
      stop("portable feature branches require preprocessing-only step lists",
           call. = FALSE)
    fake <- list(pipeline = c(branch, list(list(model = list(
      class = "n4m.PLS", params = list(n_components = 2L))))))
    plan <- nirs4all_parse_execution_plan(fake)
    if (!is.null(plan$splitter) || length(plan$preprocessing) != length(branch))
      stop("portable feature branches cannot contain splitters or models",
           call. = FALSE)
    plan$preprocessing
  })
  names(branches) <- branch_names
  list(type = "FeatureConcat", params = list(branches = branches))
}

# R holds a recipe integer as a double, which rounds above 2^53.
.nirs4all_portable_rounded <- function(hint = "")
  stop("the recipe contains an integer of 2^53 or more, which R rounds", hint, call. = FALSE)
# From 1e17 on, the JSON holds a real number, which the owners refuse as an integer.
.nirs4all_refuse_rounded <- function(recipe, hint = "") rapply(recipe, function(x)
  if (any(abs(x) >= 2^53 & abs(x) < 1e17, na.rm = TRUE)) .nirs4all_portable_rounded(hint),
  classes = "numeric")

nirs4all_portable_parse_text <- function(value, extension = "", lists = FALSE) {
  read_json <- function() jsonlite::fromJSON(value, simplifyVector = FALSE)
  # The second reading keeps such an integer as text, and only that.
  exact <- function(parsed) {
    if (!identical(parsed, .nirs4all_decode_json(value)))
      .nirs4all_portable_rounded()
    parsed
  }
  if (identical(extension, "json")) return(exact(read_json()))
  if (extension %in% c("yaml", "yml"))
    return(nirs4all_portable_parse_yaml(value, lists))
  parsed <- tryCatch(read_json(), error = identity)
  if (!inherits(parsed, "error")) return(exact(parsed))
  nirs4all_portable_parse_yaml(value, lists)
}

# yaml turns a plain decimal integer into a 32-bit R integer, so a seed above
# 2^31 - 1 (valid up to 2^53 - 1) would become NA. The documented `int` handler
# (yaml vignette: handlers are keyed by YAML type) receives the scalar text: an
# in-range integer stays an R integer exactly as before, a larger one becomes the
# exact double, and any other text (e.g. digit-group forms) raises, which makes
# yaml use its own default conversion for it. No YAML lexer or seed rule here.
nirs4all_portable_yaml_int <- function(x) {
  number <- suppressWarnings(as.numeric(x))
  if (length(number) != 1L || is.na(number))
    stop("not a plain decimal integer", call. = FALSE)
  if (abs(number) <= .Machine$integer.max) return(as.integer(number))
  # yaml replaces a handler error by its own conversion, so the caller refuses.
  if (abs(number) >= 2^53) structure(number, class = "nirs4all_rounded") else number
}
# Plain numbers that YAML 1.1 and YAML 1.2 readers decode differently.
.nirs4all_yaml_ambiguous <- paste0("^[-+]?(0[0-9_]+|[0-9]+_[0-9_]*(\\.[0-9_]*)?|[0-9]+\\.[0-9]*_[0-9_]*",
                                   "|[0-9][0-9_]*(:[0-5]?[0-9])+(\\.[0-9_]*)?)$")
.nirs4all_yaml_load <- function(value, ...) {
  ambiguous <- NULL
  plain <- function(x) {
    if (grepl(.nirs4all_yaml_ambiguous, x)) ambiguous <<- c(ambiguous, x)
    x
  }
  # yaml reads some of these numbers as text without telling the quoting: look
  # for the text without quotes in the source.
  text <- function(x) {
    if (grepl(.nirs4all_yaml_ambiguous, x) &&
        grepl(paste0("(?m)(^|[,\\[{]|[:?-]\\s)\\s*(&\\S+\\s+)?\\Q", x, "\\E\\s*([],}#]|:\\s|$)"), value, perl = TRUE)) plain(x)
    x
  }
  parsed <- yaml::yaml.load(value, eval.expr = FALSE,
                            handlers = list(int = nirs4all_portable_yaml_int, str = text, `int#oct` = plain,
                                            `int#base60` = plain, `float#base60` = plain, ...))
  if (length(ambiguous))
    stop(sprintf("ambiguous YAML value '%s': write a number in plain decimal digits, and a text in quotes",
                 ambiguous[[1L]]), call. = FALSE)
  rounded <- function(x) if (is.list(x)) any(vapply(x, rounded, logical(1))) else
    inherits(x, "nirs4all_rounded")
  if (rounded(parsed)) .nirs4all_portable_rounded()
  parsed
}

# `lists = TRUE` keeps every YAML sequence a list, and an explicit empty mapping
# `{}` a named empty list, so that the complete original document (one-element
# arrays and `{}` versus `[]` included) reaches the owner unchanged.
nirs4all_portable_parse_yaml <- function(value, lists = FALSE) {
  if (isTRUE(lists))
    return(.nirs4all_yaml_load(value, seq = function(items) items,
      map = function(items) if (length(items)) items else
        structure(list(), names = character())))
  parsed <- .nirs4all_yaml_load(value)
  # yaml normally collapses a one-element numeric sequence to a scalar. Keep
  # only augmentation `values` as a list so a scalar cannot impersonate the
  # required positional array; leave all historical recipe nodes unchanged.
  if (!is.list(parsed)) return(parsed)
  nodes <- if (nirs4all_portable_named(parsed))
    nirs4all_portable_or(parsed$pipeline, parsed$steps) else parsed
  if (!is.list(nodes) || !any(vapply(nodes, function(node)
      is.list(node) && "train_augmentation" %in% names(node), logical(1))))
    return(parsed)
  shaped <- .nirs4all_yaml_load(value, seq = function(items) items)
  shaped_nodes <- if (nirs4all_portable_named(shaped))
    nirs4all_portable_or(shaped$pipeline, shaped$steps) else shaped
  for (index in seq_along(nodes)) {
    if (is.list(nodes[[index]]) &&
        "train_augmentation" %in% names(nodes[[index]])) {
      array <- shaped_nodes[[index]]$train_augmentation$params$values
      if (is.list(array) && is.null(names(array)))
        nodes[[index]]$train_augmentation$params$values <- array
    }
  }
  if (nirs4all_portable_named(parsed)) {
    if (!is.null(parsed$pipeline)) parsed$pipeline <- nodes else parsed$steps <- nodes
  } else parsed <- nodes
  parsed
}

nirs4all_portable_strip_comments <- function(value) {
  if (!is.list(value)) return(value)
  if (!nirs4all_portable_named(value)) {
    keep <- !vapply(value, function(step)
      nirs4all_portable_named(step) && identical(names(step), "_comment"),
      logical(1))
    return(lapply(value[keep], nirs4all_portable_strip_comments))
  }
  value[["_comment"]] <- NULL
  lapply(value, nirs4all_portable_strip_comments)
}

# Check decoded names before projection or re-encoding. jsonlite preserves
# duplicate keys on input but makes them distinct on output.
.nirs4all_portable_check_keys <- function(value) {
  if (!is.list(value)) return(invisible(NULL))
  duplicate <- anyDuplicated(names(value))
  if (duplicate)
    stop(sprintf("duplicate portable pipeline key '%s'", names(value)[duplicate]),
         call. = FALSE)
  for (child in value) .nirs4all_portable_check_keys(child)
}

# Reads a list, JSON/YAML text or file once. With `lists = TRUE` the value is the
# complete original document (comments, root controls and one-element arrays
# kept) for owner admission; the default is the historical parse.
nirs4all_portable_read_value <- function(source, lists = FALSE) {
  data <- source
  if (is.character(source) && length(source) == 1L) {
    path <- if (!grepl("[\r\n]", source) &&
                (file.exists(source) ||
                 tolower(tools::file_ext(source)) %in% c("json", "yaml", "yml")))
      source else NULL
    if (!is.null(path)) {
      if (!file.exists(path))
        stop(sprintf("Configuration file does not exist: %s", path), call. = FALSE)
      data <- nirs4all_portable_parse_text(
        paste(readLines(path, warn = FALSE), collapse = "\n"),
        tolower(tools::file_ext(path)), lists)
    } else {
      data <- nirs4all_portable_parse_text(source, "", lists)
    }
  }
  .nirs4all_portable_check_keys(data)
  data
}

# The complete original document of a source: text and files keep their explicit
# JSON/YAML types; an R list cannot express `{}`, so only there an empty unnamed
# `params`/`method_params` is adapted to an empty mapping.
nirs4all_portable_original <- function(source) {
  if (is.list(source)) {
    .nirs4all_refuse_rounded(source)
    return(.nirs4all_portable_shape(source))
  }
  nirs4all_portable_read_value(source, lists = TRUE)
}

#' Read a Python-style portable pipeline definition
#'
#' Accepts a list, JSON/YAML text or a `.json`, `.yaml`, or `.yml` file. This
#' reader preserves the historical nirs4all-core R subset; unsupported steps
#' are rejected by [nirs4all_parse_execution_plan()] rather than ignored.
#' @param source Pipeline list, serialized text or path.
#' @return A `nirs4all_pipeline_definition`.
#' @export
nirs4all_load_pipeline <- function(source) {
  data <- nirs4all_portable_read_value(source)
  if (!is.list(data))
    stop("Pipeline definition must be a list or mapping", call. = FALSE)
  if (!nirs4all_portable_named(data)) data <- list(pipeline = data)
  if (is.null(data$pipeline)) data$pipeline <- data$steps
  if (!is.list(data$pipeline) || nirs4all_portable_named(data$pipeline))
    stop("Pipeline definition needs a list under 'pipeline' or 'steps'", call. = FALSE)
  random_state <- data$random_state
  if (!is.null(random_state) &&
      (!is.numeric(random_state) || length(random_state) != 1L ||
       !is.finite(random_state) || random_state != floor(random_state) ||
       abs(random_state) > .Machine$integer.max))
    stop("random_state must be an integer", call. = FALSE)
  visible <- list(name = nirs4all_portable_or(data$name, "pipeline"),
                  description = nirs4all_portable_or(data$description, ""),
                  random_state = if (is.null(random_state)) NULL else as.integer(random_state),
                  pipeline = nirs4all_portable_strip_comments(data$pipeline))
  definition <- structure(visible, class = "nirs4all_pipeline_definition")
  # The four visible fields stay the public shape. The complete original
  # document (comments, root controls, unknown fields, explicit JSON/YAML types)
  # is attached once, with the visible baseline, so that owner transport can
  # forward the original and apply only the edits made to the visible fields.
  retained <- inherits(source, "nirs4all_pipeline_definition") &&
    !is.null(attr(source, "original_document"))
  attr(definition, "original_document") <- if (retained)
    attr(source, "original_document") else nirs4all_portable_original(source)
  attr(definition, "original_visible") <- if (retained)
    attr(source, "original_visible") else visible
  definition
}

#' Export a qualified R pipeline recipe
#'
#' Writes n4m-backed preprocessing with named feature branches and
#' `merge: features` syntax when needed. The default `cross_language` scope
#' qualifies native PLS or sparse PLS-DA recipes; LSNV, RNV, area
#' normalization, detrend, MSC, EMSC and SPA are tested against Python n4m but not
#' yet Core/WASM. The generic `n4m.Selector` alias transfers the native
#' dispatcher method and parameters to R/Python n4m; method-specific parity is
#' established separately. Non-default SNV is refused in that scope because Core/WASM
#' ignores its parameters. The `r_native` scope permits selected ranger,
#' glmnet and torch MLP learners under explicit R-only aliases. It does not
#' transfer their trained binaries or assert Python/WASM equivalence.
#' A closed `train_augmentation` prefix uses the `n4m.NativeXAugmentation`
#' alias, exact positional `values` and required `seed`. R applies it only
#' after splitting to training X. Other consumers must implement that same
#' phase contract before claiming recipe portability.
#' @param pipeline An unfitted [nirs4all_pipeline()].
#' @param format `"json"` or `"yaml"`.
#' @param file Optional output path. If omitted, returns serialized text.
#' @param name Pipeline name in the exported definition.
#' @param scope `"cross_language"` for the qualified n4m-only recipe (the
#'   default), or `"r_native"` for an R-specific learner recipe. The latter
#'   is not a Python/WASM model alias and permits non-default SNV parameters.
#' @return Serialized text, invisibly if `file` is provided.
#' @export
nirs4all_export_pipeline <- function(pipeline, format = c("json", "yaml"),
                                    file = NULL, name = "pipeline",
                                    scope = c("cross_language", "r_native")) {
  if (!inherits(pipeline, "nirs4all_pipeline"))
    stop("pipeline must be an unfitted nirs4all_pipeline", call. = FALSE)
  format <- match.arg(format)
  scope <- match.arg(scope)
  if (length(pipeline$augmentations) && identical(scope, "r_native"))
    stop("R-native recipes cannot encode train-only native augmentations",
         call. = FALSE)
  if (length(pipeline$augmentations) &&
      (any(vapply(pipeline$steps, function(step)
        step$kind %in% c("concat", "n4m_selector"), logical(1))) ||
       identical(pipeline$learner$spec$method, "di_pls")))
    stop("train augmentation with branches, selectors or DI-PLS is unqualified",
         call. = FALSE)
  if (!is.character(name) || length(name) != 1L || is.na(name) || !nzchar(name))
    stop("name must be a non-empty string", call. = FALSE)
  if (!is.null(file) && (!is.character(file) || length(file) != 1L ||
                        is.na(file) || !nzchar(file)))
    stop("file must be a non-empty path", call. = FALSE)
  encode_step <- function(step) {
    if (identical(step$kind, "snv")) {
      if (!identical(step$ddof, 0L) || !identical(step$with_mean, TRUE) ||
          !identical(step$with_std, TRUE)) {
        if (identical(scope, "cross_language"))
          stop("cross-language recipe export supports default SNV only; Core/WASM currently ignores SNV parameters", call. = FALSE)
        return(list(class = "n4m.SNV", params = list(ddof = step$ddof,
          with_mean = step$with_mean, with_std = step$with_std)))
      }
      return(list(class = "n4m.SNV"))
    }
    if (identical(step$kind, "savgol")) {
      if (!isTRUE(step$delta == 1))
        stop("cross-language recipe export supports Savitzky-Golay delta=1 only",
             call. = FALSE)
      return(list(class = "n4m.SavitzkyGolay",
                  params = list(window_length = step$window_length,
                                polyorder = step$polyorder, deriv = step$deriv,
                                delta = step$delta, mode = step$mode,
                                cval = step$cval)))
    }
    if (identical(step$kind, "local_snv"))
      return(list(class = "n4m.LSNV", params = list(
        window = step$window, pad_mode = step$pad_mode,
        constant_value = step$constant_value)))
    if (identical(step$kind, "robust_snv"))
      return(list(class = "n4m.RNV", params = list(
        with_center = step$with_center, with_scale = step$with_scale,
        k = step$k)))
    if (identical(step$kind, "area_normalization"))
      return(list(class = "n4m.AreaNormalization",
                  params = list(method = step$method)))
    if (identical(step$kind, "detrend"))
      return(list(class = "n4m.Detrend",
                  params = list(polyorder = step$polyorder)))
    if (identical(step$kind, "msc")) return(list(class = "n4m.MSC"))
    if (identical(step$kind, "emsc"))
      return(list(class = "n4m.EMSC",
                  params = list(degree = step$degree)))
    if (identical(step$kind, "spa")) {
      .nirs4all_spa_profile(step$params)
      return(list(class = "n4m.SPA", params = step$params))
    }
    if (identical(step$kind, "n4m_selector")) {
      step <- nirs4all_portable_selector(step$method, step$params)
      specs <- .nirs4all_method_manifest(step$method)$params
      arrays <- vapply(Filter(function(spec) endsWith(spec$type, "_array"), specs),
        `[[`, "", "name")
      for (key in intersect(arrays, names(step$params)))
        step$params[[key]] <- as.list(step$params[[key]])
      return(list(class = "n4m.Selector", params = list(
        method = step$method, method_params = step$params)))
    }
    stop(sprintf("cross-language recipe export does not support step '%s'",
                 step$kind), call. = FALSE)
  }
  steps <- lapply(pipeline$augmentations, nirs4all_portable_augmentation_node)
  for (step in pipeline$steps) {
    if (identical(step$kind, "concat")) {
      if (any(names(step$branches) %in% c("parallel", "n_jobs")))
        stop("portable feature branch uses a reserved name", call. = FALSE)
      branches <- lapply(step$branches, function(branch)
        lapply(branch, encode_step))
      steps <- c(steps, list(list(branch = branches), list(merge = "features")))
    } else {
      steps[[length(steps) + 1L]] <- encode_step(step)
    }
  }
  spec <- pipeline$learner$spec
  if (is.list(spec) && identical(spec$learner, "sparse_pls_da")) {
    steps[[length(steps) + 1L]] <- list(model = list(
      class = "n4m.SparsePLSDA",
      params = list(n_components = spec$n_components,
                    sparsity_lambda = spec$sparsity_lambda)))
  } else if (is.list(spec) && identical(spec$learner, "n4m_method") &&
             spec$method %in% names(.nirs4all_portable_affine)) {
    params <- spec$params
    for (parameter_name in intersect(c("group_assignment", "keep_groups"), names(params)))
      params[[parameter_name]] <- unname(params[[parameter_name]])
    if (!is.null(params$keep_groups))
      params$keep_groups <- as.list(params$keep_groups)
    if (identical(spec$method, "ridge") && !is.null(params$ridge_lambda)) {
      params$alpha <- params$ridge_lambda
      params$ridge_lambda <- NULL
    }
    component_params <- if (identical(spec$method, "ridge")) list() else
      list(n_components = spec$n_components)
    model <- list(class = unname(.nirs4all_portable_affine[[spec$method]]))
    params <- c(component_params, params)
    if (length(params)) model$params <- params
    steps[[length(steps) + 1L]] <- list(model = model)
  } else if (identical(scope, "r_native") && is.list(spec) &&
             is.character(spec$learner) && length(spec$learner) == 1L &&
             spec$learner %in% c("ranger", "ranger_classifier", "glmnet",
               "torch_mlp", "torch_mlp_classifier")) {
    steps[[length(steps) + 1L]] <- list(model =
      nirs4all_r_recipe_model(spec))
  } else {
    if (!is.list(spec) || !identical(spec$learner, "pls") ||
        !identical(spec$algo, "pls_simpls") ||
        !all(vapply(spec[c("center_x", "scale_x", "center_y", "scale_y")],
                    identical, logical(1), TRUE)))
      stop("cross-language recipe export supports qualified native n4m models only",
           call. = FALSE)
    steps[[length(steps) + 1L]] <- list(model = list(
      class = "n4m.PLS",
      params = list(n_components = spec$n_components)))
  }
  definition <- list(name = name, pipeline = steps)
  # The writers default to 4 decimals (jsonlite) and 7 digits (yaml), which
  # would change the parameters of the exported recipe.
  serialized <- if (identical(format, "json")) {
    as.character(jsonlite::toJSON(definition, auto_unbox = TRUE,
                                  pretty = TRUE, digits = I(17L)))
  } else {
    numbers <- as.numeric(rapply(definition, as.vector, classes = "numeric", how = "unlist"))
    exact <- vapply(c(7L, 15L, 16L), function(digits)
      all(signif(numbers, digits) == numbers), logical(1))
    # YAML 1.2, read by Rust and JavaScript, takes the default `yes` and `no` as text.
    yaml::as.yaml(definition, precision = c(7L, 15L, 16L, 17L)[match(TRUE, c(exact, TRUE))],
                  handlers = list(logical = yaml::verbatim_logical,
                                  character = function(x) if (any(grepl(.nirs4all_yaml_ambiguous, x)))
                                    structure(x, quoted = TRUE) else x))
  }
  if (!is.null(file)) writeLines(serialized, file, useBytes = TRUE)
  if (is.null(file)) serialized else invisible(serialized)
}

#' List operator classes in a portable definition
#' @param definition A loaded pipeline or nested definition.
#' @return Character vector of fully qualified class names.
#' @export
nirs4all_portable_class_names <- function(definition) {
  root <- if (inherits(definition, "nirs4all_pipeline_definition"))
    definition$pipeline else definition
  classes <- character()
  collect <- function(item) {
    if (!is.list(item)) return(invisible(NULL))
    if (nirs4all_portable_named(item) && is.character(item$class) &&
        length(item$class) == 1L) classes <<- c(classes, item$class)
    invisible(lapply(item, collect))
  }
  collect(root)
  classes
}

nirs4all_portable_number <- function(value, fallback, name, integer = FALSE,
                                     minimum = NULL) {
  value <- nirs4all_portable_or(value, fallback)
  if (is.null(value) || is.logical(value) || length(value) != 1L)
    stop(sprintf("%s must be a finite number", name), call. = FALSE)
  number <- suppressWarnings(as.numeric(value))
  if (!is.finite(number) || (integer &&
      (number != floor(number) || abs(number) > .Machine$integer.max)) ||
      (!is.null(minimum) && number < minimum))
    stop(sprintf("%s is outside its allowed range", name), call. = FALSE)
  if (integer) as.integer(number) else number
}

nirs4all_portable_components <- function(step) {
  if ("_range_" %in% names(step)) {
    if (!identical(step$param, "n_components") || length(step$`_range_`) != 3L)
      stop("only a three-value n_components range is supported", call. = FALSE)
    values <- vapply(step$`_range_`, nirs4all_portable_number, integer(1),
                     fallback = NULL, name = "n_components range",
                     integer = TRUE, minimum = 1L)
    if (values[[3L]] < 1L)
      stop("n_components range step must be positive", call. = FALSE)
    if (values[[1L]] > values[[2L]])
      stop("n_components range start exceeds stop", call. = FALSE)
    count <- floor((as.double(values[[2L]]) - values[[1L]]) /
                   values[[3L]]) + 1
    if (count > 10000L) stop("n_components sweep exceeds 10000 variants", call. = FALSE)
    return(as.integer(values[[1L]] + (seq_len(count) - 1L) * values[[3L]]))
  }
  nirs4all_portable_number(step$model$params$n_components, 2L,
                           "n_components", integer = TRUE, minimum = 1L)
}

#' Translate the portable JSON/YAML subset into a product execution plan
#'
#' Without `core_cli` this is only the host's source-level preflight
#' (`admission = "source_preflight"`): it keeps the R refusals and derives the
#' declared profile name (`plan$profile$name`); it is not a native admission. With
#' `core_cli` it also asks the Core `portable-pipeline-plan` operation for the
#' no-fit owner admission, returns it unchanged in `plan$owner` and sets
#' `admission = "owner"`; nothing is fitted and no Methods library is needed. Core
#' then decides: the other fields are absent when R cannot build the recipe as a
#' local pipeline.
#' @param source Definition accepted by [nirs4all_load_pipeline()].
#' @param core_cli Optional `nirs4all-core-archive` executable (or `""` for
#'   `NIRS4ALL_CORE_CLI`/`PATH`) to project the owner admission.
#' @return Splitter, preprocessing and native model component variants, the
#'   declared `profile` (`name`), the `admission` source and, when requested, `owner`.
#' @export
nirs4all_parse_execution_plan <- function(source, core_cli = NULL) {
  if (!is.null(core_cli)) {
    owner <- .nirs4all_portable_owner_call("portable-pipeline-plan",
      .nirs4all_portable_request(source), core_cli)
    # Core admits recipes that R cannot build: their plan is in `owner` only.
    plan <- tryCatch(nirs4all_portable_parse_source(source), error = function(e) list())
    plan$profile <- list(name = owner$profile)
    attr(plan, "native_json") <- attr(owner, "native_json", exact = TRUE)
    plan$owner <- structure(owner, native_json = NULL)
    plan$admission <- "owner"
    return(plan)
  }
  plan <- nirs4all_portable_parse_source(source)
  plan$profile <- .nirs4all_portable_profile(plan)
  if (identical(plan$splitter$type, "SPXY") &&
      plan$profile$name %in% .nirs4all_portable_classification_profiles)
    stop("SPXY requires one continuous regression target", call. = FALSE)
  plan$admission <- "source_preflight"
  plan
}

nirs4all_portable_parse_source <- function(source) {
  definition <- nirs4all_load_pipeline(source)
  splitter <- NULL
  augmentations <- list()
  preprocessing <- list()
  model <- NULL
  pending_branch <- NULL
  for (step in definition$pipeline) {
    if (!nirs4all_portable_named(step) || !is.null(model))
      stop("portable steps must be mappings and the model must be final", call. = FALSE)
    if ("train_augmentation" %in% names(step)) {
      if (length(preprocessing) || !is.null(pending_branch))
        stop("train augmentation must precede all preprocessing and branches",
             call. = FALSE)
      augmentations[[length(augmentations) + 1L]] <-
        nirs4all_portable_augmentation_spec(step)
      next
    }
    if ("branch" %in% names(step)) {
      if (!identical(names(step), "branch") || !is.null(pending_branch))
        stop("unsupported portable feature branch structure", call. = FALSE)
      pending_branch <- nirs4all_portable_branch_plan(step$branch)
      next
    }
    if ("merge" %in% names(step)) {
      if (is.null(pending_branch) || !identical(names(step), "merge") ||
          !identical(step$merge, "features"))
        stop("portable feature branch requires merge: features", call. = FALSE)
      preprocessing[[length(preprocessing) + 1L]] <- pending_branch
      pending_branch <- NULL
      next
    }
    if (!is.null(pending_branch))
      stop("portable feature branch must be followed by merge: features",
           call. = FALSE)
    if (any(!names(step) %in% c("class", "params", "model", "_range_",
                                 "param", "name")))
      stop("unsupported portable step field", call. = FALSE)
    if (!is.null(step$class) && !is.null(step$model))
      stop("a step cannot contain both class and model", call. = FALSE)
    class_name <- step$class
    if (is.character(class_name) && length(class_name) == 1L) {
      params <- nirs4all_portable_or(step$params, list())
      spxy <- class_name %in% .nirs4all_portable_classes$spxy
      if (spxy || class_name %in% .nirs4all_portable_classes$kennard_stone) {
        params <- nirs4all_portable_allowed_params(params, "test_size",
          if (spxy) "SPXY" else "Kennard-Stone")
        if (!is.null(splitter) || length(augmentations))
          stop("splitter must precede train augmentation and appear only once",
               call. = FALSE)
        size <- nirs4all_portable_number(params$test_size, 0.25, "test_size")
        if (size <= 0 || size >= 1) stop("test_size must be between zero and one", call. = FALSE)
        splitter <- list(type = if (spxy) "SPXY" else "KennardStone",
                         params = list(test_size = size))
        if (length(preprocessing))
          splitter$distance_prefix_length <- length(preprocessing)
      } else if (class_name %in% .nirs4all_portable_classes$snv) {
        params <- nirs4all_portable_allowed_params(params,
          c("ddof", "with_mean", "with_std"), "SNV")
        ddof <- nirs4all_portable_number(params$ddof, 0L, "ddof",
                                          integer = TRUE, minimum = 0L)
        with_mean <- nirs4all_portable_or(params$with_mean, TRUE)
        with_std <- nirs4all_portable_or(params$with_std, TRUE)
        nirs4all_snv(ddof, with_mean, with_std)
        preprocessing[[length(preprocessing) + 1L]] <-
          list(type = "StandardNormalVariate", params = list(
            ddof = ddof, with_mean = with_mean, with_std = with_std))
      } else if (class_name %in% .nirs4all_portable_classes$savgol) {
        params <- nirs4all_portable_allowed_params(params,
          c("window_length", "window", "polyorder", "deriv", "delta", "mode", "cval"),
          "Savitzky-Golay")
        # The class paths of the Python SDK keep its defaults; an owner ID has those of Methods.
        sdk <- startsWith(class_name, "nirs4all.operators.")
        window <- nirs4all_portable_number(nirs4all_portable_or(params$window_length,
          params$window), if (sdk) 11L else 5L, "window_length", integer = TRUE, minimum = 3L)
        order <- nirs4all_portable_number(params$polyorder, if (sdk) 3L else 2L,
          "polyorder", integer = TRUE, minimum = 0L)
        deriv <- nirs4all_portable_number(params$deriv, 0L,
          "deriv", integer = TRUE, minimum = 0L)
        delta <- nirs4all_portable_number(params$delta, 1, "delta", minimum = 0)
        if (delta != 1)
          stop("portable Savitzky-Golay execution supports delta=1 only", call. = FALSE)
        mode <- nirs4all_portable_or(params$mode, if (sdk) "interp" else "mirror")
        if (is.numeric(mode) && length(mode) == 1L && is.finite(mode) &&
            mode == floor(mode) && mode >= 0L && mode <= 4L)
          mode <- c("mirror", "constant", "nearest", "wrap", "interp")[[mode + 1L]]
        cval <- nirs4all_portable_number(params$cval, 0, "cval")
        # Constructor validates odd window, derivative, degree and mode.
        nirs4all_savgol(window, order, deriv, delta, mode, cval)
        preprocessing[[length(preprocessing) + 1L]] <- list(
          type = "SavitzkyGolay", params = list(window, order, deriv,
                                                 match(mode, c("mirror", "constant", "nearest", "wrap", "interp")) - 1L,
                                                 cval))
      } else if (class_name %in% .nirs4all_portable_classes$local_snv) {
        params <- nirs4all_portable_allowed_params(params,
          c("window", "pad_mode", "constant_value"), "LSNV")
        values <- list(window = nirs4all_portable_number(params$window, 11L,
          "window", integer = TRUE, minimum = 3L),
          pad_mode = nirs4all_portable_or(params$pad_mode, "reflect"),
          constant_value = nirs4all_portable_number(params$constant_value, 0,
            "constant_value"))
        do.call(nirs4all_local_snv, values)
        preprocessing[[length(preprocessing) + 1L]] <-
          list(type = "LocalStandardNormalVariate", params = values)
      } else if (class_name %in% .nirs4all_portable_classes$robust_snv) {
        params <- nirs4all_portable_allowed_params(params,
          c("with_center", "with_scale", "k"), "RNV")
        values <- list(with_center = nirs4all_portable_or(params$with_center, TRUE),
          with_scale = nirs4all_portable_or(params$with_scale, TRUE),
          k = nirs4all_portable_number(params$k, 1.4826, "k", minimum = 0))
        do.call(nirs4all_robust_snv, values)
        preprocessing[[length(preprocessing) + 1L]] <-
          list(type = "RobustStandardNormalVariate", params = values)
      } else if (class_name %in% .nirs4all_portable_classes$area_normalization) {
        params <- nirs4all_portable_allowed_params(params, "method",
                                                   "AreaNormalization")
        values <- list(method = nirs4all_portable_or(params$method, "sum"))
        do.call(nirs4all_area_normalization, values)
        preprocessing[[length(preprocessing) + 1L]] <-
          list(type = "AreaNormalization", params = values)
      } else if (class_name %in% .nirs4all_portable_classes$detrend) {
        params <- nirs4all_portable_allowed_params(params, "polyorder", "Detrend")
        values <- list(polyorder = nirs4all_portable_number(params$polyorder,
          1L, "polyorder", integer = TRUE, minimum = 0L))
        do.call(nirs4all_detrend, values)
        preprocessing[[length(preprocessing) + 1L]] <-
          list(type = "Detrend", params = values)
      } else if (class_name %in% .nirs4all_portable_classes$msc) {
        nirs4all_portable_allowed_params(params, character(), "MSC")
        preprocessing[[length(preprocessing) + 1L]] <-
          list(type = "MultiplicativeScatterCorrection", params = list())
      } else if (class_name %in% .nirs4all_portable_classes$emsc) {
        params <- nirs4all_portable_allowed_params(params, "degree", "EMSC")
        values <- list(degree = nirs4all_portable_number(params$degree,
          2L, "degree", integer = TRUE, minimum = 1L))
        do.call(nirs4all_emsc, values)
        preprocessing[[length(preprocessing) + 1L]] <-
          list(type = "ExtendedMultiplicativeScatterCorrection", params = values)
      } else if (class_name %in% .nirs4all_portable_classes$spa) {
        values <- do.call(nirs4all_spa, params)$params
        preprocessing[[length(preprocessing) + 1L]] <-
          list(type = "SuccessiveProjectionsAlgorithm", params = values)
      } else if (class_name %in% .nirs4all_portable_classes$selector) {
        params <- nirs4all_portable_allowed_params(params,
          c("method", "n_components", "method_params"), "Selector")
        if (is.null(params$method) || is.null(params$method_params))
          stop("Selector requires an exact method and method_params", call. = FALSE)
        selected <- do.call(nirs4all_portable_selector, params)
        preprocessing[[length(preprocessing) + 1L]] <- list(
          type = "N4MSelector", params = list(method = selected$method,
            method_params = selected$params))
      } else if (grepl("^n4m:(preprocessing|filters)[.]", class_name)) {
        # Keep catalog steps opaque. Core and Methods check the role, parameters
        # and fit inputs. The local fitted-pipeline constructor stays bounded.
        preprocessing[[length(preprocessing) + 1L]] <- list(
          type = if (startsWith(class_name, "n4m:filters.")) "MethodsSampleFilter" else
            "MethodsPreprocessing",
          method_id = substring(class_name, 5L), params = params)
      } else {
        stop(sprintf("unsupported portable class: %s", class_name), call. = FALSE)
      }
    } else if (is.list(step$model) &&
               is.character(step$model$class) &&
               length(step$model$class) == 1L &&
               step$model$class %in% .nirs4all_portable_classes$pls) {
      if (any(!names(step$model) %in% c("class", "params")))
        stop("unsupported portable model field", call. = FALSE)
      model <- step
      model$params <- nirs4all_portable_allowed_params(
        nirs4all_portable_or(step$model$params, list()),
        c("n_components", "algo", "center_x", "scale_x", "center_y", "scale_y",
          if (step$model$class != "models.pls.pls_fit_simple") c("scale", "solver")),
        "PLS")
      if (step$model$class %in% c("n4m.PLS", "n4m.PLSRegression", "models.pls.pls_fit_simple") &&
          identical(model$params$algo, "pls_simpls"))
        stop(paste("Migrate the historical PLS algo='pls_simpls' recipe to",
          "models.pls.pls_regression with n_components and explicit centering and scaling flags.",
          "The canonical ID defaults to the SIMPLS solver."),
          call. = FALSE)
      model$params <- nirs4all_portable_pls_params(model$params)
    } else if (is.list(step$model) &&
               is.character(step$model$class) &&
               length(step$model$class) == 1L &&
               step$model$class %in% .nirs4all_portable_classes$sparse_pls_da) {
      if (any(!names(step$model) %in% c("class", "params")))
        stop("unsupported portable model field", call. = FALSE)
      model <- step
      model$params <- nirs4all_portable_allowed_params(
        nirs4all_portable_or(step$model$params, list()),
        c("n_components", "sparsity_lambda"), "sparse PLS-DA")
    } else if (is.list(step$model) &&
               is.character(step$model$class) &&
               length(step$model$class) == 1L &&
               step$model$class %in% .nirs4all_portable_affine) {
      if (any(!names(step$model) %in% c("class", "params")))
        stop("unsupported portable model field", call. = FALSE)
      model <- step
      # nirs4all_n4m_method() checks the other names and values.
      model$params <- nirs4all_portable_or(step$model$params, list())
      if (step$model$class == "n4m.Ridge") {
        nirs4all_portable_allowed_params(model$params, "alpha", "ridge")
        if ("_range_" %in% names(step)) stop("ridge has no component sweep", call. = FALSE)
      }
      for (name in c("group_assignment", "keep_groups"))
        if (!is.null(names(model$params[[name]])))
          stop(sprintf("%s must be a positional array", name), call. = FALSE)
      if (step$model$class == "n4m.GroupSparsePLS" && is.character(model$params$n_components))
        stop("n_components must be a numeric integer", call. = FALSE)
    } else {
      stop("R has no constructor for this model; nirs4all_run_portable_pipeline() runs ",
           "the models of Core", call. = FALSE)
    }
  }
  if (!is.null(pending_branch))
    stop("portable feature branch is missing merge: features", call. = FALSE)
  if (is.null(model)) stop("portable execution requires a native model", call. = FALSE)
  if (length(augmentations) &&
      (any(vapply(preprocessing, function(step)
        step$type %in% c("FeatureConcat", "N4MSelector"), logical(1))) ||
       identical(model$model$class, "n4m.DIPLS")))
    stop("train augmentation with branches, selectors or DI-PLS is unqualified",
         call. = FALSE)
  classifier <- model$model$class %in% .nirs4all_portable_classes$sparse_pls_da
  affine <- model$model$class %in% .nirs4all_portable_affine
  learner <- if (classifier) nirs4all_sparse_pls_da(
    sparsity_lambda = nirs4all_portable_number(
      model$params$sparsity_lambda, 0.05, "sparsity_lambda", minimum = 0)) else if (affine) {
    method <- names(.nirs4all_portable_affine)[match(
      model$model$class, .nirs4all_portable_affine)]
    params <- model$params[setdiff(names(model$params), "n_components")]
    if (identical(method, "ridge") && !is.null(params$alpha)) {
      params$ridge_lambda <- params$alpha
      params$alpha <- NULL
    }
    # As in Core: random_state governs the models that draw; their own seed wins.
    if (method %in% c("bagging_pls", "random_subspace_pls") && is.null(params$seed))
      params$seed <- definition$random_state
    if (!length(params)) params <- list()
    nirs4all_n4m_method(method, params = params)
  } else
    do.call(nirs4all_pls, c(list(n_components = 2L),
      model$params[intersect(names(model$params),
        c("algo", "center_x", "scale_x", "center_y", "scale_y"))]))
  list(splitter = splitter, augmentations = augmentations,
       preprocessing = preprocessing,
       n_components = nirs4all_portable_components(model),
       learner = learner$spec)
}

#' Convert a portable JSON/YAML recipe into an R pipeline
#'
#' The bounded reader accepts native SNV, Savitzky-Golay, LSNV, RNV, area
#' normalization, detrend, train-fitted MSC/EMSC/SPA, feature-only branches merged
#' by concatenation, PLS regression, qualified affine n4m regressions (including
#' explicit per-feature GroupSparsePLS assignments and penalty) and
#' sparse PLS-DA classification. A closed prefix of native X-only training
#' augmentations is applied after splitting and never to prediction X or Y.
#' Splitters and component sweeps are refused because a single fitted pipeline
#' cannot represent an entire selection experiment.
#' @param source Definition accepted by [nirs4all_load_pipeline()].
#' @return An unfitted [nirs4all_pipeline()].
#' @export
nirs4all_portable_steps <- function(preprocessing) {
  lapply(preprocessing, function(step) {
    if (identical(step$type, "FeatureConcat"))
      return(nirs4all_concat(lapply(step$params$branches,
        nirs4all_portable_steps)))
    if (identical(step$type, "StandardNormalVariate")) {
      params <- step$params
      return(nirs4all_snv(params$ddof, params$with_mean, params$with_std))
    }
    if (identical(step$type, "SavitzkyGolay")) {
      params <- step$params
      mode <- c("mirror", "constant", "nearest", "wrap", "interp")[[params[[4L]] + 1L]]
      return(nirs4all_savgol(params[[1L]], params[[2L]], params[[3L]],
                             delta = 1, mode = mode, cval = params[[5L]]))
    }
    constructors <- list(
      LocalStandardNormalVariate = nirs4all_local_snv,
      RobustStandardNormalVariate = nirs4all_robust_snv,
      AreaNormalization = nirs4all_area_normalization,
      Detrend = nirs4all_detrend,
      MultiplicativeScatterCorrection = nirs4all_msc,
      ExtendedMultiplicativeScatterCorrection = nirs4all_emsc,
      SuccessiveProjectionsAlgorithm = nirs4all_spa,
      N4MSelector = nirs4all_portable_selector)
    constructor <- constructors[[step$type]]
    if (!is.null(constructor)) return(do.call(constructor, step$params))
    stop("unsupported portable preprocessing step", call. = FALSE)
  })
}

nirs4all_pipeline_from_portable <- function(source) {
  plan <- nirs4all_parse_execution_plan(source)
  if (!is.null(plan$splitter) || length(plan$n_components) != 1L)
    stop("a single fitted pipeline cannot include a splitter or component sweep",
         call. = FALSE)
  steps <- nirs4all_portable_steps(plan$preprocessing)
  spec <- plan$learner
  learner <- if (identical(spec$learner, "sparse_pls_da"))
    nirs4all_sparse_pls_da(plan$n_components[[1L]], spec$sparsity_lambda) else if (
      identical(spec$learner, "n4m_method"))
    nirs4all_n4m_method(spec$method, plan$n_components[[1L]], spec$params) else
    nirs4all_pls(plan$n_components[[1L]], algo = spec$algo,
      center_x = spec$center_x, scale_x = spec$scale_x,
      center_y = spec$center_y, scale_y = spec$scale_y)
  nirs4all_pipeline(steps, learner, augmentations = plan$augmentations)
}

#' Expand a bounded Python-style generator recipe into R pipelines
#'
#' No-fit operation. The complete original definition is sent to the Core
#' `portable-pipeline-expand` command, which owns the `_or_` / `_cartesian_`
#' structural generators (left-to-right product, first axis slowest), the
#' inclusive component ranges of each structural variant, the search bounds and
#' the refusals (modifiers, nested generators, splitters, unknown roots or
#' intents). R only builds one unfitted [nirs4all_pipeline()] per returned
#' concrete definition, in the owner's order, with
#' [nirs4all_pipeline_from_portable()]; it generates and enumerates nothing and
#' has no local fallback. Requires a `nirs4all-core-archive` build that provides
#' `portable-pipeline-expand` (no Methods library, no dataset, no fit). Pass the
#' resulting named list to [nirs4all_dag_cv_refit_predict()] for native CV/OOF
#' selection and refit.
#' @param source Definition accepted by [nirs4all_load_pipeline()].
#' @param core_cli Optional `nirs4all-core-archive` executable (or `""` for
#'   `NIRS4ALL_CORE_CLI`/`PATH`).
#' @return Named list (`variant_0001`, `variant_0002`, ...) of unfitted
#'   [nirs4all_pipeline()] variants.
#' @export
nirs4all_expand_portable_pipelines <- function(source, core_cli = NULL) {
  # Direct expansion forwards R lists without going through the reader.
  if (is.list(source)) .nirs4all_portable_check_keys(source)
  definition <- .nirs4all_portable_document(source)
  expanded <- .nirs4all_portable_owner_call("portable-pipeline-expand",
    list(schema_version = 1L, definition = definition), core_cli)
  if (!is.list(expanded) || !identical(expanded$schema_version, 1L) ||
      !is.list(expanded$definitions) || nirs4all_portable_named(expanded$definitions))
    stop("unsupported portable owner response schema or definitions", call. = FALSE)
  pipelines <- lapply(expanded$definitions, nirs4all_pipeline_from_portable)
  names(pipelines) <- sprintf("variant_%04d", seq_along(pipelines))
  pipelines
}

# Matrix of a dense dataset: a numeric matrix, a data frame of numeric columns,
# one list per row, or flat row-major values with rows and cols.
nirs4all_portable_dense_matrix <- function(X, rows, cols) {
  if (is.data.frame(X)) {
    if (!all(vapply(X, is.numeric, logical(1))))
      stop("dataset X must contain numeric columns only", call. = FALSE)
    return(as.matrix(X))
  }
  if (is.matrix(X)) return(X)
  if (is.list(X) && length(X) && all(lengths(X) > 1L | vapply(X, is.list, logical(1)))) {
    # unlist() drops null cells and rbind() recycles short rows.
    width <- length(X[[1L]])
    if (!all(vapply(X, function(row) length(row) == width && (is.numeric(row) ||
        (is.list(row) && all(vapply(row, function(cell)
          is.numeric(cell) && length(cell) == 1L, logical(1))))), logical(1))))
      stop("dataset X rows must hold the same number of numeric values", call. = FALSE)
    return(do.call(rbind, lapply(X, function(row)
      as.numeric(unlist(row, use.names = FALSE)))))
  }
  if (is.list(X)) {
    if (!all(vapply(X, function(cell) is.numeric(cell) && length(cell) == 1L, logical(1))))
      stop("flat X must hold numeric values only", call. = FALSE)
    X <- unlist(X, use.names = FALSE)
  }
  if (!is.numeric(X) || is.null(rows) || is.null(cols) || length(X) != rows * cols)
    stop("flat X requires matching rows and cols", call. = FALSE)
  matrix(as.numeric(X), as.integer(rows), as.integer(cols), byrow = TRUE)
}

# Members of the owner's dense dataset contract.
.nirs4all_portable_dense_fields <- c("X", "y", "rows", "cols", "n_samples", "n_features",
                                     "sample_ids", "axis", "metadata", "provenance")

nirs4all_portable_dataset <- function(dataset, classification = FALSE) {
  if (inherits(dataset, "nirs4all_dataset"))
    dataset <- list(X = dataset$X, y = dataset$y, sample_ids = dataset$sample_ids)
  if (!is.list(dataset) || is.null(dataset[["X"]]) || is.null(dataset[["y"]]))
    stop("dataset must contain X and y", call. = FALSE)
  unused <- !names(dataset) %in% .nirs4all_portable_dense_fields | duplicated(names(dataset))
  if (any(unused)) {
    warning("dataset field without effect: ",
            paste(dQuote(names(dataset)[unused], FALSE), collapse = ", "), call. = FALSE)
    dataset <- dataset[!unused]
  }
  numeric <- setdiff(names(dataset), "sample_ids")
  dataset[numeric] <- .nirs4all_numbers(unclass(dataset)[numeric], "dataset")
  X <- nirs4all_matrix(nirs4all_portable_dense_matrix(dataset[["X"]],
    nirs4all_portable_or(dataset[["rows"]], dataset[["n_samples"]]),
    nirs4all_portable_or(dataset[["cols"]], dataset[["n_features"]])))
  for (field in c("rows", "n_samples", "cols", "n_features")) {
    declared <- dataset[[field]]
    actual <- if (field %in% c("rows", "n_samples")) nrow(X) else ncol(X)
    if (!is.null(declared) && !isTRUE(declared == actual))
      stop("dataset ", field, " differs from X", call. = FALSE)
  }
  sample_ids <- dataset[["sample_ids"]]
  if (!is.null(sample_ids))
    sample_ids <- .nirs4all_id_strings(sample_ids, nrow(X), "dataset sample_ids")
  y <- dataset[["y"]]
  if (is.data.frame(y) || (is.matrix(y) && !classification)) {
    if (ncol(y) != 1L) stop("dataset y must hold one target", call. = FALSE)
    y <- if (is.data.frame(y)) y[[1L]] else stats::setNames(y[, 1L], rownames(y))
  }
  .nirs4all_check_row_names(X, sample_ids, "dataset X")
  .nirs4all_check_row_names(y, if (is.null(sample_ids)) rownames(X) else sample_ids, "dataset y")
  class_values <- NULL
  if (classification) {
    if (is.list(y)) y <- unlist(y, use.names = FALSE)
    if (is.numeric(y) && !is.factor(y) && !is.matrix(y) &&
        length(y) == nrow(X) && !anyNA(y) && all(is.finite(y))) {
      if (any(y != floor(y)))
        stop("classification dataset y holds decimal numbers, not classes; ",
             "give a factor, text or whole numbers", call. = FALSE)
      class_values <- sort(unique(y))
      y <- factor(y, levels = class_values)
    }
    if (is.character(y)) y <- factor(y)
    if (!is.factor(y) || is.ordered(y) || length(y) != nrow(X) ||
        anyNA(y) || nlevels(y) < 2L ||
        any(tabulate(as.integer(y), nbins = nlevels(y)) == 0L))
      stop("classification dataset y must contain at least two observed classes and align with X",
           call. = FALSE)
    if (is.null(class_values)) class_values <- levels(y)
  } else {
    if (is.list(y)) {
      # One value or one single-target row per sample; null cells stay visible.
      y <- lapply(y, function(cell) if (is.list(cell) && length(cell) == 1L) cell[[1L]] else cell)
      if (!all(vapply(y, function(cell) is.numeric(cell) && length(cell) == 1L, logical(1))))
        stop("dataset y must hold one numeric target value per row", call. = FALSE)
      y <- unlist(y, use.names = FALSE)
    }
    # as.numeric() on a factor would return its level codes.
    if (!is.numeric(y))
      stop("dataset y must be numeric for a regression recipe", call. = FALSE)
    y <- as.numeric(y)
    if (length(y) != nrow(X) || anyNA(y) || any(!is.finite(y)))
      stop("dataset y must be finite and row-aligned", call. = FALSE)
  }
  list(X = X, y = y, class_values = class_values, sample_ids = sample_ids)
}

#' Run a portable Python-style JSON/YAML pipeline on R data
#'
#' Core decides which steps, models and parameters a recipe may hold, and gives its
#' profile name before any execution. Linear
#' regression recipes (n4m preprocessing chain, PLS including `opls_nipals`, or
#' an affine n4m model, optional Kennard-Stone or SPXY holdout) and SparsePLS-DA
#' classification recipes are admitted, split, fitted, scored and selected by the
#' Core owner operation `portable-pipeline-run` (DAG single-holdout bank or its
#' training sibling, Methods kernels); R only serializes the complete original
#' document and dataset and projects the owner result. Classification sends
#' R's existing class codes as nonnegative integer ids on the dense `y` wire and
#' looks the returned ids up in its own class domain (`class_values`); accuracy,
#' winner and `unseen_validation_classes` come from the owner. There is no R
#' fallback for these profiles: a missing Core CLI or Methods library, or any
#' owner refusal, is an error. A regression feature branch
#' (`branch` + `merge: features` + terminal model, profile
#' `portable_feature_regression.v1`) is owner-executed on the DAG per-estimator
#' graph with a native feature join; its optional `feature_blocks` widths are
#' copied from the owner. A standalone regression `train_augmentation` prefix
#' and/or an MBPLS `block_sizes` / GroupSparsePLS `group_assignment` terminal take
#' the same profile and are sent unchanged (values, seeds and arrays as declared;
#' the owner resolves the augmenters, types the values and supplies the feature
#' axis inputs). A classifier with a feature branch or training augmentation
#' (`portable_feature_classification.v1`) and a branch with MBPLS / GroupSparsePLS
#' fit inputs (`portable_feature_regression.v1`, explicit arrays describing the
#' joined feature axis) take the same owner graph route. Qualification here is
#' limited to the named Linux/native profiles. Every declared profile is
#' owner-executed; combinations no owner
#' profile admits (augmentation with a branch) are refused by Core. There is no local runner.
#' Core 0.10 uses the preprocessing steps before the splitter to compute X
#' distances. Place the splitter first for raw X. SPXY also uses calibration
#' labels and requires one continuous regression target.
#' See `docs/PORTABLE_RUNNER_PROFILES.md`. Selection on the holdout is *not* an
#' independent test estimate; without a splitter the scope is `training`. For
#' general CV/OOF/refit use [nirs4all_dag_cv_refit_predict()].
#' @param source Definition accepted by [nirs4all_load_pipeline()].
#' @param dataset List with `X`, `y` and optional `rows`/`cols`, `sample_ids`,
#'   `axis`, `metadata` and `provenance` (any other field is ignored with a
#'   warning), a
#'   `nirs4all_dataset` from [nirs4all_from_formats()], or a record-backed
#'   `nirs4all_dataset()` (single finite source, owner projection; the owner
#'   refuses it by name for classification until Core carries IO class labels).
#' @param core_cli Optional `nirs4all-core-archive` executable. Defaults to the
#'   record-backed dataset's own CLI, `NIRS4ALL_CORE_CLI`, then `PATH`.
#' @param methods_library Optional absolute path of `libn4m`. Defaults to
#'   `N4M_LIB_PATH`, then `N4M_LIBRARY_PATH`.
#' @return Split indices (zero-based, owner order), per-variant predictions and
#'   RMSE or accuracy, the selected variant, targets, `evaluation`, and the
#'   declared `profile`; owner runs add `mode`, `identities` and `owner`.
#'   `identities$kind` is `"declared"` when the dataset gives `sample_ids`
#'   (unique strings or integers, one per row) and `"positional"` otherwise.
#'   [nirs4all_native_json()] returns the exact owner response.
#'   For a holdout, `splitter` records the design. Its optional
#'   `distance_prefix_length` counts preceding preprocessing steps.
#' @export
nirs4all_run_portable_pipeline <- function(source, dataset, core_cli = NULL,
                                           methods_library = NULL) {
  .nirs4all_portable_run_owner(nirs4all_load_pipeline(source), dataset, core_cli,
                               methods_library)
}

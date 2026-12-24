library(nirs4all)
source(if (file.exists("helpers/reference_models.R"))
  "helpers/reference_models.R" else "tests/helpers/reference_models.R", local = TRUE)

# Only the portable owner route needs Core; direct Methods checks stay active.
core_cli <- Sys.getenv("NIRS4ALL_CORE_CLI", "nirs4all-core-archive")
if (!nzchar(core_cli)) core_cli <- "nirs4all-core-archive"
if (!file.exists(core_cli)) core_cli <- unname(Sys.which(core_cli))
core_available <- nzchar(core_cli) && file.exists(core_cli) && !dir.exists(core_cli)
if (!core_available) {
  if (identical(Sys.getenv("NIRS4ALL_REQUIRE_CORE_PORTABLE"), "1"))
    stop("portable-n4m-preprocessing.R portable route requires nirs4all-core-archive")
  message("SKIP portable-n4m-preprocessing.R: Core-backed portable route requires ",
          "nirs4all-core-archive (NIRS4ALL_CORE_CLI or PATH); direct Methods checks still run")
}

X <- outer(seq_len(18L), seq_len(8L),
           function(i, j) 3 + sin(i * j / 7) + i * j / 50)
y <- 2 + X[, 2L] - 0.3 * X[, 5L]
train <- 1:12
validation <- 13:18
cases <- list(
  local_snv = list(class = "n4m.LSNV",
                   params = list(window = 5L, pad_mode = "constant",
                                 constant_value = 0.25)),
  robust_snv = list(class = "n4m.RNV",
                    params = list(with_center = FALSE, with_scale = TRUE,
                                  k = 1.7)),
  area = list(class = "n4m.AreaNormalization",
              params = list(method = "trapz")),
  detrend = list(class = "n4m.Detrend",
                 params = list(polyorder = 2L)),
  msc = list(class = "n4m.MSC"),
  emsc = list(class = "n4m.EMSC", params = list(degree = 2L)))
constructors <- list(local_snv = nirs4all_local_snv,
                     robust_snv = nirs4all_robust_snv,
                     area = nirs4all_area_normalization,
                     detrend = nirs4all_detrend,
                     msc = nirs4all_msc,
                     emsc = nirs4all_emsc)
mean_spectrum <- colMeans(X[train, , drop = FALSE])
references <- list(
  local_snv = function(X) ref_local_snv(X, 5L, 0.25),
  robust_snv = function(X) ref_robust_snv(X, 1.7, centred = FALSE),
  area = ref_trapezoid_area,
  detrend = function(X) ref_detrend(X, 2L),
  msc = function(X) ref_scatter_correction(X, mean_spectrum),
  emsc = function(X) ref_scatter_correction(X, mean_spectrum, 2L))
for (name in names(cases)) {
  operation <- cases[[name]]
  recipe <- list(pipeline = list(operation,
    list(model = list(class = "n4m.PLS",
                      params = list(n_components = 2L)))))
  step <- do.call(constructors[[name]],
                  if (is.null(operation$params)) list() else operation$params)
  manual <- nirs4all_pipeline(list(step), nirs4all_pls(2L))
  exported <- nirs4all_load_pipeline(nirs4all_export_pipeline(manual, "json"))
  exported_yaml <- nirs4all_load_pipeline(nirs4all_export_pipeline(manual, "yaml"))
  stopifnot(identical(exported$pipeline[[1L]]$class, operation$class),
            identical(nirs4all_pipeline_from_portable(exported)$steps[[1L]], step),
            identical(nirs4all_pipeline_from_portable(exported_yaml)$steps[[1L]], step))
  for (source in list(recipe,
                      as.character(jsonlite::toJSON(recipe, auto_unbox = TRUE)),
                      yaml::as.yaml(recipe))) {
    imported <- nirs4all_pipeline_from_portable(source)
    stopifnot(identical(imported$steps[[1L]], step))
    actual <- predict(nirs4all_fit(imported, X[train, , drop = FALSE], y[train]),
                      X[validation, , drop = FALSE])
    expected <- predict(nirs4all_fit(manual, X[train, , drop = FALSE], y[train]),
                        X[validation, , drop = FALSE])
    stopifnot(max(abs(actual - expected)) < 1e-12)
  }
  held_out <- recipe
  held_out$pipeline <- c(list(list(class = "n4m.KennardStone",
                                   params = list(test_size = 0.3))),
                         held_out$pipeline)
  if (core_available) evaluated <- nirs4all_run_portable_pipeline(held_out,
                                               list(X = X, y = y))
  split <- n4m::kennard_stone_split(X, test_size = 0.3, zero_based = TRUE)
  held_out_expected <- predict(nirs4all_fit(manual,
    X[split$train + 1L, , drop = FALSE], y[split$train + 1L]),
    X[split$test + 1L, , drop = FALSE])
  if (core_available)
    stopifnot(max(abs(evaluated$selected$predictions - held_out_expected)) < 1e-10)
  expected_train <- references[[name]](X[train, , drop = FALSE])
  expected_validation <- references[[name]](X[validation, , drop = FALSE])
  fitted <- nirs4all_fit(manual, X[train, , drop = FALSE], y[train])
  stopifnot(
    max(abs(nirs4all_preprocess(fitted, X[train, , drop = FALSE]) -
              expected_train)) < 1e-10,
    max(abs(nirs4all_preprocess(fitted, X[validation, , drop = FALSE]) -
              expected_validation)) < 1e-10,
    max(abs(predict(fitted, X[validation, , drop = FALSE]) -
              ref_pls_predict(expected_train, y[train], expected_validation, 2L))) <
      1e-8)
}

for (invalid in list(
  list(class = "n4m.LSNV", params = list(window = 4L)),
  list(class = "n4m.RNV", params = list(k = 0)),
  list(class = "n4m.AreaNormalization", params = list(method = "unknown")),
  list(class = "n4m.Detrend", params = list(polyorder = -1L)),
  list(class = "n4m.MSC", params = list(reference = c(1, 2))),
  list(class = "n4m.EMSC", params = list(degree = 0L)))) {
  recipe <- list(pipeline = list(invalid,
    list(model = list(class = "n4m.PLS", params = list(n_components = 2L)))))
  stopifnot(inherits(try(nirs4all_pipeline_from_portable(recipe), silent = TRUE),
                     "try-error"))
}

# Rust and JavaScript read YAML 1.2, where `no` is a text and not a boolean.
uncentred <- nirs4all_export_pipeline(nirs4all_pipeline(
  list(nirs4all_robust_snv(with_center = FALSE)), nirs4all_pls(2L)), "yaml")
stopifnot(grepl("with_center: false", uncentred, fixed = TRUE),
          grepl("with_scale: true", uncentred, fixed = TRUE))

library(nirs4all)
source(if (file.exists("helpers/reference_models.R"))
  "helpers/reference_models.R" else "tests/helpers/reference_models.R", local = TRUE)
source(if (file.exists("helpers/core_roles.R"))
  "helpers/core_roles.R" else "tests/helpers/core_roles.R", local = TRUE)

X <- outer(seq_len(37L), seq_len(12L), function(i, j)
  sin(i * j / 11) + cos(i / 3 + j / 7) + i * j / 170)
y <- 0.9 + 0.6 * X[, 3L] - 0.4 * X[, 9L]
train <- 1:28
held <- 29:37
source(if (file.exists("helpers/n4m_selector_cases.R"))
  "helpers/n4m_selector_cases.R" else "tests/helpers/n4m_selector_cases.R")
cases <- n4m_selector_cases()
fits <- list()
recipes <- list()

if (core_available) {
  for (method in names(cases)) {
    step <- nirs4all_n4m_selector(method, params = cases[[method]])
    pipeline <- nirs4all_pipeline(list(step), nirs4all_pls(1L))
    source_fit <- nirs4all_fit(pipeline, X[train, , drop = FALSE], y[train])
    fits[[method]] <- source_fit
    expected <- predict(source_fit, X[held, , drop = FALSE])
    columns <- sort(source_fit$step_states[[1L]])
    stopifnot(max(abs(expected - ref_pls_predict(X[train, columns, drop = FALSE],
      y[train], X[held, columns, drop = FALSE], 1L))) < 1e-8)
    for (format in c("json", "yaml")) {
      recipe <- nirs4all_export_pipeline(pipeline, format)
      if (identical(format, "json"))
        recipes[[method]] <- jsonlite::fromJSON(recipe, simplifyVector = FALSE)
      imported <- nirs4all_pipeline_from_portable(recipe)
      fit <- nirs4all_fit(imported, X[train, , drop = FALSE], y[train])
      stopifnot(isTRUE(all.equal(imported$steps, pipeline$steps)),
        identical(nirs4all_portable_class_names(nirs4all_load_pipeline(recipe)),
                  c("n4m.Selector", "n4m.PLS")),
        identical(fit$step_states, source_fit$step_states),
        identical(unname(nirs4all:::nirs4all_transform(
          X[held, , drop = FALSE], fit$steps, fit$step_states)),
          unname(X[held, sort(fit$step_states[[1L]]), drop = FALSE])),
        max(abs(predict(fit, X[held, , drop = FALSE]) - expected)) < 1e-10)
      if (identical(method, "selection.wvc_threshold")) {
        definition <- nirs4all_load_pipeline(recipe)
        stopifnot(is.list(definition$pipeline[[1L]]$params$method_params),
          identical(definition$pipeline[[1L]]$params$method_params$n_components, 2L),
          !is.null(names(definition$pipeline[[1L]]$params$method_params)))
      }
    }
  }

  branch <- nirs4all_pipeline(list(nirs4all_concat(list(
    native = list(nirs4all_n4m_selector("selection.wvc", 2L,
                                       list(top_k = 5L))),
    baseline = list(nirs4all_snv())))), nirs4all_pls(1L))
  for (format in c("json", "yaml")) {
    imported <- nirs4all_pipeline_from_portable(
      nirs4all_export_pipeline(branch, format))
    stopifnot(isTRUE(all.equal(imported$steps, branch$steps)),
      max(abs(predict(nirs4all_fit(imported,
        X[train, , drop = FALSE], y[train]), X[held, , drop = FALSE]) -
        predict(nirs4all_fit(branch,
        X[train, , drop = FALSE], y[train]), X[held, , drop = FALSE]))) < 1e-10)
  }

  base <- list(pipeline = list(
    list(class = "n4m.Selector", params = list(
      method = "selection.wvc", n_components = 2L,
      method_params = list(top_k = 5L))),
    list(model = list(class = "n4m.PLS", params = list(n_components = 1L)))))
  bad <- list(
    list(method = "ridge", n_components = 2L,
         method_params = list(top_k = 5L)),
    list(method = "selection.wvc", n_components = 2L,
         method_params = list()),
    list(method = "selection.wvc", n_components = 2L,
         method_params = list(top_k = 5L, unknown = 1L)),
    list(method = "selection.wvc", n_components = 2L,
         method_params = list(top_k = 5L, normalize = 0L)),
    list(method = "selection.wvc", n_components = "2",
         method_params = list(top_k = 5L)))
  for (params in bad) {
    candidate <- base
    candidate$pipeline[[1L]]$params <- params
    stopifnot(inherits(try(nirs4all_pipeline_from_portable(candidate),
                         silent = TRUE), "try-error"))
  }
}

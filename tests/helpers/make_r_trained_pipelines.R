# Write tests/fixtures/trained_pipelines.json: one recipe per envelope schema,
# preprocessing owner and native learner, with the training data, the envelope
# that R writes and its predictions. Run this script by hand when the envelope
# format changes, then add the Python-trained envelopes with
# make_python_trained_pipelines.py. The file is read by R and by Python tests.
#   Rscript tests/helpers/make_r_trained_pipelines.R tests/fixtures/trained_pipelines.json
library(nirs4all)

rows <- function(m) lapply(seq_len(nrow(m)), function(i) unname(as.numeric(m[i, ])))
dataset <- function(X, y, held)
  list(feature_names = colnames(X), train = X, y = y, held = held)
named <- function(X) {
  colnames(X) <- paste0("wl", seq_len(ncol(X)))
  X
}
narrow <- outer(1:24, 1:8, function(i, j) sin(i * j / 7) + i * j / 50)
selectable <- outer(1:37, 1:12, function(i, j)
  sin(i * j / 11) + cos(i / 3 + j / 7) + i * j / 170)
waves <- function(rows, columns) named(outer(seq_len(rows), seq_len(columns),
  function(s, b) sin(s * b / 9) + cos(s + b / 7) + s * b / 100))
target <- function(X) 1.3 + 0.7 * X[, 2L] - 0.4 * X[, 6L]
held_waves <- function(X) X[c(2L, 8L, 17L), ] + 0.031
flowers <- as.matrix(iris[, 1:4])
dimnames(flowers) <- list(NULL, colnames(flowers))
flower_rows <- as.vector(rbind(1:12, 51:62, 101:112))
flower_held <- as.vector(rbind(13:15, 63:65, 113:115))
datasets <- list(
  unnamed8 = dataset(narrow[1:17, ], (narrow[, 2L] - 0.3 * narrow[, 5L])[1:17],
                     narrow[18:24, ]),
  unnamed12 = dataset(selectable[1:28, ],
    (0.9 + 0.6 * selectable[, 3L] - 0.4 * selectable[, 9L])[1:28],
    selectable[29:37, ]),
  named12 = dataset(waves(21, 12), target(waves(21, 12)), held_waves(waves(21, 12))),
  named17 = dataset(waves(24, 17), target(waves(24, 17)), held_waves(waves(24, 17))),
  iris = dataset(flowers[flower_rows, ], iris$Species[flower_rows],
                 flowers[flower_held, ]))

snv <- nirs4all_snv()
msc <- nirs4all_msc()
emsc <- nirs4all_emsc(2L)
spa <- nirs4all_spa(profile = "auswahl_0_9", top_k = 5L, n_components = 2L)
wvc <- nirs4all_n4m_selector("selection.wvc", 2L, list(top_k = 5L))
intervals <- nirs4all_n4m_selector("selection.interval_select", 2L,
  list(interval_width = 3L, interval_step = 1L))
branches <- function(...) nirs4all_concat(list(...))
method <- function(name, ...) nirs4all_n4m_method(name, 2L, list(...))
pls <- nirs4all_pls(2L)
plsda <- nirs4all_sparse_pls_da(2L, 0.05)
bagging <- method("bagging_pls", n_estimators = 7L, seed = 13L)
subspace <- method("random_subspace_pls", n_estimators = 7L,
                   features_per_subspace = 5L, seed = 13L)
on <- function(data, learner, ...)
  list(dataset = data, pipeline = nirs4all_pipeline(list(...), learner))
cases <- list(
  pls = on("unnamed8", pls),
  pls_stateless = on("unnamed8", pls, snv, nirs4all_detrend(1L)),
  pls_stateful = on("unnamed8", pls, msc, emsc),
  pls_embedded = on("unnamed8", pls, snv, nirs4all_savgol(5L)),
  pls_branch = on("unnamed8", pls, branches(msc = list(msc), emsc = list(emsc))),
  plsda = on("iris", plsda),
  plsda_snv = on("iris", plsda, snv),
  plsda_msc = on("iris", plsda, msc),
  spa = on("unnamed12", pls, spa),
  spa_msc = on("unnamed12", pls, spa, msc),
  spa_branch = on("unnamed12", pls,
                  branches(selected = list(spa), baseline = list(snv))),
  selector = on("unnamed12", pls, wvc),
  selector_after_snv = on("unnamed12", pls, snv, intervals),
  selector_branch = on("unnamed12", pls,
                       branches(native = list(wvc), baseline = list(snv))),
  bagging_pls = on("named12", bagging),
  random_subspace_pls = on("named12", subspace),
  boosting_pls = on("named12",
    method("boosting_pls", n_estimators = 7L, learning_rate = 0.3)),
  continuum_regression = on("named12", method("continuum_regression", alpha = 0.5)),
  n_pls = on("named12", method("n_pls", mode_j = 3L, mode_k = 4L)),
  mb_pls = on("named12", method("mb_pls", block_sizes = c(3L, 4L, 5L))),
  msc_fused_sparse_pls = on("named12", method("fused_sparse_pls"), msc),
  emsc_bagging_pls = on("named12", bagging, emsc),
  spa_bagging_pls = on("named12", bagging, spa),
  selector_random_subspace_pls = on("named12", subspace, wvc),
  branch_ridge = on("named12", method("ridge"),
                    branches(baseline = list(snv), native = list(msc))),
  branch_n_pls = on("named12", method("n_pls", mode_j = 3L, mode_k = 8L),
                    branches(baseline = list(snv), native = list(msc))),
  native_preprocessing = on("named17", method("ridge_pls"), snv, msc,
                            nirs4all_savgol(7L, 2L, 1L)))
for (name in c("ridge", "ridge_pls", "robust_pls", "cppls", "sparse_simpls",
               "ecr", "mir_pls", "fused_sparse_pls"))
  cases[[name]] <- on("named12", method(name))
cases$native_augmentation <- list(dataset = "named17", pipeline = nirs4all_pipeline(
  list(snv, msc), pls, augmentations = list(
    nirs4all_native_augmentation("gaussian_noise", 0.03, seed = 42))))

written <- lapply(cases, function(case) {
  data <- datasets[[case$dataset]]
  owner <- if (case$dataset == "named17") "native_n4mp" else "legacy"
  fitted <- if (owner == "native_n4mp")
    nirs4all_fit(case$pipeline, data$train, data$y, preprocessing = owner) else
    nirs4all_fit(case$pipeline, data$train, data$y)
  predictions <- predict(fitted, data$held)
  list(dataset = case$dataset, preprocessing = owner,
       recipe = jsonlite::fromJSON(nirs4all_export_pipeline(case$pipeline),
                                   simplifyVector = FALSE),
       r = list(envelope = jsonlite::fromJSON(
         nirs4all_export_trained_pipeline(fitted), simplifyVector = FALSE),
         predictions = if (is.factor(predictions)) as.character(predictions) else
           as.numeric(predictions)))
})
document <- list(
  about = paste("Trained pipeline envelopes written by R and by Python from the same",
                "recipes and data. Written by tests/helpers/make_r_trained_pipelines.R",
                "and make_python_trained_pipelines.py of nirs4all-r."),
  written_by = list(r = list(
    nirs4all = as.character(utils::packageVersion("nirs4all")),
    n4m = as.character(utils::packageVersion("n4m")))),
  datasets = lapply(datasets, function(data) list(
    feature_names = data$feature_names, train = rows(data$train),
    y = if (is.factor(data$y)) as.character(data$y) else unname(data$y),
    held = rows(data$held))),
  cases = written)
writeLines(as.character(jsonlite::toJSON(document, auto_unbox = TRUE, null = "null",
                                         digits = I(17))), commandArgs(TRUE)[[1L]])

# Names take the order of their bytes, as in Python, whatever the locale of the session.
library(nirs4all)
previous <- Sys.getlocale("LC_COLLATE")
invisible(suppressWarnings(Sys.setlocale("LC_COLLATE", "C.UTF-8")))
if (capabilities("ICU")) icuSetCollate(locale = "en_US")
cat("sort() of this session:", sort(c("a", "B", "c", "D")), "\n")

X <- outer(seq_len(12L), seq_len(4L), function(i, j) sin(i * j / 7) + i * j / 50)
rownames(X) <- c("s10", "s2", "S1", "Eta", "eta", "Zeta", "alpha", "_b", "s-3", "s3", "T1", "t2")
classes <- rep(c("low", "High", "\u00e9lev\u00e9"), 4L)
learner <- nirs4all_controller(
  fit = function(X, y, ...) levels(y), predict = function(state, X) factor(rep(state[[1L]], nrow(X)), levels = state),
  name = "first class", task = "classification")
fitted <- nirs4all_fit(nirs4all_pipeline(learner = learner), X, classes)
stopifnot(identical(levels(predict(fitted, X)), c("High", "low", "\u00e9lev\u00e9")))

cli <- Sys.getenv("NIRS4ALL_DAGML_CLI")
if (!nzchar(cli)) cli <- Sys.which("dag-ml-cli")
if (nzchar(cli) && file.exists(cli) && requireNamespace("dagml", quietly = TRUE)) {
  outcome <- nirs4all_dag_cv_refit_predict(
    nirs4all_pipeline(learner = nirs4all_pls(1L)), X, X[, 2L], folds = 2L,
    group_ids = rep(c("a", "B", "c", "D"), 3L), cli = cli)
  fold_set <- jsonlite::fromJSON(file.path(outcome$workdir, "dsl.json"),
                                 simplifyVector = FALSE)$split_invocation$fold_set
  # The groups B, D, a, c go to folds 1, 2, 1, 2: rows 1, 2, 5, 6, 9 and 10 validate the first one.
  stopifnot(
    identical(unlist(fold_set$folds[[1L]]$validation_sample_ids),
              c("Zeta", "eta", "s-3", "s10", "s2", "s3")),
    identical(unlist(fold_set$sample_ids),
              c("Eta", "S1", "T1", "Zeta", "_b", "alpha", "eta", "s-3", "s10", "s2", "s3", "t2")))
  message("order of names in the DAG route passed")
}
if (capabilities("ICU")) icuSetCollate(locale = "default")
invisible(Sys.setlocale("LC_COLLATE", previous))

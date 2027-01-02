# Guide of nirs4all for R

- [Install, and a first model](../README.md)
- [The words of a recipe](../../core/docs/native_pipeline_contract.md)
- [What a run guarantees](../../core/docs/SCIENTIFIC_GUARANTEES.md):
  the rows of each fit, the out-of-fold predictions and the choice of the best variant
- [The same function in each language](../../core/docs/SDK_API_PARITY.md)
- [Coding agent instructions](../../AGENT_OPERATIONS.md) and [CRAN](CRAN.md)

## Functions

| Task | Functions |
| --- | --- |
| Train | `nirs4all_run()`, `nirs4all_session()`, `nirs4all_retrain()` |
| Describe the data | `nirs4all_dataset()` |
| Write a recipe | `nirs4all_operator()`, `nirs4all_controller()`, `nirs4all_recipes()`, `nirs4all_torch()`, `nirs4all_trained()` |
| See its columns after each step | `nirs4all_pipeline_columns()` |
| See its variants | `nirs4all_generate()`, `nirs4all_expand_recipe()`, `nirs4all_generate_variants()`, `nirs4all_get_keyword_registry()` |
| Compare preprocessings | `nirs4all_compare_preprocessings(raw, preprocessed)` |
| Read the results | `result$best`, `result$models`, `model$score()`, `model$predictions()`, `$chart()`: see `?nirs4all_results`, `?nirs4all_models` |
| Score the predictions of another program | `nirs4all_predictions()`, `result$add()` |
| Draw a dataset or an explanation | `nirs4all_chart()` |
| Use a model | `nirs4all_predict()`, `nirs4all_transform()`, `nirs4all_export()`, `nirs4all_load_model()`, `nirs4all_inspect_n4a()` |
| Understand it | `nirs4all_explain()`, `nirs4all_trained_on()`, `nirs4all_training_columns()` |
| Intervals | `nirs4all_calibrate()`, `nirs4all_predict_calibrated()`, `nirs4all_conformal_metrics()` |
| Robustness | `nirs4all_robustness()`, `nirs4all_robustness_report()`, `nirs4all_change_spectra()` |
| Keep the work | `result$save()`, `nirs4all_open_results()`, `nirs4all_create_workspace()`, `nirs4all_open_workspace()`, `nirs4all_import_workspace()`, `nirs4all_workspace()` |
| Another command of Core | `nirs4all_command()` |

## Data

Use a list for a selector. The dataset is always the first argument. An edit gives back a dataset.

```r
d <- nirs4all_dataset(matrix(1:8, 4), c(5, 6, 7, 8), sample_ids = letters[1:4])
d <- nirs4all_set_tag(d, "checked", c("a", "b"), TRUE)
nirs4all_rows(d, list(partition = "train"))
nirs4all_x_rows(d, c("b", "a"))
```

See Core's `conformance/api.yaml` for the order of the arguments and their defaults.

`nirs4all_run()` and `nirs4all_predict()` take `list(X = X, y = y)` with the arguments of `nirs4all_dataset()`.
`X` has one row for each spectrum. Its column names are the names of the bands: new rows with names
may have their columns in another order, and a missing band is an error. `NA` is a missing value.
A factor, text or a logical vector in `y` is a class, and a number is a measured value.

```r
library(nirs4all)
set.seed(2)
X <- matrix(rnorm(36 * 4), 36, dimnames = list(NULL, c("1100", "1102", "1104", "1106")))
y <- 10 + X[, 2] + rnorm(36, sd = 0.1)
plots <- data.frame(plant = rep(1:12, each = 3), site = rep(c("north", "south"), 18), day = as.Date("2026-05-01") + 0:35)

# The three scans of a plant stay in the same fold.
data <- nirs4all_dataset(X, y, sample_ids = sprintf("scan%02d", 1:36), metadata = plots, repetition = "plant")
folds <- list(split = "kfold", params = list(n_splits = 3))
result <- nirs4all_run(list(folds, list(model = nirs4all_operator("stats::lm"))), data)
nirs4all_predict(result, X[1:2, 4:1])

# One prediction for each plant: the mean of its three scans.
plants <- result$best$average_scans(by = "plant")
plants$score("cv.rmse")
plants$chart("measured_predicted", tempfile(fileext = ".png"))
```

New rows with measured values give their score: `result$predict(new)$score("rmse")`, or later
`predictions$with_measured(values)`. Positions and source numbers count from one, as in R.

Files are datasets too: `nirs4all_dataset("spectra.jdx", target = "protein")`, a folder with files such as `Xtrain.csv` and
`Ytrain.csv`, a configuration `"corn.yaml"`, or the same as a list, `list(train_x = "X.csv", train_y = "y.csv")`. Core reads
them as for every language, also NumPy and MATLAB files: `list(train_x = "corn.mat", train_x_params = list(variable = "X"))`.

## Folds

`list(split = "kfold", params = list(n_splits = 5, shuffle = TRUE))` works without any package. The other words are
`stratified_kfold`, `group_kfold`, `leave_one_out`, `leave_one_group_out` and `shuffle_split`. The rows of a group and the scans of a
sample stay together. A seed is `random_state`, or the one of the run. See
[Datasets and folds](../../core/docs/datasets_and_folds.md).

## Your own operators

A model has `fit` and `predict`. For a classifier, `predict_proba` can give a matrix whose columns
are named after the levels of the target. A transformation has `transform`, with `fit` if it learns
from the rows. It can also make training copies under `sample_augmentation`.

Name `weights`, `seed` or `axis` in the arguments of `fit` to receive them. The axis has `unit` and
`values` or is `NULL` when unknown. A fit, transformation or prediction can ask for `sample_ids`,
`groups` or `metadata` for its own rows. For example, `predict = function(model, X, metadata)
model + as.numeric(metadata$offset)` reads the offsets of the new samples.

To search the parameters of your controller, write a function in your package that returns it
and name the function in the recipe.

```r
centre <- nirs4all_controller(fit = function(X, y) colMeans(X), transform = function(model, X) sweep(X, 2, model))
ridge <- nirs4all_controller(
  fit = function(X, y, weights) solve(crossprod(X, X * weights) + diag(ncol(X)), crossprod(X, y * weights)),
  predict = function(model, X) X %*% model)
data <- nirs4all_dataset(X, y, metadata = data.frame(w = rep(1:2, 18)))
folds <- list(split = "n4m:splitters.spxy_fold", params = list(n_splits = 3))
recipe <- list(folds, list(preprocessing = centre), list(model = ridge, fit_inputs = list(sample_weight = "w")))
nirs4all_run(recipe, data)
```

A filter has `keep`, which says for each row whether it stays, and `split` gives the folds:

```r
dry <- nirs4all_controller(keep = function(metadata) metadata$w == 1)
thirds <- nirs4all_controller(split = function(X) split(seq_len(nrow(X)), rep(1:3, length.out = nrow(X))))
nirs4all_run(list(list(exclude = dry), thirds, list(model = nirs4all_operator("stats::lm"))), data)
```

A model that holds a pointer to memory of another library must give its bytes, as `nirs4all_torch()` does: the
fitted model is saved by R, and read in another process.

## Other languages

Core starts a new R process for each run. A recipe with R models runs from Python, JavaScript, Octave or the command line
when `NIRS4ALL_HOST_R` has the path of `Rscript`. An R recipe can hold operators of Python
in the same way, as `python:sklearn.linear_model.Ridge`, with `NIRS4ALL_HOST_PYTHON`. See
[host programs](../../core/docs/host_programs.md).

## Limits

- `nirs4all_retrain()` trains the whole recipe again or fits a new last model. It cannot continue from fitted weights.
- The [portable neural regression profile](../README.md#predict-with-a-shared-neural-pipeline) supports prediction from an existing `.n4a` archive. Export the graph with the Python SDK or another supported writer.
- The model files with R operators need R to predict. Those that have only operators of Methods do not.

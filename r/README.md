# nirs4all for R

[Guide](docs/README.md) · [What changed in 0.12.1](NEWS.md) · [Contributing](CONTRIBUTING.md) · [Coding agent instructions](../AGENT_OPERATIONS.md)

`nirs4all` trains, compares and uses pipelines for near-infrared spectroscopy. This package is the R
form of the same functions as in Python, JavaScript and Octave. The program of
[Core](../core/README.md) reads the recipe, makes the folds, chooses the
best variant, computes the scores and writes the files. R gives it the data and runs the models of your R packages.

## Install

```r
install.packages("nirs4all", repos = c("https://gbeurier.r-universe.dev", "https://cloud.r-project.org"))
```

The package needs two runtime components:

- the program `nirs4all-core-archive`, on the `PATH` or named by `NIRS4ALL_CORE_CLI`. For the released Core CLI:
  `cargo install nirs4all --version '~0.11' --locked --bin nirs4all-core-archive`;
- the library `libn4m` of [nirs4all-methods](https://github.com/GBeurier/nirs4all-methods), named by
  `N4M_LIBRARY_PATH`. The Python package `nirs4all-methods` holds it in `n4m/lib`.

To test against Core from the same checkout, run `cargo build --manifest-path core/Cargo.toml --locked -p nirs4all --bin nirs4all-core-archive` from the repository root and set `NIRS4ALL_CORE_CLI` to the absolute path to `core/target/debug/nirs4all-core-archive` (or to the binary under your configured Cargo target directory).

## Predict with a shared neural pipeline

Install the program of Core, which reads ONNX models.

```sh
cargo install nirs4all --version '~0.12.0' --locked --bin nirs4all-core-archive
```

Set `ORT_DYLIB_PATH` to the absolute path of a trusted ONNX Runtime CPU library.
The following call reads a fitted dense regression pipeline with five
inputs and an embedded preprocessing step. Use the actual labels and scale
declared by the producer and place the supplied archive at `pipeline.n4a`.

```r requires-archive
library(nirs4all)
X <- matrix(1 + c(-1, 0, 1, 2, -2) * 1e-9, nrow = 1)
rows <- list(profile = "onnx-neural-regression@1", X = X,
             feature_names = letters[1:5], sample_ids = "sample-1",
             input_representation = "raw")
prediction <- nirs4all_predict("pipeline.n4a", rows)
as.data.frame(prediction)
```

The feature order must match the archive. No Python or PyTorch process
runs during prediction. This profile does not support retraining.

## A first model

```r
library(nirs4all)
set.seed(1)
X <- matrix(rnorm(40 * 6), 40, dimnames = list(NULL, seq(1100, 1200, 20)))
y <- X[, 1] - 0.5 * X[, 3] + rnorm(40, sd = 0.1)

recipe <- list(
  nirs4all_operator("n4m:preprocessing.scaling.standard_scale"),
  list(split = "n4m:splitters.spxy_fold", params = list(n_splits = 4)),
  list(model = nirs4all_operator("n4m:models.pls.pls_regression", n_components = 3)))

result <- nirs4all_run(recipe, list(X = X, y = y))
result
result$best$score("cv.rmse")
result$best$steps

result$export("model.n4a")
nirs4all_predict("model.n4a", X[1:3, ])$predicted
```

Python, JavaScript, Octave and the command line read `model.n4a` too. By default it holds the model and its scores, without
your samples: `contents` adds the rest. `result$save("results")` keeps everything in a folder, and
`nirs4all_open_results("results")` opens it. Without either, a run goes when R closes.
`nirs4all_set_active_workspace("workspace")`, or `workspace_path = "workspace"` in a call, keeps the runs in this folder.

In a chart step, `$chart()` or `nirs4all_chart()`, `renderer` takes a name such as `"r:mypackage::draw"` or a function of one chart description that returns a ggplot or `list(format = "svg", content = text)`.

## Read the results

A result has models, and a model has scores and predictions. Each object shows its fields and methods with `names()`.

```r
models <- result$models$sort("cv.rmse")       # also $filter(name = "PLS*") and $top(5)
models$table(columns = c("name", "cv.rmse", "cv.r2"))
best <- models[[1]]
best$folds()

rows <- best$predictions("cv")
head(as.data.frame(rows))
rows$filter(sample_ids = rows$sample_ids[1:10])$score("rmse")

# A metric of your own, here or as `selection` of nirs4all_run().
best$score(function(measured, predicted) max(abs(measured - predicted)), "cv")
best$chart("measured_predicted", tempfile(fileext = ".png"))
```

The predictions of another program have the same scores and charts, alone or beside the models of a run.

```r
other <- nirs4all_predictions(y + 0.2, rows$sample_ids, measured = y)
other$score("rmse")
result$add(nirs4all_predictions(y + 0.2, rows$sample_ids), name = "laboratory", partition = "cv")$models
```

`?nirs4all_models` and `?nirs4all_predictions` list everything that they answer.

## Read data and choose the folds

`nirs4all_dataset()` takes a matrix, a file, a folder or a configuration. The folds have names that every language knows:
`kfold`, `stratified_kfold`, `group_kfold`, `leave_one_out`, `leave_one_group_out` and `shuffle_split`.

```r
file <- tempfile(fileext = ".csv")
write.csv(data.frame(X, protein = y, check.names = FALSE), file, row.names = FALSE)
corn <- nirs4all_dataset(file, target = "protein")
corn

data <- nirs4all_dataset(X, y, metadata = list(plot = rep(1:20, each = 2)), groups = "plot")
by_plot <- nirs4all_run(list(list(split = "group_kfold", params = list(n_splits = 4)),
  list(model = nirs4all_operator("n4m:models.pls.pls_regression", n_components = 2))), data)
by_plot$models$summary(each = "name")
```

## Compare variants and search parameters

```r
folds <- list(split = "n4m:splitters.spxy_fold", params = list(n_splits = 4))
pls <- nirs4all_operator("n4m:models.pls.pls_regression", n_components = 1)

# Every number of components from 1 to 4.
compared <- nirs4all_run(list(folds, list(`_range_` = c(1, 4), param = "n_components", model = pls)), list(X = X, y = y))
compared$models$top(2)

# Ten trials of the penalty of a ridge.
found <- nirs4all_run(list(folds, list(model = nirs4all_operator("n4m:models.regularized.ridge", alpha = 1))), list(X = X, y = y),
  tuning = list(n_trials = 10, seed = 3, space = list(model.alpha = list(type = "float", low = 0.01, high = 10, log = TRUE))))
found$searches
```

A trial scores each fold and takes the mean. To continue a search, use the same
`storage` file and set `resume = TRUE` in `tuning`. In the report from
`nirs4all_robustness`, the reference and each scenario include `sample_ids`,
`point_predictions` and `intervals`.

## Models of R packages, and your functions

A step can name a function of an R package. `?nirs4all_operator` lists those that learn: `stats::lm`,
`pls::plsr`, `mixOmics::pls`, `ranger::ranger`, `glmnet::glmnet`, `xgboost::xgb.train`, any learner of
`mlr3` and any model of `parsnip`.

```r
forest <- nirs4all_operator("ranger::ranger", num.trees = 50)
nirs4all_run(list(folds, list(model = forest)), list(X = X, y = y), random_state = 7)
```

Your own model is two functions. Core calls them for each fold, with the rows of this fold only.

```r
ridge <- nirs4all_controller(
  fit = function(X, y) solve(crossprod(X) + diag(ncol(X)), crossprod(X, y)),
  predict = function(model, X) X %*% model)
own <- nirs4all_run(list(folds, list(model = ridge)), list(X = X, y = y))
own$export("own.n4a")
nirs4all_predict("own.n4a", X[1:3, ])$predicted
```

The file keeps the fitted model as R bytes, which another R process reads with the same packages installed.
Open only a file that you trust.

Your filter and your folds are functions too: `nirs4all_controller(keep = )` under `exclude`, and
`nirs4all_controller(split = )` under `split`.

## Classes, intervals and explanations

```r
site <- factor(ifelse(y > 0, "high", "low"))
classes <- nirs4all_run(list(folds, list(model = nirs4all_operator("ranger::ranger", num.trees = 50))), list(X = X, y = site))
nirs4all_predict(classes, X[1:3, ])

# Calibrate on rows that the model has never seen, with their own names.
X_new <- matrix(rnorm(20 * 6), 20, dimnames = list(NULL, colnames(X)))
y_new <- X_new[, 1] - 0.5 * X_new[, 3] + rnorm(20, sd = 0.1)
calibration <- nirs4all_calibrate("model.n4a", list(X = X_new, y = y_new, sample_ids = 101:120), coverages = 0.8)
nirs4all_predict_calibrated(calibration, nirs4all_predict("model.n4a", X[1:3, ]))$intervals

nirs4all_explain(result, X[1:3, ])$attributions[[1]]
nirs4all_explain(result, X, method = "coefficients")$values
```

For one native regressor, `coefficients`, `selectivity_ratio` and (for PLS) `vip` give one value per
feature or group. Use `spectral` to plot them. Affine slopes refer to measured bands. The other
profiles use model inputs and keep the wavelength axis only if every step preserves column positions.
With non-affine preprocessing, `coefficients` gives standardized slopes.

## Versions

Version 0.12 works with the series 0.11 of Core and 1.11 of Methods. A new series of one of them is a decision written in [NEWS](NEWS.md). See the
[version policy](https://github.com/GBeurier/nirs4all-ecosystem/blob/main/docs/contracts/release/VERSION_CONSTRAINTS.md) and the [R release instructions](docs/RELEASE.md).

## License

`CeCILL-2.1 OR AGPL-3.0-or-later`, as you choose, with an optional commercial license
(<nirs4all-admin@cirad.fr>). See [LICENSING.md](LICENSING.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Shared names

Core lists the functions, arguments and defaults in [its API table](../core/conformance/api.yaml). Use snake_case for options and result fields.
A selector holds all conditions. A metadata column can therefore have the same name as an option.
For example, name the rows, then select only the original training rows.

```r
data <- nirs4all_dataset(X, y, sample_ids = paste0("scan", seq_along(y)))
# Use the same selector in nirs4all_calibrate and nirs4all_robustness with selector = list(...).
selected <- nirs4all_rows(data, list(partition = "train"), FALSE)
result <- nirs4all_run(recipe, data, random_state = 7)
scores <- result$predict(X)$with_measured(y)$scores()
```

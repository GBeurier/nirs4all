# Analyzing Results

This page shows how to read the errors, choose a model and look at its predictions.

```python
import nirs4all
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

pipeline = [
    {"_or_": [roles.SNV(), roles.Detrend()]},                         # two corrections to compare
    KFold(5, shuffle=True, random_state=1),
    {"model": PLSRegression(), "_grid_": {"n_components": [2, 4, 6]}},
]
result = nirs4all.run(pipeline, "sample_data/regression.yaml", random_state=1)
```

## Read the scores

```python
best = result.best                        # the model that the run chose
print(best.name, best.preprocessings, best.params)

best.score("cv.rmse")                     # the error of the cross-validation, which chose this model
best.score("test.rmse")                   # the error of the refit on the test samples
best.scores()                             # all the scores
print(result.text())                      # a summary to read
```

A score that does not exist is `nan`, with a warning that says why. `test.rmse` for example needs test rows.
{doc}`understanding_predictions` explains the names.

## The table of models

```python
result.models.table()                                                        # one line for each model
result.models.table(columns=["name", "preprocessings", "params.n_components", "cv.rmse", "cv.r2", "test.rmse"])
result.models.report()                                                       # RMSECV, RMSEP and the other usual columns
```

Tables are DataFrames of pandas.

`filter`, `sort` and `top` select models. They apply in the order that you write them.

```python
models = result.models
models.sort("cv.r2").table()                                   # the best first
models.top(3)                                                  # the three best, by the score that chose
models.filter(preprocessings="*SNV*").top(1)[0].score()
models.filter(params={"n_components": {"max": 4}}).table()     # limits: min, max, or both
models.filter(scores={"cv.r2": {"min": 0.5}}).table()
for model in models.top(3):
    print(model.name, model.params["n_components"], model.score("cv.rmse"))
```

| Condition | It keeps |
| --- | --- |
| `name="PLSRegression"` | The models with this value |
| `dataset=["corn", "wheat"]` | The models with one of these values |
| `preprocessings="SNV*"` | The values that follow the pattern |
| `n_features={"max": 200}` | The values between limits |
| `branch=None` | The models without a branch |

`model.id` names a model. `result.models.get(model.id)` finds it again, also after you reopen the results.

## Choose with the cross-validation, never with the test

Use `cv` scores to choose a recipe, and read the `test` score once, for the model that you chose.

```python
chosen = result.models.sort("cv.rmse")[0]
print(chosen.score("test.rmse"))          # the error to report
```

If you take the model with the smallest `test.rmse`, the test samples took part in the choice. Their error is then too small,
and you have no data left to measure the real one. The score `cv` of the best model of a large comparison is also a little
too good, for the same reason.

## Look at each sample

```python
rows = result.best.predictions("cv")      # without a name: the predictions that chose the model
rows.table()                              # sample, fold, measured, predicted, residual
rows.residuals                            # predicted minus measured

worst = result.models.sample_errors()     # one line for each sample, over all the models
worst.sort_values("mean_absolute", ascending=False).head()
```

A sample that every model predicts badly often has a wrong reference value or an unusual spectrum. Look at it before you
change the models. {doc}`/user_guide/data/sample_filtering` explains how to leave a sample out.

To keep some rows only, give their names, a fold, a group or a metadata column:

```python
rows.filter(fold="fold0").score("rmse")
rows.filter(sample_ids=rows.sample_ids[:10]).table()
```

## Errors by sample, when a sample has several scans

Declare which scans belong to one sample. nirs4all then keeps them in one fold.

```python
from nirs4all.data import DatasetConfigs

scans = DatasetConfigs("path/to/data", repetition="sample_id")
repeated = nirs4all.run([KFold(3), PLSRegression(5)], scans, random_state=1)

repeated.best.score_on(unit="scan").score("cv.rmse")        # each scan counts
repeated.best.average_scans().score("cv.rmse")              # one mean prediction for each sample

per_sample = repeated.best.predictions("cv").average_scans()
per_sample.table()                                          # one line for each sample, with its number of scans
```

Say in your report which one you give. The error by sample is usually smaller, because the mean of several scans has less
noise. `average_scans(method="median")` takes the median, and `exclude_outliers=True` leaves out a scan that is far from
the others of its sample. Classes vote.

For scans that the dataset does not declare, name the metadata column: `average_scans(by="sample_id")`. If their scans were
spread over several folds, the scores of the cross-validation are too good. Run again with `repetition`.

## Several targets

```python
import numpy as np

two_targets = nirs4all.run([KFold(3), PLSRegression(5)], (X_train, np.column_stack([y_train, 2 * y_train + 1])), random_state=1)
two_targets.best.scores(each="target")                       # the scores of each target

name = two_targets.best.targets[0]["name"]
two_targets.models.score_on(target=name).sort("cv.rmse").table()
```

Targets have different units, so their errors cannot be added. With several targets, a run chooses by `rmse_scaled`: the
RMSE of each target divided by the standard deviation of its measured values, then the mean.

## Classes

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

classifier = nirs4all.run([StratifiedKFold(3), LogisticRegression(max_iter=1000)], "classes", random_state=1)
classifier.best.score("cv.balanced_accuracy")
classifier.best.scores(each="class")                         # precision, recall and the others for each class

rows = classifier.best.predictions("cv")
rows.predicted                                               # the classes
rows.probabilities                                           # one column for each class of rows.classes
classifier.best.chart("confusion_matrix", file="confusion.svg")
```

## Draw

```python
result.best.chart("measured_predicted", file="measured_predicted.svg")
result.best.chart("residuals", file="residuals.png")
result.models.chart("score_heatmap", x="params.n_components", y="preprocessings", file="heatmap.svg")
```

{doc}`/user_guide/visualization/prediction_charts` shows every chart with its options.

## Write a table in a file

The end of the name gives the format: `csv`, `parquet`, `md`, `tex`, `html` or `json`.

```python
result.models.save("models.csv")
result.models.save("report.tex", what="report", caption="Calibration of the protein content", digits=3)
result.best.predictions("test").save("test_predictions.csv")
```

## Several datasets

```python
several = nirs4all.run([KFold(3), PLSRegression(5)], ["sample_data/regression.yaml", "path/to/data"], random_state=1)
several.datasets                                             # one line for each dataset, with its best model
several.models.top(1, each="dataset").table()
several.models.summary(each="name")                          # mean and spread of the scores over the datasets
```

An error has the unit of its target. A ranking over several datasets is refused unless you ask for one for each dataset, with
`each="dataset"`. `consensus` ranks recipes over datasets: see {doc}`compare_models`.

## What failed

```python
result.failures         # the models that failed, at which step and why
result.warnings         # what nirs4all says about the run
result.notices          # what nirs4all set because the recipe did not
```

## See Also

- {doc}`compare_models` - Is the difference between two models real?
- {doc}`custom_metrics` - Your own score
- {doc}`/reference/predictions_api` - Every field and method

```{seealso}
- [U02: Basic Regression](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U02_basic_regression.py)
- [U04: Visualization](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U04_visualization.py)
```

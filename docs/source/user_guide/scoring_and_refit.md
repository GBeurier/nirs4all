# Scores, Cross-Validation and Refit

This page explains how nirs4all measures the error of a recipe, what each score means, and how the final model is made.

For the rows that each step may use, see
[Scientific guarantees of a run](https://github.com/GBeurier/nirs4all/blob/main/core/docs/SCIENTIFIC_GUARANTEES.md).

## The Two Phases of a Run

1. **Cross-validation.** Each recipe learns on a part of the training rows and predicts the others. Each training row is
   predicted by a model that did not see it. These predictions choose the best recipe.
2. **Refit.** The best recipe learns again, on **all** the training rows. This model predicts the test rows, and it is the one that
   you use.

```
Cross-validation, for each recipe
  for each fold:  learn on the training rows of the fold
                  predict the rows that the fold leaves out
  all the folds together  ->  cv.rmse, the RMSECV

Refit, for the recipe that was chosen
  learn on all the training rows
  predict the test rows   ->  test.rmse, the RMSEP
```

```python
import nirs4all

result = nirs4all.run(pipeline, dataset, random_state=1)
result.best.score("cv.rmse")       # RMSECV, which chose the model
result.best.score("test.rmse")     # RMSEP of the refit
```

## Names of the Scores

A score is written `partition.metric`. A word after the partition says how the folds are put together.

| Score | How it is computed |
| --- | --- |
| `cv.rmse` | One RMSE over the cross-validation predictions of all the folds together |
| `cv_mean.rmse` | The RMSE of each fold, then their mean |
| `cv_weighted.rmse` | The same mean, where the better folds count more |
| `cv_min.rmse`, `cv_max.rmse` | The smallest and the largest of the folds |
| `validation.rmse` | The RMSE on the validation rows that the dataset declares |
| `test.rmse` | The RMSE of the refit on the test rows |
| `test_average.rmse` | The RMSE of the mean prediction of the models of the folds on the test rows |
| `test_weighted_average.rmse` | The same, where the better folds count more |
| `train.rmse` | The RMSE of the refit on its own training rows |

Replace `rmse` by any metric of {doc}`/reference/metrics`. A metric alone, such as `score("r2")`, takes the partition that chose the
model.

### RMSECV: `cv.rmse`

The error of cross-validation in chemometrics. The predictions of all the folds are put in one list:

```
PRESS = sum_i (predicted_i - measured_i)^2
RMSECV = sqrt(PRESS / N)
```

It chooses the recipe by default. It is **not** the mean of the RMSE of the folds, `cv_mean.rmse`. The two are close, and differ
because of the square root.

With several targets, `cv.rmse_scaled` chooses: the RMSE of each target is divided by the standard deviation of its measured
values, and the mean of the targets is taken. A target with large values does not decide alone.

If a sample appears in several validation folds, as with `ShuffleSplit`, each of its predictions counts in `cv.rmse`. With a
repeated K-fold, `cv.rmse` is the mean over the repetitions. `cv_average.rmse` is the error of the mean prediction of each sample,
which then counts once.
`result.best.folds()` shows each fold.

### RMSEP: `test.rmse`

The error of the refit on the test rows. No fit and no choice used these rows, so it is the error to report:

```
RMSEP = sqrt( (1/M) * sum_j (predicted_j - measured_j)^2 )
```

Without a refit there is no `test.rmse`. `test_average.rmse` is then the score of the folds on the test rows, and the message
says so.

### Mean of the folds: `test_average.rmse`

The models of the folds predict the test rows, and their predictions are averaged. This shows how good the folds are together,
**without** a new fit. In `test_weighted_average`:

- For a regression, the weight of a fold is `1 / RMSE` on its validation rows.
- For a classifier with probabilities, the weight has two factors: the validation score of the fold (balanced accuracy), and the
  confidence of the fold model in this row, which is its highest class probability. The weights therefore change from one row to the
  next. The class can differ in a few rows from an average weighted by the score alone.

### RMSEC: `train.rmse`

The error on the rows that the model learned. It is always too small. Compare it with the RMSECV: a large gap shows overfitting.

### Classes

The default metric is the balanced accuracy, where a higher value is better. `cv.balanced_accuracy` uses the predictions of all the folds
together, and `test.balanced_accuracy` those of the refit. `accuracy`, `f1` and `cohen_kappa` are there too, and `roc_auc` and
`log_loss` for a model that gives probabilities.

## The Usual Table

```python
result.models.report()                     # RMSECV, RMSEP and the words of chemometrics
result.models.report(vocabulary="ml")      # the words of machine learning
print(result.best.text())                  # one model, with the spread of the measured values of each partition
```

With several scans for each sample, the table gives the errors by scan and by sample.

## Choose by Another Score

`selection` changes the metric that chooses:

```python
result = nirs4all.run(pipeline, dataset, selection={"metric": "r2"}, random_state=1)
```

Every metric of {doc}`/reference/metrics` is accepted, except `bias`, which has no best direction. Your own function works too: see
{doc}`/user_guide/predictions/custom_metrics`.

To read the models in another order, sort them. This changes nothing in the run:

```python
result.models.sort("cv.mae").table()
```

## Recipes With and Without Folds

Without a splitter, nirs4all uses the validation rows of the dataset when it has some. Otherwise it makes two folds of the training rows.
When one run compares folds with a fixed validation partition, it ranks the recipes with folds first and says so.

## Refit

### Why

A model of the cross-validation sees only a part of the training rows: 80 % with five folds. The refit sees them all, which
usually makes it better.

### What is refitted

| Recipe | Final models |
|--------------|-------------|
| One recipe, or a list of choices | The best variant, fitted on all the training rows |
| Several models, or branches without a merge | Every model |
| Stacking, or a merge of predictions | The base models on all the training rows, and the last model on their out-of-fold predictions |
| Separation branches | One model for each group, on the rows of this group |

"All the training rows" means the rows that at least one fold uses, for training or for validation. `KFold`, and `ShuffleSplit`
with only `test_size`, use every row. Some splitters leave rows out, for example
`ShuffleSplit(1, train_size=0.5, test_size=0.25, random_state=42)`, `TimeSeriesSplit` with
`max_train_size`, or a fold file that does not list every sample. The final model does
not learn from these rows, and a warning gives their number. On 48 training rows,
the first splitter uses 36, and the final model is fitted on 36. To train on every row,
choose folds that together contain all of them.

### Control it

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

pipeline = [KFold(5), {"_grid_": {"n_components": [5, 10, 15, 20]}, "model": PLSRegression()}]

nirs4all.run(pipeline, dataset, refit=False)                      # no refit, only the cross-validation
result = nirs4all.run(pipeline, dataset, refit={"top_k": 3})      # the three best
result.models.filter(refitted=True).table()
```

A dictionary says what is refitted:

| Key | Value |
| --- | --- |
| `top_k` | How many variants |
| `ranking` | `"rmsecv"` (default): one score on the predictions of all the folds together. `"mean_val"`: the mean of the scores of the folds |
| `metric` | The metric of this rank, such as `"r2"` or `"mae"`, or a function of yours. By default, the metric that selects |
| `direction` | `"minimize"` or `"maximize"`, for a function of yours |

A list gives several criteria. Each one adds its variants, and a variant that two criteria choose is
fitted once. `selected_by` says which score chose each model:

```python
result = nirs4all.run(pipeline, dataset, refit=[{"top_k": 2}, {"top_k": 1, "ranking": "mean_val", "metric": "mae"}])
result.models.filter(refitted=True).table(columns=["name", "params.n_components", "selected_by", "test.rmse"])
```

The test rows never choose what is refitted.

If the refit of a variant fails, the run keeps its cross-validation and the other refits, and gives a
warning. When it was the best variant, `result.predict` and `result.export` use the next one that has a refit, and a
warning names it. `result.failures` has the reason.

### Settings of the refit

`refit_params` changes the training of the final model:

```python
pipeline = [
    {"model": MyModel(), "train_params": {"epochs": 50, "lr": 0.01},
     "refit_params": {"epochs": 100}},
]
```

A key that `refit_params` does not have keeps its value of `train_params`.

With `"warm_start": True` and `"warm_start_fold": "fold1"`, the refit of a
network, or of a scikit-learn model that descends a gradient, starts from the weights
of this fold. Name the fold: `fold0`, `fold1`... Other models refuse it.

### When to leave it out

`refit=False` saves time while you compare recipes. Without test rows, the refit still gives the model that you use, but there is no
RMSEP.

## Read the Differences

- **RMSECV much smaller than RMSEP**: the test rows are different from the training rows, or the choice among many recipes was too
  optimistic. Look at the two sets, and try simpler models.
- **RMSECV much larger than RMSEP**: possible with few samples, or with test rows that are easier to predict.
- **`test_average.rmse` smaller than RMSEP**: the mean of the folds is better than one model. This happens when the model changes a lot with
  its training rows. Use more regularization, or predict with the folds: `predictor="average"`.
- **`test_average.rmse` near RMSEP**: the model is stable.

With a small test set, these differences can be chance. {doc}`/user_guide/predictions/compare_models` gives an interval.

## See Also

- {doc}`/user_guide/predictions/analyzing_results` - Read the scores and choose a model
- {doc}`/user_guide/data/aggregation` - Several scans of one sample
- {doc}`/reference/metrics` - The metrics

# Understanding Scores, Evaluation, and Refit

This page explains how nirs4all evaluates pipeline performance across
cross-validation, ensemble scoring, and refit. It clarifies the meaning of
every score you see in reports, how refit works, and how to control it.

For the rows that each step may use, see
[Scientific guarantees of a run](https://github.com/GBeurier/nirs4all/blob/main/core/docs/SCIENTIFIC_GUARANTEES.md).

---

## The Two Phases of a Run

Every `nirs4all.run()` call proceeds in two phases:

1. **Cross-Validation (CV) phase** -- Each pipeline variant is evaluated using
   K-fold cross-validation. Out-of-fold (OOF) predictions are collected and
   scored. This phase ranks variants and selects winner(s).

2. **Refit phase** -- The winning variant(s) are retrained on the **full
   training set** (all folds combined) to produce a single production model.
   This model is evaluated on the held-out test set.

```
Phase 1: Cross-Validation
  For each variant:
    For each fold k (k = 0..K-1):
      Train on fold k's training samples
      Predict on val, test, train partitions
      Store per-fold scores

    After all folds:
      Pool OOF predictions -> RMSECV / CV balanced accuracy
      Average fold test predictions -> Ens_Test
      Weighted average -> W_Ens_Test

Phase 2: Refit
  Select top variant(s) by ranking criterion
  For each selected variant:
    Retrain model on ALL training samples
    Predict on test set -> RMSEP / Test balanced accuracy
    Store as fold_id="final"
```

---

## Score Definitions (Regression)

### RMSECV -- Root Mean Square Error of Cross-Validation

The standard chemometrics CV score. Computed from **pooled out-of-fold
predictions**: each fold model predicts only its held-out validation samples,
and all predictions are concatenated into a single vector before computing
RMSE.

```
PRESS = sum_i (y_i - y_hat_i_OOF)^2
RMSECV = sqrt(PRESS / N)
```

This is the **default selection criterion** for refit.

> **Important**: RMSECV is NOT the mean of per-fold RMSEs. These are
> different aggregations (Jensen's inequality applies to the square root).
> They are generally close but not identical.

With several targets, this RMSECV of the report counts the errors of all targets together. A target with large
values then has most of the weight. The models are ranked by the mean of the RMSECV of each target,
`result.cv_best_score`, and every other score of several targets is such a mean.

### MF_Val -- Mean Fold Validation Score

Arithmetic mean of per-fold validation RMSEs:

```
MF_Val = (1/K) * sum_k RMSE_k^val
```

It is reported with the results. It does not select the refit: variants are
ranked by RMSECV only.

### Ens_Test -- Ensemble Test Score

Test RMSE from the simple average of K fold models' predictions on the test
set:

```
y_hat_ens = (1/K) * sum_k y_hat_k^test
Ens_Test = sqrt( (1/M) * sum_j (y_j - y_hat_ens_j)^2 )
```

This is NOT RMSEP. It shows how well the K fold models perform as an ensemble
**without retraining**.

### W_Ens_Test -- Weighted Ensemble Test Score

Same as Ens_Test, but folds with a better validation score count more:

- For a regression, the weight of a fold is `1 / RMSE` on its validation rows.
- For a classifier with probabilities, the weight has two factors: the validation
  score of the fold (balanced accuracy), and the confidence of the fold model in this
  row, which is its highest class probability. The weights therefore change from one
  row to the next, and a fold model that is sure of its answer counts more. The class
  can differ in a few rows from an average weighted by the score alone.

### RMSEP -- Root Mean Square Error of Prediction

RMSE on the held-out test set, evaluated **after refit** on the full training
data:

```
RMSEP = sqrt( (1/M) * sum_j (y_j - y_hat_j)^2 )
```

This is the score of the final production model. Only available after refit.

### RMSEC -- Root Mean Square Error of Calibration

RMSE on the training set. Available on individual fold entries and on the final
refit entry.

### Summary: Three Leak-Free Test Predictions

| Score | Source | When available |
|-------|--------|----------------|
| **Ens_Test** | Average of K fold models on test | After CV |
| **W_Ens_Test** | Weighted average of K fold models on test | After CV |
| **RMSEP** | Single refit model on test | After refit |

### Summary: Two Validation Scores (CV Phase)

| Score | Definition | Use |
|-------|-----------|-----|
| **RMSECV** | Pooled OOF RMSE | Refit selection |
| **MF_Val** | Mean of per-fold validation RMSEs | Reported for comparison |

---

## Score Definitions (Classification)

For classification tasks, the primary metric is **balanced accuracy**
(`higher_is_better=True`).

| Score | Definition |
|-------|-----------|
| **CV balanced accuracy** | `balanced_accuracy_score(y_true, y_pred)` on the pooled OOF predictions |
| **Test balanced accuracy** | Balanced accuracy on held-out test set after refit |

With disjoint validation folds, pooling is equivalent to concatenating the
fold predictions. If a sample appears in several validation folds, it counts
once in the pooled validation rows (`avg` and `w_avg`). For a model that gives
only class labels, the classes vote. Inspect the individual
fold rows for each occurrence and its probabilities, when available.

Each row has the other metrics too, as `accuracy`, `f1` and `cohen_kappa`, and `roc_auc` and
`log_loss` for a model that gives probabilities: see {doc}`/reference/metrics`.

## Another Metric

`result.top(rank_metric="rpd")` ranks the rows by a metric, and
`nirs4all.run(..., selection={"metric": "r2"})` chooses the model that gets the refit with it.
Every metric of {doc}`/reference/metrics` is accepted, but `bias` cannot select: it has no best
direction.

## Recipes With and Without Folds

Without a splitter, Core uses the `val` rows if present. Otherwise it makes two folds of the training rows.
When one run compares folds with a fixed validation partition, it ranks the recipes with folds first and says so.

---

## Naming Conventions

`result.report()` gives the scores of each model. The `names` of a row are the titles of its
scores, in one of two sets of words:

### NIRS Mode (default)

Standard chemometrics terminology.

| Field | Title for RMSE | Title for another metric | Definition |
|-------|------|------|-----------|
| `cv_score` | RMSECV | CV_BalAcc | Pooled OOF score |
| `cv_fold_mean` | MF_Val | MF_Val_BalAcc | Mean of the validation scores of the folds |
| `test_score` | RMSEP | Test_BalAcc | Test score after refit |
| `test_average` | Ens_Test | Ens_Test_BalAcc | Test score of the average of the K fold models |
| `test_weighted_average` | W_Ens_Test | W_Ens_Test_BalAcc | The same with weights |

### ML Mode

Machine learning terminology.

| Field | Title |
|-------|-------|
| `cv_score` | CV_Score |
| `cv_fold_mean` | MF_CV |
| `test_score` | Test_Score |
| `test_average` | Ens_Test_Score |
| `test_weighted_average` | W_Ens_Test_Score |

Choose the words of a table with `naming`:

```python
rows = result.report(naming="ml")  # The default is "nirs"
```

---

## Refit: How It Works

### What Refit Does

After cross-validation identifies the best pipeline variant(s), **refit**
retrains the winning model on the **entire training set** (all folds combined).
Rows that no fold names stay out of this fit, and a warning gives their number.
This produces a single model that leverages all available training data -- the
model you would deploy to production.

The refit model is then evaluated on the held-out test set to produce RMSEP
(or test balanced accuracy for classification).

### Why Refit Matters

During cross-validation, each fold model only sees a fraction of the training
data (e.g., 80% in 5-fold CV). The refit model sees 100% of the training data,
which typically improves generalization. The comparison between RMSECV (CV
performance) and RMSEP (refit test performance) tells you whether the model
benefits from more data.

### What Is Refitted

| Pipeline | Final models |
|--------------|-------------|
| One recipe, or a sweep | The best variant, fitted on all training rows |
| Several models, or branches without a merge | Every model, each with its own `fold_id="final"` rows |
| Stacking / merge of predictions | The base models on all training rows, and the meta-model on their out-of-fold predictions |
| Separation branches | One model per group, on the rows of that group |

"All training rows" means the rows that at least one fold uses, for training or for
validation. `KFold`, and `ShuffleSplit` with only `test_size`, use every row. Some
splitters leave rows out, for example
`ShuffleSplit(1, train_size=0.5, test_size=0.25, random_state=42)`, `TimeSeriesSplit` with
`max_train_size`, or a fold file that does not list every sample. The final model does
not learn from these rows, and a warning gives their number. On 48 training rows,
the first splitter uses 36, and the final model is fitted on 36. To train on every row,
choose folds that together contain all of them.

### Controlling Refit

The `refit` parameter in `nirs4all.run()` controls refit behavior:

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

# Default: refit the best variant by RMSECV
result = nirs4all.run(pipeline=pipeline, dataset=dataset)

# Disable refit
result = nirs4all.run(pipeline=pipeline, dataset=dataset, refit=False)

# Refit the best 3 variants by RMSECV
result = nirs4all.run(
    pipeline=[KFold(5), {"_grid_": {"n_components": [5, 10, 15, 20]}, "model": PLSRegression()}],
    dataset=dataset,
    refit={"top_k": 3},
)
```

`{"top_k": n}` ranks the variants by RMSECV. Every selected variant gets its own rows
with `fold_id="final"`. The `train` and `test` rows of the folds hold predictions for
the best variant only. For the other selected variants, they hold only scores.

A `_range_` of component counts works too. With `refit=True`, each model in
the recipe has a refit of its best variant.

Two more keys choose how the variants are ranked:

| Key | Value |
| --- | --- |
| `ranking` | `"rmsecv"` (default): one score on the predictions of all folds together. `"mean_val"`: the mean of the scores of the folds |
| `metric` | The metric of this rank, such as `"r2"` or `"mae"`. By default, the metric that selects |

A list gives several criteria. Each one adds its variants, and a variant that two criteria choose is
fitted once:

```python
refit=[{"top_k": 2, "ranking": "rmsecv"}, {"top_k": 1, "ranking": "mean_val", "metric": "mae"}]
```

If the refit of a variant fails, the run keeps its cross-validation and the other refits, and gives a
warning. When it was the best variant, `predict` and `export` use the next one that has a refit, and a
warning names it.

### Refit Parameters

Refit-specific training parameters can override CV training parameters:

```python
pipeline = [
    {"model": MyModel(), "train_params": {"epochs": 50, "lr": 0.01},
     "refit_params": {"epochs": 100}},
]
```

`refit_params` merges on top of `train_params`: unspecified keys inherit from
`train_params`, specified keys override.

With `"warm_start": True` and `"warm_start_fold": "fold1"`, the refit of a
network, or of a scikit-learn model that descends a gradient, starts from the weights
of this fold. Name the fold: `fold0`, `fold1`… Other models refuse it.

---

## Report of the Models

`result.report()` gives one row for each model, the best cross-validation score first. Core
computes it:

```python
import pandas as pd

table = pd.DataFrame(result.report())
print(table[["model_name", "cv_score", "cv_fold_mean", "test_score"]])
```

In a row, `partitions` has every metric on the training, validation and test rows, with the
number, mean, median, range and standard deviation of the true values. `result.predictions` and
`open_workspace(...).predictions()` have the same `report()`.

---

## Score Storage

### fold_id Values

| `fold_id` | Meaning |
|-----------|---------|
| `"fold0"`, `"fold1"`, ... | Individual CV fold results |
| `"avg"` | OOF-aggregated entry. `val_score` = RMSECV, `test_score` = Ens_Test |
| `"w_avg"` | Weighted ensemble. `test_score` = W_Ens_Test |
| `"final"` | Refit entry. `val_score` = RMSECV of the selected variant, `test_score` = RMSEP |

### Accessing Scores Programmatically

```python
result = nirs4all.run(pipeline=pipeline, dataset=dataset)

# Best CV score (RMSECV)
result.cv_best_score

# Test score of the best entry (RMSEP after a refit)
result.best_score
result.best_rmse

# The five best models, by the average of their folds
result.top(5)

# The final models
result.top(5, score_scope="refit")

# Top N results by another metric
result.top(5, rank_metric="r2")

# CV-only best
result.cv_best

# Final refit result
result.final
result.final_score
```

The `score_scope` parameter controls which entries are considered:

| Scope | Behavior |
|-------|----------|
| `"cv"` | One entry for each model: the average of its folds (default) |
| `"folds"` | The entries of the single folds |
| `"refit"` | The final models (`fold_id="final"`), ranked by validation score, or by test score with `rank_partition="test"` |

---

## Practical Guidelines

### When to Disable Refit

- **Quick exploration**: When iterating on preprocessing choices and you only
  care about CV performance, `refit=False` saves time.
- **No test set**: If your dataset has no held-out test partition, refit cannot
  produce RMSEP. The refit model is still trained but only RMSEC is available.

### Interpreting Score Differences

- **RMSECV << RMSEP**: The model may be overfitting to training data patterns
  that don't generalize. Consider simpler models or more regularization.
- **RMSECV >> RMSEP**: Unusual but possible with small datasets or when the
  test set happens to be "easier" than the CV validation folds.
- **Ens_Test < RMSEP**: The ensemble of fold models outperforms the single
  refit model. This can happen when model variance is high -- consider
  increasing regularization or using ensemble-based deployment.
- **Ens_Test ≈ RMSEP**: Good sign. The refit model performs comparably to the
  ensemble, confirming stable model behavior.

### When You Prefer Another Criterion

The refit always follows RMSECV. To choose by another score, run once with
`refit=False`, compare the scores, then run the recipe you selected without its
other variants.

# Cross-Validation

Cross-validation (CV) is the mechanism nirs4all uses to estimate how well a
pipeline will perform on unseen data. Instead of training once and hoping for
the best, the library trains the same pipeline multiple times on different
subsets of the data and measures performance on the held-out portions.

---

## Why Cross-Validate?

A model can memorise its training data. If you evaluate it on the same data it
was trained on, the score will be misleadingly good. Cross-validation solves
this by ensuring that every sample is predicted by a model that never saw it
during training.

```
Fold 0:  [====TRAIN====] [=VAL=]         -> predictions for VAL samples
Fold 1:  [===TRAIN===]   [=VAL=] [TRAIN] -> predictions for VAL samples
Fold 2:  [=VAL=]         [====TRAIN====] -> predictions for VAL samples
                                            -------------------------
                                            All samples predicted once
```

With `KFold`, every training sample has been predicted exactly once after all
folds, by a model that was not trained on it. `ShuffleSplit` draws the
validation samples at random: some are predicted several times, others never.
These are called **out-of-fold
(OOF)** predictions.

---

## How It Works in nirs4all

Cross-validation is driven by a **splitter** step in the pipeline. The
splitter defines how many folds to create and how to assign samples.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from n4m import roles
from sklearn.model_selection import KFold, ShuffleSplit

pipeline = [
    roles.SNV(),
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
    {"model": PLSRegression(n_components=10)},
]
```

When this pipeline is executed:

1. The splitter defines 5 folds over the training partition.
2. For each fold (0 through 4):
   - Every step that learns from the data is fitted on the fold's train subset,
     then applied to train, val, and test. This includes the steps written before
     the splitter.
   - The model is fitted on the fold's train subset.
   - Predictions are made on val, test, and train.
3. The validation predictions of the 5 folds are pooled. A sample that several
   folds predicted, as with `ShuffleSplit`, counts once for each of its
   predictions. With a repeated K-fold, each repetition has its score, and the
   mean over the repetitions is taken.
4. Metrics are computed on the pooled predictions.

---

## Out-of-Fold (OOF) Predictions

The pooled OOF predictions form the basis for ranking pipeline variants. Each
sample is predicted by the model that did not see it, so the resulting score
is an honest estimate of generalisation performance.

:::{note}
OOF is short for "out-of-fold". It means the sample was in the validation
portion of the fold, not in the training portion. OOF predictions are
sometimes called "cross-validated predictions" in the literature.
:::

OOF predictions are also the building block for **stacking**: when you use
`{"merge": "predictions"}`, the OOF predictions from each branch become
features for a meta-model. Because they are out-of-fold, there is no data
leakage. See {doc}`branching_and_merging` for details.

---

## The Test Partition

The **test** partition is entirely separate from cross-validation. It is never
used to select models or tune hyperparameters. After each fold, the fold's
model predicts on the test set, and after refit (see below), the final model
also predicts on the test set.

This gives you three leak-free test estimates:

| Score       | How it is computed                               |
|-------------|--------------------------------------------------|
| Ens_Test    | Average of K fold-model predictions on test      |
| W_Ens_Test  | Average that gives more weight to the better folds. For a classifier, the confidence of each prediction counts too |
| RMSEP       | Single refit model's prediction on test (see below) |

---

## Scoring and Metrics

The default metric of a regression is **RMSE** (root mean squared error).
Results report it under several names, as is usual in chemometrics:

| Metric   | Full name                              | Meaning                                |
|----------|----------------------------------------|----------------------------------------|
| RMSECV   | Root Mean Square Error of Cross-Validation | RMSE of pooled OOF predictions      |
| RMSEP    | Root Mean Square Error of Prediction   | RMSE of refit model on test set        |
| RMSEC    | Root Mean Square Error of Calibration  | RMSE of model on its own training data |
| R2       | Coefficient of determination           | How much variance is explained         |

For classification tasks, the primary metric is **balanced accuracy**, with
additional metrics like F1, precision, recall, and ROC-AUC.

:::{tip}
RMSECV is computed from the pooled OOF vector, not as the mean of per-fold
RMSEs. These two quantities are close but not identical because the square
root is a non-linear function.
:::

---

## Refit

After cross-validation has ranked all pipeline variants, the best variant is
**refitted** on the entire training partition (all folds combined). This
produces a single model that has seen all available training data -- the model
you would deploy to production. Training rows that no fold names, as with
`ShuffleSplit(1, train_size=0.5, test_size=0.25, random_state=42)`, stay out of this fit too, and
a warning gives their number.

```
Phase 1 -- Cross-Validation
  For each variant:
    Train on K folds, collect OOF predictions
    Rank by RMSECV

Phase 2 -- Refit
  Take the top variant
  Retrain on ALL training samples (no folds)
  Evaluate on the test set -> RMSEP
```

The refit model typically performs better than any individual fold model
because it has more training data. The comparison between RMSECV and RMSEP
tells you whether the model benefits from the additional data.

### Controlling refit

```python
# Default: refit top 1
result = nirs4all.run(pipeline=pipeline, dataset=dataset)

# Disable refit (faster exploration)
result = nirs4all.run(pipeline=pipeline, dataset=dataset, refit=False)

# Refit the best 3 variants of a parameter grid
result = nirs4all.run(
    pipeline=[KFold(5), {"_grid_": {"n_components": [5, 10, 15, 20]}, "model": PLSRegression()}],
    dataset=dataset,
    refit={"top_k": 3},
)
```

See {doc}`/user_guide/scoring_and_refit` for the pipelines that accept `top_k`,
the refit of stacking pipelines, and detailed score interpretation.

---

## Read the Two Errors

```python
best = result.best             # the model that the cross-validation chose
best.score("cv.rmse")          # the error of the folds, which chose it
best.score("test.rmse")        # the error of the refit on the test samples
best.folds()                   # one line for each fold
```

| Score | Who predicts | What for |
|-------|--------------|----------|
| `cv.rmse` | Each training sample is predicted by the fold that did not learn from it | Compare recipes and choose one |
| `cv_mean.rmse` | The same, as the mean of the errors of the folds | See it beside the spread of the folds |
| `test.rmse` | The refit, on samples that no fit and no choice used | Report the error |
| `test_average.rmse` | The mean of the models of the folds, on the test samples | Know if several models do better than one |

`result.models.sort("cv.rmse")` ranks the recipes. When several folds validate a sample, `cv.rmse` counts each of its
predictions. `cv_average.rmse` is the error of the mean of its predictions, and each sample counts once.

The test score is an error on new samples only if the test samples are independent of the training ones, and if you did not use this
score to choose.

---

## Summary

```
Dataset
  |
  +-- train partition --+-- Fold 0 train --> fit model --> predict val (OOF)
  |                     +-- Fold 1 train --> fit model --> predict val (OOF)
  |                     +-- ...
  |                     +-- Pool OOF --> RMSECV --> rank variants
  |                     |
  |                     +-- Refit best on all train --> final model
  |
  +-- test partition  -----> evaluate final model --> RMSEP
```

---

## Next Steps

- {doc}`pipelines` -- understand the steps that precede and follow the
  splitter.
- {doc}`datasets` -- learn about partitions and repetition-aware splitting.
- {doc}`branching_and_merging` -- see how OOF predictions enable stacking.
- {doc}`/user_guide/scoring_and_refit` -- complete scoring and refit
  reference.

# Understanding Predictions

This page explains the words that you meet in every result.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

result = nirs4all.run([MinMaxScaler(), KFold(3), PLSRegression(5)], "sample_data/regression.yaml", random_state=1)
model = result.best

model.predictions("cv").table().head()      # measured and predicted values of each sample
model.folds()                               # one line for each fold
```

## One recipe, several fits

```
MinMaxScaler -> PLSRegression(5)

fold0    scaler and PLS fitted on the training rows of the first fold
fold1    scaler and PLS fitted on the training rows of the second fold
fold2    scaler and PLS fitted on the training rows of the third fold
refit    scaler and PLS fitted on all the training rows
```

The models of the folds measure the error of the recipe. The refit is the model that you use: `predict` and `export` take it.

The folds come from the splitter of the recipe. Without a splitter, nirs4all makes two folds and says so in
`result.notices`. [Scientific guarantees of a run](https://github.com/GBeurier/nirs4all/blob/main/core/docs/SCIENTIFIC_GUARANTEES.md)
lists the rows that each step uses.

## Partitions

A partition is a set of rows with one use. Give its name to `predictions` and to `score`.

| Partition | Rows | Use |
| --- | --- | --- |
| `cv` | Each training row, predicted by the fold that did not learn from it | Chooses the model |
| `validation` | The validation rows that the dataset declares, when it has some | Chooses the model when there are no folds |
| `test` | The test rows of the dataset, never used to fit or to choose | The error to report |
| `train` | The rows that the model learned from | A much smaller error here than in `cv` shows overfitting |
| `new` | The rows that you gave to `predict` with measured values | The error on new samples |

## Who predicts the test rows

The refit predicts them by default. The models of the folds can answer too. `predictor` says which one:

| `predictor` | Who answers |
| --- | --- |
| `"refit"` | The model that learned from all the training rows |
| `"average"` | The mean of the models of the folds |
| `"weighted_average"` | The same, where the better folds count more |
| `"fold0"`, `"fold1"`, ... | The model of one fold |

```python
model.predictions("test").predicted                         # the refit
model.predictions("test", predictor="average").predicted    # the mean of the folds
model.predictions("cv").filter(fold="fold0").table()        # the rows that the first fold left out
```

Their scores have different names, so you never mix them: `test.rmse` for the refit, `test_average.rmse` for the mean of
the folds.

## Names of the scores

A score is a partition, a dot, then a metric: `cv.rmse`, `test.r2`, `train.mae`. {doc}`/reference/metrics` lists the metrics.

| Score | Meaning | Usual name in NIRS |
| --- | --- | --- |
| `cv.rmse` | RMSE of all the cross-validation predictions together | RMSECV |
| `cv_mean.rmse` | Mean of the RMSE of each fold | |
| `test.rmse` | RMSE of the refit on the test rows | RMSEP |
| `test_average.rmse` | RMSE of the mean prediction of the folds on the test rows | |
| `train.rmse` | RMSE of the refit on its own training rows | RMSEC |

{doc}`/user_guide/scoring_and_refit` explains how each one is computed.

## Samples and scans

A scan is one measured spectrum. A sample is the physical object, which can have several scans. When your dataset
declares its repetitions, nirs4all keeps the scans of a sample in one fold. {doc}`analyzing_results` shows how to read the
errors by scan or by sample, and {doc}`/user_guide/data/aggregation` how to declare them.

## What a run keeps

Two options of `nirs4all.run` decide how much is kept.

| Option | Value | What stays |
| --- | --- | --- |
| `keep_predictions` | `"default"` | The cross-validation and test predictions of every model, and the training predictions of the refits |
| | `"all"` | Also the predictions of each fold on its own training rows |
| | `"scores"` | The predictions of the refitted models only. Use it to compare thousands of recipes |
| `keep_models` | `"refits"` | The refitted models |
| | `"all"` | Also the models of the folds of each refitted model, so that `predictor` works on new samples |

The scores of every model stay in all cases.

```python
result = nirs4all.run(
    [MinMaxScaler(), KFold(3), PLSRegression(5)], "sample_data/regression.yaml", random_state=1,
    keep_predictions="all", keep_models="all",
)
result.best.predictions("train", predictor="fold0").table()       # one fold on the rows that it learned
result.best.predict(X_new, predictor="average").predicted         # the mean of the folds on new spectra
```

When you ask for something that was not kept, the message says which option keeps it.

## Next Steps

- {doc}`analyzing_results` - Read the scores and choose a model
- {doc}`making_predictions` - Predict new samples
- {doc}`exporting_models` - Write a model to a file

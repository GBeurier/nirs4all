# Understanding Predictions

A run gives rows. Each row is one model on one part of the data: its scores, its predicted values and its place in the
recipe.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

result = nirs4all.run([MinMaxScaler(), KFold(3), PLSRegression(5)], "sample_data/regression.yaml")
for row in result.predictions.filter_predictions():
    print(row["model_name"], row["partition"], row["fold_id"], row["val_score"])
```

## Partitions

| `partition` | Rows | Use |
| --- | --- | --- |
| `train` | The rows that the model learned from | A much better score here than on `val` means that the model overfits |
| `val` | The rows that a fold leaves out | They choose the model |
| `test` | The test rows of the dataset, never used to fit or to choose | The performance to report |

## Folds

| `fold_id` | Model |
| --- | --- |
| `fold0`, `fold1`, ... | The model of one fold. It learned from the training rows of this fold only, and so did the steps before it |
| `avg` | The predictions of the folds together. On `val`, each row comes from the fold that left it out |
| `w_avg` | The same, where the better folds weigh more. On the test and training rows, `row["weights"]` gives the weight of each fold |
| `fold0_agg`, `avg_agg`, ... | The same with one prediction for each physical sample, when the scans of a sample are joined |
| `final` | The model that learned from all training rows. `export` and `predict` use it |

```
SNV -> MinMaxScaler -> PLSRegression(10)

fold0    scaler and PLS fitted on the training rows of the first fold
fold1    scaler and PLS fitted on the training rows of the second fold
fold2    scaler and PLS fitted on the training rows of the third fold
final    scaler and PLS fitted on all training rows  -> exported model
```

The folds come from the splitter of the recipe. Without a splitter, Core makes two folds and says so in
`result.notices`. [Scientific guarantees of a run](https://github.com/GBeurier/nirs4all-core/blob/main/docs/SCIENTIFIC_GUARANTEES.md)
lists the rows that each step uses.

## Scores

`val_score`, `test_score` and `train_score` give the metric of the run, named in `metric`. `scores` has all metrics of
each partition. The arrays `y_true` and `y_pred` give the values. {doc}`/user_guide/scoring_and_refit` explains
`cv_best_score` and `best_score`.

## Where the results are

The rows and the final model go to the workspace, a folder that Core writes. Do not edit its files: `open_workspace`
reads them in Python, and the function of the same name in the other languages. `save_artifacts=False` writes nothing.
See {doc}`/reference/storage`.

## Next Steps

- {doc}`analyzing_results` - Rank, filter and draw the rows
- {doc}`making_predictions` - Predict new data
- {doc}`exporting_models` - Write a model to a file

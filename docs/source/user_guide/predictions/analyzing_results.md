# Analyzing Results

## The best model

```python
import nirs4all

result = nirs4all.run(pipeline, dataset)

result.cv_best_score    # the cross-validation score that chose the model
result.best_score       # the score of the final model on the test rows, nan without test rows
result.best_rmse        # also best_r2 and best_accuracy
print(result.summary())

best = result.best      # the row of the final model
print(best["model_name"], best["preprocessings"], best["metric"], best["test_score"])
```

## The ranking

```python
for row in result.top(5):
    print(row["model_name"], row["val_score"])

result.top(5, rank_metric="r2")                  # another metric
result.top(3, group_by="dataset")                # three for each dataset
result.top(3, score_scope="refit")               # the final models, in the order of the validation score
```

The validation score ranks, also for the final models. A test score describes the chosen model and never chooses it.

## One row for each model

```python
import pandas as pd

table = pd.DataFrame(result.report())
print(table[["dataset", "model_name", "cv_score", "test_score"]])
```

See {doc}`/user_guide/scoring_and_refit` for the names of the scores.

## Select rows

```python
result.filter(partition="val", fold_id="fold0")
result.filter(model_name="PLSRegression", partition="test")
result.get_models(), result.get_datasets()
result.per_dataset                               # one result for each dataset
result.predictions.to_dataframe()                # all rows without their arrays, for pandas
```

| Field | Content |
| --- | --- |
| `dataset`, `run_id` | The dataset and the run |
| `variant_id`, `config_name` | The variant of the recipe |
| `model_name`, `model_id` | The model, and its step in the recipe |
| `output` | The name of the output of the model, for a model with several outputs |
| `branch_name` | The branch of the model, or `None` |
| `preprocessings`, `steps` | The steps before the model, as text such as `SNV>PCA`, and with their parameters |
| `partition`, `fold_id` | See {doc}`understanding_predictions` |
| `metric`, `val_score`, `test_score`, `train_score` | The metric of the run and its value on each partition |
| `scores` | All metrics of each partition |
| `task_type` | `regression`, `binary_classification` or `multiclass_classification` |
| `n_samples`, `n_features` | The rows of this partition and the columns of the dataset |
| `y_true`, `y_pred`, `y_proba` | The measured values, the predictions, and the probabilities in the order of `class_names`. A class that only test rows have comes after the trained ones, and has no column |
| `sample_ids`, `sample_indices` | The names and the numbers of the rows |

Join the rows to your own table with `sample_ids` or `sample_indices`: validation rows come fold by fold.

The parameters that a search found are in `result.tuning_best_params` and `result.searches`.

## Charts

```python
from nirs4all.visualization import chart

chart("top_models", result, k=10).save("top_models.svg")
chart("score_heatmap", result, x="model", y="steps").save("heatmap.svg")
chart("score_distribution", result, scope="cv").save("scores.png")
```

{doc}`/user_guide/visualization/prediction_charts` has the other charts and their options.

## Compare the runs of a workspace

```python
from nirs4all.workspace import get_active_workspace, open_workspace

with open_workspace(get_active_workspace()) as workspace:
    for run in workspace.find_runs():
        print(run["name"], run["status"], run["completed_at"])
    predictions = workspace.predictions()

best_of_all = predictions.top(20)
table = predictions.to_dataframe()
table[table["partition"] == "test"].to_csv("test_scores.csv")
```

## See Also

- {doc}`understanding_predictions` - Partitions, folds and scores
- {doc}`exporting_models` - Write a model to a file
- {doc}`/reference/predictions_api` - All fields and methods

```{seealso}
- [U02: Basic Regression](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U02_basic_regression.py)
- [U04: Visualization](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U04_visualization.py)
```

# Charts of Results

`chart` draws the results of a run. Nirs4all Core computes the numbers of each chart, so Python, R, the
browser and the command line show the same ones.

```python
import nirs4all
from nirs4all.visualization import chart

result = nirs4all.run(pipeline, "sample_data/regression.yaml")
drawn = chart("top_models", result, k=3)
drawn.save("top_models.svg")
```

![Top models](../../assets/top_models.png)

The first argument is the name of the chart, the second one a result of `nirs4all.run` or its `predictions`,
also those of `Predictions.from_workspace(path)`.

| Name | Shows |
| --- | --- |
| `top_models` | Predicted against observed values and residuals of the best models |
| `observed_predicted` | Predicted against observed values |
| `residuals` | Predicted minus observed values |
| `confusion_matrix` | Observed rows and predicted columns, for classification |
| `score_heatmap` | One score for each pair of models, datasets, steps, folds, ... |
| `score_distribution` | A histogram of the scores, with their mean and median |
| `spectra`, `folds`, `targets` | A dataset: see [Charts of a dataset](#charts-of-a-dataset) |

## Save, show or change a chart

```python
drawn.save("chart.svg")     # Or .png: the picture of Core
figure = drawn.figure()     # A matplotlib figure of the same numbers, to show or to change
figure.axes[0].set_title("Protein")
figure.savefig("chart.pdf")
drawn.description           # The numbers, axes, units and colours, as a dictionary
```

A notebook shows the picture of Core when a cell ends with `drawn`.

## Choose what is shown

| Option | Values | Default |
| --- | --- | --- |
| `metric` | A metric that the run stores: `"rmse"`, `"r2"`, `"mae"` and `"mse"`, or `"balanced_accuracy"`, `"accuracy"` and `"f1"` | The metric of the run |
| `rank_partition` | The partition that ranks the models: `"train"`, `"val"`, `"test"` | `"val"` |
| `partition` | The partition to show | Depends on the chart |
| `scope` | `"refit"`: models trained on all training rows. `"cv"`: models of the folds. `"average"`: averages over the folds. `"all"` | The refitted models when the run has them |
| `k` | The number of models | 5 |
| `dataset`, `model` | Show one dataset or one model | All |
| `bins` | The number of bars of a histogram | 20 |
| `x`, `y` | The axes of a heatmap: `"dataset"`, `"model"`, `"steps"`, `"config"`, `"variant"`, `"fold"`, `"partition"` | `"model"`, `"dataset"` |
| `aggregate` | How a cell of a heatmap joins its scores: `"mean"`, `"median"`, `"best"`, `"worst"` | `"mean"` |

An unknown option is refused, with the list of the known ones.

Keep `rank_partition="val"`: a model chosen on the test rows looks better than it is.

Each variant of a sweep and each branch has its own panel. When two of them have the same model name, the
title adds what tells them apart, for example `PLSRegression [SNV > Detrend]`.

```python
# Test rows of the three best models by R2 on validation
chart("top_models", result, k=3, metric="r2", partition="test")

# Models and preprocessing steps
chart("score_heatmap", result, x="model", y="steps")

# Models and folds
chart("score_heatmap", result, x="model", y="fold", scope="cv")

# The scores of all folds
chart("score_distribution", result, metric="r2", scope="cv")
```

![Scores by fold](../../assets/score_heatmap.png)

![Distribution of the scores](../../assets/score_distribution.png)

For classification, the axes have the classes of the dataset, such as `clay` and `sand`:

```python
chart("confusion_matrix", result, k=4)
```

![Confusion matrix](../../assets/confusion_matrix.png)

## Several scans of a sample

`by_repetition` joins the predictions of the scans of a sample before the chart, as `Predictions.top` does:

```python
chart("top_models", result, by_repetition=True)       # The repetition column of the dataset
chart("top_models", result, by_repetition="lot_id")   # Another metadata column
```

`repetition_method` is `"mean"`, `"median"` or `"vote"`, and `repetition_exclude_outliers=True` leaves out the
scans that are far from the others.

## Charts of a dataset

```python
from nirs4all.data import DatasetConfigs

dataset = DatasetConfigs("sample_data/regression.yaml").get_dataset_at(0)
chart("spectra", dataset=dataset, partition="train").save("spectra.svg")
chart("targets", dataset=dataset).save("targets.svg")
```

`folds` needs a dataset with folds. To see the folds of a run, use the `fold_chart` step:
{doc}`in_pipeline_charts`.

## Spread of the scores and branches

`PredictionAnalyzer` keeps the charts that Core does not have. They are matplotlib figures.

```python
from nirs4all.visualization import PredictionAnalyzer

analyzer = PredictionAnalyzer(result.predictions, save=True, output_dir="figures")
analyzer.plot_candlestick(variable="model_name", display_metric="rmse")
analyzer.plot_branch_comparison(display_metric="rmse")
analyzer.plot_branch_boxplot(display_metric="rmse")
```

`plot_candlestick` shows the minimum, quartiles, median, mean and maximum of the scores for each value of
`variable`:

![Candlestick chart](../../assets/candlestick.png)

{doc}`/user_guide/pipelines/branching` shows the charts of branches.

```{seealso}
**Related Examples:**
- [U04: Visualization](../../../examples/user/01_getting_started/U04_visualization.py) - All charts of a run
- [U02: Basic Regression](../../../examples/user/01_getting_started/U02_basic_regression.py) - Charts of a first run
```

# Charts of Results

`chart` draws the results of a run. Nirs4all Core computes the numbers of each chart, so Python, R, the
browser and the command line show the same ones.

```python
import nirs4all
from nirs4all import chart

result = nirs4all.run(pipeline, "sample_data/regression.yaml")
drawn = chart("top_models", result, k=3)
drawn.save("top_models.svg")
```

![Top models](../../assets/top_models.png)

The first argument is the name of the chart, the second one a result of `nirs4all.run`,
or an experiment of a workspace: `open_workspace(path).experiment(run_id)`. A result of several recipes or datasets shows
the models of all of them, and `pipeline_diagram` the best one. The third argument keeps one dataset:
`chart("top_models", result, "wheat")`.

| Name | Shows |
| --- | --- |
| `top_models` | Predicted against observed values and residuals of the best models |
| `observed_predicted` | Predicted against observed values |
| `residuals` | Predicted minus observed values |
| `confusion_matrix` | Observed rows and predicted columns, for classification |
| `score_heatmap` | One score for each pair of models, datasets, steps, folds, ... |
| `score_distribution` | A histogram of the scores, with their mean and median |
| `candlestick` | The range, the quartiles and the mean of the scores of each model, or of each value of `x` |
| `branch_summary` | A table of the scores of each branch |
| `pipeline_diagram` | The steps, branches, merges and models of the run, with their rows, columns and scores |
| `preprocessing_planes`, `preprocessing_measures`, `dataset_distances` | Preprocessings: see [Compare preprocessings](#compare-preprocessings) |
| `spectra`, `spectral_distribution`, `folds`, `targets`, `exclusion_chart` | A dataset: see [Charts of a dataset](#charts-of-a-dataset) |

## Save, show or change a chart

```python
drawn.save("chart.svg")     # Or .png: the picture of Core
figure = drawn.figure()     # A matplotlib figure of the same numbers, to show or to change
figure.axes[0].set_title("Protein")
figure.savefig("chart.pdf")
drawn.description           # The numbers, axes, units and colours, as a dictionary
```

A notebook shows the picture when a cell ends with `drawn`. `drawn.figure()` explicitly requests the built-in matplotlib view.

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
| `x`, `y` | The axes of a heatmap: `"dataset"`, `"model"`, `"steps"`, `"config"`, `"variant"`, `"fold"`, `"partition"`, `"branch"`. `candlestick` uses `x` only | `"model"`, `"dataset"` |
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

# The spread of the fold scores of each model
chart("candlestick", result, scope="cv", partition="val")
```

![Scores by fold](../../assets/score_heatmap.png)

![Distribution of the scores](../../assets/score_distribution.png)

![Spread of the scores](../../assets/candlestick.png)

## Compare preprocessings

`compare_preprocessings` compares datasets before and after some preprocessings, without a target or a model.

```python
from n4m import roles
import pandas
from nirs4all import chart, compare_preprocessings

raw = {"instrument A": X_a, "instrument B": X_b}
preprocessed = {
    "SNV": {name: roles.SNV().fit_transform(X) for name, X in raw.items()},
    "detrend": {name: roles.Detrend().fit_transform(X) for name, X in raw.items()},
}
answer = compare_preprocessings(raw, preprocessed, components=10, neighbors=10)

pandas.DataFrame(answer["measures"])  # each dataset before and after
pandas.DataFrame(answer["pairs"])     # distances side by side
pandas.DataFrame(answer["summary"])   # mean improvements, best first
chart("preprocessing_planes", answer)
```

| Chart | Shows |
| --- | --- |
| `preprocessing_planes` | The samples of all datasets on their two common principal components |
| `preprocessing_measures` | How much of the structure of a dataset each preprocessing keeps: 1 is all of it |
| `dataset_distances` | The distance between two datasets, raw and after each preprocessing |

Keep the samples of each dataset in the same order. Each dataset needs more than twice as many rows
as `neighbors`. The ranking uses `centroid_improvement` by default. Pass `metric="spread_improvement"`
to rank by spread. An improvement of 0.25 means the distance fell by a quarter. A zero raw distance
has no ratio. The mean omits those pairs and the sample deviation needs at least two ratios.

A distance is in the unit of the spectra. SNV gives values near 1 and a derivative gives small ones, so a
derivative has small distances whatever it does. Compare preprocessings that give values of the same size.
A distance is measured on the `components` common components: it does not count a difference outside them.

## The diagram of a run

```python
chart("pipeline_diagram", result).save("pipeline.svg")
chart("branch_summary", branched, scope="cv", partition="val")
```

Each box shows the shape after a step. For the summary, `branched` is a run with a model in each branch.

![Diagram of a pipeline with two branches](../../assets/run_diagram.png)

![Summary of the branches](../../assets/branch_summary.png)

## Classes

For a classification run `classes`, the axes show the class names.

```python
chart("confusion_matrix", classes, k=4)
```

![Confusion matrix](../../assets/confusion_matrix.png)

The matrix counts the test rows of the final model. A run without test rows shows the validation predictions of all its folds.
With `scope="cv"` it shows one fold, which the title names.

## Several scans of a sample

For a run `scans` with a `sample_id` column, join the predictions of each sample before drawing.

```python
chart("top_models", scans, by_repetition="sample_id")
```

Use `by_repetition=True` to join the repetitions declared by the dataset. With either form,
`repetition_method` is `"mean"`, `"median"` or `"vote"`, and `repetition_exclude_outliers=True` leaves out the
scans that are far from the others. By default the method is that of the run, for every column: the one declared by the dataset,
else for classes the vote when the dataset declares repetitions, else the mean. For classes, `"mean"` takes the largest mean
probability. In a heatmap, `aggregate` combines the scores in each cell.

## Charts of a dataset

```python
from nirs4all.data import DatasetConfigs

dataset = DatasetConfigs("sample_data/regression.yaml").get_dataset_at(0)
chart("spectra", dataset=dataset, partition="train").save("spectra.svg")
chart("targets", dataset=dataset).save("targets.svg")
chart("spectral_distribution", dataset=dataset).save("distribution.svg")
```

By default `folds` shows the folds of the dataset. Give the recipe and the same optional
`random_state` as in `run` to see its folds before fitting a model. A splitter that reads
spectra sees the preprocessing steps before it.

```python
preview = chart("folds", dataset=dataset, pipeline=recipe, random_state=7)
for fold in preview.description["folds"]:
    print(fold["fold_id"], fold["train_sample_ids"], fold["validation_sample_ids"])
```

To see the rows that a run removed or its copies, see {doc}`in_pipeline_charts`.

![Range, quartiles and mean of the spectra](../../assets/spectral_distribution.png)

## Your own chart

Give `renderer` a function of one chart description. Core computes the numbers and calls the
function when you ask for a picture. For example, draw the lines of the first series with matplotlib:

```python
from matplotlib.figure import Figure
from nirs4all import chart

def draw(description):
    panel = description["panels"][0]
    lines = panel["series"][0]
    figure = Figure()
    axes = figure.subplots()
    for row in lines["y"]:
        axes.plot(lines["x"], row)
    axes.set(xlabel=panel["x"]["label"], title=f"{len(lines['y'])} spectra")
    return figure

picture = chart("spectra", dataset=dataset, renderer=draw)
picture.save("spectra.pdf")
```

A chart step takes the same function, `{"chart_2d": {"renderer": draw}}`. For a recipe in a file,
name the function, for example `"python:my_package.draw"`. You can also name an operator of another
language, such as `"r:mypackage::draw"`, `"octave:my_draw"` or `"javascript:./draw.js#bars"`, with its
[host program](https://github.com/GBeurier/nirs4all-core/blob/main/docs/host_programs.md).

A function can also return a dictionary such as `{"format": "svg", "content": svg_text}`. The
content is text or bytes, and the format is `svg`, `png`, `pdf` or `html`. It must match the file
extension, `.svg()` or `.png()` that you ask for. Recipe pictures use the returned format, or PNG
for a figure. If drawing fails, the warning names the renderer and the run keeps its results.
Only draw descriptions from a trusted source.

To work directly with the rows of the run, use `result.filter()`:

```python
import pandas as pd

rows = result.filter(partition="val", fold_id="avg")
table = pd.DataFrame({"model": row["model_name"], "rmse": row["scores"]["val"]["rmse"]} for row in rows)
table.boxplot(column="rmse", by="model")
```

```{seealso}
**Related Examples:**
- [U04: Visualization](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U04_visualization.py) - All charts of a run
- [U02: Basic Regression](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U02_basic_regression.py) - Charts of a first run
```

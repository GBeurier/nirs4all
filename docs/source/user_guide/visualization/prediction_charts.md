# Charts of Results

The results draw themselves: call `chart` on a selection of models, on one model, or on predictions. Each language draws the
same numbers.

```python
import nirs4all

result = nirs4all.run(pipeline, "sample_data/regression.yaml", random_state=1)

result.best.chart("measured_predicted", file="best.svg")          # one model
result.models.chart("top_models", n=3, file="top_models.svg")     # several models
result.best.predictions("test").chart("residuals")                # the rows that you choose
```

![Top models](../../assets/top_models.png)

Select first, then draw: `result.models.filter(dataset="wheat").chart("score_heatmap")`.

| Name | Shows |
| --- | --- |
| `measured_predicted` | Predicted against measured values |
| `residuals` | Predicted minus measured values, along the predicted ones. `x="measured"` changes the axis |
| `top_models` | Both of them, for the best models |
| `confusion_matrix` | Measured classes in the rows and predicted classes in the columns |
| `score_heatmap` | One score for each pair of models, datasets, preprocessings, folds or parameters |
| `score_distribution` | A histogram of the scores |
| `candlestick` | The range, the quartiles and the mean of the scores of each group |
| `score_bars` | One bar for each model, the best first |
| `branch_summary` | A table of the scores of each branch |
| `pipeline_diagram` | The steps, branches and merges of the run of the best model |
| `folds`, `targets` | The folds and the measured values of this run |

Predictions have `measured_predicted`, `residuals`, `top_models` and `confusion_matrix`.

`nirs4all.chart` draws what is not a result: see [Charts of a dataset](#charts-of-a-dataset) and
[Compare preprocessings](#compare-preprocessings).

## Save, show or change a chart

```python
drawn = result.models.chart("top_models", n=3)
drawn.save("chart.svg")     # or .png
figure = drawn.figure()     # a matplotlib figure of the same numbers, to show or to change
figure.axes[0].set_title("Protein")
figure.savefig("chart.pdf")
drawn.description           # the numbers, axes, units and colours, as a dictionary
```

A notebook shows the picture when a cell ends with `drawn`.

## Choose what is shown

| Option | Values | Without it |
| --- | --- | --- |
| `partition` | One or several of `"cv"`, `"validation"`, `"test"`, `"train"` | All those that the model has. A confusion matrix shows the test rows, or else those of the cross-validation |
| `score` | A score, such as `"cv.r2"`. `score_bars` and `score_distribution` take a list | The score that chose |
| `n` | The number of models | 1 for `measured_predicted` and `residuals` when nothing is selected, else 5 |
| `by` | The score that ranks the models | The order of the selection |
| `each` | One panel, or `n` models, for each value of a field, such as `"dataset"` | |
| `x`, `y` | The axes of `score_heatmap`: a field of a model (`"name"`, `"preprocessings"`, `"dataset"`, `"branch"`, `"params.n_components"`), `"fold"`, `"partition"` or `"target"`. `candlestick` uses `x` only | `"name"` for `y` |
| `cell` | How a cell of a heatmap joins its scores: `"mean"`, `"median"`, `"best"`, `"worst"` | `"mean"` |
| `show` | `"value"` or `"relative"`: the position between the worst and the best one. For a confusion matrix, the percentage of the measured class | `"value"` |
| `scale` | The colours go over `"all"` the chart, each `"column"` or each `"row"` | `"all"` |
| `order` | The order of the rows of a heatmap: `"name"`, `"mean"`, `"median"`, or a column | `"name"` |
| `folds` | `True`: each fold is one score, in `score_distribution`, `candlestick` and `branch_summary` | `False` |
| `bins` | The number of bars of a histogram | 20 |
| `clip` | Leaves out of the axis the scores farther than this number of interquartile ranges from the quartiles | 1.5 |
| `style` | `{"colors": {"test": "#d62728"}, "legend": False}` | |

An unknown option is refused, with the list of the known ones.

Rank by a `cv` score: a model chosen on the test rows looks better than it is.

When two models have the same name, the title adds what tells them apart, for example their preprocessing.

```python
# The test rows of the three best models, ranked by the R2 of the cross-validation
result.models.sort("cv.r2").chart("top_models", n=3, partition="test")

# Preprocessings and numbers of components
result.models.chart("score_heatmap", x="params.n_components", y="preprocessings")

# Models and folds
result.models.chart("score_heatmap", x="fold", y="name")

# The scores of all the folds
result.models.chart("score_distribution", score="cv.r2", folds=True)

# The spread of the fold scores of each model
result.models.chart("candlestick", folds=True)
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
result.best.chart("pipeline_diagram", file="pipeline.svg")
branched.models.chart("branch_summary", folds=True)
```

Each box shows the shape after a step. For the summary, `branched` is a run with a model in each branch.

![Diagram of a pipeline with two branches](../../assets/run_diagram.png)

![Summary of the branches](../../assets/branch_summary.png)

## Classes

For a classification run `classes`, the axes show the class names.

```python
classes.models.chart("confusion_matrix", n=4)
classes.best.chart("confusion_matrix", show="relative")
```

![Confusion matrix](../../assets/confusion_matrix.png)

The matrix counts the test rows of the refit. A run without test rows shows the cross-validation predictions of all its folds.
`partition="cv"` asks for these.

## Several scans of a sample

For a run `scans` whose dataset declares its repetitions, join the predictions of each sample before you draw:

```python
scans.models.average_scans().chart("top_models")
```

`average_scans(by="sample_id")` names the metadata column when the dataset does not declare it. {doc}`/user_guide/data/aggregation`
has the other options.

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
preview = chart("folds", dataset=dataset, pipeline=pipeline, random_state=7)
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
[host program](https://github.com/GBeurier/nirs4all/blob/main/core/docs/host_programs.md).

A function can also return a dictionary such as `{"format": "svg", "content": svg_text}`. The
content is text or bytes, and the format is `svg`, `png`, `pdf` or `html`. It must match the file
extension, `.svg()` or `.png()` that you ask for. Recipe pictures use the returned format, or PNG
for a figure. If drawing fails, the warning names the renderer and the run keeps its results.
Only draw descriptions from a trusted source.

The charts of results take `renderer` too: `result.best.chart("residuals", renderer=draw)`.

To draw with your own tools, take the numbers from a table:

```python
table = result.models.folds()                       # one line for each fold of each model
table.boxplot(column="cv.rmse", by="model")
```

```{seealso}
**Related Examples:**
- [U04: Visualization](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U04_visualization.py) - All charts of a run
- [U02: Basic Regression](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U02_basic_regression.py) - Charts of a first run
```

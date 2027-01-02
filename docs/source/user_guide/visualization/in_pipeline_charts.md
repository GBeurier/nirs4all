# In-Pipeline Charts

A chart step draws the rows of a run at its place in the recipe. Core computes the chart, and `run` writes the
picture in the workspace.

| Step | Chart |
|------|-------|
| `chart_2d` | The spectra |
| `chart_3d` | The spectra, along the target in a third dimension |
| `spectral_distribution` | The range, the quartiles and the mean of the training and validation spectra of each fold, and of the training and test spectra. The copies of an augmentation are left out: `augment_chart` shows them |
| `y_chart`, or `chart_y` | The target values. After `y_processing`, those that the model learns |
| `fold_chart`, or `chart_fold` | The training and validation rows of each fold, with the colors of the targets |
| `fold_<column>` | The folds, with the colors of a metadata column, such as `fold_breed` |
| `exclusion_chart` | The rows that the `exclude` steps before it removed, among those that stay |
| `augment_chart` | The copies of `sample_augmentation` over their originals |
| `augment_details_chart` | The originals, then the copies of each operator |

```python
from n4m import roles
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit

pipeline = [
    "chart_2d",
    "y_chart",
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
    "fold_chart",
    roles.SNV(),
    {"model": PLSRegression(n_components=10)},
]

result = nirs4all.run(
    pipeline=pipeline,
    dataset="sample_data/regression.yaml",
    workspace_path="workspace",
)
# The pictures are in workspace/charts/
```

```{figure} ../../assets/chart_2d.png
:align: center
:width: 90%
:alt: 2D Spectra Chart

`chart_2d`: the spectra, with the wavenumbers on the horizontal axis.
```

```{figure} ../../assets/y_chart.png
:align: center
:width: 90%
:alt: Y Distribution Chart

`y_chart`: the target values.
```

```{figure} ../../assets/fold_chart.png
:align: center
:width: 90%
:alt: Fold Chart

`fold_chart`: the training (T) and validation (V) rows of each fold.
```

## Where to write a chart

A chart shows what the next step receives in the final fit, the one on all training rows. A preprocessing step
before it is fitted on the training rows only, and the test rows are transformed with it. The chart has a panel for
each source and for each branch that is open, so write it after the branch and not inside it. After a choice such as `_or_`, it shows the choice that won.

```python
import numpy as np
import nirs4all
from n4m import roles
from sklearn.model_selection import KFold

rng = np.random.default_rng(0)
X = rng.normal(size=(60, 50)).cumsum(axis=1)
y = X[:, 10] + rng.normal(0, 0.1, 60)
y[7] = 80.0

pipeline = [
    {"exclude": roles.YOutlierFilter()},
    "exclusion_chart",
    {"chart_2d": {"include_excluded": True, "highlight_excluded": True}},
    {"sample_augmentation": {"transformers": [roles.GaussianNoise()], "count": 2}},
    "augment_chart",
    KFold(3),
    roles.SNV(),
    "chart_2d",
    {"model": roles.Ridge()},
]
result = nirs4all.run(pipeline, (X, y), workspace_path="workspace")
```

![Rows that an exclude step removed](../../assets/exclusion_chart.png)

![Copies over their originals](../../assets/augment_chart.png)

![The copies of each operator](../../assets/augment_details_chart.png)

After an `exclude`, a chart leaves the removed rows out. `include_excluded` shows them too, and `highlight_excluded`
gives them their own colour. `chart_2d` and `y_chart` have these two options. A chart before the splitter shows no fold.
Write such a chart before a step that changes the columns, because a removed row does not
go through the next steps.

`exclusion_chart` takes these options:

| Option | Values | Without it |
|---|---|---|
| `color_by` | `"status"` (kept or removed), `"y"` (the target; the removed rows are crosses) or `"reason"` (the filter that removed the row) | `"status"` |
| `n_components` | 2, or 3 for the three planes of the first three principal components | 2 |
| `partition` | `"train"`, or `"all"` to add the test rows | `"train"` |
| `title` | The title of the picture | ``Rows removed by `exclude` `` |
| `show_legend` | `True` or `False` | `True` |

`augment_chart` and `augment_details_chart` take these options:

| Option | Values | Without it |
|---|---|---|
| `max_samples` | The largest number of originals, and of copies, in one panel | 50 |
| `alpha_original`, `alpha_augmented` | The opacity of the lines, from 0 to 1 | 1 |

The lines that `max_samples` keeps are at equal distances in the order of the targets, so a second run shows the same
ones. The title gives the numbers, such as `50 of 220 copies shown`.

```python
[
    {"exclude": roles.YOutlierFilter()},
    {"exclusion_chart": {"color_by": "y", "partition": "all", "title": "Outliers of the target"}},
    {"sample_augmentation": {"transformers": [roles.GaussianNoise()], "count": 2}},
    {"augment_chart": {"max_samples": 20, "alpha_augmented": 0.4}},
]
```

A chart never changes a fit, a fold or a score. A chart that cannot be drawn leaves the run as it is, and
`result.notices` says why: for example, a run with `refit=False` has no final fit to show.

## Show or skip the charts

| Option of `run` | Effect |
|---|---|
| `save_charts=False` | The chart steps draw nothing |
| `save_artifacts=False` | The pictures are written, and the run is not saved |
| `plots_visible=True` | The charts also open in windows |

## See Also

- {doc}`prediction_charts` - Charts of the results of a run, and its diagram
- {doc}`shap` - Explanation of a model
- {doc}`/user_guide/preprocessing/overview` - Preprocessing techniques

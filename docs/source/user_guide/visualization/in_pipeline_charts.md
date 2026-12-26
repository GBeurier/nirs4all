# In-Pipeline Charts

A chart step draws the dataset of a run. Core computes the chart, and `run` writes the picture in the workspace.

| Step | Chart |
|------|-------|
| `chart_2d` | The spectra |
| `chart_3d` | The same chart as `chart_2d` |
| `y_chart`, or `chart_y` | The target values |
| `fold_chart`, or `chart_fold` | The training and validation rows of each fold, with the colors of the targets |
| `fold_<column>` | The folds, with the colors of a metadata column, such as `fold_breed` |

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

A chart shows the rows of the dataset, so write it before the steps that change them. `run` refuses
`chart_2d` after a preprocessing step, and any chart after `exclude` or `sample_augmentation`. A chart step
has no options.

To look at prepared spectra, apply the step to the dataset and draw the result:

```python
import numpy as np
from n4m import roles
from nirs4all.data import SpectroDataset
from nirs4all.visualization import chart

spectra = np.random.default_rng(0).normal(size=(20, 50)).cumsum(axis=1)
prepared = SpectroDataset("after_snv")
prepared.add_samples(roles.SNV().fit_transform(spectra), {"partition": "train"})
prepared.add_targets(spectra[:, 10])

chart("spectra", dataset=prepared).save("after_snv.svg")
```

## Show or skip the charts

| Option of `run` | Effect |
|---|---|
| `save_charts=False` | The chart steps draw nothing |
| `plots_visible=True` | The charts also open in windows |

## See Also

- {doc}`prediction_charts` - Charts of the results of a run
- {doc}`shap` - Explanation of a model
- {doc}`/user_guide/preprocessing/overview` - Preprocessing techniques

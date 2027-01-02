# Multi-Source Pipelines

Work with multiple data sources (sensors, instruments, modalities) in a single pipeline.

## Overview

Multi-source datasets combine data from different origins:
- **NIR + Raman**: Complementary spectroscopy techniques
- **Portable + Benchtop**: Same sensor type, different instruments
- **Spectra + Metadata**: Spectral data with chemical markers or sensor readings

Two steps prepare the sources separately and join them again:
- **`{"branch": {"by_source": True, "steps": {...}}}`**: Apply different preprocessing to each source
- **`{"merge": {"sources": "concat"}}`**: Put the prepared features side by side

For images, series and tables with words, see {doc}`/user_guide/data/multimodal`.

## Loading Multi-Source Data

### From arrays

```python
dataset = {"X": [X_nir, X_markers], "y": y}
```

### From files

```python
import nirs4all
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.linear_model import Ridge
from n4m import roles
from nirs4all.data import DatasetConfigs

dataset = DatasetConfigs({
    "train_x": ["nir_spectra.csv", "markers.csv"],
    "train_y": "targets.csv",
})
```

Row *i* of every file describes the same sample. The sources can have different
numbers of features and different headers.

In these two forms, the sources are named `source_0`, `source_1`, and so on, in
the order of the list, so give them in the order of the training when you predict. With
`DatasetConfigs.from_io`, the name of a source is its `id` in the specification. Write this
name in the recipe. A saved model then finds its sources by their names, in any order.

(sources-aligned-by-sample)=
### From arrays aligned by sample

A `MultimodalDataset` joins the sources by the names of the samples, in any
order. Its sources can also be images or series:

```python
import numpy as np
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from nirs4all.operators.models import MultimodalRegressor

rng = np.random.default_rng(0)
samples = [f"sample-{i:02d}" for i in range(40)]
nir, markers = rng.normal(size=(40, 60)), rng.normal(size=(40, 4))
data = MultimodalDataset(
    {
        "nir": TensorSource(nir, samples, representation_id="tabular_numeric"),
        "markers": TensorSource(markers[::-1], samples[::-1], representation_id="tabular_numeric"),
    },
    sample_ids=samples,
    y=nir[:, 10] + markers[:, 0],
    target_names=["protein"],
    task_type="regression",
    partitions=["train"] * 30 + ["test"] * 10,
)
model = MultimodalRegressor(
    {"nir": make_pipeline(StandardScaler(), PCA(5)), "markers": StandardScaler()},
    Ridge(),
)
result = nirs4all.run([KFold(3), {"model": model}], data)
print(result.best.score("cv.rmse"))
```

`MultimodalRegressor` gives one transform for each source, then one model on their
columns side by side. `MultimodalClassifier` does the same for classes. `TensorPCA` of
`nirs4all.operators.models` prepares images and series. The arguments that weight a
source, or accept samples that lack one, are in {doc}`/reference/models`.

## Source Branches

Each source gets its own steps:

```python
from n4m.roles import FirstDerivative

pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": {"by_source": True, "steps": {
        "source_0": [roles.SNV(), FirstDerivative()],
        "source_1": [StandardScaler()],
    }}},
    {"merge": {"sources": "concat"}},
    {"model": PLSRegression(n_components=10)},
]
```

```
Input Data
    │
    ├── source_0 ──► SNV → FirstDerivative ──┐
    │                                        ├──► [source_0 | source_1] ──► PLS
    └── source_1 ──► StandardScaler ─────────┘
```

Rules:

- Name every source of the dataset. A missing or unknown name is refused. Use an
  empty list for a source that needs no preparation.
- To apply the same steps to every source, pass a list:
  `{"branch": {"by_source": True, "steps": [roles.SNV()]}}`.
- The steps after the branch run on each source until the merge. Without a merge, each source has its own model.
- Write the merge when one model learns from all the sources. `{"merge": "concat"}` and `{"merge_sources": "concat"}`
  mean the same as `{"merge": {"sources": "concat"}}`.
- Steps can follow the merge, for example a scaler for all the joined features.
- A model, a choice of models or a second branch follows the merge.

Other merges than `concat`:

- `{"merge": {"sources": "stack"}}` gives a network one channel for each source. The sources need the same number of
  columns, and a model that reads a table refuses it.
- `{"merge": {"sources": "dict"}}` keeps the sources apart, for a model that reads them by name.
- `{"merge": {"sources": ["source_0"]}}` keeps the sources of the list, and leaves the others out.

`run` refuses the keyword `source_branch` and the merge options `average` and `weights`.

Without a source branch, each step still reads each source alone. `roles.SNV()`
normalizes the spectrum of each source, and `PCA(3)` learns three components for
each source, on the training rows of the fold. The model reads the prepared
sources side by side:

```python
pipeline = [roles.SNV(), KFold(n_splits=5), {"model": PLSRegression(n_components=10)}]
```

Three things join the sources: a merge of sources, a merge of features, and the
model. The steps after a merge read the joined row. To give the joined row to a
step, write the merge before it:

```python
pipeline = [{"merge_sources": "concat"}, roles.SNV(), KFold(n_splits=5), {"model": PLSRegression(n_components=10)}]
```

After branches with `{"merge": "features"}`, the columns come branch by branch,
and inside a branch source by source. `exclude`, `tag`, the condition of
`by_filter` and the splitters read the joined row.

## One Model per Source

End each source branch with a model, and fit a last model on their
out-of-fold predictions:

```python
pipeline = [
    KFold(n_splits=5, shuffle=True, random_state=42),
    {"branch": {"by_source": True, "steps": {
        "source_0": [roles.SNV(), PLSRegression(n_components=10)],
        "source_1": [StandardScaler(), Ridge()],
    }}},
    {"merge": "predictions"},
    {"model": Ridge()},
]
```

Without the last model, write `{"merge": "mean"}`: the run then gives the mean of the
models of the sources. For one separate model on each source, train each source as its own
dataset.

## Complete Example

```python
import nirs4all
import numpy as np
from n4m.roles import FirstDerivative
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
spectra = np.cumsum(rng.normal(size=(80, 120)), axis=1) + 50
markers = rng.normal(size=(80, 4))
y = spectra[:, 40] - spectra[:, 60] + 3 * markers[:, 0]


def pipeline(model):
    return [
        KFold(n_splits=5, shuffle=True, random_state=42),
        {"branch": {"by_source": True, "steps": {
            "source_0": [roles.SNV(), FirstDerivative()],
            "source_1": [StandardScaler()],
        }}},
        {"merge": {"sources": "concat"}},
        {"model": model},
    ]


result = nirs4all.run(
    [pipeline(PLSRegression(n_components=5)), pipeline(RandomForestRegressor(n_estimators=100, random_state=0))],
    {"X": [spectra, markers], "y": y},
)
for model in result.models.top(2):
    print(model.name, round(model.score("cv.rmse"), 3))
```

## Sources and Branches

| Concept | Sources | Branches |
|---------|---------|----------|
| **Dimension** | Data provenance | Processing strategy |
| **Origin** | Different sensors/files | Same data, different pipelines |
| **Created by** | The dataset | The `branch` step |
| **Use case** | Multi-instrument fusion | Algorithm comparison, stacking |

## Best Practices

1. **Match preprocessing to source**: Each source type has different noise characteristics
2. **Scale the sources**: Sources may have very different scales, and a wide source can dominate a linear model
3. **Check the gain**: Compare with a model trained on each source alone

## Troubleshooting

### "The source names must exactly match those of the dataset"
The names under `steps` are not the names of the sources. The message lists the
expected names.

### Sources have different sample counts
All sources must have the same number of rows, in the same sample order.

## See Also

- {doc}`/user_guide/data/loading_data` - Loading multi-source datasets
- {doc}`/user_guide/pipelines/branching` - Regular pipeline branching
- {doc}`/reference/pipeline_syntax` - Complete pipeline syntax reference

```{seealso}
**Related Examples:**
- [U03: Multi-Source](https://github.com/GBeurier/nirs4all/blob/main/examples/user/02_data_handling/U03_multi_source.py) - Basic multi-source data handling
- [D04: Merge Sources](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/01_advanced_pipelines/D04_merge_sources.py) - Advanced multi-source branching and merging
```

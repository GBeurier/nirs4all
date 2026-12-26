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

## Loading Multi-Source Data

### From arrays

```python
dataset = {"X": [X_nir, X_markers], "y": y}
```

### From files

```python
from nirs4all.data import DatasetConfigs

dataset = DatasetConfigs({
    "train_x": ["nir_spectra.csv", "markers.csv"],
    "train_y": "targets.csv",
})
```

Row *i* of every file describes the same sample. The sources can have different
numbers of features and different headers.

In these two forms, the sources are named `source_0`, `source_1`, and so on, in
the order of the list. With `DatasetConfigs.from_io`, you can also use the `id` of
each source in the specification, and a saved model finds its sources by their `id`, in
any order. An `id` such as `source_1` still means the second source, so choose other names.
Without an `id`, give the sources in the order of the training.

Core does not write the model file of several sources yet. Give
`save_artifacts=False` to `run`: the scores and the predictions of the run stay
complete, and the final model predicts while the result is open.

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
result = nirs4all.run([KFold(3), {"model": model}], data, save_artifacts=False)
print(result.cv_best_score)
```

`MultimodalRegressor` gives one transform for each source, then one model on their
columns side by side. `MultimodalClassifier` does the same for classes. They stand
for the source branch, the merge and the model of the next section. `TensorPCA` of
`nirs4all.operators.models` prepares images and series.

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
- Write the merge when one model learns from all the sources. `{"merge": "concat"}` and `{"merge_sources": "concat"}`
  mean the same as `{"merge": {"sources": "concat"}}`.
- Steps can follow the merge, for example a scaler for all the joined features.
- One model follows the merge. Give one pipeline per model to compare models.

`run` refuses the keyword `source_branch`, and the merge options `stack`,
`average`, `dict`, `weights` and lists of selected sources. To leave a source
out, load the dataset without it.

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

Without the last model, the run gives one model per source. Remove the merge, or
write `{"merge": {"sources": "concat"}}`. A source can then hold choices, such as
`{"_or_": [roles.SNV(), StandardScaler()]}`. Each source keeps the choice with the
best validation score of its own model.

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
    save_artifacts=False,
)
for row in result.top(2, fold_id="avg"):
    print(row["model_name"], round(row["val_score"], 3))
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
- [U03: Multi-Source](../../../examples/user/02_data_handling/U03_multi_source.py) - Basic multi-source data handling
- [D04: Merge Sources](../../../examples/developer/01_advanced_pipelines/D04_merge_sources.py) - Advanced multi-source branching and merging
```

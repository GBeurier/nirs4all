# Sample Repetition & Aggregation

## Overview

In NIRS applications, it's common to have multiple spectral measurements (repetitions) for the same physical sample. For example:

- 4 scans per soil sample to reduce measurement noise
- Multiple measurements at different positions on a grain sample
- Repeated measurements for quality control

The **repetition** feature handles this by:

1. **Fold grouping**: Keeping all spectra from the same sample in the same cross-validation fold (prevents data leakage)
2. **One prediction for each sample**: the predictions of its scans are joined, and you can read the error by sample beside the error by scan

Setting `repetition` automatically enables both behaviors. You only need a single parameter.

`repetition` alone gives no weights: the model learns from every spectrum with weight 1, so a sample with more spectra counts more.

## Quick Start

```python
import nirs4all
from nirs4all.data import DatasetConfigs
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

# Define dataset with repetition column
dataset = DatasetConfigs(
    "path/to/spectra",
    repetition="sample_id"  # Metadata column identifying physical samples
)

# Folds are grouped by sample_id, and per-sample scores are stored too
result = nirs4all.run(pipeline=[
    MinMaxScaler(),
    ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
    {"model": PLSRegression(n_components=10)}
], dataset=dataset, name="PLS", verbose=1)

# The error for each physical sample, and a chart with one point for each
result.best.average_scans().score("cv.rmse")
result.best.average_scans().chart("measured_predicted", file="samples.svg")
```

## Setting Repetition

### Via Constructor Parameter (Recommended)

```python
# Metadata file should contain a column like 'sample_id', 'ID', 'batch', etc.
dataset = DatasetConfigs("path/to/data", repetition="sample_id")
```

### Via Config Dictionary

```python
config = {
    "train_x": "data/spectra.csv",
    "train_y": "data/targets.csv",
    "train_m": "data/metadata.csv",  # Contains 'sample_id' column
    "repetition": "sample_id"
}

dataset = DatasetConfigs(config)
```

### Two Different Columns

The predictions can be joined by another column than the one that keeps rows together in the folds:

```python
dataset = DatasetConfigs("path/to/data", repetition="sample_id", aggregate="batch_id")
```

## Errors by Scan and by Sample

A run with `repetition` keeps the two scores. Say which one you read:

```python
best = result.best
best.score_on(unit="scan").score("cv.rmse")       # each scan counts once
best.score_on(unit="sample").score("cv.rmse")     # each sample counts once, with its mean prediction

result.models.report()                            # both, side by side
```

`average_scans` joins the scans after the run, for the scores, the tables and the charts that follow:

```python
per_sample = result.models.average_scans()
per_sample.sort("cv.rmse").table()
per_sample.chart("top_models", n=5, file="top_models.svg")

rows = result.best.predictions("cv").average_scans()
rows.table()                                      # one line for each sample
rows.n_scans                                      # the number of scans of each sample
```

| Option of `average_scans` | Meaning |
| --- | --- |
| `by` | The metadata column that names the sample, when the dataset does not declare it. A list names several |
| `method` | `"mean"`, `"median"` or `"vote"` |
| `exclude_outliers=True` | Leaves out a scan that is far from the others of its sample, with the rule of [the method](#aggregation-method) |
| `outlier_level` | The level of this rule, 0.95 by default |
| `weights` | The metadata column that says how much each scan counts in a mean |

This changes the scores that you read. The fitted models and the choice of the run stay the same.

```{warning}
If the run did not know the repetitions, the scans of one sample can be in several folds. The model then learned from the sample that it
predicts, and the error of the cross-validation is too small, also after `average_scans(by=...)`. Declare `repetition` and run again.
```

## Multi-Dataset Configuration

Different datasets can have different repetition columns:

```python
config1 = {
    "train_x": "dataset1/spectra.csv",
    "train_y": "dataset1/targets.csv",
    "train_m": "dataset1/metadata.csv",
    "repetition": "sample_id"
}

config2 = {
    "train_x": "dataset2/spectra.csv",
    "train_y": "dataset2/targets.csv",
    "train_m": "dataset2/metadata.csv",
    "repetition": "batch_number"
}

dataset = DatasetConfigs([config1, config2])
```

Alternatively, use a list:

```python
dataset = DatasetConfigs(
    [config1, config2],
    repetition=["sample_id", "batch_number"]
)
```

## Priority Resolution

When repetition/aggregation is specified in multiple places, the priority order is:

1. **Constructor parameter** (highest priority)
2. **Config dictionary** (lower priority)

```python
config = {
    "train_x": "...",
    "repetition": "sample_id"  # Config-level setting
}

# Constructor parameter overrides config dict
dataset = DatasetConfigs(config, repetition="batch_id")  # Uses "batch_id"
```

### Automatic Linking

- Setting `repetition` automatically enables aggregation with the same column
- Setting `aggregate` (string) automatically enables fold grouping with the same column
- You can override this by setting both `repetition` and `aggregate` to different values
- `group_by` in a dataset is another name of `aggregate`, and gives a warning. To keep groups together in the folds, also beside `repetition`, write `{"split": KFold(5), "group_by": "batch"}` in the pipeline

## Aggregation Algorithm

For regression, nirs4all takes the mean or median of each sample's predictions and of its measured values.
For classification, `"mean"` selects the class with the highest mean probability. Without probabilities,
the scans vote. With `"vote"`, the most frequent prediction wins even when probabilities are available.

## Complete Example

```python
"""
Example: Soil Analysis with Multiple Scans per Sample
Each soil sample has 4 spectral scans to reduce measurement noise.
"""

import nirs4all
from nirs4all.data import DatasetConfigs
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

# Dataset config with aggregation
dataset = DatasetConfigs(
    {
        "train_x": "soil_data/spectra_train.csv",
        "train_y": "soil_data/targets_train.csv",
        "train_m": "soil_data/metadata_train.csv",  # Has 'sample_id' column
        "test_x": "soil_data/spectra_test.csv",
        "test_y": "soil_data/targets_test.csv",
        "test_m": "soil_data/metadata_test.csv",
    },
    aggregate="sample_id"
)

# Pipeline with hyperparameter search
pipeline = [
    MinMaxScaler(),
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
]

# Add models with different n_components
for n in [5, 10, 15, 20]:
    pipeline.append({"model": PLSRegression(n_components=n)})

# Run
result = nirs4all.run(pipeline=pipeline, dataset=dataset, name="SoilPLS", verbose=1)

# Read the results for each physical sample
by_sample = result.models.average_scans()
by_sample.sort("cv.rmse").table()
by_sample.chart("top_models", n=3, file="top_models.svg")
```

## Units That Count Once

A repetition keeps the scans of a sample together, and each scan counts once in the scores. When some plants have
15 rows and others have one, the scores follow the first ones. With a `plant` column, give every plant the same
weight in the scores of the run and in the choice of the best model:

```python
spectra = dataset.get_dataset_at(0)
spectra.set_independent_unit_ids("plant")
```

The rows of a unit must have one target, and stay in one partition. Use a splitter that keeps them in one fold, such as
`{"split": GroupKFold(3), "group_by": "plant"}`.

## Repetition Details

### Statistics and Groups

The loaded dataset knows how the spectra are distributed. `DatasetConfigs` only
describes the files, so load the dataset first:

```python
from nirs4all.data import DatasetConfigs

spectra = DatasetConfigs("path/to/data", repetition="sample_id").get_dataset_at(0)

stats = spectra.repetition_stats
print(f"Number of unique samples: {stats['n_groups']}")
print(f"Repetitions per sample: {stats['min']}-{stats['max']} (avg: {stats['mean']:.1f})")
print(f"Variable counts: {stats['is_variable']}")

groups = spectra.repetition_groups  # sample identifier -> row numbers
```

`stats` also holds `std`, the standard deviation of the counts.

### Aggregation Method

| `aggregate_method` | Prediction of a sample |
|--------|----------|
| `"mean"` (default for regression) | Mean prediction or class with the highest mean probability |
| `"median"` | Median prediction for regression |
| `"vote"` (default for classes) | Most frequent predicted class |

`aggregate_exclude_outliers=True` leaves out the predictions that lie far from
the others of the same sample. The rule is the modified z-score,
`0.6745 * (prediction - median) / MAD`, where MAD is the median absolute deviation
from the median. A prediction is left out if the absolute value is above 3.5. The
rule needs more than two spectra per sample. It does not apply to classes:

```python
dataset = DatasetConfigs(
    "path/to/data",
    repetition="sample_id",
    aggregate_method="median",
    aggregate_exclude_outliers=True,
)
```

These settings decide how the run joins the scans. The options of `average_scans` change them for what you read. Without any
setting, every scan counts, and the mean is used. For classes, the scans vote when the dataset declares a
`repetition`: write `average_scans(method="mean")` for the mean probability.

## Properties and Methods Reference

These belong to `SpectroDataset`, the loaded dataset. `DatasetConfigs` accepts
the same settings as constructor options.

### Properties

- `dataset.repetition` → Optional[str]

  Get the column name identifying sample repetitions.

- `dataset.repetition_groups` → Dict[Any, List[int]]

  Get sample groups by repetition column (mapping of sample IDs to row indices).

- `dataset.repetition_stats` → Dict[str, Any]

  Get statistics about repetition counts (n_groups, min, max, mean, std, is_variable).

- `dataset.aggregate` → Optional[str]

  Get the metadata column that names the samples whose predictions are joined, or None.

- `dataset.aggregate_method` → str

  Get the aggregation method ('mean', 'median' or 'vote').

- `dataset.aggregate_exclude_outliers` → bool

  Get whether outliers are left out before the aggregation.

### Methods

- `dataset.set_repetition(column: Optional[str])` → None

  Set the column name identifying sample repetitions. Pass None to disable. Note: when using `DatasetConfigs(repetition=...)`, aggregation is automatically enabled.

- `dataset.set_independent_unit_ids(column: Optional[str])` → None

  Name the metadata column whose rows count once in the scores. `dataset.independent_unit_ids` reads it.

- `dataset.set_aggregate(value: str | Literal[False] | None)` → None

  Join the predictions of the rows with the same value in a metadata column. Pass False to refuse the column that `repetition` gives. `True` and `"y"` are refused: two samples can have the same target, so it does not name the samples.

- `dataset.set_aggregate_method(value: Optional[str])` → None

  Set aggregation method ('mean', 'median' or 'vote').

- `dataset.set_aggregate_exclude_outliers(value: bool, threshold: float = 0.95)` → None

  Leave out outliers before the aggregation, by the modified z-score. The only threshold is 0.95, which is the limit 3.5 of that score: another one is refused. See [Aggregation Method](#aggregation-method).

## See Also

- {doc}`/reference/predictions_api` - Predictions API reference
- {doc}`/user_guide/visualization/prediction_charts` - Visualization methods
- {doc}`/getting_started/index` - Quick start guide
- {doc}`signal_types` - Signal type detection and conversion

```{seealso}
**Related Examples:**
- [U04: Repetition Aggregation](https://github.com/GBeurier/nirs4all/blob/main/examples/user/05_cross_validation/U04_aggregation.py) - Handle repeated measurements with aggregation
- [U02: Group Splitting](https://github.com/GBeurier/nirs4all/blob/main/examples/user/05_cross_validation/U02_group_splitting.py) - Group-aware cross-validation
- [D03: Repetition Transform](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/05_advanced_features/D03_repetition_transform.py) - Advanced repetition handling strategies
```

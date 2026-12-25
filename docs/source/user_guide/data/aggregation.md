# Sample Repetition & Aggregation

## Overview

In NIRS applications, it's common to have multiple spectral measurements (repetitions) for the same physical sample. For example:

- 4 scans per soil sample to reduce measurement noise
- Multiple measurements at different positions on a grain sample
- Repeated measurements for quality control

The **repetition** feature handles this by:

1. **Fold grouping**: Keeping all spectra from the same sample in the same cross-validation fold (prevents data leakage)
2. **Prediction aggregation**: Combining predictions from multiple spectra into one prediction per physical sample, and storing the scores per sample beside the scores per spectrum

Setting `repetition` automatically enables both behaviors. You only need a single parameter.

`repetition` alone gives no weights: the model learns from every spectrum with weight 1, so a sample with more spectra counts more. See [Fit Influence](heterogeneous_repetitions.md#fit-influence) for equal weights.

## Quick Start

```python
import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.visualization.predictions import PredictionAnalyzer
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
    ShuffleSplit(n_splits=3, test_size=0.25),
    {"model": PLSRegression(n_components=10)}
], dataset=dataset, name="PLS", verbose=1)

# Create analyzer with same aggregate setting
analyzer = PredictionAnalyzer(result.predictions, default_aggregate="sample_id")

# All plots now use aggregation by default
fig = analyzer.plot_top_k(k=5)  # Automatically aggregated by sample_id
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

### Aggregate-Only (Without Fold Grouping)

In rare cases you may want aggregation with a different column than fold grouping, or aggregation by target values:

```python
# Aggregate by target values (y_true) — no fold grouping
dataset = DatasetConfigs("path/to/data", aggregate=True)

# Different columns for fold grouping and aggregation
dataset = DatasetConfigs("path/to/data", repetition="sample_id", aggregate="batch_id")
```

## Results per Sample

A run with `repetition` stores two sets of rows. The rows of a fold, such as
`fold_id="0"`, are scored per spectrum. The rows ending in `_agg`, such as
`fold_id="0_agg"`, are scored per sample, after the predictions of its spectra
are combined:

```python
for row in result.predictions.filter_predictions(partition="val"):
    if str(row["fold_id"]).endswith("_agg"):
        print(row["fold_id"], row["n_samples"], row["val_score"])
```

In an `_agg` row, only the score of its own partition is per sample: read
`val_score` on the `val` rows and `test_score` on the `test` rows.

`result.cv_best_score` and `result.best_score` are per spectrum, and the model is
selected on the score per spectrum. To rank by the score per sample, pass
`by_repetition` to `top`:

```python
result.top(5, rank_metric="rmse", by_repetition="sample_id")
```

All scores of these rows are per sample. The final model has no `val_score` there: its
validation score is the mean of the folds, per spectrum.

`aggregate="sample_id"`, the name that the charts use, gives the same result.

`aggregate=True` adds no `_agg` rows. Pass `by_repetition="y"` to `top`, or
`default_aggregate="y"` to the analyzer.

## Visualization with Aggregation

### Automatic Aggregation via `default_aggregate`

When you set `default_aggregate` on the analyzer, all visualization methods use it automatically:

```python
# Get aggregate setting from last run
analyzer = PredictionAnalyzer(result.predictions, default_aggregate="sample_id")

# All these plots use aggregation automatically
fig1 = analyzer.plot_top_k(k=5)
fig2 = analyzer.plot_histogram()
fig3 = analyzer.plot_heatmap('model_name', 'preprocessings')
fig4 = analyzer.plot_candlestick('model_name')
```

### Overriding the Default

You can override the default for specific plots:

```python
# Use default aggregation
fig1 = analyzer.plot_top_k(k=5)

# Override: disable aggregation for this plot
fig2 = analyzer.plot_top_k(k=5, aggregate='')

# Override: use different aggregation column
fig3 = analyzer.plot_top_k(k=5, aggregate='batch_id')
```

### Manual Aggregation per Plot

Without setting a default, specify aggregation per method call:

```python
analyzer = PredictionAnalyzer(predictions)

# Explicit aggregation
fig = analyzer.plot_top_k(k=5, aggregate='sample_id')
fig = analyzer.plot_heatmap('model_name', 'preprocessings', aggregate='sample_id')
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

For **regression** tasks:
- Predictions for samples in the same group are averaged
- y_true values are also averaged (for consistent comparison)

For **classification** tasks:
- The predicted classes of the scans vote, and the most frequent class wins.
- A scikit-learn classifier with folds, a declared `repetition` and
  `aggregate_method="vote"` averages the class probabilities of the scans
  instead, and takes the most probable class. If validation folds overlap
  (`RepeatedKFold`), the validation rows `avg` and `w_avg` hold the votes of
  the folds and have no probabilities. For these two rows the scans vote.

## Complete Example

```python
"""
Example: Soil Analysis with Multiple Scans per Sample
Each soil sample has 4 spectral scans to reduce measurement noise.
"""

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.visualization.predictions import PredictionAnalyzer
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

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

# Analyze with aggregation
analyzer = PredictionAnalyzer(result.predictions, default_aggregate="sample_id")

# All visualizations use aggregated metrics
fig1 = analyzer.plot_top_k(k=3, rank_metric='rmse')
fig2 = analyzer.plot_heatmap('model_name', 'preprocessings')

plt.show()
```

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
| `"mean"` (default) | Average of the predictions of its spectra. For a classifier, the most frequent class |
| `"median"` | Median of the predictions, less sensitive to one bad scan. Class labels have no median: a warning is given and the most frequent label is used |
| `"vote"` | For classification. The class with the highest average probability if the run averages the probabilities, see [Aggregation Algorithm](#aggregation-algorithm). Otherwise the most frequent class |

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

These options change the `_agg` rows, and `top(by_repetition="sample_id")`
unless you pass `repetition_method`. For a classifier, `repetition_method` has no
effect: the `aggregate_method` of the dataset decides. The folds, the models and the
scores per spectrum stay the same.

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

  Get the aggregation setting ('y' for target-based, column name, or None).

- `dataset.aggregate_method` → str

  Get the aggregation method ('mean', 'median' or 'vote').

- `dataset.aggregate_exclude_outliers` → bool

  Get whether outliers are left out before the aggregation.

- `dataset.aggregate_outlier_threshold` → float

  Get the stored threshold (0-1). The scores per sample always use 0.95, which is the limit 3.5 of the modified z-score.

### Methods

- `dataset.set_repetition(column: Optional[str])` → None

  Set the column name identifying sample repetitions. Pass None to disable. Note: when using `DatasetConfigs(repetition=...)`, aggregation is automatically enabled.

- `dataset.set_aggregate(value: Union[str, bool, None])` → None

  Enable sample-level aggregation. Pass True for y-based aggregation, column name for metadata-based, or None to disable. Normally set automatically from `repetition`.

- `dataset.set_aggregate_method(value: Optional[str])` → None

  Set aggregation method ('mean', 'median' or 'vote').

- `dataset.set_aggregate_exclude_outliers(value: bool, threshold: float = 0.95)` → None

  Leave out outliers before the aggregation, by the modified z-score. See [Aggregation Method](#aggregation-method).

## See Also

- {doc}`/reference/predictions_api` - Predictions API reference
- {doc}`/user_guide/visualization/prediction_charts` - Visualization methods
- {doc}`/getting_started/index` - Quick start guide
- {doc}`signal_types` - Signal type detection and conversion

```{seealso}
**Related Examples:**
- [U04: Repetition Aggregation](../../../examples/user/05_cross_validation/U04_aggregation.py) - Handle repeated measurements with aggregation
- [U02: Group Splitting](../../../examples/user/05_cross_validation/U02_group_splitting.py) - Group-aware cross-validation
- [D03: Repetition Transform](../../../examples/developer/05_advanced_features/D03_repetition_transform.py) - Advanced repetition handling strategies
```

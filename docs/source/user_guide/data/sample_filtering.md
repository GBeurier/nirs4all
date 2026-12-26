# Sample Filtering User Guide

## Overview

Sample filtering in nirs4all provides a non-destructive mechanism for identifying and excluding problematic samples from training datasets. Unlike traditional data deletion, sample filtering marks samples as "excluded" in the indexer while preserving the original data, allowing for:

- **Reversibility**: Exclusions can be undone at any time
- **Auditability**: Full tracking of what was excluded and why
- **Non-destructive operations**: Original data remains intact

## Quick Start

### Basic Usage in Pipeline

```python
from n4m import roles
import nirs4all
from sklearn.model_selection import KFold
from sklearn.cross_decomposition import PLSRegression

result = nirs4all.run(pipeline=[
    {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.5)]},
    roles.SNV(),
    {"split": KFold(n_splits=5)},
    {"model": PLSRegression(n_components=5)},
], dataset="my_dataset", name="filtered_pipeline")
```

To see which rows a filter leaves out before a run, read [Compare Filters](#compare-filters).

## Available Filters

### Y-based Outlier Filters (YOutlierFilter)

Detect outliers based on target (y) values.

| Method | Description | Recommended Threshold |
|--------|-------------|----------------------|
| `iqr` | Interquartile Range | 1.5 (mild) to 3.0 (extreme) |
| `zscore` | Standard deviations from mean | 2.0 to 3.0 |
| `percentile` | Direct percentile cutoffs | 1-99 or 5-95 |
| `mad` | Median Absolute Deviation (robust) | 3.0 to 3.5 |

Without `threshold`, the filter uses 1.5 for `iqr`, 3 for `zscore` and 3.5 for `mad`.

**Examples:**

```python
from n4m import roles
# IQR method (default, robust to outliers)
filter_iqr = roles.YOutlierFilter(method="iqr", threshold=1.5)

# Z-score method (assumes normal distribution)
filter_zscore = roles.YOutlierFilter(method="zscore", threshold=3.0)

# Percentile method (exclude extreme 2%)
filter_pct = roles.YOutlierFilter(method="percentile", lower_percentile=1, upper_percentile=99)

# MAD method (most robust to outliers)
filter_mad = roles.YOutlierFilter(method="mad", threshold=3.5)
```

### X-based Outlier Filters (XOutlierFilter)

Detect outliers based on feature (spectral) patterns.

| Method | Description | Best For |
|--------|-------------|----------|
| `mahalanobis` | Distance from center in feature space | General use |
| `robust_mahalanobis` | Robust Mahalanobis (MinCovDet) | Data with existing outliers |
| `pca_residual` | Q-statistic from PCA reconstruction | High-dimensional data |
| `pca_leverage` | Hotelling's T² in PCA space | High leverage samples |
| `isolation_forest` | Ensemble anomaly detection | Complex patterns |
| `lof` | Local Outlier Factor | Local density anomalies |

**Examples:**

```python
from n4m import roles

# Mahalanobis distance. The default threshold follows the number of wavelengths
filter_maha = roles.XOutlierFilter(method="mahalanobis")

# PCA residual (for high-dimensional spectra)
filter_pca = roles.XOutlierFilter(method="pca_residual", n_components=10)

# Isolation Forest (ML-based)
filter_iso = roles.XOutlierFilter(method="isolation_forest", contamination=0.05)
```

### Spectral Quality Filter (SpectralQualityFilter)

Filter samples based on data quality metrics.

```python
from n4m import roles

# Default quality checks
filter_quality = roles.SpectralQualityFilter()

# Strict quality requirements
filter_strict = roles.SpectralQualityFilter(
    max_nan_ratio=0.01,      # Max 1% NaN allowed
    max_zero_ratio=0.1,      # Max 10% zeros allowed
    min_variance=1e-4,       # Minimum spectral variance
    max_value=4.0,           # Maximum absorbance (saturation)
    min_value=-0.5,          # Minimum absorbance
)
```

### High Leverage Filter (HighLeverageFilter)

Filter samples with high influence on model fitting.

```python
from n4m import roles

# Using multiplier of average leverage
filter_leverage = roles.HighLeverageFilter(threshold_multiplier=2.0)

# Using absolute threshold
filter_leverage_abs = roles.HighLeverageFilter(absolute_threshold=0.5)

# PCA-based for high-dimensional data
filter_leverage_pca = roles.HighLeverageFilter(method="pca", n_components=10)
```

### Metadata Filter (MetadataFilter)

Filter samples based on metadata column values.

```python
from nirs4all.operators.filters import MetadataFilter

# Exclude specific values
filter_meta = MetadataFilter(
    column="quality_flag",
    values_to_exclude=["bad", "corrupted", "uncertain"]
)

# Keep only specific values
filter_meta_keep = MetadataFilter(
    column="sample_type",
    values_to_keep=["control", "treatment"]
)

# Custom condition
filter_custom = MetadataFilter(
    column="temperature",
    condition=lambda x: 20 <= x <= 30  # Keep samples at 20-30°C
)
```

## Combining Filters

### Using CompositeFilter

```python
from n4m import roles
from nirs4all.operators.filters import CompositeFilter

# Combine multiple filters
composite = CompositeFilter(
    filters=[
        roles.YOutlierFilter(method="iqr", threshold=1.5),
        roles.YOutlierFilter(method="zscore", threshold=3.0),
    ],
    mode="any"  # Exclude if ANY filter flags the sample
)

# Mode options:
# - "any": Exclude if ANY filter flags (stricter)
# - "all": Exclude only if ALL filters flag (more lenient)
```

### In Pipeline

```python
from n4m import roles
pipeline = [
    {
        "exclude": [
            roles.YOutlierFilter(method="iqr", threshold=1.5),
            roles.SpectralQualityFilter(max_nan_ratio=0.05),
        ],
        "mode": "any",  # Combination mode
    },
    # ... rest of pipeline
]
```

## Pipeline Integration Options

Write the options beside `exclude`, in the same step.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `exclude` | filter or list | required | One filter, or a list of filters |
| `mode` | str | "any" | How to combine filters: "any" or "all" |

## Compare Filters

A filter gives a mask: `True` keeps the row. Compare several filters before you use them:

```python
from n4m import roles

filters = {
    "iqr": roles.YOutlierFilter(method="iqr", threshold=1.5),
    "zscore": roles.YOutlierFilter(method="zscore", threshold=3.0),
    "mad": roles.YOutlierFilter(method="mad", threshold=3.5),
}
flagged = {name: set((~rule.fit(X_train, y_train).get_mask(X_train, y_train)).nonzero()[0].tolist()) for name, rule in filters.items()}
for name, rows in flagged.items():
    print(f"{name}: {len(rows)} rows out, {sorted(rows)[:10]}")
```

## Best Practices

### 1. Start Conservative

Begin with lenient thresholds and tighten as needed:

```python
from n4m import roles
# Start with mild outlier detection
filter_obj = roles.YOutlierFilter(method="iqr", threshold=3.0)  # Very lenient

# After inspection, tighten if needed
filter_obj = roles.YOutlierFilter(method="iqr", threshold=1.5)  # Standard
```

### 2. Look Before You Exclude

Compute the mask, as in [Compare Filters](#compare-filters), or write `tag` in place of `exclude`: a tag marks
the rows and keeps them in the training.

### 3. Fit each threshold inside the training fold

Let the execution engine fit learned masks separately on each training
partition. Keep validation and retained test rows out of threshold estimation.
Group repeated observations of a physical sample in the same fold.
For a fixed quality rule on raw observations, use an ordered exclusion list
so missing and nonfinite values reach the retention operation.

### 4. Combine Multiple Criteria

Use composite filters for robust outlier detection:

```python
from n4m import roles
{
    "exclude": [
        roles.YOutlierFilter(method="iqr"),
        roles.SpectralQualityFilter(max_nan_ratio=0.05),
        roles.XOutlierFilter(method="mahalanobis"),
    ],
    "mode": "any",
}
```

## Edge Cases and Warnings

Methods checks the input shape and fitting requirements for the selected
criterion. Inspect the returned training mask before model fitting. A fit
with no retained rows cannot produce a model. Request `diagnostics=True`
on quality and outlier roles to inspect `fit_result_`.
## Troubleshooting

### Filter Not Detecting Outliers

- Check that y values have sufficient variance
- Verify filter is fitted before calling get_mask()
- Try different detection methods or thresholds
- Inspect filter statistics: `filter_obj.get_filter_stats(X, y)`

### Too Many Samples Excluded

- Increase threshold values
- Change from "any" to "all" mode in composite filters
- Review exclusion summary to identify aggressive filters

### Metadata Filter Not Working

- Ensure metadata is passed to get_mask(): `filter.get_mask(X, metadata=metadata)`
- Verify column name exists in metadata
- Check that metadata length matches sample count

## API Reference

### SampleFilter Base Class

All filters inherit from `SampleFilter` and provide:

| Method | Description |
|--------|-------------|
| `fit(X, y)` | Learn filter parameters from training data |
| `get_mask(X, y)` | Return boolean mask (True = keep) |
| `get_excluded_indices(X, y)` | Get indices of samples to exclude |
| `get_kept_indices(X, y)` | Get indices of samples to keep |
| `get_filter_stats(X, y)` | Get filtering statistics |

## See Also

- {doc}`/user_guide/augmentation/sample_augmentation_guide` - Adding synthetic samples
- {doc}`/user_guide/preprocessing/handbook` - Data preprocessing options
- {doc}`/reference/operator_catalog` - Complete operator reference

```{seealso}
**Related Examples:**
- [U03: Sample Exclusion](../../../examples/user/05_cross_validation/U03_sample_filtering.py) - Outlier detection with exclude keyword
- [U05: Tagging Analysis](../../../examples/user/05_cross_validation/U05_tagging_analysis.py) - Mark samples with tag for analysis
- [U06: Exclusion Strategies](../../../examples/user/05_cross_validation/U06_exclusion_strategies.py) - Advanced exclusion strategies
```

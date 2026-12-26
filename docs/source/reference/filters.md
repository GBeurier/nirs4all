# Filters Reference

A filter answers a concrete question about an observation: unusual target, unfamiliar spectrum, failed acquisition, influential position or ineligible metadata. A flag is evidence to inspect. Tagging keeps the row; exclusion omits flagged training rows from fitting. Neither proves the observation is wrong.

## Choose a criterion, then decide what its flag means

Read {doc}`nodes/tag` for the worked result figure, expected dimensions and exercises. Choose a family below to compare the enumerated operators.

## Same worked recipe in JSON, YAML and Python

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    {
      "tag": {
        "extreme_target": {
          "class": "n4m:filters.y_outlier",
          "params": {
            "method": "iqr",
            "threshold": 1.5
          }
        }
      }
    }
  ]
}
```
:::

:::{tab-item} YAML
:sync: yaml

```yaml
pipeline:
- tag:
    extreme_target:
      class: n4m:filters.y_outlier
      params:
        method: iqr
        threshold: 1.5
```
:::

:::{tab-item} Python
:sync: python

```python
from n4m import roles

pipeline = [{"tag": {"extreme_target": roles.YOutlierFilter(
    method="iqr", threshold=1.5)}}]
```
:::

::::

Use these operators with the nirs4all Python library. For recipes based on method IDs in R, Octave or WebAssembly, see {doc}`/guide/languages`.

---

## YOutlierFilter

Detects samples with outlier target (y) values.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `method` | `"iqr"` | Detection method: `"iqr"`, `"zscore"`, `"percentile"`, `"mad"` |
| `threshold` | `0` | Method-specific threshold (see below). `0` takes the published value: 1.5 for `"iqr"`, 3 for `"zscore"`, 3.5 for `"mad"` |
| `lower_percentile` | `1.0` | Lower cutoff for percentile method |
| `upper_percentile` | `99.0` | Upper cutoff for percentile method |

### Method Details

| Method | Threshold Meaning | Typical Values |
|--------|-------------------|----------------|
| `"iqr"` | Multiplier of the interquartile range | 1.5 (mild), 3.0 (extreme) |
| `"zscore"` | Number of standard deviations from mean | 2.0-3.0 |
| `"percentile"` | Uses `lower_percentile` and `upper_percentile` instead | 1-99, 5-95 |
| `"mad"` | Multiplier of Median Absolute Deviation | 3.0-3.5 |

---

## XOutlierFilter

Detects samples with outlier spectral features (X values).

| Parameter | Default | Description |
|-----------|---------|-------------|
| `method` | `"mahalanobis"` | Detection method (see below) |
| `threshold` | `None` | Detection threshold; `None` computes it (see below) |
| `n_components` | `0` | Number of PCA components (not for `"isolation_forest"` and `"lof"`); `0` chooses it |
| `contamination` | `0.1` | Expected outlier proportion (for `"isolation_forest"` and `"lof"`) |
| `seed` | `None` | Random seed; `None` takes `0` |
| `mcd_support_fraction` | `None` | Support fraction for robust covariance estimation |

### Method Details

| Method | Description | Key Parameters |
|--------|-------------|----------------|
| `"mahalanobis"` | Mahalanobis distance from center | `threshold` (default: square root of the 97.5% chi-square quantile) |
| `"robust_mahalanobis"` | Robust Mahalanobis using MinCovDet | `threshold`, `mcd_support_fraction` |
| `"pca_residual"` | Q-statistic (squared reconstruction error) | `n_components`, `threshold` |
| `"pca_leverage"` | Hotelling's T-squared in PCA score space | `n_components`, `threshold` |
| `"isolation_forest"` | Isolation Forest anomaly detection | `contamination`, `seed` |
| `"lof"` | Local Outlier Factor | `contamination` |

---

## SpectralQualityFilter

Detects samples with poor spectral quality.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_nan_ratio` | `0.1` | Maximum allowed NaN ratio per spectrum (0-1) |
| `max_zero_ratio` | `0.5` | Maximum allowed zero-value ratio |
| `min_variance` | `1e-8` | Minimum variance threshold (flags flat spectra) |
| `max_value` | `None` | Maximum allowed value (saturation detection) |
| `min_value` | `None` | Minimum allowed value |
| `check_inf` | `True` | Whether to check for infinite values |

---

## HighLeverageFilter

Detects high-leverage samples that may unduly influence model fitting.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `method` | `"hat"` | Leverage computation: `"hat"` (direct hat matrix) or `"pca"` (PCA-based) |
| `threshold_multiplier` | `2.0` | Multiple of average leverage used as threshold |
| `absolute_threshold` | `None` | Absolute threshold (overrides multiplier if set) |
| `n_components` | `0` | Number of PCA components (for `"pca"` method); `0` chooses it |

Common threshold guidelines:
- `threshold_multiplier=2.0` -- 2x average leverage (standard rule)
- `threshold_multiplier=3.0` -- 3x average leverage (conservative)
- `absolute_threshold=0.5` -- Fixed absolute threshold

---

## MetadataFilter

Filters samples based on metadata column values.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `column` | *(required)* | Metadata column name to filter on |
| `condition` | `None` | Callable returning True for samples to KEEP |
| `values_to_exclude` | `None` | List of values that should be excluded |
| `values_to_keep` | `None` | List of values that should be kept |
| `exclude_missing` | `True` | Exclude samples without a value |
| `reason` | `None` | Custom reason string for reports |
| `tag_name` | `None` | Custom tag name |

Usage examples (the callable condition is Python-only; value-list filters can be saved in recipes for the Python library):

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```python
from nirs4all.operators.filters import MetadataFilter

# Exclude specific values
MetadataFilter(column="quality_flag", values_to_exclude=["bad", "corrupted"])

# Keep only specific values
MetadataFilter(column="sample_type", values_to_keep=["control", "treatment"])

# Custom condition
MetadataFilter(column="temperature", condition=lambda x: 20 <= x <= 30)
```
:::
::::

In an `exclude` step, the rows of this filter leave the run before the folds, validation
rows included. The test rows stay. See {doc}`/reference/nodes/exclude`.

---

## CompositeFilter

Combines multiple filters with AND/OR logic.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `filters` | `None` | List of filters: `n4m` filters or `SampleFilter` instances |
| `mode` | `"any"` | Combination logic: `"any"` (OR) or `"all"` (AND) |
| `reason` | `None` | Custom reason string for reports |
| `tag_name` | `None` | Custom tag name |

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "class": "nirs4all.operators.filters.base.CompositeFilter",
  "params": {
    "filters": [
      "n4m:filters.y_outlier",
      "n4m:filters.spectral_quality"
    ]
  }
}
```
:::

:::{tab-item} YAML
:sync: yaml

```yaml
class: nirs4all.operators.filters.base.CompositeFilter
params:
  filters:
  - n4m:filters.y_outlier
  - n4m:filters.spectral_quality
```
:::

:::{tab-item} Python
:sync: python

```python
from n4m import roles
from nirs4all.operators.filters import CompositeFilter

composite = CompositeFilter(
    filters=[
        roles.YOutlierFilter(method="iqr"),
        roles.SpectralQualityFilter(),
    ],
    mode="any",  # Exclude if ANY filter flags the sample
)
```
:::

::::

---

## Tag vs Exclude Keywords

| Keyword | Behavior |
|---------|----------|
| `{"tag": filter}` | Marks samples with a tag for downstream analysis or branching. Samples are NOT removed from training. |
| `{"exclude": filter}` | Removes flagged samples from training data. Test samples are never excluded. |
| `{"exclude": [f1, f2], "mode": "any"}` | Multiple filters combined: `"any"` excludes if any filter flags, `"all"` excludes only if all filters flag. |

---

## See Also

- {doc}`../reference/pipeline_keywords` -- Full pipeline keyword reference (including `tag` and `exclude`)
- {doc}`../reference/splitters` -- Cross-validation splitters
- {doc}`../reference/transforms` -- Preprocessing transforms

## Read a flag as evidence, not a diagnosis

```{figure} /assets/guide/tag.svg
:alt: An IQR criterion flags target 50 while retaining the original observations.

Educational workflow result; read the accompanying explanation for scope and interpretation.
```

A criterion yields a flag and reason. Tagging preserves the observation;
exclusion changes the fitting population. Neither establishes that a
measurement is wrong. Retain flags, independent sample IDs and the original
population when reporting outcomes. Do not improve a reported test score by
discarding difficult test samples after observing their targets.

`YOutlierFilter` tests target extremeness using IQR, z-score, percentile or MAD.
An extreme concentration may be valid and important for extrapolation. It
also requires labels, so it cannot screen unlabeled future acquisitions.
`XOutlierFilter` tests a different question: distance, reconstruction error,
leverage or local density in feature space. The result depends strongly on
preprocessing, dimensionality and the reference training population.

`SpectralQualityFilter` detects numerical acquisition problems such as NaN,
infinity, flat spectra, saturation or excessive zeros. Its cutoffs must match
the input signal units. `HighLeverageFilter` detects influential feature
positions; influence is not the same as a large prediction residual.
`MetadataFilter` applies explicit domain rules and needs the named metadata
column and a clear keep/exclude convention. `CompositeFilter` expresses
union (`any`) or intersection (`all`) of criteria.

For two flag sets A and B, `any` removes A ∪ B and `all` removes A ∩ B.
For example, if A flags rows 1 and 2 and B flags 2 and 3, `any` flags three
rows while `all` flags only row 2. Keep individual reasons so this difference
can be inspected after running the recipe.

## Where filtering belongs in a workflow

Estimate statistical cutoffs on training rows under the engine's supported
filter profile. Decide the policy before model selection and use the same
policy for candidate comparisons. Tag first when investigating an unfamiliar
dataset; inspect subgroup counts and errors before choosing exclusion.
Check how exclusion interacts with groups, scarce target ranges and folds:
removing a few rows can leave an entire fold with too few independent samples.

Use `U03_sample_filtering.py`, `U05_tagging_analysis.py` and
`U06_exclusion_strategies.py` for full examples. The exact node contracts are
{doc}`nodes/tag` and {doc}`nodes/exclude`; class-level fit/mask methods are in
`nirs4all.operators.filters` under {doc}`/api/modules`. The serialized Python
class form and the native capability profile must be checked separately.

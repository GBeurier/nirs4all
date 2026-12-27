# Standard Normal Variate (SNV) Transformation

## Overview

Standard Normal Variate (SNV) is a scatter correction technique commonly used in Near-Infrared Spectroscopy (NIRS) and other spectroscopic applications. It normalizes each spectrum (sample) individually to remove multiplicative scatter effects.

## Implementation

`roles.SNV` comes from `n4m`, the numerical library that nirs4all uses.

Each spectrum (row) is centered and scaled independently:

```python
from n4m import roles
import numpy as np

# Example spectral data (3 samples, 5 wavelengths)
X = np.array([[1, 2, 3, 4, 5],
              [10, 20, 30, 40, 50],
              [100, 200, 300, 400, 500]], dtype=float)

# Apply SNV
snv = roles.SNV()
X_transformed = snv.fit_transform(X)

# Each row now has mean≈0 and std≈1
```

**Formula (per sample):**
```
SNV(x) = (x - mean(x)) / std(x)
```

To center and scale the columns (wavelengths) instead, use `sklearn.preprocessing.StandardScaler`,
which learns the mean and the deviation of the training rows.

## Parameters

- **with_mean** (bool, default=True): If True, center the data before scaling

- **with_std** (bool, default=True): If True, scale the data to unit variance

- **ddof** (int, default=0): Delta Degrees of Freedom for standard deviation calculation

- **zero_spread** (str, default="unscaled"): What to do with a row whose values are all equal

The output is always float64.

## Use Cases

- **Purpose**: Remove multiplicative scatter effects from individual spectra
- **When to use**: Standard preprocessing for NIRS, Raman, and other spectroscopic data
- **Effect**: Each spectrum is normalized independently, removing baseline shifts and scaling differences

## Examples

### Example 1: Basic SNV for Spectroscopy

```python
from n4m import roles
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA

# Create preprocessing pipeline
pipeline = Pipeline([
    ('snv', roles.SNV()),
    ('pca', PCA(n_components=10))
])

# The components come from the training spectra
X_processed = pipeline.fit(X_train).transform(X_spectra)
```

### Example 2: SNV with Other Preprocessing

```python
from n4m import roles
from sklearn.pipeline import Pipeline

# Compare different scatter correction methods
pipelines = {
    'snv': Pipeline([('snv', roles.SNV())]),
    'msc': Pipeline([('msc', roles.MSC())]),
    'snv+savgol': Pipeline([
        ('snv', roles.SNV()),
        ('savgol', roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"))
    ])
}
```

## Technical Details

### Mathematical Formulation

For each sample (row):
```
x_i,transformed = (x_i - μ_i) / σ_i
```

Where:
- `x_i` is the i-th sample (spectrum)
- `μ_i` is the mean of the i-th sample
- `σ_i` is the standard deviation of the i-th sample

### Handling Edge Cases

- **Zero standard deviation**: a sample whose values are all the same is centered and not scaled
- **Missing values**: a sample that holds NaN gives a row of NaN. Remove or replace missing values first

## Comparison with StandardScaler

| Feature | roles.SNV | sklearn.StandardScaler |
|---------|-----------|------------------------|
| Works on | Rows (samples) | Columns (features) |
| Typical use case | Spectroscopy | Feature scaling |
| Learns from the training rows | No | Yes (mean and deviation) |

The SNV of nirs4all 1.10 had an option `axis=0`. It has no equal in `n4m`:
see {doc}`/migration/python_1_11`.

## References

- Barnes, R. J., Dhanoa, M. S., & Lister, S. J. (1989). Standard normal variate transformation and de-trending of near-infrared diffuse reflectance spectra. *Applied Spectroscopy*, 43(5), 772-777.
- Rinnan, Å., van den Berg, F., & Engelsen, S. B. (2009). Review of the most common pre-processing techniques for near-infrared spectra. *TrAC Trends in Analytical Chemistry*, 28(10), 1201-1222.

## See Also

- `n4m.roles.MSC`: Another scatter correction method
- `roles.SavitzkyGolay`: Smoothing and derivative calculation
- `sklearn.preprocessing.StandardScaler`: Column-wise standardization

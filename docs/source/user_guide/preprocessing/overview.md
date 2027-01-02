# Preprocessing Overview

This guide covers spectral preprocessing techniques for NIRS data. Preprocessing is critical for NIRS analysis as it removes artifacts, reduces noise, and enhances spectral features relevant to the target property.

## Why Preprocessing Matters

Near-infrared spectroscopy (NIRS) data requires specialized preprocessing to:
- Remove scatter effects from particle size, surface roughness, or path length variations (MSC, SNV)
- Eliminate baseline drift and offset (detrending, derivatives)
- Reduce noise while preserving spectral features (Savitzky–Golay, Gaussian smoothing)
- Normalize intensity variations across instruments or sessions
- Enhance absorption bands through derivatives or wavelet transforms

## Common NIRS Preprocessing Workflow

A typical preprocessing workflow follows this order:

```
1. SCATTER CORRECTION (MSC or SNV)
   ↓
2. SMOOTHING (Savitzky–Golay or Gaussian)
   ↓
3. BASELINE CORRECTION (detrending or derivatives)
   ↓
4. SCALING (StandardScaler or normalization)
```

:::{tip}
The order matters! Apply scatter correction before derivatives, and smoothing before derivatives to reduce noise amplification.
:::

## Quick Example

```python
from sklearn.cross_decomposition import PLSRegression
from n4m import roles
from sklearn.preprocessing import StandardScaler

pipeline = [
    roles.SNV(),                                    # Scatter correction
    roles.SavitzkyGolay(window_length=15, polyorder=3, deriv=1, mode="interp"), # First derivative with smoothing
    StandardScaler(),                          # Feature scaling
    {"model": PLSRegression(n_components=10)}
]
```

## Available Operators

### NIRS4ALL Transformers

All NIRS4ALL transformers follow the sklearn TransformerMixin pattern and can be used in pipelines.

#### Scatter Correction

| Operator | Description | Typical Use |
|----------|-------------|-------------|
| `roles.SNV` | Row-wise normalization: subtract mean, divide by std | General scatter correction |
| `roles.MSC` (multiplicative scatter correction) | Reference-based correction for multiplicative effects | When reference spectrum available |
| `roles.RNV` (robust normal variate) | Outlier-resistant SNV variant | Noisy/heterogeneous samples |
| `roles.LSNV` | Window-based local SNV | Heterogeneous materials |

#### Derivatives

| Operator | Description | Typical Use |
|----------|-------------|-------------|
| `roles.FirstDerivative` | Numerical 1st derivative along wavelengths | Remove baseline offset |
| `roles.SecondDerivative` | Numerical 2nd derivative along wavelengths | Resolve overlapping peaks |
| `roles.SavitzkyGolay` | Smoothing + optional derivative | Most common derivative method |

:::{warning}
**Axis convention**: `roles.FirstDerivative` and `roles.SecondDerivative` operate along **axis=1** (wavelengths), which is correct for NIRS.
:::

#### Smoothing

| Operator | Description | Parameters |
|----------|-------------|------------|
| `roles.SavitzkyGolay` | Polynomial smoothing filter | `window_length=5, polyorder=2, deriv=0, mode="mirror"` |
| `roles.Gaussian` | Gaussian filter | `sigma=1, order=2` |

#### Baseline & Normalization

| Operator | Description | Typical Use |
|----------|-------------|-------------|
| `roles.Detrend` | Remove linear/polynomial baseline | Baseline slope removal |
| `roles.BaselineCenter` | Subtract per-feature mean | Simple offset removal |
| `roles.Normalize` | Scale to range or L2 norm | Intensity standardization |
| `roles.SimpleScale` | Min-max scaling per feature | Bounded [0,1] range |
| `roles.LogTransform` | Logarithmic transformation | Convert reflectance to pseudo-absorbance |

#### Wavelets & Advanced

| Operator | Description | Typical Use |
|----------|-------------|-------------|
| `roles.Wavelet` | Discrete wavelet transform | Denoising, multi-resolution features |
| `roles.Haar` | Haar wavelet (shortcut) | Quick wavelet denoising |
| `roles.CropTransformer` | Select wavelength range | Region selection |
| `roles.ResampleTransformer` | Resample to fixed size | Standardize different instruments |

### Sklearn-Compatible Transformers

These standard sklearn transformers work seamlessly in NIRS4ALL pipelines:

| Transformer | Purpose | NIRS Context |
|-------------|---------|--------------|
| `StandardScaler` | Zero mean, unit variance | Use after scatter correction |
| `RobustScaler` | Median/IQR scaling | Robust to outliers |
| `MinMaxScaler` | Scale to [0, 1] | Bounded models |
| `PCA` | Dimensionality reduction | NIRS spectra are highly collinear |
| `FunctionTransformer` | Wrap custom functions | Quick custom preprocessing |

## Recommended Preprocessing by Model Type

### Classical ML (sklearn)

| Model | Recommended Preprocessing | Avoid |
|-------|--------------------------|-------|
| **PLS** | Mean-centering, SNV/MSC, 1st derivative | Over-aggressive 2nd derivative |
| **PCR** | Center + autoscale, SG smoothing | Raw uncorrected scatter |
| **SVM/SVR** | Standardization, SNV/MSC, SG + 1st deriv | No scaling |
| **Random Forest** | SG smoothing, SNV/MSC | Per-feature standardization |
| **k-NN** | Per-feature scaling or SNV, band selection | Raw unscaled spectra |

### Neural Networks

| Model | Recommended Preprocessing | Avoid |
|-------|--------------------------|-------|
| **MLP** | Standardization, mean-centering/SNV, SG smoothing | Raw unscaled spectra |
| **1D CNN** | Input scaling, SNV/MSC, 1st derivative optional | Over-smoothed spectra |
| **Transformers** | Standardization, SNV/MSC, patch/bin tokens | Very long sequences without reduction |

## Preprocessing Order Rules

### Correct Order

```python
from n4m import roles
# ✅ CORRECT: scatter → smooth → derivative
pipeline = [
    roles.MSC(),                           # 1. Scatter correction first
    roles.SavitzkyGolay(window_length=15, polyorder=3, mode="interp"), # 2. Smoothing
    roles.FirstDerivative(),               # 3. Derivative last
]

# ✅ CORRECT: SavGol with built-in derivative
pipeline = [
    roles.SNV(),
    roles.SavitzkyGolay(window_length=15, polyorder=3, deriv=1, mode="interp"),  # Smoothing + derivative
]

# ✅ CORRECT: Detrend before scatter correction
pipeline = [
    roles.Detrend(),
    roles.SNV(),
    roles.SavitzkyGolay(window_length=15, polyorder=3, mode="interp"),
]
```

### Incorrect Orders (Avoid)

```python
from n4m import roles
# ❌ WRONG: Don't combine two scatter corrections
pipeline = [roles.SNV(), roles.MSC()]  # Redundant

# ❌ WRONG: Don't smooth after SavGol derivative
pipeline = [
    roles.SavitzkyGolay(window_length=11, polyorder=3, deriv=1, mode="interp"),
    roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"),  # SG already includes smoothing
]

# ❌ WRONG: Derivative before scatter correction
pipeline = [
    roles.FirstDerivative(),  # Amplifies scatter artifacts
    roles.MSC(),
]
```

## Task-Specific Preprocessing

### Protein/Nitrogen Prediction (N-H bonds, 2000-2200nm)

```python
from n4m import roles
pipeline = [
    roles.MSC(),
    roles.SavitzkyGolay(window_length=17, polyorder=3, deriv=1, mode="interp"),  # Critical for protein
    StandardScaler(),
]
```

### Moisture Prediction (O-H bonds, 1400-1500nm, 1900-2000nm)

```python
from n4m import roles
pipeline = [
    roles.MSC(),
    roles.SavitzkyGolay(window_length=15, polyorder=3, mode="interp"),  # Smooth, avoid derivatives in high absorption
    roles.RNV(),  # Scatter correction that resists outliers
]
```

### Fat/Oil Prediction (C-H bonds, 1700-1800nm, 2300-2400nm)

```python
from n4m import roles
pipeline = [
    roles.MSC(),  # Important for fat scatter
    roles.SNV(),
    roles.SavitzkyGolay(window_length=21, polyorder=3, deriv=1, mode="interp"),
]
```

## Multi-Layer Preprocessing for Deep Learning

When training neural networks, multiple preprocessing "views" can be stacked as channels:

```python
from n4m import roles
from nirs4all.operators.models.pytorch.nicon import nicon

# The raw spectra and each preprocessing are one channel of the network
pipeline = [
    {"feature_augmentation": [
        [roles.SNV(), roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")],                  # SNV + smooth
        [roles.MSC(), roles.FirstDerivative()],    # MSC + 1st derivative
        [roles.SNV(), roles.SecondDerivative()],         # SNV + 2nd derivative
    ], "action": "extend"},
    {"model": nicon, "train_params": {"epochs": 100}}
]
```

:::{note}
Scale each channel alone. A scaler written after `feature_augmentation` does it, because each step there treats each
view alone. The views need the same number of columns: see
[the input of a network](../models/deep_learning.md#the-input-of-a-network).
:::

## SciPy Functions Reference

These SciPy functions are used internally by NIRS4ALL transformers:

| Function | Purpose | Used By |
|----------|---------|---------|
| `scipy.signal.savgol_filter` | Smoothing + derivatives | `roles.SavitzkyGolay` |
| `scipy.signal.detrend` | Linear trend removal | `roles.Detrend` |
| `scipy.ndimage.gaussian_filter1d` | Gaussian smoothing | `roles.Gaussian` |
| `scipy.interpolate.interp1d` | 1D interpolation | `roles.ResampleTransformer` |
| `scipy.interpolate.UnivariateSpline` | Spline smoothing | Spline augmenters |

## Best Practices

:::{tip}
**Golden Rules for NIRS Preprocessing**

1. **Always fit preprocessing inside CV** to avoid data leakage
2. **Start simple**: SNV + SavGol(deriv=1) is a strong baseline
3. **Don't over-preprocess**: More steps ≠ better results
4. **Validate your choices**: Compare RMSE across preprocessing variants
5. **Match preprocessing to model**: Trees don't need scaling; SVMs do
:::

## See Also

- {doc}`cheatsheet` - Quick reference by model type
- {doc}`handbook` - In-depth theory and advanced techniques
- {doc}`/reference/operator_catalog` - Complete operator reference
- {doc}`snv` - Detailed SNV documentation

```{seealso}
**Related Examples:**
- [U01: Preprocessing Basics](https://github.com/GBeurier/nirs4all/blob/main/examples/user/03_preprocessing/U01_preprocessing_basics.py) - SNV, MSC, derivatives, smoothing, wavelets
- [U02: Feature Augmentation](https://github.com/GBeurier/nirs4all/blob/main/examples/user/03_preprocessing/U02_feature_augmentation.py) - Explore preprocessing combinations
- [U02: Basic Regression](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U02_basic_regression.py) - Preprocessing in action
```

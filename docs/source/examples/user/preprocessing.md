# Preprocessing Examples

This section covers NIRS-specific preprocessing techniques, from basic transformations to automated exploration of preprocessing combinations.

```{contents} On this page
:local:
:depth: 2
```

## Overview

| Example | Topic | Difficulty | Duration |
|---------|-------|------------|----------|
| [U01](#u01-preprocessing-basics) | Preprocessing Basics | ★★☆☆☆ | ~3 min |
| [U02](#u02-feature-augmentation) | Feature Augmentation | ★★★☆☆ | ~2 min |
| [U03](#u03-sample-augmentation) | Sample Augmentation | ★★☆☆☆ | ~3 min |
| [U04](#u04-signal-conversion) | Signal Conversion | ★★☆☆☆ | ~2 min |
| [U05](#u05-orthogonalization) | Orthogonalization (OSC, EPO) | ★★★☆☆ | ~3 min |
| [U06](#u06-wavelet-denoise) | Wavelet Denoising | ★★★☆☆ | ~3 min |

---

## U01: Preprocessing Basics

**Overview of standard NIRS preprocessing techniques.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/03_preprocessing/U01_preprocessing_basics.py)

### What You'll Learn

- Scatter correction: SNV, MSC
- Baseline correction: Detrend
- Derivatives: First, Second, Savitzky-Golay
- Smoothing: Gaussian, Savitzky-Golay
- Wavelet transforms: Haar

### Preprocessing Categories

NIRS preprocessing addresses common spectral issues:

#### 📊 Scatter Correction

Corrects for variations in light scattering due to sample structure:

```python
from n4m import roles

# SNV: Per-sample mean-centering and scaling
roles.SNV()

# MSC: Regression-based correction using reference spectrum
roles.MSC()
```

| Method | How it Works | When to Use |
|--------|--------------|-------------|
| **SNV** | Centers and scales each spectrum individually | Path length variations, quick scatter correction |
| **MSC** | Regresses each spectrum against a reference (mean) | More robust to baseline variations |

#### 📈 Baseline Correction

Removes baseline drift from spectra:

```python
from n4m import roles

# Remove polynomial baseline drift
roles.Detrend()  # Default: linear detrending
```

#### 📉 Derivatives

Enhance peaks and remove baselines:

```python
from n4m.roles import FirstDerivative, SecondDerivative
from n4m import roles

# Simple derivatives
FirstDerivative()   # Removes constant baseline
SecondDerivative()  # Removes linear baseline

# Smoothed derivative (recommended for noisy data)
roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1, mode="interp")
```

| Derivative | Effect | Use Case |
|------------|--------|----------|
| **First** | Enhances peaks, removes constant baseline | General baseline issues |
| **Second** | Stronger enhancement, removes linear baseline | Complex baselines |
| **Savitzky-Golay** | Smoothed derivatives | Noisy spectra |

#### 🔊 Smoothing

Reduce noise while preserving spectral features:

```python
from n4m.roles import Gaussian
from n4m import roles

# Gaussian convolution
Gaussian(sigma=2)

# Polynomial smoothing (no derivative)
roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=0, mode="interp")
```

#### 🌊 Wavelet Transforms & Denoising

Multi-resolution analysis and noise reduction:

```python
from n4m import roles
from n4m.roles import Haar

Haar()  # Haar wavelet transform

# Wavelet denoising with thresholding
roles.WaveletDenoise(family='db4', level=3, threshold_mode='soft')
```

#### 🔄 Orthogonalization

Remove unwanted spectral variation:

```python
from n4m import roles

# Orthogonal Signal Correction
roles.OSC(n_components=2)

# External Parameter Orthogonalization
roles.EPO(differences="design").fit(X_train, D_train)
```

#### 📏 Gap Derivatives

Noise-robust derivatives via segment smoothing:

```python
from n4m.roles import NorrisWilliams

# Norris-Williams gap derivative
NorrisWilliams(gap=5, segment=5, derivative_order=1)
```

### Combining Preprocessing Steps

Common combinations for NIRS data:

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, ShuffleSplit
from n4m import roles
# Combination 1: Scatter + Derivative
pipeline = [
    roles.SNV(),
    FirstDerivative(),
    PLSRegression(n_components=10)
]

# Combination 2: Full preprocessing chain
pipeline = [
    roles.Detrend(),
    roles.MSC(),
    roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1, mode="interp"),
    PLSRegression(n_components=10)
]
```

### Comparing Methods

```python
from n4m import roles
# Run pipelines with different preprocessing
methods = {
    'SNV': roles.SNV(),
    'MSC': roles.MSC(),
    'D1': FirstDerivative(),
    'SG': roles.SavitzkyGolay(window_length=11, polyorder=3, deriv=1, mode="interp"),
}

for name, method in methods.items():
    result = nirs4all.run(pipeline=[method, ShuffleSplit(n_splits=3, random_state=42), PLSRegression(n_components=10)], dataset="sample_data/regression.yaml")
    print(f"{name}: RMSECV = {result.best.score('cv.rmse'):.4f}")
```

---

## U02: Feature Augmentation

**Several views of each spectrum for one model.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/03_preprocessing/U02_feature_augmentation.py)

### What You'll Learn

- `feature_augmentation`: the spectrum, its SNV and its derivative side by side, for one model
- The option `action`, for a recipe with two augmentations
- A search of the best views with `_or_` and `pick`

### One model, several views

```python
derivative = roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1)
pipeline = [
    KFold(5, shuffle=True, random_state=1),
    {"feature_augmentation": [roles.SNV(), derivative]},  # Three views: the spectrum, its SNV, its derivative
    PLSRegression(n_components=10),
]
```

The run makes one model, and its rows are three times as long. To train one model for each preprocessing and keep the
best, write `{"_or_": [roles.SNV(), derivative]}` as the step.

### Search the views

```python
pipeline = [
    KFold(5, shuffle=True, random_state=1),
    {"feature_augmentation": {"_or_": [roles.SNV(), roles.MSC(), roles.Detrend(), derivative], "pick": 2}},
    PLSRegression(n_components=10),
]
```

`pick: 2` tries each pair of operators: six models here. `"count": 3` beside it draws three of the six.

### Two augmentations in a recipe

| `action` | Each operator reads | The earlier views |
| --- | --- | --- |
| `"add"` (default) | every view | stay |
| `"extend"` | the first view | stay |
| `"replace"` | every view | leave |

{doc}`/reference/nodes/feature_augmentation` has a worked example.

---

## U03: Sample Augmentation

**Data augmentation techniques for increasing sample diversity.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/03_preprocessing/U03_sample_augmentation.py)

### What You'll Learn

- Noise injection for robustness
- Spectral transformations
- Sample mixing strategies
- Augmentation during training

### Sample Augmentation Techniques

Feature augmentation adds columns to each row. **Sample augmentation** adds rows: changed copies of the training samples.

```python
from n4m import roles

step = {
    "sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01), roles.MagnitudeWarp()],
        "count": 2,
        "random_state": 42,
    }
}
```

For joint mixing of spectra and targets use the training-only catalog
recipe in {doc}`/user_guide/augmentation/augmentations`.

### When to Use Sample Augmentation

| Technique | Purpose | Best For |
|-----------|---------|----------|
| **Noise injection** | Robustness to measurement noise | Small datasets |
| **Spectral shift** | Robustness to wavelength calibration | Instrument transfer |
| **Intensity scaling** | Robustness to concentration variations | Variable samples |
| **Mixup** | Regularization, interpolation | Deep learning |

---

## U04: Signal Conversion

**Convert between signal representations (absorbance, reflectance, etc.).**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/03_preprocessing/U04_signal_conversion.py)

### What You'll Learn

- Converting between absorbance and reflectance
- Log transformations
- Standard signal formats

### Common Conversions

```python
from n4m import roles

# Convert representations
pipeline = [
    roles.ToAbsorbance(),  # If your data is in reflectance
    roles.SNV(),                       # Preprocessing expects absorbance
    PLSRegression(n_components=10)
]
```

### Signal Representation Guidelines

| Representation | Formula | Typical Range |
|----------------|---------|---------------|
| Reflectance (R) | I/I₀ | 0-1 |
| Absorbance (A) | -log₁₀(R) | 0-3+ |
| Transmittance (T) | I/I₀ | 0-1 |

Most NIRS preprocessing methods expect **absorbance** data.

---

## U05: Orthogonalization

**Orthogonal Signal Correction (OSC) and External Parameter Orthogonalization (EPO).**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/03_preprocessing/U05_orthogonalization.py)

### What You'll Learn

- Removing Y-orthogonal variation with OSC
- Removing external parameter influence with EPO
- When to use orthogonalization vs. standard preprocessing

### Orthogonalization Methods

```python
from n4m import roles

# OSC: Remove variation in X that is orthogonal to Y
pipeline = [
    roles.OSC(n_components=2),
    PLSRegression(n_components=10)
]

# EPO: Remove influence of external parameters
epo = roles.EPO(differences="design").fit(X_train, D_train)
X_corrected = epo.transform(X_validation)
```

| Method | How it Works | When to Use |
|--------|--------------|-------------|
| **OSC** | Removes spectral variation uncorrelated with target | Improve model interpretability |
| **EPO** | Removes influence of known external factors | Temperature, humidity corrections |

---

## U06: Wavelet Denoise

**Multi-level wavelet denoising for spectral data.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/03_preprocessing/U06_wavelet_denoise.py)

### What You'll Learn

- Wavelet decomposition for denoising
- Choosing wavelet family and decomposition level
- Soft vs hard thresholding

### Wavelet Denoising

```python
from n4m import roles

# Basic wavelet denoising
roles.WaveletDenoise(family='db4', level=3)

# Fine-tuned denoising
roles.WaveletDenoise(
    family='sym4',           # Wavelet family
    level=4,                  # Decomposition level
    threshold_mode='soft',    # 'soft' or 'hard' thresholding
    noise_estimator='median'  # 'median' (robust) or 'std'
)
```

| Parameter | Options | Description |
|-----------|---------|-------------|
| `family` | `'db2'`, `'db4'`, `'sym4'`, `'coif1'`, `'haar'` | Wavelet family |
| `level` | Integer | Decomposition level (higher = lower frequencies) |
| `threshold_mode` | `'soft'`, `'hard'` | Thresholding strategy |
| `noise_estimator` | `'median'`, `'std'` | Noise level estimation method |

---

## Preprocessing Best Practices

### 1. Order Matters

```python
from n4m import roles
# Recommended order:
pipeline = [
    # 1. Signal conversion (if needed)
    roles.ToAbsorbance(),

    # 2. Scatter correction
    roles.SNV(),

    # 3. Baseline correction (optional)
    roles.Detrend(),

    # 4. Derivatives
    FirstDerivative(),

    # 5. Smoothing (if noisy)
    Gaussian(sigma=1),

    # 6. Feature scaling (before model)
    MinMaxScaler(),

    # 7. Model
    PLSRegression(n_components=10)
]
```

### 2. Don't Over-Process

More preprocessing isn't always better. Common mistakes:

- ❌ Applying SNV after derivatives (destroys derivative information)
- ❌ Multiple smoothing steps (over-smooths, loses peaks)
- ❌ Second derivative on noisy data (amplifies noise)

### 3. Use Visualization

```python
pipeline = [
    "chart_2d",           # The raw spectra
    roles.SNV(),
    FirstDerivative(),
    PLSRegression(n_components=10)
]
```

### 4. Let the Data Decide

Use feature augmentation to find the best combination:

```python
pipeline = [
    {
        "feature_augmentation": {
            "_or_": [roles.SNV, roles.MSC, roles.Detrend, FirstDerivative, roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")],
            "pick": (1, 3),  # Try 1, 2, or 3 methods
            "count": 10         # Generate 10 random combinations
        }
    },
    PLSRegression(n_components=10)
]
```

---

## Running These Examples

```bash
cd examples

# Run all preprocessing examples
./run.sh -n "U0*.py" -c user

# Run with visualization
python user/03_preprocessing/U01_preprocessing_basics.py --plots --show
```

## Next Steps

After mastering preprocessing:

- **Models**: Compare different model architectures
- **Cross-Validation**: Proper model evaluation
- **Explainability**: Understand which wavelengths matter

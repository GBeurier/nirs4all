# NIRS Data Augmentation in `nirs4all`
Developer guidelines (no-learning augmentations)

This document describes how to implement and integrate **purely algorithmic** NIRS augmentations into `nirs4all`.
The transformer conventions below apply to host operators. For Methods
operations, pass a generated role to the SDK or use a catalog recipe.
The native role takes a `seed` and runs through Core.

---

## 1. General design rules

### 1.1 Input / output conventions

- Input: `X` (2D array of shape `(n_samples, n_wavelengths)`)
- Output: `X_transformed` (same shape)
- Wavelength handling: Wavelength-aware operators use `SpectraTransformerMixin` and receive wavelengths automatically from the controller
- Random state: `random_state` (int or None) for reproducibility, using `numpy.random.default_rng`

### 1.2 Base class and randomness

Base class patterns:

```python
# For wavelength-aware operators:
from nirs4all.operators.base import SpectraTransformerMixin

class MyAugmenter(SpectraTransformerMixin):
    _requires_wavelengths = "optional"  # or True

    def _transform_impl(self, X, wavelengths):
        # wavelengths may be None if _requires_wavelengths = "optional"
        return X_transformed

# For plain operators:
from sklearn.base import TransformerMixin, BaseEstimator

class MyAugmenter(TransformerMixin, BaseEstimator):
    def transform(self, X, **kwargs):
        return X_transformed
```

Host perturbations should:

* Use a local RNG:

  ```python
  self._rng = np.random.default_rng(self.random_state)
  ```
* Fit any data-dependent state on the current training rows only.

### 1.3 Training-only behavior

Most augmentations should be used **during training only**.
We recommend a common wrapper (if not already present):

```python
class TrainOnlyWrapper(BaseEstimator, TransformerMixin):
    def __init__(self, augmenter, apply_during: str = "fit"):
        # apply_during in {"fit", "always"}
        self.augmenter = augmenter
        self.apply_during = apply_during

    def fit(self, X, y=None):
        self.augmenter.fit(X, y)
        return self

    def transform(self, X, y=None, *, is_training: bool = False):
        if self.apply_during == "fit" and not is_training:
            return X
        return self.augmenter.transform(X, y)
```

Pipelines can then pass `is_training=True` from the training loop.

---

## 2. Augmentation families and suggested classes

Below: one class per family, with a **minimal required behavior** and **recommended parameters**.

### 2.1 Additive / multiplicative noise

#### 2.1.1 Gaussian Additive Noise (correlated)

**Class name:** `GaussianAdditiveNoise`

**Effect:**
`X_aug = X + noise`, where `noise` is Gaussian, lissé le long de l’axe spectral.

**Constructor:**

```python
class GaussianAdditiveNoise(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        sigma: float = 0.01,
        smoothing_kernel_width: int = 5,
        random_state: Optional[int | np.random.Generator] = None,
    ):
        ...
```

**Notes:**

* `sigma` is relative to the global standard deviation of `X` (or per-sample).
* `smoothing_kernel_width` must be odd; use 1D conv with a normalized Gaussian kernel.

#### 2.1.2 Multiplicative Noise (gain jitter)

**Class name:** `MultiplicativeNoise`

**Effect:**
`X_aug = (1 + ε) * X` with ε ~ N(0, `sigma_gain`²).

**Constructor:**

```python
class MultiplicativeNoise(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        sigma_gain: float = 0.01,
        per_sample: bool = True,
        random_state: Optional[int | np.random.Generator] = None,
    ):
        ...
```

**Notes:**

* `per_sample=True`: draw one gain per sample.
* Optionally add `per_wavelength` (gain per (sample, wavelength) with small σ).

---

### 2.2 Baseline shifts and drifts

#### 2.2.1 Linear Baseline Drift

**Class name:** `LinearBaselineDrift`

**Effect:**
`X_aug[i, :] = X[i, :] + a_i + b_i * (λ - λ₀)`

**Constructor:**

```python
class LinearBaselineDrift(SpectraTransformerMixin):
    _requires_wavelengths = "optional"

    def __init__(
        self,
        offset_range: tuple[float, float] = (-0.02, 0.02),
        slope_range: tuple[float, float] = (-0.0005, 0.0005),
        random_state: Optional[int | np.random.Generator] = None,
    ):
        ...
```

**Notes:**

* Wavelengths are received automatically from the controller. If unavailable, indices [0..n_wavelengths-1] are used as surrogate λ.
* `a_i` and `b_i` drawn independently per sample.

#### 2.2.2 Polynomial Baseline Drift

**Class name:** `PolynomialBaselineDrift`

**Effect:**
Add a low-frequency polynomial to each spectrum.

```python
class PolynomialBaselineDrift(SpectraTransformerMixin):
    _requires_wavelengths = "optional"

    def __init__(
        self,
        degree: int = 2,
        coeff_ranges: dict[int, tuple[float, float]] | None = None,
        random_state: Optional[int | np.random.Generator] = None,
    ):
        ...
```

**Notes:**

* `coeff_ranges` maps polynomial degree → `(min, max)` coefficient.
* If `coeff_ranges` is `None`, define default ranges internally, scaled to typical NIRS amplitude.

---

### 2.3 Wavelength axis distortions

All these transforms **warp λ** then **resample** to the original λ grid.

Use a robust interpolation method (e.g. `np.interp` for 1D).

Use `roles.WavelengthShift(shift_lo=-1, shift_hi=1)` or
`roles.WavelengthStretch(stretch_lo=0.99, stretch_hi=1.01)` from `n4m`.
Pass spectra and their physical axis together. The sample adapter restores the input column order.

#### 2.3.3 Local Nonlinear Warp

Methods interpolates random shifts between control points. The sample
adapter pairs columns with wavelengths and restores their original order.
For a raw catalog step, supply spectra in increasing wavelength order.

```python
from n4m import roles

warp = roles.LocalWarp(n_control_points=5, max_shift=1.0, seed=5)
step = {"sample_augmentation": {"transformers": [warp], "count": 1}}
```

### 2.4 Magnitude warping

#### 2.4.1 Smooth Gain Function

Methods multiplies each spectrum by a gain curve interpolated linearly
between random control values.

```python
from n4m import roles

gain = roles.MagnitudeWarp(n_control_points=5, gain_lo=0.95, gain_hi=1.05, seed=5)
```

#### 2.4.2 Band-Specific Perturbation

**Class name:** `BandPerturbation`

**Effect:**
Multiply or offset intensity within specific λ bands (e.g. water bands).

```python
class BandPerturbation(SpectraTransformerMixin):
    _requires_wavelengths = "optional"

    def __init__(
        self,
        bands: list[tuple[float, float]],  # list of (λ_min, λ_max)
        gain_range: tuple[float, float] = (0.9, 1.1),
        offset_range: tuple[float, float] = (-0.01, 0.01),
        random_state: Optional[int | np.random.Generator] = None,
    ):
        ...
```

**Notes:**

* For each sample, select a subset of bands and apply random gain/offset.

---

### 2.5 Resolution / smoothing jitter

Use `roles.GaussJitter(sigma_lo=0.5, sigma_hi=1.5, kernel_width=9)`
or `roles.UnsharpMask(amount_lo=0.1, amount_hi=0.5, sigma=1, kernel_width=11)`.

### 2.6 Spectral masking and dropout

#### 2.6.1 Band Masking

Mask contiguous bands. The default fills them with zeros. Set
`mode="interp"` to interpolate between band boundaries.

```python
from n4m import roles

mask = roles.BandMask(n_bands_lo=1, n_bands_hi=3, bw_lo=5, bw_hi=20, mode="interp", seed=5)
```

Use `roles.ChannelDropout(dropout_prob=0.05, mode="zero")` for zero fill or
`mode="interp"` for interpolation.

### 2.7 Rare structured artefacts

#### 2.7.1 Spike Noise

**Class name:** `SpikeNoise`

**Effect:**
Add a small number of narrow spikes.

```python
class SpikeNoise(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        n_spikes_range: tuple[int, int] = (0, 3),
        amplitude_range: tuple[float, float] = (0.05, 0.2),
        width_range: tuple[int, int] = (1, 3),
        random_state: Optional[int | np.random.Generator] = None,
    ):
        ...
```

**Notes:**

* Spikes can be positive or negative; consider symmetric amplitude range.
* Optionally smooth a bit to avoid delta-like artefacts.

#### 2.7.2 Local Saturation / Clipping

Clip local segments to mimic saturation.

```python
from n4m import roles

clip = roles.LocalClip(n_regions=1, width_lo=5, width_hi=20, seed=5)
```

### 2.8 Mixing training samples

For regression with a physically meaningful linear mixing law, use an IO
dataset package with numeric targets. Methods applies the same beta weight
to the pair of spectra and the pair of targets. The catalog operation appends
children only to the current training population.

```python
import nirs4all

step = {
    "role": "augmenter",
    "method_id": "augmentation.mixup.local_mixup",
    "params": {"alpha": 0.2, "k_neighbors": 1, "seed": 3},
    "augmentation_policy": {"sample_scope": "train_only", "feature_scope": "none"},
}
result = nirs4all.run({"steps": [step], "candidates": [{}]}, dataset.to_dict(), engine="native")
for block in result.record["blocks"]:
    print(block["parents"], block["mixing"], block["targets"])
```

Local mixup excludes the query row even if another spectrum is identical.
Each training fold needs at least one other row. For global mixing use
`augmentation.mixup.mixup` and omit `k_neighbors`. The ordinary
`sample_augmentation` transformer path preserves labels and refuses both methods.

### 2.9 Scattering-based simulation

#### 2.9.1 MSC-Style Scatter Simulation

**Class name:** `ScatterSimulationMSC`

**Effect:**
Simulate scatter variation by perturbing `a, b` in `x ≈ a + b * x_ref`.

```python
class ScatterSimulationMSC(SpectraTransformerMixin):
    _requires_wavelengths = "optional"

    def __init__(
        self,
        offset_range: tuple[float, float] = (-0.02, 0.02),
        scale_range: tuple[float, float] = (0.95, 1.05),
        reference_mode: str = "self",  # "self", "global_mean", or "provided"
        reference_spectrum: Optional[np.ndarray] = None,
        random_state: Optional[int | np.random.Generator] = None,
    ):
        ...
```

**Notes:**

* For `reference_mode="self"`: treat `x` itself as reference and apply `x_aug = a + b * x`.
* For `reference_mode="global_mean"`: compute mean spectrum in `fit`.
* For `reference_mode="provided"`: use external reference.

---

## 3. Wavelength-Aware Augmentation (Physics-Based)

Some augmentation operators require wavelength information to apply physically realistic effects. These operators inherit from `SpectraTransformerMixin` and automatically receive wavelengths from the dataset when used in a pipeline.

### 3.1 Environmental Effects

#### 3.1.1 TemperatureAugmenter

**Class name:** `TemperatureAugmenter`

**Effect:** Simulates temperature-induced spectral changes based on literature values for NIR spectroscopy.

Temperature affects NIR spectra through:
- Peak position shifts (especially O-H, N-H bands)
- Intensity changes (hydrogen bonding disruption)
- Band broadening (thermal motion)

```python
from nirs4all.operators.augmentation import TemperatureAugmenter

class TemperatureAugmenter(SpectraTransformerMixin):
    def __init__(
        self,
        temperature_delta: float = 5.0,
        temperature_range: Optional[Tuple[float, float]] = None,
        reference_temperature: float = 25.0,
        enable_shift: bool = True,
        enable_intensity: bool = True,
        enable_broadening: bool = True,
        region_specific: bool = True,
        random_state: Optional[int] = None,
    ):
        ...
```

**Notes:**
* Region-specific effects for O-H (1400-1520nm, 1900-2000nm), N-H (1490-1560nm), and C-H (1650-1780nm) bands
* Literature-based parameters from Maeda et al. (1995), Segtnan et al. (2001)
* Use `temperature_range` for per-sample random variation

**Example:**

```python
from nirs4all.operators.augmentation import TemperatureAugmenter
from sklearn.cross_decomposition import PLSRegression
import nirs4all

# Fixed temperature shift
pipeline = [
    TemperatureAugmenter(temperature_delta=10.0),
    PLSRegression(n_components=10),
]

# Random temperature variation for robustness training
pipeline = [
    TemperatureAugmenter(temperature_range=(-5, 15)),
    PLSRegression(n_components=10),
]

result = nirs4all.run(pipeline=pipeline, dataset="my_dataset")
```

#### 3.1.2 Moisture, scattering and detector effects

Supply a wavelength axis in nm. Enable a range explicitly to draw values
per sample. A fixed water activity delta defaults to zero.

```python
from n4m import roles

augmentation = {
    "sample_augmentation": {
        "transformers": [
            roles.Moisture(use_aw_range=True, aw_low=-0.1, aw_high=0.1),
            roles.ParticleSize(use_size_range=True, size_range_low_um=20, size_range_high_um=100),
            roles.EMSCDistort(mult_low=0.9, mult_high=1.1),
            roles.EdgeArtifacts(detector_model="ingaas_standard"),
        ],
        "count": 1,
        "random_state": 42,
    }
}
```

For individual edge effects choose `roles.DetectorRolloff`, `roles.StrayLight`,
`roles.EdgeCurvature` or `roles.TruncatedPeak`. The latter accepts
`peak_probability`, `amplitude_min`, `amplitude_max`, `width_min` and `width_max`.

### 3.5 Edge Artifacts in Synthetic Data Generation

The `SyntheticNIRSGenerator` supports edge artifacts through the `EdgeArtifactsConfig`:

```python
from nirs4all.synthesis import SyntheticNIRSGenerator, EdgeArtifactsConfig

# Configure edge artifacts for synthetic data
edge_config = EdgeArtifactsConfig(
    enable_detector_rolloff=True,
    enable_stray_light=True,
    enable_truncated_peaks=True,
    enable_edge_curvature=False,
    detector_model="ingaas_standard",
    rolloff_severity=0.5,
    stray_fraction=0.002,
    left_peak_amplitude=0.05,
    right_peak_amplitude=0.03,
)

generator = SyntheticNIRSGenerator(
    complexity="realistic",
    edge_artifacts_config=edge_config,
    random_state=42,
)

X, Y, E = generator.generate(n_samples=1000)
```

### 3.6 Fitting Edge Artifacts from Real Data

The `RealDataFitter` can automatically detect and characterize edge artifacts in real spectra:

```python
from nirs4all.synthesis import RealDataFitter

# Fit edge artifacts from real data
fitter = RealDataFitter()
params = fitter.fit(
    X_real,
    wavelengths=wavelengths,
    infer_edge_artifacts=True,
)

# Access inferred edge artifact characteristics
print(params.edge_artifact_inference.has_edge_artifacts)
print(params.edge_artifact_inference.detector_model)
print(params.edge_artifact_inference.has_truncated_peaks)

# Create generator matching real data edge characteristics
generator = fitter.create_matched_generator()
X_synth, Y_synth, E = generator.generate(n_samples=500)
```

---

## 4. Implementation details and utilities

### 4.1 Utility functions

Create a small internal module for common operations:

* 1D convolution with reflection padding:

  ```python
  def conv1d_reflect(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
      ...
  ```
* Gaussian kernel factory:

  ```python
  def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
      ...
  ```
* Safe interpolation:

  ```python
  def interpolate_to_axis(
      x: np.ndarray,
      lambda_src: np.ndarray,
      lambda_dst: np.ndarray,
      fill_value: float = "edge",
  ) -> np.ndarray:
      ...
  ```

### 4.2 Parameter validation

Each augmenter should validate ranges in `__init__`:

* Ensure min ≤ max for ranges.
* Ensure widths and kernel sizes are positive integers.
* Raise clear `ValueError` with short messages (for config debugging).

---

## 5. Integration into `nirs4all` pipelines

* Expose all classes in a dedicated module, e.g. `nirs4all.operators.augmentation`.

* Provide **factory functions** or configuration keys to instantiate from JSON/YAML:

  ```yaml
  - type: GaussianAdditiveNoise
    params:
      sigma: 0.02
      smoothing_kernel_width: 7
  - type: augmentation.wavelength.wavelength_shift
    params:
      shift_range: [-1.0, 1.0]
  ```

* Ensure compatibility with:

  * Existing dataset abstraction (`SpectraDataset` / `SpectroDataset`).
  * Any `TrainOnlyWrapper` or pipeline-level mechanism that passes `is_training=True` only during training.

---

## 6. Testing guidelines

For each augmenter:

1. **Shape invariance:** `X_aug.shape == X.shape`.
2. **Determinism:** fixed `random_state` ⇒ identical outputs.
3. **Amplitude sanity:** output values stay in reasonable bounds for typical NIRS ranges.
4. **No NaN / inf:** unless explicitly requested (should not be).
5. **Wavelength handling:** wavelength-aware operators receive wavelengths automatically from the controller via kwargs.

Once implemented, add small end-to-end tests combining several augmenters in a pipeline to ensure they compose correctly.


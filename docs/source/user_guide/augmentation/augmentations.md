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

## 2. Augmentation families

Use `from n4m import roles` throughout. The sample controller binds the
input axis and seeds each draw. Augment only training rows. Use
`variation_scope="batch"` for a shared realization where supported.

Two random methods with the same `seed` draw the same random numbers, also when both
keep the default seed. Give them different seeds when their effects must be
independent. In a run, each row adds its position to the seed, so take seeds that are
further apart than the number of rows, such as 42 and 100042.

### 2.1 Additive and multiplicative noise

```python
from n4m import roles

noise = roles.GaussianNoise(sigma=0.01, smoothing_kernel_width=1.5, seed=42)
gain = roles.MultiplicativeNoise(sigma_gain=0.05, per_wavelength=False, seed=100042)
```

The Gaussian amplitude scales with each spectrum's standard deviation.
The smoothing width is a Gaussian sigma in channels. Use zero for
independent draws. A shared gain changes all wavelengths together.

### 2.2 Baseline shifts and drifts

```python
linear = roles.LinearDrift(
    offset_min=-0.1, offset_max=0.1, slope_min=-0.001, slope_max=0.001, seed=42,
)
polynomial = roles.PolyDrift(
    coeff_min=[-0.1, -0.05, -0.03], coeff_max=[0.1, 0.05, 0.03], seed=100042,
)
```

Linear drift uses a centered physical wavelength axis in nm. Polynomial
drift maps the axis to [−1, 1] before evaluating the sampled polynomial.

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

#### 2.4.2 Band-specific perturbation

`roles.BandPerturb(n_bands=3, bw_lo=5, bw_hi=20, seed=5)` applies
local gains and offsets. Set `variation_scope="batch"` to share the
bands and perturbations across a batch.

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

#### 2.7.1 Spike noise

`roles.SpikeNoise(amplitude_min=-0.5, amplitude_max=0.5, seed=5)`
creates sparse disturbances. Batch variation shares both positions and
amplitudes.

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

#### 2.9.1 MSC-style scatter simulation

Use `roles.ScatterSimMSC()` for a self-reference. For a fitted reference
derive it afresh using only the training rows of the current fold.

```python
from n4m import roles

means = roles.GroupMeans().run(X_train, groups=[0] * len(X_train))["means"]
scatter = roles.ScatterSimMSC(reference=means[0], seed=5)
augmented = scatter.augment(X_train)
```

## 3. Wavelength-Aware Augmentation (Physics-Based)

Some augmentation operators require wavelength information to apply physically realistic effects. These operators inherit from `SpectraTransformerMixin` and automatically receive wavelengths from the dataset when used in a pipeline.

### 3.1 Environmental Effects

#### 3.1.1 Temperature

Pass a fixed temperature difference in degrees Celsius or draw from an
explicit range. The host computes differences from the reference temperature.

```python
from n4m import roles

fixed = roles.Temperature(temperature_delta=10.0)
varied = roles.Temperature(use_temp_range=True, temp_low=-5, temp_high=15, seed=5)
step = {"sample_augmentation": {"transformers": [varied]}}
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


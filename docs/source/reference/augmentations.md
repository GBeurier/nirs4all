# Augmentation Operators Reference

An augmentation operator perturbs spectra. The sample-augmentation node creates origin-linked training copies; the feature-augmentation node creates representations. Choose the physical change you expect at deployment before selecting noise, drift, wavelength warp or masking. Check that the target remains valid.

## Choose a perturbation that resembles real acquisition variability

Read {doc}`nodes/sample_augmentation` for the worked result figure, expected dimensions and exercises. Choose a family below to compare the enumerated operators.

## Same worked recipe in JSON, YAML and Python

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    {
      "split": {
        "class": "sklearn.model_selection.KFold",
        "params": {
          "n_splits": 3
        }
      }
    },
    {
      "sample_augmentation": {
        "transformers": [
          {
            "class": "n4m:augmentation.noise.gaussian_noise",
            "params": {
              "sigma": 0.01
            }
          }
        ],
        "count": 2,
        "selection": "random",
        "random_state": 42
      }
    },
    {
      "model": {
        "class": "sklearn.cross_decomposition.PLSRegression",
        "params": {
          "n_components": 2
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
- split:
    class: sklearn.model_selection.KFold
    params:
      n_splits: 3
- sample_augmentation:
    transformers:
    - class: n4m:augmentation.noise.gaussian_noise
      params:
        sigma: 0.01
    count: 2
    selection: random
    random_state: 42
- model:
    class: sklearn.cross_decomposition.PLSRegression
    params:
      n_components: 2
```
:::

:::{tab-item} Python
:sync: python

```python
from n4m import roles
from sklearn.model_selection import KFold
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    KFold(n_splits=3),
    {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 2, "selection": "random", "random_state": 42,
    }},
    {"model": PLSRegression(n_components=2)},
]
```
:::

::::

These are names of Python. A recipe of `n4m` steps runs in every language: see {doc}`/guide/languages`.

---

## Noise

| Class or method ID | Key Parameters | Description |
|-------|---------------|-------------|
| `augmentation.noise.gaussian_noise` | `sigma=0.01`, `variation_scope="sample"`, `smoothing_kernel_width=0.0` | Adds per-sample Gaussian noise scaled by sample std |
| `augmentation.noise.multiplicative_noise` | `sigma_gain=0.01`, `variation_scope="sample"`, `per_wavelength=False` | Multiplies spectra by random gain factor: X * (1 + epsilon) |
| `augmentation.noise.spike_noise` | `n_spikes_min=1`, `n_spikes_max=3`, `amplitude_min=-0.1`, `amplitude_max=0.1`, `variation_scope="sample"` | Adds spike artifacts to random spectral positions |
| `augmentation.noise.hetero_noise` | `noise_base=0.001`, `noise_signal_dep=0.01`, `variation_scope="sample"` | Signal-dependent detector noise (noise scales with signal magnitude) |

---

## Baseline Drift

| Class or method ID | Key Parameters | Description |
|-------|---------------|-------------|
| `augmentation.drift.linear_drift` | `offset_min=-0.05`, `offset_max=0.05`, `slope_min=-0.01`, `slope_max=0.01` | Adds a linear baseline drift: X + a + b * lambda |
| `augmentation.drift.poly_drift` | `coeff_min=[-0.01, -0.01, -0.01]`, `coeff_max=[0.01, 0.01, 0.01]` | Adds a polynomial baseline drift of given degree |

---

## Wavelength Distortion

Entries beginning with `augmentation.` are Methods IDs. Use
`from n4m import roles` and pass a role such as
`roles.method_class("augmentation.wavelength.local_warp")(seed=5)` to
`sample_augmentation`. For target mixing use the catalog policy below.

| Class or method ID | Key Parameters | Description |
|-------|---------------|-------------|
| `augmentation.wavelength.wavelength_shift` | `shift_lo=-1.0`, `shift_hi=1.0`, `seed=0` | Shifts the wavelength axis by a random amount (simulates calibration drift) |
| `augmentation.wavelength.wavelength_stretch` | `stretch_lo=0.99`, `stretch_hi=1.01`, `seed=0` | Stretches or compresses the wavelength axis around its center |
| `augmentation.wavelength.local_warp` | `n_control_points=5, max_shift=1.0` | Interpolate random shifts between control points and resample the spectrum |

---

## Spectral Distortion

| Class or method ID | Key Parameters | Description |
|-------|---------------|-------------|
| `augmentation.spectral.magnitude_warp` | `n_control_points=5, gain_lo=0.9, gain_hi=1.1` | Multiply the spectrum by a linearly interpolated gain curve |
| `augmentation.spectral.band_perturb` | `n_bands=3`, `bw_lo=5`, `bw_hi=15`, `gain_lo=0.9`, `gain_hi=1.1` | Perturbs random wavelength bands with gain and offset |
| `augmentation.spectral.gauss_jitter` | `sigma_lo=0.5`, `sigma_hi=1.5`, `kernel_width=9`, `seed=0` | Applies Gaussian smoothing with random sigma per sample |
| `augmentation.spectral.unsharp_mask` | `amount_lo=0.1`, `amount_hi=0.5`, `sigma=1.0`, `kernel_width=11`, `seed=0` | Spectral sharpening via unsharp masking: X + k * (X - smooth(X)) |
| `augmentation.spectral.band_mask` | `n_bands_lo=1, n_bands_hi=3, bw_lo=5, bw_hi=15, mode="zero"` | Mask random bands with zeros or use `mode="interp"` |
| `augmentation.spectral.channel_dropout` | `dropout_prob=0.05`, `mode='zero'`, `seed=0` | Randomly zeroes out individual spectral channels |
| `augmentation.spectral.local_clip` | `n_regions=1, width_lo=5, width_hi=15` | Clip local regions of the spectrum |

---

## Mixup

Both mixup methods require numeric targets. Write them in a `sample_augmentation` step, such as
`{"sample_augmentation": {"transformers": [roles.Mixup(alpha=0.2)], "count": 1}}`. Only training rows get copies, and the
target of a copy is mixed with the same weight as its spectrum. See {doc}`/user_guide/augmentation/augmentations`.

| Class or method ID | Key Parameters | Description |
|-------|---------------|-------------|
| `augmentation.mixup.mixup` | `alpha=0.2, per_batch=False` | Blend training pairs and their numeric targets using a common weight |
| `augmentation.mixup.local_mixup` | `alpha=0.2, k_neighbors=5` | Choose a partner among the nearest other training rows |
| `augmentation.scattering.scatter_sim_msc` | `a_low=-0.05`, `a_high=0.05`, `b_low=0.9`, `b_high=1.1`, `reference=[]` | Simple MSC-style scatter simulation between samples |

---

## Physical / Instrumental

| Class or method ID | Key Parameters | Description |
|-------|---------------|-------------|
| `augmentation.drift.path_length` | `path_length_std=0.05`, `min_path_length=0.1`, `variation_scope="sample"` | Simulates optical path length variation via multiplicative scaling |
| `augmentation.scattering.batch_effect` | `offset_std=0.0`, `slope_std=0.0`, `gain_std=0.0`, `variation_scope="sample"` | Simulates batch/session effects with wavelength-dependent offset and gain |
| `augmentation.scattering.instrument_broaden` | `fwhm=5.0`, `use_fwhm_range=False`, `fwhm_low=3.0`, `fwhm_high=8.0`, `variation_scope='sample'`, `seed=0` | Simulates spectral resolution broadening via Gaussian convolution |
| `augmentation.scattering.dead_band` | `n_bands=1`, `width_low=5`, `width_high=10`, `noise_std=0.05`, `probability=0.0`, `variation_scope='sample'`, `seed=0` | Simulates dead spectral bands from detector saturation or failure |

---

## Environmental

A run gives the wavelengths of the dataset to these methods.

| Class or method ID | Key Parameters | Description |
|-------|---------------|-------------|
| `augmentation.environmental.temperature` | `temperature_delta=0.0`, `use_temp_range=False`, `temp_low=-5.0`, `temp_high=5.0`, `enable_shift=True` | Simulates temperature-induced spectral changes (peak shifts, intensity, broadening) |
| `augmentation.environmental.moisture` | `water_activity_delta=0.0`, `use_aw_range=False`, `aw_low=0.0`, `aw_high=1.0`, `reference_water_activity=0.5`, `free_water_fraction=0.3`, `bound_water_shift=25.0`, `moisture_content=0.1`, `enable_shift=True`, `enable_intensity=True`, `seed=0` | Simulates moisture/water activity effects on NIR spectra |

---

## Scattering

These operators require wavelength information.

| Class or method ID | Key Parameters | Description |
|-------|---------------|-------------|
| `augmentation.scattering.particle_size` | `mean_size_um=50.0`, `size_variation_um=15.0`, `use_size_range=False`, `size_range_low_um=5.0`, `size_range_high_um=500.0`, `reference_size_um=50.0`, `wavelength_exponent=1.5`, `size_effect_strength=0.1`, `include_path_length=True`, `path_length_sensitivity=0.5`, `seed=0` | Simulates particle size effects on scattering (wavelength-dependent baseline) |
| `augmentation.scattering.emsc_distort` | `mult_low=0.9`, `mult_high=1.1`, `add_low=-0.05`, `add_high=0.05`, `polynomial_order=2`, `polynomial_strength=0.02`, `correlation=0.3`, `seed=0` | Applies EMSC-style polynomial scattering distortions |

---

## Edge Artifacts

These operators require wavelength information and simulate detector boundary effects.

| Class or method ID | Key Parameters | Description |
|-------|---------------|-------------|
| `augmentation.edge_artifacts.detector_rolloff` | `detector_model='generic_nir'`, `effect_strength=1.0`, `noise_amplification=0.02`, `include_baseline_distortion=True`, `seed=0` | Simulates detector sensitivity roll-off at spectral edges |
| `augmentation.edge_artifacts.stray_light` | `stray_light_fraction=0.001`, `edge_enhancement=2.0`, `edge_width=0.1`, `include_peak_truncation=True`, `seed=0` | Simulates stray light effects (peak truncation at edges) |
| `augmentation.edge_artifacts.edge_curvature` | `curvature_strength=0.02`, `curvature_type='random'`, `asymmetry=0.0`, `edge_focus=0.7`, `seed=0` | Simulates edge curvature/baseline bending from optical aberrations |
| `augmentation.edge_artifacts.truncated_peak` | `peak_probability=0.5`, `amplitude_min=0.01`, `amplitude_max=0.1`, `width_min=50.0`, `width_max=200.0`, `left_edge=True`, `right_edge=True`, `seed=0` | Adds truncated peaks at spectral boundaries |
| `augmentation.edge_artifacts.edge_artifacts` | `detector_roll_off=True`, `stray_light=True`, `edge_curvature=True`, `truncated_peaks=True`, `overall_strength=1.0`, `detector_model='generic_nir'`, `seed=0` | Combined edge artifacts augmenter (applies multiple edge effects) |

Available detector models for `augmentation.edge_artifacts.detector_rolloff`:
- `"ingaas_standard"` -- Standard InGaAs (1000-1600 nm optimal)
- `"ingaas_extended"` -- Extended InGaAs (1100-2200 nm optimal)
- `"pbs"` -- PbS detector (1000-2800 nm optimal)
- `"silicon_ccd"` -- Silicon CCD (400-900 nm optimal)
- `"generic_nir"` -- Generic NIR detector (900-1700 nm optimal)

---

## Spline-Based

| Class or method ID | Key Parameters | Description |
|-------|---------------|-------------|
| `augmentation.splines.spline_smoothing` | `seed=0` | Applies a smoothing spline to each spectrum |
| `augmentation.splines.spline_x_perturbations` | `spline_degree=3`, `perturbation_density=0.05`, `perturbation_range_min=-0.1`, `perturbation_range_max=0.1` | Perturbs the wavelength (x) axis via B-spline control points |
| `augmentation.splines.spline_y_perturbations` | `spline_points=-1`, `perturbation_intensity=0.005`, `seed=0` | Perturbs the intensity (y) axis via B-spline control points |
| `augmentation.splines.spline_x_simplification` | `spline_points=-1, uniform=False` | Reconstruct spectra from sampled control points |
| `augmentation.splines.spline_curve_simplification` | `spline_points=-1, uniform=False` | Simplify spectra by cubic spline interpolation |

---

## Random Geometric

| Class or method ID | Key Parameters | Description |
|-------|---------------|-------------|
| `augmentation.random.rotate_translate` | `p_range=2.0`, `y_factor=3.0`, `seed=0` | Rotation and translation augmentation: adds piecewise linear distortion |
| `augmentation.random.random_x_op` | `op_kind="multiply"`, `operator_range_min=0.97`, `operator_range_max=1.03`, `arithmetic="float64"` | Random multiplicative/additive operations on spectra |

---

## See Also

- {doc}`../reference/transforms` -- Preprocessing transforms reference
- {doc}`../reference/pipeline_keywords` -- Pipeline keyword syntax (including `sample_augmentation` and `feature_augmentation`)

## What the perturbations mean

```{figure} /assets/guide/augmentation.svg
:alt: The original synthetic spectrum shares peak positions with versions perturbed by additive noise and by a gain plus offset.

Illustrative acquisition changes. Copies share the original sample's identity
and target assumptions; they do not add independent validation evidence.
```

| Mechanism | Operators | Interpretation and important limit |
|---|---|---|
| Detector noise | roles.GaussianNoise, roles.HeteroNoise | Constant-relative versus signal-dependent uncertainty; too much noise erases weak peaks |
| Gain/scatter | roles.MultiplicativeNoise, roles.PathLength, roles.ScatterSimMSC | Alters intensity without moving peaks; may conflict with a concentration target if used beyond plausible acquisition variability |
| Baseline | roles.LinearDrift, roles.PolyDrift, roles.BatchEffect | Adds nuisance offset/slope/curvature; batch-wide perturbations differ from independent sample noise |
| Calibration drift | augmentation.wavelength.wavelength_shift, augmentation.wavelength.wavelength_stretch, augmentation.wavelength.local_warp | Moves spectral features; shift/scale/warp have different geometry and boundary behavior |
| Local amplitude | augmentation.spectral.magnitude_warp, roles.BandPerturb | Alters broad envelopes or particular bands; can change the chemical meaning of a band |
| Resolution | augmentation.spectral.gauss_jitter, augmentation.scattering.instrument_broaden, augmentation.spectral.unsharp_mask | Blur or sharpen local detail; broadening is a more direct resolution model than arbitrary sharpening |
| Missing/saturated channels | augmentation.spectral.band_mask, augmentation.spectral.channel_dropout, augmentation.scattering.dead_band, augmentation.spectral.local_clip, roles.SpikeNoise | Simulates failures rather than an alternative physical sample; zero masking and interpolation produce different signatures |
| Inter-sample mixing | augmentation.mixup.mixup, augmentation.mixup.local_mixup | Requires a meaningful mixed-target assumption; nearest-neighbor structure and source origins matter |
| Spline perturbations | augmentation.splines.spline_smoothing, roles.SplineXPerturbations, augmentation.splines.spline_y_perturbations, augmentation.splines.spline_x_simplification, augmentation.splines.spline_curve_simplification | Changes curve smoothness, axis, amplitude or representation; distinguish displacement from simplification |
| Environmental changes | roles.Temperature, augmentation.environmental.moisture | Models effects associated with temperature/water; those effects may also affect the true target |
| Particle scattering | augmentation.scattering.particle_size, augmentation.scattering.emsc_distort | Empirical wavelength-dependent scattering; not a complete physical scattering simulation |
| Detector edges | augmentation.edge_artifacts.detector_rolloff, augmentation.edge_artifacts.stray_light, augmentation.edge_artifacts.edge_curvature, augmentation.edge_artifacts.truncated_peak, augmentation.edge_artifacts.edge_artifacts | Models edge sensitivity, flattening, curvature or truncated peaks; detector range and wavelength units are essential |
| General geometry | augmentation.random.rotate_translate, roles.RandomXOp | Broad numerical transformations; justify their relation to actual instrument variability |

These mechanisms are hypotheses about deployment variability. Use an unchanged
baseline and the same independent-unit folds to test each hypothesis. A visibly
plausible curve does not establish target-label validity or improved accuracy.

## Sample versus feature augmentation

```{figure} /assets/guide/sample_augmentation.svg
:alt: Training copies keep origin identities while validation remains unchanged.

Educational workflow result; read the accompanying explanation for scope and interpretation.
```

Sample augmentation increases training observations; feature augmentation
adds representations of each observation. Prediction must replay the feature
construction needed by the fitted model, while training-only sample generation
is skipped. The container, rather than the augmentation class name alone,
determines workflow semantics. See {doc}`nodes/sample_augmentation` and
{doc}`nodes/feature_augmentation` for layout, counts and replay rules.

Augmented rows must remain with their original in every train/validation split.
If an operator combines several origins, its relation must be accounted for;
arbitrary random splitting after augmentation creates leakage. The reported
sample count should distinguish independent samples from generated rows.

## Diagnose an augmentation experiment

Inspect before/after overlays, peak positions, signal ranges and target
distribution. Check that held-out rows are unchanged and original-to-copy
relations are recorded. Compare per-origin errors, not only errors averaged
over generated rows. If augmentation helps one instrument but harms another,
report the subgroup effect and revisit the assumed perturbation distribution.
For parameter and method details use `nirs4all.operators.augmentation` under
{doc}`/api/modules`.

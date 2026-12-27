# Wavelength grid resampling

`roles.Resampler` interpolates every spectrum onto an increasing target
grid. Downsampling reduces width. A finer grid changes the spacing but
cannot recover information lost at acquisition.

## Basic usage

```python
import numpy as np
from n4m import roles

wavelengths = np.linspace(2500, 1000, 301)
spectra = np.sin(wavelengths[None, :] / 100)
order = np.argsort(wavelengths)
target = np.linspace(1000, 2500, 100)
resampler = roles.Resampler(target_wavelengths=target, method="linear", axis_unit="nm")
result = resampler.fit_transform(spectra[:, order], axis=wavelengths[order])
assert result.shape == (1, 100)
```

Always use the same column permutation for the spectral data and their
physical coordinates. Apply it to future spectra before calling `transform`.
A run reads the axis from the headers of the dataset. In a
multi-source pipeline, give it one target vector per source when grids differ.
Keep the same unit on both sides. Fit separately on the training rows of
each fold and carry the fitted axis into subsequent operations at full precision.

## Parameters

| Option | Meaning |
| --- | --- |
| `target_wavelengths` | Increasing target coordinates. Alternatively use `tgt_min`, `tgt_step` and `tgt_n` together. The two forms are mutually exclusive. |
| `method` | `linear`, `nearest`, `cubic`, `quadratic` or `zero`. Use `linear` for a first-order spline. |
| `axis_unit` | The unit of the grid: `nm`, `um`, `cm-1` or `unspecified`. In a run, the axis of the spectra is converted to it. Without it, the grid has the unit of the spectra, and a grid that lies wholly outside their axis stops the run. With `fit_transform`, give `axis` in this unit. |
| `use_crop` | Set to `True` with `crop_min` and `crop_max` to restrict the source region before interpolation. |
| `bounds_error` | Set to `True` to reject targets outside the source range. |
| `fill_value` | Fixed value outside the range, zero by default. Choose `extrapolate=True` explicitly for extrapolation. |

## Examples

### Example 1: Downsampling for Faster Processing

```python
from sklearn.preprocessing import MinMaxScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from n4m import roles
import numpy as np

# Reduce from 200 to 50 wavelengths
target_wl = np.linspace(1000, 2500, 50)

pipeline = [
    roles.Resampler(target_wavelengths=target_wl, method='linear'),
    roles.SNV(),
    MinMaxScaler(),
    ShuffleSplit(n_splits=5, random_state=42),
    {"y_processing": MinMaxScaler()},
    {"model": PLSRegression(n_components=10)},
]
```

### Example 2: Upsampling for Higher Resolution

```python
# Increase from 200 to 500 wavelengths using cubic interpolation
target_wl = np.linspace(1000, 2500, 500)

pipeline = [
    roles.Resampler(target_wavelengths=target_wl, method='cubic'),
    # ... rest of pipeline
]
```

### Example 3: Focusing on Specific Wavelength Range

```python
# Focus on fingerprint region (1300-1800 nm)
target_wl = np.linspace(1300, 1800, 100)

pipeline = [
    roles.Resampler(
        target_wavelengths=target_wl,
        use_crop=True, crop_min=1250, crop_max=1850,  # Crop with buffer
        method='linear'
    ),
    # ... rest of pipeline
]
```

### Example 4: Multi-Source with Different Target Grids

```python
# Different sampling for each source
target_wl_list = [
    np.linspace(1000, 2500, 100),  # Source 0: standard resolution
    np.linspace(1100, 2300, 150),  # Source 1: higher resolution in narrower range
]

pipeline = [
    roles.Resampler(target_wavelengths=target_wl_list),
    # ... rest of pipeline
]
```

### Example 5. Compare interpolation methods

Fit a fresh role for each interpolation method on the same training
partition. Choose the grid and method by validation error. Use the retained
test set only after selection. See `U04_wavelength_handling.py` for an
example with measured coordinates and a reference grid.

## See Also

- {doc}`/user_guide/preprocessing/snv` - Spectral normalization
- {doc}`/user_guide/preprocessing/cheatsheet` - Preprocessing cheatsheet
- {doc}`/user_guide/preprocessing/index` - All preprocessing options

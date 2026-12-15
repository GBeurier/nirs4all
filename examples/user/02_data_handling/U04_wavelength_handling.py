"""
U04 - Wavelength Handling: Resampling and Unit Conversion
==========================================================

Handle wavelength grids: interpolation, downsampling, and unit conversion.

This tutorial covers:

* Resampler operator for wavelength interpolation
* Downsampling to fewer wavelengths
* Focusing on specific spectral regions
* Wavelength header units (nm, cm⁻¹)

Prerequisites
-------------
Complete :ref:`U03_multi_source` first.

Next Steps
----------
See :ref:`03_preprocessing/U01_preprocessing_basics` for NIRS preprocessing techniques.

Duration: ~3 minutes
Difficulty: ★★☆☆☆
"""

# Standard library imports
import argparse

import numpy as np
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit

# Third-party imports
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.transforms import StandardNormalVariate

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U04 Wavelength Handling Example')
parser.add_argument('--plots', action='store_true', help='Save plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Understanding Wavelength Resampling
# =============================================================================
print("\n" + "=" * 60)
print("U04 - Wavelength Handling")
print("=" * 60)

print("""
Wavelength resampling is useful for:

  • Combining data from different instruments (different wavelength grids)
  • Standardizing wavelength resolution across datasets
  • Focusing on specific spectral regions of interest
  • Reducing dimensionality while preserving spectral shape

The Resampler operator uses native interpolation to estimate spectral
values at new wavelengths.
""")

# =============================================================================
# Section 2: Get Reference Wavelengths
# =============================================================================
print("\n" + "-" * 60)
print("Loading Reference Dataset")
print("-" * 60)

# Get wavelengths from a reference dataset
ref_config = DatasetConfigs("sample_data/regression_2")
ref_dataset = list(ref_config.iter_datasets())[0]
target_wavelengths = np.sort(ref_dataset.float_headers(0))

print("Reference dataset wavelengths:")
print(f"   Count: {len(target_wavelengths)} points")
print(f"   Range: {target_wavelengths[0]:.1f} to {target_wavelengths[-1]:.1f}")

# =============================================================================
# Section 3: Resample to Match Another Dataset
# =============================================================================
print("\n" + "-" * 60)
print("Example 1: Resample to Match Reference Dataset")
print("-" * 60)

# Load source dataset to demonstrate resampling
src_config = DatasetConfigs("sample_data/regression_3")
src_dataset = list(src_config.iter_datasets())[0]
src_wavelengths = src_dataset.float_headers(0)

src_X = src_dataset.x({"partition": "train"}, layout="2d")
order = np.argsort(src_wavelengths)
src_X, src_wavelengths = src_X[:, order], src_wavelengths[order]

print(f"   Source: {len(src_wavelengths)} points ({src_wavelengths[0]:.1f} to {src_wavelengths[-1]:.1f})")

# Apply resampler directly to see the effect
resampler = roles.Resampler(target_wavelengths=target_wavelengths, method='linear')
X_resampled = resampler.fit_transform(src_X, axis=src_wavelengths)

print(f"   Target: {len(target_wavelengths)} points ({target_wavelengths[0]:.1f} to {target_wavelengths[-1]:.1f})")
print(f"   ✓ Resampled {X_resampled.shape[0]} spectra: {src_X.shape[1]} → {X_resampled.shape[1]} features")

# =============================================================================
# Section 4: Downsample to Fewer Points
# =============================================================================
print("\n" + "-" * 60)
print("Example 2: Downsample to 10 Wavelengths")
print("-" * 60)

# Create 10 evenly spaced points
# Note: Keep order consistent (descending if original is descending)
target_wl_downsample = np.linspace(5966, 11012, 10)  # Increasing grid

resampler_down = roles.Resampler(target_wavelengths=target_wl_downsample, method='linear')
X_down = resampler_down.fit_transform(src_X, axis=src_wavelengths)

print(f"   ✓ Downsampled from {src_X.shape[1]} to {X_down.shape[1]} points")
print(f"   Wavelengths: {target_wl_downsample}")

# =============================================================================
# Section 5: Focus on Specific Spectral Region
# =============================================================================
print("\n" + "-" * 60)
print("Example 3: Focus on Fingerprint Region")
print("-" * 60)

# Focus on a specific region with higher resolution
target_wl_region = np.linspace(7000, 9500, 50)  # 50 points in fingerprint region

resampler_region = roles.Resampler(target_wavelengths=target_wl_region, method='linear')
X_region = resampler_region.fit_transform(src_X, axis=src_wavelengths)

print(f"   ✓ Focused on region: 9500-7000 cm⁻¹ with {X_region.shape[1]} points")

# =============================================================================
# Section 6: Full Pipeline with Resampling
# =============================================================================
print("\n" + "-" * 60)
print("Example 4: Full Pipeline with Resampling")
print("-" * 60)

# Downsample then train a model
target_wl_model = np.linspace(5966, 11012, 50)  # 50 evenly spaced

# Keep feature values and physical headers in the same increasing order.
from nirs4all.data import SpectroDataset

ordered = SpectroDataset("ordered_spectra")
for partition in ("train", "test"):
    rows = {"partition": partition}
    X = src_dataset.x(rows, layout="2d")
    if len(X):
        ordered.add_samples(X[:, order], rows, headers=src_wavelengths.astype(str).tolist(), header_unit=src_dataset.header_unit(0))
        ordered.add_targets(src_dataset.y(rows))

result4 = nirs4all.run(
    engine="dag-ml",
    pipeline=[
        # Downsample
        roles.Resampler(target_wavelengths=target_wl_model, method='linear'),
    
        # Standard preprocessing
        MinMaxScaler(),
        StandardNormalVariate(),
    
        # Cross-validation
        ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
    
        # Model
        {"model": PLSRegression(n_components=10), "name": "PLS-10"},
    ],
    dataset=ordered,
    name="ResampledModel",
    verbose=1,
    save_artifacts=True,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print("\n📊 Model trained on resampled data:")
print("   Original features: ~125 wavelengths")
print("   Resampled features: 50 wavelengths")
print(f"   Best RMSE: {result4.best_rmse:.4f}")
r2_value = result4.best_r2
print(f"   Best R²: {r2_value:.4f}" if not np.isnan(r2_value) else "   Best R²: (see test metrics)")

# =============================================================================
# Section 7: Interpolation Methods
# =============================================================================
print("\n" + "-" * 60)
print("Interpolation Methods")
print("-" * 60)

print("""
The Resampler supports several interpolation methods:

  'linear'    - Linear interpolation (default, fast)
  'cubic'     - Cubic spline (smooth but slower)
  'quadratic' - Quadratic interpolation
  'nearest'   - Nearest neighbor (fast, preserves discrete features)

Choose based on your spectral data characteristics:
  • Smooth spectra: 'linear' or 'cubic'
  • Discrete/step features: 'nearest'
  • High-frequency content: 'cubic' to preserve details
""")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
Wavelength Handling with Resampler:

  1. Match another dataset's wavelengths:
     Resampler(target_wavelengths=other_wavelengths)

  2. Downsample to fewer points:
     target_wl = np.linspace(start, end, n_points)
     Resampler(target_wavelengths=target_wl)

  3. Focus on specific region:
     region_wl = np.linspace(7000, 9500, 50)
     Resampler(target_wavelengths=region_wl)

  4. Choose interpolation method:
     Resampler(..., method='cubic')

Key parameters:
  target_wavelengths  - Array of desired wavelengths
  method              - 'linear', 'cubic', 'quadratic', 'nearest'

Header unit configuration (in DatasetConfigs):
  DatasetConfigs(path, params={'header_unit': 'nm'})
  DatasetConfigs(path, params={'header_unit': 'cm-1'})

Use cases:
  • Instrument standardization
  • Transfer learning between instruments
  • Feature reduction with spectral awareness
  • Region-of-interest analysis

Next: See 03_preprocessing/U01_preprocessing_basics.py for NIRS preprocessing
""")

if args.show:
    import matplotlib.pyplot as plt
    plt.show()

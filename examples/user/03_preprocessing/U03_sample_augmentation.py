"""
U03 - Sample Augmentation: Data Augmentation for NIRS
======================================================

Augment training data with spectral transformations.

This tutorial covers:

* sample_augmentation for data augmentation
* Built-in spectral augmenters
* Balanced augmentation for class imbalance
* Visualization of augmented samples

Prerequisites
-------------
Complete :ref:`U01_preprocessing_basics` first.

Next Steps
----------
See :ref:`U04_signal_conversion` for absorbance/reflectance handling.

Duration: ~4 minutes
Difficulty: ★★★☆☆
"""

# Standard library imports
import argparse

# Third-party imports
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, ShuffleSplit

# NIRS4All imports
import nirs4all

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U03 Sample Augmentation Example')
parser.add_argument('--plots', action='store_true', help='Save plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: What is Sample Augmentation?
# =============================================================================
print("\n" + "=" * 60)
print("U03 - Sample Augmentation")
print("=" * 60)

print("""
Sample Augmentation generates synthetic training samples by applying
realistic spectral transformations to your data.

Benefits:
  ✓ Increase effective training set size
  ✓ Improve model generalization
  ✓ Handle class imbalance
  ✓ Simulate measurement variability

Available Augmenters:

  📊 NOISE
     roles.GaussianNoise - Add Gaussian noise
     roles.MultiplicativeNoise   - Multiplicative gain variations

  📈 GEOMETRY
     roles.RotateTranslate      - Rotate and shift spectra
     roles.WavelengthShift       - Shift in wavelength axis
     roles.WavelengthStretch     - Stretch/compress wavelength axis

  📉 BASELINE
     roles.LinearDrift     - Add linear drift
     roles.PolyDrift - Add polynomial drift

  🔧 SPLINE
     roles.SplineYPerturbations  - Smooth Y-axis perturbations
     roles.SplineXSimplification - Reduce spectral resolution

  🎲 SCATTER
     roles.ScatterSimMSC   - Simulate scatter effects

  🔀 MIXUP
     roles.Mixup           - Mix two training samples, spectra and targets together
""")

# This file declares that the data have no row of band names. Otherwise the first sample would be
# read as the wavelength axis, and WavelengthShift and LinearDrift would use its values.
regression_data = "sample_data/regression.yaml"

# =============================================================================
# Section 2: Basic Augmentation
# =============================================================================
print("\n" + "-" * 60)
print("Section 2: Basic Augmentation")
print("-" * 60)

print("""
Use sample_augmentation with a list of transformers.
Each original sample generates 'count' augmented samples.
""")


result_basic = nirs4all.run(
    pipeline=[
        # Augment: each sample generates 2 augmented versions
        {"sample_augmentation": {
            "transformers": [
                roles.RotateTranslate(p_range=2, y_factor=3),
                roles.GaussianNoise(sigma=0.01),
            ],
            "count": 2,
            "selection": "random",
            "random_state": 42,
        }},
    
        # Simple model
        ShuffleSplit(n_splits=2, random_state=42),
        {"model": PLSRegression(n_components=5)},
    ],
    dataset=regression_data,
    name="BasicAug",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nResult with augmentation: RMSE = {result_basic.best.score('test.rmse'):.4f}")

# =============================================================================
# Section 3: Balanced Augmentation for Classification
# =============================================================================
print("\n" + "-" * 60)
print("Section 3: Balanced Augmentation for Classification")
print("-" * 60)

print("""
Use balance='y' to automatically balance classes.
The minority class is augmented to match the majority class.
""")

# Split configuration for classification
split_step = {"split": GroupKFold(n_splits=2), "group": "Sample_ID"}


result_balanced = nirs4all.run(
    pipeline=[
        # Balanced augmentation: augment to match majority class
        {"sample_augmentation": {
            "transformers": [roles.RotateTranslate(p_range=2, y_factor=3)],
            "balance": "y",           # Balance by target
            "ref_percentage": 1.0,    # Match 100% of majority class
            "selection": "random",
            "random_state": 42,
        }},
    
    split_step,
        {"model": RandomForestClassifier(n_estimators=5, random_state=42)},
    ],
    dataset="sample_data/classification",
    name="BalancedAug",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

# =============================================================================
# Section 4: Balanced Augmentation with Limits
# =============================================================================
print("\n" + "-" * 60)
print("Section 4: Balanced Augmentation with Limits")
print("-" * 60)

print("""
Control augmentation intensity with:
  target_size - Fixed number of samples per class
  max_factor  - Maximum augmentation ratio (e.g., 2x)
  ref_percentage - Percentage of majority class to target
""")

# Option 1: Fixed target size

result_fixed = nirs4all.run(
    pipeline=[
        {"sample_augmentation": {
            "transformers": [roles.RotateTranslate()],
            "balance": "y",
            "target_size": 30,  # Each class gets exactly 30 samples
            "random_state": 42,
        }},
        split_step,
        {"model": RandomForestClassifier(n_estimators=50, random_state=42)},
    ],
    dataset="sample_data/classification",
    name="FixedSize",
    verbose=0
)
print(f"   target_size=30 CV balanced accuracy {result_fixed.best.score('cv.balanced_accuracy'):.1%}")

# Option 2: Max factor

result_maxfactor = nirs4all.run(
    pipeline=[
        {"sample_augmentation": {
            "transformers": [roles.RotateTranslate()],
            "balance": "y",
            "max_factor": 2.0,  # Max 2x augmentation
            "random_state": 42,
        }},
        split_step,
        {"model": RandomForestClassifier(n_estimators=50, random_state=42)},
    ],
    dataset="sample_data/classification",
    name="MaxFactor",
    verbose=0
)
print(f"   max_factor=2.0 CV balanced accuracy {result_maxfactor.best.score('cv.balanced_accuracy'):.1%}")

# =============================================================================
# Section 5: Regression Balancing with Binning
# =============================================================================
print("\n" + "-" * 60)
print("Section 5: Regression Balancing with Binning")
print("-" * 60)

print("""
For regression, use bins to create pseudo-classes for balancing.
  bins - Number of bins to create
  binning_strategy - 'equal_width' or 'quantile'
""")


result_reg_balanced = nirs4all.run(
    pipeline=[
        {"sample_augmentation": {
            "transformers": [
                roles.RotateTranslate(p_range=2, y_factor=3),
                roles.GaussianNoise(sigma=0.01),
            ],
            "balance": "y",
            "bins": 5,                    # Create 5 bins from Y values
            "binning_strategy": "quantile",  # Equal population bins
            "ref_percentage": 0.8,        # Target 80% of largest bin
            "random_state": 42,
        }},
    
    ShuffleSplit(n_splits=2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ],
    dataset=regression_data,
    name="RegBalanced",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nBalanced regression augmentation: RMSE = {result_reg_balanced.best.score('test.rmse'):.4f}")

# =============================================================================
# Section 6: Comprehensive Augmentation Example
# =============================================================================
print("\n" + "-" * 60)
print("Section 6: Comprehensive Augmentation Pipeline")
print("-" * 60)


result_comprehensive = nirs4all.run(
    pipeline=[
        {"sample_augmentation": {
            "transformers": [
                # Geometric transforms
                roles.RotateTranslate(p_range=2, y_factor=3),
                roles.WavelengthShift(),
                roles.MagnitudeWarp(),
    
                # Noise
                roles.GaussianNoise(sigma=0.005),
                roles.MultiplicativeNoise(sigma_gain=0.02),
    
                # Baseline
                roles.LinearDrift(offset_min=-.1, offset_max=.1, slope_min=-.001, slope_max=.001),
    
                # Spline
                roles.SplineYPerturbations(perturbation_intensity=0.003),
            ],
            "count": 4,
            "selection": "random",
            "random_state": 42,
        }},
    
        ShuffleSplit(n_splits=2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ],
    dataset=regression_data,
    name="Comprehensive",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nComprehensive augmentation: RMSE = {result_comprehensive.best.score('test.rmse'):.4f}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
Sample Augmentation Configuration:

  Basic Usage:
    {"sample_augmentation": {
        "transformers": [roles.RotateTranslate(), roles.GaussianNoise(sigma=0.01)],
        "count": 2,              # Augmented samples per original
        "selection": "random",   # 'random' or 'all'
        "random_state": 42,
    }}

  Balanced Augmentation:
    {"sample_augmentation": {
        "transformers": [roles.RotateTranslate()],
        "balance": "y",           # Balance by target
        "ref_percentage": 1.0,    # Match majority class
        # or: "target_size": 50   # Fixed count per class
        # or: "max_factor": 2.0   # Max augmentation ratio
    }}

  Regression Balancing:
    {"sample_augmentation": {
        "transformers": [...],
        "balance": "y",
        "bins": 5,                    # Number of bins
        "binning_strategy": "quantile",  # or 'equal_width'
    }}

Available Augmenters:
  roles.RotateTranslate, roles.GaussianNoise, roles.MultiplicativeNoise,
  roles.LinearDrift, roles.PolyDrift, roles.WavelengthShift,
  roles.WavelengthStretch, roles.MagnitudeWarp, roles.SplineYPerturbations,
  roles.SplineXPerturbations, roles.ScatterSimMSC, ...

Next: U04_signal_conversion.py - Absorbance/Reflectance handling
""")

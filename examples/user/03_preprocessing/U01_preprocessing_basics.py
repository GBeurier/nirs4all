"""
U01 - Preprocessing Basics: NIRS-Specific Transformations
==========================================================

Overview of standard NIRS preprocessing techniques.

This tutorial covers:

* Scatter correction: SNV, MSC
* Baseline correction: Detrend
* Derivatives: First, Second, Savitzky-Golay
* Smoothing: Gaussian, Savitzky-Golay
* Wavelet: Haar

Prerequisites
-------------
Complete the data handling examples first.

Next Steps
----------
See :ref:`U02_feature_augmentation` for preprocessing exploration.

Duration: ~3 minutes
Difficulty: ★★☆☆☆
"""

# Standard library imports
import argparse

import matplotlib.pyplot as plt
from n4m import roles
from n4m.roles import FirstDerivative, Gaussian, SecondDerivative

# Third-party imports
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit

# NIRS4All imports
import nirs4all

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U01 Preprocessing Basics Example')
parser.add_argument('--plots', action='store_true', help='Save plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Overview of NIRS Preprocessing
# =============================================================================
print("\n" + "=" * 60)
print("U01 - NIRS Preprocessing Techniques")
print("=" * 60)

print("""
NIRS preprocessing addresses common spectral issues:

  📊 SCATTER CORRECTION
     roles.SNV        - Per-sample mean-centering and scaling
     MSC (roles.MSC) - Regression-based correction

  📈 BASELINE CORRECTION
     Detrend - Remove polynomial baseline drift

  📉 DERIVATIVES
     FirstDerivative  - Enhance peaks, remove constant baseline
     SecondDerivative - Enhance peaks more, remove linear baseline
     SavitzkyGolay    - Smoothed derivatives using polynomial fitting

  🔊 SMOOTHING
     Gaussian     - Gaussian convolution smoothing
     SavitzkyGolay - Polynomial smoothing (also does derivatives)

  🌊 WAVELET
     Haar - Haar wavelet transform for denoising
""")

# =============================================================================
# Section 2: Scatter Correction
# =============================================================================
print("\n" + "-" * 60)
print("Section 2: Scatter Correction")
print("-" * 60)

# Pipeline with SNV

result_snv = nirs4all.run(
    pipeline=[
        "chart_2d",
        roles.SNV(),
        ShuffleSplit(n_splits=2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ],
    dataset="sample_data/regression.yaml",
    name="SNV",
    verbose=0,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)
print(f"   SNV - validation RMSE: {result_snv.best.score('cv.rmse'):.4f}")

# Pipeline with MSC

result_msc = nirs4all.run(
    pipeline=[
        "chart_2d",
        roles.MSC(),
        ShuffleSplit(n_splits=2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ],
    dataset="sample_data/regression.yaml",
    name="MSC",
    verbose=0,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)
print(f"   MSC - validation RMSE: {result_msc.best.score('cv.rmse'):.4f}")

# =============================================================================
# Section 3: Derivatives
# =============================================================================
print("\n" + "-" * 60)
print("Section 3: Derivatives")
print("-" * 60)

# First derivative
result_d1 = nirs4all.run(
    pipeline=[
        FirstDerivative(),
        ShuffleSplit(n_splits=2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ],
    dataset="sample_data/regression.yaml",
    name="FirstDeriv",
    verbose=0
)
print(f"   FirstDerivative - validation RMSE: {result_d1.best.score('cv.rmse'):.4f}")

# Second derivative
result_d2 = nirs4all.run(
    pipeline=[
        SecondDerivative(),
        ShuffleSplit(n_splits=2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ],
    dataset="sample_data/regression.yaml",
    name="SecondDeriv",
    verbose=0
)
print(f"   SecondDerivative - validation RMSE: {result_d2.best.score('cv.rmse'):.4f}")

# Savitzky-Golay derivative
result_sg = nirs4all.run(
    pipeline=[
        roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1, mode="interp"),
        ShuffleSplit(n_splits=2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ],
    dataset="sample_data/regression.yaml",
    name="SavGol",
    verbose=0
)
print(f"   SavitzkyGolay (d1) - validation RMSE: {result_sg.best.score('cv.rmse'):.4f}")

# =============================================================================
# Section 4: Smoothing
# =============================================================================
print("\n" + "-" * 60)
print("Section 4: Smoothing")
print("-" * 60)

# Gaussian smoothing
result_gauss = nirs4all.run(
    pipeline=[
        Gaussian(sigma=2),
        ShuffleSplit(n_splits=2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ],
    dataset="sample_data/regression.yaml",
    name="Gaussian",
    verbose=0
)
print(f"   Gaussian (sigma=2) - validation RMSE: {result_gauss.best.score('cv.rmse'):.4f}")

# Savitzky-Golay smoothing (deriv=0)
result_sg_smooth = nirs4all.run(
    pipeline=[
        roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=0, mode="interp"),
        ShuffleSplit(n_splits=2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ],
    dataset="sample_data/regression.yaml",
    name="SG_Smooth",
    verbose=0
)
print(f"   SavitzkyGolay (smooth) - validation RMSE: {result_sg_smooth.best.score('cv.rmse'):.4f}")

# =============================================================================
# Section 5: Combining Preprocessing Steps
# =============================================================================
print("\n" + "-" * 60)
print("Section 5: Combining Preprocessing Steps")
print("-" * 60)

# Common combination: SNV + First Derivative
result_combined = nirs4all.run(
    pipeline=[
        "chart_2d",
        roles.SNV(),
        FirstDerivative(),
        ShuffleSplit(n_splits=2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ],
    dataset="sample_data/regression.yaml",
    name="SNV_D1",
    verbose=0,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)
print(f"   SNV + FirstDerivative - validation RMSE: {result_combined.best.score('cv.rmse'):.4f}")

# Detrend + MSC + Savitzky-Golay
result_chain = nirs4all.run(
    pipeline=[
        roles.Detrend(),
        roles.MSC(),
        roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1, mode="interp"),
        ShuffleSplit(n_splits=2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ],
    dataset="sample_data/regression.yaml",
    name="Chain",
    verbose=0
)
print(f"   Detrend + MSC + SG(d1) - validation RMSE: {result_chain.best.score('cv.rmse'):.4f}")

# =============================================================================
# Section 6: Comparing All Methods
# =============================================================================
print("\n" + "-" * 60)
print("Section 6: Comparing All Methods")
print("-" * 60)

# Collect results
results = {
    'SNV': result_snv.best.score("cv.rmse"),
    'MSC': result_msc.best.score("cv.rmse"),
    'FirstDeriv': result_d1.best.score("cv.rmse"),
    'SecondDeriv': result_d2.best.score("cv.rmse"),
    'SavGol': result_sg.best.score("cv.rmse"),
    'Gaussian': result_gauss.best.score("cv.rmse"),
    'SG_Smooth': result_sg_smooth.best.score("cv.rmse"),
    'SNV+D1': result_combined.best.score("cv.rmse"),
    'Chain': result_chain.best.score("cv.rmse"),
}

# Sort by RMSE
sorted_results = sorted(results.items(), key=lambda x: x[1])

print("\nRanked by RMSE (best to worst):")
for i, (name, rmse) in enumerate(sorted_results, 1):
    print(f"   {i}. {name}: {rmse:.4f}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
NIRS Preprocessing Operators:

  SCATTER CORRECTION (path length, scattering effects):
    roles.SNV()      - SNV, per-sample normalization
    roles.MSC()                  - MSC, regression-based

  BASELINE CORRECTION:
    Detrend()  - Remove polynomial drift

  DERIVATIVES (enhance peaks, remove baselines):
    FirstDerivative()   - d/dx, removes constant baseline
    SecondDerivative()  - d²/dx², removes linear baseline
    SavitzkyGolay(deriv=1)  - Smoothed derivative

  SMOOTHING (reduce noise):
    Gaussian(sigma=2)   - Gaussian convolution
    SavitzkyGolay(deriv=0, window_length=11)  - Polynomial smoothing

  WAVELET:
    Haar()  - Haar wavelet transform

Common Combinations:
  1. SNV + FirstDerivative (scatter + baseline)
  2. MSC + SavitzkyGolay (scatter + smooth derivative)
  3. Detrend + SNV + Gaussian (full preprocessing)

Tip: Use feature_augmentation to explore combinations automatically!

Next: U02_feature_augmentation.py - Automated preprocessing exploration
""")

if args.show:
    plt.show()

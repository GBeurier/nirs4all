"""
U02 - Basic Regression: NIRS Preprocessing and Model Comparison
================================================================

A complete regression pipeline with NIRS-specific preprocessing and visualization.

This tutorial covers:

* NIRS-specific preprocessing (SNV, Detrend, Derivatives, Gaussian)
* Feature augmentation to explore preprocessing combinations
* Comparing models with different n_components

Prerequisites
-------------
Complete :ref:`U01_hello_world` first.

Next Steps
----------
See :ref:`U03_basic_classification` for classification tasks.

Duration: ~3 minutes
Difficulty: ★★☆☆☆
"""

# Standard library imports
import argparse

import matplotlib.pyplot as plt
from n4m import roles
from n4m.roles import FirstDerivative, Gaussian, Haar

# Third-party imports
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U02 Basic Regression Example')
parser.add_argument('--plots', action='store_true', help='Save plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Define Preprocessing Options
# =============================================================================
print("\n" + "=" * 60)
print("U02 - Basic Regression Pipeline")
print("=" * 60)

print("\n📋 NIRS Preprocessing Options:")
print("   • roles.SNV - scatter correction")
print("   • roles.MSC - scatter correction")
print("   • Detrend - baseline correction")
print("   • FirstDerivative - removes baseline, enhances peaks")
print("   • SavitzkyGolay - smoothing with differentiation")
print("   • Gaussian - smoothing filter")
print("   • Haar - wavelet transform")

# =============================================================================
# Section 2: Build the Pipeline
# =============================================================================
print("\n" + "-" * 60)
print("Building Pipeline")
print("-" * 60)

# Build the pipeline with feature augmentation
pipeline = [
    # The spectra of the dataset (saved with --plots, shown interactively with --show)
    "chart_2d",

    # Feature scaling
    MinMaxScaler(),

    # Target scaling
    {"y_processing": MinMaxScaler()},

    # Feature augmentation: generate preprocessing combinations
    # This creates multiple variants with different preprocessing chains
    {
        "feature_augmentation": {
            "_or_": [roles.Detrend, FirstDerivative, Gaussian, roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"), Haar],
            "pick": 2,      # Pick 2 at a time
            "count": 3      # Generate 3 combinations
        }
    },

    # Cross-validation
    ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
]

# Add PLS models with different numbers of components as a model sweep.
pipeline.append({
    "_or_": [
        {
            "name": f"PLS-{n_components}",
            "model": PLSRegression(n_components=n_components),
        }
        for n_components in [5, 10, 15]
    ]
})

print("Pipeline includes:")
print("   • MinMaxScaler for feature and target scaling")
print("   • Feature augmentation with 3 preprocessing combinations")
print("   • 3 PLS models (5, 10, 15 components)")

# =============================================================================
# Section 3: Train the Pipeline
# =============================================================================
print("\n" + "-" * 60)
print("Training Pipeline")
print("-" * 60)

result = nirs4all.run(
    pipeline=pipeline,
    dataset="sample_data/regression.yaml",
    name="BasicRegression",
    verbose=1,
    save_artifacts=True,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print("\n📊 Training complete!")
print(f"   Compared models: {len(result.models)}")
print(f"   Best RMSE in cross-validation: {result.best.score('cv.rmse'):.4f}")

# =============================================================================
# Section 4: Display Top Models
# =============================================================================
print("\n" + "-" * 60)
print("Top 5 Models")
print("-" * 60)

for i, model in enumerate(result.models.top(5), 1):
    print(f"{i}. {model.name} | RMSE: {model.score('cv.rmse'):.4f} | R²: {model.score('cv.r2'):.4f}")
    print(f"   Preprocessing: {model.preprocessings}")

# =============================================================================
# Section 5: Visualize Results
# =============================================================================
print("\n" + "-" * 60)
print("Creating Visualizations")
print("-" * 60)

charts = {
    "top_models": result.models.chart("top_models", n=3),
    "models_and_steps": result.models.chart("score_heatmap", x="name", y="preprocessings", cell="best"),
    "validation_scores": result.models.chart("score_distribution", score="cv.rmse"),
}
for name, drawn in charts.items():
    if args.plots:
        drawn.save(f"workspace/figures/U02_{name}.svg")  # Core draws SVG and PNG
    if args.show:
        drawn.figure()  # The same numbers in a matplotlib window
print(f"   ✓ Created {', '.join(charts)}")

# =============================================================================
# Validation: Ensure results are valid (no NaN metrics)
# =============================================================================
import os
import sys

# Add examples dir to find example_utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from example_utils import validate_result

# Validate results - will exit with code 1 if NaN metrics found
validate_result(result, "BasicRegression")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
What we learned:
1. NIRS-specific preprocessing (SNV, MSC, derivatives, smoothing)
2. Feature augmentation to explore preprocessing combinations
3. Charts of a run
4. Comparing models with different hyperparameters

Key preprocessing options:
  SNV/MSC     - Scatter correction
  Detrend     - Baseline correction
  Derivatives - Enhance spectral features
  SavitzkyGolay/Gaussian - Smoothing

Key visualizations:
  result.models.chart("top_models", n=3)   - Predicted against measured values of the best models
  result.models.chart("score_heatmap")     - One score for each pair of models and steps
  result.models.chart("score_distribution") - How the scores are spread

Next: U03_basic_classification.py - Classification with Random Forest
""")

if args.show:
    plt.show()

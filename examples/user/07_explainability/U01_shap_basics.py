"""
U01 - SHAP Basics: Model Explainability
=======================================

Understand model predictions using SHAP (SHapley Additive exPlanations).

This tutorial covers:

* Why SHAP for model interpretation
* Running SHAP analysis with nirs4all.explain()
* Spectral, waterfall, and beeswarm visualizations
* Binning and aggregation for spectral data

Prerequisites
-------------
Complete :ref:`06_deployment/U04_sklearn_integration` first.
Requires: pip install shap

Next Steps
----------
See :ref:`U02_shap_sklearn` for SHAP with sklearn wrapper.

Duration: ~5 minutes
Difficulty: ★★☆☆☆
"""

# Standard library imports
import argparse

from n4m import roles
from n4m.roles import Gaussian

# Third-party imports
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.pipeline import PipelineConfigs

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U01 SHAP Basics Example')
parser.add_argument('--plots', action='store_true', help='Save plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Why SHAP?
# =============================================================================
print("\n" + "=" * 60)
print("U01 - SHAP Basics: Model Explainability")
print("=" * 60)

print("""
SHAP explains model predictions:

  📊 WHAT SHAP TELLS YOU
     - Which wavelengths influence predictions
     - Direction of influence (positive/negative)
     - Importance across the spectrum

  🎯 NIRS-SPECIFIC VISUALIZATIONS
     - Spectral plot: SHAP values across wavelengths
     - Waterfall: Individual sample explanation
     - Beeswarm: Feature importance distribution

  🔧 KEY CONCEPTS
     - SHAP value: Contribution of each feature
     - Positive value: Increases prediction
     - Negative value: Decreases prediction
""")

# =============================================================================
# Section 2: Train a Model
# =============================================================================
print("\n" + "-" * 60)
print("Section 2: Train a Model")
print("-" * 60)

# Define pipeline
pipeline = [
    {"y_processing": MinMaxScaler},
    Gaussian,
    roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"),
    roles.SNV,
    MinMaxScaler,
    PLSRegression(n_components=16),
]

pipeline_config = PipelineConfigs(pipeline, "U01_SHAP")
dataset_config = DatasetConfigs("sample_data/regression_2")

print("Training model...")
result = nirs4all.run(
    pipeline_config,
    dataset_config,
    engine="dag-ml",
    save_artifacts=True,
    save_charts=args.plots or args.show,
    plots_visible=args.show,
    verbose=0,
)

print(f"\nRefit model: {result.final['model_name']}")
print(f"Held-out test RMSE: {result.best_rmse:.4f}")

# =============================================================================
# Section 3: Basic SHAP Analysis
# =============================================================================
print("\n" + "-" * 60)
print("Section 3: Basic SHAP Analysis")
print("-" * 60)

print("""
Run SHAP analysis with nirs4all.explain().
""")

# Simple SHAP configuration
shap_params = {
    'n_samples': 10,  # Size of the SHAP background. The time grows with it.
    'sample_indices': [0, 1],  # Rows to explain
    'explainer_type': 'auto',  # Exact for an affine recipe, else sampled
    'group_width': 100,  # This recipe has SNV, so it is sampled: one value for 100 columns
    'visualizations': ['spectral', 'waterfall'],
}

print("Running SHAP analysis (this may take a moment)...")
explanation = nirs4all.explain(result, dataset_config, plots_visible=args.show, **shap_params)

print(f"\nSHAP analysis complete for {explanation.n_samples} rows")
for name, path in explanation.visualizations.items():
    print(f"  {name}: {path}")

# =============================================================================
# Section 4: Advanced SHAP Configuration
# =============================================================================
print("\n" + "-" * 60)
print("Section 4: Advanced SHAP Configuration")
print("-" * 60)

print("""
Customize the bins of each figure. An affine recipe has one value
for each wavelength, and the bins put them together by region.
A sampled method gives one value for each group of columns, and a bin
holds whole groups.
""")

# Advanced SHAP configuration with per-visualization settings
shap_params_advanced = {
    'n_samples': 10,
    'sample_indices': [0, 1, 2],
    'explainer_type': 'auto',
    'group_width': 50,
    'visualizations': ['spectral', 'waterfall', 'beeswarm'],

    # Different bin sizes for each visualization
    'bin_size': {
        'spectral': 100,     # Fine-grained for spectral overview
        'waterfall': 200,    # Coarser for waterfall (fewer bars)
        'beeswarm': 200      # Medium for beeswarm
    },

    # Stride (overlap) for each visualization
    'bin_stride': {
        'spectral': 50,      # 50% overlap
        'waterfall': 200,    # Disjoint bins preserve additivity
        'beeswarm': 200      # No overlap
    },

    # Aggregation method for each visualization
    'bin_aggregation': {
        'spectral': 'mean',   # Average importance
        'waterfall': 'sum',   # Sum contributions to preserve the prediction
        'beeswarm': 'mean'    # Average importance
    }
}

print("Running advanced SHAP analysis...")
advanced = nirs4all.explain(result, dataset_config, plots_visible=args.show, **shap_params_advanced)

print(f"\nAdvanced SHAP analysis complete for {advanced.n_samples} rows")
for name, path in advanced.visualizations.items():
    print(f"  {name}: {path}")

# =============================================================================
# Section 5: Understanding SHAP Visualizations
# =============================================================================
print("\n" + "-" * 60)
print("Section 5: Understanding SHAP Visualizations")
print("-" * 60)

print("""
Each visualization serves a different purpose:

  📊 SPECTRAL PLOT
     Shows SHAP values across the spectrum.
     - X-axis: Wavelength/feature index
     - Y-axis: SHAP value (importance)
     - Identifies key spectral regions

  📉 WATERFALL PLOT
     Explains a single prediction step-by-step.
     - Shows cumulative contribution
     - From base value to final prediction
     - Best for individual sample analysis

  🐝 BEESWARM PLOT
     Shows SHAP distribution for all samples.
     - Each dot is a sample
     - Color indicates feature value
     - Reveals feature importance patterns
""")

# =============================================================================
# Section 6: SHAP Configuration Reference
# =============================================================================
print("\n" + "-" * 60)
print("Section 6: SHAP Configuration Reference")
print("-" * 60)

print("""
SHAP Parameter Reference:

  n_samples: int
      Number of background samples (default: 100)

  sample_indices: list of int
      Row indices to explain (all rows if omitted)

  explainer_type: str
      'auto': 'linear' if every step is affine, else 'permutation'
      'linear': Exact, for a recipe whose steps are all affine
      'permutation', 'kernel': Sampled, for every model
      'exact': Every combination of at most 16 groups of columns

  engine: str
      'n4m' (default), or the Python packages 'shap' and 'lime'

  group_width: int
      Columns that are explained together (20 for a sampled method)

  visualizations: list
      List of plots to generate:
      - 'spectral': SHAP across wavelengths
      - 'waterfall': Single sample breakdown
      - 'beeswarm': Distribution summary

  bin_size: int or dict
      Number of features per bin
      Use dict for per-visualization settings

  bin_stride: int or dict
      Step between bins (overlap control)
      stride < bin_size creates overlap for overview plots
      Waterfall bins are disjoint

  bin_aggregation: str or dict
      'mean': Average SHAP in bin
      'sum': Total SHAP in bin (required for waterfall plots)
      'mean_abs': Average absolute SHAP
      'sum_abs': Total absolute SHAP
""")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
SHAP Analysis Workflow:

  1. TRAIN MODEL:
     result = nirs4all.run(pipeline_config, dataset_config, engine="dag-ml")

  2. BASIC SHAP ANALYSIS:
     explanation = nirs4all.explain(
         result, dataset_config, n_samples=100, sample_indices=list(range(8)),
         visualizations=["spectral", "waterfall"], plots_visible=False,
     )

  3. ADVANCED CONFIGURATION:
     advanced = nirs4all.explain(
         result, dataset_config, n_samples=200, sample_indices=list(range(12)),
         visualizations=["spectral", "waterfall", "beeswarm"],
         bin_size={"spectral": 10, "waterfall": 20},
         bin_stride={"spectral": 5, "waterfall": 20},
         bin_aggregation={"spectral": "mean", "waterfall": "sum"},
     )

Key Insights:
  - Spectral plot shows important wavelength regions
  - Waterfall explains individual predictions
  - Beeswarm reveals feature patterns
  - Binning makes high-dimensional data interpretable

Next: U02_shap_sklearn.py - SHAP with sklearn wrapper
""")

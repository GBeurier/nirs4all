"""
U04 - Visualization: Comprehensive Result Analysis
===================================================

A tour of all visualization options in nirs4all.

This tutorial covers:

* The charts of a run and their options
* Comparison of the best models, heatmaps, score distributions
* The partition that ranks and the partition that is shown
* The scope: refitted models or cross-validation
* Candlestick charts of PredictionAnalyzer

Prerequisites
-------------
Complete :ref:`U02_basic_regression` and :ref:`U03_basic_classification`.

Next Steps
----------
See :ref:`U05_flexible_inputs` for different data input formats.

Duration: ~3 minutes
Difficulty: ★★☆☆☆
"""

# Standard library imports
import argparse

import matplotlib.pyplot as plt
from n4m import roles
from n4m.roles import Gaussian, Haar

# Third-party imports
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all.visualization import PredictionAnalyzer, chart

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U04 Visualization Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Build Pipeline with Multiple Models
# =============================================================================
print("\n" + "=" * 60)
print("U04 - Comprehensive Visualization Tutorial")
print("=" * 60)

# Build pipeline with diverse models for interesting visualizations
pipeline = [
    # Target scaling
    {"y_processing": MinMaxScaler()},

    # Feature augmentation
    {"feature_augmentation": [
        roles.SNV,
        Gaussian,
        roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"),
        Haar,
    ]},

    # Feature scaling
    MinMaxScaler(),

    # Cross-validation
    ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),

    # Multiple models for comparison
    {"model": PLSRegression(n_components=5), "name": "PLS-5"},
    {"model": PLSRegression(n_components=10), "name": "PLS-10"},
    {"model": PLSRegression(n_components=15), "name": "PLS-15"},
    {"model": Ridge(alpha=1.0), "name": "Ridge"},
    {"model": ElasticNet(alpha=0.1), "name": "ElasticNet"},
]

print("\n📋 Training pipeline with 5 models on 2 datasets...")

# Train on multiple datasets for more visualization options
result = nirs4all.run(
    engine="dag-ml",
    pipeline=pipeline,
    dataset=['sample_data/regression.yaml', 'sample_data/regression_2'],
    name="VisualizationDemo",
    verbose=1,
    plots_visible=False  # We'll create our own plots
)

predictions = result.predictions
print(f"   Generated {result.num_predictions} predictions")

# =============================================================================
# Section 2: Charts of a Run
# =============================================================================
print("\n" + "-" * 60)
print("Section 2: Charts of a Run")
print("-" * 60)

print("""
chart(name, result, **options) makes one chart. Core computes its numbers:
  • top_models          - Predicted against observed values, and residuals, of the best models
  • observed_predicted  - The same without the residuals
  • score_heatmap       - One score for each pair of models, datasets, steps or folds
  • score_distribution  - How the scores are spread
  • confusion_matrix    - For classification tasks
""")

charts = {}

# =============================================================================
# Section 3: The Best Models
# =============================================================================
charts["top_models"] = chart("top_models", result, k=3)
charts["top_models_r2"] = chart("top_models", result, k=3, metric="r2")
charts["test_rows"] = chart("observed_predicted", result, k=3, partition="test")
print("   ✓ The three best models by RMSE, by R², and on the test rows only")

# =============================================================================
# Section 4: Heatmaps
# =============================================================================
charts["models_and_steps"] = chart("score_heatmap", result, x="model", y="steps")
charts["models_and_datasets"] = chart("score_heatmap", result, x="model", y="dataset", metric="r2")
charts["models_and_folds"] = chart("score_heatmap", result, x="model", y="fold", scope="cv", aggregate="best")
print("   ✓ Heatmaps: models with preprocessing steps, datasets and folds")

# =============================================================================
# Section 5: Score Distributions
# =============================================================================
for metric in ("rmse", "r2", "mae"):
    charts[f"distribution_{metric}"] = chart("score_distribution", result, metric=metric, scope="cv")
print("   ✓ Distributions of RMSE, R² and MAE")

# =============================================================================
# Section 6: Which Rows Are Ranked and Shown
# =============================================================================
print("\n" + "-" * 60)
print("Section 6: Which Rows Are Ranked and Shown")
print("-" * 60)

print("""
  rank_partition  → Which partition decides the "best" models ("val" by default)
  partition       → Which partition is shown

  scope="refit"   → The models trained again on all training rows
  scope="cv"      → The models of the folds
  scope="average" → The averages over the folds
  scope="all"     → All of them
""")

charts["folds_only"] = chart("top_models", result, k=3, scope="cv", partition="val")
charts["refit_only"] = chart("score_heatmap", result, x="model", y="steps", scope="refit", partition="test")
print("   ✓ The models of the folds on validation, the refitted models on test")

# =============================================================================
# Section 7: Save or Show
# =============================================================================
for name, drawn in charts.items():
    if args.plots:
        drawn.save(f"workspace/figures/U04_{name}.svg")  # Core draws SVG and PNG
    if args.show:
        drawn.figure()  # The same numbers in a matplotlib window
print(f"   ✓ {len(charts)} charts")

# =============================================================================
# Section 8: Candlestick Charts
# =============================================================================
print("\n" + "-" * 60)
print("Section 8: Candlestick Charts")
print("-" * 60)

analyzer = PredictionAnalyzer(predictions, save=args.plots or args.show)
for variable, metric in (("model_name", "rmse"), ("dataset_name", "r2"), ("fold_id", "rmse")):
    analyzer.plot_candlestick(variable=variable, display_metric=metric)
    print(f"   ✓ Candlestick: {metric} for each {variable}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
  drawn = chart("top_models", result, k=3)
  drawn.save("top_models.svg")   # Or .png: the picture of Core
  drawn.figure()                 # A matplotlib figure of the same numbers
  drawn.description              # The numbers, axes, units and colours

Options:
  metric          - 'rmse', 'r2', 'mae', 'mse', ... (the metric of the run by default)
  rank_partition  - 'val' (default), 'test', 'train'
  partition       - The partition to show
  scope           - 'refit', 'cv', 'average', 'all'
  dataset, model  - Show one dataset or one model
  x, y, aggregate - The axes of a heatmap, and 'mean', 'median', 'best' or 'worst'

Next: U05_flexible_inputs.py - Different data input formats
""")

if args.show:
    plt.show()

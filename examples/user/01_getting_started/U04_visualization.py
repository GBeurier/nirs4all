"""
U04 - Visualization: Comprehensive Result Analysis
===================================================

A tour of all visualization options in nirs4all.

This tutorial covers:

* The charts of a run and their options
* Comparison of the best models, heatmaps, score distributions
* The score that ranks and the rows that are shown
* The scores of the models and the scores of their folds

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
    pipeline=pipeline,
    dataset=['sample_data/regression.yaml', 'sample_data/regression_2'],
    name="VisualizationDemo",
    verbose=1,
    plots_visible=False  # We'll create our own plots
)

print(f"   Compared models: {len(result.models)}")

# =============================================================================
# Section 2: Charts of a Run
# =============================================================================
print("\n" + "-" * 60)
print("Section 2: Charts of a Run")
print("-" * 60)

print("""
result.models.chart(name, **options) draws the models. Core computes the numbers:
  • top_models          - Predicted against measured values, and residuals, of the best models
  • measured_predicted  - The same without the residuals
  • score_heatmap       - One score for each pair of models, steps or folds
  • score_distribution  - How the scores are spread
  • confusion_matrix    - For classification tasks

result.best.chart(name) draws one model.
""")

charts = {}

# =============================================================================
# Section 3: The Best Models
# =============================================================================
# The run has two datasets, and a score in the unit of one target says nothing about the other one: take one dataset.
models = result.models.filter(dataset=result.datasets["dataset"][0])
charts["top_models"] = models.chart("top_models", n=3)
charts["top_models_r2"] = models.sort("cv.r2").chart("top_models", n=3)
charts["test_rows"] = models.chart("measured_predicted", n=3, partition="test")
print("   ✓ The three best models by RMSE, by R², and on the test rows only")

# =============================================================================
# Section 4: Heatmaps
# =============================================================================
charts["models_and_steps"] = models.chart("score_heatmap", x="name", y="preprocessings")
charts["models_and_folds"] = models.chart("score_heatmap", x="fold", y="name")
charts["models_and_datasets"] = result.models.chart("score_heatmap", score="cv.r2", x="dataset", y="name")
print("   ✓ Heatmaps: models with preprocessing steps, folds and datasets")

# =============================================================================
# Section 5: Score Distributions
# =============================================================================
for metric in ("rmse", "r2", "mae"):
    charts[f"distribution_{metric}"] = models.chart("score_distribution", score=f"cv.{metric}", folds=True)
print("   ✓ Distributions of RMSE, R² and MAE")

# =============================================================================
# Section 6: Which Score Ranks and Which Rows Are Shown
# =============================================================================
print("\n" + "-" * 60)
print("Section 6: Which Score Ranks and Which Rows Are Shown")
print("-" * 60)

print("""
  models.sort("cv.r2")  → The score that ranks the models. Rank by a cv score, never by a test score
  partition             → The rows that are shown: "cv", "validation", "test" or "train"

  "cv"                  → Each training row, predicted by the model of the fold that did not see it
  "test"                → The test rows, predicted by the final model
""")

charts["folds_only"] = models.chart("top_models", n=3, partition="cv")
charts["test_scores"] = models.chart("score_heatmap", x="name", y="preprocessings", score="test.rmse")
print("   ✓ The predictions of the folds, and the test scores of the final models")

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
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
  drawn = result.models.chart("top_models", n=3)
  drawn.save("top_models.svg")   # Or .png: the picture of Core
  drawn.figure()                 # A matplotlib figure of the same numbers
  drawn.description              # The numbers, axes, units and colours

Options:
  n               - The number of models
  score           - 'cv.rmse', 'cv.r2', 'test.mae', ... (the score that chose by default)
  partition       - The rows to show: 'cv', 'validation', 'test', 'train'
  folds           - True: each fold is one score
  x, y, cell      - The axes of a heatmap, and 'mean', 'median', 'best' or 'worst'

Choose the models first:
  result.models.filter(dataset="wheat").top(3).chart("top_models")

Next: U05_flexible_inputs.py - Different data input formats
""")

if args.show:
    plt.show()

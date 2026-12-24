"""
U03 - Multi-Source: Combining NIR with Other Data Sources
==========================================================

Work with datasets that have multiple feature sources (e.g., NIR + markers).

This tutorial covers:

* Loading multi-source datasets
* Feature augmentation with generator syntax
* Basic multi-source handling
* Combining features from different sources

Prerequisites
-------------
Complete :ref:`U02_multi_datasets` first.

Next Steps
----------
See :ref:`U04_wavelength_handling` for wavelength interpolation and units.

Duration: ~3 minutes
Difficulty: ★★★☆☆
"""

# Standard library imports
import argparse

import matplotlib.pyplot as plt

# Third-party imports
import numpy as np
from n4m import roles
from n4m.roles import Gaussian, Haar
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.data.predictions import Predictions
from nirs4all.visualization.predictions import PredictionAnalyzer
from nirs4all.workspace import get_active_workspace

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U03 Multi-Source Example')
parser.add_argument('--plots', action='store_true', help='Save plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Understanding Multi-Source Data
# =============================================================================
print("\n" + "=" * 60)
print("U03 - Multi-Source Data Handling")
print("=" * 60)

print("""
Multi-source datasets contain features from different instruments or types:

  Example: NIR spectrometer + wet chemistry markers
  - Source 1: NIR spectra (e.g., 1000 wavelengths)
  - Source 2: Lab markers (e.g., 10 chemical values)

nirs4all can handle multiple feature files per sample.
""")

# =============================================================================
# Section 2: Load Multi-Source Dataset
# =============================================================================
print("\n" + "-" * 60)
print("Loading Multi-Source Dataset")
print("-" * 60)

# Multi-source data has multiple X files per partition
dataset_config = DatasetConfigs('sample_data/multi.yaml')
workspace_path = get_active_workspace()

print("   Loading: sample_data/multi.yaml, which names the folder sample_data/multi/")
print("   This contains multiple X sources per sample")

# =============================================================================
# Section 3: Build Pipeline with Feature Augmentation
# =============================================================================
print("\n" + "-" * 60)
print("Building Pipeline")
print("-" * 60)

# Build pipeline for multi-source data
pipeline = [
    # Feature scaling
    MinMaxScaler(),

    # Target scaling
    {"y_processing": MinMaxScaler()},

    # Feature augmentation with preprocessing combinations
    # Uses generator syntax to create multiple variants
    {
        "feature_augmentation": {
            "_or_": [roles.SNV(), roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"), Gaussian(), Haar()],
            "pick": [2, 3],       # Pick 2 or 3 preprocessing methods
            "then_pick": [1, 3],  # After combination, pick 1-3 final variants
            "count": 2            # Generate 2 combinations
        }
    },

    # Cross-validation
    ShuffleSplit(n_splits=3, random_state=42),

    # Visualization
    "fold_chart",

    # Additional scaling before model
    MinMaxScaler(feature_range=(0.1, 0.8)),

    # Model
    {"model": PLSRegression(n_components=10), "name": "PLS-10"},
]

print("Pipeline includes:")
print("   • MinMaxScaler for features and targets")
print("   • Feature augmentation with preprocessing variants")
print("   • 3-fold cross-validation")
print("   • PLS-10 model")

# =============================================================================
# Section 4: Train the Pipeline
# =============================================================================
print("\n" + "-" * 60)
print("Training Pipeline")
print("-" * 60)

result = nirs4all.run(
    engine="dag-ml",
    pipeline=pipeline,
    dataset='sample_data/multi.yaml',
    name="MultiSource",
    verbose=1,
    save_artifacts=True,
    save_charts=args.plots or args.show,
    plots_visible=args.show,
    workspace_path=workspace_path,
)

predictions = result.predictions

print("\n📊 Training complete!")
print(f"   Generated {predictions.num_predictions} predictions")

# =============================================================================
# Section 5: Display Results
# =============================================================================
print("\n" + "-" * 60)
print("Top Models")
print("-" * 60)

top_models = predictions.top(n=5, rank_metric='rmse')
assert isinstance(top_models, list)
print("Top 5 models by RMSE:")
for idx, pred in enumerate(top_models, 1):
    rmse = pred.get('test_rmse', pred.get('rmse', 0))
    preproc = pred.get('preprocessings', 'N/A')
    print(f"{idx}. {Predictions.pred_short_string(pred, metrics=['rmse'])} - {preproc}")

# =============================================================================
# Section 6: Visualize Results
# =============================================================================
print("\n" + "-" * 60)
print("Creating Visualizations")
print("-" * 60)

analyzer = PredictionAnalyzer(predictions, save=args.plots or args.show)

# Top-k comparison
fig1 = analyzer.plot_top_k(k=3, rank_metric='rmse')
print("   ✓ Top-k comparison plot")

# Heatmap
fig2 = analyzer.plot_heatmap(
    x_var="model_name",
    y_var="preprocessings",
    rank_metric="rmse",
    rank_partition="val",
    display_metric="rmse",
    display_partition="test",
    aggregation='best'
)
print("   ✓ Heatmap: models vs preprocessing")

# =============================================================================
# Section 7: Model Reuse Demonstration
# =============================================================================
print("\n" + "-" * 60)
print("Model Reuse Demo")
print("-" * 60)

# Replay the validation-selected model on the same held-out sources.
from pathlib import Path
from tempfile import TemporaryDirectory

reference_predictions = np.asarray(result.best["y_pred"]).ravel()
test_dataset = dataset_config.get_dataset_at(0)
test_features = test_dataset.x({"partition": "test"}, layout="2d")
with TemporaryDirectory() as output:
    archive = result.export(Path(output) / "multi-source.n4a")
    reuse_predictions = nirs4all.predict(archive, test_features, verbose=0).y_pred

reuse_array = np.asarray(reuse_predictions).ravel()
print(f"Reference predictions (first 5): {reference_predictions[:5]}")
print(f"Reuse predictions (first 5): {reuse_array[:5]}")
np.testing.assert_allclose(reuse_array, reference_predictions, rtol=1e-5, atol=1e-5)

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
Multi-Source Data Handling:

  1. Multi-source datasets have multiple X files:
     sample_data/multi/Xcal_1.gz, Xcal_2.gz, ...
     sample_data/multi.yaml names the folder and says that the files have no header line

  2. nirs4all automatically loads and concatenates sources

  3. Feature augmentation works across all sources:
     {"feature_augmentation": {...}}

  4. Models see the combined feature space

Advanced options (covered in developer examples):
  • {"branch": {"by_source": True, ...}}: Apply different preprocessing per source
  • {"merge": {"sources": "concat"}}: Join the sources for one model
  • Source-specific scaling and selection

Use cases:
  • NIR + wet chemistry data
  • Multiple spectrometers
  • Sensor fusion applications

Next: U04_wavelength_handling.py - Wavelength interpolation and units
""")

if args.show:
    plt.show()

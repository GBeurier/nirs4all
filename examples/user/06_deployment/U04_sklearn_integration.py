"""
U04 - sklearn Integration: NIRSPipeline Wrapper
================================================

Use trained nirs4all models with sklearn tools and workflows.

This tutorial covers:

* Create NIRSPipeline from training results
* sklearn-compatible predict() and score() methods
* Load from exported bundles for deployment
* Use the model in a scikit-learn tool

Prerequisites
-------------
Complete :ref:`U03_workspace_management` first.

Next Steps
----------
See :ref:`07_explainability/U01_shap_basics` for model explainability.

Duration: ~5 minutes
Difficulty: ★★☆☆☆
"""

# Standard library imports
import argparse
from pathlib import Path

# Third-party imports
import numpy as np
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.sklearn import NIRSPipeline

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U04 sklearn Integration Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Why sklearn Integration?
# =============================================================================
print("\n" + "=" * 60)
print("U04 - sklearn Integration: NIRSPipeline Wrapper")
print("=" * 60)

print("""
NIRSPipeline provides sklearn compatibility:

  📊 SKLEARN-STYLE API
     - predict(X) - Make predictions
     - score(X, y) - Calculate R² score

  🔧 INTEGRATION BENEFITS
     - Use with sklearn cross-validation
     - Use with SHAP explainers
     - Use with hyperparameter search
     - Standard ML workflow compatibility

  📦 TWO LOADING METHODS
     - from_result(): From training output
     - from_bundle(): From exported .n4a file
""")

# =============================================================================
# Section 2: Training and Wrapping
# =============================================================================
print("\n" + "-" * 60)
print("Section 2: Training and Wrapping")
print("-" * 60)

print("""
Train with nirs4all.run(), wrap with NIRSPipeline.from_result().
""")

# Define pipeline

# Train
result = nirs4all.run(
    pipeline=[
        roles.SNV(),
        MinMaxScaler(),
        ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
        {"model": PLSRegression(n_components=10)}
    ],
    dataset="sample_data/regression.yaml",
    name="sklearn_wrapper",
    verbose=1,
    save_artifacts=True,
    plots_visible=False
)

print("\nTraining complete!")
print(f"  Test RMSE: {result.best.score('test.rmse'):.4f}")
r2_val = result.best.score("test.r2")
print(f"  Best R²: {r2_val:.4f}" if not np.isnan(r2_val) else "  Best R²: (see test metrics)")

# Wrap for sklearn compatibility
pipe = NIRSPipeline.from_result(result)

print("\nNIRSPipeline created:")
print(f"  Model name: {pipe.model_name}")

# =============================================================================
# Section 3: sklearn-Style Prediction
# =============================================================================
print("\n" + "-" * 60)
print("Section 3: sklearn-Style Prediction")
print("-" * 60)

print("""
Use standard predict() and score() methods.
""")

# Get test data
dataset = DatasetConfigs("sample_data/regression.yaml")
X_all: np.ndarray = np.empty(0)
y_all: np.ndarray = np.empty(0)
for config, name in dataset.configs:
    ds = dataset.get_dataset(config, name)
    X_raw_data = ds.x({})
    assert isinstance(X_raw_data, np.ndarray)
    X_all = X_raw_data
    y_all = ds.y({})
    break
X_test = X_all[:20]  # First 20 samples
y_test = y_all[:20]

# Predict like sklearn
y_pred = pipe.predict(X_test)
print(f"Predictions shape: {y_pred.shape}")
print(f"First 5 predictions: {y_pred[:5].flatten()}")

# Score like sklearn
r2 = pipe.score(X_test, y_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"\nR² score: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")

# =============================================================================
# Section 4: Export and Load from Bundle
# =============================================================================
print("\n" + "-" * 60)
print("Section 4: Export and Load from Bundle")
print("-" * 60)

print("""
Export to bundle, load in production with from_bundle().
""")

# Export to bundle
bundle_path = result.export("sklearn_wrapper.n4a")
print(f"Exported bundle: {bundle_path}")

# Load from bundle (simulates production deployment)
pipe_loaded = NIRSPipeline.from_bundle(bundle_path)

print("\nLoaded NIRSPipeline:")
print(f"  Model name: {pipe_loaded.model_name}")

# Verify predictions match
y_pred_loaded = pipe_loaded.predict(X_test)
predictions_match = np.allclose(y_pred, y_pred_loaded)
print(f"\nPredictions match original: {'YES ✓' if predictions_match else 'NO ✗'}")

# =============================================================================
# Section 5: Use a scikit-learn Tool
# =============================================================================
print("\n" + "-" * 60)
print("Section 5: Use a scikit-learn Tool")
print("-" * 60)

print("""
A tool that only predicts and scores takes the wrapped model. Here, the bands of one region come from
other samples. The model reads neighbouring bands together, so spectra with such jumps give predictions far
outside the range of the measured values, and a very negative R².
""")

regions = [slice(start, start + 200) for start in range(0, X_test.shape[1], 200)]
rng = np.random.default_rng(0)
for region in regions[:4]:
    mixed = X_test.copy()
    mixed[:, region] = mixed[rng.permutation(len(mixed))][:, region]
    print(f"  Columns {region.start} to {region.stop} mixed between rows: R² {pipe.score(mixed, y_test):.4f}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
sklearn Integration Workflow:

  1. TRAIN WITH NIRS4ALL:
     result = nirs4all.run(
         pipeline=[...],
         dataset="sample_data/regression.yaml"
     )

  2. WRAP FOR SKLEARN:
     pipe = NIRSPipeline.from_result(result)

  3. SKLEARN-STYLE USAGE:
     y_pred = pipe.predict(X_test)  # Predictions
     r2 = pipe.score(X_test, y_test)  # R² score

  4. EXPORT AND LOAD:
     # Export
     bundle_path = result.export("model.n4a")

     # Load in production
     pipe = NIRSPipeline.from_bundle(bundle_path)
     y_pred = pipe.predict(X_new)

Key NIRSPipeline Methods:
  - predict(X) → numpy array
  - score(X, y) → float (R²)
  - from_result(result) → NIRSPipeline
  - from_bundle(path) → NIRSPipeline

Benefits:
  - Use with the metrics and inspection tools of scikit-learn
  - Use with the explainers of shap that take a predict function

Next: See 07_explainability/U01_shap_basics.py - Model explainability with SHAP
""")

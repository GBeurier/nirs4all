"""
U01 - Save, Load, and Predict: Model Persistence
=================================================

Save trained models and use them for prediction on new data.

This tutorial covers:

* Saving fitted DAG models to a workspace
* Prediction with prediction entries
* Prediction with workspace chain IDs
* Verifying prediction consistency

Prerequisites
-------------
Complete the model training examples first.

Next Steps
----------
See :ref:`U02_export_bundle` for portable model export.

Duration: ~4 minutes
Difficulty: ★★☆☆☆
"""

# Standard library imports
import argparse
from pathlib import Path

# Third-party imports
import numpy as np
from n4m.roles import FirstDerivative
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.transforms import StandardNormalVariate

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U01 Save Load Predict Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Why Model Persistence?
# =============================================================================
print("\n" + "=" * 60)
print("U01 - Save, Load, and Predict")
print("=" * 60)

print("""
Model persistence allows you to:

  📊 SAVE TRAINED MODELS
     - Capture refit models with save_artifacts=True and workspace_path
     - The workspace stores the fitted preprocessing and estimator

  📈 LOAD AND PREDICT
     - Predict on new data with trained models
     - Use final prediction entries or workspace chain IDs
     - Full preprocessing pipeline applied

  📉 USE CASES
     ✓ Deploy models to production
     ✓ Batch prediction on new samples
     ✓ Share models with colleagues
     ✓ Compare predictions over time
""")

# =============================================================================
# Section 2: Training with Model Saving
# =============================================================================
print("\n" + "-" * 60)
print("Section 2: Training with Model Saving")
print("-" * 60)

print("""
Set save_artifacts=True to save trained models.
""")

# Define pipeline
pipeline_steps = [
    MinMaxScaler(),
    StandardNormalVariate(),
    FirstDerivative(),

    ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),

]

dataset_config = DatasetConfigs("sample_data/regression")
workspace_path = Path("workspace")

# Give each candidate its own DAG run so each has a captured refit predictor.
runs = [
    nirs4all.run(
        [*pipeline_steps, {"model": PLSRegression(n_components=n), "name": f"PLS-{n}"}],
        dataset_config,
        name=f"U21_SaveLoad_PLS_{n}",
        engine="dag-ml",
        workspace_path=workspace_path,
        save_artifacts=True,
        save_charts=args.plots or args.show,
        plots_visible=args.show,
        verbose=1,
    )
    for n in (5, 10)
]

# Rank candidates using CV validation. The final row references the saved model.
ranked_runs = sorted(runs, key=lambda run: run.cv_best_score)
best_prediction = ranked_runs[0].best_final
chain_id = best_prediction["chain_id"]

print(f"\nBest model: {best_prediction['model_name']}")
print(f"Workspace chain ID: {chain_id}")
print(f"Held-out test RMSE: {ranked_runs[0].best_rmse:.4f}")

# Store reference predictions for verification
reference_predictions = np.asarray(best_prediction["y_pred"]).ravel()
print(f"Scored holdout predictions (first 5): {reference_predictions[:5]}")

# =============================================================================
# Section 3: Prediction with Prediction Entry
# =============================================================================
print("\n" + "-" * 60)
print("Section 3: Prediction with Prediction Entry")
print("-" * 60)

print("""
Method 1: Use the prediction entry directly.
The final entry identifies the stored refit model and its workspace.
""")

# Reuse the held-out spectra so replay sees the same samples as the recorded prediction.
training_dataset = dataset_config.get_datasets()[0]
X_holdout = training_dataset.x({"partition": "test"}, layout="2d")

prediction = nirs4all.predict(model=best_prediction, data=X_holdout)
print(f"New predictions shape: {prediction.shape}")
print(f"New predictions (first 5): {prediction.flatten()[:5]}")
assert prediction.flatten().shape == reference_predictions.shape
max_difference = np.max(np.abs(prediction.flatten() - reference_predictions))
print(f"Largest difference from the scored holdout: {max_difference:.6g}")

# =============================================================================
# Section 4: Prediction with Workspace Chain ID
# =============================================================================
print("\n" + "-" * 60)
print("Section 4: Prediction with Workspace Chain ID")
print("-" * 60)

print("""
Method 2: Use the workspace path and chain ID.
The system looks up the model from the artifact storage.
""")

replay = nirs4all.predict(chain_id=chain_id, workspace_path=workspace_path, data=X_holdout)
print(f"Predictions (first 5): {replay.flatten()[:5]}")
np.testing.assert_allclose(replay.y_pred, prediction.y_pred)
print("Identical to prediction entry replay: YES")

# =============================================================================
# Section 5: Prediction on New Data
# =============================================================================
print("\n" + "-" * 60)
print("Section 5: Prediction on New Data")
print("-" * 60)

print("""
Predict on completely new data (not in training set).
The full preprocessing pipeline is applied automatically.
""")

# Create synthetic "new" data
# Match the feature count in the original dataset.
n_features = X_holdout.shape[1]
X_new = np.random.default_rng(123).standard_normal((10, n_features))

synthetic_predictions = nirs4all.predict(chain_id=chain_id, workspace_path=workspace_path, data=X_new)

print(f"New data shape: {X_new.shape}")
print(f"Predictions shape: {synthetic_predictions.shape}")
print(f"Predictions: {synthetic_predictions.flatten()}")

# =============================================================================
# Section 6: Accessing Full Prediction Metadata
# =============================================================================
print("\n" + "-" * 60)
print("Section 6: Accessing Full Prediction Metadata")
print("-" * 60)

print("""
Inspect PredictResult.metadata for the captured refit artifact used in replay.
""")

print(f"   Model: {replay.model_name}")
print(f"   Artifact scope: {replay.metadata['artifact_scope']}")
print(f"   Integrity verified: {replay.metadata['artifact_integrity_verified']}")
print(f"   CV models available: {replay.metadata['cv_artifacts_available']}")

# =============================================================================
# Section 7: Multiple Model Predictions
# =============================================================================
print("\n" + "-" * 60)
print("Section 7: Multiple Model Predictions")
print("-" * 60)

print("""
Compare predictions from different models.
""")

print("Comparing the saved refit models on new data:")
for i, run in enumerate(ranked_runs, 1):
    candidate = nirs4all.predict(model=run.best_final, data=X_new)
    print(f"   {i}. {candidate.model_name}: {candidate.flatten()[:3]}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
Model Persistence Workflow:

  1. TRAIN WITH SAVING:
     result = nirs4all.run(pipeline, dataset, engine="dag-ml",
                           workspace_path="workspace", save_artifacts=True)

  2. GET THE CAPTURED REFIT:
     final = result.best_final

  3. PREDICT FROM THE FINAL ENTRY:
     prediction = nirs4all.predict(model=final, data=X_new)

  4. PREDICT FROM THE WORKSPACE CHAIN:
     prediction = nirs4all.predict(chain_id=final["chain_id"],
                                   workspace_path="workspace", data=X_new)

  5. CHECK REPLAY PROVENANCE:
     print(prediction.metadata)

Trusted Python-host artifacts contain the fitted preprocessing and model.

Next: U02_export_bundle.py - Export portable model bundles
""")

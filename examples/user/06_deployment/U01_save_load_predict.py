"""
U01 - Save, Load, and Predict: Model Persistence
=================================================

Save trained models and use them for prediction on new data.

This tutorial covers:

* Saving fitted DAG models to a workspace
* Prediction with a row of a result, and with a model file
* The model of a run stored in a workspace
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
from n4m import roles
from n4m.roles import FirstDerivative
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all import open_workspace
from nirs4all.data import DatasetConfigs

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
     - Use a result, one of its rows, or a model file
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
    roles.SNV(),
    FirstDerivative(),
    MinMaxScaler(),

    ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),

]

dataset_config = DatasetConfigs("sample_data/regression.yaml")
workspace_path = Path("workspace")

result = nirs4all.run(
    [*pipeline_steps, {"_or_": [{"model": PLSRegression(n_components=n), "name": f"PLS-{n}"} for n in (5, 10)]}],
    dataset_config,
    name="U21_SaveLoad",
    refit={"top_k": 2},  # Keep the final model of both candidates
    workspace_path=workspace_path,
    save_artifacts=True,
    save_charts=args.plots or args.show,
    plots_visible=args.show,
    verbose=1,
)
best = result.best

print(f"\nBest model: {best.name}")
print(f"Held-out test RMSE: {best.score('test.rmse'):.4f}")

# The predictions of the final model on the test rows, to compare with
reference_predictions = best.predictions("test").predicted
print(f"Test predictions (first 5): {reference_predictions[:5]}")

# =============================================================================
# Section 3: Prediction with a Model of the Result
# =============================================================================
print("\n" + "-" * 60)
print("Section 3: Prediction with a Model of the Result")
print("-" * 60)

print("""
Method 1: Use the best model of the open result.
""")

training_dataset = dataset_config.get_datasets()[0]
X_holdout = training_dataset.x({"partition": "test"}, layout="2d")

prediction = best.predict(X_holdout)
print(f"Number of new predictions: {len(prediction)}")
print(f"New predictions (first 5): {prediction.predicted[:5]}")
np.testing.assert_allclose(prediction.predicted, reference_predictions, rtol=1e-5)

# =============================================================================
# Section 4: Prediction with a Model File
# =============================================================================
print("\n" + "-" * 60)
print("Section 4: Prediction with a Model File")
print("-" * 60)

print("""
Method 2: Export the model, and predict from the file. The file is enough
in another session and on another computer. It holds the model and its scores,
and no laboratory data.
""")

model_file = result.export("U01_model.n4a")
replay = nirs4all.predict(model_file, X_holdout)
print(f"Predictions (first 5): {replay.predicted[:5]}")
np.testing.assert_allclose(replay.predicted, prediction.predicted)

# =============================================================================
# Section 5: Prediction with a Stored Run
# =============================================================================
print("\n" + "-" * 60)
print("Section 5: Prediction with a Stored Run")
print("-" * 60)

print("""
Method 3: Find a run of an earlier session in the workspace, and export its model.
""")

with open_workspace(workspace_path) as workspace:
    stored = workspace.results(dataset=best.dataset, status="finished")
    print(stored.runs)
    last = stored.runs.sort_values("completed")["run"].iloc[-1]
    with workspace.results(run=last) as earlier:
        stored_file = earlier.export("U01_stored.n4a")
print(f"Run {last}: {stored_file}")

# =============================================================================
# Section 6: Prediction on New Data
# =============================================================================
print("\n" + "-" * 60)
print("Section 6: Prediction on New Data")
print("-" * 60)

print("""
Predict new spectra. The fitted preprocessing applies automatically.
""")

X_new = np.random.default_rng(123).standard_normal((10, X_holdout.shape[1]))
for model in result.models.filter(refitted=True):
    print(f"   {model.name}: {model.predict(X_new).predicted[:3]}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
Model Persistence Workflow:

  1. TRAIN WITH SAVING:
     result = nirs4all.run(pipeline, dataset,
                           workspace_path="workspace", save_artifacts=True)

  2. PREDICT WITH THE RESULT, OR WITH ONE OF ITS MODELS:
     prediction = result.predict(X_new)
     prediction = result.models[0].predict(X_new)

  3. EXPORT THE MODEL AND PREDICT FROM THE FILE:
     result.export("model.n4a")
     prediction = nirs4all.predict("model.n4a", X_new)

  4. EXPORT THE MODEL OF AN EARLIER RUN:
     with nirs4all.open_workspace("workspace") as workspace:
         workspace.results(run=run_id).export("model.n4a")

Next: U02_export_bundle.py - Export portable model bundles
""")

"""
U02 - Export Bundle: Model Deployment
===============================================

Export trained models to .n4a files for deployment, sharing, and archival.

This tutorial covers:

* Export a model to a .n4a file
* Load the file and predict
* Read what the file contains

Prerequisites
-------------
Complete :ref:`U01_save_load_predict` first.

Next Steps
----------
See :ref:`U03_workspace_management` for session handling.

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
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all.data import DatasetConfigs

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U02 Export Bundle Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Why Export Bundles?
# =============================================================================
print("\n" + "=" * 60)
print("U02 - Export Bundle: Model Deployment")
print("=" * 60)

print("""
Export bundles solve key deployment challenges:

  📦 .n4a FILE
     - One file with the preprocessing and the model
     - A model of nirs4all-methods needs no Python: the R and web versions of nirs4all read it
     - A scikit-learn or torch model is stored with pickle: open only files that you trust

  ✨ USE CASES
     ✓ Production deployment (containers, lambda)
     ✓ Share models with colleagues
     ✓ Long-term archival
""")

# =============================================================================
# Section 2: Train a Pipeline for Export
# =============================================================================
print("\n" + "-" * 60)
print("Section 2: Train a Pipeline for Export")
print("-" * 60)

# Build pipeline with preprocessing and model
pipeline = [
    {"y_processing": MinMaxScaler()},
    {"feature_augmentation": [roles.SNV(), roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")]},
    MinMaxScaler(),

    RepeatedKFold(n_splits=2, n_repeats=1, random_state=42),

    {"model": PLSRegression(n_components=10), "name": "PLS-10"},
]

dataset_config = DatasetConfigs("sample_data/regression.yaml")
workspace_path = Path("workspace")

print("Training pipeline...")
result = nirs4all.run(
    pipeline, dataset_config, name="U22_Export",
    workspace_path=workspace_path, save_artifacts=True, save_charts=False, verbose=0,
)

print(f"\nModel: {result.best.name}")
print(f"CV validation RMSE: {result.best.score('cv.rmse'):.4f}")
print(f"Held-out test RMSE (assessment only): {result.best.score('test.rmse'):.4f}")

# =============================================================================
# Section 3: Export to .n4a Bundle
# =============================================================================
print("\n" + "-" * 60)
print("Section 3: Export to .n4a Bundle")
print("-" * 60)

print("""
result.export(path) writes the final model of the run:
  - the recipe, its scores and the fitted state of each step
  - the Python objects, when a step comes from a Python library
  - no spectra, no measured values and no sample names: you can give the file to a colleague

result.export(path, contents="results") adds the predictions and the measured values,
and contents="all" everything that the run kept.
""")

# Create exports directory
exports_dir = Path("exports")
exports_dir.mkdir(exist_ok=True)

# Export to .n4a bundle
bundle_path = result.export(exports_dir / "wheat_model.n4a")

print(f"Bundle exported: {bundle_path}")
print(f"  Size: {bundle_path.stat().st_size / 1024:.1f} KB")

# =============================================================================
# Section 4: Predict from Bundle
# =============================================================================
print("\n" + "-" * 60)
print("Section 4: Predict from Bundle")
print("-" * 60)

print("""
Load a bundle and make predictions without the original workspace.
""")

prediction_dataset = DatasetConfigs({"test_x": "sample_data/regression/Xval.csv.gz", "global_params": {"has_header": False}})

bundle_prediction = nirs4all.predict(model=bundle_path, data=prediction_dataset)
print(f"Predictions generated: {len(bundle_prediction)} samples")
print(f"  First 5: {bundle_prediction.predicted[:5]}")

original_prediction = result.predict(prediction_dataset)
np.testing.assert_allclose(bundle_prediction.predicted, original_prediction.predicted, rtol=1e-5)
print("The file and the open result give the same predictions")

# =============================================================================
# Section 5: Inspect Bundle Contents
# =============================================================================
print("\n" + "-" * 60)
print("Section 5: Inspect Bundle Contents")
print("-" * 60)

print("""
Inspect bundle contents and metadata programmatically.
""")

inspection = nirs4all.inspect_n4a(bundle_path)
manifest = inspection["manifest"]
print(f"Format: {manifest['schema']}, {inspection['receipt']['byte_length'] / 1024:.1f} KB")
for member in manifest["members"]:
    print(f"  {member['path'][-60:]}: {member['byte_length'] / 1024:.1f} KB")
print(f"Operations: {', '.join(sorted({entry['operation'] for entry in manifest['entrypoints']}))}")

# =============================================================================
# Section 6: Batch Export Multiple Models
# =============================================================================
print("\n" + "-" * 60)
print("Section 6: Batch Export Multiple Models")
print("-" * 60)

print("""
Export multiple models to create a "model zoo" for comparison.
""")

# Each run keeps one final model.
pipeline_steps = [
    roles.SNV(),
    MinMaxScaler(),
    RepeatedKFold(n_splits=2, n_repeats=1, random_state=42),
]
candidates = [
    nirs4all.run(
        [*pipeline_steps, {"model": PLSRegression(n_components=n), "name": f"PLS-{n}"}],
        dataset_config,
        name=f"U22_BatchExport_PLS_{n}",
        save_artifacts=True,
        save_charts=False,
        verbose=0,
    )
    for n in (5, 10, 15)
]

model_zoo = exports_dir / "model_zoo"
model_zoo.mkdir(exist_ok=True)

print("\nExporting three models ranked by CV validation:")
ranked_models = sorted(candidates, key=lambda candidate: candidate.best.score("cv.rmse"))
for rank, candidate in enumerate(ranked_models, 1):
    model_name = candidate.best.name
    bundle = candidate.export(model_zoo / f"rank_{rank}_{model_name.lower()}.n4a")
    print(f"  {rank}. {model_name} -> {bundle.name}")
    print(f"     CV validation RMSE: {candidate.best.score('cv.rmse'):.4f}")
    print(f"     Held-out test RMSE (assessment only): {candidate.best.score('test.rmse'):.4f}")

print(f"\nExported {len(ranked_models)} models to {model_zoo}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
Export Bundle Workflow:

  1. Train:
     result = nirs4all.run(pipeline, dataset_config)

  2. Export the final model:
     bundle = result.export("model.n4a")

  3. Predict from the file:
     prediction = nirs4all.predict(model=bundle, data=X_new)

  4. Read what the file contains:
     inspection = nirs4all.inspect_n4a(bundle)

Next: U03_workspace_management.py - Session and workspace handling
""")

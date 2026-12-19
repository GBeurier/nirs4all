"""
U02 - Export Bundle: Model Deployment
===============================================

Export trained models to bundles for deployment, sharing, and archival.
Python-host .n4a payloads require a trusted producer and remain nonportable.

This tutorial covers:

* Export to .n4a bundle format
* Load and predict from bundles
* Bundle inspection and metadata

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
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate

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

  📦 .n4a BUNDLE FORMAT (Core V1 host container)
     - Self-contained prediction package
     - Includes preprocessing + model artifacts
     - Captures the supported fitted DAG pipeline for trusted Python-host replay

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
    MinMaxScaler(),
    {"y_processing": MinMaxScaler()},
    {"feature_augmentation": [StandardNormalVariate(), SavitzkyGolay()]},

    RepeatedKFold(n_splits=2, n_repeats=1, random_state=42),

    {"model": PLSRegression(n_components=10), "name": "PLS-10"},
]

dataset_config = DatasetConfigs("sample_data/regression")
workspace_path = Path("workspace")

print("Training pipeline...")
result = nirs4all.run(
    pipeline, dataset_config, name="U22_Export", engine="dag-ml",
    workspace_path=workspace_path, save_artifacts=True, save_charts=False, verbose=0,
)

print(f"\nModel: {result.best_final['model_name']}")
print(f"CV validation RMSE: {result.cv_best_score:.4f}")
print(f"Held-out test RMSE (assessment only): {result.best_rmse:.4f}")

# =============================================================================
# Section 3: Export to .n4a Bundle
# =============================================================================
print("\n" + "-" * 60)
print("Section 3: Export to .n4a Bundle")
print("-" * 60)

print("""
The .n4a Python-host profile uses Core V1 storage:
  - manifest.json: Core inventory (nirs4all.n4a.container.v1)
  - host/bundle_manifest.json: SDK bundle metadata
  - pipeline.json: Pipeline configuration
  - artifacts/: Serialized models and transformers

Owner: nirs4all.python-host; required feature: nirs4all-python-host@1.
Storage is uncompressed zip-stored.v1; there is no compress option.
Core verifies storage; SDK semantic checks and verified private extraction
precede trusted joblib loading. Checksums do not make pickle safe.
Python-host payloads require the SDK. Standalone .n4a.py script export is
unavailable for DAG results.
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

prediction_dataset = DatasetConfigs({"test_x": "sample_data/regression/Xval.csv.gz"})

bundle_prediction = nirs4all.predict(model=bundle_path, data=prediction_dataset)
print(f"Predictions generated: {len(bundle_prediction.y_pred)} samples")
print(f"  First 5: {bundle_prediction.flatten()[:5]}")

original_prediction = nirs4all.predict(model=result.best_final, data=prediction_dataset)
np.testing.assert_allclose(bundle_prediction.y_pred, original_prediction.y_pred, rtol=1e-5)
print("Bundle predictions match the workspace refit")

# =============================================================================
# Section 5: Inspect Bundle Contents
# =============================================================================
print("\n" + "-" * 60)
print("Section 5: Inspect Bundle Contents")
print("-" * 60)

print("""
Inspect bundle contents and metadata programmatically.
""")

inspection = nirs4all.inspect_n4a(bundle_path, include_host_json=True)
print(f"Profile: {inspection['profile']}")
for member in (*inspection["documents"], *inspection["opaque_artifacts"]):
    print(f"  {member['member']}: {member['byte_length'] / 1024:.1f} KB")

manifest = next(doc["json"] for doc in inspection["documents"] if doc["role"] == "bundle_manifest")
print(f"Source type: {manifest['source_type']}")
print(f"Format version: {manifest.get('bundle_format_version', 'N/A')}")
print(f"Fitted objects: {inspection['validation']['fitted_objects']}")

# =============================================================================
# Section 6: Batch Export Multiple Models
# =============================================================================
print("\n" + "-" * 60)
print("Section 6: Batch Export Multiple Models")
print("-" * 60)

print("""
Export multiple models to create a "model zoo" for comparison.
""")

# One run per candidate retains a fitted artifact for each model.
pipeline_steps = [
    MinMaxScaler(),
    StandardNormalVariate(),
    RepeatedKFold(n_splits=2, n_repeats=1, random_state=42),
]
candidates = [
    nirs4all.run(
        [*pipeline_steps, {"model": PLSRegression(n_components=n), "name": f"PLS-{n}"}],
        dataset_config,
        name=f"U22_BatchExport_PLS_{n}",
        engine="dag-ml",
        save_artifacts=True,
        save_charts=False,
        verbose=0,
    )
    for n in (5, 10, 15)
]

model_zoo = exports_dir / "model_zoo"
model_zoo.mkdir(exist_ok=True)

print("\nExporting three models ranked by CV validation:")
ranked_models = sorted(candidates, key=lambda candidate: candidate.cv_best_score)
for rank, candidate in enumerate(ranked_models, 1):
    model_name = candidate.best_final["model_name"]
    bundle = candidate.export(model_zoo / f"rank_{rank}_{model_name.lower()}.n4a")
    print(f"  {rank}. {model_name} -> {bundle.name}")
    print(f"     CV validation RMSE: {candidate.cv_best_score:.4f}")
    print(f"     Held-out test RMSE (assessment only): {candidate.best_rmse:.4f}")

print(f"\nExported {len(ranked_models)} models to {model_zoo}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
Export Bundle Workflow:

  1. Train a DAG run with save_artifacts=True:
     result = nirs4all.run(pipeline, dataset_config, engine="dag-ml",
                           save_artifacts=True)

  2. Export the captured refit predictor:
     bundle = result.export("model.n4a")

  3. Predict from the trusted bundle:
     prediction = nirs4all.predict(model=bundle, data=X_new)

  4. Inspect the bundle's metadata:
     inspection = nirs4all.inspect_n4a(bundle, include_host_json=True)

Next: U03_workspace_management.py - Session and workspace handling
""")

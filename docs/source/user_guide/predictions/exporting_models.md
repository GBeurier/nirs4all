# Exporting Models

After training a pipeline, you can export trained models for deployment, sharing, or archival. The `.n4a` archive holds the fitted model. JSON files hold the recipe and the run metadata.

## Export Best Model

The simplest export path -- export the best model from a training run:

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.cross_decomposition import PLSRegression

result = nirs4all.run(
    pipeline=[MinMaxScaler(), PLSRegression(10)],
    dataset="sample_data/regression.yaml",
)

# Export best model as .n4a bundle
result.export("best_model.n4a")
```

This writes the final model of the run, with its preprocessing, to a `.n4a` file. The run must include a final refit, which is the default.

## Export a Specific Model

If you want to export a model other than the best, pass a `chain_id`:

<!-- docs-test: skip, the reader puts an identifier of the workspace -->
```python
# Export a specific chain by ID
result.export("specific_model.n4a", chain_id="abc123-def456")
```

If the run fits several models, take the chain from the final rows:

```python
for row in result.top(5, score_scope="refit"):
    result.export(f"{row['model_name']}.n4a", chain_id=row["chain_id"])
```

## Export Formats

| Format | Extension | Use Case | Contains |
|--------|-----------|----------|----------|
| Bundle | `.n4a` | Standard deployment and sharing | Recipe and fitted model in a ZIP container |
| Pipeline config | `.json` | Re-run the same pipeline configuration | Expanded pipeline definition (no fitted artifacts) |
| Run metadata | `.json` | Archival and provenance tracking | Full run description with all pipelines and metrics |

### Bundle (.n4a)

The default and most common format. A `.n4a` file is a ZIP archive containing everything needed to reproduce predictions:

```python
result.export("model.n4a")                       # Default format
result.export("model.n4a", format="n4a")          # Explicit
```

### Pipeline Config (.json)

Export the pipeline configuration for re-running with different data:

<!-- docs-test: skip, the reader puts an identifier of the workspace -->
```python
import json
from pathlib import Path

from nirs4all.pipeline.storage import WorkspaceStore

with WorkspaceStore.open_readonly("workspace") as store:
    config = store.get_pipeline("pipeline_id")["expanded_config"]
Path("config.json").write_text(json.dumps(config))
```

`nirs4all.run("config.json", new_dataset)` trains the same recipe again.

### Run Metadata (.json)

Write the full run metadata for archival:

<!-- docs-test: skip, the reader puts an identifier of the workspace -->
```python
with WorkspaceStore.open_readonly("workspace") as store:
    detail = store.run_detail("run_id")
Path("run_archive.json").write_text(json.dumps(detail, default=str))
```

## Bundle Anatomy

A `.n4a` file is a ZIP container that Core writes and verifies:

```
model.n4a
    manifest.json                # Core inventory: every member with its size and checksum
    host/bundle_manifest.json    # Run identifier, nirs4all version, date, evaluation protocol
    pipeline.json                # The step that holds the fitted model
    train_pipeline.json          # The complete recipe, used by nirs4all.retrain
    artifacts/
        step_1_foldfinal_PLSRegression.joblib   # Final model with its fitted preprocessing
```

See {doc}`/user_guide/deployment/export_bundles` to list the contents from Python.

## Sharing Models

`.n4a` bundles are self-contained and portable. To share a model:

1. Export the model: `result.export("model.n4a")`
2. Copy the `.n4a` file to the target machine
3. Predict on the target machine:

```python
import nirs4all

preds = nirs4all.predict(model="model.n4a", data=X_new)
```

No workspace, no store, no artifacts directory needed on the target machine. The bundle contains everything.

## Files from Earlier Versions

A `.n4a` file exported by an earlier version keeps its predictions.

| Exported by | What SDK 1.11 does |
|-------------|--------------------|
| 1.7 to 1.10, `result.export` | `nirs4all.predict`, `BundleLoader` and `NIRSPipelineClassifier.from_bundle` give the values of 1.10.0. `explain` and `retrain` work. |
| 1.10, multimodal | Predicts. The installed packages must be the versions of the export or newer, with the same Python minor version. |
| 1.10, `engine="native"` | Predicts in Python, R and Octave. It retrains when it was trained with `native_profile="nirs4all.n4a.container.v1"`. For the other files, run the pipeline again on the new data. |
| 1.10, with a conformal calibration | `load_calibrated_result` and `predict_calibrated` give the same intervals. |
| 1.6, default engine | As 1.7 to 1.10. |
| 1.6, `engine="legacy"` | `BundleLoader(path).predict(X)` gives the values of 1.6. `nirs4all.predict` refuses the file, as 1.10 did. For other uses, run and export the pipeline again. |
| 1.6, with `MultiplicativeScatterCorrection`, `FirstDerivative`, `Detrend`, `OPLS` or `PCR` | Refused, with the version that exported it. These classes were removed. Predict with 1.6, or train again. |

`retrain` trains a new model. The changes listed in the changelog for training
apply to it, so its scores can differ from those of the earlier version.

## Loading Bundles as sklearn Pipelines

For integration with sklearn-compatible tools (SHAP, cross-validation, grid search), load a bundle as a `NIRSPipeline`:

```python
from nirs4all.sklearn import NIRSPipeline

# Load bundle as sklearn-compatible pipeline
model = NIRSPipeline.from_bundle("model.n4a")

# Use like any sklearn estimator
y_pred = model.predict(X_new)

# Works with SHAP
import shap
explainer = shap.Explainer(model.predict, X_background)
shap_values = explainer(X_test)
```

For classification bundles, use `NIRSPipelineClassifier`:

```python
from nirs4all.sklearn import NIRSPipelineClassifier

model = NIRSPipelineClassifier.from_bundle("classifier.n4a")
y_pred = model.predict(X_new)
y_proba = model.predict_proba(X_new)
```

The archive holds the final model. Models of single cross-validation folds are not exported.

## Export from the Store

For programmatic exports (e.g., in scripts or the webapp), use the `WorkspaceStore` directly:

<!-- docs-test: skip, the reader puts an identifier of the workspace -->
```python
from pathlib import Path

from nirs4all.pipeline.storage import WorkspaceStore

Path("exports").mkdir(exist_ok=True)
with WorkspaceStore.open_readonly("workspace") as store:
    # Copy the fitted model of a chain
    store.export_chain("chain_id", Path("exports/model.n4a"))

    # Write the scores of one dataset as Parquet
    scores = store.query_predictions(dataset_name="wheat")
    scores.write_parquet("exports/wheat_results.parquet")
```

## See Also

- [Making Predictions](making_predictions.md) -- How to predict from an exported bundle
- [Advanced Predictions](advanced_predictions.md) -- Transfer learning and retraining from bundles
- [Understanding Predictions](understanding_predictions.md) -- What chains are and how they work

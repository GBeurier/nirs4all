# Export and Deployment

This guide covers exporting trained pipelines as standalone bundles for deployment, sharing, or archival.

## Overview

The bundle export feature allows you to package a trained pipeline into a self-contained file that can be:

- **Deployed** without the full nirs4all workspace
- **Shared** with colleagues or clients
- **Archived** for reproducibility years later
- **Run** on edge devices or in containers

## Bundle Formats

nirs4all supports two bundle formats:

### `.n4a` Format (Full Bundle)

The nirs4all Python library stores Python-host bundles inside a Core V1 container with schema
`nirs4all.n4a.container.v1`, with required feature `nirs4all-python-host@1`
and owner `nirs4all.python-host`. Its physical profile is uncompressed
`zip-stored.v1`; there is no public `compress` option.

- Root `manifest.json`: Core storage inventory and artifact declarations
- `host/bundle_manifest.json`: Python bundle metadata
- `chain.json`, or `pipeline.json` and optional `trace.json`: Host replay declarations
- `artifacts/`: Serialized model and transformer payloads

Core validates storage inventory and integrity. The Python library’s semantic and sidecar checks
and full verified private extraction precede trusted joblib loading. Python/joblib
host payloads are nonportable and require a trusted producer: checksums do not make
pickle safe or confer native executability. Core-validated owner/feature/profile
declarations determine routing; suffix or V1 schema alone does not choose execution.
Old nirs4all Python ZIP inputs explicitly refuse with current re-export advice and no reader shim.
Explicit V2/V3 lanes remain temporary and separately qualified; they are not old nirs4all Python ZIPs.
The host transport described here is an unpublished local source cohort, not a release.

**Best for**: Deployment with nirs4all, archival, full reproducibility

### `.n4a.py` Format (Portable Script)

A single Python file with:
- Embedded artifacts (base64 encoded)
- Standalone `predict()` function
- No nirs4all dependency (only numpy, scipy, scikit-learn, joblib required)

**Best for**: Lightweight deployment, edge devices, sharing with non-nirs4all users

:::{warning}
**Model Compatibility**: The `.n4a.py` portable script only supports **sklearn-compatible models** (PLSRegression, RandomForest, SVM, XGBoost, etc.). Deep learning models (PyTorch, JAX, TensorFlow) require the full `.n4a` bundle format and the corresponding framework installed.
:::

## Model Compatibility

Not all models work with all export formats:

| Model Type | `.n4a` Bundle | `.n4a.py` Script |
|------------|---------------|------------------|
| **sklearn** (PLS, SVM, RF, etc.) | ✅ Full support | ✅ Full support |
| **sklearn transformers** (MinMaxScaler, SNV, etc.) | ✅ Full support | ✅ Full support |
| **XGBoost / LightGBM / CatBoost** | ✅ Full support | ⚠️ Requires library |
| **PyTorch models** | ✅ Full support | ❌ Not supported |
| **JAX models** | ✅ Full support | ❌ Not supported |
| **TensorFlow / Keras** | ✅ Full support | ❌ Not supported |

### Why Deep Learning Models Don't Work with `.n4a.py`

1. **State dict vs full model**: PyTorch/JAX save state dicts, not executable models
2. **Model class required**: You need the Python class definition to reconstruct the model
3. **Framework dependency**: These models require their full framework at runtime
4. **Device management**: GPU/CPU placement logic is framework-specific

For deep learning models, always use the `.n4a` bundle format and ensure the target environment has nirs4all plus the required framework (torch, jax, tensorflow) installed.

## Pipeline Feature Support

A Python host bundle records a selected fitted chain. It may also contain
trace metadata. Inspect the exported profile and test replay in a fresh
environment before deploying it. A trace alone cannot recreate missing
artifacts or execute an arbitrary prefix of the training pipeline.

Use `nirs4all.predict` with the selected archive and, for archives with named
outputs, the intended `output=`. For a trusted Python workspace, call
`nirs4all.predict(chain_id=..., data=X, workspace_path=..., trust_host_state=True)`
with the saved chain ID. These
operations reuse fitted state. Selecting another checkpoint requires that
checkpoint to have been saved.

For supported linear ensembles, a final refit takes precedence over individual
folds. Regression folds are averaged. Fitted classifiers exposing `classes_`
and predicting labels vote on each target independently. The smallest label
wins a tie. Regenerate standalone scripts exported before 1.9 for classifier
ensembles, since those scripts may average class IDs.

Use a supported host bundle for branches or stacking. A standalone script
cannot replay these topologies.

## Basic Export

### Export to .n4a Bundle

```python
import nirs4all

# Train your pipeline
result = nirs4all.run(
    pipeline=[MinMaxScaler(), PLSRegression(10)],
    dataset="sample_data/regression",
)

# Export best model to .n4a bundle
result.export("exports/wheat_model.n4a")

# Export a specific prediction's model
result.export("exports/specific_model.n4a", prediction_id="abc123")
```

### Export to Portable Script

```python
# Export to portable Python script
result.export("exports/wheat_predictor.n4a.py", format="n4a.py")
```

## Export Options

The `result.export()` method accepts the following parameters:

```python
result.export(
    path="exports/model.n4a",          # Output path
    prediction_id=None,                 # Specific prediction (default: best)
    format="n4a",                       # Format: "n4a" or "n4a.py"
)
```

**Parameters:**
- `path`: Path for the output bundle file
- `prediction_id`: Export a specific prediction's chain (default: best model)
- `format`: Bundle format, either `"n4a"` (default) or `"n4a.py"`

### Store-Level Export

For advanced export operations, use `WorkspaceStore` directly:

```python
import json
from pathlib import Path

from nirs4all.pipeline.storage import WorkspaceStore

with WorkspaceStore.open_readonly(workspace_path) as store:
    # Copy the fitted model of a chain
    store.export_chain(chain_id, Path("model.n4a"))

    # Write the pipeline configuration as JSON
    config = store.get_pipeline(pipeline_id)["expanded_config"]
    Path("config.json").write_text(json.dumps(config))

    # Write the run metadata as JSON
    detail = store.run_detail(run_id)
    Path("run_summary.json").write_text(json.dumps(detail, default=str))

    # Write the scores of one dataset as Parquet
    store.query_predictions(dataset_name="wheat").write_parquet("results.parquet")
```

## Lightweight Artifact Access

For cases where you need direct access to individual artifacts from a chain:

```python
from nirs4all.pipeline.storage import WorkspaceStore

store = WorkspaceStore(workspace_path)

# Load a specific artifact by ID
artifact = store.load_artifact(artifact_id)

# Get the filesystem path of an artifact
path = store.get_artifact_path(artifact_id)
```

## Using Exported Bundles

### Predict from .n4a Bundle

```python
import nirs4all

# Predict directly from bundle (no workspace needed)
preds = nirs4all.predict("exports/wheat_model.n4a", new_data)
```

### Use Portable Script

The `.n4a.py` script can be run standalone:

```bash
# Command line usage
python wheat_predictor.n4a.py input_spectra.csv output_predictions.csv
```

Or imported in Python:

```python
# Import the script
import wheat_predictor

import numpy as np
X_new = np.load("new_spectra.npy")

# Make predictions
y_pred = wheat_predictor.predict(X_new)
print(f"Predictions: {y_pred}")
```

### Direct BundleLoader Usage

Use `nirs4all.predict()` for public prediction. For direct Python-host bundle
access, `BundleLoader` adapts the shared verified Core V1 reader and retains its
source for lazy artifacts. A standalone loader owns its opening and closes it
through the context manager. With `source=<N4aSource>`, it borrows the caller's
opening; keep that source open until all lazy reads finish. Canonical native
payloads keep their separate execution contract.

```python
import numpy as np

from nirs4all.pipeline.bundle import BundleLoader

with BundleLoader("exports/model.n4a") as loader:
    # Access metadata while the loader owns its verified source.
    print(f"Pipeline UID: {loader.metadata.pipeline_uid}")
    print(f"Model step: {loader.metadata.model_step_index}")
    print(f"Preprocessing: {loader.metadata.preprocessing_chain}")
    print(f"Fold weights: {loader.fold_weights}")

    X_new = np.random.randn(10, 100)
    y_pred = loader.predict(X_new)
```

## Export Sources

Export works from `RunResult` or directly from `WorkspaceStore`:

```python
# From RunResult (most common)
result.export("model.n4a")

# From store chain ID
store.export_chain("chain_abc123", Path("model.n4a"))

# Predict from a current host bundle
preds = nirs4all.predict("exports/model.n4a", data)
```

## Bundle Inspection

### Check Bundle Contents

```python
from pathlib import Path

from nirs4all.pipeline.dagml.host_container import open_n4a_source

with open_n4a_source(Path("exports/model.n4a")) as source:
    container = source.require_host()
    print(f"Core schema: {container.manifest['schema']}")
    print("Bundle contents (declared order):")
    for name in container.namelist():
        print(f"  {name}: {container.size(name) / 1024:.1f} KB")

    # Python bundle metadata is separate from the Core inventory in root manifest.json.
    manifest = container.bundle_manifest  # host/bundle_manifest.json
    print(f"\nPipeline UID: {manifest.get('pipeline_uid', 'N/A')}")
    print(f"Preprocessing: {manifest.get('preprocessing_chain', 'N/A')}")
    print(f"Created: {manifest.get('created_at', 'N/A')}")
```

## Batch Export

Export multiple models from a training run:

```python
# Get top 3 predictions
top_preds = result.top(3)

# Export each
for i, row in enumerate(top_preds.iter_rows(named=True), 1):
    pred_id = row["prediction_id"]
    model = row["model_class"].split(".")[-1]
    result.export(f"exports/rank_{i}_{model}.n4a", prediction_id=pred_id)
```

## Deployment Patterns

### Docker Container

```dockerfile
FROM python:3.11-slim

# Install minimal dependencies
RUN pip install numpy joblib scikit-learn scipy

# Copy portable script
COPY wheat_predictor.n4a.py /app/predict.py

WORKDIR /app
ENTRYPOINT ["python", "predict.py"]
```

### AWS Lambda

```python
import json
import numpy as np
import wheat_predictor  # The .n4a.py script

def lambda_handler(event, context):
    # Parse input spectra
    X = np.array(event['spectra'])

    # Make prediction
    y_pred = wheat_predictor.predict(X)

    return {
        'statusCode': 200,
        'body': json.dumps({'predictions': y_pred.tolist()})
    }
```

### FastAPI Service

```python
from fastapi import FastAPI
import numpy as np
import wheat_predictor

app = FastAPI()

@app.post("/predict")
async def predict(spectra: list[list[float]]):
    X = np.array(spectra)
    y_pred = wheat_predictor.predict(X)
    return {"predictions": y_pred.tolist()}
```

## Retrain from Bundle

Bundles can be used as a starting point for retraining on new data:

```python
import nirs4all

# Retrain from exported bundle
result = nirs4all.retrain("exports/wheat_model.n4a", new_data, mode="transfer")
```

**Retrain modes:**
- `'full'`: Train everything from scratch (same pipeline structure)
- `'transfer'`: Use existing preprocessing artifacts, train new model
- `'finetune'`: Continue training existing model (deep learning only)

## Best Practices

1. **Version bundles**: Include version info in filenames
2. **Test before deployment**: Verify predictions match training validation
3. **Document dependencies**: Note required Python version and packages
4. **Store source metadata**: Keep the original prediction ID for traceability
5. **Plan storage**: `zip-stored.v1` keeps member bytes uncompressed, so allow space for the captured state and private extraction

## Troubleshooting

### Bundle Too Large

- Host storage uses uncompressed `zip-stored.v1`; export has no `compress` option
- Use `export_model()` for lightweight model-only export
- Consider `.n4a.py` for simpler models

The V1 host transport has no intrinsic `.n4a` content-size cap. Models and JSON
still materialize within the host allocator's capacity. Optional host-authorized
`memory_budget_bytes` on low-level Core/host storage APIs bounds Core's working
allocations only; this is neither a high-level `predict`/Session option nor a total
process-RAM guarantee. Structural, schema and integrity checks still apply.

### Portable Script Errors

- Ensure numpy, scipy, scikit-learn, and joblib are installed
- Check Python version compatibility (3.11+)
- Verify input data shape matches expected features
- **For deep learning models**: Use `.n4a` format instead

### Prediction Mismatch

- Verify same nirs4all version for export and load
- Check preprocessing is correctly replayed
- Compare fold weights between training and bundle

## See Also

- {doc}`/examples/index` - Examples including deployment workflows
- {doc}`/user_guide/pipelines/stacking` - Stacking with MetaModel for advanced ensembles
- {doc}`/reference/pipeline_syntax` - Pipeline configuration syntax
- {doc}`/getting_started/index` - Quick start guide

**Example files:**
- `examples/user/06_deployment/U02_export_bundle.py` - Complete export examples
- `examples/user/06_deployment/U01_save_load_predict.py` - Basic prediction workflows

```{seealso}
**Related Examples:**
- [U02: Export Bundle](../../../examples/user/06_deployment/U02_export_bundle.py) - Export to .n4a and .n4a.py bundles
- [U01: Save, Load, Predict](../../../examples/user/06_deployment/U01_save_load_predict.py) - Basic prediction workflow
```

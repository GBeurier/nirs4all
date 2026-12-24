# Export and Deployment

This guide covers exporting trained pipelines as standalone bundles for deployment, sharing, or archival.

## Overview

The bundle export feature allows you to package a trained pipeline into a self-contained file that can be:

- **Deployed** without the full nirs4all workspace
- **Shared** with colleagues or clients
- **Archived** for reproducibility years later
- **Run** on edge devices or in containers

## Bundle Format

Models are exported as `.n4a` archives.

### `.n4a` Format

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

## Model Compatibility

The archive stores the fitted Python objects. The target environment needs
nirs4all and the library of the model: scikit-learn, XGBoost, LightGBM,
CatBoost, PyTorch, JAX or TensorFlow.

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
wins a tie.

## Basic Export

### Export to .n4a Bundle

```python
import nirs4all

# Train your pipeline
result = nirs4all.run(
    pipeline=[MinMaxScaler(), PLSRegression(10)],
    dataset="sample_data/regression.yaml",
)

# Export best model to .n4a bundle
result.export("exports/wheat_model.n4a")

# Export the final model of a specific chain
result.export("exports/specific_model.n4a", chain_id=result.final["chain_id"])
```

## Export Options

The `result.export()` method accepts the following parameters:

```python
result.export(
    "exports/model.n4a",   # Output path
    chain_id=None,          # Specific chain (default: the final model)
    source=None,            # Final row of one output of a by_source run
)
```

**Parameters:**
- `output_path`: Path for the output bundle file
- `chain_id`: Chain with a final model saved in the workspace
- `source`: Final prediction row, for a run with independent `by_source` outputs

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

## Using Exported Bundles

### Predict from .n4a Bundle

```python
import nirs4all

# Predict directly from bundle (no workspace needed)
preds = nirs4all.predict("exports/wheat_model.n4a", new_data)
```

### Predict from the Command Line

This script reads a CSV of spectra, one row per sample, and prints one prediction per row:

```python
# predict.py
import sys

import numpy as np

import nirs4all

X_new = np.loadtxt(sys.argv[2], delimiter=",", ndmin=2)
for value in nirs4all.predict(sys.argv[1], X_new).y_pred.ravel():
    print(value)
```

```bash
python predict.py exports/wheat_model.n4a input_spectra.csv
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

Export the final model of every model step of a run:

```python
for row in result.top(10, score_scope="refit"):
    result.export(f"exports/{row['model_name']}.n4a", chain_id=row["chain_id"])
```

The variants kept by `refit={"top_k": n}` share one archive. Export them together
with `result.export("exports/variants.n4a")`.

## Deployment Patterns

### Docker Container

```dockerfile
FROM python:3.11-slim

RUN pip install nirs4all

# The archive and the script of "Predict from the Command Line"
COPY wheat_model.n4a predict.py /app/

WORKDIR /app
ENTRYPOINT ["python", "predict.py", "wheat_model.n4a"]
```

### AWS Lambda

```python
import json
import nirs4all
import numpy as np

def lambda_handler(event, context):
    # Parse input spectra
    X = np.array(event['spectra'])

    # Make prediction
    y_pred = nirs4all.predict("wheat_model.n4a", X).y_pred

    return {
        'statusCode': 200,
        'body': json.dumps({'predictions': y_pred.tolist()})
    }
```

### FastAPI Service

```python
from fastapi import FastAPI
import nirs4all
import numpy as np

app = FastAPI()

@app.post("/predict")
async def predict(spectra: list[list[float]]):
    X = np.array(spectra)
    y_pred = nirs4all.predict("wheat_model.n4a", X).y_pred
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

`mode='finetune'` is refused: `retrain()` cannot continue the training of a fitted model.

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

The V1 host transport has no intrinsic `.n4a` content-size cap. Models and JSON
still materialize within the host allocator's capacity. Optional host-authorized
`memory_budget_bytes` on low-level Core/host storage APIs bounds Core's working
allocations only; this is neither a high-level `predict`/Session option nor a total
process-RAM guarantee. Structural, schema and integrity checks still apply.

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
- [U02: Export Bundle](../../../examples/user/06_deployment/U02_export_bundle.py) - Export to .n4a bundles
- [U01: Save, Load, Predict](../../../examples/user/06_deployment/U01_save_load_predict.py) - Basic prediction workflow
```

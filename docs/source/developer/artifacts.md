# Artifacts & Storage

This page is for contributors who work on the storage code of the Python SDK. For the
folders and profiles of a workspace see {doc}`/reference/workspace`, and for the calls
see {doc}`/reference/storage`.

## What a workspace holds

`nirs4all.run(..., workspace_path=...)` writes a run to a Core project: a catalogue
(`catalog.sqlite`) and content-addressed files (`objects/`). A run is stored complete,
with its recipe, scores, predictions and final model, or not at all. The other SDKs
read the same project through Core.

`WorkspaceStore` reads this project, removes runs or predictions from it, and stores
calibration, robustness and tuning results. It has no call that writes one pipeline, one
model or one prediction row. Version 1.10.0 had such calls: the
{doc}`migration guide </migration/python_1_11>` lists them with what to use instead.

## Read, replay and export

```python
import nirs4all
from nirs4all.pipeline.storage import WorkspaceStore

with WorkspaceStore.open_readonly("workspace") as store:
    chain_id = store.query_chain_summaries()["chain_id"][0]
    chain = store.get_chain(chain_id)
    store.export_chain(chain_id, "model.n4a")
    store.export_pipeline_config(chain["pipeline_id"], "config.json")
    store.export_predictions_parquet("results.parquet", dataset_name="wheat", partition="val")

y_pred = nirs4all.predict("model.n4a", X_new).y_pred
```

A **chain** is the list of steps of one model, from the raw spectra to the prediction,
with the final model when the run kept it. `store.replay_chain(chain_id, X_new,
trust_host_state=True)` predicts without an export.

## The modules

| Module | Content |
| --- | --- |
| `nirs4all.workspace.store` | `WorkspaceStore` |
| `nirs4all.workspace._retired` | Calls of 1.10.0 that no longer exist, and the message that names what replaces each |
| `nirs4all.pipeline.storage.library` | `PipelineLibrary`, the recipe templates below |
| `nirs4all.pipeline.storage.array_store` | `ArrayStore`, prediction arrays in Parquet files |
| `nirs4all.pipeline.storage.artifacts` | Files of fitted steps with their hash and type, used by the Python controllers and by `nirs4all artifacts` |

A controller returns its fitted objects in `StepOutput.artifacts`. See
{doc}`outputs_vs_artifacts`.

## Library Management

### Save Pipeline Templates

```python
from pathlib import Path

import nirs4all
from nirs4all.pipeline.storage import PipelineLibrary

workspace_path = Path("workspace")
workspace_path.mkdir(exist_ok=True)
library = PipelineLibrary(workspace_path)
pipeline_dict = {
    "pipeline": [
        {"class": "nirs4all.operators.transforms.StandardNormalVariate"},
        {"class": "sklearn.model_selection.KFold", "params": {"n_splits": 3}},
        {"class": "sklearn.cross_decomposition.PLSRegression", "params": {"n_components": 5}},
    ]
}

# Save config-only template with category and tags
library.save_template(
    pipeline_config=pipeline_dict,
    name="baseline_pls",
    category="regression",
    description="PLS baseline with SNV preprocessing",
    tags=["nirs", "pls"],
)
```

### Load and Reuse

```python
# List templates
templates = library.list_templates(category="regression")
for t in templates:
    print(f"{t['name']}: {t['description']}")

# Fit the stored configuration on a new labelled dataset
config = library.load_template("baseline_pls", category="regression")
result = nirs4all.run(
    pipeline=config,
    dataset=new_dataset,
    workspace_path=workspace_path,
    engine="dag-ml",
)
predictions = result.predictions
```

A template contains the configuration only. To apply a fitted model without
training, pass its trusted archive and new features to `nirs4all.predict()`.

## Free disk space

A removal hides a run and keeps its files for readers that are still open. A Core `backup`
copies only the files in use:

```python
from nirs4all_core import native_workspace

native_workspace("workspace", "backup", read_only=True, destination="workspace-small")
```

## See Also

- {doc}`/reference/storage` - Storage API reference
- {doc}`/reference/workspace` - Workspace architecture
- {doc}`architecture` - Pipeline architecture overview
- {doc}`/reference/pipeline_syntax` - Pipeline configuration syntax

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
model or one prediction row. Version 1.10.0 had such calls: see
[Calls of 1.10](#calls-of-110-that-no-longer-exist).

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
        {"class": "n4m:preprocessing.scatter.snv"},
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

## Calls of 1.10 that no longer exist

Each removed call stops with an `AttributeError` that names what to use instead.
`hasattr(store, "vacuum")` is `False`, so code that asks before the call still works.

| In 1.10.0 | In 1.11 |
| --- | --- |
| `from nirs4all.pipeline.storage import WorkspaceStore` | The same import works. `nirs4all.workspace.store` is the module that defines it. |
| `store.begin_pipeline`, `complete_pipeline`, `fail_pipeline`, `save_chain`, `save_prediction`, `Predictions.flush` | Removed. `nirs4all.run` writes the project. Use `nirs4all.save_workspace_predict_result` for a prediction made elsewhere, and `nirs4all.load_workspace_predict_result` to read it. |
| `store.save_artifact`, `save_artifact_with_cache_key`, `register_existing_artifact` | Removed. `nirs4all.run` stores the fitted model. Save another object with `joblib`. |
| `store.load_artifact`, `get_raw_input_predictor` | Removed. Use `nirs4all.predict(data=X, chain_id=..., workspace_path=..., trust_host_state=True)`, or `store.export_chain(chain_id, "model.n4a")`. |
| A prediction saved with `save_workspace_predict_result` or `predict(..., save_to_workspace=True)` | `Predictions.from_workspace`, `store.query_predictions` and `store.get_prediction(id)` give it as before. It has `partition="prediction"` and now `refit_context="standalone_prediction"`, and `run_id`, `chain_id` and `fold_id` are empty: 1.10.0 made a run and a chain for it. No ranking lists it. |
| `store.get_artifact_path` | Removed. `Predictions(store=store).query("SELECT artifact_id, artifact_path FROM artifacts")` lists the files. |
| `store.array_store` | Removed. `store.get_prediction(prediction_id, load_arrays=True)` gives the arrays of a row. |
| `store.gc_artifacts`, `vacuum`, `compact_arrays`, `AUTO_COMPACT_TOMBSTONE_THRESHOLD`, `Predictions.compact` | Removed. To free disk space, copy the project without its unused files: `nirs4all_core.native_workspace("project", "backup", read_only=True, destination="smaller")`. |
| `store.transaction`, `cleanup_transient_artifacts`, `Predictions.clean_dead_links` | Removed, with nothing to do instead. A run is stored complete or not at all. |
| `store.find_cached_artifact`, `update_artifact_cache_key`, `invalidate_dataset_cache`, `log_step` | Removed, without an equivalent. |
| `Predictions.register_store_backend(store)` | Removed. Write `Predictions(store=store)`. |
| `store.replay_chain(chain_id, X)`, `replay_chain(store, chain_id, X)` | `store.replay_chain(chain_id, X, trust_host_state=True)`, `replay_chain(store, chain_id, X, trust_host_state=True)`, or `nirs4all.predict` with the same argument. |
| `store.create_project`, `get_or_create_project`, `update_project`, `delete_project`, `set_run_project` | Removed. Give a text label with `run(..., project="wheat")`. A label cannot be renamed or removed. `list_projects`, `get_project` and `get_project_by_name` read these labels. |
| `store.delete_prediction`, `Predictions.remove_bottom` | The same calls. The scores of the chain do not change when one of its rows is removed. |
| `Predictions.merge_stores` | The same call. A merged run keeps its name, date, scores and model. A run that you removed from the target cannot be merged into it again. |
| `Predictions.query` | The same call. A statement that writes is an error. Dates in the results of store readers have a time zone (UTC). |
| `store.list_pipelines()["best_val"]` | The same value: the score of all out-of-fold predictions together. |
| `nirs4all workspace convert`, `nirs4all workspace copy-v5` | Removed. There is no conversion. |
| `ChainBuilder`, `workspace_store_read_contract`, `workspace_store_results_summary_contract`, `studio_run_detail_http_contract` and `studio_run_detail_http_inputs_v1` of `nirs4all.pipeline.storage`, and the JSON files in its `contracts` folder | Removed. They described the tables of the old store. `run_detail`, `query_chain_summaries` and `query_top_chains` read a project. |

`query_top_chains` lists the chains of several datasets together, as before, and
now warns that their raw errors are not comparable. Filter the query to one dataset
before you choose a model. A workspace with several metrics needs one call for each
metric, for example `store.query_top_chains(metric="balanced_accuracy")`: version 1.10.0
sorted them together and could place the worst classifier first.

## See Also

- {doc}`/reference/storage` - Storage API reference
- {doc}`/reference/workspace` - Workspace architecture
- {doc}`architecture` - Pipeline architecture overview
- {doc}`/reference/pipeline_syntax` - Pipeline configuration syntax

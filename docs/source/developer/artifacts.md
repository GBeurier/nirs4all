# Artifacts & Storage

This page is for contributors who work on the storage code of the Python SDK. For the
methods of a workspace see {doc}`/reference/storage`.

## What a workspace holds

`nirs4all.run(..., workspace_path=...)` writes a run to a Core project: a catalogue
(`catalog.sqlite`) and content-addressed files (`objects/`). A run is stored complete,
with its recipe, scores, predictions and final model, or not at all. The other SDKs
read the same project through Core.

`nirs4all.workspace.Workspace` is the class of Core over this project. A new feature of the
workspace belongs to Core, as an operation of `native_workspace`: every language and the command line
get it from there.

## The modules

| Module | Content |
| --- | --- |
| `nirs4all.workspace` | The active folder, and `Workspace` of Core with the functions that open, create and import one |
| `nirs4all.workspace.store` | `WorkspaceStore`, the reader of the runs of the Python engine. It leaves with this engine. |
| `nirs4all.pipeline.storage.artifacts` | Files of fitted steps with their hash and type, used by the Python controllers of the same engine |

A controller of the Python engine returns its fitted objects in `StepOutput.artifacts`. See
{doc}`outputs_vs_artifacts`.

## Calls of 1.10 that no longer exist

| In 1.10.0 | Now |
| --- | --- |
| `PipelineLibrary(path).save_template(config, name, category=..., tags=...)`, `list_templates`, `load_template`, `delete_template` | `save_recipe`, `find_recipes`, `recipe` and `remove_recipe` of `open_workspace(path)` |
| `Predictions.merge_stores([a, b], target)` | `open_workspace(target).merge(a)`, for each source. An entry in conflict stays out and is named in the answer. |
| `Predictions(store=store).query(sql)` | `open_workspace(path).predictions().to_dataframe()`, then pandas |
| `Predictions.remove_run`, `remove_dataset`, `remove_bottom`, `store.delete_prediction` | `open_workspace(path).remove_run(run_id)`. A run is removed complete. |
| `store.gc_artifacts`, `vacuum`, `compact_arrays`, `Predictions.compact` | `open_workspace(path).backup("smaller")` copies the files in use only |
| `store.export_predictions_parquet`, `ArrayStore`, `Predictions.from_parquet` | `open_workspace(path).export("project.n4w")` for another computer, or `predictions().to_dataframe()` for a table |
| `store.begin_pipeline`, `save_chain`, `save_prediction`, `Predictions.flush` | `nirs4all.run` writes the project. Use `nirs4all.save_workspace_predict_result` for a prediction made elsewhere. |
| `store.save_artifact`, `load_artifact` | `nirs4all.run` stores the fitted model, and `export_model` writes it. Save another object with `joblib`. |
| `store.create_project`, `list_projects` | The `name` of a run, in `find_runs()` |
| `nirs4all workspace convert`, `nirs4all workspace copy-v5` | There is no conversion |

## See Also

- {doc}`/reference/storage` - The methods of a workspace
- {doc}`/reference/workspace` - Workspace architecture
- {doc}`architecture` - Pipeline architecture overview
- {doc}`/reference/pipeline_syntax` - Pipeline configuration syntax

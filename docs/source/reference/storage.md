# Storage API Reference

## Native Core projects

Supported SDK runs publish experiment evidence to a Core project directory.
The Core catalog and its content-addressed objects define the stored runs,
prediction arrays, score links, and optional fitted state. Train and publish
through `nirs4all.run(..., workspace_path=...)`. See [Workspaces](workspace.md)
for supported training and replay profiles.

## Read runs and predictions

Use `WorkspaceStore.open_readonly(path)` as a context manager. The handle
reads the revision that was current when it was opened, also while another
process writes. Open a fresh handle to see the new revision. A run with
status `incomplete` belongs to a pipeline in which a later model failed, was
stopped (also by a kill of the process) or still runs, and
its `error` gives the reason. Its own scores and model are complete. Inspection keeps retained model
bytes inert.

A run is stored when its training ends. If it fails before its first result is
stored, `list_runs()` shows it with status `failed`, its recipe and the last
line of its error, and the exception is raised as usual. Such a run has no
scores and no predictions. A recipe that is refused because `run` does not
support it, for example with an unknown step keyword, and a cancelled run are
not listed. Several runs can also share one entry. Open a group and close it
yourself:

```python
import nirs4all
from nirs4all.workspace.store import WorkspaceStore

with WorkspaceStore("trial") as workspace:
    group = workspace.begin_run("wheat", config={}, datasets=[])
try:
    nirs4all.run(pipeline, dataset, workspace_path="trial", store_run_id=group)
except Exception as error:
    with WorkspaceStore("trial") as workspace:
        workspace.fail_run(group, str(error))  # list_runs() shows it as "failed".
    raise
with WorkspaceStore("trial") as workspace:
    workspace.complete_run(group, {})
```

```python
from nirs4all.workspace.store import WorkspaceStore

with WorkspaceStore.open_readonly("trial") as workspace:
    runs = workspace.list_runs()
    summaries = workspace.query_chain_summaries(metric="rmse")
    ranked = workspace.query_top_chains(metric="rmse", n=10)
    measurements = list(workspace.iter_prediction_records(dataset_name=None))
```

| Reader | Returned evidence |
| --- | --- |
| `list_runs()`, `get_run(run_id)` | SDK run history and metadata. `list_runs()` always has the columns `run_id`, `name`, `config`, `datasets`, `status`, `created_at`, `completed_at`, `summary`, `error` and `project_id`. |
| `list_pipelines(run_id=...)`, `get_chain(chain_id)` | Pipeline and chain presentation for the selected run or chain. |
| `query_chain_summaries(...)`, `count_chain_summaries(...)` | Per-output summaries without selecting a winner. |
| `query_top_chains(metric=..., n=..., offset=...)` | Chains ranked by the mean of their validation fold scores, or by `score_column`. Missing scores come last. A list with several datasets gives a warning, because their raw errors are not comparable. |
| `top_predictions(n, metric=..., group_by=...)` | Prediction rows with the best score, of one partition. |
| `query_predictions(...)`, `get_chain_predictions(chain_id, partition=..., fold_id=...)` | Projection of prediction records with IDs and reporting scopes. |
| `iter_prediction_records(...)` | Stored measurements. Use `measurements_only=False` to include linked unscored outputs. Display aliases are excluded. |
| `get_prediction(prediction_id, load_arrays=True)` | One prediction with its ordered sample IDs and arrays, or `None` if absent. |
| `list_projects()`, `get_project(name)` | Project labels of the runs. |
| `get_pipeline_log(pipeline_id)`, `get_run_log_summary(run_id)` | Recorded events and their counts. `nirs4all.run` records no event, so the log of its pipelines is empty. |
| `replay_chain(chain_id, X, trust_host_state=True)` | Predictions of the retained final model for new rows. |

In a text filter, `%` stands for any text: `query_predictions(model_class="%Ridge")`.

The ranking uses `cv_val_score`, the mean of the validation fold scores. Training
selects on `selection_val_score`, which is the pooled out-of-fold score when
there is one. The two can give a different order: use
`score_column="selection_val_score"` for the order that training uses. A top result requires comparable
validation evidence for the selected metric, dataset and cohort. Checkpoint
and unranked outputs remain available for inspection where they were stored.

`load_arrays=False` gives metadata without array fields on the returned
record. A `Predictions.from_workspace(path)` table is detached from the
reader after construction. For typed classification rows, use
`Predictions.classification_labels(row, "y_true")` and the corresponding
`"y_pred"` access to recover the original text or integer labels. Probability
columns keep the fitted vocabulary's order. A held-out truth-only label
does not create another probability column. Portable Parquet exports retain
the physical sample metadata and typed label evidence. See [Portable
formats and public interfaces](public_interfaces.md).

## Publish and load standalone predictions

Use `nirs4all.save_workspace_predict_result(path, result, ...)` to append a
`PredictResult` and optional row-aligned `X`, `spectra` or an IO dataset. The
publisher checks sample identities and retains feature matrices in the typed
attachment. Result-level robustness provenance such as a
`predictor_bundle` locator belongs in `result_metadata`. Supplying the
locator alone does not supply replay inputs or verify a model.

Use `nirs4all.load_workspace_predict_result(path, prediction_id)` for a
specific standalone prediction or saved evaluation. The plural loader
`nirs4all.load_workspace_predict_results(path, dataset_name=...)` reads
point-bearing results at one revision. Use the store's descriptive reads
for score-only rows.

## Query with SQL, export and merge

`Predictions(store=store).query(sql)` runs a read-only SQLite query on a copy
of the metadata. The tables are `runs`, `pipelines`, `chains`, `predictions`,
`artifacts`, `logs`, `projects`, `conformal_results`, `tuning_results`,
`robustness_results` and `v_chain_summary`.

```python
from nirs4all.data import Predictions
from nirs4all.workspace.store import WorkspaceStore

with WorkspaceStore("trial") as store:
    table = Predictions(store=store)
    counts = table.query("SELECT dataset_name, COUNT(*) AS n FROM predictions GROUP BY dataset_name")
    store.export_predictions_parquet("scores.parquet", dataset_name="wheat")
    table.remove_dataset("wheat", dry_run=True)

report = Predictions.merge_stores(["trial", "other"], "merged")
```

`export_run(run_id, path)` writes the history of a run as YAML, and
`export_pipeline_config(pipeline_id, path)` its recipe as JSON.

`merge_stores` copies complete runs with their scores and models. Two rows
with the same dataset, recipe, model, fold and partition are in conflict.
`on_conflict` keeps the better validation score (`"keep_best"`), the row of
the target (`"keep_existing"`) or the incoming row (`"overwrite"`).

## Retention and transport

Choose fitted state retention at training time with `save_artifacts`.
For a supported retained Python chain, `WorkspaceStore.export_chain(chain_id,
"model.n4a")` copies the verified archive without executing it.
`export_run_archive(run_id, "run.n4a")` copies the archive of a whole run. It
needs the ID of a run: for a group, the error names the runs of the group.
Opening the archive or project for trusted replay requires a compatible runtime
and publisher trust. Core `backup` copies a verified project to a directory.
Core `open_workspace(path).export(destination)` writes a whole-project
`.n4w`; `nirs4all_core.import_workspace(archive, destination)` restores it to
a fresh directory. See the [workspace introduction](../concepts/workspace_intro.md)
for examples.

### Removal

`WorkspaceStore.delete_run(run_id)` removes a run, or a closed group with its
runs, and returns the number of removed rows. `Predictions.remove_dataset(name)`
removes the predictions of a dataset, `remove_bottom(fraction)` the worst ones
and `WorkspaceStore.delete_prediction(prediction_id)` a single one. With
`dry_run=True`, the two calls of `Predictions` report what they would
remove and remove nothing. A calibration,
robustness report or tuning result that names what you remove is no longer listed
or loaded, but its record stays in the project and in its backups. The files stay in the project for
readers that are still open, so the disk space is not freed. A Core `backup` copies only the
files that the project still uses:

```python
from nirs4all_core import native_workspace

native_workspace("trial", "backup", read_only=True, destination="trial-small")
```

The lower-level `nirs4all_core.native_workspace(path, "remove_run", ...)`
operation accepts an exact Core `run_id`, `workspace_id` and
`expected_revision`. It removes that run from the active catalog, reserves
its ID, and retains immutable objects for earlier readers. It does not
reclaim object-store disk space. SDK ranking and query operations leave the
project unchanged.

## See Also

- [Workspace architecture and profiles](workspace.md)
- [Public SDK interfaces](public_interfaces.md)
- [Pipeline syntax](pipeline_syntax.md)

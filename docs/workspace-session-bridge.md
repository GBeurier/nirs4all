# Open a Core workspace and replay a retained model

A Core workspace is a native project directory. Opening a workspace verifies
its referenced objects and pins its `workspace_id` and catalog revision.
Later handle operations require both values at that directory. Reopen after
a catalog update. Pack and restore carry the same identity and revision to
another directory. Use one writable copy per identity and keep concurrent
collaboration within that directory.

Workspace inspection reads native metadata and retained results. Prediction is
an explicit operation that uses a compatible Methods library to replay
admitted fitted models. A score-only experiment still offers data access.
Host-owned fitted objects need their own runtime and trust policy. Core
exchanges native projects and does not convert an older SDK workspace.

## Python

Use a native closed experiment as input to `save_workspace`, or open a
project that Core has already created.

```python
from nirs4all import import_workspace, open_workspace, save_workspace

with save_workspace([experiment], "project", cli=core_cli) as project:
    run_id = project.runs()[0]["run_id"]
    rows = project.query_predictions(run_id)
    session = project.session(run_id, methods_library_path=methods_library)
    prediction = session.predict(X, sample_ids=sample_ids)
    project.export("project.n4w")

with import_workspace("project.n4w", "restored", cli=core_cli) as restored:
    assert restored.query_predictions(run_id) == rows

with open_workspace("restored", cli=core_cli) as reopened:
    print(reopened.runs())
    for record in reopened.records("example.study.v1", limit=20):
        assert reopened.record(record["profile"], record["record_id"]) == record
```

`create_workspace(path)`, `open_workspace(path)`, `save_workspace(experiments, destination)` and
`import_workspace(archive, destination)` accept optional `cli=`.
Set `N4M_LIBRARY_PATH` or pass `methods_library_path=` when creating a
prediction session. Supply a complete numeric matrix in the retained
model's feature order and explicit sample IDs in row order.

`query_predictions(run_id)` returns a list of the native owner's result
rows. Use `sample_ids` and `target_names` for identity. Each row carries
flattened `y_pred`, `y_true` and `y_proba` arrays. Use the paired
`y_pred_shape`, `y_true_shape` and `y_proba_shape` fields to recover their
original rank and dimensions. For example, 12 single-target values may
carry shape `[12, 1]`. The row also retains fold, variant, partition and
scoring metadata.

`score_summaries(run_id)` requests `query_score_summaries` from Core for a
linked DAG experiment. Each result identifies one variant, producer and
output port. The `fold_mean` basis averages each partition's measured metrics
across concrete folds. A `macro` summary preserves the original validation
report for fold-local target definitions. With no CV metrics the basis is
`none`. REFIT measurements appear in `final_scores`. These descriptive
scores never determine the winner. Unlinked experiments refuse this query.
The R call `nirs4all_workspace(workspace, "query_score_summaries", run_id = run_id)` and the
MATLAB/Octave call `nirs4all.workspace(path, 'query_score_summaries', 'run_id', run_id)` make the same read.

`record(profile, record_id)` returns a verified envelope or `None`.
`records(profile, offset=0, limit=None)` reads the newest records first.
The `payload_json` field preserves the host's UTF-8 text, including large
integers. Inspection leaves opaque host models unloaded.

A session's `predict` returns a dictionary with `y_pred` as rows, `shape` as
`[sample_count, target_width]`, ordered `sample_ids`, `model_name`,
`metadata` and `intervals`. For calibrated state, each interval entry
contains a numeric `coverage` and a matrix of `cells` in sample and target
order. A `finite` cell carries `lower` and `upper`. An `unbounded` cell
omits both bounds. Point-only predictions return an empty list. Prediction
retains input order and does not fit the model.

## R and MATLAB/Octave

Use the runtime's direct client for `nirs4all-core-archive`. Set
`NIRS4ALL_CORE_CLI` to select the executable and `N4M_LIBRARY_PATH` for
prediction. These clients can inspect and export a project without loading
a Methods runtime.

```r
workspace <- nirs4all_open_workspace("project")
run_id <- nirs4all_workspace(workspace, "find_runs")[[1L]]$run_id
rows <- nirs4all_workspace(workspace, "query_predictions", run_ids = I(run_id), limit = 100L)
prediction <- nirs4all_workspace(workspace, "predict_matrix", run_id = run_id,
                                 x = unname(X), sample_ids = sample_ids)
nirs4all_workspace(workspace, "pack", destination = "project.n4w")
```

```matlab
space = nirs4all.open_workspace('project');
runs = nirs4all.workspace(space, 'find_runs', 'read_only', true);
model = nirs4all.model(space, runs(1).run_id);
prediction = nirs4all.predict(model, X, 'sample_ids', sample_ids);
nirs4all.workspace(space, 'pack', 'destination', 'project.n4w');
```

Restore into a new directory with `nirs4all_import_workspace` or
`nirs4all.import_workspace`.
The direct clients use the same [native workspace CLI contract](native_workspace.md)
for catalog reads, matrix replay and pack/unpack. The local R qualification
exercised query, fitted prediction, archive round-trip, Unicode paths and
stale/replaced workspace refusal. Core's MATLAB binding shares the Octave
implementation. Licensed MATLAB requires separate runtime qualification.

See [workspace and browser transport](WORKSPACE_BROWSER_TRANSPORT.md) for
the archive layout and browser validation. Browser inspection uses snapshot
bytes and needs no live project directory or SQLite reader.

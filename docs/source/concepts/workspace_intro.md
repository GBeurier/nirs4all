# Workspace Introduction

A workspace is a native Core project directory for training runs, measured
scores, predictions and retained fitted state. You can reopen it after training
to inspect the evidence, copy a supported fitted archive, or replay a retained
fit on a compatible host.

## Choose a workspace

Pass `workspace_path=` to `nirs4all.run()` to select the project explicitly. For
runs that need a workspace and omit that argument, the SDK uses the active
workspace set by `nirs4all.workspace.set_active_workspace()`, then
`NIRS4ALL_WORKSPACE`, then `./workspace`.

Initialize and inspect a project with:

```bash
nirs4all workspace init trial
nirs4all workspace inspect trial
nirs4all workspace list-runs --workspace trial
```

The Core project stores its catalog in `catalog.sqlite` and immutable,
content-addressed payloads under `objects/`. Use the SDK and Core APIs to read
the catalog. Each read-only handle pins the workspace identity and revision at
that directory. If another writer commits, close the stale handle and reopen
it before reading again.

## Publish and inspect a run

This example trains a Ridge model with three validation folds and a separate
held-out partition. Retention makes the selected Python fit available after
the result closes.

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.workspace.store import WorkspaceStore

x = np.random.default_rng(42).normal(size=(30, 4)).astype(np.float32)
y = (2 * x[:, 0] + np.sin(x[:, 1])).astype(np.float32)

with nirs4all.run(
    [KFold(3), Ridge()],
    (x, y, {"train": 24}),
    engine="dag-ml",
    workspace_path="trial",
    save_artifacts=True,
    save_charts=False,
    verbose=0,
) as result:
    chain_id = result.best["chain_id"]

with WorkspaceStore.open_readonly("trial") as workspace:
    ranked = workspace.query_top_chains(metric="rmse", n=10)
    outputs = workspace.get_chain_predictions(chain_id, partition="test", fold_id="final")
```

The ranking uses recorded validation selection evidence. A row can expose a
descriptive mean of fold validation scores separately from the selection
score. Held-out scores describe generalization and do not choose a winner.
Filter to a single compatible dataset, validation cohort and metric when
comparing runs. See the [storage reference](../reference/storage.md) for
prediction lookup and typed label access.

After publishing a run, the CLI can show the same ranked chains and list
descriptive prediction rows:

```bash
nirs4all workspace query-best --workspace trial --evaluation-metric rmse -n 10
nirs4all workspace filter --workspace trial
```

## Retain, export and replay

Use `save_artifacts=False` for report-only publication where supported. Choose
`save_artifacts=True` to retain a supported fitted closure. Retained Python
chains and report-only outputs can both be inspected without loading model
state. Only a chain with replayable fitted state can export that state:

```python
with WorkspaceStore.open_readonly("trial") as workspace:
    workspace.export_chain(chain_id, "ridge.n4a")

prediction = nirs4all.predict(
    chain_id=chain_id,
    data=x[24:],
    workspace_path="trial",
    trust_host_state=True,
    verbose=0,
)
```

Set `trust_host_state=True` only for a trusted Python publisher. Replay loads
the recorded fitted state and may execute Python code. A Core reader can
inspect or copy a verified archive without hydrating that state.

## Back up a project

Use Core's read-only backup for a consistent directory copy, or export a
whole-project `.n4w` archive for transport.

```python
from nirs4all_core import import_workspace, native_workspace, open_workspace

native_workspace("trial", "backup", read_only=True, destination="trial-backup")
with open_workspace("trial") as workspace:
    workspace.export("trial.n4w")
with import_workspace("trial.n4w", "trial-restored") as restored:
    restored_runs = restored.runs()
```

Core also provides explicit run removal by workspace identity, revision and
run ID. It unlists that run from the active project and reserves its ID.
See [Core run removal](../reference/storage.md#core-run-removal) for the
operation's scope.

## Next steps

- [Pipeline workflow](pipeline_workflow.md)
- [Native workspaces and retained fits](../reference/workspace.md)
- [Storage API reference](../reference/storage.md)

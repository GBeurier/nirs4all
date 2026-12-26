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
nirs4all workspace-create --workspace trial
nirs4all workspace-inspect --workspace trial
nirs4all workspace-runs --workspace trial
```

The Core project stores its catalog in `catalog.sqlite` and immutable,
content-addressed payloads under `objects/`. Use the SDK and Core APIs to read
the catalog. Each read-only handle reads the revision that was current when it
was opened. If another process stores a run, open a new handle to see it.

## Publish and inspect a run

This example trains a Ridge model with three validation folds and a separate
held-out partition.

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.workspace import open_workspace

x = np.random.default_rng(42).normal(size=(30, 4)).astype(np.float32)
y = (2 * x[:, 0] + np.sin(x[:, 1])).astype(np.float32)

nirs4all.run([KFold(3), Ridge()], (x, y, {"train": 24}), name="ridge", workspace_path="trial", save_charts=False, verbose=0)

with open_workspace("trial") as workspace:
    for run in workspace.find_runs():
        print(run["name"], run["status"], run["completed_at"])
    ranked = workspace.predictions().top(10)
```

The ranking uses validation scores. Held-out scores describe generalization and
do not choose a winner. Compare runs on one dataset and one metric. See the
[workspace reference](../reference/storage.md) for every method.

After a run, the command line ranks the models and lists the predictions:

```bash
nirs4all workspace-best --workspace trial --metric rmse --count 10
nirs4all workspace-predictions --workspace trial
```

## Export and predict

A stored run keeps its final model. Write it to a `.n4a` file, then predict:

```python
with open_workspace("trial") as workspace:
    workspace.export_model(ranked[0]["run_id"], "ridge.n4a")

prediction = nirs4all.predict("ridge.n4a", x[24:])
```

A model of scikit-learn or Torch is a Python object, and loading it can run code:
open only files that you trust.

## Back up a project

Use Core's read-only backup for a consistent directory copy, or export a
whole-project `.n4w` archive for transport.

```python
from nirs4all.workspace import import_workspace, open_workspace

with open_workspace("trial") as workspace:
    workspace.backup("trial-backup")
    workspace.export("trial.n4w")
with import_workspace("trial.n4w", "trial-restored") as restored:
    restored_runs = restored.runs()
```

`remove_run(run_id)` removes a run, and `merge(path)` copies the runs of another
workspace. See [Merge, remove, copy](../reference/storage.md#merge-remove-copy).

## Next steps

- [Pipeline workflow](pipeline_workflow.md)
- [Native workspaces and retained fits](../reference/workspace.md)
- [Workspace API reference](../reference/storage.md)

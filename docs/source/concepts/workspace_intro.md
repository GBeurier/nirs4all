# Workspace Introduction

A workspace is a folder that keeps your runs: their scores, their predictions and their final models. You open it later to
read them, to compare several runs, or to predict with a model.

## Choose a workspace

Pass `workspace_path=` to `nirs4all.run()` to select the project explicitly. For
runs that need a workspace and omit that argument, the SDK reads
`NIRS4ALL_WORKSPACE` each time and defaults to `./workspace`.
`nirs4all.set_active_workspace(path)` sets that variable for the process and its children.

Initialize and inspect a project with:

```bash
nirs4all create_workspace --workspace trial
nirs4all workspace-inspect --workspace trial
nirs4all workspace-runs --workspace trial
```

Do not edit the files of this folder: `open_workspace` reads them, in every language. If another program stores a run while the
workspace is open, open it again to see this run.

## Keep a run and read it

This example trains a Ridge model with three validation folds and a separate
held-out partition.

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all import open_workspace

x = np.random.default_rng(42).normal(size=(30, 4)).astype(np.float32)
y = (2 * x[:, 0] + np.sin(x[:, 1])).astype(np.float32)

nirs4all.run([KFold(3), Ridge()], (x, y, {"train": 24}), name="ridge", workspace_path="trial", save_charts=False, verbose=0)

with open_workspace("trial") as workspace:
    stored = workspace.results()                        # all the runs, as one result
    print(stored.runs)                                  # one line for each run
    print(stored.models.top(10).table())                # the ten best models
```

`workspace.results` takes conditions, such as `dataset="corn"` or `started={"min": "2027-01-01"}`, and gives the same object as
`nirs4all.run`. The ranking uses the cross-validation. With several datasets, write `top(10, each="dataset")`: two errors with
different units have no common order. See the [workspace reference](../reference/storage.md) for every method.

The command line lists the runs, with the best model of each:

```bash
nirs4all workspace-runs --workspace trial --order best
```

## Export and predict

A stored run keeps its final model. Write it to a `.n4a` file, then predict:

```python
with open_workspace("trial") as workspace:
    workspace.results().models.top(1)[0].export("ridge.n4a")

prediction = nirs4all.predict("ridge.n4a", x[24:])
```

A model of scikit-learn or Torch is a Python object, and loading it can run code:
open only files that you trust.

## Back up a project

`backup` copies the folder, and `export` writes it in one `.n4w` file for another computer.

```python
from nirs4all import import_workspace, open_workspace

with open_workspace("trial") as workspace:
    workspace.backup("trial-backup")
    workspace.export("trial.n4w")
with import_workspace("trial.n4w", "trial-restored") as restored:
    restored_runs = restored.results().runs
```

`remove_run(run_id)` removes a run, and `merge(path)` copies the runs of another
workspace. See [Merge, remove, copy](../reference/storage.md#merge-remove-copy).

## Next steps

- [Pipeline workflow](pipeline_workflow.md)
- [Workspace reference](../reference/storage.md)

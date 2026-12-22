# Move from 1.10 to 1.11 (Python)

This page is for people who used the Python SDK 1.10.0 and install 1.11.
Each entry says what you see, why, and what to write now. The examples run in
order, in one session and one empty directory.

:::{note}
Version 1.11 is not released yet. This page describes the code that will become
that release.
:::

## Before you upgrade

1. Keep a copy of the environment that runs 1.10.0. Version 1.11 does not read
   1.10 workspaces.
2. In that environment, export the models you still need with
   `result.export("model.n4a")`, or with `WorkspaceStore.export_chain` for a
   model that is already stored.

What to check first:

| You have | Go to |
| --- | --- |
| A project directory with `store.sqlite` | [Old workspaces](#old-workspaces) |
| Regression on integer targets, such as whole percent, days or grades | [Regression on integer targets](#regression-on-integer-targets) |
| Regression targets written as text, or with cells such as `<LOD` | [Regression targets written as text](#regression-targets-written-as-text) |
| Scores that moved in the seventh decimal, or a tree model that moved more | [Regression targets keep their full precision](#regression-targets-keep-their-full-precision) |
| A comparison of models without cross-validation | [No winner without validation](#no-winner-without-validation) |
| `val_x` or `validation_x` in your data | [Validation data is used for selection](#validation-data-is-used-for-selection) |
| A random search with `random_state` | [Seeded random search](#seeded-random-search) |
| Code that predicts from a workspace | [Reopened models need your trust](#reopened-models-need-your-trust) |

The examples share these data:

```python
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all

rng = np.random.default_rng(0)
X = rng.normal(size=(60, 8))
y = 2 * X[:, 0] + X[:, 3] + 0.1 + rng.normal(0, 0.3, 60)
data = {"train_x": X[:48], "train_y": y[:48], "test_x": X[48:], "test_y": y[48:]}
quiet = {"verbose": 0, "save_charts": False}
```

## Results that change

### Regression on integer targets

**What you see.** Predictions, scores and `y_true` of a regression are on another
scale. They are now in the unit of your targets.

**Why.** Version 1.10.0 read integer targets with 2 to 100 distinct values as class
labels when the dataset had no declared task. It did the same with a few distinct
decimals between 0 and 1. It numbered the labels 0, 1, 2... and
trained regressors on these numbers. A moisture of 28, 40 and 29 % became 7, 18 and
8. Version 1.11 gives a regressor the measured values. The results do not change if
your targets already are 0, 1, 2..., if you declared `task_type="regression"`, or if
the model is a classifier.

**What to write now.** Keep the recipe and train again. Do not compare the new scores
with the old ones. To recognize an old run, look at `y_true` in its predictions: it
holds 0, 1, 2... instead of your values. A model or `.n4a` file trained by 1.10.0 on
such targets keeps predicting label numbers. The file does not record which numbers it
learned, so version 1.11 cannot warn you when you load it.

```python
moisture = np.round(30 + 5 * X[:, 0]).astype(int)
whole = {"train_x": X[:48], "train_y": moisture[:48], "test_x": X[48:], "test_y": moisture[48:]}
with nirs4all.run([KFold(3), Ridge()], whole, workspace_path="moisture", **quiet) as result:
    row = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)[0]
assert np.array_equal(np.ravel(row["y_true"]), moisture[48:])
```

### Regression targets written as text

**What you see.** Predictions and scores of a regression are on another scale, or a
warning says that target cells are not numbers.

**Why.** Version 1.10.0 sorted targets given as text and trained regressors on their
ranks, when the dataset had no declared task. This happened with arrays of strings,
with object arrays that hold `None`, and with files where one cell is no number, such
as `<LOD`, `n.d.` or `1,234.5`. Version 1.11 reads the numbers. A cell that is no number
is a missing target: its row takes no part in the fits and scores, and the final model
predicts it.

**What to write now.** Read the warning and correct the cells it names. Write a decimal
point and no thousands separator. Then train again: a model or `.n4a` file trained by
1.10.0 on such targets keeps predicting ranks. To stop at such a cell in a file, set
`"na_policy": "abort"`.

```python
written = np.round(y, 3).astype(str)
as_text = {"train_x": X[:48], "train_y": written[:48], "test_x": X[48:], "test_y": written[48:]}
with nirs4all.run([KFold(3), Ridge()], as_text, workspace_path="as_text", **quiet) as result:
    row = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)[0]
assert np.array_equal(np.ravel(row["y_true"]), np.round(y[48:], 3))
```

### Regression targets keep their full precision

**What you see.** Scores of linear and PLS models differ from 1.10.0 by about
one part in 10 million. Tree models can differ by several percent on a small
dataset.

**Why.** Version 1.10.0 rounded regression targets to 32-bit floats before the
fit. Version 1.11 fits and scores the 64-bit values you give. The rounding
changes linear models very little. A tree compares candidate splits, so a tiny
difference in the target can choose another split and then another tree. Spectra
from NumPy arrays are still converted to 32-bit floats, as in 1.10.0.

**What to write now.** Nothing. To check that an old result differs only for this
reason, round the targets yourself:

```python
rounded = dict(
    data,
    train_y=data["train_y"].astype(np.float32).astype(np.float64),
    test_y=data["test_y"].astype(np.float32).astype(np.float64),
)
forest = [KFold(3), RandomForestRegressor(n_estimators=5, random_state=0)]
with nirs4all.run(forest, data, workspace_path="forest", **quiet) as exact:
    print("1.11:", exact.final_score)
with nirs4all.run(forest, rounded, workspace_path="forest", **quiet) as as_before:
    print("targets rounded as in 1.10.0:", as_before.final_score)

direct = RandomForestRegressor(n_estimators=5, random_state=0).fit(X[:48], y[:48])
direct_rmse = np.sqrt(np.mean((direct.predict(X[48:]) - y[48:]) ** 2))
assert np.isclose(exact.final_score, direct_rmse, rtol=1e-12)
```

### No winner without validation

**What you see.** You compare several models without a splitter. `result.best`
is empty, `result.best_score` is `nan`, and `result.export()` raises
`ValueError: Cannot identify the source run for this batch export`.

**Why.** Version 1.10.0 ranked these models on the test rows. Changing only the
test targets could then change the best model, so the test score was no longer an
independent measure. Version 1.11 never uses test targets to choose.

**What to write now.** Add a splitter, or [declare validation data](#validation-data-is-used-for-selection).
If you choose the model yourself, name it at export:

```python
models = [
    {"model": Ridge(alpha=1.0), "name": "light"},
    {"model": Ridge(alpha=100.0), "name": "strong"},
]
with nirs4all.run(models, data, workspace_path="compare", **quiet) as result:
    assert not result.best
    rows = result.predictions.filter_predictions(partition="test", fold_id="final")
    chosen = next(row for row in rows if row["model_name"] == "light")
    result.export("light.n4a", source=chosen)

with nirs4all.run([KFold(3), *models], data, workspace_path="compare", **quiet) as result:
    print(result.best["model_name"], result.cv_best_score)
```

A single model without a splitter still works. It is fitted once on all training
rows. When a recipe declares several models one after the other, the last one is
the output, and the evaluation record says `selection="declared_terminal"`.

### Validation data is used for selection

**What you see.** `val_x` and `val_y` (or `validation_x` and `validation_y`) now
give a validation score in `cv_best_score`. The selected model can differ. Data
with `val_x` but no `test_x` no longer has a test score.

**Why.** Version 1.10.0 treated these rows as test rows. They are now a real
holdout. Candidates are fitted on the training rows, compared on the validation
rows, and the winner is fitted again on the training rows only.

**What to write now.** Use `val_x` for the rows that choose, and `test_x` for the
rows that only measure. If your `val_x` meant "test", rename it.

```python
holdout = {
    "train_x": X[:36], "train_y": y[:36],
    "val_x": X[36:48], "val_y": y[36:48],
    "test_x": X[48:], "test_y": y[48:],
}
sweep = [{"model": Ridge, "_grid_": {"alpha": [1.0, 100.0]}}]
with nirs4all.run(sweep, holdout, workspace_path="holdout", **quiet) as result:
    print("validation:", result.cv_best_score, "test:", result.final_score)

candidate = Ridge(alpha=1.0).fit(X[:36], y[:36])
validation_rmse = np.sqrt(np.mean((candidate.predict(X[36:48]) - y[36:48]) ** 2))
assert np.isclose(result.cv_best_score, validation_rmse, rtol=1e-6)
```

A splitter and declared validation data cannot be combined. The run stops with
`A declared validation partition cannot be combined with a second outer splitter`.
In a tuple dataset, once you give `val`, name the test rows too:
`(X, y, {"train": 36, "val": list(range(36, 48)), "test": list(range(48, 60))})`.
See {doc}`/user_guide/data/loading_data`.

### Seeded random search

**What you see.** A `_sample_` or weighted `_or_` search with `random_state` runs
other parameter values than in 1.10.0. Two runs with the same seed now agree.

**Why.** Version 1.10.0 did not pass `random_state` to these generators when it
ran the pipeline, so the values changed from one run to the next.

**What to write now.** Keep `random_state`. A `_seed_` inside a generator still has
priority over it.

```python
search = [
    KFold(3),
    {"_sample_": {"distribution": "uniform", "from": 0, "to": 1, "num": 2},
     "param": "alpha", "model": Ridge},
]
scores = []
for _ in range(2):
    with nirs4all.run(search, data, workspace_path="search", random_state=42, **quiet) as result:
        scores.append(result.cv_best_score)
assert scores[0] == scores[1]
```

### More test predictions per fold

**What you see.** Runs whose final model is a Methods recipe step, such as
`n4m:models.regularized.ridge`, store more prediction rows. Each fold model now has
its own predictions on the test rows, also with `refit=False`. Runs with
scikit-learn models already had them.

**Why.** Fold models were already fitted. Their test predictions were lost on
these routes. The cross-validation score does not change.

**What to write now.** Do not count rows to find the final model. Filter by
`fold_id`:

```python
with nirs4all.run([KFold(3), Ridge()], data, workspace_path="folds", refit=False, **quiet) as result:
    per_fold = result.predictions.filter_predictions(partition="test", load_arrays=True)
print(sorted(row["fold_id"] for row in per_fold))  # folds, then their averages
```

With `refit=True`, the final model has `fold_id="final"`.

### Data augmentation

**What you see.** Scores of some runs with synthetic spectra change.

**Why.** Four errors of version 1.10.0 are corrected:

| Your recipe or code | In 1.10.0 | In 1.11 |
| --- | --- | --- |
| `sample_augmentation` with an `n4m` augmenter and no seed | Every spectrum got the same random change. | Each spectrum gets its own. The seeds are in `result.per_dataset[name]["augmentation_seeds"]`. |
| `n4m` spline Y perturbations with `variation_scope="batch"` | The size of the change depended on the validation rows of the fold. | It is drawn inside each training fold. |
| An augmenter that learns from data in its `fit` | It also learned from the synthetic rows it had just made. | It learns from the original rows only. |
| `dataset.augment_samples(data, ["raw"], ...)` | `data` was ignored. Each synthetic row was a copy of its original. | The values you give are stored. |

**What to write now.** Run these analyses again. A run with a seed on an `n4m`
augmenter keeps its values.

### Folds, groups and tuning

**What you see.** Scores of some runs with groups, replicates, tuning or branches
change. Several scores of 1.10.0 were too good.

**Why.** Version 1.10.0 let related rows, or test targets, reach a fit in these cases:

| Your recipe | In 1.10.0 | In 1.11 |
| --- | --- | --- |
| `finetune_params` on data with replicates or groups | A parameter could be validated on replicates of its own training samples. | The inner folds keep replicates and groups together. |
| `ResidualModel` on data with replicates | Its inner folds separated the replicates of one sample. | They stay together. |
| `fit_on_all: True` on a step that reads the targets | The step of the final model was fitted with the test targets. | It is fitted on the training rows only. |
| An unseeded shuffling splitter with `_or_` or `_range_` | Each candidate had its own folds. The scores also compared the folds. | All candidates of a run share the same folds. |
| A model between a branch and `{"merge": "features"}` | The model after the merge was fitted on each branch alone. | It is fitted once, on the merged features. |
| Several targets with a supervised step, and `sample_augmentation` or `fit_on_all` | The step received the first target only. | It receives all of them. |
| Several targets and an `aggregate` column | The `_agg` rows repeated the scores of the measurements. | Each target is aggregated per sample, then scored. |
| `group_by` on a column with empty cells | All rows with an empty cell made one group. | Each of these rows is a group of its own. |

**What to write now.** Keep the recipe and run these analyses again. Compare scores
only between runs of the same version.

### Conformal intervals

**What you see.** A calculation with very large numbers raises an error instead of
returning an interval with one infinite side. A grouped calibration that was edited
by hand is refused on reload.

**Why.** An overflow is not a valid limit. For groups, version 1.10.0 checked only
the total number of scores, so the scores of one group could be stored under the
name of another. Calibrations that you did not edit still load.

**What to write now.** Check the units of the values, or calibrate again from the
original observations.

## Workspaces

### Old workspaces

**What you see.** `UnsupportedWorkspace: ... SDK SQLite workspaces are
unsupported. Choose a new Core project.`

**Why.** Results are now stored in a Core project, which the Python, R,
MATLAB/Octave and JavaScript SDKs can read. The SQLite store of 1.10.0 is no
longer opened, and there is no converter. A project made with
`nirs4all workspace copy-v5` in 1.10.0 is refused too. The SDK does not change or
delete the old directory.

The default directory is `./workspace`, or the value of `NIRS4ALL_WORKSPACE`. If
your scripts used the default in 1.10.0, the first run in the same directory is
refused.

**What to write now.** Choose a new directory for new runs:

```python
import sqlite3

from nirs4all.workspace.compat import UnsupportedWorkspace, inspect_workspace_format

old = Path("old-workspace")  # stands for a directory written by 1.10.0
old.mkdir()
sqlite3.connect(old / "store.sqlite").close()
print(inspect_workspace_format(old).supported)
try:
    nirs4all.run([KFold(3), Ridge()], data, workspace_path=old, **quiet)
except UnsupportedWorkspace as error:
    print(error)

with nirs4all.run([KFold(3), StandardScaler(), Ridge()], data, workspace_path="project", **quiet) as result:
    result.export("model.n4a")
```

`nirs4all workspace inspect PATH` gives the same information in a terminal.

To consult old results or export an old model, open the old directory with the
1.10.0 environment. An archive exported there can be used in 1.11 to predict and
to retrain.

### Reopened models need your trust

**What you see.** `ValueError: Reopening a Python workspace REFIT requires
trust_host_state=True`.

**Why.** A Python model is stored as serialized Python objects. Loading them can
run code. Reading scores and predictions never loads them. Predicting from a
reopened project does.

**What to write now.** Add `trust_host_state=True` for a project that you or people
you trust have written. While the result of `run()` is still open, it is not
needed.

```python
from nirs4all.workspace.store import WorkspaceStore

with WorkspaceStore.open_readonly("project") as store:
    chain_id = store.query_chain_summaries()["chain_id"][0]
    store.export_chain(chain_id, "stored-model.n4a")

reopened = nirs4all.predict(
    data=X[48:], chain_id=chain_id, workspace_path="project", trust_host_state=True,
)
from_file = nirs4all.predict("model.n4a", X[48:])
np.testing.assert_allclose(reopened.y_pred, from_file.y_pred, rtol=1e-12)
```

`trust_host_state=True` is your statement about the origin of the file. It does
not check anything. Open `.n4a` files with Python models only from sources you
trust too.

You can also retrain or explain a stored model without exporting it:

```python
stored = {"chain_id": chain_id, "workspace_path": "project"}
retrained = nirs4all.retrain(stored, (X, y), verbose=0, trust_host_state=True)
print(retrained.predictions.num_predictions)
```

If you changed the source code of a custom step since the run, the stored model is
refused. Restore that version of the code, or train again.

### A fold model as the source of a prediction

**What you see.** `predict` refuses a prediction row of one fold or of a fold average:
`Selected prediction has no retained workspace REFIT`.

**Why.** Version 1.10.0 accepted the row and answered with the final model, without
saying so.

**What to write now.** Give the row of the final model, with `fold_id` `"final"`, or
use the exported file.

### Code that used the old store

| In 1.10.0 | In 1.11 |
| --- | --- |
| `from nirs4all.pipeline.storage import WorkspaceStore` | The same import works. `nirs4all.workspace.store` is the module that defines it. |
| `store.begin_pipeline`, `save_chain`, `save_prediction`, `save_artifact` | Removed. `nirs4all.run` writes the project. Use `nirs4all.save_workspace_predict_result` for a prediction made elsewhere. |
| `store.replay_chain(chain_id, X)` | `store.replay_chain(chain_id, X, trust_host_state=True)`, or `nirs4all.predict` with the same argument. |
| `store.create_project`, `get_or_create_project`, `update_project`, `delete_project`, `set_run_project` | Removed. Give a text label with `run(..., project="wheat")`. `list_projects`, `get_project` and `get_project_by_name` read these labels. |
| `store.delete_prediction`, `Predictions.flush`, `compact`, `clean_dead_links`, `remove_bottom` | Removed. `store.delete_run` and `Predictions.remove_dataset` remove whole runs and datasets. |
| `Predictions.merge_stores` | The same call. A merged run keeps its name, date, scores and model. A run that you removed from the target cannot be merged into it again. |
| `Predictions.query` | The same call. A statement that writes is an error. Dates in the results of store readers have a time zone (UTC). |
| `store.list_pipelines()["best_val"]` | The same value: the score of all out-of-fold predictions together. |
| `nirs4all workspace convert`, `nirs4all workspace copy-v5` | Removed. There is no conversion. |

`query_top_chains` lists the chains of several datasets together, as before, and
now warns that their raw errors are not comparable. Filter the query to one dataset
before you choose a model.

## Calls that are refused

| Message | Why | What to write now |
| --- | --- | --- |
| `project must be a string run label or None` | `project=` is a label. A path was accepted by the signature but failed later. | `run(..., project="wheat", workspace_path="projects/wheat")` |
| `A declared validation partition cannot be combined with a second outer splitter` | Two definitions of the validation rows. | Keep the splitter or `val_x`, not both. |
| `This workspace run has multiple named outputs. Pass output= to predict.` | The stored run has several final models, for example one per sensor. | Pass `output="output:source_0"`, or the chain ID of the model you want. |

```python
try:
    nirs4all.run([KFold(3), Ridge()], data, project=Path("wheat"), **quiet)
except TypeError as error:
    print(error)
```

## What is new

- **Projects shared between languages.** A project written by Python can be
  opened with Core from Python, R, MATLAB/Octave and Node.js to read scores and
  predictions. A Python model still needs Python to predict.

  ```python
  from nirs4all_core import open_workspace

  with open_workspace("project") as project:
      run_id = project.runs()[0]["run_id"]
      rows = project.query_predictions(run_id)
      print([(row["partition"], row["fold_id"]) for row in rows][-1])
  ```

- **Input spectra kept with the results.** `run(..., retain_inputs=True)` stores the
  input rows, so you can test the robustness of a stored model later. See
  {doc}`/reference/workspace`.
- **One model after several branches.** `{"branch": [[...], [...]]}` followed by a
  model fits that model once per branch and reports each result. Version 1.10.0
  refused this recipe:

  ```python
  from sklearn.decomposition import PCA

  branches = [KFold(3), {"branch": {"scaled": [StandardScaler()], "pca": [PCA(3)]}}, {"model": Ridge()}]
  with nirs4all.run(branches, data, workspace_path="branches", **quiet) as result:
      for row in result.predictions.filter_predictions(partition="test", fold_id="final"):
          print(row["branch_name"], row["test_score"])
  ```

- **Your own steps that use wavelengths.** A `SpectraTransformerMixin` class can have its
  own `fit`. Version 1.10.0 stopped with `requires wavelengths but none were provided`
  unless this `fit` called the one of the base class.
- **Intervals for new samples of a grouped calibration.** Give the group of each new
  row: `nirs4all.predict_calibrated(..., prediction_groups=["instrument-a"])`.
  Version 1.10.0 accepted groups only during the calibration call.
- **Models that keep training spectra.** Kernel, Gaussian process and local PLS store
  training rows in the model file. They run when you accept this in the model step:
  `{"model": model, "allow_training_rows_in_artifact": True}`.
- **Linear models in ONNX.** `nirs4all.export_onnx_linear` writes a fitted
  scikit-learn linear model that JavaScript can apply. See
  {doc}`/reference/public_interfaces`.
- **Row identities on predictions.** `PredictResult.sample_ids` gives the
  identities in the order of `y_pred`.

The [changelog](https://github.com/GBeurier/nirs4all/blob/main/CHANGELOG.md) lists
the other additions.

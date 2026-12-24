# Move from 1.10 to 1.11 (Python)

This page is for people who used the Python SDK 1.10.0 and install 1.11.
Each entry says what you see, why, and what to write now. The examples run in
order, in one session and one empty directory.

:::{note}
Version 1.11 is not released yet. This page describes the code that will become
that release.
:::

## Imports that stop

These imports of 1.10.0 raise an `ImportError` in 1.11. The method is in `n4m`, which is
installed with nirs4all. Replace them first:

| Import of 1.10.0 | Write now |
| --- | --- |
| `from nirs4all.operators.transforms import StandardNormalVariate` | `from n4m import roles`, then `roles.SNV()` |
| `from nirs4all.operators.transforms import SavitzkyGolay` | `from n4m import roles`, then `roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")` |
| `from nirs4all.operators.methods import MethodsPLS` | `from n4m import roles`, then `roles.PLSRegression(scale_x=True)` |
| `from nirs4all.operators.models import AOMPLSRegressor` | `from n4m.model_selection.aom_search import AOMPLSRegressor` |

The error gives the new name and the parameters that keep the method of 1.10.0:

```text
ImportError: nirs4all.operators.transforms.SavitzkyGolay left nirs4all in 1.11. Use
n4m.roles.SavitzkyGolay(window_length=11, polyorder=3, mode='interp').
```

[Classes that moved to n4m](#classes-that-moved-to-n4m) lists the other names.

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
| Any regression: scores that moved in the seventh decimal, or more for a tree model | [Regression targets keep their full precision](#regression-targets-keep-their-full-precision) |
| Regression on integer targets, such as whole percent, days or grades | [Regression on integer targets](#regression-on-integer-targets) |
| Regression targets written as text, or with cells such as `<LOD` | [Regression targets written as text](#regression-targets-written-as-text) |
| A comparison of models without cross-validation | [No winner without validation](#no-winner-without-validation) |
| Code that takes the first row of `result.top()` | [The first row of a ranking](#the-first-row-of-a-ranking) |
| Code that compares `y_pred` of test rows with your own `y` | [Order of the test rows](#order-of-the-test-rows) |
| `finetune_params` on repeated scans | [Tuning on repeated scans](#tuning-on-repeated-scans) |
| Branches with a model before `{"merge": "features"}` | [A model before a feature merge](#a-model-before-a-feature-merge) |
| `by_source` with a choice in several sources | [A choice inside each source](#a-choice-inside-each-source) |
| Groups, replicates, stacks, augmentation, tuning or calibration | [Other changes, by subject](#other-changes-by-subject) |
| `StandardNormalVariate`, `SavitzkyGolay` of nirs4all, or a model whose name starts with `AOM` | [Classes that moved to n4m](#classes-that-moved-to-n4m) |
| `REP`, `RandomSubspacePLS`, `LWPLS`, `SparsePLSDA`, `YOutlierFilter`, `BiPLS`, `SwpaPLS` or `RobustPLS` of `n4m` with default values | [Defaults of n4m that changed](#defaults-of-n4m-that-changed) |
| `finetune_params` with folds | [Folds, groups and replicates](#folds-groups-and-replicates) |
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

Each change below corrects a wrong result of version 1.10.0. Most new values were
checked against a calculation outside the package, with scikit-learn or NumPy. The
numbers in this section come from small examples. They show the kind of
difference, not what you will get.

The first nine sections concern many users. The
[tables](#other-changes-by-subject) after them list the rest by subject.

### Regression targets keep their full precision

**What you see.** Every regression gives slightly other numbers. Linear and PLS models
differ by about one part in 10 million: an RMSE of 0.10563298792 becomes
0.10563298719. Tree models can differ by several percent on a small dataset.

**Why.** Version 1.10.0 rounded regression targets to 32-bit floats before the
fit. Version 1.11 fits and scores the 64-bit values you give. The rounding
changes linear models very little. A tree compares candidate splits, so a tiny
difference in the target can choose another split and then another tree. Spectra
from NumPy arrays are still converted to 32-bit floats, as in 1.10.0.

**What to do.** Nothing in most cases. Train again if your targets need more than
seven digits, such as whole numbers above 16,777,216 or small variations around a
large value: version 1.10.0 lost the last digits. To check that another result
differs only for this reason, round the targets yourself:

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

### Regression on integer targets

**What you see.** Predictions, scores and `y_true` of a regression are on another
scale. They are now in the unit of your targets. In one example with targets from
20 to 35, the cross-validation RMSE was 0.496 and is now 2.481.

**Why.** Version 1.10.0 read integer targets with 2 to 100 distinct values as class
labels when the dataset had no declared task. It did the same with a few distinct
decimals between 0 and 1. It numbered the labels 0, 1, 2... and
trained regressors on these numbers. A moisture of 28, 40 and 29 % became 7, 18 and
8. Version 1.11 gives a regressor the measured values. The results do not change if
your targets already are 0, 1, 2..., if you declared `task_type="regression"`, or if
the model is a classifier.

**What to do.** Keep the recipe and train again. Do not compare the new scores
with the old ones. To recognize an old run, look at `y_true` in its predictions: it
holds 0, 1, 2... instead of your values. A model or `.n4a` file trained by 1.10.0 on
such targets keeps predicting label numbers. The file does not record which numbers it
learned, so version 1.11 cannot warn you when you load it. Conformal intervals
calibrated on such a dataset are wrong too: see [Calibration](#calibration).

```python
moisture = np.round(30 + 5 * X[:, 0]).astype(int)
whole = {"train_x": X[:48], "train_y": moisture[:48], "test_x": X[48:], "test_y": moisture[48:]}
with nirs4all.run([KFold(3), Ridge()], whole, workspace_path="moisture", **quiet) as result:
    row = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)[0]
assert np.array_equal(np.ravel(row["y_true"]), moisture[48:])
```

### Regression targets written as text

**What you see.** Predictions and scores of a regression are on another scale, or a
warning says that target cells are not numbers. The old scores looked better than
the right ones: in one example with 40 samples, the cross-validation RMSE was 11.8
and is now 32.2.

**Why.** Version 1.10.0 sorted targets given as text and trained regressors on their
ranks, when the dataset had no declared task. This happened with arrays of strings,
with object arrays that hold `None`, and with files where one cell is no number, such
as `<LOD`, `n.d.` or `1,234.5`. Version 1.11 reads the numbers. A cell that is no number
is a missing target: its row takes no part in the fits and scores, and the final model
predicts it. A column written entirely as `1,234.5` or `1234,5` is refused.

**What to do.** Read the warning and correct the cells it names. Write a decimal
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

### No winner without validation

**What you see.** You compare several models without a splitter. `result.best`
is empty, `result.best_score` is `nan`, and `result.export()` raises
`ValueError: Cannot identify the source run for this batch export`.

**Why.** Version 1.10.0 chose among these models on the test rows. In one example the
exported model changed from `alpha=0.001` to `alpha=3000` when only the test targets
changed. The test score of such a model is too good, because these rows chose it.
Version 1.11 never uses test targets to choose.

**What to do.** Do not report the old test score as an independent result. Add a
splitter, or [declare validation data](#validation-data-is-used-for-selection), and run
again. If you choose the model yourself, name it at export:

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

If only some pipelines of a list have a splitter, the best model is chosen among
these. A warning names the others, and their scores stay in
`result.top(rank_partition="test")`.

A single model without a splitter still works. It is fitted once on all training
rows. When a recipe declares several models one after the other, the last one is
the output, and the evaluation record says `selection="declared_terminal"`.

### The first row of a ranking

**What you see.** After a cross-validation of several models, `result.top()` gives
the rows in another order.

**Why.** Version 1.10.0 placed the final models by their test score and the other rows
by their validation score. The first row could then be the model with the worst
cross-validation error and the best test score. Version 1.11 orders all rows by their
validation score, also with `rank_metric="r2"` or another metric.

**What to do.** If you took your model from the first row, run
`result.top()` again and compare. `result.best` and `result.top(score_scope="refit")`
already used the validation score. The scores themselves do not change. To look at the
test scores on purpose, use `result.top(rank_partition="test")`.

### Order of the test rows

**What you see.** Test predictions come in the order of your test data.

**Why.** Version 1.10.0 sorted them by the text of their row number, so row 100 came
before row 99. The rows are numbered with the training rows first. The order was
wrong when the numbers of the test rows cross 10, 100, 1000 and so on. This concerns
the test rows of each fold, `avg` and `w_avg` for every model, and the final row of
Methods models such as `PLSQDA`.

**What to do.** Compute again any score or plot for which you compared
`y_pred` with your own `y`. In one example with 40 test rows, that accuracy was 0.45
instead of 0.90. The scores that nirs4all reported were right, and so was a
comparison with the `y_true` of the same row. Code that sorts by `sample_indices`
still works.

```python
rng = np.random.default_rng(1)
X_120 = rng.normal(size=(120, 8))
y_120 = 2 * X_120[:, 0] + rng.normal(0, 0.3, 120)
crossing = {"train_x": X_120[:90], "train_y": y_120[:90], "test_x": X_120[90:], "test_y": y_120[90:]}
with nirs4all.run([KFold(3), Ridge()], crossing, workspace_path="crossing", **quiet) as result:
    row = result.predictions.filter_predictions(partition="test", fold_id="avg", load_arrays=True)[0]
assert list(row["sample_indices"]) == list(range(90, 120))
np.testing.assert_allclose(np.ravel(row["y_true"]), y_120[90:])
```

### Tuning on repeated scans

**What you see.** `finetune_params` chooses other parameters on data with repeated scans
of the same samples.

**Why.** Version 1.10.0 could validate a parameter on scans of samples that were also
in training. In one example with 18 samples and 3 scans each, this happened to all 72
validated scans. It favours models that copy the nearest sample: a nearest-neighbours
model chose 1 neighbour, with a test RMSE of 1.530. With correct folds it
chooses 30, with 0.870. The folds now keep the scans of one sample together, and
also the groups of `group_by`.

**What to do.** Run the tuning again and use the new parameters.

### A model before a feature merge

**What you see.** A recipe with branches, a model, `{"merge": "features"}` and a second
model gives other scores for the second model.

**Why.** Version 1.10.0 fitted the second model on each branch alone. Version 1.11 fits
it once, on the features of all branches. In one example the cross-validation RMSE
changes from 0.700 to 0.489, and the test RMSE from 0.578 to 0.502. The scores of the
model before the merge do not change.

**What to do.** Train again. An exported file of 1.10.0 keeps the old model.

### A choice inside each source

**What you see.** With `by_source`, one model for each source and a choice such as
`_or_` inside a source, another option can be selected for the second source and the
following ones.

**Why.** Version 1.10.0 compared the options on the scores of the first source only. For
the other sources the order of the options decided. In one example,
`[StandardScaler(), Normalizer()]` kept `Normalizer` for the second source, with a
validation RMSE of 3.342. The better option, `StandardScaler`, gives 3.083. Each source
now keeps its own best option. A choice in the first source only does not change.

**What to do.** Run again and train the model of each source again.

### Validation data is used for selection

**What you see.** Data with `val_x`, `val_y` and test rows, in a recipe without a
splitter, now give a validation score in `cv_best_score`. When you compare several
models, the selected one can differ.

**Why.** Version 1.10.0 left these rows out without a message. They are now a real
holdout. Candidates are fitted on the training rows and compared on the validation
rows. The winner is fitted again on the training rows only. The test score of a single
model does not change.

Two cases keep the scores of 1.10.0:

- With a splitter, the folds choose. A warning says that the validation rows are not
  used.
- Without `test_x`, the validation rows measure the model, and their error is in
  `final_score`. If they choose between several models, the winner is the same, but
  its error is only in `cv_best_score`. Rows that made the choice are not a test.

**What to do.** Use `val_x` for the rows that choose, and `test_x` for the
rows that only measure.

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

See {doc}`/user_guide/data/loading_data`.

### Runs without a seed

**What you see.** A run without `random_state` gives the same result each time.
`np.random.seed(...)` before `nirs4all.run` has no effect on it.

**Why.** Such a run now uses seed 0. The archive records the seed, so that
`retrain` can repeat the run. The run leaves the generators of your session as
they were.

**What to do.** To choose the seed, pass it to the run.

```python
# np.random.seed(7) before the run no longer fixes the result.
forest = [KFold(3, shuffle=True), {"model": RandomForestRegressor(20)}]
with nirs4all.run(forest, data, random_state=7, **quiet) as result:
    print(result.cv_best_score)
```

### Seeded random search

**What you see.** A `_sample_` or weighted `_or_` search with `random_state` runs
other parameter values than in 1.10.0. Two runs with the same seed now agree.

**Why.** Version 1.10.0 did not pass `random_state` to these generators when it
ran the pipeline, so the values changed from one run to the next.

**What to do.** Keep `random_state`. A `_seed_` inside a generator still has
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

**What to do.** Do not count rows to find the final model. Filter by
`fold_id`:

```python
with nirs4all.run([KFold(3), Ridge()], data, workspace_path="folds", refit=False, **quiet) as result:
    per_fold = result.predictions.filter_predictions(partition="test", load_arrays=True)
print(sorted(row["fold_id"] for row in per_fold))  # folds, then their averages
```

With `refit=True`, the final model has `fold_id="final"`.

## Other changes, by subject

If one of these rows describes your recipe, run the analysis again. A model or `.n4a`
file trained by 1.10.0 keeps the old behaviour until you train it again. The last
column says so when something else is needed.

### Loading data

| Your data | In 1.10.0 | In 1.11 | What to do |
| --- | --- | --- | --- |
| A CSV or Excel file without a header, declared with `header_unit: none` | The first sample was read as column names and lost. | All samples are read. RMSE of an example with 40 samples: 0.4258 before, 0.4208 now. | Load and train again. |
| `has_header` written as text in a CSV configuration, such as `"false"` | `"false"` was read as true. The first sample was read as column names and lost. | The words are read as they are written. | Load and train again. |
| `key`, `variable`, `sheet_name` or `member` at the root of the configuration | Ignored: the first table of the file was read. | The table you name is read. RMSE of an example: 2.411 on the wrong table, 0.421 on the right one. | Load and train again. |
| `dataset.augment_samples(data, ["raw"], ...)` | `data` was ignored. Each synthetic row was a copy of its original. | The values you give are stored. | Train again. |

### Folds, groups and replicates

| Your recipe | In 1.10.0 | In 1.11 | What to do |
| --- | --- | --- | --- |
| `dataset.set_folds(...)` and no splitter | The folds were ignored. The model was fitted once, without a cross-validation score. | The folds are the cross-validation. | Run again to get the score. |
| `finetune_params` with folds, without `eval_mode` | A trial was ranked by its best single fold. An example chose a constant of 30: mean RMSE 19.7. | It is ranked by the mean of its folds: 10.33, mean RMSE 13.1. | Tune again. `"eval_mode": "best"` gives the old rule, with a warning. |
| `ResidualModel` on data with replicates | Its inner folds separated the replicates of one sample. The scores were too good: 1.41 and 8.20 on targets without any signal. | They stay together: 13.15 and 19.22. | Train again. |
| `group_by` on a numeric column with missing labels (NaN) | Each of these rows was a group of its own, so replicates could be in training and in validation. Error of an example: 9.53. | They form one group, as rows with an empty text cell already did: 11.92. A warning gives their number. With all labels known, the error is 13.50. | Fill in the labels, then run again. |
| An unseeded shuffling splitter with `_or_` or `_range_` | Each candidate had its own folds. The scores also compared the folds. | All candidates of a run share the same folds. | Compare the candidates again. |
| `fit_on_all: True` on a step that reads the targets | The step of the final model was fitted with the test targets. The test RMSE was too good: 0.881 in an example. | It is fitted on the training rows only: 1.106. | Train again. |
| Several targets with a supervised step, and `sample_augmentation` or `fit_on_all` | The step received the first target only. RMSE of an example: 2.28. | It receives all of them: 0.060. | Train again. |

### Branches and stacks

| Your recipe | In 1.10.0 | In 1.11 | What to do |
| --- | --- | --- | --- |
| A transform that learns, such as a scaler, in a `by_metadata` branch, then `{"merge": "concat"}` and a model | The transform learned from all groups together. RMSE of an example with three sites: 2.149. | Each group fits its own transform: 0.437. Row-wise steps such as SNV do not change. | Train again. |
| A model in each `by_metadata` branch, no merge | `cv_best_score` and `best_score` were those of the easiest group: 0.156 and 0.141 in an example. | They cover the rows of all groups: 0.718 and 1.944. The scores of each group stay in `result.predictions`. | Read the scores again. The models do not change. |
| A `by_metadata` branch, and test rows from a group without training rows | These rows were left out of the predictions and scores without a message: 10 of 20 in an example. | The result is the same. A warning gives their number and their group. | Read the warning. The test score covers the other rows only. |
| A transform that learns, such as a scaler, in a `by_filter` or `by_tag` branch | It learned from all training rows. RMSE of an example: 7.609 out of fold, 3.749 on the test rows. | It learns from the training rows of its branch: 24.535 and 2.958. If a fold has no such row, it learns from all training rows, with a warning. Row-wise steps such as SNV do not change. | Train again, and compare with a model without branches: a branch with few rows gives an unstable scaler. |
| A stack with a step after a model in a branch, such as `[A, PCA(3), B]`, then `{"merge": "predictions"}` and a model | A was left out without a message. RMSE of an example: 2.453 out of fold, 1.827 on the test rows. | Every model of the branch is used, in the order of the recipe: 1.551 and 0.910. | Train again. |
| The same branch, then `{"merge": "mean"}` | The scores left A out, but the exported model used it. RMSE of an example: 0.822 out of fold, 0.958 on the test rows. | Scores and exported model use A, B and C: 0.670 and 0.719. | Read the scores again. The exported model does not change. |
| Branches with different `y_processing` | The first scaler was used in every branch. Test RMSE of an example with an SVR: 82.1. | Each branch uses its own: 76.6. | Train again if a model depends on the scale of the target, as an SVR does. |
| `ResidualModel` after `{"merge": "all"}` | It learned from predictions of rows that the branch models already knew. RMSE of an example: 2.249, too good. | It learns from out-of-fold predictions: 3.210. | Train again. |
| `{"merge": "all"}` without a splitter, then a model | The model after the merge had the same defect. | The run is refused and asks for a splitter. | Add a splitter. |
| `MetaModel(use_proba=True)` with three classes or more | The meta-model received the probability of the first class only. Balanced accuracy of an example: 0.533. | It receives all classes: 0.783, as `StackingClassifier` of scikit-learn. Two classes do not change. | Train again. |
| `{"merge": "mean"}` of classifier branches with three classes or more | Class numbers were averaged, so classes 0 and 2 could give class 1. | The run is refused. Two classes keep their scores. | Use `VotingClassifier` of scikit-learn, or `{"merge": "predictions"}` followed by a classifier. |
| `test_aggregation=WEIGHTED_MEAN` with three classes or more, without `use_proba` | Class numbers were averaged. In an example, 169 of 300 test rows had a value that is no class. | The run is refused. | Use `use_proba=True`, `MEAN` or `BEST_FOLD`. |

### Data augmentation

| Your recipe | In 1.10.0 | In 1.11 | What to do |
| --- | --- | --- | --- |
| `sample_augmentation` with an `n4m` augmenter that has no `variation_scope` parameter, such as `LinearDrift` or `LocalClip`, and no seed | Every spectrum got the same random change. | Each spectrum gets its own. The seeds are in `result.per_dataset[name]["augmentation_seeds"]`. Runs with a seed do not change, nor does `GaussianNoise`. | Train again. |
| An augmenter without an axis, such as `GaussianNoise`, before `LinearDrift`, `LocalWarp`, `WavelengthShift` or `InstrumentBroaden` in one step | The second one got channel numbers instead of wavelengths. The slope of a drift was 20 times too small in an example. | Each augmenter gets the wavelengths, in any order. | Train again. |
| `variation_scope="batch"` with `count` above 1, one augmenter in the step | Almost every row got its own draw: 70 different gains for 72 rows. | The rows of one copy share a draw: 3 gains for 3 copies. | Train again. |
| `variation_scope="batch"` with `count` above 1, several augmenters in the step | All copies that one augmenter made of a spectrum were equal: 48 different rows out of 96. | Each copy has its own draw: 96 different rows. | Train again. |
| `spline_y_perturbations` with `variation_scope="batch"` | The size of the change depended on the validation rows of the fold. | It is drawn inside each training fold. | Run again. |
| An augmenter that learns from data in its `fit` | It also learned from the synthetic rows it had just made. | It learns from the original rows only. | Train again. |

### Exclusions after a transform

| Your recipe | In 1.10.0 | In 1.11 | What to do |
| --- | --- | --- | --- |
| `{"exclude": [filter]}` with one `n4m` filter, or `exclude` with `mode`, after a transform such as SNV | The filter judged the spectra before the transform. RMSE of an example: 4.514 out of fold, 1.499 on the test rows. | It judges the transformed spectra, as `{"exclude": filter}` already did: 4.812 and 2.995. | Place `exclude` before the transform to keep the result of 1.10.0. |
| The same step in a recipe with `feature_augmentation`, `concat_transform`, combined transforms (`_cartesian_`, or `_or_` with `pick` or `arrange`) or `finetune_params`, or on several sources | The filter judged the original spectra. | The result is the same. A warning says so. | Nothing. Place `exclude` before the transform, as a list, to have no warning. |
| Several filters in one step, or a filter written in Python, after a transform | They judged the original spectra. | The result is the same. A warning says so. | Write one `exclude` step per `n4m` filter to judge the transformed spectra. |

### Sweeps beside a step

| Your recipe | In 1.10.0 | In 1.11 | What to do |
| --- | --- | --- | --- |
| `_grid_` or `_zip_` beside a step written as `{"class": ...}`, or beside `y_processing` with parameters such as `MinMaxScaler(clip=True)` | The sweep was ignored without a message. RMSE of an example: 40.284. | Each value is trained: 35.898. In a branch before a merge, the recipe is refused. | Train again. |

### Tuning with `run(tuning=...)`

| Your recipe | In 1.10.0 | In 1.11 | What to do |
| --- | --- | --- | --- |
| A regressor on a dataset with integer or text targets | Trials were fitted and scored on label numbers. In an example with text targets, the search chose `alpha=1`. | Trials use the measured values. The search chooses `alpha=0.1`: RMSE 0.578. | Tune again. |
| A `winner` with a `score` | `best_score` was the number you typed: 0.3 in an example. | It is calculated from the predictions of the winner: 0.688. A warning names the difference. | Read `best_score` again. Parameters and predictions do not change. |
| Sample identifiers or groups with a scikit-learn model | Every trial failed, and `best_params` was empty. | The trials run. | Tune again. |

### Scores

| What you read | In 1.10.0 | In 1.11 | What to do |
| --- | --- | --- | --- |
| Training and test scores of the fold models of `SVC(probability=True)` | Computed from the largest probability, which can differ from the prediction of an SVC: 0.667 in an example. | Computed from the predictions, as in scikit-learn: 0.810. The validation scores do not change. | Read the scores again. |
| `step_idx` of a prediction | Always 0. | The position of the model in the recipe, from 1. It stays 0 when the model is one of several choices (`_or_`) or a `MetaModel` after its base models. | Nothing. |
| `_agg` rows with several targets | The scores of single scans, or no score. | Each target is aggregated per sample, then scored. | Read the scores again. |
| `result.top(aggregate=...)` | `aggregate` was ignored. RMSE of an example on 12 scans: 1.796. | The score is per sample: 1.770 on 4 samples. The order of the models can change. | Read the table again. |
| `best_params` of the final row after `_grid_` or `finetune_params` | Empty. | The selected values. | Nothing. |
| `avg_val_score` of a run without folds, from `query_aggregated_predictions(score_scope="final")` or `"all"` | The test error, shown as a validation score. | Empty. `avg_test_score` keeps the value. | Read `avg_test_score`. |
| `eval`, `eval_multi` and `eval_list` on classes with several targets | All targets scored together. In an example with one rare and one frequent target, a constant model had a balanced accuracy of 0.905. | The mean of the scores of the targets: 0.500. Accuracy does not change. | Calculate again. |
| `cv_best_score` of a multimodal cohort with `independent_unit_ids` | Each row counted: 0.873 in an example. | Each unit counts once, as in `best_rmse`: 0.723. `result.best["test_score"]` now counts each row: 1.386, before 1.131. | Do not compare these numbers between the two versions. |
| R2 of a set whose true values are all equal | 0 or 1. | Missing (`nan`). | Nothing. |
| `eval(..., "specificity")` when all true rows are of one class | 0.375 in an example. | 0.75, the right value. | Calculate again. |
| `consistency` and `nmse` of a constant target that is predicted exactly | The answer depended on the number of rows, by rounding. | Always 0 for `consistency` and infinity for `nmse`. | Nothing. |

### Calibration

| Your code | In 1.10.0 | In 1.11 | What to do |
| --- | --- | --- | --- |
| `nirs4all.calibrate` with a dataset of integer or text targets | The errors were measured against label numbers. Half width of the interval in an example: 24.7. | The measured values are used: 1.13. Calibration data given as arrays were right. | Calibrate again. If version 1.10.0 also trained the model on such targets, train it again first. |
| `nirs4all.calibrate` on samples that trained the model, or with `calibration_data=result.best` | The guarantee was `active`. In an example, the 90 % intervals held 36 % of new samples. | The interval is the same. A warning names these samples, and the guarantee is `invalidated`. | Calibrate again on samples that the model has not seen. |
| `run(tuning=..., calibration=...)` with training rows or score rows as `winner` | The guarantee was `active`. In an example, the 90 % intervals held 43 % of new samples. With sample IDs, the run stopped with an error. | The interval is the same. A warning names these samples, and the guarantee is `invalidated`. | Give rows that neither trained the model nor scored the trials as `winner`. |

### Classifiers and explanations

| Your code | In 1.10.0 | In 1.11 | What to do |
| --- | --- | --- | --- |
| `NIRSPipelineClassifier.classes_` with labels such as 10, 20, 30 | `[0, 1, 2]`, although `predict` returned 10, 20, 30. | `[10, 20, 30]`. The order of the probability columns does not change. | Remove your own conversion of these numbers. |
| `predict_proba` of `NIRSPipelineClassifier` for a model without probabilities, such as `LinearSVC` | 0 for every class. | 1 for the predicted class. | Nothing. |
| `explain` for a classifier with text labels, bins, or numbers other than 0, 1, 2... | The values explained the label number of the predicted class. Text labels failed. | They explain the probability of the class you select. Regressors and labels 0, 1, 2... do not change. | Explain again. |
| The spectral SHAP figure, when the last bin does not end on the last channel | The remaining channels were missing. | A shorter last bin shows them. The SHAP values do not change. | Draw the figure again. |
| An AutoGluon classifier | Predictions could be class numbers. | Predictions are your labels. | Remove your own conversion. |
| A network that classifies | Predictions were class numbers 0, 1, 2..., without probabilities. | Predictions are your labels, with the probability of each class. The scores of the folds and of the final model do not change. The average of the folds uses the probabilities instead of a vote. | Remove your own conversion. An exported file of 1.10.0 keeps the numbers: use `retrain`. |
| A PyTorch network that classifies, without `loss` | `MSELoss` on the class number. Balanced accuracy of an example with three classes: 0.524. | `CrossEntropyLoss`: 0.857. One output for two classes uses `BCEWithLogitsLoss`. | Train again from your recipe. `retrain` of a file of 1.10.0 keeps `MSELoss`, with a warning. |
| A PyTorch network with several outputs, but fewer than the classes of the training rows | It was trained, and could never predict the last classes. | The run is refused. Other numbers of outputs run, with a warning when they do not fit the classes. | Give one output per class, or one output for two classes. |
| `SparsePLSRegression` or `SparsePLSDAClassifier` of Methods with `sparsity_lambda` | The option had no effect. | It is applied, as in the R package `spls`. | Train again. |

## Classes that moved to n4m

nirs4all no longer has its own copy of a method that `n4m` has. Import it from `n4m`.
The parameters below are the defaults of 1.10.0: write them to keep the same method.

| Removed name | Methods ID | Write now |
| --- | --- | --- |
| `StandardNormalVariate()` | `n4m:preprocessing.scatter.snv` | `roles.SNV()` |
| `StandardNormalVariate(axis=0)` | none | `StandardScaler()` of scikit-learn is the usual choice. It is another method: it keeps the mean and the deviation of the training rows. |
| `SavitzkyGolay()` | `n4m:preprocessing.derivatives.savitzky_golay` | `roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")` |
| `savgol(spectra)` | `n4m:preprocessing.derivatives.savitzky_golay` | `roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp").fit_transform(spectra)` |
| `MethodsSNV()` | `n4m:preprocessing.scatter.snv` | `roles.SNV()` |
| `IdentityTransformer()` | none | `FunctionTransformer()` of scikit-learn, the same class |
| `MethodsPLS(n_components=k)` | `n4m:models.pls.pls_regression` | `roles.PLSRegression(n_components=k, scale_x=True)` |
| `AOMPLSRegressor`, `POPPLSRegressor` | none | The same classes, imported from `n4m.model_selection.aom_search` |
| `AOMPLSAomlibRegressor` | none | `AOMPLSRegressor` of `n4m.model_selection.aom_search` |
| Other `AOM...`, `POP...` and `FastAOM...` classes, operator banks and operators | see [below](#models-of-the-python-aom-copy) | see below |

`roles` is imported with `from n4m import roles`.

:::{warning}
`n4m.model_selection.AOMPLSRegressor` is another algorithm with the same name.
The class of 1.10.0 is in `n4m.model_selection.aom_search`.
:::

`AOMPLSRegressor`, `POPPLSRegressor` and their roles `AOMPLS` and `POPPLS` have the
defaults of the AOM paper since Methods 1.11: up to 15 components, 5 folds and the
compact bank. In 1.10 they stopped at 3 components, with 3 folds and other operators.
For the results of 1.10, write:

```python
AOMPLSRegressor(
    max_components=3, cv=3,
    operators=[
        "identity", ("detrend_poly", [1]), ("detrend_poly", [2]),
        ("savgol_smooth", [5, 2]), ("savgol_smooth", [7, 2]),
        ("savgol_derivative", [7, 2, 1]), ("savgol_derivative", [11, 2, 2]),
        ("norris_williams", [5, 5, 1]), ("finite_difference", [1]),
    ],
)
```

What is different:

- **The output is always float64.** In 1.10.0 it had the type of the input, and spectra
  are read as float32. Predictions usually move after the fifth digit. They move more
  when the model itself is sensitive to rounding, for example `Ridge` with a very small
  `alpha`.
- **The defaults of `roles.SavitzkyGolay` are those of Methods**: a window of 5, order 2
  and `mode="mirror"`. A recipe that names `n4m:preprocessing.derivatives.savitzky_golay`
  without its window, order or mode gives a warning.
- **A spectrum with a missing value** gives a row of missing values with `roles.SNV`.
  `StandardNormalVariate` refused it.
- `axis` and `copy` do not exist. Call `fit` before `transform`.

```python
from n4m import roles
from sklearn.cross_decomposition import PLSRegression

spectra = 1 + np.cumsum(np.abs(X), axis=1)
smooth = roles.SavitzkyGolay(window_length=5, polyorder=2, mode="interp")
result = nirs4all.run([roles.SNV(), smooth, KFold(3), PLSRegression(2)], (spectra, y), **quiet)
print(result.cv_best_score)
```

A stored recipe (JSON, YAML, dict) of 1.10.0 does not have to be rewritten for
`StandardNormalVariate`, `SNV`, `SavitzkyGolay`, `MethodsSNV`, `IdentityTransformer`,
`AOMPLSRegressor` and `POPPLSRegressor`. It runs as the rewritten recipe, with the
defaults of 1.10.0, and a warning says what to write:

```text
nirs4all.operators.transforms.SavitzkyGolay left nirs4all in 1.11. Use
n4m.roles.SavitzkyGolay(window_length=11, polyorder=3, mode='interp'). This recipe is
read in this way, with the values that it gives.
```

`axis=0` and the other removed names are refused, with the name to write or the sentence
`It has no replacement.` An import of a removed name gives the same text.

An archive of 1.10.0 that holds `StandardNormalVariate`, `SavitzkyGolay`,
`AOMPLSRegressor`, `POPPLSRegressor` or `AOMPLSAomlibRegressor` still predicts, with the
same values. `nirs4all.retrain` writes the new names in the recipe. It refuses
`axis=0` and `AOMPLSAomlibRegressor`.

The recipe in an archive of 1.10.0 leaves out the parameters that had their default.
`nirs4all.retrain` completes it with the defaults of Methods 1.10.0, so it trains the same
method. The same holds for the archive of a sweep, which has a fitted model and no recipe.
A recipe with `finetune_params` keeps the rule of 1.10.0 for its trials, `eval_mode="best"`.
Archives and workspaces of 1.11 hold every parameter of an `n4m` step that has an effect
with its other options.

A recipe file (JSON, YAML) has no version: a parameter that it leaves out has the present
default, as in Python code. Write the value if you need the one of 1.10.

### Defaults of n4m that changed

These methods of `n4m.roles` now have the default of the paper or of the reference
package. Train again if you did not write the parameter, or write the old value. The
errors are medians on simulated datasets, in standard deviations of the target.

| Method | New default | Effect | For the result of 1.10 |
| --- | --- | --- | --- |
| `REP` | `vip_threshold=0.5` | Error of a PLS on the selected wavelengths: 0.40 before, 0.18 now | `vip_threshold=1` |
| `RandomSubspacePLS` | `features_per_subspace=0`: half of the wavelengths | Error: 0.271 before, 0.144 now | `features_per_subspace=10` |
| `LWPLS` | `lambda_in_similarity=1` | Error on a curved response: 0.375 before, 0.317 now. `n_neighbors` has no effect with the new default | `lambda_in_similarity=0` |
| `SparsePLSDA` | `classifier="lda"` | Wrong classes: 27 % before, 14 % now | `classifier="indicator"` |
| `YOutlierFilter` with `method="zscore"` or `"mad"` | `threshold=0`: 3 for `zscore`, 3.5 for `mad` | Ordinary rows removed: 12 % before, 0.1 % now. `method="iqr"` does not change | `threshold=1.5` |
| `BiPLS`, `SwpaPLS` | `n_components=10` | Up to 10 components, before 2 | `n_components=2` |
| `RobustPLS` | `huber_k=0`, `max_irls_iter=30`, `centring="l1_median"` | Error with 10 % of wrong reference values: 0.100 before, 0.075 now | None: the old predictions depended on the order of the rows. `preset="chemometrics_1_4_4"` gives the values of the R package |

### Models of the Python AOM copy

An archive that holds another AOM model is refused:

```text
This archive was exported by nirs4all 1.10.0 and holds AOMRidgePLS. This class belonged
to the Python copy of AOM, which nirs4all no longer has. Train again with
n4m.roles.AOMRidgePLSSuperblock(ridge_space='scores').
```

To predict with that archive, use the version of nirs4all that the message names.

| Class of 1.10.0 | In `n4m.roles` |
| --- | --- |
| `AOMRidgeRegressor` | `AOMRidgeSuperblock`. For another `selection`: `AOMRidgeGlobal`, `AOMRidgeActiveSuperblock` or `AOMRidgeMKLSuperblock` |
| `AOMRidgePLS` | `AOMRidgePLSSuperblock(ridge_space="scores")`, for `block_scaling="none"` |
| `AOMRidgePLSCV` | `AOMRidgePLSSuperblock(ridge_space="scores", block_scaling="none")`, with the grids of components and penalties |
| `AOMMultiKernelRidge` | `AOMRidgeMKLSuperblock(block_scaling="trace")`, for the weights `uniform` and `kta` |
| `AOMKernelizer` | `AOMRidgeMKLSuperblock(block_scaling="trace", weight_strategy="uniform", mkl_top_k=9, return_kernels=True)` |
| `AOMPLSClassifier` | `AOMPLSDA`. `POPPLSClassifier`: `AOMPLSDA(selection="per_component")` |
| `AOMRidgeClassifier` | `AOMRidgeClassifier` |
| `SingleChainPLSRidge`, `HardAOMChainPLSRidge`, `SoftAOMChainPLSRidge` | `AOMChainRidgePLS` with `policy="single"`, `"hard"` or `"soft"` |

`POPPLSClassifier` of earlier versions was wrong: its classifier was trained on one set
of scores and applied to another. Train again with its replacement.

Give the same operators, folds and penalties: the default banks are not the same.
The two classifiers are new implementations, and their results are not those of 1.10.0.
The page of each method in the Methods documentation lists the differences.

Three classes have no equal, but another form has errors as low on average. The errors
were measured on 9 datasets with 3 random splits each. A ratio below 1 means a smaller error
than the class of 1.10.0.

| Class of 1.10.0 | What to write | Error, new / old |
| --- | --- | --- |
| `AOMRidgeBlender` | `roles.AOMRidgeBlender()`, about 60 times faster | 0.99 (0.88 to 1.11) |
| | or the stack below | 0.91 (0.81 to 1.00) |
| `AOMRidgeAutoSelector` | The search below | 0.94 (0.81 to 1.03) |
| `FastAOMPLSRidge`, `FastAOMConfig` | `{"_or_": [None, roles.SNV()]}`, then `roles.AOMPLS()` | 0.89 (0.84 to 0.94) |

```python
import numpy as np
from n4m import roles
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline

penalties = tuple(np.logspace(-6, 4, 21))
folds = KFold(5, shuffle=True, random_state=0)

def ridge(*steps):
    return make_pipeline(*steps, roles.AOMRidgeGlobal(ridge_lambdas=penalties))

def aom_pls():
    return roles.AOMPLS(max_components=10)

# In place of AOMRidgeBlender
stack = [folds, {"model": StackingRegressor(
    [("raw", ridge()), ("snv", ridge(roles.SNV())), ("msc", ridge(roles.MSC())),
     ("asls", ridge(roles.AsLS())), ("aompls", aom_pls())],
    final_estimator=LinearRegression(positive=True), cv=5)}]

# In place of AOMRidgeAutoSelector
search = [folds, {"_or_": [None, roles.SNV(), roles.MSC(), roles.AsLS()]},
          {"model": {"_or_": [roles.AOMRidgeGlobal(ridge_lambdas=penalties),
                              roles.AOMRidgeSuperblock(alphas=penalties), aom_pls()]}}]
```

`roles.AOMRidgeBlender` has the same name as the old class and blends other candidates.
These classes were removed and have no replacement: `AOMMultiBranchMKL`, `AOMLocalRidge`,
`SparseMultiKernelRidge` and the operators with their banks.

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
you trust have written. A row such as `result.best` does not need it in the session
that ran the pipeline, also after `result.close()`.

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

**What you see.** `predict`, `explain` and `retrain` accept a prediction row of one fold
or of a fold average, as before. `predict` and `explain` now warn that the final model of
the same configuration answers.

**Why.** Fold models are not stored. Version 1.10.0 gave the same answer without saying
so. In one example these predictions were 10 to 21 away from those of the fold model.

**What to write now.** Nothing, if you want the final model. Give its row, with `fold_id`
`"final"`, or the exported file, and the warning goes away. A configuration that was not
chosen has no final model. Its rows are refused:
`Selected prediction has no retained workspace REFIT`.

### Code that used the old store

The calls that wrote a workspace piece by piece are retired. So are the calls that maintained
its files. Each one stops with an `AttributeError` that names what to use instead:

```python
with WorkspaceStore.open_readonly("project") as store:
    try:
        store.vacuum()
    except AttributeError as error:
        print(error)
```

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
| `ChainBuilder`, `workspace_store_read_contract`, `workspace_store_results_summary_contract` and `studio_run_detail_http_contract` of `nirs4all.pipeline.storage`, and the JSON files in its `contracts` folder | Removed. They described the tables of the old store. `query_chain_summaries`, `query_top_chains` and `studio_run_detail_http_inputs_v1` read a project. |

`query_top_chains` lists the chains of several datasets together, as before, and
now warns that their raw errors are not comparable. Filter the query to one dataset
before you choose a model. A workspace with several metrics needs one call for each
metric, for example `store.query_top_chains(metric="balanced_accuracy")`: version 1.10.0
sorted them together and could place the worst classifier first.

## Calls that are refused

| Message | Why | What to write now |
| --- | --- | --- |
| `project must be a string run label or None` | `project=` is a label. A path was accepted by the signature but failed later. | `run(..., project="wheat", workspace_path="projects/wheat")` |
| `merge='all' needs a cross-validation splitter` | Without folds, the model after the merge learns from predictions that are too good. | Add a splitter. |
| `TestAggregation.WEIGHTED_MEAN cannot average the class predictions` | Class numbers have no mean when there are three classes or more. | `use_proba=True`, or `MEAN` or `BEST_FOLD`. |
| `One native graph cannot mix classification and regression target domains` | A regressor and a classifier in one `_or_` have no common score, except on two classes. | On three classes or more, a PLS-DA classifier such as `n4m.roles.PLSDA`. Otherwise, two pipelines. |
| `exclude after the last model has no effect on that model` | Version 1.10.0 ignored `{"exclude": filter}` there, but applied `{"exclude": [filter]}` as if it came first. | Place `exclude` before the model. |
| `y_processing after the last model has no effect on that model` | Version 1.10.0 applied it as if it came before the model. | Place `y_processing` before the model. |
| `'count' must be a whole number of at least 0` or `'selection' must be 'random' or 'all'` | `sample_augmentation` read a negative `count` as 0, and any unknown `selection` as `"all"`. | Write one of the accepted values. |
| `No ranking objective for 'bias'` | A bias is best at zero. Version 1.10.0 placed the most negative one first. | Rank by another metric, or pass `ascending=`. |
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

- **Recipes and files that 1.10.0 stopped on.** These now work: `target_column` for a
  file that holds spectra and target, `RangeDiscretizer` on integer targets,
  classifiers with 32-bit probabilities such as `GaussianNB` in a stack, a supervised
  step before a multi-block model of Methods, and prediction with the exported file of
  a stack that uses `aggregate: "proba_mean"`.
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

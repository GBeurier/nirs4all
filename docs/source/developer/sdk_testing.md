# How the SDKs are tested

The Python library shares its numerical and execution code with the R, MATLAB/Octave
and JavaScript SDKs. The tests are shared too. This page explains which part belongs to
this repository and how to add a test here.

The complete description, for all languages, is in the Core documentation:
[How the SDKs are tested](https://github.com/GBeurier/nirs4all-core/blob/main/docs/SDK_TESTING.md).

## Where does my test go?

| You changed or found a problem in | Write the test in |
| --- | --- |
| The numbers of a Methods algorithm | [nirs4all-methods](https://github.com/GBeurier/nirs4all-methods) |
| Folds, out-of-fold predictions, selection, refit | [dag-ml](https://github.com/GBeurier/dag-ml) |
| A behaviour that every language must have | nirs4all-core, as a [shared scenario](https://github.com/GBeurier/nirs4all-core/blob/main/conformance/README.md) |
| A scikit-learn, PyTorch, TensorFlow or JAX model in a pipeline | Here, in `tests/integration/` |
| The Python API: arguments, results, errors, files | Here, in `tests/unit/` or `tests/integration/` |

Add a new test file to one of the selectors described in the
[test README](https://github.com/GBeurier/nirs4all/blob/main/tests/README.md).

## Tests shared with the other languages

`tests/conformance/run.sh results` runs the shared scenarios of Core with the installed
Python SDK. The files of a scenario are in the `nirs4all-core` checkout next to this
one. If it is absent, the command prints `SKIP`: nothing was tested. The
[conformance guide](https://github.com/GBeurier/nirs4all-core/blob/main/conformance/README.md)
lists the other programs that the command needs.

`tests/batteries` checks each step in three ways: called directly, in a pipeline, and
from its archive in a new process.

- The Methods steps come from a list shared by all SDKs. `tests/batteries/pack` is a
  copy. Change the original in `nirs4all-core/conformance/batteries`.
- The scikit-learn estimators and splitters are found automatically. If one needs
  parameters, or cannot be a pipeline step, add it to
  `tests/batteries/third_party.json` with the reason. An estimator that is not listed
  and does not run is a failure.

## Test a third-party controller

The library itself is the reference. Fit it directly on the rows that the pipeline must
use, then compare the predictions sample by sample. This example is a complete test:

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

import nirs4all


def test_random_forest_equals_scikit_learn(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 8)).astype(np.float32)
    y = 2 * x[:, 0] + x[:, 3] + rng.normal(0, 0.1, 60)
    x[45:] += 5  # The test rows are far away: using them in a fit changes the result.
    data = {"train_x": x[:45], "train_y": y[:45], "test_x": x[45:], "test_y": y[45:]}
    folds = KFold(3, shuffle=True, random_state=1)

    def model():
        return RandomForestRegressor(n_estimators=10, random_state=0)

    result = nirs4all.run([folds, model()], data, workspace_path=tmp_path / "project", verbose=0, save_charts=False)
    rows = {
        (row["partition"], row["fold_id"]): row
        for row in result.predictions.filter_predictions(load_arrays=True)
    }

    # 1. Each fold: same rows, same predictions.
    for fold, (fit, validation) in enumerate(folds.split(x[:45])):
        row = rows["val", str(fold)]
        order = np.asarray(row["sample_indices"])
        assert sorted(order) == sorted(validation)
        expected = model().fit(x[fit], y[fit]).predict(x[order])
        np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=1e-6)

    # 2. The refit uses all training rows and no test row.
    refit = model().fit(x[:45], y[:45])
    row = rows["test", "final"]
    order = np.asarray(row["sample_indices"])
    np.testing.assert_allclose(np.ravel(row["y_pred"]), refit.predict(x[order]), rtol=1e-6)

    # 3. The archive predicts the same values.
    archive = result.export(tmp_path / "model.n4a")
    predicted = nirs4all.predict(archive, x[45:])
    np.testing.assert_allclose(np.ravel(predicted.y_pred), refit.predict(x[45:]), rtol=1e-6)
```

What makes this test useful:

- Predictions are joined by `sample_indices`. Two arrays can have the same values in
  another order and still give a good score.
- The test rows are on another scale. A leak changes the result.
- The random state is fixed in the model and in the reference.
- It compares predictions, not only the score. Different predictions can share a score.
- The features are stored in float32. The example starts with float32 data, so both
  routes see the same numbers.

Before you keep the test, break it once: fit the reference on one more row and check
that the test fails.

## Read a result

- **Passed** means that every comparison was made and agrees.
- **Skipped** means that nothing was proved. Without the `dag-ml-cli` program, about
  400 comparison tests are skipped. The
  [test README](https://github.com/GBeurier/nirs4all/blob/main/tests/README.md) explains
  how to provide it.
- **Failed**: look first at the rows of each fold, then at the fold predictions, the
  score, the refit and the archive. The first difference is usually the cause.

Never replace an expected value with the current output of the library. Compute it again
with the reference library, and explain the difference in the commit.

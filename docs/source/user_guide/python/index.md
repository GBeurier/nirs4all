# Extended Python API

The config-first workflow is portable. Python also exposes direct objects, controllers, and helper functions for advanced users.

## Public API Map

| Need | Use |
| --- | --- |
| Train/evaluate | `nirs4all.run(pipeline, dataset, ...)` |
| Predict | `nirs4all.predict(model=..., data=...)` or `nirs4all.predict(chain_id=..., data=...)` |
| Explain | `nirs4all.explain(model=..., data=...)` |
| Retrain | `nirs4all.retrain(source=..., data=..., mode="full")` |
| Share run settings and workspace | `with nirs4all.session(...) as s:` |
| Build config explicitly | `PipelineConfigs`, `DatasetConfigs` |
| Fit and predict with one pipeline | `with nirs4all.session(pipeline=steps) as s:`, then `s.run(dataset)` and `s.predict(X_new)` |
| Custom node dispatch | `register_controller`, `OperatorController` |

## Python Object Pipeline

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from n4m import roles

pipeline = [
    roles.SNV(),
    roles.SavitzkyGolay(window_length=15, polyorder=2, deriv=1, mode="interp"),
    MinMaxScaler(),
    KFold(n_splits=5, shuffle=True, random_state=42),
    {"model": PLSRegression(n_components=10)},
]

result = nirs4all.run(
    pipeline=pipeline,
    dataset="dataset.yaml",
    random_state=42,
)
```

## Typical Operator Imports

```python
from n4m.roles import FirstDerivative, SecondDerivative, NorrisWilliams

from n4m import roles
from nirs4all.operators.filters import MetadataFilter
from n4m.model_selection.aom_search import AOMPLSRegressor, POPPLSRegressor
from nirs4all.operators.models import TabPFNNIRSRegressor

noise = roles.GaussianNoise(sigma=0.01, seed=5)
holdout = roles.SPXY(test_size=0.2)
screen = roles.SpectralQualityFilter()
model = roles.PLSDA(n_components=3)

mask = roles.BandMask(mode="interp", bw_hi=20, seed=5)
```

`AOMPLSRegressor` and `POPPLSRegressor` are the native n4m estimators. Their
main constructor arguments are `max_components`, `operators`, `cv`, and
optional `fold_ids`; there is no Python/Torch backend selector.

## Position a split around preprocessing

For a single spectral matrix, put a distance splitter at the point where it
should measure the calibration samples. These two pipelines can select
different validation samples.

```python
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

raw = [roles.SPXY(test_size=0.2), StandardScaler(), Ridge()]
scaled = [StandardScaler(), roles.SPXY(test_size=0.2), Ridge()]
between = [roles.MSC(), roles.SPXY(test_size=0.2), StandardScaler(), Ridge()]
```

With `scaled`, a temporary scaler estimates the distance geometry on the
calibration pool. In `between`, only the MSC contributes to that geometry.
All three pipelines fit the model's preprocessing on the training rows of each
fold. A retained test set stays outside both steps.
SPXY uses calibration targets as well as features. Kennard–Stone uses only
features. The procedural `n4m.model_selection.splitters` versions of these
two holdouts accept the same placements. A shuffled `KFold` with a fixed seed
ignores feature values, so moving it across the scaler keeps its row IDs.

## Recipe: Merge Two Sources

```python
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

pipeline = [
    KFold(n_splits=5),  # This branch needs a splitter
    {"branch": {
        "by_source": True,
        "steps": {
            "source_0": [roles.SNV()],
            "source_1": [roles.MSC()],
        },
    }},
    {"merge": {"sources": "concat"}},
    {"model": PLSRegression(n_components=12)},
]

result = nirs4all.run(pipeline, "multi_source_dataset.yaml")
```

The sources of a file or of arrays are named `source_0`, `source_1`, and so on,
in their order. Your own names need a `MultimodalDataset`: see
{doc}`/user_guide/pipelines/multi_source`.

Portable YAML equivalent: {doc}`/reference/nodes/merge`.

## Recipe: Cartesian Preprocessing Search

```python
pipeline = [
    {"_cartesian_": [
        {"_or_": [  # scatter correction
            {"class": "n4m:preprocessing.scatter.snv"},
            {"class": "n4m:preprocessing.scatter.msc"},
            None,
        ]},
        {"_or_": [  # derivative
            None,
            {
                "class": "n4m:preprocessing.derivatives.savitzky_golay",
                "params": {"window_length": 15, "polyorder": 2, "deriv": 1, "mode": "interp"},
            },
        ]},
    ]},
    {"split": {"class": "sklearn.model_selection.KFold", "params": {"n_splits": 5}}},
    {"model": {
        "class": "sklearn.cross_decomposition.PLSRegression",
        "params": {"n_components": {"_range_": [5, 15, 5]}},
    }},
]
```

See {doc}`/reference/nodes/generators`.

## Select a model by validation score

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

pipeline = [
    KFold(3, shuffle=True, random_state=42),
    {"model": Ridge, "_zip_": {"alpha": [100.0, 0.1, 10.0]}},
]
```

DAG-ML ranks these configurations by their out-of-fold scores. Each prediction
row carries its own configuration and sample IDs. Only the winner receives a
final fit. Pass `refit=False` to compare candidates without fitting a final model.
If you reserve a separate test set, its scores never decide the winner.

An explicit SGD transfer from a named fold ties the final fit to the same live
run as that fold. Each configuration requesting this transfer completes its own
fit before selection. The result retains only the selected final estimator.
For model-local optimization, the selected configuration runs a fresh search
within the final training population. Its archive keeps the outer-fold searches
and the final search separately.

## Recipe: Session for Multiple Runs

```python
import nirs4all

with nirs4all.session(verbose=1, workspace_path="workspace") as s:
    pls = nirs4all.run("pls_pipeline.yaml", "dataset.yaml", session=s)
    rf = nirs4all.run("rf_pipeline.yaml", "dataset.yaml", session=s)

print(pls.best_score, rf.best_score)
```

## Recipe: Stored Chain Prediction

```python
pred = nirs4all.predict(
    chain_id="stored-chain-id",
    data=X_new,
    workspace_path="workspace",
    trust_host_state=True,  # Loading the model can run Python code: trust the workspace
)
```

For exported bundles:

```python
pred = nirs4all.predict(
    model="exports/best_model.n4a",
    data="new_dataset.yaml",
)
```

## Recipe: Prediction Intervals and Robustness

```python
calibration = nirs4all.calibrate("model.n4a", (X_cal, y_cal, cal_names), coverages=0.9)
prediction = nirs4all.predict("model.n4a", {"X": X_new, "sample_ids": new_names})
intervals = nirs4all.predict_calibrated(calibration, prediction).interval(0.9)

report = nirs4all.robustness("model.n4a", (X_new, y_new, new_names), scenarios=[{"kind": "spectral_shift", "severity": 1}])
nirs4all.robustness_rows(report).to_csv("robustness.csv", index=False)
```

The calibration samples must be new to the model. {doc}`/user_guide/models/calibration_and_robustness` explains the options, and what the
coverage means.

## Custom Operators

For a Python feature transform, start with a scikit-learn estimator.
Learn the column means on each training fold and reuse those means
when transforming its validation rows.

```python
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all


class MeanCenter(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        self.mean_ = X.mean(axis=0)
        return self

    def transform(self, X):
        return X - self.mean_


X = np.random.default_rng(42).normal(size=(30, 8))
y = X[:, 0] + X[:, 1]
pipeline = [MeanCenter(), KFold(n_splits=3), Ridge()]
with nirs4all.run(
    pipeline, (X, y), engine="dag-ml", refit=False,
    save_artifacts=False, save_charts=False, verbose=0,
) as result:
    print(result.cv_best_score)
```

This example runs in one Python process. For reuse, package the class
in an importable module and test replay in a fresh environment with
the required dependencies. A Python import path in YAML still requires
Python. Use supported native operations for cross-language recipes.

## Custom Controllers

For a model that runs in a separate worker, see the
[packaged Ridge](https://github.com/GBeurier/nirs4all/tree/main/examples/developer/packaged_regressor) and
[packaged SGD](https://github.com/GBeurier/nirs4all/tree/main/examples/developer/packaged_sgd) examples. Each declares its own
controller, environment requirements and fitted-state format.

The Python controller registry serves internal callbacks. Registering a
keyword there does not extend the recipe language of `nirs4all.run`.
See {doc}`/developer/controllers` and {doc}`/developer/pipeline_architecture`.

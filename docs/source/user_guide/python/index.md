# Extended Python API

The config-first workflow is portable. In Python, a recipe also takes objects and your own classes.

## Public API Map

| Need | Use |
| --- | --- |
| Train/evaluate | `nirs4all.run(pipeline, dataset, ...)` |
| Read the results | `result.models`, `result.best`, `result.best.score("cv.rmse")` |
| Predict | `nirs4all.predict(model=..., data=...)` |
| Explain | `nirs4all.explain(model=..., data=...)` |
| Retrain | `nirs4all.retrain(source=..., data=..., mode="full")` |
| Share run settings and workspace | `with nirs4all.session(...) as s:` |
| Describe the files of a dataset | `DatasetConfigs` |
| Fit and predict with one pipeline | `with nirs4all.session(pipeline=steps) as s:`, then `s.run(dataset)` and `s.predict(X_new)` |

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

noise = roles.GaussianNoise(sigma=0.01, seed=5)
holdout = roles.SPXY(test_size=0.2)
screen = roles.SpectralQualityFilter()
model = roles.AOMPLS(max_components=10)

mask = roles.BandMask(mode="interp", bw_hi=20, seed=5)
```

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

nirs4all ranks these configurations by their cross-validation scores: `result.models.sort()` has the best first. Only
the winner receives a final fit. Pass `refit=False` to compare candidates without fitting a final model.
If you reserve a separate test set, its scores never decide the winner.

## Recipe: Session for Multiple Runs

```python
import nirs4all

with nirs4all.session(verbose=1, workspace_path="workspace") as s:
    pls = nirs4all.run("pls_pipeline.yaml", "dataset.yaml", session=s)
    rf = nirs4all.run("rf_pipeline.yaml", "dataset.yaml", session=s)

print(pls.best.score("cv.rmse"), rf.best.score("cv.rmse"))
pls.join(rf).models.sort("cv.rmse").table()       # both in one table
```

## Recipe: Predict with a Stored Run

```python
from nirs4all import open_workspace

with open_workspace("workspace") as workspace:
    stored = workspace.results(dataset="dataset")
    best = stored.models.top(1)[0]                 # the best of all the runs on this dataset
    best.export("best_model.n4a")

pred = nirs4all.predict("best_model.n4a", X_new)
```

With a file:

```python
pred = nirs4all.predict(
    model="best_model.n4a",
    data="new_dataset.yaml",
)
```

## Recipe: Prediction Intervals and Robustness

```python
calibration = nirs4all.calibrate("best_model.n4a", (X_cal, y_cal, cal_names), coverages=0.9)
prediction = nirs4all.predict("best_model.n4a", {"X": X_new, "sample_ids": new_names})
intervals = nirs4all.predict_calibrated(calibration, prediction).intervals

report = nirs4all.robustness("best_model.n4a", (X_new, y_new, new_names), scenarios=[{"kind": "spectral_shift", "severity": 1}])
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
    pipeline, (X, y), refit=False,
    save_artifacts=False, save_charts=False, verbose=0,
) as result:
    print(result.best.score("cv.rmse"))
```

`fit` and `predict` of your class can also have the arguments `sample_ids`,
`groups` and `metadata`, inside a `Pipeline` too. `metadata` is a list with
one dictionary for each row. It has the columns of the dataset, and the groups
and the sample names when the dataset declares them. Give `groups` and
`metadata` the default `None`: a dataset without them gives none.

This example runs in one Python process. For reuse, package the class
in an importable module and test replay in a fresh environment with
the required dependencies. A Python import path in YAML still requires
Python. Use supported native operations for cross-language recipes.

## Other libraries

A class that has `fit` and `predict`, or `fit` and `transform`, needs nothing else.
The adapters of PyTorch, TensorFlow, JAX and AutoGluon models are in
[`nirs4all/hosts`](https://github.com/GBeurier/nirs4all/tree/main/nirs4all/hosts).
{doc}`/developer/architecture` explains how to add one.

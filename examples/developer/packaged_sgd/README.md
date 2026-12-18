# Package a one-pass scikit-learn controller

This Linux CPU example shows how an installed Python controller owns the
training schedule inside one authorized DAG-ML fit and defines its own
prediction state. The SDK worker owns the protocol, checks the fold, group
and sample identities, and creates a fresh controller for each fit. The
worker interface is provisional. Use the SDK wheel built from this checkout.

The operator takes a complete numeric `nir` spectrum per sample and a
single regression target `y`. Its configuration is fixed. Supply an empty
parameter mapping. The controller passes successive chunks of seven rows
to `SGDRegressor.partial_fit` in the assigned order, including a short last
chunk. Scikit-learn updates after each sample. The adapter receives the
entire authorized feature view in memory.

The prediction codec stores float64 coefficients and intercept as JSON.
It supports prediction only. The worker binds the state to the controller
version, codec, source descriptor, operator and DAG parameters. Replay
requires the approved installation with the same scikit-learn build.
Retraining starts a new estimator from the signed request and matching
training data.

## Install and bind

Build a wheel here with `python -m build --wheel`. Place it in the offline
wheelhouse for a separate approved Python installation alongside the SDK
and its dependencies. Include `n4a-example-sgd>=1.0,<1.1` in that worker's
requirements. The host can read the installed declaration without importing
user code.

```python
from pathlib import Path
from nirs4all.pipeline.dagml._model_process import InstalledModel
from nirs4all.pipeline.dagml.mixed_process import prepare_mixed_regression

worker = InstalledModel(interpreter, Path(site_packages), "n4a_example_sgd")
request = prepare_mixed_regression(
    model, cohort, r_alpha=0.41,
    packaged=worker.declaration(), packaged_params={},
)
```

Use the four-source regression model and cohort in
[the managed test](../../../tests/integration/api/test_managed_process.py).
Bind `model:packaged` to this Python installation and pass
`{"controller:example.python.sgd": "n4a_example_sgd"}` as the host's local
module approval. The other two nodes use the usual Python and R workers.
Only run trusted distributions. The worker process can access data needed
for scoring and is outside any security sandbox.

## Verify the installed profile

Set `NIRS4ALL_CORE_CLI` and `N4A_DAGML_CLI` to the matching installed binaries.
Set `NIRS4ALL_MIXED_RUNTIMES` to the path of a JSON object with the three
Core preparation receipts keyed by `python`, `r` and `model`. Each receipt
supplies the local installation and measured inventory. From the SDK root run

```sh
NIRS4ALL_REQUIRE_PACKAGED_SGD=1 python -m pytest -q \
  tests/integration/api/test_managed_process.py -k streaming
```

Require a passing test with no skips. It compares all three validation
scores with independent one-epoch fits and checks fresh predictions after
backup and removal of the training project. Explicit retraining must reproduce
the predictor digest. The companion [Ridge example](../packaged_regressor/)
demonstrates delegation to a Methods codec.

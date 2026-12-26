# Native tuning

`run(tuning=...)` searches the parameters of a model on rows that you give. It accepts one estimator, alone or after
a line of transformers. For the search inside a recipe with folds, see {doc}`hyperparameter_tuning`.

```python
import numpy as np
import nirs4all
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
X = rng.normal(size=(120, 5))
y = X[:, 0] + 0.2 * rng.normal(size=120)
names = [f"leaf {row}" for row in range(120)]

result = nirs4all.run(
    [{"name": "scale", "transform": StandardScaler()}, {"model": Ridge()}],
    (X[:60], y[:60], names[:60], None, None),
    engine="dag-ml",
    workspace_path="workspace/",
    tuning=nirs4all.NativeTuning(
        engine="optuna", sampler="grid", n_trials=3, metric="rmse", direction="minimize",
        space={"model.alpha": [0.1, 1.0, 10.0]},
        score_data=nirs4all.TuningScoreData(X=X[60:80], y=y[60:80], sample_ids=names[60:80]),
        winner=nirs4all.TuningWinner(X=X[80:100], y_true=y[80:100], metric="rmse", sample_ids=names[80:100]),
        workspace_tuning_id="ridge",
    ),
    calibration=nirs4all.TuningCalibration(
        y_pred=np.zeros(20), prediction_sample_ids=names[100:], coverages=0.9, workspace_conformal_id="ridge",
    ),
)
print(result.tuning_best_params, result.tuning_best_value)
print(result.prediction.interval(0.9).upper[:3])
```

Each cohort has one role:

| Cohort | Role |
| --- | --- |
| the dataset of `run` | Fits each candidate, then the model with the best parameters. |
| `score_data` | Ranks the candidates. |
| `winner` | Measures the chosen model, and calibrates its intervals when `calibration` is given. |
| `calibration` | The predictions that receive the intervals. |

Without `calibration`, the call returns a `RunResult`. With it, the call returns a
`TunedSingleEstimatorConformalResult`: `run` is the `RunResult`, `calibration` is the record of
{doc}`calibration_and_robustness`, and `prediction` holds the intervals. The `tuning_*` attributes exist on both.

The rows of `winner` must differ from those of `score_data`: rows that chose the model make its errors look smaller, and
the intervals then miss their coverage.

## Rank by the width of the intervals

`metric="conformal_mean_width"` prefers the model with the narrowest intervals. It needs its own calibration rows, given with
`TuningScoreData(conformal_coverage=0.9, conformal_calibration=nirs4all.TuningConformalScoreCalibration(X=..., y_true=...,
sample_ids=...))`. These rows only rank the candidates. The final intervals still come from `winner`.
`nirs4all.CONFORMAL_TUNING_SCORE_METRICS` lists the metrics of this family.

## Read the results again

`result.tuning_result` holds every trial. `save_summary(path)` writes a short JSON file, whose schema is
`nirs4all.get_tuning_summary_schema()`. `load_workspace_tuning_result(workspace, "ridge")` and
`load_workspace_calibrated_result(workspace, "ridge")` read what a workspace keeps.

With `sampler="grid"`, the trial of `force_params` counts in `n_trials`, and the grid computes its point again. A run in
which every trial failed returns a result without best parameters, and a warning shows the first error.

{doc}`/reference/pipeline_keywords` lists every key of `tuning`. Two examples of the repository run the whole chain:
`examples/user/04_models/U09_native_tuning_conformal.py`, and `U10_native_pls_conformal_robustness.py` for the number of
components of a PLS model.

## Cache keys of DAG-ML

When a training or a replay contains `cache_namespace_fingerprints`, nirs4all gives them to DAG-ML unchanged. No keyword
changes them. Change the candidate, the data, the fold or the seed before you build the contract.

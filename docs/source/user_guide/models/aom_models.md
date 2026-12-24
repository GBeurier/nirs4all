# AOM Models

AOM models are spectroscopy-specific estimators that search over linear
preprocessing operators inside the calibration model. All of them come from
`n4m`, the numerical library `nirs4all-methods`. The Python classes that
nirs4all 1.10 had under `nirs4all.operators.models` are listed with their
replacement in {doc}`/migration/python_1_11`.

The runnable example `examples/user/04_models/U07_aom_panoply.py` compares them.

## Which AOM Model To Use

| Model | Best Use |
|-------|----------|
| `n4m.model_selection.aom_search.AOMPLSRegressor` | PLS with one operator chosen by cross-validation. Can use the folds of the pipeline |
| `roles.POPPLS` | PLS with one operator for each component |
| `roles.AOMRidgeGlobal` | Ridge with one operator and one penalty chosen by cross-validation, a good first baseline |
| `roles.AOMRidgeSuperblock` | Ridge on all operators together |
| `roles.AOMRidgeActiveSuperblock` | Ridge on the operators kept by a screening |
| `roles.AOMRidgeMKLSuperblock` | Ridge with a learned weight for each operator |
| `roles.AOMRidgePLSSuperblock` | PLS on all operators with a ridge penalty |
| `roles.AOMRidgeBlender` | Convex blend of AOM-Ridge variants |
| `roles.AOMChainRidgePLS` | PLS-Ridge with one chain of operators, or with several chains and their weights |

`n4m.model_selection` also exports a class named `AOMPLSRegressor`. It is another
algorithm, a calibration over branches and chains. Import the estimator of the
table from `n4m.model_selection.aom_search`.

## Pipeline Split Reuse

`AOMPLSRegressor` can use the folds of the pipeline for its internal
cross-validation. Set `train_params.use_pipeline_folds_for_aom` on the model step:

```python
from n4m.model_selection.aom_search import AOMPLSRegressor
from sklearn.model_selection import GroupKFold

pipeline = [
    {"split": GroupKFold(n_splits=4), "group_by": "batch_id"},
    {
        "model": AOMPLSRegressor(max_components=10),
        "train_params": {"use_pipeline_folds_for_aom": "required"},
    },
]
```

`required` is recommended for grouped or stratified protocols. It raises if the
pipeline folds cannot be mapped into the estimator. `auto` uses the pipeline
folds when possible and otherwise keeps the estimator's own CV.

The nodes of `n4m.roles` make their own `cv` folds inside the training rows of
each outer fold. These folds do not know the groups of the samples.

A model of `n4m.roles` cannot follow a `y_processing` step.

## Limitations

Pipeline-fold forwarding is disabled when a fit-influence policy resamples the
training rows before model fitting, because the original fold indices no longer
align with `X_train`. With `use_pipeline_folds_for_aom="required"`, this raises
instead of falling back.

`AOMPLSRegressor` accepts `max_components` (15), `operators` (the compact bank of
the AOM paper), `cv` (5), `fold_ids`, `center_x` and `center_y`. Older Python-only arguments
such as `n_components="auto"`, `operator_bank`, `criterion`, `auto_select`,
`bank`, `repeats`, and `backend` are not accepted and are not silently ignored.

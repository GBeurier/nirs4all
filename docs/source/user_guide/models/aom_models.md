# AOM Models

AOM models are spectroscopy-specific estimators that search over linear
preprocessing operators inside the calibration model. All of them come from
`n4m`, the numerical library `nirs4all-methods`. The Python classes that
nirs4all 1.10 had under `nirs4all.operators.models` are listed with their
replacement in {doc}`/migration/python_1_11`, and
[below](#recipes-for-removed-models) for those that need a recipe.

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

## Recipes for Removed Models

Three classes of nirs4all 1.10 have no equal in `n4m`. Another form has errors as low
on average. The ratios were measured on 9 datasets with 3 random splits each. Below 1, the
error is smaller than with the class of 1.10.

| Class of 1.10 | What to write | Error, new / old |
|---------------|---------------|------------------|
| `AOMRidgeBlender` | `roles.AOMRidgeBlender()`, about 60 times faster. It blends other candidates | 0.99 (0.88 to 1.11) |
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

`AOMKernelizer` becomes `roles.AOMRidgeMKLSuperblock(block_scaling="trace",
weight_strategy="uniform", mkl_top_k=9, return_kernels=True)`. Give the same operators, folds
and penalties when you compare a model with its old class: the default operators differ.
`AOMMultiBranchMKL`, `AOMLocalRidge` and `SparseMultiKernelRidge` have no replacement.

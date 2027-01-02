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
| `roles.AOMPLS` | PLS with one operator chosen by cross-validation |
| `roles.POPPLS` | PLS with one operator for each component |
| `roles.AOMRidgeGlobal` | Ridge with one operator and one penalty chosen by cross-validation, a good first baseline |
| `roles.AOMRidgeSuperblock` | Ridge on all operators together |
| `roles.AOMRidgeActiveSuperblock` | Ridge on the operators kept by a screening |
| `roles.AOMRidgeMKLSuperblock` | Ridge with a learned weight for each operator |
| `roles.AOMRidgePLSSuperblock` | PLS on all operators with a ridge penalty |
| `roles.AOMRidgeBlender` | Convex blend of AOM-Ridge variants |
| `roles.AOMChainRidgePLS` | PLS-Ridge with one chain of operators, or with several chains and their weights |

## What the model chose

`result.choices` is a table of what the methods chose inside their final fit, with one line for each fact: `model`, `node`, `method`,
`entry` and `value`. For one AOM-PLS model:

```python
chosen = result.choices.set_index("entry")["value"]
names = chosen["operator_names"].strip("[]").split(", ")    # a list is a text: [identity, SG d1 w5 p2]
names[int(chosen["selected_operator_index"])]               # the operator that the model kept
chosen["operator_scores"]                                   # the score of each operator, in the same order
```

The choices of the folds are not in this table. The results of a workspace and those that you reopen have it too.

## Inner folds

An AOM model makes its own `cv` folds inside the training rows of each outer fold. These folds do not know the
groups of the samples: the outer score stays right, but the model chooses its operator for known groups.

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

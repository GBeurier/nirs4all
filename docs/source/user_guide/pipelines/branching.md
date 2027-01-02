# Pipeline Branching

Pipeline branching enables splitting a pipeline into multiple parallel sub-pipelines ("branches"), each with its own preprocessing context while sharing common upstream state (splits, initial preprocessing).

## Overview

Branching is useful when you want to:

- **Compare preprocessing strategies**: Test SNV vs MSC vs derivatives with the same model
- **Explore model-preprocessing combinations**: Different models with different preprocessing
- **Efficient experimentation**: Single dataset load, shared CV splits
- **Combine models**: Stack branch models, see {doc}`merging`

## Basic Syntax

### List Syntax (Anonymous Branches)

The simplest form uses a list of lists:

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from n4m import roles
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, ShuffleSplit
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": [
        [roles.SNV()],           # Branch 0
        [roles.MSC()],           # Branch 1
        [roles.FirstDerivative()],  # Branch 2
    ]},
    PLSRegression(n_components=5),  # Runs on EACH branch
]
```

Each branch has five validation fits and one final fit.

### Named Branches (Dictionary Syntax)

```python
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": {
        "snv_pca": [roles.SNV(), PCA(n_components=10)],
        "msc_detrend": [roles.MSC(), roles.Detrend()],
        "derivative": [roles.FirstDerivative()],
    }},
    PLSRegression(n_components=5),
]
result = nirs4all.run(pipeline, dataset)
```

Named branches appear in predictions and visualizations with their given names.

## Multi-Step Branches

Branches can contain multiple steps:

```python
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": {
        "snv_pca": [
            roles.SNV(),
            PCA(n_components=10),
        ],
        "msc_savgol": [
            roles.MSC(),
            roles.SavitzkyGolay(window_length=11, polyorder=2, mode="interp"),
        ],
    }},
    PLSRegression(n_components=5),
]
```

## In-Branch Model Training

Models can be placed inside branches:

```python
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": {
        "snv_pls": [roles.SNV(), PLSRegression(n_components=5)],
        "msc_pls": [roles.MSC(), PLSRegression(n_components=10)],
        "derivative_rf": [roles.FirstDerivative(), RandomForestRegressor()],
    }},
]
```

Each branch trains its own model independently.

## The Steps After the Branch

Until a merge, each step after the branch runs on **each branch**, as if you had written it at the end of each list:

```python
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": [
        [roles.SNV(), PCA(n_components=10)],
        [roles.MSC(), roles.Detrend()],
    ]},
    PLSRegression(n_components=5),  # One model per branch
]
```

The PLSRegression trains on:
- Branch 0: SNV→PCA features
- Branch 1: MSC→Detrend features

You can put transforms, `y_processing`, `exclude`, `sample_augmentation` and several models there. A model can have
`finetune_params` or a generator: each branch then has its own search, and a generator compares its choices on all the
branches. The run refits each model on each branch. To export one of them, use `result.export(path, source=row)` with its
final row.

A merge ends the branches. In `[branch, PCA(5), {"merge": "features"}, Ridge()]`, each branch has its PCA, and one Ridge
reads the scores of all of them.

A branch by metadata gives one model for each group:
`[{"branch": {"by_metadata": "site", "steps": [roles.SNV()]}}, PLSRegression(5)]`. After a branch by tag or by filter,
write `{"merge": "concat"}` before the next step.

## What Can Precede a Branch

- A preprocessing step before the branch is fitted once per fold and shared by
  the branches.
- A `y_processing` step before the branch applies to the models of all branches.

## What Can Stand Inside a Branch

- A branch accepts transforms, `y_processing`, an `_or_` choice of steps and models. Each choice is a variant of the
  recipe.
- `{"branch": {"_or_": [roles.SNV(), roles.MSC()]}}` makes one branch of each choice.
- For a branch that changes nothing, write an empty list: `{"raw": [], "snv": [roles.SNV()]}`.
- A branch can hold another branch, and a second branch can follow the first one: each branch of the second then continues
  each branch of the first. After a merge, a new branch is accepted.

## Visualization

### Scores of the branches

```python
import pandas as pd

rows = result.filter(partition="val", fold_id="avg")
table = pd.DataFrame({"branch": row["branch_name"], "model": row["model_name"], **row["scores"]["val"]} for row in rows)
print(table.groupby("branch")["rmse"].agg(["count", "mean", "std", "min", "max"]))
```

### Branch × Fold Heatmap

```python
from nirs4all import chart

chart("score_heatmap", result, x="steps", y="fold", scope="cv").save("branches_and_folds.svg")
```

### Branch × Model Heatmap

```python
chart("score_heatmap", result, x="steps", y="model").save("branches_and_models.svg")
```

## Filtering by Branch

```python
# By branch name
snv_rows = result.filter(branch_name='snv_pca')

# Top model per branch
top = result.top(n=1, rank_metric='rmse', branch_name='snv_pca')
```

## Names of the branches

```python
branches = sorted({row["branch_name"] for row in result.filter() if row.get("branch_name")})
# ['derivative', 'msc_detrend', 'snv_pca']
```

The branches of a list are named `branch_0`, `branch_1` and so on.

## Key Behaviors

1. **Shared state before branch**: Splits and upstream preprocessing are computed once
2. **Independent contexts**: Each branch has its own X and Y processing state
3. **Single dataset load**: No redundant I/O
4. **Model after the branch**: It is fitted once per branch and per fold
5. **Branch metadata**: Predictions include `branch_name`

## Branches or Generators

Use a branch to give a name to each chain, or to join the chains with a merge. To try every
preprocessing with every model setting, generators alone are shorter:

```python
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=3, random_state=42),
    {"_or_": [roles.SNV(), roles.MSC(), roles.FirstDerivative()]},                         # 3 options
    {"_range_": [5, 15, 5], "param": "n_components", "model": PLSRegression},  # 3 options
]
# 9 variants, each fitted on 3 folds
```

## Example Use Cases

### Use Case 1: Preprocessing Comparison

```python
from n4m import roles
pipeline = [
    {"split": GroupKFold(n_splits=5), "group_by": "batch"},
    {"branch": [
        [roles.SNV()],
        [roles.MSC()],
        [roles.FirstDerivative()],
        [roles.SecondDerivative()],
    ]},
    PLSRegression(n_components=10),
]
```

### Use Case 2: Model-Preprocessing Exploration

```python
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=3, random_state=42),
    {"branch": {
        "snv_pls5": [roles.SNV(), PLSRegression(n_components=5)],
        "snv_pls10": [roles.SNV(), PLSRegression(n_components=10)],
        "msc_rf": [roles.MSC(), RandomForestRegressor()],
    }},
]
```

### Use Case 3: Spectral Preprocessing Comparison

```python
from n4m import roles
from sklearn.preprocessing import FunctionTransformer
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": {
        "raw": [FunctionTransformer()],  # No preprocessing
        "snv": [roles.SNV()],
        "msc": [roles.MSC()],
        "d1": [roles.FirstDerivative()],
        "d2": [roles.SecondDerivative()],
        "savgol_d1": [roles.SavitzkyGolay(window_length=11, polyorder=3, deriv=1, mode="interp")],
        "savgol_d2": [roles.SavitzkyGolay(window_length=11, polyorder=3, deriv=2, mode="interp")],
    }},
    PLSRegression(n_components=10),
]
```

## See Also

- {doc}`merging` - Branch and source merging guide
- {doc}`/reference/generator_keywords` - Generator syntax reference
- {doc}`/reference/predictions_api` - Predictions API reference
- {doc}`stacking` - Meta-model stacking guide

```{seealso}
**Related Examples:**
- [D01: Branching Basics](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/01_advanced_pipelines/D01_branching_basics.py) - Duplication and separation branches
- [D06: Separation Branches](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/01_advanced_pipelines/D06_separation_branches.py) - One model per group of samples
```

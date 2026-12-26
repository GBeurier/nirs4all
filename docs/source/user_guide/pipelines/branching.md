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
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": [
        [roles.SNV()],           # Branch 0
        [roles.MSC()],           # Branch 1
        [FirstDerivative()],  # Branch 2
    ]},
    PLSRegression(n_components=5),  # Runs on EACH branch
]
```

The model is fitted 5 times per branch, once per fold.

### Named Branches (Dictionary Syntax)

For better tracking, use named branches:

```python
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": {
        "snv_pca": [roles.SNV(), PCA(n_components=10)],
        "msc_detrend": [roles.MSC(), roles.Detrend()],
        "derivative": [FirstDerivative()],
    }},
    PLSRegression(n_components=5),
]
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
        "derivative_rf": [FirstDerivative(), RandomForestRegressor()],
    }},
]
```

Each branch trains its own model independently.

## A Model After the Branch

One model step after the branch is fitted on **each branch**:

```python
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": [
        [roles.SNV(), PCA(n_components=10)],
        [roles.MSC(), roles.Detrend()],
    ]},
    PLSRegression(n_components=5),  # Trains twice: once per branch
]
```

The PLSRegression trains on:
- Branch 0: SNV→PCA features
- Branch 1: MSC→Detrend features

Each branch gives its own model. The run refits the best one, or two of them with
`refit={"top_k": 2}`, and `result.export(path, source=row)` writes the model of a row. Put every other step inside the branches.
`run` refuses a preprocessing step between the branch and the model, and a second
model.

## What Can Precede a Branch

- A preprocessing step before the branch is fitted once per fold and shared by
  the branches.
- A `y_processing` step before the branch applies to the models of all branches.

## What Can Stand Inside a Branch

- When each branch ends with its own model, a branch accepts `y_processing`, an
  `_or_` choice of steps and a swept model. The choice is a search: one final
  model is kept, the one of the best branch.
- When the branches share a later model, a branch holds transforms, or a choice of
  transforms. Put `y_processing` before the branch.
- A branch has at least one step. For a branch that changes nothing, use
  `sklearn.preprocessing.FunctionTransformer()`.
- `run` refuses a branch inside a branch. After a merge, a new branch is accepted.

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
from nirs4all.visualization import chart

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
    {"_or_": [roles.SNV(), roles.MSC(), FirstDerivative()]},                         # 3 options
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
        [FirstDerivative()],
        [SecondDerivative()],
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
        "d1": [FirstDerivative()],
        "d2": [SecondDerivative()],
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
- [D01: Branching Basics](../../../examples/developer/01_advanced_pipelines/D01_branching_basics.py) - Duplication and separation branches
- [D06: Separation Branches](../../../examples/developer/01_advanced_pipelines/D06_separation_branches.py) - One model per group of samples
```

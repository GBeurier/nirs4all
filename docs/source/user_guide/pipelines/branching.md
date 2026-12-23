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
    ShuffleSplit(n_splits=5),
    MinMaxScaler(),  # Shared - applied once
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
    ShuffleSplit(n_splits=5),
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
    ShuffleSplit(n_splits=5),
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
    ShuffleSplit(n_splits=5),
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
    ShuffleSplit(n_splits=5),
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

Each branch gives its own model, and each of these models can be exported:
`result.export(path, source=row)`. Put every other step inside the branches.
`run` refuses a preprocessing step between the branch and the model, and a second
model.

## What Can Precede a Branch

- A preprocessing step before the branch is fitted once per fold and shared by
  the branches.
- A `y_processing` step before the branch applies to the models of all branches.

## What Can Stand Inside a Branch

- When each branch ends with its own model, a branch accepts `y_processing`, an
  `_or_` choice of steps and a swept model. The choice is a search: one final
  model per branch is kept.
- When the branches share a later model, `run` refuses `y_processing`, a choice
  and an empty step list inside a branch. Put `y_processing` before the branch.
  For a branch that changes nothing, use
  `sklearn.preprocessing.FunctionTransformer()`.
- An empty branch is accepted before `{"merge": "features"}`.
- `run` refuses a branch inside a branch.

## Visualization

### Branch Summary

```python
from nirs4all.visualization.predictions import PredictionAnalyzer

analyzer = PredictionAnalyzer(predictions)

# Get summary statistics
summary = analyzer.branch_summary(metrics=['rmse', 'r2'])
print(summary.to_string())
```

The table has one row per branch, with the columns `branch_name`, `branch_id`
and `count`, then the mean, standard deviation, minimum and maximum of each
metric, such as `rmse_mean` and `rmse_std`.

### Branch Comparison Bar Chart

```python
fig = analyzer.plot_branch_comparison(
    display_metric='rmse',
    display_partition='test',
    show_ci=True,  # Show confidence intervals
    ci_level=0.95
)
```

### Branch Boxplot

```python
fig = analyzer.plot_branch_boxplot(
    display_metric='rmse',
    display_partition='test'
)
```

### Branch × Fold Heatmap

```python
fig = analyzer.plot_branch_heatmap(
    y_var='fold_id',
    display_metric='rmse'
)
```

### Using Standard Heatmap

```python
fig = analyzer.plot_heatmap(
    x_var='branch_name',
    y_var='model_name',
    display_metric='rmse'
)
```

## Filtering by Branch

```python
# By branch name
snv_preds = predictions.filter_predictions(branch_name='snv_pca')

# By branch ID
branch_0 = predictions.filter_predictions(branch_id=0)

# Top model per branch
top = predictions.top(n=1, rank_metric='rmse', branch_name='snv_pca')
```

## Helper Methods

```python
# Get all branch names
branches = analyzer.get_branches()
# ['snv_pca', 'msc_detrend', 'derivative']

# Get all branch IDs
branch_ids = analyzer.get_branch_ids()
# [0, 1, 2]
```

## Key Behaviors

1. **Shared state before branch**: Splits and upstream preprocessing are computed once
2. **Independent contexts**: Each branch has its own X and Y processing state
3. **Single dataset load**: No redundant I/O
4. **Model after the branch**: It is fitted once per branch and per fold
5. **Branch metadata**: Predictions include `branch_id` and `branch_name`

## Branches or Generators

When the branches share a later model, `run` refuses a generator inside a branch.
It also refuses a swept model after branches without a merge. To try
every preprocessing with every model setting, use generators alone:

```python
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=3),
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
    ShuffleSplit(n_splits=3),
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
    ShuffleSplit(n_splits=5),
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
- {doc}`writing_pipelines` - Pipeline configuration guide
- {doc}`/reference/generator_keywords` - Generator syntax reference
- {doc}`/reference/predictions_api` - Predictions API reference
- {doc}`stacking` - Meta-model stacking guide

```{seealso}
**Related Examples:**
- [D01: Branching Basics](../../../examples/developer/01_advanced_pipelines/D01_branching_basics.py) - Duplication and separation branches
- [D02: Branching Advanced](../../../examples/developer/01_advanced_pipelines/D02_branching_advanced.py) - BranchAnalyzer for statistical comparison
- [D06: Separation Branches](../../../examples/developer/01_advanced_pipelines/D06_separation_branches.py) - One model per group of samples
```

# Branch Merging

A `merge` step joins the outputs of the branches created by the `branch` step
before it, and the pipeline continues with one path.

## Overview

| Step | After | Result |
|------|-------|--------|
| `{"merge": "features"}` | Branches that prepare features | Their columns, side by side |
| `{"merge": "predictions"}` | Branches that end with a model | One column of out-of-fold predictions per model (stacking) |
| `{"merge": "all"}` | Branches that end with a model | Both the features and the predictions |
| `{"merge": "concat"}` | A `by_metadata` branch | The predictions of all groups, one per sample |
| `{"merge": {"sources": "concat"}}` | A `by_source` branch | The prepared sources, side by side |

`"all"` gives the columns of each branch in the written order, then one column for each model. A branch that
holds only a model gives the columns that enter it: two such branches on 5 columns give 5 + 5 + 2.

`"predictions"` and `"all"` need a cross-validation splitter. The model after
the merge learns from predictions of samples that the branch models did not
see. A `ResidualModel` without a splitter creates two folds of its own.

Several models may follow the merge. Each one is trained and scored on the same
folds. A second branch may follow it too.

To give the next model one column, the mean of the branches, write
`{"merge": {"predictions": "all", "aggregate": "mean"}}` or `{"merge": "mean"}` before it.

## Feature Merging

```python
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from n4m import roles
from n4m.roles import FirstDerivative

pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": {
        "snv": [roles.SNV()],
        "msc": [roles.MSC()],
        "derivative": [FirstDerivative()],
    }},
    {"merge": "features"},
    PLSRegression(n_components=10),
]
```

With *n* samples and *p* wavelengths, the model receives a matrix of shape
`(n, 3 * p)`: the columns of the first branch, then of the second and the third.

A step before the branch is shared by all branches. A step between the merge and
the model works on the joined columns. The model may have swept or tuned
parameters:

```python
pipeline = [
    KFold(n_splits=5),
    {"branch": [[roles.SNV()], [FirstDerivative()]]},
    {"merge": "features"},
    StandardScaler(),
    {"model": Ridge(), "alpha": {"_or_": [0.1, 1.0, 10.0]}},
]
```

`run` fits all these steps on the training rows of each fold.

### Select branches

Give the positions of the branches, starting at 0:

```python
{"merge": {"features": [0, 2]}}     # Only the first and the third branch
{"merge": {"features": "all"}}      # All branches, same as {"merge": "features"}
```

### Keep the original features

```python
pipeline = [
    KFold(n_splits=5),
    {"branch": [[roles.SNV()], [FirstDerivative()]]},
    {"merge": {"features": "all", "include_original": True}},
    PLSRegression(n_components=10),
]
```

The model receives the features that enter the branch, then the features of each
branch. In a merge that also takes predictions, these come last.

## Prediction Merging (Stacking)

```python
from n4m import roles
from n4m.roles import FirstDerivative

pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": {
        "pls": [roles.SNV(), PLSRegression(n_components=5)],
        "ridge": [roles.MSC(), Ridge(alpha=1.0)],
        "rf": [FirstDerivative(), RandomForestRegressor(n_estimators=50)],
    }},
    {"merge": "predictions"},  # Collect out-of-fold predictions
    Ridge(alpha=0.1),          # Meta-model (level 2)
]
```

The meta-model receives a matrix of shape `(n, 3)`, one column per branch model.
Each value was predicted by a model that did not see the sample.
{doc}`stacking` describes the method and its options.

A branch can hold several models. Each model gives one column, in the order of
the recipe, and reads the spectra as they are at its place: in
`[A, PCA(3), B]`, A reads the spectra before the PCA and B after it. A model
never reads the predictions of a model written before it.

### Choose the predictions

Give the positions of the branches to use all their models:

```python
{"merge": {"predictions": [0, 2]}}  # Only the first and the third branch
```

Or give one entry per branch, to choose its models:

```python
{"merge": {
    "predictions": [
        # Branch 0: the best model of the branch
        {"branch": 0, "select": "best", "metric": "rmse"},

        # Branch 1: the two best models
        {"branch": 1, "select": {"top_k": 2}, "metric": "r2"},

        # Branch 2: the average of all its models, as one column
        {"branch": 2, "select": "all", "aggregate": "mean"},
    ]
}}
```

| `select` | Models used |
|----------|-------------|
| `"all"` (default) | All models of the branch |
| `"best"` | The best model by `metric` |
| `{"top_k": N}` | The N best models by `metric` |
| `["PLS", "Forest"]` | The models with these names |
| `{"names": ["PLS", "Forest"], "strict": False}` | The same, without the names that no model has |
| `{"previous": {"exclude_classes": ["Ridge"], "stacks": False}}` | Every model before the merge, or in the branches before it, without these classes and without the stacks |

| `aggregate` | Columns given to the meta-model |
|-------------|---------------------------------|
| `"separate"` (default) | One per model |
| `"mean"` | The average of the models |
| `"weighted_mean"` | The average, weighted by the validation scores for `metric` |

For classifiers, `"proba": True` in an entry gives the class probabilities in place of
the predicted class. Each model then gives one column for each class, in the sorted
order of the training labels, also with two classes. `MetaModel(use_proba=True)` gives
one column with two classes, so the two forms can give slightly different scores.
For every branch, write it beside the predictions: `{"merge": {"predictions": "all", "proba": True}}`.

Positions follow the order in which the branches are written, also when the
branches have names.

A complete pipeline:

```python
from n4m import roles

pipeline = [
    KFold(n_splits=5, shuffle=True, random_state=42),
    {"branch": [
        [
            roles.SNV(),
            {"model": PLSRegression(3), "name": "PLS_3"},
            {"model": PLSRegression(5), "name": "PLS_5"},
            {"model": PLSRegression(10), "name": "PLS_10"},
        ],
        [roles.MSC(), RandomForestRegressor(n_estimators=100)],
    ]},
    {"merge": {
        "predictions": [
            {"branch": 0, "select": {"top_k": 2}, "metric": "r2"},
            {"branch": 1},
        ]
    }},
    Ridge(alpha=0.1),
]
```

## Mixed Merging

Join the features of some branches with the predictions of others. A prediction
entry is a position, or a dictionary with `branch`, `select` and `metric`. Each
model gives one column: averages are refused here. The splitter must
validate every training row, as `KFold` does:

```python
from n4m import roles
from n4m.roles import FirstDerivative

pipeline = [
    KFold(n_splits=5, shuffle=True, random_state=42),
    {"branch": [
        [roles.SNV()],                                # Branch 0: features
        [roles.MSC()],                          # Branch 1: features
        [FirstDerivative(), PLSRegression(5)],  # Branch 2: a model
    ]},
    {"merge": {
        "features": [0, 1],
        "predictions": [{"branch": 2, "select": "best", "metric": "rmse"}],
    }},
    Ridge(alpha=0.1),
]
```

## Group Predictions

A `by_metadata` branch fits the same steps once per value of a metadata column. `values` joins
values in one group, as `{"values": {"north": ["A", "B"], "south": "C"}}`, and `min_samples` leaves
out the groups with fewer training rows. The rows of a value without a group take no part in the
run, and a warning counts them.
`concat` returns one prediction per sample. A step under `steps` learns from the rows of its group, and a step before
the branch from the training rows of all the groups. The list can hold several models, `exclude`, `sample_augmentation`
and other branches: see {doc}`/reference/nodes/branch`.

```python
pipeline = [
    KFold(n_splits=5, shuffle=True, random_state=0),
    {"branch": {"by_metadata": "site", "steps": [roles.SNV(), PLSRegression(5)]}},
    {"merge": "concat"},
]
```

When all the rows of a site are in one fold, the cross-validation cannot predict them,
and a warning gives their number. A list of pipelines is then ranked on the rows that all
of them predict, and `result.notices` gives their number. Each score that you read still counts
every row that its pipeline predicts. In the rows of `result.top()`, `rank_score_common` is the score
on the common rows, which gave the order. A pipeline that shares fewer than half of the rows with the
others is not ranked, and a warning names it.

## Sources

See {doc}`multi_source`.

## Options That Are Refused

`run` stops with an error on these options. Earlier versions of this page
described them:

- `aggregation`, `source_names`, `on_shape_mismatch` and another `output_as` than `features` in a feature merge.
  The branches may give different numbers of columns;
- `unsafe` in a prediction merge. The predictions given to the meta-model are
  always out-of-fold;
- a branch inside a branch without its own merge. With one, as
  `[roles.SNV(), {"branch": [...]}, {"merge": "features"}]`, it runs, and so does a second branch after a merge;
- `average` and `weights` for sources, and the keyword `source_branch`. `stack`, `dict` and a list of sources run.
  A model that reads a table refuses a `stack`.

## See Also

- {doc}`branching` - Creating pipeline branches
- {doc}`stacking` - Stacking patterns
- {doc}`multi_source` - Working with multi-source data
- {doc}`/reference/pipeline_syntax` - Complete pipeline syntax reference

```{seealso}
**Related Examples:**
- [D03: Merge Basics](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/01_advanced_pipelines/D03_merge_basics.py) - Feature and prediction merging strategies
- [D04: Merge Sources](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/01_advanced_pipelines/D04_merge_sources.py) - Multi-source branching and merging
- [D01: Branching Basics](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/01_advanced_pipelines/D01_branching_basics.py) - Branching that leads to merging
```

# Meta-Model Stacking User Guide

## Overview

Meta-model stacking (stacked generalization) is an ensemble technique that combines predictions from multiple base models using a second-level "meta-learner". This approach often improves prediction accuracy by leveraging the complementary strengths of different models.

In nirs4all, the `MetaModel` operator provides a flexible, robust implementation of stacking that:

- **Prevents data leakage** through out-of-fold (OOF) predictions
- **Supports source selection** (all models, models by name, or the best models)
- **Can require a minimum outer coverage** when the folds do not validate every training row
- **Integrates with branches** for multi-preprocessing pipelines
- **Persists and reloads** seamlessly for production use

## Quick Start

### Basic Stacking Pipeline

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.operators.models import MetaModel

# Pipeline with base models and meta-learner
result = nirs4all.run(pipeline=[
    MinMaxScaler(),
    KFold(n_splits=5, shuffle=True, random_state=42),  # Required for OOF
    PLSRegression(n_components=5),                      # Base model 1
    RandomForestRegressor(n_estimators=50),             # Base model 2
    {"model": MetaModel(model=Ridge(alpha=1.0))},       # Meta-learner
], dataset="path/to/data/", name="Stacking")
```

### Two Forms

| Form | Use it when |
|------|-------------|
| Base models, then `{"model": MetaModel(...)}` | The base models share their preprocessing, or you need a `StackingConfig`, class probabilities or a second meta-model |
| A `branch`, `{"merge": "predictions"}`, then a model | Each base model needs its own preprocessing or tuning |

In the first form, each base model uses all the preprocessing steps that stand
before it. A step between two base models applies to the later ones only. The
last step before the meta-model must be a base model. In the second form,
preprocessing steps may stand before the branch or inside each branch. Each base
model fits its preprocessing on its own training rows, in the inner folds too.

`y_processing` before the base models applies to the base models only. Their
predictions return to the units of the target, and the meta-model learns in
these units. Both forms refuse `exclude`: remove these samples from the dataset
before the run.

## Core Concepts

### Out-of-Fold (OOF) Predictions

Stacking requires predictions that were **not** made on the training data to avoid leakage. During cross-validation:

1. Each fold's model predicts on its validation set
2. These validation predictions become training features for the meta-model
3. The meta-model sees the same samples as the base models, but through their predictions

```
Fold 1: Train on [2,3,4,5], Predict on [1] → OOF for samples in fold 1
Fold 2: Train on [1,3,4,5], Predict on [2] → OOF for samples in fold 2
...
Result: Complete OOF predictions for all training samples
```

### Source Model Selection

The `source_models` parameter controls which base models contribute to the meta-learner:

| Mode | Syntax | Description |
|------|--------|-------------|
| All Previous | `source_models="all"` (default) | Use all models before the MetaModel |
| Explicit | `source_models=["PLS_3", "PLS_5"]` | Use the models with these names |
| Best models | `selector=TopKByMetricSelector(k=3, metric="r2")` | Keep the best models by a validation metric |
| Diversity | `selector=DiversitySelector(max_per_class=1)` | Keep the best models of each class |

The name of a base model is its `name`, or its class when it has none.
`source_models` accepts no dictionary. Import the selectors from
`nirs4all.operators.models.selection`. To select among the models of one branch,
see [Pattern 2](#pattern-2-top-k-selection).

### Coverage Strategies

The meta-model never learns from a missing prediction. DAG-ML computes the out-of-fold predictions of the base models with inner folds, which cover every row that the meta-model learns from. It drops no row and fills no value.

There are always two inner folds, whatever the splitter of the recipe. The rows go to them in turn, by class for a classification, in the order of their row numbers sorted as text (0, 1, 10, 11, ...). They keep repetitions and groups together. If you declare the folds yourself, for example one plant in each fold, the outer score is right: no base model sees the plant that it predicts. But the inner folds mix the plants, so the meta-model weighs the base models for known plants. To separate the plants there too, name their column: `{"split": PredefinedSplit(folds), "group_by": "plant"}`.

The outer folds can still leave training rows without validation. `ShuffleSplit(n_splits=5, test_size=0.2)` validates about two thirds of them. The cross-validation score then covers only these rows. The coverage strategy decides whether the run accepts this:

| Strategy | Training rows that no outer fold validates |
|----------|----------|
| `CoverageStrategy.STRICT` (default) | Accepted, without a message |
| `DROP_INCOMPLETE`, `IMPUTE_ZERO`, `IMPUTE_MEAN`, `IMPUTE_FOLD_MEAN` | The run stops when the validated share of the training rows is below `min_coverage_ratio` |

These names describe an older method, and are kept for existing recipes. The last four strategies give the same numbers as `STRICT` when the run is accepted. To require that every training row is validated, use `DROP_INCOMPLETE` with `min_coverage_ratio=1.0`, or use a k-fold splitter.

A `MetaModel` placed after `{"merge": "predictions"}` reads every branch, so `BranchScope.CURRENT_ONLY` and `BranchScope.ALL_BRANCHES` give the same result there. The run refuses other coverage strategies, test aggregations, `source_models` and `use_proba` in this form.

### Test Aggregation

The final meta-model learns from the out-of-fold predictions. On new samples, it reads the predictions of base models. This option selects these base models:

| Enum | Base models used on the test set |
|------|----------|
| `TestAggregation.MEAN` (default) | Each base model is refitted on all training rows |
| `TestAggregation.WEIGHTED_MEAN` | The fold models, averaged with weights from their validation scores |
| `TestAggregation.BEST_FOLD` | The fold model with the best validation score |

`MEAN` does not average the fold models, despite its name. No option gives their simple average.

## Configuration Reference

### MetaModel Parameters

```python
MetaModel(
    model=Ridge(),            # Required: sklearn-compatible meta-learner
    source_models="all",      # Source selection mode
    use_proba=False,          # Use probabilities (classification)
    stacking_config=None,     # StackingConfig instance
)
```

### StackingConfig Parameters

```python
from nirs4all.operators.models import StackingConfig, CoverageStrategy, TestAggregation, BranchScope

config = StackingConfig(
    coverage_strategy=CoverageStrategy.STRICT,    # Whether to check the outer coverage
    test_aggregation=TestAggregation.MEAN,        # Base models for the test set
    branch_scope=BranchScope.CURRENT_ONLY,        # ALL_BRANCHES is accepted after a merge
    min_coverage_ratio=1.0,                       # Minimum validated share (not with STRICT)
    allow_no_cv=False,                            # Accept a pipeline without a splitter
)
```

## Usage Patterns

### Pattern 1: Named Source Selection

```python
pipeline = [
    MinMaxScaler(),
    KFold(n_splits=5, shuffle=True, random_state=42),
    {"model": PLSRegression(n_components=3), "name": "PLS_3"},
    {"model": PLSRegression(n_components=5), "name": "PLS_5"},
    {"model": PLSRegression(n_components=10), "name": "PLS_10"},
    RandomForestRegressor(n_estimators=100),  # Not selected

    # Only use the PLS models
    {"model": MetaModel(model=Ridge(), source_models=["PLS_3", "PLS_5", "PLS_10"])},
]
```

### Pattern 2: Top-K Selection

Keep the best models of a branch:

```python
pipeline = [
    KFold(n_splits=5, shuffle=True, random_state=42),
    {"branch": [
        [
            {"model": PLSRegression(n_components=3), "name": "PLS_3"},
            {"model": PLSRegression(n_components=5), "name": "PLS_5"},
            {"model": PLSRegression(n_components=10), "name": "PLS_10"},
        ],
        [RandomForestRegressor(n_estimators=50)],
    ]},
    # The two best PLS models by validation R², and the forest
    {"merge": {"predictions": [
        {"branch": 0, "select": {"top_k": 2}, "metric": "r2"},
        {"branch": 1},
    ]}},
    {"model": Ridge()},
]
```

Without a `metric`, `select` ranks regressors by RMSE and classifiers by
balanced accuracy.

### Pattern 3: Minimum Coverage

Stop the run when the outer folds validate less than 80% of the training rows:

```python
from nirs4all.operators.models import StackingConfig, CoverageStrategy, TestAggregation

config = StackingConfig(
    coverage_strategy=CoverageStrategy.DROP_INCOMPLETE,  # Check the outer coverage
    test_aggregation=TestAggregation.WEIGHTED_MEAN,      # Weight by performance
    min_coverage_ratio=0.8,                              # At least 80% validated
)

pipeline = [
    MinMaxScaler(),
    KFold(n_splits=5, shuffle=True, random_state=42),
    PLSRegression(n_components=5),
    RandomForestRegressor(n_estimators=50),
    {"model": MetaModel(model=Ridge(), stacking_config=config)},
]
```

### Pattern 4: Branch Stacking

Stack models from preprocessing branches:

```python
from n4m.roles import FirstDerivative, SecondDerivative

pipeline = [
    MinMaxScaler(),
    KFold(n_splits=5, shuffle=True, random_state=42),

    {"branch": [
        [PLSRegression(n_components=5)],                     # Raw
        [FirstDerivative(), PLSRegression(n_components=5)],  # D1
        [SecondDerivative(), PLSRegression(n_components=5)], # D2
    ]},

    {"merge": "predictions"},

    # Stack all branch models
    {"model": Ridge()},
]
```

### Pattern 5: Multi-Level Stacking

Name the models of each level:

```python
pipeline = [
    MinMaxScaler(),
    KFold(n_splits=5, shuffle=True, random_state=42),

    # Level 0: base models
    {"model": PLSRegression(n_components=5), "name": "PLS_L0"},
    {"model": RandomForestRegressor(n_estimators=50), "name": "RF_L0"},

    # Level 1: reads the two base models
    {"model": MetaModel(model=Ridge(), source_models=["PLS_L0", "RF_L0"]), "name": "Meta_L1"},

    # Level 2: reads the base models and Meta_L1
    {"model": MetaModel(model=Ridge(alpha=0.1), source_models="all"), "name": "Meta_L2"},
]
```

At level 2 and above, `source_models="all"` reads every earlier model, base
models included. Use `source_models=["Meta_L1"]` to read the level below only.

### Pattern 6: Classification Stacking

Stack classification models:

```python
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

pipeline = [
    MinMaxScaler(),
    KFold(n_splits=5, shuffle=True, random_state=42),

    RandomForestClassifier(n_estimators=50),
    LinearDiscriminantAnalysis(),

    # Stack with probabilities
    {"model": MetaModel(
        model=LogisticRegression(),
        use_proba=True,  # Use class probabilities as features
    )},
]
```

With two classes, each base model gives one column, the probability of the second class. With three classes or more, it gives one column for each class. These are the columns of scikit-learn's `StackingClassifier`.

`TestAggregation.WEIGHTED_MEAN` averages the outputs of the fold models. With three classes or more, it needs `use_proba=True` and base models with `predict_proba`. The run is refused otherwise, because the average of class numbers is not a class.

With `use_proba=False`, each base model gives one column, the number of the predicted class in the sorted class names. With three classes or more, a linear last model reads these numbers as an order, so its result depends on the names. Prefer `use_proba=True`.

## Best Practices

### ✅ DO

- **Always use cross-validation** - Stacking requires OOF predictions
- **Set random_state** - Ensure reproducibility
- **Start simple** - Begin with default settings, then tune
- **Use diverse base models** - Mix linear and non-linear models
- **Test on held-out data** - Validate improvement on unseen data

### ❌ DON'T

- **Stack too many models** - Diminishing returns, consider top-K
- **Ignore base model quality** - Bad base models hurt stacking
- **Use complex meta-learner** - Simple models (Ridge, Linear) often best
- **Forget the outer coverage** - `ShuffleSplit` leaves rows without validation, and the default does not report it
- **Over-engineer** - Sometimes a single good model is enough
- **Leave repeated scans to scikit-learn's inner folds** - An estimator with its own `cv` (`StackingRegressor`, `GridSearchCV`, `RidgeCV`) draws them by rows, so scans of one sample can be on both sides. nirs4all warns when the dataset declares repetitions. Both forms on this page keep the scans together when the split step names their column: `{"split": KFold(5), "group_by": "sample_id"}`. They refuse a declared repetition

## Troubleshooting

### Common Errors

**"No source models found"**
```
Solution: Ensure base models are defined before MetaModel in pipeline
```

**"stacking OOF coverage ratio ... is below minimum required ..."**
```
Solution:
1. Use KFold or another splitter that validates every row
2. Or lower min_coverage_ratio
```

**"This MetaModel over earlier models does not run"**
```
Solution: Place all preprocessing steps before the last base model, and use
existing model names in source_models. The message lists these names
```

**"No fold data found"**
```
Solution: Ensure cross-validation splitter is before base models
```

### Debugging Tips

1. **Check result properties**:
   ```python
   result = nirs4all.run(pipeline=pipeline, dataset=dataset, name="Stacking")
   print(f"Best RMSE: {result.best_rmse:.4f}")
   print(f"Best R²: {result.best_r2:.4f}")
   ```

2. **Inspect top models**:
   ```python
   # After run
   for entry in result.top(5):
       print(f"{entry['model_name']}, fold {entry['fold_id']}: {entry['val_score']:.4f}")
   ```

3. **Export best model**:
   ```python
   result.export("stacking_model.n4a")
   ```

## API Reference

### MetaModel

```python
class MetaModel:
    """
    Meta-model operator for stacked generalization.

    Parameters
    ----------
    model : estimator
        Sklearn-compatible meta-learner (e.g., Ridge, LogisticRegression)
    source_models : str or list
        Source model selection:
        - "all": Use all previous models (default)
        - ["PLS_3", "PLS_5"]: Use the models with these names. A model
          without a name is called by its class
    use_proba : bool
        For classification: use probabilities instead of predictions
    stacking_config : StackingConfig
        Configuration for coverage and aggregation strategies
    """
```

### StackingConfig

```python
@dataclass
class StackingConfig:
    """
    Configuration for meta-model stacking behavior.

    Attributes
    ----------
    coverage_strategy : CoverageStrategy
        Whether to check the share of rows that the outer folds validate
    test_aggregation : TestAggregation
        Which base models give the test features
    branch_scope : BranchScope
        CURRENT_ONLY, or ALL_BRANCHES after {"merge": "predictions"}
    min_coverage_ratio : float
        Minimum share of training rows validated by the outer folds
        (0.0-1.0). Keep 1.0 with STRICT, which does not check it.
    allow_no_cv : bool
        Accept a pipeline without a cross-validation splitter
    """
```

### Enums

```python
class CoverageStrategy(Enum):
    STRICT = "strict"                        # No check of the outer coverage
    DROP_INCOMPLETE = "drop_incomplete"      # These four check min_coverage_ratio
    IMPUTE_ZERO = "impute_zero"
    IMPUTE_MEAN = "impute_mean"
    IMPUTE_FOLD_MEAN = "impute_fold_mean"

class TestAggregation(Enum):
    MEAN = "mean"                  # Base models refitted on all training rows
    WEIGHTED_MEAN = "weighted"     # Fold models, weighted by validation scores
    BEST_FOLD = "best"             # The best fold model only

class BranchScope(Enum):
    CURRENT_ONLY = "current_only"  # The default, and the only value that a run accepts
    ALL_BRANCHES = "all_branches"
    SPECIFIED = "specified"
```

## See Also

- {doc}`branching` - Pipeline branching for preprocessing variations
- {doc}`writing_pipelines` - General pipeline usage
- {doc}`/reference/pipeline_syntax` - Complete pipeline syntax reference

```{seealso}
**Related Examples:**
- [U03: Stacking Ensembles](../../../examples/user/04_models/U03_stacking_ensembles.py) - StackingRegressor, VotingRegressor, meta-learners
- [D05: Meta Stacking](../../../examples/developer/01_advanced_pipelines/D05_meta_stacking.py) - Advanced stacking with MetaModel and StackingConfig
- [D03: Merge Basics](../../../examples/developer/01_advanced_pipelines/D03_merge_basics.py) - Prediction merging for stacking
```

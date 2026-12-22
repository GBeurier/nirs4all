# Meta-Model Stacking User Guide

## Overview

Meta-model stacking (stacked generalization) is an ensemble technique that combines predictions from multiple base models using a second-level "meta-learner". This approach often improves prediction accuracy by leveraging the complementary strengths of different models.

In nirs4all, the `MetaModel` operator provides a flexible, robust implementation of stacking that:

- **Prevents data leakage** through out-of-fold (OOF) predictions
- **Supports flexible source selection** (all, explicit, top-K, diversity)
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
| Explicit | `source_models=["Model1", "Model2"]` | Use specific named models |
| Top-K | `source_models={"top_k": 3, "metric": "r2"}` | Best N models by metric |
| Diversity | `source_models={"diversity": True, "max_models": 5}` | Diverse model selection |

### Coverage Strategies

The meta-model never learns from a missing prediction. DAG-ML computes the out-of-fold predictions of the base models with inner folds, which cover every row that the meta-model learns from. It drops no row and fills no value.

The outer folds can still leave training rows without validation. `ShuffleSplit(n_splits=5, test_size=0.2)` validates about two thirds of them. The cross-validation score then covers only these rows. The coverage strategy decides whether the run accepts this:

| Strategy | Training rows that no outer fold validates |
|----------|----------|
| `CoverageStrategy.STRICT` (default) | Accepted, without a message |
| `DROP_INCOMPLETE`, `IMPUTE_ZERO`, `IMPUTE_MEAN`, `IMPUTE_FOLD_MEAN` | The run stops when the validated share of the training rows is below `min_coverage_ratio` |

These names describe an older method, and are kept for existing recipes. The last four strategies give the same numbers as `STRICT` when the run is accepted. To require that every training row is validated, use `DROP_INCOMPLETE` with `min_coverage_ratio=1.0`, or use a k-fold splitter.

A `MetaModel` placed after `{"merge": "predictions"}` accepts only `STRICT`. The run refuses the other strategies there.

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
    model,                    # Required: sklearn-compatible meta-learner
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
    branch_scope=BranchScope.CURRENT_ONLY,        # Which branches to use
    min_coverage_ratio=1.0,                       # Minimum validated share (not with STRICT)
    allow_no_cv=False,                            # Allow non-CV pipelines
)
```

## Usage Patterns

### Pattern 1: Named Source Selection

Select specific models by name:

```python
pipeline = [
    MinMaxScaler(),
    KFold(n_splits=5, shuffle=True, random_state=42),
    {"model": PLSRegression(n_components=3), "name": "PLS_3"},
    {"model": PLSRegression(n_components=5), "name": "PLS_5"},
    {"model": PLSRegression(n_components=10), "name": "PLS_10"},
    RandomForestRegressor(n_estimators=100),  # Not selected

    # Only use PLS models
    {"model": MetaModel(
        model=Ridge(),
        source_models=["PLS_3", "PLS_5", "PLS_10"],
    )},
]
```

### Pattern 2: Top-K Selection

Automatically select best models:

```python
pipeline = [
    MinMaxScaler(),
    KFold(n_splits=5, shuffle=True, random_state=42),
    # Many base models...
    PLSRegression(n_components=3),
    PLSRegression(n_components=5),
    PLSRegression(n_components=10),
    RandomForestRegressor(n_estimators=50),
    GradientBoostingRegressor(n_estimators=50),

    # Select top 3 by validation R²
    {"model": MetaModel(
        model=Ridge(),
        source_models={"top_k": 3, "metric": "r2"},
    )},
]
```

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
    {"model": MetaModel(model=Ridge(), stacking_config=config)},
]
```

### Pattern 4: Branch Stacking

Stack models from preprocessing branches:

```python
from n4m.roles import FirstDerivative, SecondDerivative
from nirs4all.operators.models import MetaModel, StackingConfig, BranchScope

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
    {"model": MetaModel(
        model=Ridge(),
        stacking_config=StackingConfig(
            branch_scope=BranchScope.ALL_BRANCHES,
        ),
    )},
]
```

### Pattern 5: Multi-Level Stacking

Create hierarchical stacking:

```python
pipeline = [
    MinMaxScaler(),
    KFold(n_splits=5, shuffle=True, random_state=42),

    # Level 0: Base models
    {"model": PLSRegression(n_components=3), "name": "PLS_L0"},
    {"model": PLSRegression(n_components=10), "name": "PLS10_L0"},
    RandomForestRegressor(n_estimators=50),

    # Level 1: Stack PLS models only
    {"model": MetaModel(
        model=Ridge(),
        source_models=["PLS_L0", "PLS10_L0"],
    ), "name": "Meta_L1"},

    # Level 2: Final meta-model
    {"model": MetaModel(
        model=Lasso(alpha=0.1),
    ), "name": "Meta_L2"},
]
```

### Pattern 6: Classification Stacking

Stack classification models:

```python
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

With two classes, each base model gives the probability of the second class. With three classes or more, it gives the probability of the first class only. The other classes are not passed on, and the result depends on the class that comes first. Compare with `use_proba=False` in this case.

`TestAggregation.WEIGHTED_MEAN` averages the outputs of the fold models. Use it with `use_proba=True` for classification: without it, it averages class numbers.

## Best Practices

### ✅ DO

- **Always use cross-validation** - Stacking requires OOF predictions
- **Set random_state** - Ensure reproducibility
- **Start simple** - Begin with default settings, then tune
- **Use diverse base models** - Mix linear and non-linear models
- **Name your models** - Makes source selection clearer
- **Test on held-out data** - Validate improvement on unseen data

### ❌ DON'T

- **Stack too many models** - Diminishing returns, consider top-K
- **Ignore base model quality** - Bad base models hurt stacking
- **Use complex meta-learner** - Simple models (Ridge, Linear) often best
- **Forget the outer coverage** - `ShuffleSplit` leaves rows without validation, and the default does not report it
- **Over-engineer** - Sometimes a single good model is enough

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

**"Source model not found: ModelName"**
```
Solution: Verify model names match exactly (case-sensitive)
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
       print(f"{entry.name}: RMSE={entry.rmse:.4f}")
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
    source_models : str, list, or dict
        Source model selection:
        - "all": Use all previous models (default)
        - ["name1", "name2"]: Use specific named models
        - {"top_k": N, "metric": "r2"}: Use top N by metric
        - {"diversity": True}: Use diverse selection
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
        Which branches contribute source models
    min_coverage_ratio : float
        Minimum share of training rows validated by the outer folds
        (0.0-1.0). Keep 1.0 with STRICT, which does not check it.
    allow_no_cv : bool
        Allow stacking without cross-validation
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
    CURRENT_ONLY = "current_only"  # Only current branch
    ALL_BRANCHES = "all_branches"  # All branches
    SPECIFIED = "specified"        # Explicitly listed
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

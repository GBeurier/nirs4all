# Using Generators for Hyperparameter Exploration

## Overview

Generators allow you to explore multiple pipeline variants without writing repetitive code. Instead of manually creating dozens of similar pipelines, you use special keywords to express the search space compactly.

nirs4all supports **8 generator keywords** for different exploration patterns:

| Generator | Purpose | Example Count |
|-----------|---------|---------------|
| `_or_` | Simple alternatives | 3 options → 3 variants |
| `_range_` | Linear numeric sweep | [1, 10] → 10 variants |
| `_log_range_` | Logarithmic sweep | [0.001, 1, 4] → 4 variants |
| `_grid_` | Full grid search (Cartesian product) | 3×2 → 6 variants |
| `_cartesian_` | Pipeline stage combinations | [A,B] × [X,Y] → 4 pipelines |
| `_zip_` | Parallel iteration (paired) | 3 pairs → 3 variants |
| `_chain_` | Sequential ordered choices | 5 configs → 5 variants |
| `_sample_` | Random sampling | 100 space → 20 samples |

**When to use generators:**
- Exploring preprocessing combinations (SNV vs MSC vs Detrend)
- Hyperparameter optimization (n_components, learning rates, regularization)
- Ablation studies (progressive feature addition)
- Random search in large spaces

---

## Basic Generators

### `_or_` - Simple Alternatives

**Use case**: Try different preprocessing methods, models, or discrete options.

```python
from n4m import roles
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

# Instead of manually creating 3 pipelines...
pipeline = [
    KFold(n_splits=3, shuffle=True, random_state=42),
    {"_or_": [roles.SNV(), roles.MSC(), roles.Detrend()]},  # Try each option
    {"model": PLSRegression(n_components=10)},
]

result = nirs4all.run(pipeline, dataset="sample_data/regression.yaml")

# fold_id="avg" gives one row for each variant, best first
for row in result.top(10, fold_id="avg"):
    print(row["preprocessings"], row["val_score"])
# → 3 variants: SNV, MSC, Detrend
```

**Key features:**
- Each item in the list becomes a separate variant
- An item can be a list of steps: `{"_or_": [roles.SNV(), [roles.SNV(), roles.SavitzkyGolay()]]}`
- The best variant is chosen on the validation score, so give the pipeline a splitter
- Can use classes, instances, or dicts
- Order doesn't matter (may be shuffled if using `count`)

### `_range_` - Parameter Sweep

**Use case**: Sweep numeric parameters linearly (n_components, window sizes, polynomial orders).

```python
# Linear sweep from 5 to 20 with step 5
pipeline = [
    roles.SNV(),
    {"n_components": {"_range_": [5, 20, 5]}, "model": PLSRegression}
]
# → 4 variants: n_components = 5, 10, 15, 20

# Alternative dict syntax
pipeline = [
    roles.SNV(),
    {"n_components": {"_range_": {"from": 5, "to": 20, "step": 5}},
     "model": PLSRegression}
]
```

**Key features:**
- Inclusive range: `[1, 5]` → `[1, 2, 3, 4, 5]`
- Default step is 1
- Use for: n_components, window sizes, polynomial orders

---

## Advanced Generators

### `_log_range_` - Logarithmic Sweep

**Use case**: Sweep parameters spanning multiple orders of magnitude (learning rates, regularization, decay).

```python
from sklearn.linear_model import Ridge

# Regularization search over 4 orders of magnitude
pipeline = [
    roles.SNV(),
    {"alpha": {"_log_range_": [0.0001, 10, 8]}, "model": Ridge}
]
# → 8 variants: alpha ≈ 0.0001, 0.0005, 0.0027, 0.014, 0.072, 0.37, 1.9, 10

# One value for each power of ten
pipeline = [
    roles.SNV(),
    {"alpha": {"_log_range_": [0.0001, 10, 6]}, "model": Ridge}
]
# → 6 variants: alpha = 0.0001, 0.001, 0.01, 0.1, 1, 10
```

**Why log scale?**
- Six values at equal distances between 0.0001 and 10: 0.0001, 2, 4, 6, 8, 10 (one small value)
- `_log_range_`: `[0.0001, 10, 6]` → 0.0001, 0.001, 0.01, 0.1, 1, 10 (as many small values as large ones)

The third number of `_log_range_` is the number of values. In `_range_` it is the step.

**Key features:**
- Default base is 10 (can customize: `{"base": 2}`)
- Use for: learning rates, regularization (alpha, lambda), decay factors

### `_cartesian_` - Pipeline Stage Combinations

**Use case**: Generate all combinations of sequential preprocessing stages, then optionally select a subset.

```python
from n4m import roles
from n4m.roles import FirstDerivative

# Generate all 3×2×2 = 12 complete preprocessing pipelines
pipeline = [
    {"_cartesian_": [
        {"_or_": [roles.SNV(), roles.MSC(), roles.EMSC()]},           # Stage 1: Scatter correction
        {"_or_": [FirstDerivative(), None]},        # Stage 2: Derivative
        {"_or_": [roles.Detrend(polyorder=1), None]}          # Stage 3: Detrending
    ]},
    PLSRegression(n_components=10)
]
# → 12 variants: all combinations of [stage1, stage2, stage3]

# Select subset: pick 5 random complete pipelines
pipeline = [
    {"_cartesian_": [
        {"_or_": [roles.SNV(), roles.MSC(), None]},
        {"_or_": [FirstDerivative(), None]},
    ], "pick": 1, "count": 5},  # Pick 1 pipeline per selection, 5 total
    PLSRegression(n_components=10)
]
# → 5 randomly selected complete preprocessing pipelines
```

**Difference from `_grid_`:**
- `_cartesian_`: Produces **lists** (pipeline stages) → `[SNV(), Deriv1()]`
- `_grid_`: Produces **dicts** (parameters) → `{"alpha": 0.1, "beta": 2}`

**Key features:**
- First generates all stage combinations
- Then applies `pick` or `arrange` to select subset
- Ideal for preprocessing pipeline exploration

### `_grid_` - Full Grid Search

**Use case**: Exhaustive search over all parameter combinations (like sklearn's `ParameterGrid`).

```python
# 3×2 = 6 parameter combinations
pipeline = [
    {"_grid_": {
        "n_components": [5, 10, 15],
        "scale": [True, False]
    }, "model": PLSRegression}
]
# → 6 variants: all (n_components, scale) pairs

# Nested generators in grid
pipeline = [
    {"_grid_": {
        "n_components": {"_range_": [5, 20, 5]},  # [5, 10, 15, 20]
        "scale": [True, False]
    }, "model": PLSRegression}
]
# → 4 × 2 = 8 variants
```

The names in the grid are parameters of the model. To combine a grid with several
preprocessings, put an `_or_` step before the model.

**Caution**: Exponential explosion!
- 3 params with 5 values each → 5³ = 125 variants
- Use `count` to limit: `{"_grid_": {...}, "count": 50}`

### `_zip_` - Parallel Iteration

**Use case**: Parameters that should vary **together**, not independently. Avoids combinatorial explosion.

```python
from sklearn.linear_model import ElasticNet

# Paired hyperparameters (3 pairs, not 3×3=9 combinations)
pipeline = [
    {"_zip_": {
        "alpha": [0.1, 1.0, 10.0],
        "l1_ratio": [0.2, 0.5, 0.8]  # Paired with alpha by position
    }, "model": ElasticNet}
]
# → 3 variants: (0.1, 0.2), (1.0, 0.5), (10.0, 0.8)
```

**Comparison with `_grid_`:**

```python
from nirs4all_core.generator import expand_spec

# _zip_: 3 paired configurations
expand_spec({"_zip_": {"x": [1, 2, 3], "y": ["A", "B", "C"]}})
# → [{"x": 1, "y": "A"}, {"x": 2, "y": "B"}, {"x": 3, "y": "C"}]

# _grid_: 3×3 = 9 all-combinations
expand_spec({"_grid_": {"x": [1, 2, 3], "y": ["A", "B", "C"]}})
# → [{"x": 1, "y": "A"}, {"x": 1, "y": "B"}, ..., {"x": 3, "y": "C"}]
```

**Key features:**
- Pairs values at same index (like Python's `zip()`)
- Shortest list determines number of variants
- Use when parameters have semantic relationship

### `_chain_` - Sequential Choices

**Use case**: Preserve exact order of configurations. Ideal for ablation studies or progressive experiments.

```python
# Progressive complexity study (order matters!)
pipeline = [
    {"_chain_": [
        None,                               # Baseline: no preprocessing
        roles.SNV(),                              # Add SNV
        [roles.SNV(), roles.FirstDerivative()],   # Add derivative
        [roles.SNV(), roles.SecondDerivative()],  # Use 2nd derivative instead
    ]},
    PLSRegression(n_components=10)
]
# → 4 variants in exact order (not randomized)
```

**vs `_or_`:**
- `_or_`: May shuffle order if using `count`
- `_chain_`: **Always** preserves order

**Key features:**
- Guaranteed sequential order
- Useful for ablation studies
- Readable progressive experiments

### `_sample_` - Random Sampling

**Use case**: Random search in large spaces. More efficient than grid search for high-dimensional problems.

```python
from sklearn.linear_model import Ridge

# Uniform sampling: 20 random values between 0.1 and 10
pipeline = [
    {"alpha": {"_sample_": {
        "distribution": "uniform",
        "from": 0.1,
        "to": 10.0,
        "num": 20
    }}, "model": Ridge}
]
# → 20 variants with random alpha values

# Log-uniform sampling (better for regularization and learning rates)
pipeline = [
    {"alpha": {"_sample_": {
        "distribution": "log_uniform",
        "from": 1e-4,
        "to": 10.0,
        "num": 20
    }}, "model": Ridge}
]
# → 20 variants, with as many small values as large ones

# Random choice from categorical options
pipeline = [
    {"_sample_": {
        "distribution": "choice",
        "values": [roles.SNV(), roles.MSC(), roles.Detrend()],
        "num": 2
    }},
    {"model": Ridge()}
]
# → 2 random selections from 3 options (the same option can be drawn twice)
```

**Distributions:**
- `uniform`: Even probability across range
- `log_uniform`: Even probability on log scale (for learning rates)
- `normal`/`gaussian`: Normal distribution
- `choice`: Random selection from list

**Reproducibility**: Put `_seed_` beside `_sample_` to draw the same values every time:
```python
{"alpha": {"_sample_": {"distribution": "uniform", "from": 0.1, "to": 10.0, "num": 20},
           "_seed_": 42},
 "model": Ridge}
```

---

## Combining Generators

### Multiple Generators = Cartesian Product

```python
from n4m import roles
# 3 preprocessing × 4 n_components = 12 variants
pipeline = [
    {"_or_": [roles.SNV(), roles.MSC(), roles.Detrend()]},           # 3 options
    {"n_components": {"_range_": [5, 20, 5]},      # 4 values
     "model": PLSRegression}
]
# → 12 total variants
```

### Nested Generators

```python
from n4m import roles
# Grid with nested _or_
pipeline = [
    {"_grid_": {
        "scale": {"_or_": [True, False]},  # Expanded first
        "n_components": [5, 10, 15]
    }, "model": PLSRegression}
]
# → 2 × 3 = 6 variants
```

### Complex Pipeline with Multiple Generator Levels

```python
from n4m import roles
# Realistic hyperparameter search
pipeline = [
    # Preprocessing: 3 options
    {"_or_": [roles.SNV(), roles.MSC(), None]},

    # Smoothing: 2 options
    {"_or_": [
        roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=0, mode="interp"),
        None  # No smoothing
    ]},

    # Model grid: 4×2 = 8 combinations
    {"_grid_": {
        "n_components": {"_range_": [5, 20, 5]},
        "scale": [True, False]
    }, "model": PLSRegression}
]
# → 3 preprocessing × 2 smoothing × 8 model configs = 48 variants
```

---

## Performance Considerations

### Combinatorial Explosion Warning

```python
# Bad: 10 × 10 × 10 × 10 = 10,000 variants!
{"_grid_": {
    "param1": {"_range_": [1, 10]},
    "param2": {"_range_": [1, 10]},
    "param3": {"_range_": [1, 10]},
    "param4": {"_range_": [1, 10]}
}}
```

**Solutions:**
1. **Use `count` to limit**: `{"_grid_": {...}, "count": 100}`
2. **Use `_sample_` instead**: Random search 100 points
3. **Use `_zip_` for correlated parameters**
4. **Progressive refinement**: Coarse grid → fine grid around best

### Counting Variants Before Execution

`count_combinations` counts the variants of a recipe that names its operators by their
import paths, and `nirs4all recipe-check` those of a recipe file:

```python
from nirs4all_core.generator import count_combinations

pipeline = [
    {"_or_": ["n4m.roles.SNV", "n4m.roles.MSC"]},
    {"_grid_": {
        "n_components": {"_range_": [5, 20, 5]},
        "scale": [True, False]
    }, "model": "sklearn.cross_decomposition.PLSRegression"}
]

print(count_combinations(pipeline))  # 16
```

To read what a recipe generates before a run, ask what each variant changes from the first one:

```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from nirs4all_core.generator import describe_variants

told = describe_variants([MinMaxScaler(), {"model": Ridge, "alpha": {"_or_": [0.1, 1, 10]}}])
told["first"]     # ['MinMaxScaler()', 'Ridge(alpha=0.1)']
told["variants"]  # [[], ['step 2 (Ridge): alpha 1, was 0.1'], ['step 2 (Ridge): alpha 10, was 0.1']]
```

`nirs4all recipe-variants --input pipeline.yaml` gives the same for a recipe file.

The number of columns after each step is known before a run too, from the numbers of columns or from a dataset:

```python
import nirs4all_core
from sklearn.decomposition import PCA

told = nirs4all_core.pipeline_columns(20, [StandardScaler(), PCA(n_components=5), Ridge()], host=nirs4all_core.SklearnHost())
[step["gives"] for step in told["steps"]]  # exact 20, exact 5, unknown
told["refusal"]                            # None, or why no variant can be fitted
```

The form is `exact`, `at_most` or `unknown`. An operator of your own is `unknown` until it has an attribute `columns`,
such as `{"form": "exact", "columns": 5}`, and the result of a run has the real number. `exact` is a promise for every
fit: `run` refuses a recipe before the first fit when each of its variants asks for more components than it has columns.

---

## When a Variant Fails

A variant is left out of the comparison when one of its steps or its model gives an error in
cross-validation, or predicts a value that is not a finite number, even in one fold. The other
variants keep the scores that they have without it, and the best is chosen among them:

```python
pipeline = [
    KFold(n_splits=3),
    {"model": PLSRegression(), "_grid_": {"n_components": [2, 5, 1000]}},
]
result = nirs4all.run(pipeline, dataset="sample_data/regression.yaml")
print(result.warnings)
```

One warning names the variants that failed, with the error and the fold:

```text
1 of 3 variants failed and is not in the comparison: ... "n_components":1000 (ValueError:
`n_components` upper bound is 87. Got 1000 instead. Reduce `n_components`, ...). The best
variant is chosen among the 2 that worked.
```

A search with `finetune_params` goes on in the same way after a trial that fails. This trial is in
`result.searches`, with its `status`.

The run still stops:

- when no variant works, with the first error;
- when the error does not come from a step or a model: a wrong recipe, a missing package, or too little memory;
- when the best variant fails in its final training on all samples;
- when the choices are before a sample augmentation.

---

## Best Practices

### 1. Start Small, Scale Up

```python
from n4m import roles
# Phase 1: Quick exploration (few variants)
pipeline = [
    {"_or_": [roles.SNV(), roles.MSC()]},  # 2 options
    {"n_components": {"_or_": [5, 10, 15]}, "model": PLSRegression}  # 3 options
]
# → 6 variants, runs fast

# Phase 2: Fine-tune best region
best_preprocessing = roles.SNV()  # From Phase 1
pipeline = [
    best_preprocessing,
    {"n_components": {"_range_": [8, 12]}, "model": PLSRegression}  # Fine sweep
]
# → 5 variants
```

### 2. Use Appropriate Generator for the Task

| Task | Use | Don't Use |
|------|-----|-----------|
| Discrete options | `_or_` | `_range_` |
| Linear sweep | `_range_` | `_log_range_` |
| Exponential sweep | `_log_range_` | `_range_` |
| All combinations | `_grid_` | Nested `_or_` |
| Paired parameters | `_zip_` | `_grid_` |
| Large spaces | `_sample_` | `_grid_` |
| Ordered experiments | `_chain_` | `_or_` |

### 3. Use Constraints to Prune Invalid Combinations

```python
# Pick 2 steps out of 3, but never SNV together with MSC
pipeline = [
    {"_or_": [roles.SNV, roles.MSC, roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")],
     "_mutex_": [[roles.SNV, roles.MSC]],  # Mutual exclusion
     "pick": 2},
    {"model": PLSRegression(n_components=10)}
]
# → [SNV, SavitzkyGolay] and [MSC, SavitzkyGolay]
```

Write each member of a constraint exactly as it is written in `_or_`: the same class,
the same instance settings or the same full name. A name that is not in the list, such
as `"SNV"` here, matches nothing and gives no message.

See [generator_keywords.md](../../reference/generator_keywords.md) for constraint keywords.

### 4. Progressive Complexity

```python
# Ablation study: baseline → +SNV → +smoothing → +derivative
pipeline = [
    {"_chain_": [
        None,
        roles.SNV(),
        [roles.SNV(), roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp")],
        [roles.SNV(), roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"), roles.FirstDerivative()]
    ]},
    PLSRegression(n_components=10)
]
```

### 5. Use Presets for Reusable Patterns

```python
from nirs4all_core.generator import resolve_presets

presets = {"pls_search": {
    "_grid_": {
        "n_components": {"_range_": [5, 20, 5]},
        "scale": [True, False]
    },
    "model": PLSRegression
}}

# Use in multiple pipelines
pipeline = [
    roles.SNV(),
    {"_preset_": "pls_search"}
]

# Resolve before execution
resolved_pipeline = resolve_presets(pipeline, presets)
```

---

## Complete Example: Realistic Hyperparameter Search

```python
from n4m import roles
import nirs4all
from n4m.roles import FirstDerivative
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

# Define search space
pipeline = [
    # Cross-validation
    KFold(n_splits=5, shuffle=True, random_state=42),

    # Preprocessing: 3 scatter corrections
    {"_or_": [roles.SNV(), roles.MSC(), None]},

    # Optional derivative
    {"_or_": [FirstDerivative(), None]},

    # Model: grid search over n_components and scaling
    {"_grid_": {
        "n_components": {"_range_": [5, 20, 5]},  # [5, 10, 15, 20]
        "scale": [True, False]
    }, "model": PLSRegression}
]

# Count total variants
# 3 scatter × 2 derivative × (4 n_components × 2 scale) = 48 variants

result = nirs4all.run(
    pipeline=pipeline,
    dataset="sample_data/regression.yaml",
    verbose=1
)

# One row for each variant, best first
variants = result.top(100, fold_id="avg")
print(f"Tested {len(variants)} variants")
print(f"Best preprocessing: {variants[0]['preprocessings']}")
print(f"RMSECV: {result.cv_best_score:.4f}")

# Export the best variant, trained again on all training samples
result.export("best_model.n4a")
```

---

## See Also

- {doc}`../../reference/generator_keywords` - Complete keyword reference
- {doc}`../../examples/developer` - Advanced generator examples (D01, D04)
- [examples/developer/02_generators/](https://github.com/GBeurier/nirs4all/tree/main/examples/developer/02_generators) - Runnable examples

```{seealso}
**Related Examples:**
- [D01: Generator Syntax](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/02_generators/D01_generator_syntax.py) - Basic generator syntax: `_or_`, `_range_`, `pick`, `arrange`
- [U01: Multi-Model](https://github.com/GBeurier/nirs4all/blob/main/examples/user/04_models/U01_multi_model.py) - Simple generator usage for model comparison
```

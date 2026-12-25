# Combination Generator Documentation

## Overview

The Combination Generator is a powerful Python utility that expands configuration specifications into all possible combinations based on flexible syntax rules. It supports basic combinations, size constraints, explicit selection semantics (`pick`/`arrange`), second-order permutations (`then_pick`/`then_arrange`), and stochastic sampling for efficient exploration of large configuration spaces.

## Core Concepts

### Basic "_or_" Combinations

The fundamental building block is the `"_or_"` key that defines a set of choices:

```python
{"_or_": ["A", "B", "C"]}
# Generates: ["A", "B", "C"]
```

### Selection Semantics: `pick` vs `arrange`

Two explicit keywords control how items are selected:

| Keyword | Meaning | Mathematical Basis | When to Use |
|---------|---------|-------------------|-------------|
| `pick` | Select N items, order doesn't matter | Combinations C(n, k) | Parallel/independent operations |
| `arrange` | Arrange N items in sequence, order matters | Permutations P(n, k) | Sequential/chained operations |

```python
# Unordered selection (combinations) - order doesn't matter
{"_or_": ["A", "B", "C"], "pick": 2}
# Generates: [["A", "B"], ["A", "C"], ["B", "C"]]
# C(3, 2) = 3 variants

# Ordered arrangement (permutations) - order matters
{"_or_": ["A", "B", "C"], "arrange": 2}
# Generates: [["A", "B"], ["A", "C"], ["B", "A"], ["B", "C"], ["C", "A"], ["C", "B"]]
# P(3, 2) = 6 variants
```

### Numeric Ranges

Generate sequences of numeric values using the `"_range_"` key:

```python
# Array syntax: [from, to, step] - step defaults to 1
{"_range_": [1, 5]}
# Generates: [1, 2, 3, 4, 5]

{"_range_": [0, 10, 2]}
# Generates: [0, 2, 4, 6, 8, 10]

# Dictionary syntax: {"from": start, "to": end, "step": step}
{"_range_": {"from": 1, "to": 5, "step": 2}}
# Generates: [1, 3, 5]

# With count sampling for large ranges
{"_range_": [1, 1000], "count": 10}
# Generates: 10 random values from 1 to 1000
```

### Second-Order Selection with `then_pick` / `then_arrange`

For hierarchical selection, use `then_pick` or `then_arrange` after a primary selection:

```python
# Step 1: pick=2 generates C(3,2) = 3 combinations: [A,B], [A,C], [B,C]
# Step 2: then_arrange=2 generates P(3,2) = 6 arrangements of those 3 items
{"_or_": ["A", "B", "C"], "pick": 2, "then_arrange": 2}

# Step 1: arrange=2 generates P(3,2) = 6 permutations
# Step 2: then_pick=2 generates C(6,2) = 15 combinations of those
{"_or_": ["A", "B", "C"], "arrange": 2, "then_pick": 2}
```

### Stochastic Sampling

Use `"count"` to randomly sample from large result sets:

```python
{"_or_": ["A", "B", "C", "D"], "pick": (2, 3), "count": 5}
# Generates: Random 5 combinations from all possible size 2-3 combinations
```

## Complete Syntax Reference

### Keywords

| Keyword | Description | Example |
|---------|-------------|---------|
| `_or_` | Choice between alternatives | `{"_or_": ["A", "B", "C"]}` |
| `_range_` | Numeric sequence generation | `{"_range_": [1, 10, 2]}` |
| `pick` | Unordered selection (combinations) | `{"_or_": [...], "pick": 2}` |
| `arrange` | Ordered arrangement (permutations) | `{"_or_": [...], "arrange": 2}` |
| `then_pick` | Apply combinations to primary results | `{"_or_": [...], "pick": 2, "then_pick": 2}` |
| `then_arrange` | Apply permutations to primary results | `{"_or_": [...], "pick": 2, "then_arrange": 2}` |
| `count` | Limit number of generated variants | `{"_or_": [...], "count": 10}` |

### Basic Features

| Syntax | Description | Example Output |
|--------|-------------|----------------|
| `{"_or_": ["A", "B", "C"]}` | All individual choices | `["A", "B", "C"]` |
| `{"_or_": ["A", "B", "C"], "pick": 2}` | Combinations of exactly 2 elements | `[["A", "B"], ["A", "C"], ["B", "C"]]` |
| `{"_or_": ["A", "B", "C"], "pick": (1, 3)}` | Combinations of 1 to 3 elements | `[["A"], ["B"], ["C"], ["A", "B"], ...]` |
| `{"_or_": ["A", "B", "C"], "arrange": 2}` | Permutations of exactly 2 elements | `[["A", "B"], ["A", "C"], ["B", "A"], ...]` |
| `{"_or_": ["A", "B", "C"], "count": 2}` | Random 2 choices | `["A", "C"]` (random) |

### Numeric Range Features

| Syntax | Description | Example Output |
|--------|-------------|----------------|
| `{"_range_": [1, 5]}` | Range from 1 to 5 (inclusive) | `[1, 2, 3, 4, 5]` |
| `{"_range_": [0, 10, 2]}` | Range with step=2 | `[0, 2, 4, 6, 8, 10]` |
| `{"_range_": {"from": 1, "to": 5}}` | Dictionary syntax | `[1, 2, 3, 4, 5]` |
| `{"_range_": {"from": 0, "to": 20, "step": 5}}` | Dictionary with step | `[0, 5, 10, 15, 20]` |
| `{"_range_": [1, 100], "count": 5}` | Random sampling from range | `[23, 67, 12, 89, 45]` (random) |

### Second-Order Selection

| Syntax | Description | Key Behavior |
|--------|-------------|--------------|
| `pick: 2, then_pick: 2` | Pick 2, then pick 2 from results | Primary: C(n,2), Secondary: C(primary,2) |
| `pick: 2, then_arrange: 2` | Pick 2, then arrange 2 from results | Primary: C(n,2), Secondary: P(primary,2) |
| `arrange: 2, then_pick: 2` | Arrange 2, then pick 2 from results | Primary: P(n,2), Secondary: C(primary,2) |
| `arrange: 2, then_arrange: 2` | Arrange 2, then arrange 2 from results | Primary: P(n,2), Secondary: P(primary,2) |

### Advanced Combinations

| Syntax | Description | Use Case |
|--------|-------------|----------|
| `{"_or_": [...], "pick": 2, "count": 4}` | Random 4 from combinations | Large space sampling |
| `{"_or_": [...], "arrange": 2, "then_pick": 2, "count": N}` | Second-order with count limit | Efficient exploration |

## Key Behavioral Rules

### 1. `pick` vs `arrange`

- **`pick`**: `["A", "B"]` = `["B", "A"]` (combinations - order doesn't matter)
- **`arrange`**: `["A", "B"]` ≠ `["B", "A"]` (permutations - order matters)

**Use case guidance:**
- Use `pick` for `concat_transform` (feature order doesn't matter)
- Use `pick` for `feature_augmentation` (parallel channels)
- Use `arrange` for sequential preprocessing steps
- Use `arrange` when the order of operations affects the result

### 2. Second-Order Selection Logic

With `then_pick` / `then_arrange`:
- Primary selection (`pick` or `arrange`) happens first
- Secondary selection (`then_pick` or `then_arrange`) is applied to primary results
- Each step can use int or tuple (from, to) for size specification

```python
# Example: pick 2 combinations, then arrange 2 of those
{"_or_": ["A", "B", "C"], "pick": 2, "then_arrange": 2}
# Step 1: C(3,2) = 3 combinations: [A,B], [A,C], [B,C]
# Step 2: P(3,2) = 6 arrangements of those 3 items
```

### 3. Count Sampling

- Always applies **after** all combinations are generated
- Uses random sampling without replacement
- Works with any selection configuration

## Functions

DAG-ML expands the generators, so every language gives the same variants in the same order.
In Python the functions are in `nirs4all.pipeline.config.generator`. A class or an instance in a
recipe comes back as the same object.

| Function | Result |
|----------|--------|
| `expand_spec(node, seed=None)` | Every variant |
| `expand_spec_iter(node, seed=None, sample_size=None)` | The variants one by one, or a random sample of them |
| `expand_spec_with_choices(node, seed=None)` | Every variant with the choices that gave it |
| `count_combinations(node)` | The number of variants, before `_mutex_`, `_requires_` and `_exclude_` remove some |
| `batch_iter(node, batch_size, seed=None)` | The variants in lists |
| `recipe_warnings(node)` | The members of `_mutex_`, `_requires_` and `_exclude_` that match no choice |
| `is_generator_node(node)` | Whether a mapping has a generator keyword |
| `register_preset`, `unregister_preset`, `list_presets`, `clear_presets`, `resolve_presets_recursive` | The presets of the process |
| `to_dataframe`, `summarize_configs`, `diff_configs`, `print_expansion_tree` | Views of an expansion |

A random draw without a seed uses the seed 0, and a warning says so. Give `seed`, or write `_seed_`
in the recipe, for other draws.

## Performance Planning

### Count Before Generate

**Always estimate first** for unknown configuration spaces:

```python
from nirs4all.pipeline.config.generator import expand_spec, count_combinations

# Safe workflow
config = [{"_or_": ["A", "B", "C", "D"], "pick": (1, 4), "then_pick": (1, 3)}]

# Step 1: Estimate without generating
estimated_count = count_combinations(config)
print(f"Would generate {estimated_count:,} combinations")

# Step 2: Decide based on count
if estimated_count > 10000:
    # Add count limit for large spaces
    config[0]["count"] = 1000
    print("Added count limit for safe sampling")

# Step 3: Generate safely
results = expand_spec(config)
```

### Smart Generation Utility

```python
def estimate_and_generate(config, max_safe=1000):
    from nirs4all.pipeline.config.generator import expand_spec, count_combinations

    estimated = count_combinations(config)
    if estimated <= max_safe:
        return expand_spec(config)
    else:
        print(f"Large space: {estimated:,}. Add count limit!")
        return None
```

## Usage Examples

The strings in these examples stand for your operators and settings. `expand_spec` only
builds the combinations: it does not check that a pipeline can run.

### Basic Pipeline Configuration

```python
from nirs4all.pipeline.config.generator import expand_spec

pipeline = [
    {"_or_": ["normalize", "standardize"]},
    {"model": {"_or_": ["svm", "rf", "xgb"], "pick": 2}},
    {"features": {"_or_": ["pca", "lda"], "count": 1}}
]

results = expand_spec(pipeline)
# Generates all combinations of preprocessing, 2 models, and 1 random feature method
```

### Hyperparameter Range Exploration

```python
# Systematic hyperparameter search
hyperparams = {
    "model_params": {
        "n_estimators": {"_range_": [50, 200, 25]},      # [50, 75, 100, 125, 150, 175, 200]
        "max_depth": {"_range_": {"from": 3, "to": 15, "step": 2}},  # [3, 5, 7, 9, 11, 13, 15]
        "learning_rate": {"_or_": [0.01, 0.1, 0.2]}
    }
}

results = expand_spec(hyperparams)
# Generates: 7 × 7 × 3 = 147 hyperparameter combinations
```

### Mixed Range and Choice Combinations

```python
# Combine different generation strategies
config = [
    {"preprocessing": {"_or_": ["minmax", "standard", "robust"]}},
    {"batch_size": {"_range_": [16, 128, 16]}},  # [16, 32, 48, 64, 80, 96, 112, 128]
    {"optimizer": {"_or_": ["adam", "sgd"]}},
    {"epochs": {"_range_": [10, 50, 10], "count": 3}}  # Random 3 values from [10, 20, 30, 40, 50]
]

results = expand_spec(config)
# Generates: 3 × 8 × 2 × 3 = 144 training configurations
```

### Complex second-Order Example

```python
config = [{"_or_": ["A", "B", "C", "D"], "arrange": (2, 4), "then_pick": (1, 3)}]
results = expand_spec(config)
# Generates:
# - First: every arrangement of 2 to 4 elements (60)
# - Then: every choice of 1 to 3 of those arrangements (36050)
```

### Numeric Range Integration

```python
# Combine ranges with other features
pipeline = [
    {"preprocessing": {"_or_": ["normalize", "standardize"]}},
    {"n_estimators": {"_range_": [10, 100, 10]}},  # [10, 20, 30, ..., 100]
    {"max_depth": {"_range_": {"from": 3, "to": 10, "step": 2}}}  # [3, 5, 7, 9]
]

results = expand_spec(pipeline)
# Generates all combinations of preprocessing × n_estimators × max_depth
```

### Stochastic Exploration

```python
config = [{"_or_": ["method1", "method2", "method3", "method4"],
           "arrange": (1, 4),
           "then_pick": 3,
           "count": 10}]
results = expand_spec(config)
# Random 10 samples from potentially thousands of combinations
```

## Performance Considerations

### Complexity Analysis

- **Basic OR**: O(n) where n = number of choices
- **Size constraints**: O(C(n,k)) where k = size, n = choices
- **Second-order**: O(P(n,k) × C(P,m)) where P = inner permutations, m = outer size
- **Numeric ranges**: O((end-start)/step + 1) - very efficient even for large ranges
- **Count sampling**: O(min(count, total_combinations))

### Memory Optimization

- Use `count` parameter for large combination spaces
- Consider tuple ranges instead of generating all intermediate sizes
- Second-order combinations can grow exponentially - use count limits

### Best Practices

1. **Estimate first**: Always use `count_combinations()` before generating
2. **Use count limits**: For spaces >1000 combinations, use count sampling
3. **Profile configurations**: Build up complexity incrementally
4. **Smart generation**: Use estimation utilities for safe workflows

## Error Handling

### Common Issues

- **Memory errors**: Use count limits for large spaces
- **Type errors**: Ensure OR values are compatible with context
- **Size errors**: Size cannot exceed number of available choices
- **Empty results**: Check that size constraints are satisfiable

### Debug Tips

```python
# Check combination count first
config = [{"_or_": ["A", "B", "C"], "pick": 2, "then_pick": 2}]
results = expand_spec(config)
print(f"Total combinations: {len(results)}")

# Test range counting vs generation
range_config = {"_range_": [1, 1000]}
estimated = count_combinations(range_config)
print(f"Range 1-1000 has {estimated} values")  # Should be 1000

# Use count for large spaces
if len(results) > 100:
    config[0]["count"] = 10  # Limit to 10 samples
```

## Related Documentation

- {doc}`/reference/pipeline_syntax` - Pipeline syntax reference
- {doc}`/examples/index` - Working examples

---

*This generator is designed for flexible configuration space exploration in machine learning pipelines, hyperparameter optimization, and systematic experimentation.*
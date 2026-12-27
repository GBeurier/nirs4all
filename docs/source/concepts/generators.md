# Generators

Generators let you define a **search space** inside a single pipeline
definition. Instead of writing twenty pipelines by hand to compare different
preprocessing methods or sweep hyperparameter values, you describe the space
once and let nirs4all expand it into concrete variants.

---

## Why Generators?

Real NIRS projects involve many choices:

- Which preprocessing? (SNV, MSC, Detrend, derivatives, combinations)
- How many PLS components? (5, 10, 15, 20, ...)
- Which model family? (PLS, Random Forest, SVM, ...)

Without generators, you would write a separate pipeline for each combination.
With generators, you express the search space declaratively, and the library
creates every combination for you.

---

## How Generators Work

A generator keyword is a special dictionary key that nirs4all recognises
during pipeline normalisation. Before any training happens, the pipeline
definition is **expanded**: each generator keyword is replaced with concrete
values, producing a list of fully-specified pipeline variants.

```
Pipeline with generators       Expansion           Execution

[{_or_: [SNV, MSC]},    -->  [SNV, PLS(5)]    -->  train + score
 PLS, n in {_range_}]        [SNV, PLS(10)]   -->  train + score
                              [MSC, PLS(5)]    -->  train + score
                              [MSC, PLS(10)]   -->  train + score
```

All variants are executed one after the other, and the
results are ranked by cross-validation score. `result.top(n, fold_id="avg")`
shows the best performers.

---

## The `_or_` Keyword

The most common generator. It creates one variant per alternative:

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from n4m import roles
pipeline = [
    {"_or_": [roles.SNV(), roles.MSC(), roles.Detrend()]},
    PLSRegression(n_components=10),
]
# Expands to 3 variants: SNV+PLS, MSC+PLS, Detrend+PLS
```

`_or_` accepts classes, instances, or dicts. Each item in the list becomes a
step in one of the expanded variants.

---

## The `_range_` Keyword

Creates a linear sweep of numeric values. Useful for parameters like
`n_components`, window sizes, and polynomial orders:

```python
pipeline = [
    roles.SNV(),
    {"model": PLSRegression, "n_components": {"_range_": [5, 25, 5]}},
]
# Expands to 5 variants: n_components = 5, 10, 15, 20, 25
```

The three arguments are `[start, stop, step]`. The range is inclusive on
both ends. If the step is omitted, it defaults to 1.

Write the generator beside `model`, next to the class, not inside the
constructor. `PLSRegression(n_components={"_range_": [5, 25, 5]})` is refused.

---

## Other Generator Keywords

nirs4all provides several additional generator keywords for different search
patterns. Each is covered briefly here; see
{doc}`/reference/generator_keywords` for full syntax and examples.

### `_log_range_` -- logarithmic sweep

Spaces values on a logarithmic scale. Ideal for regularisation parameters and
learning rates that span several orders of magnitude:

```python
{"model": Ridge, "alpha": {"_log_range_": [1e-4, 1e0, 5]}}
# Values: 0.0001, 0.001, 0.01, 0.1, 1.0
```

### `_grid_` -- Cartesian product of parameters

Generates every combination of the specified parameter values for a single
step. This is the classic grid search:

```python
{"_grid_": {"n_components": [5, 10, 15], "scale": [True, False]},
 "model": PLSRegression}
# 6 variants: 3 values x 2 values
```

### `_cartesian_` -- Cartesian product of pipeline stages

Like `_grid_`, but operates across pipeline stages rather than parameters of a
single step:

```python
from n4m import roles
{"_cartesian_": [
    {"_or_": [roles.SNV(), roles.MSC()]},
    {"_or_": [PLSRegression(10), RandomForestRegressor()]},
]}
# 4 variants: 2 preprocessors x 2 models
```

### `_zip_` -- parallel paired iteration

Pairs values element-by-element. The lists must have the same length:

```python
{"_zip_": {"n_components": [5, 10, 15], "scale": [True, False, True]},
 "model": PLSRegression}
# 3 variants: (5, True), (10, False), (15, True)
```

### `_chain_` -- sequential ordered choices

Like `_or_`, but guarantees evaluation in the order listed. Useful when order
matters for reporting:

```python
{"_chain_": [
    {"model": PLSRegression(5)},
    {"model": PLSRegression(10)},
    {"model": Ridge()},
]}
# 3 variants, evaluated in that exact order
```

### `_sample_` -- random distribution sampling

Samples values from a statistical distribution. Useful for random search in
large parameter spaces:

```python
{"model": Ridge, "alpha": {"_sample_": {
    "distribution": "log_uniform",
    "from": 1e-4, "to": 1e-1, "num": 20,
}}}
# 20 randomly sampled values between 0.0001 and 0.1
```

---

## Combining Generators

Generators compose naturally. Place multiple generators in the same pipeline,
and nirs4all generates the Cartesian product of all of them:

```python
from n4m import roles
pipeline = [
    {"_or_": [roles.SNV(), roles.MSC(), roles.Detrend()]},     # 3 alternatives
    {"model": PLSRegression, "n_components": {"_range_": [5, 15, 5]}},  # 3 values
]
# 3 x 3 = 9 total variants
```

You can also control the combination logic with modifier keywords like
`pick` (select a subset), `count` (limit total variants), and `arrange`
(control combination strategy). See {doc}`/reference/generator_keywords` for
the full modifier reference.

---

## Parallel Execution

`nirs4all.run(..., n_jobs=4)` runs up to four fits at the same time. The scores do
not change. The estimators that support `n_jobs` can also use several CPU cores in each fit:

```python
pipeline = [
    KFold(n_splits=5),
    {"_or_": [roles.SNV(), roles.MSC()]},
    RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=0),
]
```


---

## Viewing Results

After execution, the `RunResult` gives you access to ranked results:

```python
# Cross-validation score of the selected variant
print(result.cv_best_score)

# Top 5 variants: one row per variant, scored over its folds
for entry in result.top(5, fold_id="avg"):
    print(entry["model_name"], entry["preprocessings"], entry["val_score"])
```

Rows are ranked by the primary metric: RMSE for regression, balanced accuracy
for classification. Without `fold_id="avg"`, `result.top(n)` ranks every row,
so one variant can appear several times: once per fold, for its averages and
for its refit.

The rows show the preprocessing and the model name, but not the value taken by
a swept parameter. Give each candidate a name when you need to read it back:

```python
pipeline = [
    KFold(n_splits=5),
    {"_or_": [{"model": PLSRegression(n), "name": f"PLS-{n}"} for n in (5, 10, 15)]},
]
```

---

## Generators vs. Branching

Generators and branching ({doc}`branching_and_merging`) both let you explore
multiple strategies, but they serve different purposes:

| Aspect         | Generators                            | Branching                         |
|----------------|---------------------------------------|-----------------------------------|
| Goal           | Compare alternatives, pick the best   | Combine results (stacking, merge) |
| Independence   | Variants run independently            | Branches share state and folds    |
| Output         | Ranked list of configurations         | Merged predictions or features    |

Use generators when you are **searching** for the best configuration. Use
branching when you want to **combine** multiple models or preprocessing
strategies into one prediction.

---

## Next Steps

- {doc}`pipelines` -- understand pipeline structure and step types.
- {doc}`cross_validation` -- learn how variants are scored and ranked.
- {doc}`branching_and_merging` -- combine branch outputs instead of ranking.
- {doc}`/reference/generator_keywords` -- complete keyword reference.
- {doc}`/user_guide/pipelines/generators` -- detailed usage guide with
  examples.

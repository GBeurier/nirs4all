---
orphan: true
---

# AI Coding Assistant Onboarding

**Short reference for writing nirs4all pipelines and outputting results.**

This guide is intentionally narrow. It covers:
- how to write pipelines,
- how to expand them with generators,
- how to run them,
- how to inspect/export results,
- how to draw them with `chart`.

It does **not** cover SHAP, retraining or the architecture. For names of version 1.11, see {doc}`migration/from_1_11`.

**Version**: 1.11.1 | **Python**: 3.11+ | **License**: AGPL-3.0-or-later (dual; see LICENSE)

---

## 1. Fast Path

Use this as the default pattern:

```python
import nirs4all
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import KFold, ShuffleSplit

result = nirs4all.run(
    pipeline=[
        roles.SNV(),
        roles.FirstDerivative(),
        ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
        PLSRegression(n_components=10),
    ],
    dataset="sample_data/regression.yaml",
    name="snv_d1_pls",
    random_state=42,
    verbose=1,
)

best = result.best
print(best.name, best.score("cv.rmse"), best.score("test.rmse"))

result.models.chart("top_models", n=5, file="top_models.svg")
best.chart("measured_predicted", file="best.svg")

result.export("best_model.n4a")
```

Default workflow: `write pipeline -> run pipeline -> read `result.models` -> draw charts -> export the model or tables`

---

## 2. `nirs4all.run()` Essentials

```python
result = nirs4all.run(
    pipeline,
    dataset,
    name="",
    verbose=1,
    random_state=None,
    refit=True,
    save_artifacts=True,
    workspace_path="workspace",
)
```

### Important arguments

| Argument | Meaning |
|---------|---------|
| `pipeline` | Pipeline definition, usually a Python list |
| `dataset` | Folder path, YAML or JSON file, `(X, y)`, dict, or dataset object |
| `name` | Run name for logs/workspace |
| `verbose` | `0` warnings only, `1` the report of the run, `2` the details |
| `random_state` | Seed of the run. Without one, Core uses 91 and says so in `result.notices`. `np.random.seed(...)` before the run has no effect |
| `refit` | Train the final model on all the training rows. `{"top_k": 3}` makes three |
| `save_artifacts` | Keep the scores, the predictions and the models in the workspace |
| `workspace_path` | Workspace root |

### Accepted `dataset` forms

```python
"sample_data/regression.yaml"
(X, y)
{"X": X, "y": y, "metadata": meta}
dataset_object
["data/wheat", "data/corn"]
```

If both `pipeline` and `dataset` are lists, `run()` evaluates the cartesian product.

---

## 3. Writing Pipelines

### 3.1 The default shape

Pipelines are usually plain Python lists:

```python
pipeline = [
    preprocessing_step,
    splitter_step,
    model_step,
]
```

Recommended order:

1. preprocessing,
2. split strategy,
3. model,
4. optional merge and meta-model.

### 3.2 Hard rules

- A trainable pipeline must contain at least one model step.
- Put the splitter before the model. Without one, Core makes two folds and says so.
- Steps after a `branch` block run once per branch until you merge.
- `result.best` is the model that the cross-validation chose. A score has the name of its rows: `best.score("cv.rmse")`, `best.score("test.rmse")`.
- Choose with a `cv` score, never with a `test` score.
- Give a `random_state` to `run` and to each splitter that draws.
- Put the steps that correct each spectrum (SNV, MSC, a derivative) before those that scale the columns (`StandardScaler`).
- To draw the results, use the method `chart` of the models after the run.

### 3.3 Preferred style

- Use Python lists.
- Use instantiated objects for fixed steps.
- Use dict syntax only when you need generators, `branch`, `merge`, or an explicitly named `model`.
- Give important models names when you compare many variants.

Good default:

```python
pipeline = [
    roles.SNV(),
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
    {"model": PLSRegression(n_components=10), "name": "PLS_10"},
]
```

### 3.4 Valid step formats

| Format | Example | Best use |
|-------|---------|----------|
| Instance | `roles.SNV()` | Default |
| Class | `roles.SNV` | Default constructor |
| String path | `"sklearn.preprocessing.StandardScaler"` | Config-driven pipelines |
| Dict wrapper | `{"model": PLSRegression(10)}` | Named or generated models |
| Dict block | `{"branch": {...}}` | Branching |
| Dict block | `{"merge": "features"}` | Merge branch outputs |

Examples:

```python
pipeline = [roles.SNV(), PLSRegression(n_components=10)]
pipeline = [roles.SNV, PLSRegression]
pipeline = ["sklearn.preprocessing.StandardScaler", "sklearn.cross_decomposition.PLSRegression"]
pipeline = [roles.SNV(), {"model": PLSRegression(n_components=10), "name": "PLS_10"}]
```

---

## 4. Generators

Generators let one compact pipeline spec expand into many concrete pipelines.

### 4.1 Quick reference

| Generator | Use it for | Example |
|----------|------------|---------|
| `_or_` | alternatives | SNV vs MSC vs Detrend |
| `_range_` | linear numeric sweep | `n_components=5,10,15,20` |
| `_log_range_` | logarithmic sweep | `alpha` or regularization |
| `_grid_` | full cartesian parameter grid | small exhaustive search |
| `_zip_` | paired parameters | aligned `(alpha, l1_ratio)` pairs |
| `_cartesian_` | stage-by-stage pipeline combinations | preprocessing stacks |

### 4.2 `_or_`

```python
pipeline = [
    {"_or_": [roles.SNV(), roles.MSC(), roles.Detrend()]},
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
    PLSRegression(n_components=10),
]
```

This expands to 3 pipelines.

### 4.3 `_range_`

```python
pipeline = [
    roles.SNV(),
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
    {"n_components": {"_range_": [5, 20, 5]}, "model": PLSRegression},
]
```

This expands to `PLSRegression(n_components=5,10,15,20)`.

Alternative explicit form:

```python
{"n_components": {"_range_": {"from": 5, "to": 20, "step": 5}}, "model": PLSRegression}
```

### 4.4 `_log_range_`

```python
pipeline = [
    roles.SNV(),
    {"alpha": {"_log_range_": [1e-4, 10, 8]}, "model": Ridge},
]
```

### 4.5 `_grid_`

```python
pipeline = [
    roles.SNV(),
    {"_grid_": {
        "n_components": [5, 10, 15],
        "scale": [True, False],
    }, "model": PLSRegression},
]
```

This creates 6 model variants.

### 4.6 `_zip_`

```python
pipeline = [
    {"_zip_": {
        "alpha": [0.1, 1.0, 10.0],
        "l1_ratio": [0.2, 0.5, 0.8],
    }, "model": ElasticNet},
]
```

This creates 3 paired variants, not 9 all-combinations.

### 4.7 `_cartesian_`

```python
pipeline = [
    {"_cartesian_": [
        {"_or_": [roles.SNV(), roles.MSC()]},
        {"_or_": [roles.FirstDerivative(), None]},
        {"_or_": [roles.Detrend(), None]},
    ]},
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
    PLSRegression(n_components=10),
]
```

This creates all combinations of those stages.

### 4.8 Modifiers

| Modifier | Meaning | Example |
|---------|---------|---------|
| `count` | limit how many variants are kept | `{"_or_": [...], "count": 5}` |
| `pick` | choose unordered combinations | `{"_or_": [A, B, C], "pick": 2}` |
| `arrange` | choose ordered arrangements | `{"_or_": [A, B, C], "arrange": 2}` |

### 4.9 Rules of thumb

- Use `_or_` for discrete choices.
- Use `_range_` for small linear sweeps.
- Use `_log_range_` for regularization-like parameters.
- Use `_zip_` when parameter pairs should stay aligned.
- Use `_grid_` only when the full cartesian product is genuinely wanted.
- Count the variants of a large search before the run with `nirs4all.expand_recipe(recipe, stop=0)["total_count"]`.

---

## 5. Branching And Merging

Use branching when several sub-pipelines should share upstream work but differ in preprocessing or models.

### 5.1 Compare preprocessing branches

```python
pipeline = [
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
    {"branch": {
        "snv": [roles.SNV()],
        "msc": [roles.MSC()],
        "d1": [roles.FirstDerivative()],
    }},
    PLSRegression(n_components=10),
]
```

Shared split, separate branch contexts, then one PLS fit per branch.

### 5.2 Merge features

```python
pipeline = [
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
    {"branch": {
        "snv": [roles.SNV()],
        "msc": [roles.MSC()],
        "d1": [roles.FirstDerivative()],
    }},
    {"merge": "features"},
    PLSRegression(n_components=10),
]
```

### 5.3 Merge predictions for stacking

```python
from nirs4all.operators.models import MetaModel

pipeline = [
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
    {"branch": {
        "pls": [roles.SNV(), PLSRegression(n_components=8)],
        "ridge": [roles.MSC(), Ridge(alpha=1.0)],
        "d1_pls": [roles.FirstDerivative(), PLSRegression(n_components=12)],
    }},
    {"merge": "predictions"},
    {"model": MetaModel(model=Ridge(alpha=0.1)), "name": "stacker"},
]
```

Use this when the next model should learn from branch predictions rather than branch features.

---

## 6. Read the Results

```python
result = nirs4all.run([KFold(3), PLSRegression(8), Ridge()], dataset)
```

| Member | Meaning |
|---------|---------|
| `result.models` | All the models: one for each variant and branch |
| `result.best` | The model that the cross-validation chose |
| `result.runs`, `result.failures`, `result.searches` | Tables of the runs, of what failed, and of the trials of a search |
| `result.warnings`, `result.notices` | What went wrong, and what nirs4all set for you |
| `print(result.text())` | A summary |

### 6.1 Rank and filter

```python
result.models.sort("cv.rmse").table()
for model in result.models.top(5):
    print(model.name, model.preprocessings, model.params, model.score("cv.rmse"))

result.models.top(3, each="dataset")
result.models.filter(operator="PLSRegression", branch="snv").table()
```

### 6.2 Predictions

```python
rows = result.best.predictions("cv")        # or "test"
rows.sample_ids, rows.measured, rows.predicted
rows.table()                                # a pandas table
rows.save("predictions.csv")
```

`rows.average_scans()` gives one prediction for each sample when it has several scans.

### 6.3 Keep the results and the model

```python
result.save("wheat")                        # a folder; wheat.zip is one file, and wheat.html a page to read
again = nirs4all.open_results("wheat")

result.export("best_model.n4a")             # the model, without the data of the laboratory
```

Without `refit={"top_k": 2}`, only the best model has a final fit and can be exported.

### 6.4 Predict later

```python
prediction = nirs4all.predict("best_model.n4a", X_new)
prediction.predicted
prediction.save("new_predictions.csv")
```

### 6.5 Your own metric

```python
import numpy as np


def large_errors(measured, predicted):
    return np.quantile(np.abs(predicted - measured), 0.9)


result.best.score(large_errors, "cv")
result = nirs4all.run(pipeline, dataset, selection={"metric": large_errors, "direction": "minimize"})
```

---

## 7. Charts

```python
result.best.chart("measured_predicted", file="best.svg")                 # .svg or .png
result.models.chart("score_heatmap", x="fold", y="name", file="folds.svg")
nirs4all.chart("spectra", dataset=dataset)                               # a dataset, without a run
```

| Name | Use it for | Typical options |
|-------|-------------|--------------|
| `measured_predicted`, `residuals` | The errors of a model | `partition` |
| `top_models` | The best few models side by side | `n` |
| `score_heatmap` | A score for each pair of two fields | `x`, `y`, `score`, `cell` |
| `score_distribution`, `candlestick` | The spread of a score | `score`, `folds` |
| `confusion_matrix` | The classes that are mixed up | `show` |

`x` and `y` are `name`, `branch`, `preprocessings`, `dataset`, `fold`, `partition` or a parameter, such as `params.n_components`.

If several rows belong to the same physical sample, join them first: `result.models.average_scans().chart("top_models")`. Without a
declared `repetition`, name the column: `average_scans("sample_id")`.

---

## 8. Rules That Avoid Most Mistakes

- Start with a Python list pipeline unless you specifically need config files.
- Put the CV splitter before the first model you want scored.
- Use `_or_` for alternatives and `_range_` for simple numeric sweeps.
- Use `_zip_` when parameters are paired; use `_grid_` only when you truly want the full cartesian product.
- Read `result.models.table()` after a run instead of guessing which pipeline won.
- Choose by `cv`, and read `test` once, for the chosen model.
- Write tables with `result.models.save("models.csv")`, and the model with `result.export("file.n4a")`.
- If samples are repeated, declare `repetition` in the dataset before the run, and read the results with `average_scans()`.

This is the narrow reference to follow when the task is: write a pipeline, run it, compare the outputs, and export the result.

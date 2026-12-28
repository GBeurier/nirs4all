# Pipeline Workflow

This page follows a recipe from `nirs4all.run` to the result.

```mermaid
sequenceDiagram
    participant U as You
    participant C as Core
    participant O as Operators
    U->>C: recipe and dataset
    C->>C: read the recipe, write its variants, check them
    loop Each variant and each fold
        C->>O: fit on the training rows of the fold
        O-->>C: predictions of the validation rows
    end
    C->>C: score the variants and select one
    C->>O: fit the selected variant on all training rows
    C-->>U: RunResult
```

The operators of `n4m` run in the Methods library. Those of Python libraries, such as
scikit-learn, run in your Python process. {doc}`/developer/architecture` says which package does what.

## 1. The recipe becomes variants

A recipe is a list of steps, a dictionary with the key `pipeline`, or the path of a JSON or YAML file.
The generators, such as `_or_` and `_range_`, give one variant for each choice:

```python
from n4m import roles
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    {"_or_": [roles.SNV(), roles.MSC(), roles.Detrend()]},
    {"model": PLSRegression, "n_components": {"_range_": [5, 15, 5]}},
]
# 9 variants: 3 transforms x 3 numbers of components
```

Core reads the whole recipe before the first fit. A recipe that it cannot run is refused with the key
and the reason.

A list of recipes with a list of datasets runs every pair. Three datasets and twenty recipes give
sixty pairs.

## 2. The folds

The splitter of the recipe gives the validation rows of each fold. In each fold, every step that learns
something, such as a scaler, a PCA or a filter, learns from the training rows of this fold only. Copies made
by `sample_augmentation` train with their original row, and never validate.

Without a splitter, Core makes two folds and says so.

## Out-of-Fold (OOF) Training and Prediction Lifecycle

**OOF** is the core mechanism behind honest validation and stacking-safe features. Each prediction is produced by a model that **did not train on that row**.

```mermaid
flowchart TD
    A[Split definitions in dataset] --> B[Fold 0 train]
    A --> C[Fold 1 train]
    A --> D[Fold K train]
    B --> E[Val preds fold 0]
    C --> F[Val preds fold 1]
    D --> G[Val preds fold K]
    E --> H[OOF assembly]
    F --> H
    G --> H
    H --> I[Ranking, diagnostics, stacking features]
```

Each prediction keeps the name of its sample, its fold, its branch and its variant. This allows:
- Fair variant comparison (no leakage)
- Leak-safe meta-model features (for stacking)
- Fold-specific instability diagnosis

::::{admonition} Stacking Example
:class: note

When building a meta-model (stacking), base model predictions for meta-model training **must be OOF-generated** to avoid target leakage.

**Wrong**: Use in-sample predictions from base models
- Meta-model sees predictions from models trained on the same data
- Optimistically biased

**Right**: Use OOF predictions from base models
- Meta-model sees predictions from models that never saw those samples
- Honest generalization
::::

## 3. The selection

Core ranks the variants on the pooled out-of-fold predictions. The test rows never take part. When some variants
fail, the best one is chosen among the others, and a warning says how many failed.

## 4. The final model

The selected variant is fitted once more, on all the training rows. This is the model that predicts the test
rows, and the model of the `.n4a` file. The models of the folds are not kept. `refit=False` stops
before this step: the run then gives scores, and no model.

- The cross-validation says which variant is better.
- The final model is the one to use.

## 5. The result and the workspace

`run` returns a {doc}`RunResult </user_guide/predictions/analyzing_results>` with one row for each model, variant, branch
and fold. The workspace keeps the scores, the predictions and the final model:
see {doc}`workspace_intro`.

## Branches and merges

A branch step is one of two families:

- Every branch reads all the samples. Use it to compare chains, or to join them.
- Each branch reads its own samples (`by_metadata`, `by_tag`, `by_filter`) or its own source (`by_source`).

```python
from n4m import roles
from sklearn.ensemble import RandomForestRegressor

every_sample = {"branch": [[roles.SNV(), PLSRegression(10)], [roles.MSC(), RandomForestRegressor()]]}
one_site_each = [{"branch": {"by_metadata": "site", "steps": [roles.SNV(), PLSRegression(10)]}}, {"merge": "concat"}]
```

| `merge` | Use | Branches |
| --- | --- | --- |
| `predictions` | The next model learns from the out-of-fold predictions | Every sample |
| `features` | The next model reads the columns of all branches | Every sample |
| `concat` | The rows of the branches come back in their order | Own samples |

{doc}`branching_and_merging` explains both.

## Use the model later

| Function | What it does |
| --- | --- |
| `nirs4all.predict` | Applies the fitted steps and the model to new rows. Nothing learns. |
| `nirs4all.explain` | Gives the effect of each wavelength on the predictions |
| `nirs4all.retrain(..., mode="full")` | Runs the complete recipe on new data: folds, variants and search |
| `nirs4all.retrain(..., mode="transfer")` | Keeps the fitted transforms, and fits the model on new data |

## Next Steps

Now that you understand how pipelines execute, explore:

- **[Workspace Intro](workspace_intro.md)** — See how results are persisted
- **[Data Workflow](data_workflow.md)** — Review how data flows through execution

```{seealso}
**Related Examples:**
- [U01: Multi-Model](https://github.com/GBeurier/nirs4all/blob/main/examples/user/04_models/U01_multi_model.py) - Generator syntax with `_or_` for model comparison
- [D01: Generator Syntax](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/02_generators/D01_generator_syntax.py) - Complete generator syntax reference
- [D01: Branching Basics](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/01_advanced_pipelines/D01_branching_basics.py) - Pipeline branching and merging
```

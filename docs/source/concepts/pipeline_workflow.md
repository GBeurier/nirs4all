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
    C-->>U: the results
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
rows, and the model of the `.n4a` file. The models of the folds are kept with `keep_models="all"` only. `refit=False` stops
before this step: the run then gives scores, and no model.

- The cross-validation says which variant is better.
- The final model is the one to use.

## A recipe without a model

Transformations alone are a recipe too: run it to look at the spectra after the steps. It needs no targets,
unless a step reads them, such as a split by `spxy`.

```python
import numpy as np
from n4m import roles

import nirs4all

X = np.random.default_rng(0).normal(size=(12, 30)) + 5
result = nirs4all.run([roles.SNV(), roles.SavitzkyGolay(window_length=5, polyorder=2)], X)
[block] = result.transformed
print(block.values.shape, block.sample_ids)
```

Each step learns from the training rows only. With a test set, `block.held_out` has its rows after the same
steps. To see the rows after each step of a recipe with a model, use `result.transform(X)`.

## A model without a score

Some models do not predict their targets. A survival model such as `roles.PLSCox` learns from two columns, the time and
whether the event was seen (1) or not yet (0), and gives one number: the risk, higher when the event should come sooner.
No metric compares it with the targets, so name the outputs in `prediction_names`:

```python
import numpy as np
from n4m import roles
from sklearn.model_selection import KFold

import nirs4all

rng = np.random.default_rng(0)
X = rng.normal(size=(40, 30))
time = np.exp(X[:, 0]) + 0.1
seen = (rng.random(40) > 0.3).astype(float)
result = nirs4all.run([KFold(3), roles.StandardScale(), roles.PLSCox()], (X, np.c_[time, seen]), prediction_names=["risk"])
print([block.values.shape for block in result.transformed])    # the predictions of each fold, then of the final model
print(result.predict(X[:3]).predicted)
result.export("risk.n4a")
```

`transformed` has the risk of the validation rows of each fold, then the one of the final model. The recipe has one model
with fixed parameters: without a score, nothing can choose between several.

## 5. The result and the workspace

`run` returns the {doc}`results </user_guide/predictions/analyzing_results>`, with one model for each variant and branch. Each model has
its scores, its folds and its predictions. The workspace keeps them, with the final models: see {doc}`workspace_intro`.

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

# Branching and Merging

Branching lets you run multiple sub-pipelines inside a single pipeline.
Merging recombines their outputs. Together, they enable preprocessing
comparison, multi-source handling, and model stacking -- all without writing
separate scripts.

---

## Why Branch?

A single preprocessing chain is rarely optimal. You may want to:

- Compare SNV, MSC, and Detrend to see which suits your data best.
- Apply different preprocessing to different feature sources (NIR vs.
  chemical markers).
- Build a stacking ensemble where several base models feed a meta-model.

Without branching, you would write and run separate pipelines for each
strategy. Branching lets you express all of these within one pipeline
definition.

---

## Two Families of Branches

nirs4all distinguishes between **duplication** branches and **separation**
branches. The difference is whether every branch sees the same samples or a
disjoint subset.

### Duplication branches

All samples go to every branch. Each branch applies its own preprocessing
and (optionally) its own model. This is the default when you pass a list of
sub-pipelines:

```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from n4m import roles
{"branch": [
    [roles.SNV(), PLSRegression(10)],
    [roles.MSC(), RandomForestRegressor()],
]}
```

Both branches receive the full dataset. They run in parallel (conceptually)
and produce independent predictions.

You can also name branches for clearer reporting:

```python
from n4m import roles
{"branch": {
    "snv_pls": [roles.SNV(), PLSRegression(10)],
    "msc_rf":  [roles.MSC(), RandomForestRegressor()],
}}
```

### Separation branches

Samples are split into disjoint groups. Each group is processed by its own
sub-pipeline. This is useful when different subsets of your data require
different treatment.

**By metadata column** -- one branch per unique value. The same steps are
fitted once per value, and `concat` puts the predictions back together:

```python
{"branch": {"by_metadata": "site", "steps": [roles.SNV(), PLSRegression(10)]}},
{"merge": "concat"},
```

**By filter or tag** -- two groups, the rows that a filter keeps and the rows
that it flags. Each group has its own preprocessing, `concat` joins the rows
again, and one model follows:

```python
{"tag": {"noisy": roles.SpectralQualityFilter(max_value=2.0)}},
{"branch": {
    "by_tag": "noisy",
    "values": {"clean": False, "flagged": True},
    "steps": {"clean": [roles.SNV()], "flagged": [StandardScaler()]},
}},
{"merge": "concat"},
PLSRegression(10),
```

Each scaler learns from the training rows of its group. If a fold has no
training row in a group, the scaler of that group learns from all training rows
and a warning says so: its predictions are extrapolations. The filter must not
need the target, because new samples have none.

`run` refuses a model inside a `by_tag` or `by_filter` branch, and
`by_metadata` without `steps`. To remove flagged samples from training, use
{doc}`/reference/nodes/exclude`.

### Source branches

Without a branch, every step reads each source alone, with the same settings.
`by_source` gives each source of a multi-source dataset its own steps. All
samples go through every source branch, and the merge joins the prepared
features before the model:

```python
{"branch": {"by_source": True, "steps": {
    "source_0": [roles.SNV()],
    "source_1": [MinMaxScaler()],
}}},
{"merge": {"sources": "concat"}},
{"model": Ridge()},
```

The names must match the source names of the dataset: `source_0`, `source_1`,
and so on, in the order of the sources. Your own names need a
`MultimodalDataset`: see {doc}`/user_guide/pipelines/multi_source`.

---

## Merging

A merge step recombines the outputs of the branches. The steps written between the branch and the merge, or up to the
end of the recipe without a merge, run on every branch. The merge strategy depends on the branch family.

### Merge strategies for duplication branches

| Strategy        | What it does                                           |
|-----------------|--------------------------------------------------------|
| `"predictions"` | Collect OOF predictions from each branch and use them as features for a downstream model. This is the basis of **stacking**. |
| `"features"`    | Collect transformed feature matrices from each branch and concatenate them. |
| `"all"`         | Merge the features and the out-of-fold predictions of the branches. |

### Merge strategy for separation branches

| Strategy   | What it does                                               |
|------------|------------------------------------------------------------|
| `"concat"` | Reassemble the disjoint sample subsets in their original order, producing a single prediction vector. |

:::{note}
Without a merge step, duplication branches that each end with a model are
evaluated independently, and their predictions are recorded separately.
:::

---

## The Stacking Pattern

Stacking is a powerful ensemble technique. The idea: train several base models,
then train a meta-model on their predictions. The key challenge is avoiding
data leakage -- the meta-model must not see base-model predictions that were
produced on the same samples the base model trained on.

nirs4all handles this automatically through OOF predictions. When you merge
with `"predictions"`, each branch's out-of-fold predictions become features
for the meta-model. Because OOF predictions are produced by models that never
saw the corresponding samples during training, the meta-model's training data
is leak-free.

```python
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": [
        [roles.SNV(), PLSRegression(10)],
        [roles.MSC(), RandomForestRegressor()],
    ]},
    {"merge": "predictions"},
    {"model": Ridge()},           # meta-model
]
```

**What happens step by step:**

```
1. Data is split into 5 folds
2. Branch 0: SNV + PLS trained on each fold, OOF predictions collected
3. Branch 1: MSC + RF trained on each fold, OOF predictions collected
4. Merge: OOF predictions from both branches become a 2-column feature matrix
5. Meta-model (Ridge) is trained on the merged OOF predictions
6. Final predictions combine all three models
```

---

## Data Flow Diagram

The following diagram shows how data moves through a branching + merging
pipeline:

```
                     +-- Branch 0 --+
                     |  [SNV, PLS]  |
Input Dataset  -->  branch         merge  -->  Meta-model  -->  Result
                     |  [MSC, RF]  |
                     +-- Branch 1 --+

Duplication branches:
  - Both branches receive all samples
  - merge "predictions" collects OOF predictions

Separation branches:
  - Each branch receives a disjoint subset
  - merge "concat" reassembles the full sample set
```

---

## Combining Branch Types

A second branch can follow a merge, and a branch can hold another branch with its own merge:

```python
[
    KFold(5),
    {"branch": [
        [StandardScaler(), {"branch": [[roles.SNV()], [roles.MSC()]]}, {"merge": "features"}],
        [roles.FirstDerivative()],
    ]},
    {"merge": "features"},
    PLSRegression(10),
]
```

To compare models on merged sources, pass one pipeline per model:

```python
def per_source(model):
    return [
        {"branch": {"by_source": True, "steps": {
            "source_0": [roles.SNV()],
            "source_1": [MinMaxScaler()],
        }}},
        {"merge": {"sources": "concat"}},
        ShuffleSplit(n_splits=5, random_state=0),
        {"model": model},
    ]

pipelines = [per_source(PLSRegression(10)), per_source(RandomForestRegressor())]
# result = nirs4all.run(pipelines, dataset)
```

---

## When to Use Branching vs. Generators

Both branching and generators ({doc}`generators`) let you compare multiple
strategies. The difference:

| Feature    | Branching                              | Generators                      |
|------------|----------------------------------------|---------------------------------|
| Execution  | Sub-pipelines run within one variant   | Each variant is a separate run  |
| Results    | Branches share folds and state         | Variants are independent        |
| Combining  | Merge enables stacking / concatenation | Variants are ranked, best wins  |
| Best for   | Ensembles, multi-source, stacking      | Hyperparameter search, ablation |

Use branching when you want to **combine** results. Use generators when you
want to **compare** alternatives and pick the best one.

---

## Next Steps

- {doc}`pipelines` -- understand step types and execution order.
- {doc}`cross_validation` -- learn about OOF predictions that make stacking
  safe.
- {doc}`generators` -- express a search space of pipeline variants.
- {doc}`/user_guide/pipelines/branching` -- complete branching syntax and
  examples.
- {doc}`/user_guide/pipelines/stacking` -- detailed stacking patterns.
- {doc}`/user_guide/pipelines/merging` -- merge strategy reference.

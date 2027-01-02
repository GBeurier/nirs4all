# Pipeline Keywords Reference

A step of a recipe is an operator, or a dictionary whose keyword says how to use the operator.

## Quick Reference

| Keyword | Purpose |
|---------|---------|
| `model` | Define model step |
| `y_processing` | Target (y) scaling with automatic inverse during prediction |
| `tag` | Mark samples with a tag without removing them |
| `exclude` | Remove flagged samples from training |
| `branch` | Parallel sub-pipelines (duplication) or sample splitting (separation) |
| `merge` | Combine branch outputs |
| `sample_augmentation` | Data augmentation applied to training samples |
| `feature_augmentation` | Feature-level augmentation with multiple action modes |
| `concat_transform` | Concatenate features from multiple transforms |
| `rep_to_sources` | Convert repetition groups to multi-source format |
| `rep_to_pp` | Convert repetition groups to preprocessing pipelines |
| `finetune_params` | Search the parameters of a model |
| `train_params`, `refit_params` | Settings of the training |
| `name` | Name a pipeline step for display and identification |

---

## Words of the recipe language

DAG-ML publishes this list for every language. A run
accepts a `supported` word. An `alias` is another spelling of a word, which its text names. Only the
graph compiler of DAG-ML reads a `plan` word: a training recipe refuses it. The arguments of
`run`, `calibrate`, `predict` and `robustness` are not words of a recipe: see
{doc}`/api/module_api`.

```{keyword-effects}
```

---

(model-local-hpo-finetune-params)=
## `finetune_params`

Searches the parameters of the model of this step.

```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

{
    "model": PLSRegression(),
    "finetune_params": {
        "n_trials": 30,
        "sampler": "tpe",
        "metric": "rmse",
        "model_params": {"n_components": ("int", 2, 30)},
    },
}
```

Each fold makes its own search on its training rows, and the final model makes one on all training rows. The rows that
measure a fold never choose its parameters. `result.searches` is the table of the trials. {doc}`/user_guide/models/hyperparameter_tuning`
describes the spaces, the samplers and the pruners, and `run(tuning=...)`, which searches the parameters of several steps.

(three-training-parameter-scopes)=
## `train_params` and `refit_params`

| Key | Used in |
| --- | --- |
| `finetune_params["train_params"]` | The trials of a search |
| `train_params`, beside `model` | The folds and the final model |
| `refit_params`, beside `model` | The final model only. A key that it leaves out comes from `train_params` |

For an estimator of scikit-learn these are parameters of its constructor. For a network they are the settings of the
training, such as `epochs` and `batch_size`. An unknown key is refused.

```python
{"model": Ridge(), "train_params": {"alpha": 1.0}, "refit_params": {"alpha": 0.5}}
```

---

## `model`

Defines the model step in the pipeline.

**Syntax:**
```python
{"model": PLSRegression(n_components=10)}
```

**Behavior:** The operator is treated as the model to be trained and evaluated. It learns from the training rows of each fold and predicts the rows that the fold leaves out. The final model learns from all training rows.

**Notes:**
- Any sklearn-compatible estimator with `fit()` and `predict()` methods can be used.
- A pipeline can have multiple model steps (e.g., in stacking).
- If a bare estimator is detected (not wrapped in a dict), nirs4all auto-detects it as a model based on whether it has a `predict()` method.

---

## `y_processing`

Applies a transformer to the target variable (y) before model training. The inverse transform is automatically applied to predictions.

**Syntax:**
```python
{"y_processing": MinMaxScaler()}
```

**Behavior:** The transformer is fit on y_train, then transforms y_train for model fitting. During prediction, the model output is inverse-transformed back to the original scale.

**Notes:**
- The transformer must implement `inverse_transform()` for prediction to work correctly.
- Common use: `MinMaxScaler()`, `StandardScaler()` for target normalization.

---

## `tag`

Marks samples with a tag for downstream analysis or branching. Tagged samples are NOT removed from the training set.

**Syntax:**
```python
from n4m import roles
# Single filter
{"tag": roles.YOutlierFilter(method="iqr")}

# A name, for the branch `by_tag` that comes just after
{"tag": {"odd_target": roles.YOutlierFilter(method="iqr")}}
```

**Behavior:** The filter marks the rows and keeps them. Write one step for each filter. A named tag separates the rows in the branch that follows it: `{"branch": {"by_tag": ...}}`.

**Notes:**
- Tags are metadata annotations, not data modifications.
- The tag takes the class name of the filter, such as `YOutlierFilter`.
- To choose the name, write `{"tag": {"my_name": filter}}`.

---

## `exclude`

Removes flagged samples from the training set. Test samples are never excluded.

**Syntax:**
```python
from n4m import roles
# Single filter
{"exclude": roles.YOutlierFilter(method="iqr", threshold=1.5)}

# Multiple filters with mode
{"exclude": [
    roles.YOutlierFilter(method="iqr"),
    roles.XOutlierFilter(method="mahalanobis"),
], "mode": "any"}
```

**Parameters:**

| Parameter | Values | Description |
|-----------|--------|-------------|
| `mode` | `"any"` (default) | Exclude sample if ANY filter flags it |
| `mode` | `"all"` | Exclude sample only if ALL filters flag it |

**Behavior:** The filter learns from the training rows of each fold and leaves the flagged ones out of the fit. Validation and test rows are never excluded.

---

## `branch`

Creates parallel sub-pipelines. Two modes: **duplication** (same samples, different pipelines) and **separation** (disjoint sample subsets).

### Duplication Branches

All branches receive the same samples and process them independently.

**Syntax:**
```python
from n4m import roles
{"branch": [
    [roles.SNV(), PLSRegression(10)],
    [roles.MSC(), RandomForestRegressor()],
]}
```

### Separation Branches

Branches receive disjoint subsets of samples.

**By metadata column:**
```python
{"branch": {"by_metadata": "site", "steps": [roles.SNV()]}}
```

**By tag values:**
```python
{"tag": {"odd_target": roles.YOutlierFilter(method="iqr")}},  # Just before the branch
{"branch": {"by_tag": "odd_target", "values": {
    "clean": False,
    "outliers": True,
}, "steps": [roles.SNV()]}}
```

**By source (multi-source datasets):**
```python
{"branch": {"by_source": True, "steps": {
    "source_0": [roles.SNV(), PLSRegression(10)],
    "source_1": [MinMaxScaler(), Ridge()],
}}}
```

**By filter:**
```python
{"branch": {"by_filter": roles.SpectralQualityFilter(min_variance=0.8), "steps": {
    "passing": [roles.SNV()],
    "failing": [StandardScaler()],
}}}
```

**Notes:**
- Until a merge, the steps after a branch run on each of its lists.
- Duplication branches are typically followed by `{"merge": "predictions"}` for stacking.
- Separation branches are typically followed by `{"merge": "concat"}` to reassemble samples.
- A `by_metadata` model branch without a merge makes one model of the result. Its scores cover the held-out rows of all groups, as after `{"merge": "concat"}`. `result.best.inputs` has the model of each group, with its own scores.
- A `by_metadata` model branch followed by `{"merge": "concat"}` can be exported as a `.n4a` bundle. Replaying it requires the same metadata column for every input row, for example `nirs4all.predict(bundle, {"X": X, "metadata": {"site": sites}})`; unseen partition values raise an error.
- A named duplication branch can also end the pipeline without a merge. Each branch model is trained and scored independently; prediction rows retain their `branch_name`.
- For a multi-source dataset, `by_source` model branches can end with `{"merge": "auto"}`. Core trains each source-local model on that source's features and reports its predictions separately. Source names in `steps` must match the dataset's source names: `source_0`, `source_1`, ... in the order of the sources. Your own names need a `MultimodalDataset`.

---

## `merge`

Combines outputs from preceding branches.

**Syntax:**
```python
# For duplication branches (stacking)
{"merge": "predictions"}   # Use OOF predictions as features for meta-model
{"merge": "features"}      # Use transformed features as input for next step
{"merge": "all"}           # Merge all available outputs

# For separation branches (reassembly)
{"merge": "concat"}        # Reassemble samples in original order

# For multi-source merging
{"merge": {"sources": "concat"}}

# Select only specific duplication-branch feature outputs
{"merge": {"features": [0, 1]}}
```

| Value | Use Case | Description |
|-------|----------|-------------|
| `"predictions"` | Duplication branches | Out-of-fold predictions become features for a meta-model |
| `"features"` | Duplication branches | Transformed feature matrices are concatenated horizontally |
| `"all"` | Duplication branches | All available outputs (features + predictions) |
| `"concat"` | Separation branches | Reassembles disjoint sample subsets in original order |

For duplication branches, `"auto"`, `True`, and `{"branch": "auto"}` select feature merging; `"concat"` also collects features in this context. A feature merge needs a downstream model. The indexed `{"features": [0, 1]}` form uses only those branch outputs, in the listed order. `"all"` combines branch features and branch-model predictions for a downstream model.

The steps between a `by_source` branch and its merge run on each source. The merge is `"concat"` before one model for all sources, `"mean"` when each source ends with its own model, or `"predictions"` before a model that learns from the models of the sources. Without a merge, each source keeps its own model.

---

## `sample_augmentation`

Applies data augmentation to training samples. Augmented samples are added to the training set but not to the test set.

**Syntax:**
```python
from n4m import roles

# One augmenter: one new row per training row
{"sample_augmentation": {
    "transformers": [roles.GaussianNoise(sigma=0.01)],
    "count": 1,
}}

# Several augmenters: each new row uses one of them
{"sample_augmentation": {
    "transformers": [
        roles.GaussianNoise(sigma=0.01),
        roles.WavelengthShift(shift_lo=-1.0, shift_hi=1.0),
    ],
    "count": 2,
}}
```

**Behavior:** The augmentation operator is applied to training data only. Augmented copies are appended to the training set. During prediction, this step is skipped.

**Notes:**
- Augmentation is only applied during training, never during prediction.
- See {doc}`../reference/augmentations` for all available augmentation operators.

---

## `feature_augmentation`

Creates multiple preprocessing views of the same data. Supports three action modes.

**Syntax:**
```python
from n4m.roles import Gaussian
from n4m import roles

# Add mode (default) - transform every active view, keep the earlier ones
{"feature_augmentation": [roles.SNV(), roles.SavitzkyGolay(window_length=11, polyorder=3, deriv=1, mode="interp")]}

# With explicit action mode
{"feature_augmentation": [roles.SNV(), Gaussian()], "action": "extend"}
{"feature_augmentation": [roles.SNV(), Gaussian()], "action": "add"}
{"feature_augmentation": [roles.SNV(), Gaussian()], "action": "replace"}
```

**Action Modes:**

| Action | Growth Pattern | Description |
|--------|---------------|-------------|
| `"add"` (default) | Multiplicative + originals | Each operator runs on every active view. Earlier views are kept, and the next steps transform them too. |
| `"extend"` | Linear | Each operator runs on the first view only. New views are added to the set. |
| `"replace"` | Multiplicative | Each operator runs on every view, and the earlier views leave. `None` in the list keeps them. |

**Example with `"extend"` (starting from raw_A):**
```
raw_A, SNV, SavitzkyGolay  (3 views)
```

**Example with `"add"` (starting from raw_A):**
```
raw_A, raw_A+SNV, raw_A+SavitzkyGolay  (3 views)
```

**Example with `"replace"` (starting from raw_A):**
```
raw_A, raw_A+SNV, raw_A+SavitzkyGolay  (3 views, raw_A is not changed by the next steps)
```

---

## `concat_transform`

Applies multiple transforms and concatenates the resulting features horizontally.

**Syntax:**
```python
from n4m import roles
{"concat_transform": [roles.SNV(), roles.SavitzkyGolay(window_length=11, polyorder=3, deriv=1, mode="interp"), roles.Detrend()]}
```

**Behavior:** Each transform is applied independently to the same input. The resulting feature matrices are concatenated along the feature axis, producing a wider feature matrix.

**Notes:**
- Different from `feature_augmentation` which creates separate preprocessing views.
- `concat_transform` produces a single 2D matrix with concatenated features.
- `{"concat_transform": {"name": "block", "operations": [...]}}` is the long form, with a name. An entry of the list can be another `concat_transform`, whose columns take its place.

---

## `rep_to_sources`

Converts repetition groups (multiple spectra per physical sample) into a multi-source format.

**Syntax:**
```python
{"rep_to_sources": "Sample_ID"}
```

**Behavior:** Groups spectra by the specified metadata column (e.g., `"Sample_ID"`). Each repetition becomes a separate source in the multi-source dataset.

---

## `rep_to_pp`

Converts repetition groups into separate preprocessing pipelines.

**Syntax:**
```python
{"rep_to_pp": "Sample_ID"}
```

**Behavior:** Groups spectra by the specified metadata column. Each repetition becomes a separate preprocessing view, enabling per-repetition processing.

---

## `name`

Names a model step.

**Syntax:**
```python
{"name": "PLS-10", "model": PLSRegression(n_components=10)}
```

**Behavior:** The step runs normally. The scores, the logs and the charts show the given name instead of the class name.

---

## Combining Keywords

Multiple keywords can be combined in a single dict when they apply to the same step:

```python
from n4m import roles
# Exclude with mode
{"exclude": [roles.YOutlierFilter(), roles.XOutlierFilter()], "mode": "any"}

# Feature augmentation with action
{"feature_augmentation": [roles.SNV(), roles.Detrend()], "action": "extend"}

# Branch with steps
{"branch": {"by_source": True, "steps": {"source_0": [...], "source_1": [...]}}}
```

---

## See Also

- {doc}`../reference/generator_keywords` -- Generator syntax (`_or_`, `_range_`, `_grid_`, etc.)
- {doc}`../reference/transforms` -- Available transforms
- {doc}`../reference/augmentations` -- Available augmentation operators
- {doc}`../reference/filters` -- Available filters for `tag` and `exclude`
- {doc}`../reference/models` -- Available models
- {doc}`../reference/splitters` -- Available splitters

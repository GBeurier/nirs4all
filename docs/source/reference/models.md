# Built-in Models Reference

A regression model predicts a measured quantity; a classifier predicts a category. Begin with a simple calibration and identical validation folds before adding automatic preprocessing, kernels or neural complexity. The tables below enumerate spectroscopy models and their controls.

## Choose a model by the target and structure of your data

Read {doc}`nodes/model` for the worked result figure, expected dimensions and exercises. Choose a family below to compare the enumerated operators.

## Same worked recipe in JSON, YAML and Python

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    {
      "class": "n4m:preprocessing.scatter.snv"
    },
    {
      "split": {
        "class": "sklearn.model_selection.KFold",
        "params": {
          "n_splits": 3,
          "shuffle": true,
          "random_state": 42
        }
      }
    },
    {
      "model": {
        "class": "sklearn.cross_decomposition.PLSRegression",
        "params": {
          "n_components": 2
        }
      },
      "name": "PLS-2"
    }
  ]
}
```
:::

:::{tab-item} YAML
:sync: yaml

```yaml
pipeline:
- class: n4m:preprocessing.scatter.snv
- split:
    class: sklearn.model_selection.KFold
    params:
      n_splits: 3
      shuffle: true
      random_state: 42
- model:
    class: sklearn.cross_decomposition.PLSRegression
    params:
      n_components: 2
  name: PLS-2
```
:::

:::{tab-item} Python
:sync: python

```python
from n4m import roles
from sklearn.model_selection import KFold
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    roles.SNV(), KFold(n_splits=3, shuffle=True, random_state=42),
    {"model": PLSRegression(n_components=2), "name": "PLS-2"},
]
```
:::

::::

Use these operators with the nirs4all Python library. For recipes based on method IDs in R, Octave or WebAssembly, see {doc}`/guide/languages`.

---

## Adaptive PLS (Auto-Preprocessing)

These models automatically select the best preprocessing operator for each PLS component.

| Class | Key Parameters | Description |
|-------|---------------|-------------|
| `roles.AOMPLS` | `max_components=15`, `cv=5`, `center_x=True`, `center_y=True` | Chooses one operator and the number of components by cross-validation |
| `roles.POPPLS` | `max_components=15`, `cv=5` | Chooses one operator for each component |

`op_kinds`, `op_params` and `param_offsets` describe the operators to try. By default they are those of the AOM paper.

---

## AOM-Ridge and Operator Chains

These nodes of `n4m.roles` extend Ridge and PLS-Ridge calibration with banks of operators.

| Class | Key Parameters | Description |
|-------|---------------|-------------|
| `roles.AOMRidgeGlobal` | `ridge_lambdas=(1e-4, 0.01, 1, 100)`, `cv=5` | One operator and one penalty chosen by CV |
| `roles.AOMRidgeSuperblock` | `alphas=(1e-4, 0.01, 1, 100)`, `block_scaling="rms"`, `cv=5` | Ridge on all operators together |
| `roles.AOMRidgeActiveSuperblock` | `active_top_m=20`, `cv=5` | Ridge on the operators kept by a screening |
| `roles.AOMRidgeMKLSuperblock` | `weight_strategy="kta"`, `mkl_top_k=6`, `cv=5` | Ridge with a learned weight for each operator |
| `roles.AOMRidgePLSSuperblock` | `pls_components=(1, 2, ..., 15)`, `ridge_lambdas=(0, 0.1, 1, 10)`, `cv=5` | PLS on all operators with a ridge penalty |
| `roles.AOMRidgeBlender` | `profile="compact"`, `regularizer=0.01`, `cv=5` | Convex blend of AOM-Ridge variants |
| `roles.AOMChainRidgePLS` | `pls_components=(1, 2, ..., 15)`, `policy="grid"`, `cv=5` | PLS-Ridge on chains of operators |

Usage:

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    {
      "split": "sklearn.model_selection._split.GroupKFold",
      "group_by": "batch_id"
    },
    {
      "model": {
        "class": "n4m:aom_pop.ridge_blender",
        "params": {
          "cv": 5
        }
      }
    }
  ]
}
```
:::

:::{tab-item} YAML
:sync: yaml

```yaml
pipeline:
- split: sklearn.model_selection._split.GroupKFold
  group_by: batch_id
- model:
    class: n4m:aom_pop.ridge_blender
    params:
      cv: 5
```
:::

:::{tab-item} Python
:sync: python

```python
from n4m import roles
from sklearn.model_selection import GroupKFold

pipeline = [
    {"split": GroupKFold(n_splits=5), "group_by": "batch_id"},
    {"model": roles.AOMRidgeBlender(cv=5)},
]
```
:::

::::

When enabled, nirs4all forwards the pipeline folds to `cv`, `cv_splitter`,
`outer_cv`, `inner_cv`, or `external_folds` depending on the estimator API.

See {doc}`../user_guide/models/aom_models` for the full user guide.

---

## Native PLS Models

These classes come from the Methods package. Import them from `n4m.roles`:

```python
from n4m import roles
from sklearn.model_selection import KFold

pipeline = [
    KFold(n_splits=3, shuffle=True, random_state=42),
    {"model": roles.OPLS(n_components=2)},
]
```

All of them use `n_components=2` unless you change it (`KOPLS`: 1). Choose the
number of components for your data.

| Class | Key Parameters | Description |
|-------|---------------|-------------|
| `roles.PLSRegression` | `solver="nipals"`, `scale_x=True`, `scale_y=True` | PLS regression. `solver="simpls"` selects the SIMPLS algorithm |
| `roles.RobustPLS` | `huber_k=0` (the published constant of the weighting), `max_irls_iter=30`, `weighting="prm"` | PLS that gives less weight to outliers |
| `roles.RecursivePLS` | `window_size` (required) | PLS on a moving window of recent samples |
| `roles.OPLS` | `pls_components=1`, `scale_x=True` | Orthogonal PLS: separates the variation of X that is not related to y |
| `roles.KOPLS` | `n_components=1`, `n_orthogonal=1`, `kernel="rbf"`, `gamma=0` | OPLS with a kernel, for nonlinear relations |
| `roles.KernelPLS` | `kernel="rbf"`, `gamma=0`, `degree=3`, `coef0=1` | PLS on a kernel matrix |
| `roles.LWPLS` | `n_neighbors` (required), `mode="weighted"`, `lambda_in_similarity=1` | Locally weighted PLS: a local model for each predicted sample |
| `roles.MBPLS` | `block_weighting="sqrt_width"`, `solver="nipals"`, `standardize=False`, `scale_y=False` | Multi-block PLS. `scale_y=True` gives every target the same weight. Needs a dataset with several sources |
| `roles.SparseSIMPLS` | `sparsity_lambda=0.05` | PLS with some loadings set to zero |

Classifiers:

| Class | Key Parameters | Description |
|-------|---------------|-------------|
| `roles.PLSDA` | `scale_x=True` | PLS discriminant analysis, two or more classes |
| `roles.OPLSDA` | `pls_components=1`, `scale_x=True` | OPLS followed by discriminant analysis |
| `roles.SparsePLSDA` | `sparsity_lambda=0.05`, `classifier="lda"` | PLS discriminant analysis with sparse loadings |

`KOPLS`, `KernelPLS` and `LWPLS` need their training rows to predict, so the rows
are written in every exported model. A run refuses them until you accept this
with `{"model": roles.LWPLS(n_neighbors=30), "allow_training_rows_in_artifact": True}`.

To select wavelength intervals, put a selector such as `roles.IntervalSelect()`,
`roles.BiPLS()` or `roles.SiPLS()` before the model. See
{doc}`../reference/transforms`.

---

## Kernel PLS with Featurizers

Import these from `nirs4all.operators.models`.

| Class | Key Parameters | Description |
|-------|---------------|-------------|
| `OKLMPLS` | `n_components=5`, `featurizer=None` | Online Kernel Learning Machine PLS -- adaptive kernel PLS with pluggable featurizers |

Available featurizers for `OKLMPLS`: `IdentityFeaturizer`, `PolynomialFeaturizer`, `RBFFeaturizer`.

A PLS on fractional convolutions, which 1.10 called `FCKPLS`, is a recipe of three steps:

```python
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler

pipeline = [
    StandardScaler(),
    # Five filters, from a smoothing (0) to a second derivative (2), on 15 points.
    roles.FCKStaticTransformer(kernel_size=15, alphas=[0, 0.5, 1, 1.5, 2], sigmas=[1], sigma=2, mode="constant"),
    {"model": PLSRegression(n_components=10)},
]
```

---

## Meta-Model Stacking

| Class | Key Parameters | Description |
|-------|---------------|-------------|
| `MetaModel` | `model`, `source_models="all"`, `use_proba=False`, `stacking_config=None` | Meta-model for stacking branch predictions; configurable via `StackingConfig` |

Configuration classes: `StackingConfig`, `TestAggregation`, `BranchScope`.

Source model selectors: `SourceModelSelector`, `AllPreviousModelsSelector`, `ExplicitModelSelector`, `TopKByMetricSelector`, `DiversitySelector`, `SelectorFactory`.

---

## See Also

- {doc}`../reference/transforms` -- Preprocessing transforms
- {doc}`../reference/splitters` -- Cross-validation splitters
- {doc}`../reference/pipeline_keywords` -- Pipeline keyword syntax (including `model`)

## Understand the fitted object

```{figure} /assets/guide/model.svg
:alt: A prediction is compared with its observed target in the same units.

Educational workflow result; read the accompanying explanation for scope and interpretation.
```

An estimator learns state from X and y, predicts future rows using that state,
and returns values which the target-processing node can map back to original
units. The exported predictor also needs its preceding preprocessing. Model
coefficients alone do not encode MSC references, selected channels or units.

**PLS variants.** Standard PLS creates supervised latent components. SIMPLS
is another algorithm for the same purpose, not a new target or evaluation
protocol. RobustPLS reduces outlier influence; RecursivePLS follows recent
samples through a moving window. SparseSIMPLS constrains loading
support. OPLS separates predictive
and orthogonal variation, while KOPLS extends that separation in kernel space.
Use the smallest adequate component count and inspect fold-to-fold stability.
The number must be valid in every training fold, including internal CV.

**Nonlinearity and locality.** In KernelPLS and KOPLS, the kernel `gamma`,
degree and regularization assumptions influence the geometry. OKLMPLS uses a
featurizer, and LWPLS fits a
query-dependent local calibration. Local prediction can be substantially more
expensive than a single global matrix multiplication. Check the fitted
artifact's supported consumer profile before deploying such an estimator.

**Multiblock and multimodal inputs.** MBPLS organizes feature blocks;
`MultimodalRegressor` prepares each source with its own transform. Early feature fusion, multiblock estimation and late prediction
fusion have different semantics. See {doc}`/user_guide/pipelines/multi_source`.

**Adaptive operator banks.** AOM/POP families learn preprocessing alongside
latent components. AOM-Ridge variants search regularized calibrations;
Blender combines candidates. AOMChainRidgePLS searches chains of operators. Internal tuning is additional
to the workflow's outer evaluation. Forward independent-unit/group-aware
folds where supported, and preserve the bank and chosen state in export.

**Stacking and residual learning.** MetaModel consumes prior model
predictions selected by its configuration. A meta-model trained on in-sample predictions
can learn unrealistically small residuals. Use out-of-fold predictions for
training its input. A residual learner adds a correction to a base model;
its exact `base`/`learner` constructor contract is documented in
{doc}`nodes/residual`. See {doc}`nodes/merge` for prediction fusion.

## Interpret a component sweep

```{figure} /assets/guide/model_selection.svg
:alt: Illustrative training RMSE falls continuously while validation RMSE is smallest with four components and then rises.

A synthetic teaching curve: select four components from validation rather
than the smallest training error. These values are not a product benchmark.
```

The search changes the estimator's capacity. Every candidate needs its own
fitted preprocessing and model for each training fold. Refit the selected
recipe on the development population only after selection. Use untouched test
rows to estimate performance; report that score separately from the score
which selected the recipe. Prediction intervals require additional calibration
evidence, not simply a larger component count.

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    "n4m:preprocessing.scatter.snv",
    {
      "class": "sklearn.model_selection._split.KFold",
      "params": {
        "shuffle": true,
        "random_state": 42
      }
    },
    {
      "_or_": [
        {
          "model": "sklearn.cross_decomposition._pls.PLSRegression"
        },
        {
          "model": {
            "class": "sklearn.cross_decomposition._pls.PLSRegression",
            "params": {
              "n_components": 4
            }
          }
        },
        {
          "model": {
            "class": "sklearn.cross_decomposition._pls.PLSRegression",
            "params": {
              "n_components": 6
            }
          }
        }
      ]
    }
  ]
}
```
:::

:::{tab-item} YAML
:sync: yaml

```yaml
pipeline:
- n4m:preprocessing.scatter.snv
- class: sklearn.model_selection._split.KFold
  params:
    shuffle: true
    random_state: 42
- _or_:
  - model: sklearn.cross_decomposition._pls.PLSRegression
  - model:
      class: sklearn.cross_decomposition._pls.PLSRegression
      params:
        n_components: 4
  - model:
      class: sklearn.cross_decomposition._pls.PLSRegression
      params:
        n_components: 6
```
:::

:::{tab-item} Python
:sync: python

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from n4m import roles

# Define three alternative calibrations in Python.
pipeline = [
    roles.SNV(),
    KFold(n_splits=5, shuffle=True, random_state=42),
    {"_or_": [
        {"model": PLSRegression(n_components=2)},
        {"model": PLSRegression(n_components=4)},
        {"model": PLSRegression(n_components=6)},
    ]},
]
```
:::

::::

For exact generator placement and execution, use the examples in
{doc}`nodes/generators` and `U04_pls_variants.py`. The native catalog uses
native IDs and parameter contracts rather than sklearn import paths.

## More models than this spectroscopy shortlist

The nirs4all Python library also routes compatible sklearn estimators and installed neural
framework models. A discoverable class is not necessarily appropriate for the
task: for example, a classifier needs categorical targets, a count model has
domain constraints, and a supervised feature selector needs training-only y.
Inspect the constructor and fit/predict contract under {doc}`/api/modules`.
`U01_multi_model.py`, `U02_hyperparameter_tuning.py`,
`U03_stacking_ensembles.py` and `U07_aom_panoply.py` connect those APIs to
full pipelines.

## One model on several sources

`MultimodalRegressor(transformers, model)` and `MultimodalClassifier(transformers, model)`
give one transform for each named source, then one model on their columns side by
side. Each transform learns from the training rows of its fold.

| Argument | Meaning |
|---|---|
| `transformers` | The transform of each source by its name; `None` reads the source as it is |
| `model` | The model |
| `fusion` | `"early"` (default) puts the columns side by side. `"intermediate"` gives the model one block for each source, as `MBPLS` of `n4m.roles` reads |
| `source_weights` | What multiplies the columns of a source, by its name: 1 by default |
| `missing_source_policy` | `"error"` (default), or `"zero_with_indicator"` for samples that lack a source: they have zeros there, and one more column for each source says which samples have it |

A search reaches the parameters inside, for example `transformers__nir__n_components`,
`source_weights__nir` or `model__alpha`.

`TensorPCA(n_components=None, whiten=False, random_state=None)` is a PCA of images
or series of one shape. It refuses arrays of another shape at the prediction.

{doc}`/user_guide/pipelines/multi_source` has a complete example.

## Principal component regression

`roles.PCR()` from `n4m` uses two components and scales X. Use
`roles.PCR(n_components=10, scale_x=False)` for the previous centered-only profile.
The estimator fits PCA on X and ordinary least squares on the
retained scores. It is a useful unsupervised-representation baseline against
PLS: directions of largest X variance may not be the directions most useful
for predicting y. Fit both PCA and regression inside each training fold,
search component count using validation, and retain the fitted Methods estimator.

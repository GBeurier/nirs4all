# Models

This section covers model training, comparison, and optimization in NIRS4ALL.

```{toctree}
:maxdepth: 2

training
hyperparameter_tuning
structural_hpo
native_tuning_conformal
calibration_and_robustness
native_pls_phase_controls
native_pls_fold_hpo
cv_weight_warm_start
aom_models
deep_learning
tabpfn_nirs
```

## Overview

NIRS4ALL supports a wide range of machine learning models from different frameworks. This section covers model training workflows.

::::{grid} 2
:gutter: 3

:::{grid-item-card} 🎯 Model Training
:link: training
:link-type: doc

Train models with cross-validation and evaluate performance.

+++
{bdg-primary}`Essential`
:::

:::{grid-item-card} ⚙️ Hyperparameter Tuning
:link: hyperparameter_tuning
:link-type: doc

Optimize models with Optuna integration and grid search.

+++
{bdg-success}`Optimization`
:::

:::{grid-item-card} Prediction Intervals and Robustness
:link: calibration_and_robustness
:link-type: doc

Give each prediction an interval with a known coverage, and measure how the errors change when the spectra change.

+++
{bdg-success}`Reliability`
:::

:::{grid-item-card} Native Tuning
:link: native_tuning_conformal
:link-type: doc

Search the parameters of a model with `run(tuning=...)` on rows that you give, and calibrate the best one.

+++
{bdg-info}`Experimental`
:::

:::{grid-item-card} 🧠 Deep Learning
:link: deep_learning
:link-type: doc

Use TensorFlow, PyTorch, and JAX models in pipelines.

+++
{bdg-warning}`Neural Networks`
:::

:::{grid-item-card} AOM Models
:link: aom_models
:link-type: doc

Learn the preprocessing with the calibration: AOM-PLS, AOM-Ridge, Blender and operator chains.

+++
{bdg-primary}`Spectroscopy`
:::

:::{grid-item-card} 🤖 TabPFN for NIRS
:link: tabpfn_nirs
:link-type: doc

Fixed-recipe TabPFN regressor that matches per-dataset HPO without it.

+++
{bdg-info}`No HPO`
:::

::::

## Supported Model Frameworks

| Framework | Import | Examples |
|-----------|--------|----------|
| **scikit-learn** | Direct | PLSRegression, RandomForest, SVM |
| **TensorFlow/Keras** | `nirs4all[tensorflow]` | Sequential, Custom architectures |
| **PyTorch** | `nirs4all[torch]` | nn.Module subclasses |
| **JAX** | `nirs4all[jax]` | Flax/Haiku models |

## Quick Example

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

result = nirs4all.run([
    MinMaxScaler(),
    KFold(n_splits=5),
    {"model": PLSRegression(n_components=10)}
], dataset="data/")
print(f"RMSE: {result.best_rmse:.4f}")
```

## Built-in NIRS Models

NIRS4ALL includes specialized models optimized for spectroscopy:

### PLS Variants

| Model | Description |
|-------|-------------|
| **AOMPLSRegressor** | Adaptive Operator-Mixture PLS — auto-selects best preprocessing from operator bank |
| **roles.AOMRidgeGlobal** / **roles.AOMRidgeSuperblock** | AOM-Ridge with one selected operator / with all operators |
| **roles.AOMRidgeBlender** | Convex blend of AOM-Ridge variants |
| **roles.AOMChainRidgePLS** | PLS-Ridge on chains of operators |
| **POPPLSRegressor** | Per-Operator-Per-component PLS — different operator per component via PRESS |
| **FCKPLS** | Fractional Convolution Kernel PLS |
| **roles.PLSDA** / **roles.OPLSDA** | PLS / orthogonal PLS discriminant analysis |
| **roles.OPLS** | Orthogonal PLS |
| **roles.MBPLS** | Multi-Block PLS |
| **roles.RobustPLS** | PLS that gives less weight to outliers |
| **roles.LWPLS** | Locally Weighted PLS |
| **roles.SparseSIMPLS** | Sparse PLS |

Import the names that start with `roles.` with `from n4m import roles`, `AOMPLSRegressor`
and `POPPLSRegressor` from `n4m.model_selection.aom_search`, and `FCKPLS` from
`nirs4all.operators.models`. The {doc}`/reference/models` page lists their
parameters.

```python
from n4m import roles
from n4m.model_selection.aom_search import AOMPLSRegressor, POPPLSRegressor

# Native n4m AOM-PLS: select preprocessing and component count by CV
pipeline = [
    KFold(n_splits=5),
    {"model": AOMPLSRegressor(max_components=10, cv=5)}
]

# Native n4m AOM-Ridge Blender: convex blend of AOM-Ridge variants
pipeline = [
    KFold(n_splits=5),
    {"model": roles.AOMRidgeBlender(cv=5)}
]

# Native n4m POP-PLS: selects a different operator per component
pipeline = [
    KFold(n_splits=5),
    {"model": POPPLSRegressor(max_components=15, cv=5)}
]
```

### Deep Learning

- **nicon** - 1D CNN for NIR spectra
- **decon** - 1D CNN with separable convolutions

Choose the framework by the import. The PyTorch versions are in
`nirs4all.operators.models.pytorch.nicon`. See {doc}`deep_learning`.

```python
from nirs4all.operators.models.pytorch.nicon import decon

pipeline = [
    MinMaxScaler(),
    KFold(n_splits=5),
    {"model": decon}
]
```

## See Also

- {doc}`/reference/operator_catalog` - All available operators
- {doc}`/user_guide/pipelines/stacking` - Model stacking and ensembles
- {doc}`/developer/index` - Custom model integration

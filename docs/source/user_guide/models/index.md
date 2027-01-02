# Models

```{toctree}
:maxdepth: 2

training
hyperparameter_tuning
warm_start
calibration_and_robustness
aom_models
deep_learning
tabpfn_nirs
```

| Page | Content |
| --- | --- |
| {doc}`training` | Train models with cross-validation, and compare them |
| {doc}`hyperparameter_tuning` | Search the parameters of a model |
| {doc}`warm_start` | Start the final network from the weights of a fold |
| {doc}`calibration_and_robustness` | Prediction intervals with a known coverage, and errors when the spectra change |
| {doc}`aom_models` | Learn the preprocessing with the calibration: AOM-PLS, AOM-Ridge and chains of operators |
| {doc}`deep_learning` | PyTorch, TensorFlow and JAX models |
| {doc}`tabpfn_nirs` | A TabPFN regressor with fixed settings |

## Supported Model Frameworks

| Framework | Import | Examples |
|-----------|--------|----------|
| **scikit-learn** | Direct | PLSRegression, RandomForest, SVM |
| **TensorFlow/Keras** | `nirs4all[tensorflow]` | Sequential, Custom architectures |
| **PyTorch** | `nirs4all[torch]` | nn.Module subclasses |
| **JAX** | `nirs4all[jax]` | Flax/Haiku models |

## Quick Example

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

result = nirs4all.run([
    MinMaxScaler(),
    KFold(n_splits=5),
    {"model": PLSRegression(n_components=10)}
], dataset="data/")
print(f"RMSECV: {result.best.score('cv.rmse'):.4f}")
```

## Built-in NIRS Models

NIRS4ALL includes specialized models optimized for spectroscopy:

### PLS Variants

| Model | Description |
|-------|-------------|
| **roles.AOMPLS** | Adaptive Operator-Mixture PLS — auto-selects best preprocessing from operator bank |
| **roles.AOMRidgeGlobal** / **roles.AOMRidgeSuperblock** | AOM-Ridge with one selected operator / with all operators |
| **roles.AOMRidgeBlender** | Convex blend of AOM-Ridge variants |
| **roles.AOMChainRidgePLS** | PLS-Ridge on chains of operators |
| **roles.POPPLS** | Per-Operator-Per-component PLS — different operator per component via PRESS |
| **roles.PLSDA** / **roles.OPLSDA** | PLS / orthogonal PLS discriminant analysis |
| **roles.OPLS** | Orthogonal PLS |
| **roles.MBPLS** | Multi-Block PLS |
| **roles.RobustPLS** | PLS that gives less weight to outliers |
| **roles.LWPLS** | Locally Weighted PLS |
| **roles.SparseSIMPLS** | Sparse PLS |

Import these names with `from n4m import roles`. The {doc}`/reference/models` page lists their
parameters.

```python
from n4m import roles

# Native n4m AOM-PLS: select preprocessing and component count by CV
pipeline = [
    KFold(n_splits=5),
    {"model": roles.AOMPLS(max_components=10, cv=5)}
]

# Native n4m AOM-Ridge Blender: convex blend of AOM-Ridge variants
pipeline = [
    KFold(n_splits=5),
    {"model": roles.AOMRidgeBlender(cv=5)}
]

# Native n4m POP-PLS: selects a different operator per component
pipeline = [
    KFold(n_splits=5),
    {"model": roles.POPPLS(max_components=15, cv=5)}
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

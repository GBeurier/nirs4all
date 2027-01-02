# Model Training

This guide covers how to train models in NIRS4ALL, including cross-validation and accessing results.

## Overview

Model training in NIRS4ALL follows a simple pattern:

1. Add a cross-validation splitter to your pipeline
2. Add one or more model steps
3. Run the pipeline and access predictions

```python
pipeline = [
    # ... preprocessing steps ...
    ShuffleSplit(n_splits=5, random_state=42),                    # Cross-validation
    {"model": PLSRegression(n_components=10)}    # Model
]
```

## Basic Model Training

### Single Model

The simplest case - train one model:

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
import nirs4all

result = nirs4all.run(
    pipeline=[
        ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
        {"model": PLSRegression(n_components=10)}
    ],
    dataset="sample_data/regression.yaml",
    verbose=1
)

print(f"Best RMSE: {result.best_score:.4f}")
```

### Multiple Models

Compare multiple models in one run:

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge

result = nirs4all.run([
    ShuffleSplit(n_splits=3, random_state=42),

    # Each model is trained and evaluated
    {"name": "PLS-5", "model": PLSRegression(n_components=5)},
    {"name": "PLS-10", "model": PLSRegression(n_components=10)},
    {"name": "PLS-15", "model": PLSRegression(n_components=15)},
    {"model": Ridge(alpha=1.0)},
    {"model": RandomForestRegressor(n_estimators=100)},
], "sample_data/regression.yaml", verbose=1)

# Compare results
for pred in result.top(n=5):
    print(f"{pred['model_name']}: RMSE={pred['scores']['val']['rmse']:.4f}")
```

### Named Models

Give models custom names for easier identification:

```python
pipeline = [
    ShuffleSplit(n_splits=3, random_state=42),

    {"name": "PLS-5", "model": PLSRegression(n_components=5)},
    {"name": "PLS-10", "model": PLSRegression(n_components=10)},
    {"name": "RF-100", "model": RandomForestRegressor(n_estimators=100)},
]
```

## Fit supervised transforms across spectral sources

Use the source boundary to choose where a selector sees its inputs.
In this example each source gets a separate scaler fitted on the current
training rows. The selector chooses three features across the joined matrix.

```python
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

pipeline = [
    StandardScaler(),
    {"merge": {"sources": "concat"}},
    SelectKBest(f_regression, k=3),
    KFold(3),
    Ridge(),
]
```

Move the selector before the merge to keep three features per source.
The spelling `{"merge_sources": "concat"}` means the same. Each fold fits the
transforms on its own training rows, and the final model on all of them.

For a model with `finetune_params`, each trial fits fresh transforms and a fresh
selector on the inner training rows. The best parameters then apply to a new fit
on the training rows of the fold.

For scikit-learn `SequentialFeatureSelector` with integer `cv`, the
library controls its inner folds on each outer training set. It does
not receive the outer grouping identities. Choose a group-aware
procedure if the inner split must also keep repetitions together.

## Retain CPU AutoGluon and neural models in a workspace

The workspace keeps the final model of these libraries. Reading the state of a
Python model can run code, so open a workspace or a `.n4a` file only from a source
that you trust. {doc}`/reference/storage` explains how to take a model out of a
workspace.

### AutoGluon LightGBM

Use the installed AutoGluon Tabular and LightGBM providers with a fixed
`GBM` configuration. The profile admits `num_boost_round`,
`medium_quality`, a positive `time_limit`, a positive integer `num_cpus`, `verbosity` from 0 to 4 and
`num_gpus=0`. Other model families, additional GBM options and GPU
training are refused.

The dataset task determines the AutoGluon problem type. Declare regression
explicitly when integer-valued responses are measurements. For classification,
the retained training vocabulary defines the class identities. Public replay
returns the original labels. AutoGluon's probability columns follow its fitted
class order, even when a prediction request represents only one class.

```python
import numpy as np
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset

rng = np.random.default_rng(42)
X = rng.normal(size=(120, 4)).astype(np.float32)
dataset = SpectroDataset("integer-response")
dataset.add_samples(X, {"partition": "train"})
dataset.set_task_type("regression")
dataset.add_targets(np.where(X[:, 0] > 0, 27, 7))
step = {
    "framework": "autogluon",
    "train_params": {
        "hyperparameters": {"GBM": {"num_boost_round": 10}},
        "presets": "medium_quality",
        "time_limit": 30,
        "num_cpus": 1,
        "num_gpus": 0,
    },
}
with nirs4all.run(
    [KFold(2, shuffle=True, random_state=4), step], dataset,
    workspace_path="ag-gbm-project",
) as result:
    result.export("ag-gbm.n4a")

prediction = nirs4all.predict("ag-gbm.n4a", X[:5])
```

### TensorFlow/Keras and JAX/Flax

For TensorFlow, use the `tensorflow-cpu` wheel and Keras with its TensorFlow
backend. For JAX, install CPU `jax` and `jaxlib` with Flax and Optax and set
`JAX_PLATFORMS=cpu` before starting Python, including when reopening.
Both backends support the SDK's `customizable_decon` and
`customizable_decon_classification` factories. Use concrete factory
`model_params` and fixed `train_params` or `refit_params`, such as
`epochs` and `batch_size`. `custom_callbacks` takes your own Keras
callbacks. The workspace profile refuses model parameter
generators, nested compile or fit overrides, and
replacing the factory or template through training controls.

The following step uses TensorFlow. For JAX, import the same factory name
from `nirs4all.operators.models.jax.nicon`. Use the run-and-reopen pattern
above with `(X, y)` as the dataset and a fresh project path.

```python
import numpy as np
from nirs4all.operators.models.tensorflow.nicon import customizable_decon

X = rng.uniform(0, 1, (12, 128)).astype(np.float32)
y = (X[:, 0] + X[:, 1]) / 2
step = {
    "model": customizable_decon,
    "model_params": {"dense_units2": 16},
    "train_params": {"epochs": 1, "batch_size": 4},
}
```

For a template, replace the factory step with
`{"model": template, "train_params": {"epochs": 1, "batch_size": 4}}`.
The Keras template must be an uncompiled, built `Sequential` with an
explicit input shape, built-in `Flatten` and `Dense` layers, and supported
built-in settings. The SDK preserves its input shape and initial weight
values and dtype. The Flax template must be an unbound SDK `DynamicModel`
with SDK `Flatten` and Flax `Dense`. Its Dense layers preserve `features`
and `use_bias` and use the standard Flax initializers and other defaults.
Custom layers, subclasses, Lambda layers and custom initializers are
outside both template profiles. Template steps do not take `model_params`.

A Keras network that you compiled runs too. The run uses the optimizer, the
loss and the metrics of `model.compile()`, except those that `train_params` names.

```python
# Keras
from tensorflow import keras

template = keras.Sequential([
    keras.layers.Input((X.shape[1], 1)), keras.layers.Flatten(), keras.layers.Dense(1),
])
```

```python
# Flax
from flax import linen as nn
from nirs4all.operators.models.jax.nicon import DynamicModel, Flatten

template = DynamicModel(layers=[Flatten(), nn.Dense(features=1, use_bias=False)])
```

## Cross-Validation

### Available Splitters

NIRS4ALL supports all sklearn splitters:

| Splitter | Use Case |
|----------|----------|
| `ShuffleSplit` | Random train/val splits (recommended for regression) |
| `KFold` | K consecutive folds |
| `StratifiedKFold` | Maintains class distribution (classification) |
| `GroupKFold` | Keeps groups together |
| `LeaveOneOut` | Leave one sample out (small datasets) |
| `TimeSeriesSplit` | Respects temporal order |

### ShuffleSplit (Recommended)

```python
from sklearn.model_selection import ShuffleSplit

pipeline = [
    # 5 random 75%/25% train/val splits
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
    {"model": PLSRegression(n_components=10)}
]
```

### KFold

```python
from sklearn.model_selection import KFold

pipeline = [
    # 5-fold cross-validation
    KFold(n_splits=5, shuffle=True, random_state=42),
    {"model": PLSRegression(n_components=10)}
]
```

### StratifiedKFold (Classification)

```python
from sklearn.model_selection import StratifiedKFold

pipeline = [
    # Maintains class balance in each fold
    StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    {"model": LogisticRegression()}
]
```

### GroupKFold (Group Data)

When samples belong to groups (e.g., multiple measurements per subject):

```python
from sklearn.model_selection import GroupKFold

pipeline = [
    # Keeps all samples from a group in same fold
    # Groups come from metadata column
    {"split": GroupKFold(n_splits=5), "group_by": "subject_id"},
    {"model": PLSRegression(n_components=10)}
]
```

## Accessing Results

### The Result Object

`nirs4all.run()` returns a `RunResult` with convenient accessors:

```python
result = nirs4all.run(pipeline, dataset)

# Quick access
result.best_score        # Test score, NaN without test rows
result.best              # Best prediction entry (dict)
result.num_predictions   # Total number of prediction entries

# Top performers
result.top(n=5)                                    # Top 5 by default metric
result.top(n=5, rank_metric='r2')                  # Top 5 by R²

# All prediction rows
result.predictions       # Predictions object, see "Filtering Results"
```

### Prediction Entry Structure

Each prediction entry contains:

```python
pred = result.top(n=1)[0]
print(pred['model_name'])      # "PLSRegression"
print(pred['scores']['val']['rmse'])  # 0.1234
print(pred['scores']['val']['r2'])    # 0.9876
print(pred['fold_id'])         # "fold0", "fold1", …, "avg", "w_avg" or "final"
print(pred['preprocessings'])  # "SNV>MinMaxScaler"
print(pred['y_true'])          # numpy array
print(pred['y_pred'])          # numpy array
```

### Filtering Results

```python
# Rows of one model
pls_preds = result.predictions.filter_predictions(model_name='PLSRegression')

# Rows of one fold
fold_0 = result.predictions.filter_predictions(fold_id='fold0')

# Rows of the test partition
test_preds = result.predictions.filter_predictions(partition='test')
```

## Regression Models

### PLS Regression (Recommended for NIRS)

```python
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"model": PLSRegression(n_components=10)}
]
```

**Key parameters:**
- `n_components`: Number of latent variables (typically 1-30 for NIRS)

### Ridge Regression

```python
from sklearn.linear_model import Ridge

pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"model": Ridge(alpha=1.0)}
]
```

**Key parameters:**
- `alpha`: Regularization strength (higher = more regularization)

### Random Forest

```python
from sklearn.ensemble import RandomForestRegressor

pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"model": RandomForestRegressor(n_estimators=100, random_state=42)}
]
```

**Key parameters:**
- `n_estimators`: Number of trees (100-500 typical)
- `max_depth`: Maximum tree depth (None = unlimited)

### Support Vector Regression

```python
from sklearn.svm import SVR

pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"model": SVR(kernel='rbf', C=1.0)}
]
```

## Classification Models

### Logistic Regression

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

result = nirs4all.run(
    [
        StratifiedKFold(n_splits=5),
        {"model": LogisticRegression(max_iter=1000)}
    ],
    "sample_data/classification",
    verbose=1
)
```

### Random Forest Classifier

```python
from sklearn.ensemble import RandomForestClassifier

pipeline = [
    StratifiedKFold(n_splits=5),
    {"model": RandomForestClassifier(n_estimators=100)}
]
```

### Support Vector Classifier

```python
from sklearn.svm import SVC

pipeline = [
    StratifiedKFold(n_splits=5),
    {"model": SVC(kernel='rbf', probability=True)}
]
```

## Target Processing

Scale or transform targets:

```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler

pipeline = [
    # Scale features
    MinMaxScaler(),

    # Scale targets (applied before training, inverted after)
    {"y_processing": MinMaxScaler()},
    # OR
    {"y_processing": StandardScaler()},

    ShuffleSplit(n_splits=3, random_state=42),
    {"model": PLSRegression(n_components=10)}
]
```

:::{note}
Target scaling is automatically inverted when making predictions, so metrics are computed on the original scale.
:::

## Model Persistence

### Export for Production

```python
# Export the classifier fitted above
result.export("my_model.n4a")
```

### Load and Use

```python
predictions = nirs4all.predict("my_model.n4a", X_new)  # Same columns as the classification data
y_pred = predictions.y_pred
```

## Tips and Best Practices

### Choosing n_components for PLS

```python
# Try a range of components

result = nirs4all.run([
    ShuffleSplit(n_splits=5, random_state=42),
    {"name": "PLS-5", "model": PLSRegression(n_components=5)},
    {"name": "PLS-10", "model": PLSRegression(n_components=10)},
    {"name": "PLS-15", "model": PLSRegression(n_components=15)},
    {"name": "PLS-20", "model": PLSRegression(n_components=20)},
], dataset)

# Find optimal
for pred in result.top(n=5, fold_id="avg"):
    print(f"{pred['model_name']}: RMSE={pred['val_score']:.4f}")
```

### Random State for Reproducibility

```python
# Set random_state for reproducible results
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"model": RandomForestRegressor(n_estimators=100, random_state=42)}
]
```

### Place of the splitter

Preprocessing can stand before or after a splitter that only reads the names or the classes of the rows, such as
`ShuffleSplit`: with a seed, it chooses the same rows. A splitter that measures distances between
spectra, such as Kennard-Stone, reads the raw spectra, and stands first:

```python
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import MinMaxScaler

pipeline = [
    roles.KennardStone(test_size=0.25),
    roles.SNV(),
    MinMaxScaler(),
    {"name": "PLS-10", "model": PLSRegression(n_components=10)},
]
```

SNV and MinMaxScaler learn their parameters from the training rows of each fit. See
{doc}`execution order <../../concepts/pipelines>` for learned transforms
used to design a split.

## Long Runs

```python
def show(task):
    print(f"{task['folds_done']}/{task['folds_total']}")

result = nirs4all.run(
    pipeline,
    dataset,
    n_jobs=4,                      # four folds at the same time
    checkpoint="forest.checkpoint",  # keep each finished fold in this file
    progress=show,                 # call this function after each task
    random_state=1,
)
```

`n_jobs` does not change the scores. After a stop or a crash, the same call with the same file takes the finished folds
from it and trains the others. Another recipe, seed or dataset needs another file: the run refuses the old one and says
what differs. An error that `progress` raises stops the run.

## Complete Example

```python
"""Complete model training example."""

import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ShuffleSplit
from n4m.roles import FirstDerivative
from n4m import roles

# Define pipeline
pipeline = [
    # Preprocessing
    roles.SNV(),
    FirstDerivative(),
    MinMaxScaler(),

    # Target scaling
    {"y_processing": MinMaxScaler()},

    # Cross-validation
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),

    # Multiple models
    {"name": "PLS-5", "model": PLSRegression(n_components=5)},
    {"name": "PLS-10", "model": PLSRegression(n_components=10)},
    {"name": "PLS-15", "model": PLSRegression(n_components=15)},
    {"name": "RF-100", "model": RandomForestRegressor(n_estimators=100, random_state=42)},
]

# Run pipeline
result = nirs4all.run(
    pipeline=pipeline,
    dataset="sample_data/regression.yaml",
    name="ModelComparison",
    verbose=1,
    save_artifacts=True
)

# View results
print(f"\n📊 Results Summary:")
print(f"   Total predictions: {result.num_predictions}")
print(f"   Best RMSE: {result.best_score:.4f}")

print("\n🏆 Top 5 Models:")
for i, pred in enumerate(result.top(n=5), 1):
    print(f"   {i}. {pred['model_name']}: RMSE={pred['scores']['val']['rmse']:.4f}, R²={pred['scores']['val']['r2']:.4f}")

# Export the classifier fitted above
result.export("best_model.n4a")
print("\n✅ Best model exported to best_model.n4a")
```

## See Also

- {doc}`/reference/pipeline_syntax` - Complete pipeline syntax
- {doc}`/reference/metrics` - Available evaluation metrics
- {doc}`/user_guide/models/hyperparameter_tuning` - Search the parameters of a model
- {doc}`warm_start` - Start the final network from the weights of a fold

```{seealso}
**Related Examples:**
- [U01: Hello World](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U01_hello_world.py) - Your first training pipeline
- [U02: Basic Regression](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U02_basic_regression.py) - Training with preprocessing and visualization
- [U01: Multi-Model](https://github.com/GBeurier/nirs4all/blob/main/examples/user/04_models/U01_multi_model.py) - Compare multiple models in one run
```

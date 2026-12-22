# Deployment Examples

This section covers saving, loading, and deploying trained NIRS4ALL models for production use.

```{contents} On this page
:local:
:depth: 2
```

## Overview

| Example | Topic | Difficulty | Duration |
|---------|-------|------------|----------|
| [U01](#u01-save-load-and-predict) | Save, Load, Predict | ★★☆☆☆ | ~4 min |
| [U02](#u02-export-bundle) | Export Bundle | ★★☆☆☆ | ~3 min |
| [U03](#u03-workspace-management) | Workspace Management | ★★☆☆☆ | ~3 min |
| [U04](#u04-sklearn-integration) | sklearn Integration | ★★☆☆☆ | ~3 min |

---

## U01: Save, Load, and Predict

**Save trained models and use them for prediction on new data.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/06_deployment/U01_save_load_predict.py)

### What You'll Learn

- Training and automatic model saving
- Prediction on new data
- Exporting and loading models
- Verifying prediction consistency

### Training with Model Saving

Train a pipeline using the module-level API:

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import ShuffleSplit
from sklearn.cross_decomposition import PLSRegression
from n4m.roles import FirstDerivative
from nirs4all.operators.transforms import SNV

# Define pipeline

# Run training
result = nirs4all.run(
    pipeline=[
        MinMaxScaler(),
        SNV(),
        FirstDerivative(),
        ShuffleSplit(n_splits=3, random_state=42),
        {"model": PLSRegression(n_components=10)}
    ],
    dataset="sample_data/regression",
    name="MyPipeline",
    verbose=1,
)

# Get best model info
print(f"Best RMSE: {result.best_rmse:.4f}")
```

### Exporting and Predicting

#### Export the Trained Model

```python
# Export as a portable .n4a bundle
result.export("my_model.n4a")
```

#### Predict on New Data

```python
# Predict using the exported bundle
new_predictions = nirs4all.predict("my_model.n4a", "path/to/new_data")
print(f"Predictions shape: {new_predictions.shape}")
```

### Prediction on NumPy Arrays

```python
import numpy as np

# One row per sample, with the wavelengths of the training data in the same order
X_new = np.random.randn(10, result.best["n_features"])

# Predict directly from array
predictions = nirs4all.predict("my_model.n4a", X_new)
```

### Model Storage Location

`run` stores the results and the fitted models in the workspace. Read them with
`WorkspaceStore`: see {doc}`/reference/workspace`.

---

## U02: Export Bundle

**Export portable model bundles for distribution.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/06_deployment/U02_export_bundle.py)

### What You'll Learn

- Creating portable `.n4a` bundles
- Bundle contents and structure
- Importing bundles
- Version compatibility

### Creating a Bundle

```python
import nirs4all

# After training, export the best model as a bundle
result = nirs4all.run(
    pipeline=pipeline,
    dataset="sample_data/regression",
    verbose=1,
)
result.export("my_model.n4a")
```

### Bundle Contents

A `.n4a` file holds the final model, its fitted preprocessing, the recipe and the
versions of the packages. {doc}`/user_guide/predictions/exporting_models` lists
the entries.

### Loading a Bundle for Prediction

```python
import nirs4all

# Predict using the exported bundle
predictions = nirs4all.predict("my_model.n4a", X_new)
```

### Bundle Portability

Bundles are designed to be portable:

- ✓ Self-contained (all preprocessing included)
- ✓ Version info for compatibility checks
- ✓ Can be shared via email, cloud storage, etc.
- ⚠ Requires compatible Python/library versions

---

## U03: Workspace Management

**Organize and manage your training artifacts.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/06_deployment/U03_workspace_management.py)

### What You'll Learn

- Opening the workspace of a run
- Listing runs, pipelines and scores
- Exporting a stored model

### Reading a Workspace

```python
from nirs4all.pipeline.storage import WorkspaceStore

with WorkspaceStore.open_readonly("workspace") as store:
    runs = store.list_runs(status="completed")
    best = store.query_top_chains(n=5)
```

{doc}`/user_guide/predictions/analyzing_results` shows the queries, and
{doc}`/user_guide/predictions/exporting_models` the export of a stored model.

---

## U04: sklearn Integration

**Use NIRS4ALL models with scikit-learn workflows.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/06_deployment/U04_sklearn_integration.py)

### What You'll Learn

- `NIRSPipeline`, the prediction wrapper
- Using it with scikit-learn metrics and inspection tools
- Using it with SHAP

### NIRSPipeline

Load a trained bundle as a sklearn-compatible estimator:

```python
from nirs4all.sklearn import NIRSPipeline

# Load from exported bundle
model = NIRSPipeline.from_bundle("my_model.n4a")

# Use like any sklearn estimator
predictions = model.predict(X_new)

# Works with sklearn utilities
from sklearn.metrics import mean_squared_error
mse = mean_squared_error(y_true, model.predict(X_test))
```

### SHAP Integration

```python
import shap
from nirs4all.sklearn import NIRSPipeline

# Load model as sklearn-compatible wrapper
model = NIRSPipeline.from_bundle("my_model.n4a")

# Use with SHAP
explainer = shap.Explainer(model.predict, X_train)
shap_values = explainer(X_test)
```

### Tools of scikit-learn

`NIRSPipeline` predicts and scores. It does not train: `fit` raises
`NotImplementedError`, and it cannot be a step of a scikit-learn `Pipeline`. Put
the preprocessing in the nirs4all pipeline. Tools that only predict accept it:

```python
from sklearn.inspection import permutation_importance

importance = permutation_importance(model, X_test, y_test, n_repeats=10)
```

---

## Deployment Best Practices

### 1. Always Validate Before Deployment

```python
import nirs4all

# Load and predict with the exported bundle
preds = nirs4all.predict("my_model.n4a", test_dataset)

# Verify against predictions that you saved after training
assert np.allclose(preds.values[:5], reference_preds[:5])
```

### 2. Document Model Requirements

```python
# Export with descriptive naming
result.export("sugar_model_snv_pls.n4a")

# Training metadata is automatically included in the bundle:
# - Pipeline configuration
# - Training metrics (RMSE, R2)
# - Dataset information
# - Library versions
```

### 3. Version Your Models

```python
# Use descriptive versioned file names for your exports
result.export("sugar_model_v2.1.0.n4a")
```

### 4. Monitor Prediction Quality

```python
# Log predictions for monitoring
import logging

logger = logging.getLogger("nirs4all.predictions")
logger.info(f"Prediction batch: n={len(X_new)}, mean={preds.values.mean():.2f}")
```

---

## Running These Examples

```bash
cd examples

# Run all deployment examples
./run.sh -n "U0*.py" -c user

# Run save/load example
python user/06_deployment/U01_save_load_predict.py
```

## Next Steps

After mastering deployment:

- **Explainability**: Understand model decisions with SHAP
- **Transfer Learning**: Adapt models to new instruments
- **Advanced Pipelines**: Complex branching and merging

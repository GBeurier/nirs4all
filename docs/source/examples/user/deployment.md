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
| [U05](#u05-workspace-and-named-recipes) | Workspace and Named Recipes | ★★☆☆☆ | ~1 min |
| [U06](#u06-prediction-intervals-and-robustness) | Prediction Intervals and Robustness | ★★★☆☆ | ~1 min |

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
from n4m import roles

# Define pipeline

# Run training
result = nirs4all.run(
    pipeline=[
        roles.SNV(),
        FirstDerivative(),
        MinMaxScaler(),
        ShuffleSplit(n_splits=3, random_state=42),
        {"model": PLSRegression(n_components=10)}
    ],
    dataset="sample_data/regression.yaml",
    name="MyPipeline",
    verbose=1,
)

# Get best model info
print(f"RMSECV: {result.best.score('cv.rmse'):.4f}")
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
print(f"Predicted samples: {len(new_predictions)}")
new_predictions.table()
```

### Prediction on NumPy Arrays

```python
import numpy as np

# One row per sample, with the wavelengths of the training data in the same order
X_new = np.random.randn(10, result.best.n_features)

# Predict directly from array
predictions = nirs4all.predict("my_model.n4a", X_new)
```

### Model Storage Location

`run` stores the results and the fitted models in the workspace. Read them with
`open_workspace`: see {doc}`/reference/storage`.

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
    dataset="sample_data/regression.yaml",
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
- Listing the runs and their models
- Exporting a stored model

### Reading a Workspace

```python
from nirs4all import open_workspace

with open_workspace("workspace") as workspace:
    stored = workspace.results()
    print(stored.runs)
    print(stored.models.top(5, each="dataset").table())
```

{doc}`/reference/storage` shows the other methods of a workspace, and
{doc}`/user_guide/predictions/exporting_models` the export of a model.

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
mse = mean_squared_error(y_test, model.predict(X_test))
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
assert np.allclose(preds.predicted[:5], reference_preds[:5])
```

### 2. Document Model Requirements

```python
# Export with descriptive naming
result.export("sugar_model_snv_pls.n4a")

# The file also holds the recipe, the scores and the versions of the libraries.
# It holds no spectra and no measured values, unless you ask for them with `contents`.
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
logger.info(f"Prediction batch: n={len(preds)}, mean={preds.predicted.mean():.2f}")
```

---

## U05: Workspace and Named Recipes

**Keep the runs and the recipes of a project in one folder, and find them again later.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/06_deployment/U05_workspace_and_recipes.py)

### What You'll Learn

- Finding the best run and its model
- Giving a name to a recipe, and running it on other data
- Making one file of the workspace for a colleague

```python
from nirs4all import open_workspace

with open_workspace("workspace") as workspace:
    best = workspace.results(dataset="wheat").models.top(1)[0]
    workspace.save_recipe("wheat", from_run=best.run, tags=["nir"])
    recipe = workspace.recipe("wheat")["pipeline"]

other = nirs4all.run(recipe, "sample_data/regression_2")
```

{doc}`/reference/storage` lists what a workspace can do.

---

## U06: Prediction Intervals and Robustness

**Say how far a prediction can be from the truth, and how the errors grow when the spectra change.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/06_deployment/U06_calibration_and_robustness.py)

### What You'll Learn

- Keeping samples aside to calibrate the intervals
- Checking the coverage on samples that nothing used
- Measuring the errors with noise, an offset and a shift

```python
calibrated = nirs4all.calibrate(result, (X_calibration, y_calibration, names), coverages=[0.8, 0.95])
prediction = nirs4all.predict(result, X_new, sample_ids=[f"new{i}" for i in range(len(X_new))])
intervals = nirs4all.predict_calibrated(calibrated, prediction)
intervals.intervals          # the lower and the upper limit of each sample, for each coverage
```

{doc}`/user_guide/models/calibration_and_robustness` says what a coverage promises.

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

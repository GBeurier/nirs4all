# Retrain and Transfer Learning

Use `nirs4all.predict()` to apply an existing model to new features. Use
`nirs4all.retrain()` when you have **new labelled training data**. This guide
uses a general DAG pipeline with a captured Python estimator. Only load
Python artifacts from a trusted producer.

## Retrain Modes

| Goal | API | Preprocessing | Final estimator |
| --- | --- | --- | --- |
| Predict without fitting | `predict(model=..., data=X_new)` | Apply fitted state | Apply fitted state |
| Recalibrate on a new batch | `retrain(..., mode="full", engine="dag-ml")` | Fit again | Train a fresh estimator |
| Keep the original preprocessing | `retrain(..., mode="transfer", engine="dag-ml")` | Freeze captured transforms | Train a fresh estimator |

## Basic Usage

The following example uses two labelled batches `(X_train, y_train)` and
`(X_new, y_new)` with the same feature order, wavelength axis, units and
target meaning. Keep any independent test samples outside both batches.

```python
import nirs4all
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

result = nirs4all.run(
    pipeline=[StandardScaler(), KFold(n_splits=3), Ridge()],
    dataset=(X_train, y_train),
    engine="dag-ml",
    save_artifacts=True,
)
archive = result.export("model.n4a")
before = nirs4all.predict(model=archive, data=X_new)
```

### Full Retrain

Use a fresh fit when the calibration population has changed. Pass the
selected prediction with its workspace references or the trusted archive.

```python
updated = nirs4all.retrain(
    source=result.best,
    data=(X_new, y_new),
    mode="full",
    engine="dag-ml",
    name="new_season",
)
```

For a captured winner this reuses the estimator configuration. It does
not repeat the original search or cross-validation schedule. A score on
the rows used to fit the new estimator measures training error only.

### Transfer Mode

To preserve the original scaler, transfer the recorded preprocessing and
fit a new Ridge model. Captured target transformations also stay frozen.
Check that they still make sense for the new batch.

The new rows go through the `exclude` filters and the `sample_augmentation` of
the recipe before the model learns. The filters are fitted on the new rows. A
filter that judges transformed spectra, an augmentation after a transform, and
these steps inside a branch or a choice are refused, because the captured
preprocessing is one frozen piece. Run the recipe on the new data instead.

```python
adapted = nirs4all.retrain(
    source=archive,
    data=(X_new, y_new),
    mode="transfer",
    engine="dag-ml",
)
```

If the recipe declares `fit_inputs` for its model, such as a weight column, only
`mode="full"` from an exported `.n4a` file reads the column of the new data. A
transfer, and a full retrain from `result.best`, are refused. A transfer from an
archive of SDK 1.10.0 learns with weights 1, and a warning says so.

### Transfer with Different Model

Use `new_model` only with transfer when the captured predictor has a
supported preprocessing and final estimator boundary.

```python
from sklearn.ensemble import RandomForestRegressor

alternative = nirs4all.retrain(
    source=archive,
    data=(X_new, y_new),
    mode="transfer",
    new_model=RandomForestRegressor(n_estimators=50, random_state=42),
    engine="dag-ml",
)
```

## Retrain Sources

- For the captured predictor above, keep its workspace and fitted artifacts
  together when using `source=result.best`. A bare chain ID or the full
  general `RunResult` cannot replace that prediction.
- A generated-view archive supports prediction only. Supply the data provider
  explicitly in a new training run.
- Native Methods and canonical Core archives have different retraining
  contracts. See {doc}`/reference/public_interfaces` before selecting
  `engine="native"`. A loaded Core Archive V2 session is prediction-only.

## Extract and Modify

Keep the original pipeline definition alongside the fitted model. The public
API has no general equivalent of the historical `runner.extract()` or
per-step `step_modes` overrides. Edit the definition and call
`nirs4all.run()` to change preprocessing or compare models with the same
cross-validation splits. Select using validation scores and reserve the
test set for final evaluation.

## Neural Network Fine-tuning

The SDK refuses `mode="finetune"`. It cannot resume optimizer state,
continue for extra epochs or freeze selected layers through this API.
Hyperparameter search trains new candidates.

## Troubleshooting

If a source cannot be resolved, verify that the recorded workspace chain
or exported archive is available. If the feature axis has changed, check
the original acquisition and preprocessing specifications before reuse.
Matching the number of columns alone cannot establish wavelength alignment.

## See Also

- {doc}`prediction_model_reuse` - Basic prediction workflows
- {doc}`export_bundles` - Export models for deployment
- {doc}`/user_guide/troubleshooting/migration` - Upgrade from older versions
- {doc}`/reference/pipeline_syntax` - Pipeline syntax reference

```{seealso}
**Related Examples:**
- [D01: Transfer Analysis](../../../examples/developer/04_transfer_learning/D01_transfer_analysis.py) - TransferPreprocessingSelector
- [D02: Retrain Modes](../../../examples/developer/04_transfer_learning/D02_retrain_modes.py) - full and transfer runs, and the finetune capability check
```

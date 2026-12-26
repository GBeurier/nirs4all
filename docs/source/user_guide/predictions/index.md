# Predictions

Predictions are the core output of nirs4all. A run gives one row for each model, fold and partition, with its scores and its predicted values. The workspace keeps these rows and the final model.

## The Prediction Lifecycle

```
Train               Store                    Query              Export             Predict
nirs4all.run() ---> workspace             -> result.top(n) ---> result.export() -> nirs4all.predict()
                    (scores, arrays,         result.filter()    "model.n4a"        (new data)
                     final model)
```

1. **Train** -- `nirs4all.run()` executes your pipeline, fits models on each fold, and evaluates on train/val/test partitions.
2. **Store** -- Scores, predictions and the final model are saved in a workspace. See {doc}`/reference/storage`.
3. **Query** -- Use `result.top(n)`, `result.filter()`, `result.best_rmse`, etc. to find the best models.
4. **Export** -- Export the best model as a `.n4a` bundle for sharing or deployment.
5. **Predict** -- Apply the trained model to new data with `nirs4all.predict()`.

## Quick Start

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.cross_decomposition import PLSRegression

# 1. Train
result = nirs4all.run(
    pipeline=[MinMaxScaler(), PLSRegression(10)],
    dataset="sample_data/regression.yaml",
)

# 2. Check results
print(f"Best RMSE: {result.best_rmse:.4f}")
print(f"Best R2: {result.best_r2:.4f}")

# 3. Export best model
result.export("best_model.n4a")

# 4. Predict on new data
preds = nirs4all.predict(model="best_model.n4a", data=X_new)
print(preds.values)
```

## Pages

```{toctree}
:maxdepth: 1

understanding_predictions
making_predictions
analyzing_results
exporting_models
```

| Page | Content |
| --- | --- |
| {doc}`understanding_predictions` | What a row is: model, partition, fold and scores |
| {doc}`making_predictions` | Predict new data with a result, a `.n4a` file or a stored run |
| {doc}`analyzing_results` | Rank, filter and draw the results |
| {doc}`exporting_models` | Write a model to a file |
| {doc}`/reference/api/session` | Train, use and save one recipe with a session |
| {doc}`/user_guide/deployment/retrain_transfer` | Train a saved model on new data |

## See Also

- {doc}`/reference/predictions_api` -- API reference for PredictResult and RunResult
- {doc}`/reference/pipeline_syntax` -- Pipeline syntax reference

# Predictions and Deployment

A run gives you models with their errors. This page shows how they become predictions on new samples: read the errors, export a
model, predict, explain, and train again.

---

## Read the Results

`nirs4all.run()` returns the results: `result.models` has all the models, and `result.best` the one that the cross-validation chose.

```python
best = result.best
best.score("cv.rmse")        # RMSECV, the error that chose this model
best.score("test.rmse")      # RMSEP, the error of the final model on the test samples
result.models.table()        # one line for each model
```

Choose with the cross-validation. Read the test error once, for the model that you chose: it then says what to expect on new
samples. See {doc}`/user_guide/predictions/analyzing_results`.

---

## Exporting a Model

`export` writes the best trained recipe in one `.n4a` file: the preprocessing, the model and its scores.

```python
result.export("model.n4a")
```

You can send this file to a colleague or to a server, or keep it. By default it holds no data of your laboratory: no spectra, no
measured values, no names of samples. See {doc}`/user_guide/predictions/exporting_models` to put more in it.

---

## Making Predictions

```python
import nirs4all

prediction = nirs4all.predict("model.n4a", new_data)
prediction.predicted         # the values
prediction.table()           # with the names of the samples
```

`new_data` takes the same forms as the `dataset` of `nirs4all.run()`: a folder, arrays, a dictionary, or a
`SpectroDataset`. Give the raw spectra: the file applies the fitted steps.

---

## Explaining Predictions

SHAP-based feature importance is available through `nirs4all.explain()`:

```python
explanation = nirs4all.explain("model.n4a", data)
```

This returns an `ExplainResult` with per-feature importance values and
summary plots. It shows which wavelengths contribute most to the model's
predictions, which is valuable for understanding the underlying chemistry.

---

## Retraining

Models trained on one dataset can be adapted to new data using
`nirs4all.retrain()`. This is useful when instrument conditions change, a new
batch of samples arrives, or the model needs to be updated without starting
from scratch.

```python
new_result = nirs4all.retrain("model.n4a", new_data, mode="transfer")
```

Two retraining modes are available:

| Mode         | What it does                                         |
|--------------|------------------------------------------------------|
| `"full"`     | Retrain everything from scratch using the same pipeline definition, with its folds, its variants and its search. Preprocessing and model are both re-fitted on the new data. |
| `"transfer"` | Keep the saved preprocessing chain, retrain only the model on new data. Useful when the spectral characteristics remain similar. |

`mode="finetune"` is refused: `retrain()` cannot continue the training of a fitted
model. Only a hyperparameter search can be resumed, with `"resume": True` in the
`tuning` argument of `nirs4all.run()`.

See {doc}`/user_guide/deployment/retrain_transfer` for detailed retraining
patterns and mode selection guidance.

---

## The Session API

For workflows that go beyond a single `run()` call, the **Session API**
provides a stateful interface. A session holds a pipeline, a trained state,
and a workspace context, so you can train, predict, retrain, and save
without managing separate objects.

```python
import nirs4all

session = nirs4all.Session(
    pipeline=pipeline,
    name="WheatProtein",
)

# Train
result = session.run(dataset)

# Predict on new data
predictions = session.predict(new_data)

# Save the trained session
session.save("wheat_model.n4a")
```

A saved session can be loaded later:

```python
loaded = nirs4all.load_session("wheat_model.n4a")
predictions = loaded.predict(fresh_data)
```

Sessions are particularly useful for:

- **Interactive work** -- keep a trained model in memory and predict on demand.
- **Production pipelines** -- train, predict, and save in one coherent object.
- **Iterative refinement** -- retrain on new batches without rebuilding the
  pipeline.

See {doc}`/reference/api/session` for the complete Session API
reference.

---

## Workflow Summary

The typical deployment workflow looks like this:

```
1. Develop       nirs4all.run(pipeline, dataset)
                    |
                    v
2. Evaluate      result.best.score("cv.rmse"), result.models.top(5)
                    |
                    v
3. Export        result.export("model.n4a")
                    |
                    v
4. Deploy        nirs4all.predict("model.n4a", new_data)
                    |
                    v
5. Monitor       nirs4all.explain("model.n4a", new_data)
                    |
                    v
6. Update        nirs4all.retrain("model.n4a", new_batch, mode="transfer")
```

Each step in this workflow uses the same `.n4a` bundle as the link between
stages. The bundle carries enough information to reproduce preprocessing and
prediction without the original training environment.

---

## Next Steps

- {doc}`pipelines` -- understand pipeline definition and step types.
- {doc}`cross_validation` -- learn how the errors of the folds and of the final
  model differ.
- {doc}`/user_guide/predictions/exporting_models` -- bundle format and
  compatibility.
- {doc}`/reference/api/session` -- stateful workflow reference.
- {doc}`/user_guide/deployment/retrain_transfer` -- retraining patterns.

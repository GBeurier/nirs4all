# Exporting Models

A `.n4a` file holds a trained recipe: its fitted steps, its final model and the facts of its run. It predicts on
another computer, without the workspace.

## Write the best model

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

result = nirs4all.run([MinMaxScaler(), KFold(5), PLSRegression(8)], "sample_data/regression.yaml")
result.export("best_model.n4a")
```

The file holds the final model, which learned from all training rows. The models of the folds only give the scores.
With `refit=False` there is no final model, and `export` says so.

## Write another model

Each model of the recipe has a final model, made with its best variant. Give the row of the one that you want. `top_k`
also makes those of the best variants:

```python
steps = [KFold(5), {"model": PLSRegression(), "_grid_": {"n_components": [2, 4, 6, 8]}}]
result = nirs4all.run(steps, "sample_data/regression.yaml", refit={"top_k": 2})
for row in result.top(2, score_scope="refit"):
    result.export(f"{row['variant_id'].replace(':', '_')}.n4a", source=row)
```

## Write the model alone

`export` writes the whole recipe. `export_model` writes its last model alone, for a program that has its own
preprocessing:

```python
import joblib

model = joblib.load(result.export_model("model.joblib"))
```

| File | Model |
| --- | --- |
| `.joblib`, `.pkl` | Any model |
| `.keras`, `.h5` | A Keras network |
| `.pt` | A PyTorch network |
| `.n4me` | A model of n4m |
| `.json`, `.cbm` | A model of XGBoost, a model of CatBoost |

The model reads the rows that the steps before it give: `result.transform(X)[-1].values`. A warning says so when the
recipe has such steps, when it transforms the target, and when the model gives numbers in place of the names of the
classes. These files are also steps of a new recipe, as `{"model": "model.joblib"}`.

## Write the model of a stored run

```python
from nirs4all import open_workspace

with open_workspace(nirs4all.get_active_workspace()) as workspace:
    run_id = workspace.find_runs()[0]["run_id"]
    workspace.export_model(run_id, "stored.n4a")
```

The command `nirs4all workspace-export-model` does the same.

The workspace keeps the best final model of a run. Write the others with `result.export(..., source=row)` before you leave
the result.

## Look into a file

```python
content = nirs4all.inspect_n4a("best_model.n4a")
print(content.keys())
```

This opens no fitted object. Predicting with an operator of scikit-learn or PyTorch does, and can run code: use only
the files of people you trust.

## Who can read a file

| The recipe has | The file predicts in |
| --- | --- |
| Operators of `n4m` only | Python, R, Octave, JavaScript and the command line |
| Operators of a Python library | Python, with the library installed. Give your own classes with the file |

A model file from an earlier version is refused, so train again or predict with the version that wrote it.

## Give a model to scikit-learn

```python
from nirs4all.sklearn import NIRSPipeline

model = NIRSPipeline.from_bundle("best_model.n4a")
```

See {doc}`/api/sklearn_integration`.

## See Also

- {doc}`making_predictions` - Predict with a file
- {doc}`/user_guide/deployment/retrain_transfer` - Train a saved model on new data

# Exporting Models

A `.n4a` file holds a trained recipe: its fitted steps, its final model and its scores. It predicts on another computer,
without your data.

## Write the best model

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

result = nirs4all.run([MinMaxScaler(), KFold(5), PLSRegression(8)], "sample_data/regression.yaml", random_state=1)
result.export("best_model.n4a")
```

The file holds the refit, which learned from all the training rows. With `refit=False` there is no such model, and `export`
says so.

## Open it

```python
model = nirs4all.load_model("best_model.n4a")
print(model.name, model.preprocessings)
model.score("test.rmse")                  # the scores of the run are in the file
model.predict(X_new).predicted
```

`nirs4all.predict("best_model.n4a", X_new)` predicts in one line.

## What the file says about your data

By default, the file holds **no data of your laboratory**: no spectra, no measured values, no names of samples. It holds the
model, its recipe, its scores, how it was chosen, its calibration when it has one, and the versions of the programs.

Some models are made of their training spectra, such as nearest neighbours, support vector machines and Gaussian processes. Their
file holds these spectra, because they cannot predict without them. `export` warns you. Choose a PLS or a ridge for a file that you
cannot share otherwise.

## Put more in the file

`contents` decides what the file holds.

```python
result.export("for_a_colleague.n4a", contents="results")
opened = nirs4all.load_model("for_a_colleague.n4a")
opened.predictions("test").table()
opened.chart("measured_predicted", partition="test", file="test.svg")
```

| `contents` | The file holds |
| --- | --- |
| `"model"` | The model, its recipe and its scores. This is the default |
| `"results"` | Also the names of the samples, their measured values and the predictions |
| `"all"` | Every part that the run has |
| A list | The parts that you name: `["model", "scores", "folds"]` |
| A dictionary | The same, with options |

Choose the columns and the partitions with a dictionary. This file shows the test predictions, without the names of the
samples:

```python
result.export("anonymous.n4a", contents={
    "model": True,
    "scores": True,
    "measured": True,
    "predictions": ["test"],
})
```

| Part | What it is | Options |
| --- | --- | --- |
| `model` | The fitted steps and the model, with the recipe | |
| `scores`, `selection` | The scores, and what chose the model | |
| `calibration` | The calibration of its intervals | |
| `samples` | Who the samples are | A list among `name`, `group`, `repetition` and your metadata columns |
| `measured` | The measured values | |
| `predictions` | The predicted values | A list among `cv`, `validation`, `test`, `train`, `new`, `refit`, `folds` |
| `folds` | Which samples each fold learned | |
| `refits` | The other refitted models | |
| `searches` | The trials of the searches | |
| `data`, `explanations`, `robustness`, `charts`, `files` | Files of yours | The list of the files, such as `["protocol.pdf"]` |

## Write another model

Any model with a refit can be exported. `refit={"top_k": 2}` refits the two best:

```python
steps = [KFold(5), {"model": PLSRegression(), "_grid_": {"n_components": [2, 4, 6, 8]}}]
result = nirs4all.run(steps, "sample_data/regression.yaml", refit={"top_k": 2}, random_state=1)
for model in result.models.filter(refitted=True):
    model.export(f"pls_{model.params['n_components']}.n4a")
```

## Write the model alone

`export` writes the whole recipe. `export_model` writes its last model alone, for a program that has its own
preprocessing:

```python
import joblib

model = joblib.load(result.best.export_model("model.joblib"))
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

`result.best.fitted_step("PLSRegression")` gives the fitted object of one step without a file.

## Write the model of a stored run

```python
with nirs4all.open_workspace(nirs4all.get_active_workspace()) as workspace:
    last = workspace.results().runs.sort_values("started")["run"].iloc[-1]
    workspace.results(run=last).best.export("stored.n4a")
```

The command `nirs4all workspace-export-model` does the same. {doc}`saving_results` explains workspaces.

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

A model file from an earlier version is refused: train again, or predict with the version that wrote it.

## Give a model to scikit-learn

```python
from nirs4all.sklearn import NIRSPipeline

model = NIRSPipeline.from_bundle("best_model.n4a")
```

See {doc}`/api/sklearn_integration`.

## See Also

- {doc}`making_predictions` - Predict with a file
- {doc}`saving_results` - Keep all the results, and not one model
- {doc}`/user_guide/deployment/retrain_transfer` - Train a saved model on new data

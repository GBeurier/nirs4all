# Making Predictions

`nirs4all.predict(model, data)` applies a trained model to new rows. It applies the fitted steps of the recipe too:
give the raw spectra.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

result = nirs4all.run([MinMaxScaler(), KFold(5), PLSRegression(8)], "sample_data/regression.yaml", random_state=1)
prediction = nirs4all.predict(result, X_new)
print(prediction.predicted)
```

`result.predict(X_new)` and `result.best.predict(X_new)` do the same.

## The model

| `model` | Which model predicts |
| --- | --- |
| The result of `nirs4all.run` | The refit of the best model |
| A model, such as `result.models[1]` | The refit of this model |
| `"model.n4a"` | The model of the file, see {doc}`exporting_models` |
| What `nirs4all.retrain` returned | The new model |
| `"ridge.joblib"`, `"network.onnx"` or a fitted estimator | This model alone, without a recipe. {ref}`trained-files` lists the formats |

Only a model with a refit predicts new rows: `model.refitted` says so. `refit={"top_k": 3}` in `nirs4all.run` refits the three
best.

```python
result.export("model.n4a")
prediction = nirs4all.predict("model.n4a", X_new)
```

### Predict with the models of the folds

Keep them in the run, then name the `predictor`:

```python
kept = nirs4all.run([MinMaxScaler(), KFold(5), PLSRegression(8)], "sample_data/regression.yaml", random_state=1, keep_models="all")
kept.best.predict(X_new, predictor="average").predicted      # the mean of the five folds
kept.best.predict(X_new, predictor="fold0").predicted        # the first fold alone
```

The spread between the folds shows how much the model depends on its training samples. It is no prediction interval: see
{doc}`/user_guide/models/calibration_and_robustness`.

## The data

| `data` | Example |
| --- | --- |
| An array with one row for each sample | `X_new` |
| A dictionary | `{"X": X_new, "sample_ids": names, "metadata": {"site": sites}}` |
| A folder, or a configuration file | `"new_data/"` |
| A `SpectroDataset` or a `DatasetConfigs` | `DatasetConfigs("new_data/")` |

**Files with a header line** are read by the names of the bands. Their order does not matter, and a band that the training
data did not have is left out with a warning. A file that lacks a band is refused, and the message names this band.

**A default DataFrame** shows its column numbers. If you trained on `df[[1, 0]]`, you can pass
`df` directly: its columns are put in the order of the training. A file without a header keeps its positions.

**An array** has no names, so its columns are read by position, with a warning when the training data had names. Give
them in the order of the training. An array of another width is refused:

```python
try:
    nirs4all.predict("model.n4a", X_wrong_shape)
except ValueError as error:
    print(error)
```

A recipe that reads a metadata column, for example with one branch for each site, needs this column in the new data.

## The answer

```python
names = [f"new-{i}" for i in range(len(X_new))]
prediction = nirs4all.predict("model.n4a", X_new, sample_ids=names)

prediction.predicted          # the predicted values
prediction.sample_ids         # the names that you gave
prediction.table()            # a DataFrame of pandas
prediction.save("new.csv")    # or .parquet, .md, .tex, .html, .json
prediction.unpredicted        # the rows without a prediction, and why
```

A classifier gives its probabilities too:

```python
prediction = nirs4all.predict("classifier.n4a", X_new)
prediction.predicted        # the classes
prediction.probabilities    # one row for each sample, one column for each class
prediction.classes          # the class of each column
```

`probabilities` is `None` for a classifier without `predict_proba`.

## Several scans of each new sample

Give the same name to the scans of a sample, then average them:

```python
names = [f"leaf {i // 2}" for i in range(len(X_new))]        # two scans for each leaf
scans = nirs4all.predict("model.n4a", X_new, sample_ids=names)
scans.average_scans(by="sample_ids").table()                          # one line for each leaf
```

## When the reference values arrive

The laboratory often measures the samples later. Add its values to the predictions, by position or by the names of the samples:

```python
checked = nirs4all.predict("model.n4a", X_new).with_measured(y_new)
checked.score("rmse")
checked.scores()
checked.chart("measured_predicted", file="new_samples.svg")
```

`with_measured({"leaf 1": 12.4, "leaf 2": 11.9})` takes a dictionary by name, and a sample that it does not name stays without a
measured value.

For an interval around each prediction, see {doc}`/user_guide/models/calibration_and_robustness`.

## See Also

- {doc}`understanding_predictions` - The words of a result
- {doc}`/reference/api/session` - Train, predict and save with one object
- {doc}`/user_guide/deployment/retrain_transfer` - Train a saved model on new data

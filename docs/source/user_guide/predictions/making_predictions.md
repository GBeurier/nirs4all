# Making Predictions

`nirs4all.predict(model, data)` applies a trained model to new rows. It applies the fitted steps of the recipe too:
give the raw spectra.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

result = nirs4all.run([MinMaxScaler(), KFold(5), PLSRegression(8)], "sample_data/regression.yaml")
prediction = nirs4all.predict(result, X_new)
print(prediction.values)
```

## The model

| `model` | Which model predicts |
| --- | --- |
| The result of `nirs4all.run` | The final model of the best variant |
| A row such as `result.best` | The final model of this row: the best variant of each model has one. The result must still be open |
| `"model.n4a"` | The model of the file, see {doc}`exporting_models` |
| What `nirs4all.retrain` returned | The new model |
| `"ridge.joblib"`, `"network.onnx"` or a fitted estimator | This model alone, without a recipe. {ref}`trained-files` lists the formats |

The final model learned from all training rows. `predict` never averages the models of the folds.

```python
result.export("model.n4a")
prediction = nirs4all.predict("model.n4a", X_new)
```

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
`df` directly. IO puts its columns in training order. A headerless file keeps its positions.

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
prediction = nirs4all.predict("model.n4a", {"X": X_new, "sample_ids": names})

prediction.values           # the predicted values
prediction.sample_ids       # the names that you gave
prediction.model_name       # "PLSRegression"
prediction.to_dataframe()   # a table for pandas
```

A classifier gives its probabilities too:

```python
prediction = nirs4all.predict("classifier.n4a", X_new)
prediction.values        # the classes
prediction.y_proba       # one row for each sample, one column for each class
prediction.class_names   # the class of each column
```

`y_proba` is `None` for a classifier without `predict_proba`.

For an interval around each prediction, see {doc}`/user_guide/models/calibration_and_robustness`.

## See Also

- {doc}`understanding_predictions` - The rows of a result
- {doc}`/reference/api/session` - Train, predict and save with one object
- {doc}`/user_guide/deployment/retrain_transfer` - Train a saved model on new data

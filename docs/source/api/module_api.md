# Functions of nirs4all

```python
import nirs4all

result = nirs4all.run(pipeline, dataset)                # train
prediction = nirs4all.predict(result, X_new)            # predict
explanation = nirs4all.explain(result, X_new, random_state=7, verbose=0)    # explain
newer = nirs4all.retrain(result, (X_train, y_train))    # train the same recipe on new data
```

`nirs4all` is the Python binding of nirs4all Core. Core runs the recipes, and the operators of Python libraries run
here. A recipe, a dataset or an option that Core does not run raises `nirs4all.UnsupportedRecipe`, and the message says
what to change.

## Recipes

| `pipeline` | Example |
| --- | --- |
| A list of steps | `[MinMaxScaler(), KFold(5), PLSRegression(10)]` |
| A dictionary with this list | `{"pipeline": [...]}` |
| A JSON or YAML file | `"recipe.yaml"` |
| A list of recipes | `[recipe_1, recipe_2]`: each recipe runs on each dataset |

{doc}`/reference/pipeline_syntax` describes the steps.

## Datasets

| `dataset` | Example |
| --- | --- |
| A folder, or a configuration file | `"path/to/data"`, `"sample_data/regression.yaml"` |
| Arrays | `(X, y)`: training rows only |
| Arrays with a test set | `{"train_x": X, "train_y": y, "test_x": X_test, "test_y": y_test}` |
| Arrays with metadata | `{"X": X, "y": y, "metadata": {"site": sites}}` |
| A `SpectroDataset` or a `DatasetConfigs` | `DatasetConfigs("data/", repetition="sample_id")` |
| A `Dataset` of `nirs4all_io` | `nirs4all_io.dataset(record)` keeps the declared folds and origins |
| A `MultimodalDataset` of `nirs4all_io` | Several sources joined by sample |
| A list of them | `["wheat/", "corn/"]` |

{doc}`/user_guide/data/loading_data` describes the files.

## Several recipes and datasets

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

pls = [KFold(3), PLSRegression(5)]
forest = [KFold(3), RandomForestRegressor(20, random_state=0)]
result = nirs4all.run([pls, forest], [dataset, dataset], verbose=0)

result.runs                                             # one line for each of the 2 recipes x 2 datasets
result.models.table(columns=["dataset", "name", "cv.rmse"])
result.models.top(1, each="dataset")                    # the best model of each dataset
```

## Train and use

```{eval-rst}
.. autofunction:: nirs4all.api.run.run
   :no-index:

.. autofunction:: nirs4all.api.predict.predict
   :no-index:

.. autofunction:: nirs4all.api.explain.explain
   :no-index:

.. autofunction:: nirs4all.api.retrain.retrain
   :no-index:
```

`nirs4all.session` and `nirs4all.load_session` are on the page {doc}`/reference/api/session`, and the results on the
page {doc}`/reference/predictions_api`.

## Intervals and robustness

`calibrate`, `calibrate_predictions`, `predict_calibrated`, `conformal_metrics`, `robustness` and `robustness_rows`: see
{doc}`/user_guide/models/calibration_and_robustness`. The functions `save_workspace_calibrated_result`,
`load_workspace_calibrated_result`, `save_workspace_robustness_report` and `load_workspace_robustness_report` keep the
records in a workspace.

## Other functions

| Function | Use |
| --- | --- |
| `compare_preprocessings(raw, preprocessed, *, components=10, neighbors=10, metric="centroid_improvement")` | Compare datasets and rank preprocessings. See {doc}`/user_guide/visualization/prediction_charts` |
| `get_keyword_registry()` | The words of the recipe language, each with a short text |
| `inspect_n4a(path)` | The contents of a `.n4a` file, without loading a model |
| `export_onnx_linear(estimator, ...)` | Write a linear model of scikit-learn for other programs |
| `export_onnx_neural(estimator, ...)` | Share a fitted dense network with other hosts |
| `framework("pytorch")` | Mark a function that builds a network: see {doc}`/user_guide/models/deep_learning` |
| `is_gpu_available()`, `is_tensorflow_available()` | What this computer has |
| `generate(choices)` | Combine lists of parameter values |
| `open_results(path)` | Open the folder or the `.zip` file that `result.save(path)` wrote |
| `load_model(path)` | Open the model of a `.n4a` file |
| `export(model, path, contents="model")` | The same as `model.export(path, contents)` |
| `predictions(predicted, sample_ids=None, *, measured=None, ...)` | Scores and charts for the values of another program |
| `open_workspace(path)`, `create_workspace(path)`, `import_workspace(archive, path)` | The folder that keeps the runs: see {doc}`/reference/storage` |

## Read an archive member

`inspect_n4a` lists the members of a model. Use `command` to verify and extract one member
into a new directory. The report gives the file name on disk. Omit `member` for all members.

```python
from pathlib import Path
import nirs4all

folder = Path("parts")
report = nirs4all.command("n4a-read", {"archive": "model.n4a", "member": "recipe.json", "directory": folder})
recipe = (folder / report["members"][0]["file"]).read_bytes()
```

## See Also

- {doc}`sklearn_integration` - Use a trained model as a scikit-learn estimator
- {doc}`/reference/cli` - The same operations on the command line

## Share a neural pipeline

The `onnx-neural-regression@1` profile is available starting with SDK 1.11.1
and Core 0.11.3.

Use `nirs4all[onnx,torch]` on the producer and `nirs4all[onnx]` on a Python reader.
Pass the result of `nirs4all.run` for one refitted PyTorch regressor with
an optional `StandardScaler` (both centering and scaling enabled). The
exporter reads fitted Python objects, so use a trusted run. You can also
pass a trained float32 module in evaluation mode. Include any fitted input
centering and division by a positive scale. The graph must return a float32
matrix, even for one target.

For a run with a fitted `StandardScaler`, keep the raw measurements in
float64. The graph centers and scales them in float64 before converting
the result to float32 for the network. A direct module or a run without
the scaler takes float32 input.

This example uses synthetic measurements. The last four rows are held
out to compare predictions before and after export.

```python
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch import nn

import nirs4all

bands = ["950", "1000", "1050", "1100", "1150"]
spectra = np.random.default_rng(42).normal(size=(40, len(bands)))
targets = np.column_stack((spectra[:, 0] ** 2, spectra[:, 2] - spectra[:, 4]))
X_new = spectra[36:]
ids = [f"sample-{i}" for i in range(len(X_new))]
torch.manual_seed(42)
network = nn.Sequential(nn.Linear(len(bands), 12), nn.ReLU(), nn.Linear(12, 2))
recipe = [
    KFold(2),
    StandardScaler(),
    {"model": network, "train_params": {"epochs": 3, "device": "cpu"}},
]
result = nirs4all.run(
    recipe, (spectra[:36], targets[:36]), random_state=42, save_artifacts=False,
)
archive = nirs4all.export_onnx_neural(
    result, feature_names=bands, target_names=["response_1", "response_2"],
    input_representation="raw", output_representation="original",
)
Path("dense.n4a").write_bytes(archive)
prediction = nirs4all.predict("dense.n4a", {
    "profile": "onnx-neural-regression@1", "X": X_new,
    "feature_names": bands, "input_representation": "raw", "sample_ids": ids,
})
assert list(prediction.sample_ids) == ids
expected = result.predict(X_new).predicted
np.testing.assert_allclose(prediction.predicted, expected, rtol=0, atol=2e-6)
```

The same exporter accepts the complete graph as ONNX bytes. The supported
opset 18 graph has one or more dense ReLU hidden layers and a linear output.
Keep columns in their physical order. Verify held-out predictions in the
reported output units before sharing. The archive carries no Python objects or
training recipe. Retraining, target inversion and extra preprocessing outside
the graph require the original pipeline.

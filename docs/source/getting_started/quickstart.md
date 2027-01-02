# Quickstart

Train a calibration model on spectra, read its errors, save it and predict new spectra. Install nirs4all first: see
{doc}`installation`.

The data are the files that `sample_data/regression.yaml` describes, in the
[examples folder](https://github.com/GBeurier/nirs4all/tree/main/examples): 191 spectra with a measured value, of which
60 are test rows. Run the script in this folder, or give the path of your own data.

## The script

```python
import nirs4all
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

pipeline = [
    roles.SNV(),                                                  # Correct the scatter of each spectrum
    roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1),  # First derivative
    KFold(n_splits=5, shuffle=True, random_state=1),              # Five folds to measure the error
    PLSRegression(n_components=10),                               # The model
]

result = nirs4all.run(pipeline, "sample_data/regression.yaml", random_state=1)

best = result.best
print(f"Cross-validation: RMSE {best.score('cv.rmse'):.2f}")
print(f"Test rows: RMSE {best.score('test.rmse'):.2f}, R2 {best.score('test.r2'):.2f}")

result.export("model.n4a")
```

It prints:

```text
Cross-validation: RMSE 13.77
Test rows: RMSE 11.64, R2 0.65
```

The example `examples/user/01_getting_started/U01_hello_world.py` runs the same recipe.

## What the run does

1. It cuts the training rows into five parts. Five times, it learns the steps and the model on four parts and predicts
   the fifth. `cv.rmse` is the error of these predictions.
2. It trains the final model on all the training rows.
3. The final model predicts the test rows. `test.rmse` and `test.r2` are measured on them. Without test rows, they are
   `nan`: read `cv.rmse`.

`random_state` makes the result the same at each run. A splitter that draws rows needs one too, as `KFold` above.

## Compare several recipes

Write the choices in the recipe. The run tries each one on the same folds:

```python
pipeline = [
    {"_or_": [roles.SNV(), roles.MSC(), None]},                  # Three corrections. None means no correction
    roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1),
    KFold(n_splits=5, shuffle=True, random_state=1),
    {"_range_": [5, 15, 5], "param": "n_components", "model": PLSRegression},  # 5, 10 and 15 components
]
result = nirs4all.run(pipeline, "sample_data/regression.yaml", random_state=1)

result.models.top(3).table()          # the three best recipes, by the error of the cross-validation
```

Each recipe gives one model. Ask it what you need:

| Call | Answer |
| --- | --- |
| `model.name`, `model.preprocessings`, `model.params` | The model, the steps before it, and its parameters |
| `model.score("cv.rmse")`, `model.score("test.r2")` | One score |
| `model.scores()` | All the scores |
| `model.predictions("cv").table()` | The measured and the predicted value of each sample |
| `model.chart("measured_predicted", file="chart.svg")` | A chart |

`result.best` is the model that the cross-validation chose. Do not choose by the test score: it would no longer say how the model does on
new samples. {doc}`/user_guide/predictions/analyzing_results` goes further.

## Predict new spectra

<!-- docs-test: skip, reads a file of the examples folder -->
```python
import numpy as np

X_new = np.loadtxt("sample_data/regression/Xval.csv.gz", delimiter=";")  # one row for each sample
prediction = nirs4all.predict("model.n4a", X_new)
print(prediction.table().head())
```

Give the raw spectra: the file holds the fitted steps too. An array has no names of bands, so a warning asks you to check
that its columns are those of the training. A file with a header line is read by the names of its bands.

## Use your own files

`run` takes a folder with the files `Xcal.csv`, `Ycal.csv`, `Xval.csv` and `Yval.csv`, a YAML file that describes your
files, or two arrays `(X, y)`. By default, a file has `;` between the columns, a decimal point and a header line. See
{doc}`/user_guide/data/loading_data`.

## Next steps

- {doc}`tutorial`: preprocessing, comparisons, stacks and saved models, step by step
- {doc}`/concepts/index`: how pipelines, folds and results work
- {doc}`/reference/pipeline_keywords`: all the words of a recipe
- {doc}`/examples/index`: the examples by topic

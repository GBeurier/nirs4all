# Tutorial: From Hello World to Stacking

This tutorial builds progressively from a minimal pipeline to advanced model stacking.
Each section introduces one new concept on top of the previous one. All examples use
`sample_data/regression.yaml`, from the `examples` folder of the repository: 130 training
spectra and 59 test spectra. Run them from that folder, or give the path of your own data.

Estimated time: 20 minutes.

---

## 1. Hello World

The simplest possible nirs4all pipeline needs three things: data, a model, and
`nirs4all.run()`.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression

dataset = "sample_data/regression.yaml"
result = nirs4all.run(
    pipeline=[PLSRegression(n_components=5)],
    dataset=dataset,
    verbose=1,
)
print(f"RMSE: {result.best.score('test.rmse'):.4f}")
```

`sample_data/regression.yaml` names the folder of the spectra and targets and says how to
read the files. The pipeline is a plain Python list containing a single model --
nirs4all auto-detects the step type. After training, `result.best` is the best model, and
`test.rmse` its error on the test spectra.

---

## 2. Add Preprocessing

Raw spectra benefit from preprocessing before the model sees them. Add standard
scaling and Standard Normal Variate (SNV) scatter correction.

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.cross_decomposition import PLSRegression
from n4m import roles

dataset = "sample_data/regression.yaml"

result = nirs4all.run(pipeline=[
    roles.SNV(),
    MinMaxScaler(),
    PLSRegression(n_components=10),
], dataset=dataset, verbose=1)
print(f"RMSE: {result.best.score('test.rmse'):.4f}")
```

Steps execute in order: `roles.SNV` removes scatter effects, `MinMaxScaler` scales
features to [0, 1], and then `PLSRegression` trains on the cleaned spectra. You can
chain as many preprocessing steps as needed.

---

## 3. Add Cross-Validation

With this dataset, Core makes two folds by default. Add a splitter to
choose how many times to train and which samples to hold out.

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from n4m import roles

dataset = "sample_data/regression.yaml"

result = nirs4all.run(pipeline=[
    roles.SNV(),
    MinMaxScaler(),
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
    {"model": PLSRegression(n_components=10)},
], dataset=dataset, verbose=1)
print(f"Cross-validation: RMSE {result.best.score('cv.rmse'):.4f}")
print(f"Test samples:     RMSE {result.best.score('test.rmse'):.4f}, R2 {result.best.score('test.r2'):.4f}")
```

`ShuffleSplit` creates 5 random train/validation splits. Each fold trains a
separate model and predicts on held-out samples. `cv.rmse` puts the predictions of
all the folds together, which is more trustworthy than a single split. Use it to
choose, and read `test.rmse` once, at the end.

:::{note}
Once a splitter is present, wrapping the model with `{"model": ...}` makes the
pipeline structure explicit. Auto-detection also works, but the dict form is
recommended for clarity.
:::

---

## 4. Compare Preprocessings with `_or_`

Instead of writing three separate pipelines to compare SNV, MSC, and Detrend,
use the `_or_` generator keyword. It expands into one pipeline variant per
alternative.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from n4m.roles import MSC, Detrend
from n4m import roles

dataset = "sample_data/regression.yaml"

pipeline = [
    {"_or_": [roles.SNV, MSC, Detrend]},
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
    {"model": PLSRegression(n_components=10)},
]

result = nirs4all.run(pipeline=pipeline, dataset=dataset, verbose=1)

for model in result.models.top(3):
    print(f"{model.preprocessings}: RMSECV={model.score('cv.rmse'):.4f}")

best = result.best
print(f"The best on the test spectra: RMSE={best.score('test.rmse'):.4f}, R2={best.score('test.r2'):.4f}")
```

`_or_` takes a list of classes or configured instances, creating 3 pipeline
variants that are all evaluated. `result.models` has one model for each variant, and
`top` ranks them by the cross-validation. Only the best one is trained again on all
the training spectra and predicts the test spectra. `result.models.table()` shows
them all.

---

## 5. Tune Hyperparameters with `_range_`

The `_range_` generator creates a linear sweep of numeric values. Use it to
search over PLS component counts without writing a loop.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from n4m import roles

dataset = "sample_data/regression.yaml"

result = nirs4all.run(pipeline=[
    roles.SNV(),
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
    {"n_components": {"_range_": [2, 20, 3]}, "model": PLSRegression},
], dataset=dataset, verbose=1)

result.models.sort().table(columns=["name", "params.n_components", "cv.rmse", "cv.r2"])
print(f"Best: {result.best.params['n_components']} components")
```

`{"_range_": [2, 20, 3]}` generates the values `[2, 5, 8, 11, 14, 17, 20]`
(inclusive end, step of 3). Each value is used as `n_components` for a separate
`PLSRegression` variant. Note that the model is passed as a class (`PLSRegression`)
rather than an instance, because nirs4all constructs each variant with the
swept parameter.

You can combine `_or_` on preprocessing with `_range_` on model parameters to
search a larger space. nirs4all evaluates the full Cartesian product of all
generator expansions.

---

## 6. Branch and Stack

The most powerful pattern in nirs4all is model stacking: run multiple
sub-pipelines in parallel, merge their out-of-fold predictions, and train a
meta-model on top.

```python
from n4m import roles
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit

dataset = "sample_data/regression.yaml"

pipeline = [
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
    {"branch": [
        [roles.SNV(), PLSRegression(n_components=10)],
        [roles.MSC(), RandomForestRegressor(n_estimators=50, random_state=42)],
    ]},
    {"merge": "predictions"},
    {"model": Ridge()},
]

result = nirs4all.run(pipeline=pipeline, dataset=dataset, verbose=1)
print(f"Stacked RMSE: {result.best.score('test.rmse'):.4f}")
for base in result.best.inputs:
    print(f"{base.name}: RMSECV={base.score('cv.rmse'):.4f}")
```

Here is what happens step by step:

1. **Branch** -- the data is duplicated and sent to two independent sub-pipelines.
   The first applies SNV then PLS; the second applies MSC then Random Forest.
2. **Merge** -- `"predictions"` collects out-of-fold predictions from each branch
   and stacks them as new features. During cross-validation, only held-out
   predictions are used, avoiding data leakage.
3. **Meta-model** -- `Ridge()` learns how to combine the two sets of predictions
   into a final output.

This is classic model stacking and often outperforms any single model.

---

## 7. Export and Predict

Once you have a trained pipeline you are happy with, export it to a `.n4a` bundle
and use it later on new data.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler
from n4m import roles

# Train
dataset = "sample_data/regression.yaml"
result = nirs4all.run(pipeline=[
    roles.SNV(),
    MinMaxScaler(),
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
    {"model": PLSRegression(n_components=10)},
], dataset=dataset, verbose=1)

# Export the best model
result.export("my_model.n4a")

# Later: load and predict. Give the path of your new spectra here.
prediction = nirs4all.predict(model="my_model.n4a", data="sample_data/regression.yaml")
print(f"Predicted {len(prediction)} samples")
prediction.table().head()
```

The `.n4a` bundle contains the full preprocessing chain and the trained model.
`nirs4all.predict()` replays every step in the correct order, so new data
receives the exact same transformations that were applied during training. It
holds no spectra and no measured values: you can give it to a colleague.

---

## 8. Next Steps

You now know the core workflow: load data, build a pipeline, run it,
inspect results, and export. Here are some directions to explore next.

- {doc}`/concepts/index` -- understand SpectroDataset, pipeline execution flow, and how
  results are structured
- {doc}`/user_guide/preprocessing/overview` -- all available NIRS transforms
  (SNV, MSC, derivatives, smoothing, wavelength selection)
- {doc}`/user_guide/pipelines/generators` -- the full generator system (`_or_`,
  `_range_`, `_grid_`, `_cartesian_`, `_sample_`, and more)
- {doc}`/examples/index` -- runnable examples organized by topic
- {doc}`/reference/pipeline_syntax` -- every pipeline keyword in one place

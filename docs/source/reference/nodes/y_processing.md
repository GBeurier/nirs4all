# `y_processing`: learn on one scale, report on another

Use target scaling when the reference numbers have an inconvenient numerical range, especially for optimization or multiple target columns. It changes `y`, the values to predict; feature preprocessing changes `X`.

A MinMaxScaler fitted to training targets `[10, 20, 30]` maps them to `[0, 0.5, 1]`. A prediction of `0.6` inverse-transforms to **22 in the original units**. This is why an RMSE in concentration units must be computed after restoring that scale.

```{figure} /assets/guide/y_processing.svg
:alt: Targets 10, 20 and 30 become 0, 0.5 and 1; a scaled prediction of 0.6 is restored to 22.

Educational reversible scaling. There is still one target column; only its numerical representation changes.
```

## Worked recipe

Download `dataset.json` from {doc}`/guide/start`. Save the JSON or YAML as a recipe for the nirs4all Python library, or define `pipeline` using the Python tab. The execution box below loads those same observations and runs the recipe.

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    {
      "y_processing": {
        "class": "sklearn.preprocessing.MinMaxScaler"
      }
    },
    {
      "split": {
        "class": "sklearn.model_selection.KFold",
        "params": {
          "n_splits": 3
        }
      }
    },
    {
      "model": {
        "class": "sklearn.cross_decomposition.PLSRegression",
        "params": {
          "n_components": 2
        }
      }
    }
  ]
}
```
:::

:::{tab-item} YAML
:sync: yaml

```yaml
pipeline:
- y_processing:
    class: sklearn.preprocessing.MinMaxScaler
- split:
    class: sklearn.model_selection.KFold
    params:
      n_splits: 3
- model:
    class: sklearn.cross_decomposition.PLSRegression
    params:
      n_components: 2
```
:::

:::{tab-item} Python
:sync: python

```python
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import KFold
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    {"y_processing": MinMaxScaler()}, KFold(n_splits=3),
    {"model": PLSRegression(n_components=2)},
]
```
:::

::::

The JSON and YAML recipes refer to Python classes. The Python tab creates the same operators directly. A recipe of `n4m` steps runs in every language: see {doc}`/guide/start`.

## Choices and controls

| Choice | Numerical change | Prediction interpretation |
|---|---|---|
| `MinMaxScaler` | Training range maps to an interval, default 0–1 | Restore the original unit by inversion |
| `StandardScaler` | Each target column is centered/scaled | Restore the original unit by inversion |
| Reversible custom transform | Application-specific change | Needs a correct `inverse_transform()` |
| `IntegerKBinsDiscretizer` | Concentrations become integer bin labels | A class label; original continuous values are lost |
| `RangeDiscretizer` | Values become declared interval labels | A range/category, not an exact concentration |
| List under `y_processing` | Several operations in sequence | Invert reversible operations in reverse order |
| `None`, also as a choice: `{"y_processing": {"_or_": [None, StandardScaler()]}}` | The targets stay as they are | Nothing to invert |

**Expected result:** `X` stays unchanged. Scaling preserves the number of target columns and returned regression predictions regain their units when inversion is supported. Discretization changes the task to classification.

**Try it:** fit the scaler to `[10, 20, 30]`; inverse-transform 0.6 and 1.2. The answers are 22 and 34: the future prediction is not clipped to the fitted range.

**Common mistake:** fitting the scaler on independent test targets. Its statistics belong to permitted training rows. Prediction does not need the true target merely to replay the fitted inverse.

## The target path differs from the feature path


Target scaling changes the numerical learning problem. For example, scaling concentration to a compact interval can improve optimization, but a prediction must be returned to concentration units before reporting an RMSE in those units. A chain of reversible transforms is inverted in reverse order. Prediction inputs do not need true targets merely to replay a regression scaler.

A discretizer changes the task: concentration intervals become class labels. This is not ordinary reversible regression scaling. A target recipe containing a discretizer therefore defines a classification problem, rather than an exact inversion back to every original continuous value.

A classifier with `predict_proba` gives one probability for each bin. `RangeDiscretizer` cuts at the points that you write. `KBinsDiscretizer` (`uniform` or `quantile`) learns its points once, from the targets of all the training rows of the run and never from the test rows, before the folds. So a bin has the same meaning in every fold, and a notice of the run gives the points. The classes of the validation rows then depend a little on the targets of all the training rows: write the points yourself with `RangeDiscretizer` when you know them. The quantiles of `n4m` are linear percentiles; a `KBinsDiscretizer` object of scikit-learn keeps its own rule.

The transform learns from the training targets of each fold, and the predictions return to the original scale. Do not compute target scaling limits on the test targets outside the pipeline: the evaluation is then not independent.

**Check:** fit the transform only on permitted targets, preserve target column order, verify `inverse_transform`, and report metrics in an explicit scale. For log transforms, handle the mathematical domain and the distinction between inverse-transforming a point prediction and estimating a mean on the original scale.

**Worked source:** [stacking with target scaling](https://github.com/GBeurier/nirs4all/blob/main/examples/pipeline_samples/05_stacking_merge.yaml). {doc}`/reference/transforms` lists the target discretizers.

## Run the recipe

Take `dataset.json` and `spectra.csv` of {doc}`/guide/start`. After the Python tab of the worked recipe, run:

```python
import nirs4all

result = nirs4all.run(pipeline, "dataset.json", random_state=17)
print(result.best.score("cv.rmse"))
```

**Expected result:** the RMSE of the cross-validation.

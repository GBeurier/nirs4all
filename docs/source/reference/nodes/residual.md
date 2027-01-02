# `residual`: learn an additive correction

Use residual learning when a strong first model explains the main relation, but a second model might explain a systematic remaining error. The second learner predicts **target minus base prediction**, rather than the original target.

If the base predicts 10, the correction learner predicts +2, the gate is 1 and `lam=0.5`, the combined prediction is **10 + 0.5 × 1 × 2 = 11**. With `lam=0`, the result is exactly the base prediction. Correction is useful only if it improves independent validation.

```{figure} /assets/guide/residual.svg
:alt: A base prediction of ten plus a correction of two weighted by lambda 0.5 and gate one gives eleven.

Educational additive correction. Both learners must use the same sample identities and target scale.
```

## Worked recipe

Download `dataset.json` from {doc}`/guide/start`. Save the JSON or YAML as a recipe for the nirs4all Python library, or define `pipeline` using the Python tab. The execution box below loads the same observations and runs the recipe.

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    {
      "split": {
        "class": "sklearn.model_selection.KFold",
        "params": {
          "n_splits": 3,
          "shuffle": true,
          "random_state": 42
        }
      }
    },
    {
      "residual": {
        "base": {
          "class": "sklearn.cross_decomposition.PLSRegression",
          "params": {
            "n_components": 2
          }
        },
        "learner": {
          "class": "sklearn.ensemble.RandomForestRegressor",
          "params": {
            "n_estimators": 100,
            "random_state": 42
          }
        },
        "lam": 0.5,
        "gate": false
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
- split:
    class: sklearn.model_selection.KFold
    params:
      n_splits: 3
      shuffle: true
      random_state: 42
- residual:
    base:
      class: sklearn.cross_decomposition.PLSRegression
      params:
        n_components: 2
    learner:
      class: sklearn.ensemble.RandomForestRegressor
      params:
        n_estimators: 100
        random_state: 42
    lam: 0.5
    gate: false
```
:::

:::{tab-item} Python
:sync: python

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from nirs4all.operators.models import ResidualModel

pipeline = [
    KFold(n_splits=3, shuffle=True, random_state=42),
    {"residual": ResidualModel(
        base=PLSRegression(n_components=2),
        learner=RandomForestRegressor(n_estimators=100, random_state=42),
        lam=0.5, gate=False,
    )},
]
```
:::

::::

The JSON, YAML and Python examples here require the nirs4all Python library. See {doc}`/guide/languages` for the recipe format used in R, Octave and the browser. The pipeline node uses the Python library to track sample identity and fitting scope and to export results.

## Choices and controls

| Constructor field | Meaning | Default |
|---|---|---|
| `base` | First-stage learner | Required |
| `learner` | Learner for residual targets | Required |
| `lam` | Correction multiplier | `1.0` |
| `gate` | `"auto"`, a fixed scalar, or `False` for unit gate | `"auto"` |
| `rli_threshold` | Threshold for automatic abstention | `0.0` |
| `train_params` | Fit options forwarded to the residual learner | `None` |

The public constructor names are **`base` and `learner`**. `base_model` and `residual_model` are not accepted aliases.

**Expected result:** one combined prediction per sample/target. The residual targets use the base's out-of-fold predictions, meaning each base prediction was produced without fitting on that sample. This protects against artificially tiny residuals from an overfit base.

**Try it:** compare `lam=0` and `lam=0.5` using identical folds. Which target regions benefit from correction? Does the learner merely chase noise?

**Common mistake:** reading `gate=False` as disabling the residual learner. It selects a unit gate; `lam=0` gives the base-only check.

## Learn the part the base learner misses


The combined prediction is `base(X) + lam * gate * learner(X)`. The base provides a first explanation of the target; the learner predicts what remains. Using the base's training predictions for residuals would make the residuals artificially small for an overfitted base, so the workflow uses out-of-fold predictions.

| Constructor parameter | Meaning | Default |
|---|---|---|
| `base` | First-stage model | Required |
| `learner` | Model trained on residual targets | Required |
| `lam` | Scalar multiplier of the correction | `1.0` |
| `gate` | Automatic fitted gate, fixed scalar, or `False` for unit gate | `"auto"` |
| `rli_threshold` | Threshold for automatic gate abstention | `0.0` |
| `train_params` | Fit arguments forwarded to the learner | `None` |

The automatic gate comes from the out-of-fold residuals and predictions: a least-squares weight between 0 and 1, and zero when the learner predicts the residuals too badly. `gate=False` means a gate of one, and does not turn the learner off. Use `lam=0` to check the base alone.

Give the folds explicitly. The base and the learner read the same samples and the same scale of the target. The names of the arguments are `base` and `learner`.

## Run the recipe

Take `dataset.json` and `spectra.csv` of {doc}`/guide/start`. After the Python tab of the worked recipe, run:

```python
import nirs4all

result = nirs4all.run(pipeline, "dataset.json", random_state=17)
print(result.best.score("cv.rmse"))
```

**Expected result:** the RMSE of the cross-validation.

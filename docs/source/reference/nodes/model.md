# `model`: turn features into predictions

A model learns from examples with known targets, then predicts the target of an unseen sample. Use regression for a measurement such as protein concentration; use classification for a category such as healthy/diseased.

For one regression target, **3 samples × 21 wavelengths** produce **3 predictions × 1 target**. Illustrative targets `[5, 8, 11]` and predictions `[4.8, 8.2, 10.9]` have errors `[-0.2, +0.2, -0.1]` and RMSE **0.173 target units**. These values explain the score; they are not promised outputs from the recipe.

```{figure} /assets/guide/model.svg
:alt: Three sample identities produce predictions 4.8, 8.2 and 10.9 against targets 5, 8 and 11, with RMSE 0.173.

Educational prediction example. Prediction count and target units are preserved.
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
      "class": "n4m:preprocessing.scatter.snv"
    },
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
      "model": {
        "class": "sklearn.cross_decomposition.PLSRegression",
        "params": {
          "n_components": 2
        }
      },
      "name": "PLS-2"
    }
  ]
}
```
:::

:::{tab-item} YAML
:sync: yaml

```yaml
pipeline:
- class: n4m:preprocessing.scatter.snv
- split:
    class: sklearn.model_selection.KFold
    params:
      n_splits: 3
      shuffle: true
      random_state: 42
- model:
    class: sklearn.cross_decomposition.PLSRegression
    params:
      n_components: 2
  name: PLS-2
```
:::

:::{tab-item} Python
:sync: python

```python
from n4m import roles
from sklearn.model_selection import KFold
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    roles.SNV(), KFold(n_splits=3, shuffle=True, random_state=42),
    {"model": PLSRegression(n_components=2), "name": "PLS-2"},
]
```
:::

::::

The JSON and YAML recipes refer to Python classes. The Python tab creates the same operators directly. A recipe of `n4m` steps runs in every language: see {doc}`/guide/start`.

## Choices and controls

| Field/form | Responsibility | Example |
|---|---|---|
| `model` with serialized `class`/`params` | Instantiate the learner | PLS with two components |
| `model` with a Python object | Use a configured estimator | Interactive recipe |
| Bare Python estimator | Automatically detect an object with `predict()` | Short Python pipelines |
| Constructor `params` | Configure scientific/model choices | Components, regularization, kernel |
| `train_params` beside `model` | Supported fitting arguments | Neural epochs or batch size |
| `allow_training_rows_in_artifact` beside `model`, or beside another Methods step | Accept a fitted state that stores training spectra, as those of kernel, Gaussian process and local PLS models and of some outlier filters. Off by default: the run is refused | `true` |
| `finetune_params` beside `model` | Search inside the model fitting scope | See {doc}`/user_guide/models/hyperparameter_tuning` |
| `name` | Human-readable result label | `PLS-2` |

| Learning question | Starting families | Main decision |
|---|---|---|
| Transparent calibration baseline | PLS, Ridge, PCR | Components or regularization |
| Categorize samples | `PLSDA`, sklearn classifiers | Labels, class balance, probabilities |
| Remove target-unrelated variation | `OPLS`, `OPLSDA` | Predictive and orthogonal components |
| Nonlinear relation | Kernel PLS, SVR, tree ensembles | Complexity and available sample size |
| Aligned multiple blocks | `MBPLS`, `MultimodalRegressor` | Source schema and fusion strategy |
| Learn preprocessing with calibration | AOM/POP families | Operator bank and internal CV |
| Combine predictions | `MetaModel`, `ResidualModel` | Out-of-fold evidence and composition |
| Large structured inputs | Installed Torch/TF/JAX models | Architecture, training data, deployment runtime |

**Expected result:** a prediction for every target of every submitted row. For classification, distinguish labels from probabilities. Export the whole predictor with preprocessing and target inversion.

**Try it:** compare 1, 2 and 4 PLS components using identical folds. Does the best validation recipe also have the smallest training error?

**Common mistake:** choosing capacity using the final test score. That turns the test population into model-selection data. Also keep components below the capacity of the smallest training fold.

## Reading the training lifecycle


Cross-validation estimates behavior on observations held out from a fit. Refit prepares the selected configuration for use on all permitted training observations. The final test partition is reserved for evaluation; selecting a learner or its hyperparameters because it performs best on that test set changes the meaning of the reported score.

| Field | Responsibility | Example |
|---|---|---|
| `model.params` | Constructor configuration | `n_components: 5` or `alpha: 1.0` |
| `train_params` | Framework-specific fitting options | Neural training epochs or batch size |
| `finetune_params` | Search inside a model training scope | Model-local hyperparameter optimization |
| `refit_params` | Parameters of the final fit only | More epochs |
| `name` | Result/trace label | `PLS-5` |

A scikit-learn estimator needs Python to train and to predict. A PLS of `n4m` solves the same task in every language. Installing a neural framework does not make its model portable to WASM.

## Capacity and output checks

Keep `n_components` below the rank/size available in the smallest fitting fold. Start with a small value and inspect the validation curve before increasing capacity. For classifiers, verify label encoding and whether the downstream operation requires class labels, probabilities or scores. For multi-target regression, confirm that the learner and prediction artifact preserve all target columns.

A sequence of two `model` nodes records/evaluates successive models on the active features; it is not automatically a chain in which the second learns from the first model's predictions. Use {doc}`merge` or an explicit meta-model for stacking and {doc}`residual` for additive correction.

**Worked source:** [stacking configuration](https://github.com/GBeurier/nirs4all/blob/main/examples/pipeline_samples/05_stacking_merge.yaml). See {doc}`/guide/results` to select and interpret results and {doc}`/guide/deployment` for export/replay contracts.

## The same model in every language

A recipe of `n4m` steps, such as `standard_scale` then `ridge`, runs in Python, R, Octave and JavaScript with the same numbers: {doc}`/guide/start` runs one.

## Run the recipe

Take `dataset.json` and `spectra.csv` of {doc}`/guide/start`. After the Python tab of the worked recipe, run:

```python
import nirs4all

result = nirs4all.run(pipeline, "dataset.json", random_state=17)
print(result.best.score("cv.rmse"))
```

**Expected result:** the RMSE of the cross-validation.

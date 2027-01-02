# `merge`: decide what to bring back together

After branching, choose **what** to combine. Features, predictions and separated
observations have different meanings. The argument determines the operation.

## Choose the result you need

```{figure} /assets/guide/merge.svg
:alt: Feature merges add columns, prediction merges create model-output columns, separation merges restore rows and source merges fuse modalities.
:width: 100%

Read the output axis: a merge can widen a matrix, build stacking inputs or restore observation rows.
```


| You have | You want | Write | Example output |
|---|---|---|---|
| Two feature branches, each 48 × 31 | One learner using both | `merge: features` | 48 × 62 |
| Two single-target base regressors | A combiner of their predictions | `merge: predictions` | 48 × 2 |
| Two 31-feature branches, each with a regressor | Both features and predictions | `merge: all` | 48 × 64 |
| Different observation cohorts | Original observation order | `merge: concat` | 48 rows, original width |
| 31 spectral + three marker features | Matrix for a classical learner | `merge: {sources: concat}` | 48 × 34 |

Rows match by observation identity. Do not independently sort sources and then
assume that matching row positions represent the same specimens.

## Worked example: combine predictions safely

SNV + PLS and standardization + Ridge may make complementary errors. A final
Ridge learns to combine their predictions. This is **stacking**: its features
are model outputs, not wavelengths.

:::{note}
These tabs show the same **workflow for the nirs4all Python library**. JSON and YAML are recipe
files; Python can also use sklearn/nirs4all objects. R, Octave and
the browser run the operators of `n4m`, and not those of scikit-learn. For a recipe that runs there, use {doc}`/guide/languages`.
:::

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
          "random_state": 17
        }
      }
    },
    {
      "branch": {
        "pls": [
          {
            "class": "n4m:preprocessing.scatter.snv"
          },
          {
            "model": {
              "class": "sklearn.cross_decomposition.PLSRegression",
              "params": {
                "n_components": 3
              }
            }
          }
        ],
        "ridge": [
          {
            "class": "sklearn.preprocessing.StandardScaler"
          },
          {
            "model": {
              "class": "sklearn.linear_model.Ridge",
              "params": {
                "alpha": 1.0
              }
            }
          }
        ]
      }
    },
    {
      "merge": "predictions"
    },
    {
      "model": {
        "class": "sklearn.linear_model.Ridge",
        "params": {
          "alpha": 0.1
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
- split:
    class: sklearn.model_selection.KFold
    params:
      n_splits: 3
      shuffle: true
      random_state: 17
- branch:
    pls:
    - class: n4m:preprocessing.scatter.snv
    - model:
        class: sklearn.cross_decomposition.PLSRegression
        params:
          n_components: 3
    ridge:
    - class: sklearn.preprocessing.StandardScaler
    - model:
        class: sklearn.linear_model.Ridge
        params:
          alpha: 1.0
- merge: predictions
- model:
    class: sklearn.linear_model.Ridge
    params:
      alpha: 0.1
```
:::

:::{tab-item} Python
:sync: python

```python
import tempfile
import numpy as np
import nirs4all
from nirs4all.data.dataset import SpectroDataset
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from n4m import roles

rng = np.random.default_rng(17)
X = rng.normal(size=(48, 31))
y = 2 * X[:, 10] - X[:, 20] + rng.normal(scale=0.1, size=48)
dataset = SpectroDataset("worked_node")
dataset.add_samples(X[:40], {"partition": "train"},
                    feature_names=[str(i) for i in range(31)])
dataset.add_samples(X[40:], {"partition": "test"})
dataset.add_targets(y.reshape(-1, 1))


pipeline = [
    KFold(n_splits=3, shuffle=True, random_state=17),
    {"branch": {
        "pls": [roles.SNV(), {"model": PLSRegression(n_components=3)}],
        "ridge": [StandardScaler(), {"model": Ridge(alpha=1.0)}],
    }},
    {"merge": "predictions"},
    {"model": Ridge(alpha=0.1)},
]
with tempfile.TemporaryDirectory() as workspace:
    result = nirs4all.run(pipeline, dataset, 
                         workspace_path=workspace, save_charts=False, verbose=0)
    print("Cross-validation RMSE:", result.best.score("cv.rmse"))
    print("Test RMSE:", result.best.score("test.rmse"))
    result.close()
```
:::

::::


**What to expect:** each base model provides one prediction column, giving the
combiner two columns for the same observation IDs. For training rows, the values
come from models that excluded the corresponding row from fitting: **out-of-fold
(OOF) predictions**. New observations pass through the saved base models before
the final Ridge predicts.

OOF prevents teaching the combiner with overly optimistic predictions on rows a
base model already learned. Choosing the architecture still consumes validation
information. Keep an outer holdout for an independent final claim.
The synthetic example explains the mechanism without promising a better score.

## Combine features instead

These branches contain transforms only. The learner comes after the merge.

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
          "random_state": 17
        }
      }
    },
    {
      "branch": {
        "normalized": [
          {
            "class": "n4m:preprocessing.scatter.snv"
          }
        ],
        "smoothed": [
          {
            "class": "n4m:preprocessing.derivatives.savitzky_golay",
            "params": {
              "window_length": 7,
              "polyorder": 2,
              "deriv": 0,
              "mode": "interp"
            }
          }
        ]
      }
    },
    {
      "merge": "features"
    },
    {
      "model": {
        "class": "sklearn.linear_model.Ridge",
        "params": {
          "alpha": 1.0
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
- split:
    class: sklearn.model_selection.KFold
    params:
      n_splits: 3
      shuffle: true
      random_state: 17
- branch:
    normalized:
    - class: n4m:preprocessing.scatter.snv
    smoothed:
    - class: n4m:preprocessing.derivatives.savitzky_golay
      params:
        window_length: 7
        polyorder: 2
        deriv: 0
        mode: interp
- merge: features
- model:
    class: sklearn.linear_model.Ridge
    params:
      alpha: 1.0
```
:::

:::{tab-item} Python
:sync: python

```python
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

pipeline = [{'split': KFold(n_splits=3, shuffle=True, random_state=17)},
 {'branch': {'normalized': [roles.SNV()],
             'smoothed': [roles.SavitzkyGolay(window_length=7, polyorder=2, deriv=0, mode="interp")]}},
 {'merge': 'features'},
 {'model': Ridge(alpha=1.0)}]
```
:::

::::


**Expected result:** 62 columns: all normalized columns followed by all smoothed
columns. One Ridge learns from that matrix. Compare against each single view
before concluding that extra columns help.

## Select particular blocks

This fragment selects branches 0 and 1 and keeps pre-branch features. For two
31-column branches and 31 originals, the result has 93 columns.

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "merge": {
    "features": {
      "branches": [
        0,
        1
      ]
    },
    "include_original": true,
    "on_missing": "error"
  }
}
```
:::

:::{tab-item} YAML
:sync: yaml

```yaml
merge:
  features:
    branches:
    - 0
    - 1
  include_original: true
  on_missing: error
```
:::

:::{tab-item} Python
:sync: python

```python
merge_step = {'merge': {'features': {'branches': [0, 1]},
           'include_original': True,
           'on_missing': 'error'}}
```
:::

::::


You can specify `features` and `predictions` in the same mapping. Retaining
original inputs changes model width, scaling balance and required capacity.

## Join the sources

After a branch by source, this step puts the columns of all sources side by side. For a source of 31
spectral features and one of three laboratory markers, the model reads 34 columns.

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "merge": {
    "sources": "concat"
  }
}
```
:::

:::{tab-item} YAML
:sync: yaml

```yaml
merge:
  sources: concat
```
:::

:::{tab-item} Python
:sync: python

```python
merge_step = {"merge": {"sources": "concat"}}
```
:::

::::

| Form | What the next step reads |
|---|---|
| `concat` | The columns of the sources side by side |
| `stack` | An array of sources x columns for each sample. A network reads one channel for each source. The sources have one width. A step that reads a table is refused |
| `dict` | Each source under its name, for a model that reads the sources apart. Another step reads the columns side by side |
| A list such as `["nir", "markers"]` | These sources alone, in this order. `_or_` compares several lists |

An object gives a form and a list together: `{"sources": {"strategy": "stack", "sources": ["nir", "mir"], "output_name": "pair"}}`.
A merge has no weights: multiply the columns of a source in its list of the branch.

## Enumerate merge options

| Key | Controls | Starting choice |
|---|---|---|
| `features` | All branch features, indices, or `{branches: [...]}` | `all` or explicit indices |
| `predictions` | Base predictions, indices, per-branch selection | `all` for a small stack |
| `sources` | `concat`, `stack`, `dict`, or a list of sources | `concat` |
| `concat` | Reassemble separated rows when true | `merge: concat` shorthand |
| `include_original` | Retain inputs from before branching | False unless needed |
| `test_aggregation` | For new rows, a stack reads the models of the folds: `mean`, `weighted_mean`, `best_fold` | The models fitted on all the training rows |
| `on_missing` | `error`, `warn`, `skip` for a branch of features. A missing prediction is always an error | `error` |

For predictions, write
`{"merge": "predictions"}`: `nirs4all.run` refuses the older key `merge_predictions`.
Advanced per-branch prediction selection includes `best`, `top_k`, metrics and
aggregation. See {doc}`/reference/pipeline_keywords` for exact mappings.

## Common mistakes

- `concat` restores separated **rows**; `features` joins branch **columns**.
- Silently skipping missing branches changes the meaning of model columns.

Executable fusion and stacking companion:
[D08](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/01_advanced_pipelines/D08_documented_multisource_stacking.py).
Start with {doc}`branch` if merge inputs remain unclear.

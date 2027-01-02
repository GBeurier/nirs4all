# `branch`: let the same samples follow different paths

A spectrum may contain useful information after normalization **and** smoothing.
`branch` keeps both paths. You decide later whether to compare them, join their
features, or combine their predictions.

A branch is a named list of steps. Each path starts from the incoming data;
preprocessing in one path does not overwrite another path.

## Worked example: two views, one Ridge model

```{figure} /assets/guide/branch.svg
:alt: The same 48 observations with 31 features go to SNV and smoothing independently, then merge into 62 columns before Ridge.
:width: 100%

The merge joins columns: 31 normalized + 31 smoothed = 62 features. Both paths preserve observation identity.
```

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
import tempfile
import numpy as np
import nirs4all
from nirs4all.data.dataset import SpectroDataset
from sklearn.model_selection import KFold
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
        "normalized": [roles.SNV()],
        "smoothed": [roles.SavitzkyGolay(window_length=7, polyorder=2, deriv=0, mode="interp")],
    }},
    {"merge": "features"},
    {"model": Ridge(alpha=1.0)},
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


**What to expect:** one fused model recipe. Ridge is fitted once per fold on a
62-column input. The eight test observations receive predictions. SNV and
smoothing both see the incoming spectra; this is not SNV followed by smoothing.

## Three reasons to branch

| Mode | Input per path | Purpose | Join |
|---|---|---|---|
| Named/list duplication | Same observations and sources | Complementary preprocessing or models | `merge: features` or `merge: predictions` |
| `by_metadata`, `by_tag`, `by_filter` | Different observation subsets | Separate sites or flagged cohorts | `merge: concat` restores rows |
| `by_source` | Modalities of the same sample | Spectra and laboratory markers need different transforms | `merge: {sources: concat}` |

**Without a merge**, subsequent steps continue on each active branch. A model
immediately after two preprocessing branches fits separate models. With a
feature merge before the model, it fits one model on both blocks.

## Compare paths instead of fusing them

Omit the merge to apply the same Ridge estimator to both representations:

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
 {'model': Ridge(alpha=1.0)}]
```
:::

::::


**Expected result:** two branch-specific model results per fold. Predictions
remain separate. For a stack, put models inside each path and use the prediction
merge explained in {doc}`merge`.

## Give each modality its own preprocessing

For a dataset with spectra first and laboratory markers second, default source
names are `source_0` and `source_1`. Use your declared names if you assigned them.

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
        "by_source": true,
        "steps": {
          "source_0": [
            {
              "class": "n4m:preprocessing.scatter.snv"
            }
          ],
          "source_1": [
            {
              "class": "sklearn.preprocessing.StandardScaler"
            }
          ]
        }
      }
    },
    {
      "merge": {
        "sources": "concat"
      }
    },
    {
      "model": {
        "class": "sklearn.cross_decomposition.PLSRegression",
        "params": {
          "n_components": 3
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
    by_source: true
    steps:
      source_0:
      - class: n4m:preprocessing.scatter.snv
      source_1:
      - class: sklearn.preprocessing.StandardScaler
- merge:
    sources: concat
- model:
    class: sklearn.cross_decomposition.PLSRegression
    params:
      n_components: 3
```
:::

:::{tab-item} Python
:sync: python

<!-- docs-test: skip, needs a dataset with two sources -->
```python
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

pipeline = [{'split': KFold(n_splits=3, shuffle=True, random_state=17)},
 {'branch': {'by_source': True,
             'steps': {'source_0': [roles.SNV()], 'source_1': [StandardScaler()]}}},
 {'merge': {'sources': 'concat'}},
 {'model': PLSRegression(n_components=3)}]
```
:::

::::


**Expected result:** 31 spectral + three marker columns make a 34-column matrix.
Physical-sample IDs must align across sources. This fragment needs that two-source
dataset; the [D08 multisource example](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/01_advanced_pipelines/D08_documented_multisource_stacking.py)
provides complete data construction and prediction replay.

## Route observations using metadata

With a `site` metadata column containing `site_a` and `site_b`, each cohort can
receive different preprocessing. The following fragment assumes equal output
widths.

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    {
      "branch": {
        "by_metadata": "site",
        "steps": {
          "site_a": [
            {
              "class": "n4m:preprocessing.scatter.snv"
            }
          ],
          "site_b": [
            {
              "class": "sklearn.preprocessing.StandardScaler"
            }
          ]
        }
      }
    },
    {
      "merge": "concat"
    },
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
      "model": {
        "class": "sklearn.cross_decomposition.PLSRegression",
        "params": {
          "n_components": 3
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
- branch:
    by_metadata: site
    steps:
      site_a:
      - class: n4m:preprocessing.scatter.snv
      site_b:
      - class: sklearn.preprocessing.StandardScaler
- merge: concat
- split:
    class: sklearn.model_selection.KFold
    params:
      n_splits: 3
      shuffle: true
      random_state: 17
- model:
    class: sklearn.cross_decomposition.PLSRegression
    params:
      n_components: 3
```
:::

:::{tab-item} Python
:sync: python

<!-- docs-test: skip, needs a metadata column with two sites -->
```python
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

pipeline = [{'branch': {'by_metadata': 'site',
             'steps': {'site_a': [roles.SNV()], 'site_b': [StandardScaler()]}}},
 {'merge': 'concat'},
 {'split': KFold(n_splits=3, shuffle=True, random_state=17)},
 {'model': PLSRegression(n_components=3)}]
```
:::

::::


**Expected result:** observation rows are reassembled by identity. Site A's
columns are not joined side by side with site B's columns.

## Route using an existing quality tag

A tag records a flag without removing rows. This example flags spectra whose
variance is below 0.8 in the synthetic data's arbitrary units, then gives them a
different transform. The threshold is a demonstration, not a universal spectral
quality criterion. Use this fragment with the synthetic dataset above.

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    {
      "tag": {
        "low_variance": {
          "class": "n4m:filters.spectral_quality",
          "params": {
            "min_variance": 0.8
          }
        }
      }
    },
    {
      "branch": {
        "by_tag": "low_variance",
        "values": {
          "ordinary": false,
          "flagged": true
        },
        "steps": {
          "ordinary": [
            {
              "class": "n4m:preprocessing.scatter.snv"
            }
          ],
          "flagged": [
            {
              "class": "sklearn.preprocessing.StandardScaler"
            }
          ]
        }
      }
    },
    {
      "merge": "concat"
    },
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
      "model": {
        "class": "sklearn.cross_decomposition.PLSRegression",
        "params": {
          "n_components": 3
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
- tag:
    low_variance:
      class: n4m:filters.spectral_quality
      params:
        min_variance: 0.8
- branch:
    by_tag: low_variance
    values:
      ordinary: false
      flagged: true
    steps:
      ordinary:
      - class: n4m:preprocessing.scatter.snv
      flagged:
      - class: sklearn.preprocessing.StandardScaler
- merge: concat
- split:
    class: sklearn.model_selection.KFold
    params:
      n_splits: 3
      shuffle: true
      random_state: 17
- model:
    class: sklearn.cross_decomposition.PLSRegression
    params:
      n_components: 3
```
:::

:::{tab-item} Python
:sync: python

```python
from n4m import roles
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    {"tag": {"low_variance": roles.SpectralQualityFilter(min_variance=0.8)}},
    {"branch": {
        "by_tag": "low_variance",
        "values": {"ordinary": False, "flagged": True},
        "steps": {"ordinary": [roles.SNV()], "flagged": [StandardScaler()]},
    }},
    {"merge": "concat"},
    KFold(n_splits=3, shuffle=True, random_state=17),
    {"model": PLSRegression(n_components=3)},
]
```
:::

::::

**Expected result:** each observation enters exactly one path, then row reassembly
restores the original 48-row order and 31-column width. Here the tag uses
**true = failed the quality check**, whereas the filter's keep mask uses
**true = passed**. No rows are deleted. A variance-based decision can be computed
from new spectra without knowing their concentration.

## Route directly from a filter's pass/fail result

Use `by_filter` when you do not need a stored tag. It applies the same criterion
and routes to default branch names `passing` and `failing`.

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    {
      "branch": {
        "by_filter": {
          "class": "n4m:filters.spectral_quality",
          "params": {
            "min_variance": 0.8
          }
        },
        "steps": {
          "passing": [
            {
              "class": "n4m:preprocessing.scatter.snv"
            }
          ],
          "failing": [
            {
              "class": "sklearn.preprocessing.StandardScaler"
            }
          ]
        }
      }
    },
    {
      "merge": "concat"
    },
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
      "model": {
        "class": "sklearn.cross_decomposition.PLSRegression",
        "params": {
          "n_components": 3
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
- branch:
    by_filter:
      class: n4m:filters.spectral_quality
      params:
        min_variance: 0.8
    steps:
      passing:
      - class: n4m:preprocessing.scatter.snv
      failing:
      - class: sklearn.preprocessing.StandardScaler
- merge: concat
- split:
    class: sklearn.model_selection.KFold
    params:
      n_splits: 3
      shuffle: true
      random_state: 17
- model:
    class: sklearn.cross_decomposition.PLSRegression
    params:
      n_components: 3
```
:::

:::{tab-item} Python
:sync: python

```python
from n4m import roles
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    {"branch": {
        "by_filter": roles.SpectralQualityFilter(min_variance=0.8),
        "steps": {"passing": [roles.SNV()], "failing": [StandardScaler()]},
    }},
    {"merge": "concat"},
    KFold(n_splits=3, shuffle=True, random_state=17),
    {"model": PLSRegression(n_components=3)},
]
```
:::

::::

**Expected result:** two complementary observation subsets are reassembled into
48 rows, each still with 31 features. This is routing, not exclusion. The fixed
variance filter needs no learned threshold; learned outlier filters have fitted
state and require a deliberate validation/deployment protocol. Optional `names`
changes the two pass/fail branch labels.

## Enumerate all routing forms

| Form | Required input | Check before deployment |
|---|---|---|
| Named mapping | Lists of branch steps | Use meaningful report names |
| List of lists | Anonymous branch steps | Names help when the recipe grows |
| `by_metadata` | Metadata column | New rows need known routable values |
| `by_tag` | Earlier {doc}`tag` | The tag must be computable for unlabeled rows |
| `by_filter` | Filter definitions | Check overlaps and unmatched rows |
| `by_source` | Multiple declared sources | Match `steps` to source names |

The list of a group holds what a recipe holds: `y_processing`, `exclude`, `sample_augmentation`,
`feature_augmentation`, `concat_transform`, other branches and models. Each step learns from the rows of its group.
Two models in the list, or after the branch, are two pipelines, each with one model for each group:

<!-- docs-test: skip, needs a metadata column with two sites -->
```python
pipeline = [
    KFold(n_splits=3, shuffle=True, random_state=17),
    {"branch": {"by_metadata": "site", "steps": [roles.SNV()]}},
    {"model": PLSRegression(n_components=3)},
    {"model": Ridge()},
]
```

Without a model in the list and with `{"merge": "concat"}`, the list holds transforms of X only, and the next model
learns from all the groups. Models of groups end the recipe: a stack cannot read them.

Models that end a `by_metadata` branch without a merge make one model of the result: it
gives each row to the model of its group. Its scores cover the rows of all groups
together, as after `{"merge": "concat"}`. `result.best.inputs` has the model of each
group, with its name in `group` and its own scores.

Training rows without a value in the column, or of a group without a branch,
take no part in the run. Test rows of a group without training rows have no
model, so they have no prediction and the scores leave them out. A warning
gives both numbers. `predict` refuses a new row of an unknown group and names
the known groups.

A target-outlier tag can diagnose training data but usually cannot route a new
sample whose target is unknown. Tiny separated cohorts may lack sufficient rows
for the requested CV folds or PLS components.

## Avoid surprises

- `_or_` compares recipes; `branch` keeps paths in one workflow. `_or_` directly under `branch` gives one branch for
  each choice.
- Nested branches multiply complexity. Confirm a simple branch/merge first.
- New metadata values require a routing decision; they are not automatically
  interchangeable with training sites.

Runnable sources: [D01 branching basics](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/01_advanced_pipelines/D01_branching_basics.py),
[D06 separation branches](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/01_advanced_pipelines/D06_separation_branches.py).
Full schema: {doc}`/reference/pipeline_keywords`.

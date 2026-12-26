# `exclude`: choose which training rows influence the fit

Use exclusion for a justified acquisition or eligibility rule: corrupted scans, impossible instrument readings, or a declared population restriction. Start with {doc}`tag` when you are still investigating.

For `[10, 11, 12, 13, 14, 50]`, the IQR rule below flags target 50 (bounds **7.5–17.5**). **Five rows can fit the model**. Original arrays and identities remain stored so the sixth row can be reported. Prediction does not use this node to discard new submitted rows.

```{figure} /assets/guide/exclude.svg
:alt: Six original observations remain recorded; five retained training observations fit the model while the excluded observation is documented.

Educational exclusion example. Exclusion changes the fitting population; future prediction still returns a result per submitted sample.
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
      "exclude": {
        "class": "n4m:filters.y_outlier",
        "params": {
          "method": "iqr",
          "threshold": 1.5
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
- exclude:
    class: n4m:filters.y_outlier
    params:
      method: iqr
      threshold: 1.5
- model:
    class: sklearn.cross_decomposition.PLSRegression
    params:
      n_components: 2
```
:::

:::{tab-item} Python
:sync: python

```python
from n4m import roles
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    {"exclude": roles.YOutlierFilter(method="iqr", threshold=1.5)},
    {"model": PLSRegression(n_components=2)},
]
```
:::

::::

The JSON, YAML and Python examples here require the nirs4all Python library. See {doc}`/guide/languages` for the recipe format used in R, Octave and the browser. The pipeline node uses the Python library to track sample identity and fitting scope and to export results.

## Choices and controls

| Control | Meaning |
|---|---|
| `exclude` with one filter | Omit its flagged training rows from fitting |
| `exclude` with several filters | Combine their flags using `mode` |
| `mode: any` | Exclude if at least one criterion flags the row |
| `mode: all` | Exclude only if every criterion flags the row |
| `cascade_to_augmented` | Control propagation from an excluded origin to synthetic descendants |
| `reason` of a `MetadataFilter` or `CompositeFilter` | Preserve an understandable diagnostic trail |

| Flag A | Flag B | `any` excludes? | `all` excludes? |
|---|---|---|---|
| False | False | No | No |
| True | False | Yes | No |
| False | True | Yes | No |
| True | True | Yes | Yes |

**Expected result:** fitting rows reduce, original identities remain, and prediction count does not reduce. After exclusion, ensure every fold still has enough independent samples for the splitter and model.

**Try it:** let criterion A flag rows 1 and 2, and B flag 2 and 3. `any` flags three rows; `all` flags only row 2. Which rule reflects your stated scientific policy?

**Common mistake:** deleting difficult test targets after seeing their errors. That changes the evaluation population and can make a score misleading. Report exclusions and reasons alongside the result.

## What the filter judges

A step sees the data as the earlier steps left it. The target is the exception: `y_processing` wraps the model, so a filter always judges the target in its original unit, also when `exclude` comes after `y_processing`.

| `exclude` after a transform such as SNV | Judged | Rows that the transform learns from |
|---|---|---|
| One `n4m` filter, alone or as a list of one | The transformed spectra | All training rows of the fold |
| A list of one `n4m` filter, or one with `mode`, in a recipe of the list below | The original spectra, with a warning | The kept rows only |
| Several filters in one step, or a filter written in Python | The original spectra, with a warning | The kept rows only |

These recipes cannot judge the transformed spectra, and refuse `{"exclude": filter}` without a list:

- a dataset with several sources;
- a recipe with `feature_augmentation`, `concat_transform` or `finetune_params`;
- combined transforms: `_cartesian_`, or `_or_` with `pick` or `arrange`. If one choice is `None`, DAG-ML runs each combination as its own recipe, and the first line of the table applies.

In other recipes, to judge the transformed spectra with several filters, write one `exclude` step per `n4m` filter. A filter on the target or on metadata gives the same rows in every form.

`exclude` after the last model is refused, because that model has already learned from every row. Place it before the model.

## A filter on the metadata

A `MetadataFilter`, or a `CompositeFilter` of such filters only, is a rule of yours that
reads neither the spectra nor the target. Its rows leave the run before the folds: no
model trains on them, and no validation score counts them. The rows of the test partition
stay, and all of them are predicted. A warning gives the number of removed rows.

A filter that reads the spectra or the target learns in each fold from the training rows
of that fold and removes training rows only. The validation rows are all predicted and
scored, because a rule that removed its worst rows would make the score too good.

## Exclusion changes the fitting population


The legacy controller stores an exclusion flag in the indexer instead of destructively deleting feature arrays. This preserves identity and allows charts to show excluded rows. Later fitting queries omit those rows. Each individual filter also contributes diagnostic tags/reasons.

For two filters, the combination rule is:

| Flagged by filter A | Flagged by filter B | Excluded with `any` | Excluded with `all` |
|---|---|---|---|
| No | No | No | No |
| Yes | No | Yes | No |
| No | Yes | Yes | No |
| Yes | Yes | Yes | Yes |

Fit quality criteria on permitted training observations. Removing difficult validation/test observations because their targets are extreme changes the evaluation population. Report the number and reason of exclusions alongside performance, especially when exclusion correlates with the measured analyte.

The controller fits filters on base training rows and can cascade exclusion to their augmented descendants. Its `cascade_to_augmented` configuration controls that relation. Keep origin identity intact so an excluded original cannot continue influencing fitting through a synthetic copy. After filtering, check that every cohort still supports the requested fold count and model capacity. The legacy controller warns and keeps one row if a rule would exclude the entire training cohort; that safeguard is not a usable model-training protocol.

**Worked source:** [U03 sample filtering](https://github.com/GBeurier/nirs4all/blob/main/examples/user/05_cross_validation/U03_sample_filtering.py). Use {doc}`tag` to preserve rows while inspecting unusual cohorts.

## Run the recipe on the downloadable observations

The execution box inserts three-fold validation before the recipe's final model. Install the nirs4all Python library as described in {doc}`/guide/start`, execute the Python tab in the **Worked recipe** section to define `pipeline`, then run this box. It reads the first experiment's complete single-source dense fixture into its numeric Python arrays. The fixture has **12 rows × 7 features**, one target and training rows only; its figures' small numeric examples explain the mechanisms independently of the fixture's fitted predictions.

::::{tab-set}
:sync-group: language

:::{tab-item} Run in Python
:sync: python

```python
import json
from pathlib import Path
import numpy as np
import nirs4all
from sklearn.model_selection import KFold
from sklearn.cross_decomposition import PLSRegression

# Download dataset.json, then run the Python tab in the Worked recipe section.
observations = json.loads(Path("dataset.json").read_text())["dataset"]
X = np.asarray(observations["sources"][0]["array"]["values"], dtype=float)
y = np.asarray(observations["y"]["values"], dtype=float)
complete_pipeline = [*pipeline[:-1], KFold(n_splits=3), pipeline[-1]]
result = nirs4all.run(
    complete_pipeline, (X, y), engine="dag-ml",
    workspace_path="workspace-node-example", verbose=0,
)
validation = result.predictions.filter_predictions(partition="val")
print(validation[0]["val_score"])
```
:::
::::

**Expected:** a completed three-fold calibration, finite validation scores, and stored results in `workspace-node-example`. With no independent test rows in this teaching fixture, inspect `val_score`; a final-test convenience score may be absent/NaN. The chart recipe also saves its diagnostics. Keep your own study's sample/source identities and group metadata when replacing this simple fixture.

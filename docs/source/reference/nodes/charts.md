# Chart nodes: ask a concrete question of the current data

Chart steps draw the rows of a run at their place in the recipe: the spectra, the targets, the folds, the removed rows and the copies. They give pictures, not features for the model.

A fold chart of 12 rows and three folds shows **four validation rows per fold**. It does not establish that group leakage is absent.

## Worked recipe

Download `dataset.json` from {doc}`/guide/start`. Save the JSON or YAML as a recipe for the nirs4all Python library, or define `pipeline` using the Python tab. The execution box below loads the same observations and runs the recipe.

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    "chart_2d",
    "y_chart",
    {
      "split": {
        "class": "sklearn.model_selection.KFold",
        "params": {
          "n_splits": 3
        }
      }
    },
    "fold_chart",
    {
      "class": "n4m:preprocessing.scatter.snv"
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
- chart_2d
- y_chart
- split:
    class: sklearn.model_selection.KFold
    params:
      n_splits: 3
- fold_chart
- class: n4m:preprocessing.scatter.snv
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
from sklearn.model_selection import KFold
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    "chart_2d",
    "y_chart",
    KFold(n_splits=3),
    "fold_chart",
    roles.SNV(),
    {"model": PLSRegression(n_components=2)},
]
```
:::

::::

The JSON, YAML and Python examples here require the nirs4all Python library. See {doc}`/guide/languages` for the recipe format used in R, Octave and the browser. The pipeline node uses the Python library to track sample identity and fitting scope and to export results.

## Choices and controls

| Keyword (aliases) | Question it answers | Interpretation limit |
|---|---|---|
| `chart_2d` (`2d_chart`, `chart_3d`, `3d_chart`) | What do the spectra look like? | A visible difference is not a predictive score |
| `spectral_distribution` (`spectra_dist`) | Do the test spectra lie in the range of the training spectra? | A range hides the shape of each spectrum |
| `y_chart` (`chart_y`) | Is the target population uneven or truncated? | The distribution alone does not show representative sampling |
| `fold_chart` (`chart_fold`, `fold_<column>`) | Which observations validate each fit? | Similar targets do not prove that no information leaks |
| `exclusion_chart` | Which rows did `exclude` remove, and where do they lie? | A row far from the others is not always an error |
| `augment_chart` (`augmentation_chart`), `augment_details_chart` | How far are the copies from their originals? | A credible copy does not prove a better model |

A chart shows what the next step receives in the final fit. After an `exclude`, `{"chart_2d": {"include_excluded": true}}`
also shows the removed rows, and `highlight_excluded` gives them their own colour. `exclusion_chart` takes `color_by`,
`n_components`, `partition`, `title` and `show_legend`. `augment_chart` and `augment_details_chart` take `max_samples`,
`alpha_original` and `alpha_augmented`.
{doc}`/user_guide/visualization/in_pipeline_charts` has an example.

**Expected result:** one picture for each chart step in the folder `charts` of the workspace.

**Common mistake:** reading a visible separation of the spectra as predictive accuracy. Validate a model separately.

When you publish a chart, give its question, units, cohort and sample count, and a short text with the finding. Use
labels or line patterns as well as colors.

## Run the recipe

Take `dataset.json` and `spectra.csv` of {doc}`/guide/start`. After the Python tab of the worked recipe, run:

```python
import nirs4all

result = nirs4all.run(pipeline, "dataset.json", random_state=17)
print(result.best.score("cv.rmse"))
```

**Expected result:** the RMSE of the cross-validation.

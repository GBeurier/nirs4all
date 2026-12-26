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
also shows the removed rows, and `highlight_excluded` gives them their own colour.
{doc}`/user_guide/visualization/in_pipeline_charts` has an example.

**Expected result:** one picture for each chart step in the folder `charts` of the workspace.

**Common mistake:** reading a visible separation of the spectra as predictive accuracy. Validate a model separately.

When you publish a chart, give its question, units, cohort and sample count, and a short text with the finding. Use
labels or line patterns as well as colors.

## Run the recipe on the downloadable observations

Install the nirs4all Python library as described in {doc}`/guide/start`, execute the Python tab in the **Worked recipe** section to define `pipeline`, then run this box. It reads the first experiment's complete single-source dense fixture into its numeric Python arrays. The fixture has **12 rows × 7 features**, one target and training rows only; its figures' small numeric examples explain the mechanisms independently of the fixture's fitted predictions.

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
complete_pipeline = pipeline
result = nirs4all.run(
    complete_pipeline, (X, y),
    workspace_path="workspace-node-example", verbose=0,
)
validation = result.predictions.filter_predictions(partition="val")
print(validation[0]["val_score"])
```
:::
::::

**Expected:** a completed three-fold calibration, finite validation scores, and stored results in `workspace-node-example`. With no independent test rows in this teaching fixture, inspect `val_score`; a final-test convenience score may be absent/NaN. Keep your own study's sample/source identities and group metadata when replacing this simple fixture.

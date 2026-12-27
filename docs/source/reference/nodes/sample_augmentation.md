# `sample_augmentation`: give training examples plausible variants

Use sample augmentation when realistic measurement variation can help the model tolerate instrument noise, shifts or drift. It creates synthetic **training** rows that keep an origin relationship to real observations. A synthetic copy is not a new independent specimen.

Suppose one fold contains eight real training rows and four validation rows. With `count: 2`, create two variants per training origin: **8 originals + 16 variants = 24 fitting rows**. Validation still evaluates **four original rows**. Future prediction adds no random copies.

```{figure} /assets/guide/sample_augmentation.svg
:alt: Eight training origins generate sixteen synthetic variants, giving twenty-four fitting rows; four original validation rows remain separate.

Educational fold-local augmentation. Copies retain origin IDs and target relationships; they do not increase the independent sample count.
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
          "n_splits": 3
        }
      }
    },
    {
      "sample_augmentation": {
        "transformers": [
          {
            "class": "n4m:augmentation.noise.gaussian_noise",
            "params": {
              "sigma": 0.01
            }
          }
        ],
        "count": 2,
        "selection": "random",
        "random_state": 42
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
- split:
    class: sklearn.model_selection.KFold
    params:
      n_splits: 3
- sample_augmentation:
    transformers:
    - class: n4m:augmentation.noise.gaussian_noise
      params:
        sigma: 0.01
    count: 2
    selection: random
    random_state: 42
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
    KFold(n_splits=3),
    {"sample_augmentation": {
        "transformers": [roles.GaussianNoise(sigma=0.01)],
        "count": 2, "selection": "random", "random_state": 42,
    }},
    {"model": PLSRegression(n_components=2)},
]
```
:::

::::

The JSON, YAML and Python examples here require the nirs4all Python library. See {doc}`/guide/languages` for the recipe format used in R, Octave and the browser. The pipeline node uses the Python library to track sample identity and fitting scope and to export results.

## Choices and controls

The validation rows are never among the synthetic training rows.

| Control | Meaning |
|---|---|
| `transformers` | Candidate perturbations; at least one is required |
| `count` | Requested copies per origin in ordinary mode |
| `selection: random` | Randomly choose among the candidates |
| `selection: all` | Cycle candidates to satisfy the requested count |
| `random_state` | Seed of the step: it draws the selection, and seeds each augmenter that has no seed of its own. Without it, the step uses the random state of the run |
| `balance: y` | Balance target classes, or concentration bins for regression |
| `balance: metadata_column` | Balance a declared metadata cohort |
| `target_size` | Target count per cohort |
| `max_factor` | Limit cohort expansion by a multiplier |
| `ref_percentage` | Target fraction of the majority cohort |
| `bins` | Number of regression target bins (default 10) |
| `binning_strategy` | `equal_width` or `quantile` |
| `bin_balancing` | `sample` or regression `value` balancing |

Choose one balancing size strategy. Ordinary `count` mode and balanced mode answer different questions.

For `roles.GaussianNoise(sigma=0.01)` in sample mode, noise standard deviation is **0.01 times each spectrum's standard deviation**, not an absolute absorbance 0.01. The `smoothing_kernel_width` can correlate neighboring noise. Explicit operator seeds take priority over the step seed.

Every copy has its own draw. Its seed derives from the seed of the augmenter, the place of the augmenter in the step, the sample and the number of the copy. It does not depend on the order of the rows or on the fold, and two augmenters without a seed never draw the same numbers. `result.random_state` holds the seed of the run and the seed of each step: the same `random_state` in `nirs4all.run` gives the same rows.

`variation_scope: sample` calls each augmenter for one row at a time, with a seed of the row, and `variation_scope: batch` once for all the training rows of the fit. An augmenter with a `variation_scope` of its own, such as `GaussianNoise`, then changes all the rows alike, and each copy has its own draw. Without it, an augmenter that reads several rows, such as `n4m:augmentation.splines.spline_y_perturbations`, and your own Python class get one call, and the others one for each row.

**Expected result:** more training rows with the same feature width and declared target relationship. Validation/test rows and future prediction counts do not increase. Check physical plausibility in an {doc}`charts` comparison.

**Try it:** compare `count=0`, `count=1` and `count=2` using the same folds and model. Record independent origin count as well as synthetic row count.

**Common mistake:** generating copies, then randomly treating them as independent samples. Also, mixing two materials requires corresponding mixed targets; target-changing mixup cannot be used as a target-preserving augmenter here.

## Augmentation in the folds

The training of a fold uses its original rows and their copies. The validation and test scores cover the original
rows only. A balanced augmentation, or one that learns from the data, makes its copies inside the training rows of each
fold. Copies of a repeated sample stay with their sample.

Several augmentation steps can follow each other, with preprocessing steps between them. `exclude` can come before,
between or after them. The saved model holds the fitted preprocessing, and no augmentation.

After a separation with `by_metadata`, a prediction needs the same metadata column: pass
`{"X": X_new, "metadata": {"group": group_values}}` to `nirs4all.predict`.

## Extra rows need an origin relation


The figure describes fold-scoped augmentation: validation observations are evaluated without manufacturing training descendants from them. Each synthetic row must retain its origin identity, target relation and training scope. A duplicated spectrum is not a new independent physical sample.

| Option | Meaning |
|---|---|
| `transformers` | Candidate augmentation operations |
| `count` | Requested augmentation count per origin in the standard mode |
| `selection` | How candidate operations are chosen; use a documented strategy |
| `random_state` | Seed for reproducible selection/random perturbation |
| `balance` | Target or metadata cohort for balancing, where supported |
| `target_size` | Desired cohort size in fixed-size balancing mode |

Noise intensity should represent plausible instrument/sample variation. A wavelength perturbation requires an interpretation of its units and spectral boundaries. Mixup requires corresponding target construction; copying one parent's target after mixing two different materials changes the learning problem.

Augmentation is training-only. Replaying a deployed model should return one prediction for each submitted observation without adding random copies.

**Worked source:** [U03 sample augmentation](https://github.com/GBeurier/nirs4all/blob/main/examples/user/03_preprocessing/U03_sample_augmentation.py), [serialized augmentation](https://github.com/GBeurier/nirs4all/blob/main/examples/pipeline_samples/03_sample_augmentation.yaml).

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

**Expected:** a completed three-fold calibration, finite validation scores, and stored results in `workspace-node-example`. With no independent test rows in this teaching fixture, inspect `val_score`; a final-test convenience score may be absent/NaN. The chart recipe also saves its diagnostics. Keep your own study's sample/source identities and group metadata when replacing this simple fixture.

# `split`: define what must be unseen

A splitter assigns observations to training and validation roles. It makes the scientific question explicit: a new scan, a new physical sample, a new batch, or a future measurement. These are different evaluations.

With **12 independent samples and three-fold CV**, each fit uses **8 training rows** and predicts **4 held-out rows**. Each row is validated once. The same 12 rows recur across folds; they do not become 36 independent samples.

```{figure} /assets/guide/split.svg
:alt: Twelve independent samples form three validation blocks; each fold uses eight training and four validation samples.

Educational 3-fold assignment. The final independent test population is separate from these validation cohorts.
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
- model:
    class: sklearn.cross_decomposition.PLSRegression
    params:
      n_components: 2
```
:::

:::{tab-item} Python
:sync: python

```python
from sklearn.model_selection import KFold
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    KFold(n_splits=3, shuffle=True, random_state=42),
    {"model": PLSRegression(n_components=2)},
]
```
:::

::::

The JSON and YAML recipes refer to Python classes. The Python tab creates the same operators directly. A recipe of `n4m` steps runs in every language: see {doc}`/guide/start`.

## Choices and controls

| What must be unseen? | Starting splitters | Reason |
|---|---|---|
| Independent samples from one population | `KFold`, `ShuffleSplit`, `RepeatedKFold` | Rotate/resample held-out rows |
| Physical samples with repeat scans | `GroupKFold`, or another splitter with `group_by` beside it | All scans of a sample stay together |
| Subject, batch or instrument | `GroupKFold`, `GroupShuffleSplit` | Hold out complete deployment units |
| Rare classes | `StratifiedKFold`, `StratifiedGroupKFold` | Preserve class coverage with grouping if needed |
| Continuous target coverage | `roles.KBinsStratified`, `roles.BinnedStratifiedGroupKFold` | Balance target bins |
| Future observations | `TimeSeriesSplit` | Train earlier, validate later |
| Diverse calibration spectra | `roles.KennardStone`, `roles.KMeans` | Select by feature-space coverage |
| Diverse spectra and targets | `roles.SPXY`, `roles.SPXYFold`, `roles.SPXYGroupFold` | Use both features and known targets |
| Representative subsets | `roles.SPlitSplitter`, `roles.SystematicCircular` | Twinning or systematic sampling by target |

| Control/form | Meaning |
|---|---|
| `n_splits` | Number of cohorts/repetitions, depending on the splitter |
| `shuffle` | Enable randomization where supported |
| `random_state` or Methods `seed` | Reproduce a randomized split |
| `test_size` | Held-out size in a holdout splitter |
| `group` beside `split` | Metadata column defining independent units |
| `split: folds.csv` | Load existing assignments, by the names of the samples or by row numbers |
| Direct serialized splitter or Python splitter | Short equivalent syntax |

**Expected result:** fold memberships, not new features. The sample IDs, `X` and `y` remain aligned. An assignment CSV has `sample_id,fold`, where `sample_id` holds the names of the samples; each fold value identifies its held-out cohort.

**Try it:** make two scans per physical sample. Compare row-wise splitting with grouping by physical sample ID. Count groups appearing on both sides of a fold.

**Common mistake:** distributing repeat scans or synthetic descendants across training and validation. A held-out scan of known material does not measure generalization to new material.

## Folds answer a scientific question


A splitter creates validation cohorts within the training partition. It does not replace the independent test partition. Each fold records which observations may influence the fit and which observations evaluate it. Reproducible shuffling requires `shuffle: true` and a fixed `random_state`; `random_state` alone does not turn shuffling on.

| Intended deployment | Appropriate split principle |
|---|---|
| New independent samples from the same population | Shuffled K-fold or repeated holdout |
| New physical samples with repeated scans | Group all scans from one sample together |
| New site, batch or instrument | Hold out the deployment unit as a group |
| Future measurements | Preserve chronology; evaluate later observations |
| Rare classification labels | Stratify labels where compatible with grouping |

Randomly splitting replicate scans can put the same material in both training and validation. The resulting score estimates recognition of another scan of known material rather than generalization to new material. Group identifiers belong to metadata and must resolve to the observations being split.

## Choose the input to a distance-based split

Kennard–Stone and regression SPXY use the calibration features available at
the splitter. In the following Python examples, `split` is an instance of
either role and `model` is the final estimator.

| Pipeline order | Features used to choose validation samples |
| --- | --- |
| `[split, roles.SNV(), StandardScaler(), model]` | Original spectra |
| `[roles.SNV(), split, StandardScaler(), model]` | Spectra normalized per row |
| `[SNV(), StandardScaler(), split, model]` | Normalized and column-scaled spectra |

The calibration design may use statistics of the calibration population.
SPXY also uses calibration targets. The design never includes the external
test set. For prediction, the model's preprocessing is fitted separately
on each training fold. Only the explicit final fit uses the full eligible
calibration population. Keep an independent test set when reporting
generalization after selecting a design.

## Grouped evaluation requirements

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    {
      "split": {
        "class": "sklearn.model_selection.GroupKFold",
        "params": {
          "n_splits": 3
        }
      },
      "group_by": "specimen"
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
    class: sklearn.model_selection.GroupKFold
    params:
      n_splits: 3
  group_by: specimen
- model:
    class: sklearn.cross_decomposition.PLSRegression
    params:
      n_components: 2
```
:::

:::{tab-item} Python
:sync: python

```python
from sklearn.model_selection import GroupKFold
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    {"split": GroupKFold(n_splits=3), "group_by": "specimen"},
    {"model": PLSRegression(n_components=2)},
]
```
:::

::::

This requires the metadata column `specimen`, as in {doc}`/guide/start`, and at least three independent groups. A dataset that declares its repetitions keeps them together without `group_by`.

The assignment CSV format has `sample_id,fold` columns: each unique fold value identifies that cohort's validation samples. The column `sample_id` (or `id`, or `sample`) holds the names of the samples in the dataset, and a name that the dataset does not have is refused. When the samples have no names, its numbers count the rows of the dataset from 0, and the run says so. A column `index` always counts the rows, as do the numbers of a JSON, YAML or TXT file and those of a CSV with one column per fold. Names stay right after filtering or joins; numbers do not. Keep IDs stable across loading, exclusion, augmentation and replay.

A file with one fold gives a holdout: the model learns from the training rows, and the validation rows measure it. When the recipe has choices, such as `_or_` or `_range_`, the validation rows also choose the candidate. The final model learns from all rows of the fold.

`finetune_params` uses declared folds inside each training part too: a fold file, `set_folds` or scikit-learn's `PredefinedSplit`. The search of one outer fold validates on the other declared folds, without the rows of the outer validation part. A separation that you declared, for example by plant or by instrument, thus also holds for the choice of the parameters. The search for the final model uses all declared folds. With two declared folds, one inner fold is left: the search then holds out 20 % of the training rows once, as in a recipe without a splitter, and keeps repetitions and declared groups together.

`PredefinedSplit` takes one entry for each training row, also when a sample has several rows. When the dataset has a `repetition` column, folds that you declare must keep all rows of one sample in the same part of each fold. Rows without a name in this column are not checked. Other folds are refused, because the validation score would be too good, and the message names up to five samples. Correct the folds, or use a splitter such as `KFold`, which keeps these rows together.

A fold file and `PredefinedSplit` take `group_by` too: `{"split": "folds.json", "group_by": "plant"}`. The declared folds are used as they are. When they put rows of one group in both parts of a fold, a warning gives the number of groups and of folds.

**Worked source:** [sample filtering and CV](https://github.com/GBeurier/nirs4all/blob/main/examples/user/05_cross_validation/U03_sample_filtering.py). See {doc}`/guide/evaluation` for metric interpretation.

## Run the recipe

Take `dataset.json` and `spectra.csv` of {doc}`/guide/start`. After the Python tab of the worked recipe, run:

```python
import nirs4all

result = nirs4all.run(pipeline, "dataset.json", random_state=17)
print(result.best.score("cv.rmse"))
```

**Expected result:** the RMSE of the cross-validation.

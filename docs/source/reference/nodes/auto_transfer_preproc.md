# `auto_transfer_preproc`: choose preprocessing for an instrument change

A calibration built on one instrument can meet a shifted baseline or another scale on a second
instrument. The same concentration then has another spectrum. `auto_transfer_preproc` compares
preprocessing steps by how close they bring the spectra of the two instruments, and the best one
takes its place in the recipe.

It chooses a preprocessing. It does not promise that the two instruments become interchangeable
or that the predictions improve.

```{figure} /assets/guide/auto_transfer_preproc.svg
:alt: Source-domain and target-adaptation spectra enter preprocessing selection; one saved recommendation is applied before the learner.
:width: 100%

The spectra of the second instrument take part in the choice. Keep other rows of this instrument to measure the transfer.
```

The training rows of the dataset come from the first instrument, and the test rows from the second
one. Only their spectra are read, never a target.

## Example

The last 32 rows come from a second instrument, whose spectra are 1.2 times larger and 0.4 higher.

::::{tab-set}
:sync-group: language

:::{tab-item} YAML
:sync: yaml

```yaml
pipeline:
- auto_transfer_preproc:
    preprocessing_spec:
    - class: n4m.roles.SNV
    - class: sklearn.preprocessing.StandardScaler
    n_components: 3
- split:
    class: sklearn.model_selection.KFold
    params: {n_splits: 3, shuffle: true, random_state: 17}
- model:
    class: sklearn.cross_decomposition.PLSRegression
    params: {n_components: 3}
```
:::

:::{tab-item} Python
:sync: python

```python
import tempfile

import numpy as np
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all

rng = np.random.default_rng(7)
y = rng.uniform(5, 25, size=72)
band = np.linspace(0, np.pi, 31)
X = 1 + np.outer(y, np.sin(band)) / 25 + rng.normal(scale=0.01, size=(72, 31))
X[40:] = 1.2 * X[40:] + 0.4

pipeline = [
    {"auto_transfer_preproc": {"preprocessing_spec": [roles.SNV(), StandardScaler()], "n_components": 3}},
    {"split": KFold(n_splits=3, shuffle=True, random_state=17)},
    {"model": PLSRegression(n_components=3)},
]
with tempfile.TemporaryDirectory() as workspace:
    result = nirs4all.run(pipeline, (X, y, {"train": 40}), workspace_path=workspace, save_charts=False, verbose=0)
    print(result.best.score("test.rmse"))
```
:::

::::

## Options

`{"auto_transfer_preproc": True}` takes every default, and `{"auto_transfer_preproc": "balanced"}` names a preset.

| Option | Default | Meaning |
| --- | --- | --- |
| `preprocessing_spec` | a list of usual corrections | The candidates: steps, lists of steps, or a generator such as `{"_or_": [...], "pick": 2}` |
| `depth`, `keep` | 1, 5 | `depth: 2` also compares chains of two of the `keep` best candidates |
| `side_by_side` | 1 | From 2, also compares sets of this number of the `keep` best chains, whose columns stand side by side |
| `preset` | none | Gives `depth`, `keep`, `side_by_side` and `top_k`: `fast` (1, 5, 1, 1), `balanced` (2, 5, 1, 1), `thorough` (2, 5, 2, 1), `full` (2, 10, 2, 10) or `exhaustive` (3, all, 3, 50, with 30 components). An option that you write wins |
| `top_k` | 3 | The largest number of chains that go to the recipe. The cross-validation compares them. With 1, the best chain runs alone |
| `merge` | `false` | Give the `top_k` chains side by side to one model, in place of comparing them |
| `n_components` | 10 | The principal components of the measures |
| `weights` | `centroid` 0.4, `covariance` 0.3, `spread` 0.2, `evr` 0.1 | The part of each measure in the rank |

The candidates have short names too, such as `"snv"`, and `"snv>d1"` is a chain:

| Name | Step of Methods |
| --- | --- |
| `snv`, `rsnv`, `msc`, `emsc`, `area_norm` | `SNV`, `RNV`, `MSC`, `EMSC`, `AreaNormalization` |
| `detrend`, `d1`, `d2`, `haar` | `Detrend`, `FirstDerivative`, `SecondDerivative`, `Haar` |
| `savgol`, `savgol_15` | `SavitzkyGolay` of order 3 on 11 or 15 points |
| `savgol_d1`, `savgol_d2`, `savgol15_d1` | The first or second derivative of `savgol`, and the first of `savgol_15` |
| `gaussian`, `gaussian2` | The first and the second derivative of `Gaussian(sigma=2)` |
| `identity` | No step |

No step at all is always one of the candidates. A chain that ranks after it takes the instruments
further apart and is not used. When no step ranks first, the model reads the raw spectra.

## How the choice is made

1. Each candidate learns from the spectra of the training rows and transforms the two sets.
2. nirs4all-methods measures the two sets (`utilities.transfer_metrics`): the distance between
   their centers, the likeness of their covariances, the distance between their spreads, and the
   part of the variance that the first components keep.
3. The rank compares these measures with those of the raw spectra.

With several sources, the candidates change each source alone. The comparison reads the sources that
reach a model: one that a later `merge` leaves out has no part in it.

This ranking is made once, before the folds. It sees the spectra of every training row, so the
cross-validation score does not include its uncertainty. The folds then compare up to three
chains (`top_k`) with their prediction errors: the measures never see the target, and can prefer
steps that remove what it needs. The raw spectra do not go to this comparison unless they rank
first: the folds hold rows of the first instrument alone, which raw spectra often fit best.

The model keeps the chosen steps. A prediction or a retraining on new rows does not choose again.
The lines `auto_transfer_preproc` of `result.choices` have the chosen chains, the chains from the best one, and the score and the
measures of each chain in the same order.

## What is refused

- a candidate that needs the target, such as OSC: the choice reads no target;
- a candidate of your list that fails, or that gives a value that is not finite. A default candidate
  that needs more columns is left out with a warning;
- a dataset without test rows;
- an option of version 1.6, such as `run_stage2`. The message gives the new word, and {doc}`/migration/python_1_6` has the table;
- the step inside a branch or a generator, or after a step that is not a plain transformer.

## Common mistakes

- Reporting the score of the same test rows as an independent measurement of the transfer. Their
  spectra took part in the choice.
- Taking close spectra for a proof of good predictions. Measure the error on reference values of the
  second instrument.

The example
[D01 transfer analysis](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/04_transfer_learning/D01_transfer_analysis.py)
runs the choice. Continue with {doc}`/user_guide/deployment/retrain_transfer` for a complete protocol.

# Datasets

Every pipeline operates on a **SpectroDataset** -- the core data container in
nirs4all. It holds feature matrices, target values, metadata, and fold
assignments in a single, self-describing object.

---

## What Is a SpectroDataset?

At its simplest, a SpectroDataset is a bundle of arrays and indices:

| Component    | Description                                           |
|------------- |-------------------------------------------------------|
| **X**        | Feature matrix -- spectral data (samples x features)  |
| **y**        | Target vector -- the values you want to predict       |
| **metadata** | Sample-level information (IDs, groups, dates, etc.)   |
| **folds**    | Your own cross-validation folds, when you give some (`set_folds`) |

Think of it as a table that knows about spectroscopy: it holds signal types,
wavelength headers and sample identity.

```
SpectroDataset
  |-- X:  (200, 1050)   200 samples, 1050 wavelengths
  |-- y:  (200, 1)       200 target values
  |-- metadata:          sample IDs, site labels, dates
  |-- folds:             none: the splitter of the recipe makes them
```

---

## Inspect rows before training

```python
import numpy as np
import pandas as pd
from nirs4all.data import SpectroDataset

data = SpectroDataset("leaves")
data.add_samples(np.arange(12).reshape(4, 3), headers=[900, 910, 920], header_unit="nm")
data.add_targets([1.2, 1.2, 3.2, 3.2])
data.add_metadata(pd.DataFrame({"plant": ["p", "p", "q", "q"], "day": [1, 2, 1, 2]}))
data.set_repetition("plant")
data.set_tag("checked", [2, 3], True)
which = {"partition": "train", "checked": True, "day": ">=2"}
print(data.rows(which))  # position 3, sample 3
X, y, table = data.x(which), data.y(which), data.metadata(which)
```

`rows` returns a pandas table of zero-based positions, sample ids, partitions, origins and
augmentation names. Conditions must all hold. A list gives alternatives and `"1..3"` includes both
ends. Copies follow the selected originals and share their targets and metadata.
Pass `include_augmented=False` to omit them. Use `x_rows([3, 1])` to request ids in that order.

Use `add_metadata_column` or `update_metadata` to change the table. Tags stay local to the dataset.
`set_repetition` keeps scans together in folds, `set_groups` names a grouping column,
`set_aggregate` joins predictions for scoring and `set_independent_unit_ids` names the units
that count once in scores. Check the source with `signal_type()`, `wavelengths_nm()` or
`wavelengths_cm1()`. Use `set_signal_type` and `set_header_unit` to declare what the numbers mean.
Pass the dataset directly to `nirs4all.run`.

## Partitions

Data is organised into three partitions:

| Partition | Purpose                                           |
|-----------|---------------------------------------------------|
| **train** | Used for cross-validation (split into folds)      |
| **test**  | Held-out data for final evaluation                |
| **val**   | Given for model selection or drawn from train  |

The **test** partition is never used during model selection or training. It is
evaluated once after refit to produce the final performance score (RMSEP in
chemometrics terminology).

With explicit **val** rows, those rows choose the variant. With cross-validation,
the splitter takes a different validation set from **train** in each fold.

:::{note}
If you provide only training data (no test split), nirs4all still runs
cross-validation. You will get RMSECV but no RMSEP.
:::

---

## Loading Data

nirs4all accepts many input formats. You do not need to build a
SpectroDataset by hand -- the library creates one for you:

| Input                     | Example                                       |
|---------------------------|-----------------------------------------------|
| Folder path               | `"sample_data/regression_2"`                  |
| YAML or JSON file         | `"sample_data/regression.yaml"`               |
| NumPy arrays              | `(X, y)` or `X` alone                        |
| Dictionary                | `{"X": X, "y": y, "metadata": meta}`         |
| SpectroDataset instance   | A pre-built dataset object                    |
| DatasetConfigs object     | Full configuration with loader settings       |

```python
import nirs4all

# Simplest: point at a folder
result = nirs4all.run(pipeline=pipeline, dataset="sample_data/regression_2")

# Files without a header line: a YAML file names the folder and says so
result = nirs4all.run(pipeline=pipeline, dataset="sample_data/regression.yaml")

# From arrays
result = nirs4all.run(pipeline=pipeline, dataset=(X, y))
```

Folder-based loading auto-detects file formats (CSV, Parquet, Excel, NumPy,
MATLAB) and infers which files contain features, targets, and metadata. See
{doc}`/user_guide/data/loading_data` for details.

---

## Multi-Source Data

A dataset can hold more than one feature source. This is common when you
combine data from different instruments or different measurement types:

```
Source 0: NIR spectra        (200, 1050)
Source 1: chemical markers   (200, 20)
```

Each source can have:
- A different number of features (1050 wavelengths vs. 20 markers).
- Different wavelength headers or column names.
- An independent preprocessing in the recipe.

Sources share the same samples and the same target vector. You can process
them separately (using source-specific branches) and merge the results before
the model step, or feed them into a multi-input model.

See {doc}`/user_guide/pipelines/multi_source` for pipeline patterns with
multi-source datasets.

---

## Signal Types

Spectral data comes in several physical representations. nirs4all tracks the
signal type of each source so that transforms and conversions behave
correctly:

| Signal type     | Description                                         |
|-----------------|-----------------------------------------------------|
| Absorbance      | Most common for NIRS. Related to concentration via Beer-Lambert law. |
| Reflectance     | Raw reflectance (0 to 1 or 0 to 100%).              |
| Transmittance   | Fraction of light transmitted through the sample.    |
| Log(1/R)        | Logarithmic reflectance, approximation of absorbance.|

Signal type can be **auto-detected** based on value ranges and distribution,
or **set manually**:

```python
# Auto-detection
signal_type, confidence, reason = dataset.detect_signal_type(src=0)

# Manual override
dataset.set_signal_type("absorbance", src=0, forced=True)
```

To convert reflectance to absorbance, add `n4m.roles.ToAbsorbance()` as a
pipeline step.

See {doc}`/user_guide/data/signal_types` for detection logic and conversion
details.

---

## Repetitions

In NIRS, it is common to measure the same physical sample multiple times.
These repeated measurements must be kept together during cross-validation --
otherwise the model can see repetitions of a sample in both the training and
validation folds, which causes data leakage and optimistic scores.

SpectroDataset handles this through a **repetition column**:

```python
dataset.set_repetition("Sample_ID")
```

Once set:
- Splitters group all repetitions of a sample into the same fold.
- Predictions can be aggregated at the sample level (mean, median, or vote).

:::{warning}
Without repetition-aware splitting, a dataset with 50 soil samples measured 3
times each (150 spectra) would allow the same soil sample to appear in both
train and val. This leads to optimistic evaluation because the model partly
memorises individual samples.
:::

See {doc}`/user_guide/data/aggregation` for aggregation methods and outlier
handling.

---

## Key Properties

Once a SpectroDataset is loaded, it exposes several useful readers:

| Reader               | Returns                                      |
|----------------------|----------------------------------------------|
| `dataset.x()`       | Spectra, one row for each sample             |
| `dataset.y()`       | Targets, one column for each target          |
| `dataset.num_samples` | Number of samples                          |
| `dataset.num_features` | Number of columns, or those of each source |
| `dataset.task_type` | `REGRESSION`, `BINARY_CLASSIFICATION`, or `MULTICLASS_CLASSIFICATION` |
| `dataset.signal_type()` | Signal type of a given source            |
| `dataset.repetition_stats` | Repetition group statistics            |

---

## Next Steps

- {doc}`pipelines` -- understand the steps that operate on datasets.
- {doc}`cross_validation` -- learn how folds are created from the train
  partition.
- {doc}`/user_guide/data/loading_data` -- complete loading reference.
- {doc}`/user_guide/data/signal_types` -- signal detection and conversion.

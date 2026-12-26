# Loading Data

This guide covers how to load spectral data into NIRS4ALL using `DatasetConfigs`.

## Overview

NIRS4ALL loads data through `DatasetConfigs`, which handles:
- Multiple file formats (CSV, Excel, MATLAB, NumPy, Parquet)
- Automatic file detection in folders
- Multi-source datasets (e.g., NIR + markers)
- Training, validation, and test partitions
- Metadata handling

## Quick Start

### From a Folder

The simplest approach - NIRS4ALL auto-detects your data files:

```python
from nirs4all.data import DatasetConfigs

# Auto-detect files in folder
dataset = DatasetConfigs("path/to/data/")
```

Expected folder structure:
```
data/
├── train_x.csv      # Training features (spectra)
├── train_y.csv      # Training targets
├── train_m.csv      # Training metadata (optional)
├── test_x.csv       # Test features (optional)
├── test_y.csv       # Test targets (optional)
└── test_m.csv       # Test metadata (optional)
```

The first line of each file is read as column names. If your files have no header
line, write a small YAML file that names the folder and says so:

```yaml
folder: path/to/data
global_params:
  has_header: false
```

Then give this file in place of the folder: `DatasetConfigs("path/to/data.yaml")`.
Without a file, write
`DatasetConfigs({"folder": "path/to/data", "global_params": {"has_header": False}})`.
A relative `folder` starts from the directory where you run Python.

### From a Single File

Name the target when one file holds the spectra and the target:

```python
dataset = DatasetConfigs({
    "train_x": "data.csv",
    "global_params": {"target_column": "protein"}
})
```

The target is not a feature. A name that the file does not hold is refused.
NumPy and MATLAB arrays have no column names, so the option has no effect on
them and gives a warning.

:::{warning}
`DatasetConfigs("data.csv")` does not find the target in the last column. It
loads that column as one more feature, and the dataset has no target.
:::

### From Explicit Files

Full control over file paths:

```python
dataset = DatasetConfigs({
    "train_x": "spectra_train.csv",
    "train_y": "targets_train.csv",
    "test_x": "spectra_test.csv",
    "test_y": "targets_test.csv"
})
```

## Declare a Validation Holdout

Use `val_x` and `val_y` to set aside a labeled validation partition. Named
configurations also accept `validation_x` and `validation_y` as aliases.
For a combined validation file, specify `val_x` and the target columns in
`val_y_filter`. Supply nonempty training and validation rows with aligned
targets, and keep the partitions disjoint. Use a separate `test_x` and
`test_y` pair when you want independent test scores.

What the validation rows do depends on the recipe:

| Recipe | With `test_x` | Without `test_x` |
|--------|---------------|------------------|
| No splitter | They choose the model and give `cv_best_score` | The same, and there is no test score |
| With a splitter | Not used, with a warning | They give `final_score`, like test rows |

When the validation rows choose, DAG-ML uses them as one fixed holdout. Candidate
models and fitted preprocessing see only training rows. Selection compares
the validation scores, then the final refit, when requested, uses the training
rows again. It leaves validation out of training. The retained test partition
evaluates the fitted predictor. Its targets never decide the winner and never
substitute for missing validation targets. Use `refit=False` for holdout
measurements without a final refit.

```python
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import Ridge

import nirs4all

rng = np.random.default_rng(42)
X = rng.normal(size=(36, 4)).astype(np.float32)
y = 1.25 + 2.0 * X[:, 0] - 0.6 * X[:, 1] + rng.normal(0, 0.05, size=36)
data = {
    "train_x": X[:24], "train_y": y[:24],
    "validation_x": X[24:30], "validation_y": y[24:30],
    "test_x": X[30:], "test_y": y[30:],
}
pipeline = [{"model": Ridge, "_grid_": {"alpha": [1.0, 100.0]}}]

with (
    TemporaryDirectory() as workspace,
    nirs4all.run(pipeline, data, workspace_path=workspace, verbose=0) as result,
):
    validation_rmse = result.cv_best_score
    (test,) = result.predictions.filter_predictions(partition="test", fold_id="final")

model = Ridge(alpha=1.0).fit(X[:24], y[:24])
expected_rmse = np.sqrt(np.mean((model.predict(X[24:30]) - y[24:30]) ** 2))
np.testing.assert_allclose(validation_rmse, expected_rmse, atol=2e-6, rtol=0)
np.testing.assert_allclose(np.ravel(test["y_pred"]), model.predict(X[30:]), atol=2e-6, rtol=0)
print(f"Validation RMSE: {validation_rmse:.4f}")
```

With a NumPy tuple, use the canonical partition key `val`, for example
`(X, y, {"train": 24, "val": list(range(24, 30))})`. Once you specify
`val`, unassigned rows do not become test rows. Add
`"test": list(range(30, 36))` to retain that suffix explicitly. The
train-only selector `{"train": 24}` still infers a test suffix when there is
no validation declaration.

Omit outer splitters such as `KFold` when you supply declared validation.
Use this profile with a fixed set of observations and train-scoped
preprocessing. Repetition-aware grouped execution, branch/merge,
augmentation and exclusion are outside this profile. Stacking and residual
models require independent inner folds and are refused on this route.
`val_group` supplies row metadata and does not create a grouped splitter.

## Supported Formats

| Format | Extensions | Notes |
|--------|-----------|-------|
| CSV | `.csv` | Most common; configurable delimiter |
| Excel | `.xlsx` | The first sheet, or the one that `sheet_name` names. Save an old `.xls` file as `.xlsx` |
| MATLAB | `.mat` | Name the array with `variable` when the file holds several. Save with `-v7`: files of version 7.3 are refused |
| NumPy | `.npy`, `.npz` | Name the array with `key` when an `.npz` file holds several |
| Parquet | `.parquet` | Columnar format, efficient for large data |
| Compressed | `.csv.gz`, `.zip` | Name the file with `member` when a `.zip` holds several |

The paths in a JSON or YAML configuration are relative to that file. The paths in a Python
dictionary are relative to the working directory.

### CSV Configuration

By default, a CSV file has `;` between the columns, `.` as decimal point and a first
row of column names. These settings are not detected. Declare what your file uses,
in `train_x_params` for one file or in `global_params` for all files:

```python
dataset = DatasetConfigs({
    "train_x": "spectra.csv",
    "train_x_params": {
        "delimiter": ";",           # Column separator
        "decimal_separator": ",",   # Decimal point
        "has_header": True,         # First row is header
        "na_policy": "remove_sample"  # Drop rows with a missing value
    }
})

# For a folder
dataset = DatasetConfigs({
    "folder": "path/to/data/",
    "global_params": {"delimiter": ";", "decimal_separator": ","}
})
```

A file that does not fit these settings is refused, and the message says what to declare:

- `splits consistently on ","`: declare `"delimiter": ","`;
- `text among the spectra` with a cell such as `5,1`: declare `"decimal_separator": ","`.
  A column of sample names among the spectra gives the same message. Move it to a metadata file.

### Excel Configuration

```python
dataset = DatasetConfigs({
    "train_x": "data.xlsx",
    "train_x_params": {
        "sheet_name": "Spectra",    # Specific sheet
        "header": 0                 # Header row index
    }
})
```

## File Keys Reference

| Key | Description |
|-----|-------------|
| `train_x` | Training features (spectra) |
| `train_y` | Training targets |
| `train_m` | Training metadata |
| `val_x` | Features for the declared validation holdout |
| `val_y` | Measured validation targets |
| `val_group` | Validation metadata |
| `test_x` | Test features |
| `test_y` | Test targets |
| `test_m` | Test metadata |
| `*_params` | Parameters for corresponding file (e.g., `train_x_params`) |
| `global_params` | Parameters applied to all files |

## Wavelength Headers

NIRS4ALL understands wavelength information from column headers:

```python
dataset = DatasetConfigs({
    "train_x": "spectra.csv",
    "train_x_params": {
        "header_unit": "nm"        # Headers are wavelengths in nm
        # Options: "nm", "cm-1", "none", "text", "index"
    }
})
```

| `header_unit` | Description | Example Headers |
|---------------|-------------|-----------------|
| `"nm"` | Wavelengths in nanometers | `900, 902, 904, ...` |
| `"cm-1"` | Wavenumbers in cm⁻¹ | `4000, 3998, 3996, ...` |
| `"none"` | The column names have no unit. Declare `has_header: false` when there is no header row | - |
| `"text"` | Text labels (ignored) | `V1, V2, V3, ...` |
| `"index"` | Numeric indices | `1, 2, 3, ...` |

### Bands of Several Files

The training data sets the bands. The names of the columns are compared for the
train, validation and test files, and for each source:

| Column names of the test or validation file | Result |
|--------------------------------|--------|
| The training bands, in any order or among other bands. `1000` and `1000.0` are one name | The training bands are read by name |
| Plain numbers in the same `header_unit`, half a band step or more from the training band | Refused: these are other bands |
| Other names: rounded numbers, `X1000`, `1000 nm`, `V1, V2, V3`, or another `header_unit` | Read by column position, with a warning. Check the columns yourself |
| No names on one side | Read by column position |

The new data of a trained model follow the same rule in `predict`, `explain`, `calibrate`,
`robustness`, `retrain(mode="transfer")` and the `score_data` and `winner` of a search. Core
applies it, in every language, and it differs in four points:

- A warning counts and names the columns that the training data does not have. They are left out.
- A file in nm is refused by a model in cm⁻¹. With the same numbers in both, one of the units is
  wrong: the file is read, with a warning. Training files without `header_unit` are in cm⁻¹.
- Text names that differ, such as `a, b` and `c, d`, are refused.
- An array has no names: it is read by position and needs the number of columns of the training,
  without the bands that `"remove_feature"` removed. A warning says that the bands cannot be checked.

nm and cm⁻¹ are not converted. If a file has no row of band names, declare
`has_header: false`: otherwise its first sample is read as names.

## Signal Type

Specify the type of spectral signal for proper handling:

```python
dataset = DatasetConfigs({
    "train_x": "spectra.csv",
    "train_x_params": {
        "signal_type": "reflectance"
    }
})

# Or as constructor parameter
dataset = DatasetConfigs("spectra.csv", signal_type="reflectance")
```

| Signal Type | Description |
|-------------|-------------|
| `"absorbance"` | -log₁₀(R) |
| `"reflectance"` | Raw reflectance (0-1) |
| `"reflectance%"` | Reflectance as percentage (0-100) |
| `"transmittance"` | Raw transmittance (0-1) |
| `"transmittance%"` | Transmittance as percentage |
| `"auto"` | Automatic detection (default) |

## Task Type

The model decides the task of a run:

| Model | Learns | Default metric |
| --- | --- | --- |
| Regressor | The target values as measured | RMSE |
| Classifier | The class labels | Balanced accuracy |
| Classifier after bins in `y_processing` | The bins of the measured values | Balanced accuracy |
| Network or AutoGluon | The task of the dataset | From that task |

On two classes, `{"model": {"_or_": [PLSRegression(3), LogisticRegression()]}}`
compares both models by balanced accuracy. The regressor learns 0 and 1 and
predicts the nearest class, as PLS-DA does. On three classes or more, use a
classifier such as `roles.PLSDA`.

The dataset has a task of its own. By default, it is a classification when the
targets are text, whole numbers with 2 to 100 distinct values, or a few distinct
decimals between 0 and 1. It is a regression otherwise. A regressor on whole numbers, such as a moisture of 28, 29 or 31 %,
still learns these values. For a network or AutoGluon on such targets, declare
the regression. Declare it also for a multimodal dataset whose test rows hold a
value that no training row has.

A regressor also reads numbers written as text, such as `"28.5"`. A cell that is
no number, such as `<LOD`, `n.d.` or `1,234.5`, is then a
[missing target](#handle-missing-values), and a warning names it. When the whole
column is written as `1,234.5` or `1234,5`, a regression refuses it. A classifier
keeps text as labels.

Declare the task of the dataset:

```python
# Force regression
dataset = DatasetConfigs("data/", task_type="regression")

# Force classification
dataset = DatasetConfigs("data/", task_type="binary_classification")

# Valid options:
# - "auto" (default)
# - "regression"
# - "binary_classification"
# - "multiclass_classification"
```

## Multi-Source Datasets

Combine multiple data sources (e.g., NIR spectra + chemical markers):

```python
dataset = DatasetConfigs({
    "train_x": ["nir_spectra.csv", "markers.csv"],
    "train_y": "targets.csv",
    "train_x_params": [
        {"header_unit": "nm", "signal_type": "reflectance"},
        {"header_unit": "text"}  # Markers have text headers
    ]
})
```

### Processing Multi-Source Data

Use a `by_source` branch to apply different preprocessing to each source. The
sources are named `source_0`, `source_1`, … in the order of the list:

```python
pipeline = [
    KFold(n_splits=5),  # This branch needs a splitter
    {"branch": {"by_source": True, "steps": {
        "source_0": [roles.SNV(), FirstDerivative()],  # NIR source
        "source_1": [StandardScaler()],                            # Markers source
    }}},
    {"merge": {"sources": "concat"}},  # Combine sources
    {"model": PLSRegression(n_components=10)}
]
```

## Declare Observation and Specimen IDs with IO

Use `DatasetConfigs.from_io(spec)` with `nirs4all-io>=0.8.0,<0.9`.
In a dense table, declare the metadata columns in `sample_index`.

- `key` names the specimen ID when `by` is `"id"`. A specimen can occur on
  several rows.
- `observation_id` names the ID used for each row in DAG-ML and in saved
  predictions. If omitted, a specimen ID with several rows keeps these rows
  together. A specimen ID that is unique per row becomes the row ID when it has
  only letters without accents, digits, `_`, `.` and `-`. Otherwise the row IDs
  are generated, and the metadata keep the names.
- `group_id` names a group, such as a batch ID. Every splitter keeps the rows
  of a group in one fold. If groups are in both the training and the test data,
  a warning gives their number.
  `repetition_id` names optional scan metadata. Scan numbers can repeat
  across specimens.

Set `repetition="specimen"` to keep scans of the same specimen together and
reject specimens shared by the declared training and test partitions. For a one-to-one
metadata join, use the unique observation column as the join key. `from_io` accepts the
other names of this key that `DatasetConfigs` accepts, such as `repetition_column`.

The CSV reader can infer digit-only values such as `1` or `10` as integers
even in declared ID columns. In the example below, Parquet string columns
keep `"001"` distinct from `"1"` and preserve the original spelling. This
example uses one dense feature source and a separate test partition.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from nirs4all_core import open_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import nirs4all
from nirs4all.data import DatasetConfigs

columns = ["partition", "specimen", "observation", "scan", "batch", "x", "y"]
frame = pd.DataFrame([
    ("train", "001", "0010", "01", "a", 1.0, 12.25),
    ("test", "1", "0101", "01", "c", 12.0, 44.25),
    ("train", "001", "10", "02", "a", 3.0, 12.25),
    ("train", "002", "0020", "01", "b", 6.0, 23.75),
    ("test", "1", "0102", "02", "c", 15.0, 44.25),
    ("train", "002", "0021", "02", "b", 8.0, 23.75),
], columns=columns).astype(dict.fromkeys(columns[:5], "string"))

with TemporaryDirectory() as directory:
    source = Path(directory) / "scans.parquet"
    project = Path(directory) / "workspace"
    frame.to_parquet(source, index=False)
    spec = {
        "name": "repeated-scans",
        "task_type": "regression",
        "sources": [{
            "id": "table", "role": "mixed", "input": str(source),
            "columns": [
                {"role": "metadata", "select": columns[:5]},
                {"role": "features", "select": ["x"]},
                {"role": "targets", "select": ["y"]},
            ],
        }],
        "sample_index": {
            "by": "id", "key": "specimen", "observation_id": "observation",
            "group_id": "batch", "repetition_id": "scan",
        },
        "partitions": {
            "by": "column", "column": "partition",
            "train_values": ["train"], "test_values": ["test"],
        },
    }
    dataset = DatasetConfigs.from_io(spec, repetition="specimen")
    pipeline = [{"split": GroupKFold(n_splits=2), "group_by": "batch"}, Ridge()]
    with nirs4all.run(
        pipeline, dataset, workspace_path=project, engine="dag-ml",
        save_artifacts=False, save_charts=False, verbose=0,
    ):
        pass

    with open_workspace(project) as workspace:
        (run,) = workspace.runs()
        (test,) = (
            row for row in workspace.query_predictions(run["run_id"])
            if row["partition"] == "test" and row["fold_id"] == "final"
        )
    assert test["sample_ids"] == ["0101", "0102"]
```

## Sample Aggregation

Aggregate predictions from multiple measurements per sample:

```python
# Aggregate by sample ID column
dataset = DatasetConfigs(
    "data/",
    aggregate="sample_id"      # Metadata column name
)

# Aggregate by target values
dataset = DatasetConfigs(
    "data/",
    aggregate=True             # Group by y values
)

# With custom method
dataset = DatasetConfigs(
    "data/",
    aggregate="sample_id",
    aggregate_method="median",  # "mean", "median", or "vote"
    aggregate_exclude_outliers=True  # Remove outliers before aggregating
)
```

## Multiple Datasets

Run the same pipeline on multiple datasets:

```python
dataset = DatasetConfigs([
    "dataset1/",
    "dataset2/",
    {"train_x": "custom/spectra.csv", "train_y": "custom/targets.csv"}
])

# Results will include predictions for all datasets
result = nirs4all.run(pipeline, dataset)
```

## Using SpectroDataset Directly

For advanced use cases, you can pass `SpectroDataset` instances directly to `nirs4all.run()`:

```python
from nirs4all.data import SpectroDataset
import nirs4all

# Create a SpectroDataset manually
dataset = SpectroDataset(name="my_dataset")
dataset.add_samples(X_train, indexes={"partition": "train"})
dataset.add_targets(y_train)

# Use directly in run()
result = nirs4all.run(pipeline, dataset)
```

### Multiple SpectroDataset Instances

You can also pass a list of `SpectroDataset` instances:

```python
# Multiple SpectroDataset instances
datasets = [dataset1, dataset2, dataset3]
result = nirs4all.run(pipeline, datasets)
```

This is particularly useful when:
- Programmatically creating datasets from different sources
- Chaining multiple pipeline runs with transformed data

## Complete Example

```python
from nirs4all.data import DatasetConfigs
import nirs4all

# Comprehensive configuration
dataset = DatasetConfigs({
    # Training data
    "train_x": "data/train_spectra.csv",
    "train_y": "data/train_targets.csv",
    "train_m": "data/train_metadata.csv",

    # Test data
    "test_x": "data/test_spectra.csv",
    "test_y": "data/test_targets.csv",

    # Training file parameters
    "train_x_params": {
        "header_unit": "nm",
        "signal_type": "reflectance",
        "delimiter": ","
    },

    # Force regression task
    "task_type": "regression"
})

# Run pipeline
result = nirs4all.run(
    pipeline=[
        MinMaxScaler(),
        ShuffleSplit(n_splits=3),
        {"model": PLSRegression(n_components=10)}
    ],
    dataset=dataset,
    verbose=1
)
```

## Common Patterns

### Load with Metadata

```python
dataset = DatasetConfigs({
    "train_x": "spectra.csv",
    "train_y": "targets.csv",
    "train_m": "metadata.csv"  # Sample IDs, dates, groups, etc.
})
```

### Specify Target Column

```python
# When features and target are in the same file
dataset = DatasetConfigs({
    "train_x": "combined_data.csv",
    "global_params": {
        "target_column": "protein"  # Column name for target
    }
})
```

(handle-missing-values)=
### Handle Missing Values

```python
dataset = DatasetConfigs({
    "train_x": "spectra.csv",
    "train_y": "targets.csv",
    "global_params": {
        "na_policy": "remove_sample"  # Drop rows with a missing value
        # Options: "auto", "abort", "remove_sample", "remove_feature", "replace", "ignore"
    }
})
```

`"replace"` fills with `na_fill_config` method `"value"` (default, constant `fill_value`),
`"forward_fill"` or `"backward_fill"` (both within a sample). Methods `"mean"` and `"median"`
are refused, with or without missing values: loading would compute their statistics over the
whole file before the train/test partitions and cross-validation folds exist. Keep missing
values (`"ignore"`) and impute inside a fit-scoped pipeline step instead.

`"remove_feature"` drops the bands with a missing value. The training file decides
which bands remain: the same bands are then dropped from the other files and from the
new data of the trained model. A file with a missing value in a band that the training
data keeps is refused with the name of the band. Remove the band from the training file
too, or use `"remove_sample"`.

`"remove_feature"` and `"replace"` change only the bands. When the spectra file also
holds the target, `train_y_filter` (or `val_y_filter`, `test_y_filter`) counts the
columns of the file, before any band is removed.

Missing targets are loaded losslessly: every policy except `"abort"` (refuse)
and `"remove_sample"` (drop the row everywhere) keeps the sample with a missing
target. Training excludes such a sample from fitting and scoring only, per
selected target, and the refit model predicts it: the run result carries a
`"prediction"` row for these samples and records them in
`result.per_dataset[name]["target_missing"]`.

New samples without reference values can be the test partition: give `test_x` and no
`test_y`. The run trains and refits on the training samples, warns that the test
partition has no targets, and predicts these samples without a test score. Read the
predictions with `result.predictions.filter_predictions(partition="prediction")`. When
only some values are known, write one row for each test sample and leave the unknown ones empty.

An empty text (`""` or blanks) or the text `"nan"` in an array of targets is a missing
target, like an empty cell of a file. It is not a class. A warning gives the number of these rows.

In a regression, a target cell with a text that is no number is a missing target too.
The run finds it after loading, when the model is known: `"abort"` refuses it, and
every other policy, `"remove_sample"` included, leaves its row out of the fits and
scores.

A run warns with the number of rows without a target.
In a CSV file, the words `None`, `NA`, `N/A` and `null` are read as empty cells.
When one of them is the name of a class, set `train_y_params` and `test_y_params` to
`{"keep_default_na": False, "na_values": [""]}`.

## Troubleshooting

### File Not Found

```python
# Use absolute paths if relative paths fail
import os
path = os.path.abspath("data/spectra.csv")
dataset = DatasetConfigs(path)
```

### Wrong Delimiter

```python
# Check file manually, then specify
dataset = DatasetConfigs({
    "train_x": "spectra.csv",
    "train_x_params": {"delimiter": "\t"}  # Tab-separated
})
```

### Header Issues

```python
# No header row
dataset = DatasetConfigs({
    "train_x": "spectra.csv",
    "train_x_params": {"has_header": False}
})

# Column names that are no wavelengths
dataset = DatasetConfigs({
    "train_x": "spectra.csv",
    "train_x_params": {"header_unit": "none", "has_header": True}
})
```

## See Also

- {doc}`/concepts/datasets` - Understanding SpectroDataset
- {doc}`/reference/configuration` - Full DatasetConfigs specification
- {doc}`sample_filtering` - Filter samples during loading
- {doc}`aggregation` - Aggregate multiple measurements

```{seealso}
**Related Examples:**
- [U01: Flexible Inputs](../../../examples/user/02_data_handling/U01_flexible_inputs.py) - All data input formats and options
- [U02: Multi-Datasets](../../../examples/user/02_data_handling/U02_multi_datasets.py) - Analyze multiple datasets in one run
```

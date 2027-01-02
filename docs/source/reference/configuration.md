# Configuration Reference

This page provides the complete specification for pipeline and dataset configuration.

## Pipeline Configuration

The pipeline definition specifies the processing steps: preprocessing, cross-validation, and models.

### Usage

Pipeline definitions are passed directly to `nirs4all.run()` as a list, dict, or path to a YAML/JSON file.

#### List of Steps (Recommended)

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit

result = nirs4all.run(pipeline=[
    MinMaxScaler(),
    ShuffleSplit(n_splits=3, random_state=42),
    {"model": PLSRegression(n_components=10)}
], dataset="data/", name="MyPipeline")
```

#### Dictionary with Pipeline Key

```python
pipeline = {
    "pipeline": [
        MinMaxScaler(),
        ShuffleSplit(n_splits=3, random_state=42),
        {"model": PLSRegression(n_components=10)}
    ]
}

result = nirs4all.run(pipeline=pipeline, dataset="data/", name="MyPipeline")
```

#### YAML File Path

```python
result = nirs4all.run(pipeline="config/pipeline.yaml", dataset="data/", name="MyPipeline")
```

**pipeline.yaml:**
```yaml
pipeline:
  - class: sklearn.preprocessing.MinMaxScaler
  - class: sklearn.model_selection.ShuffleSplit
    params:
      n_splits: 3
  - model:
      class: sklearn.cross_decomposition.PLSRegression
      params:
        n_components: 10
```

#### JSON File Path

```python
result = nirs4all.run(pipeline="config/pipeline.json", dataset="data/", name="MyPipeline")
```

### Step Serialization

Steps are serialized to a canonical format:

| Input | Serialized Form |
|-------|-----------------|
| `MinMaxScaler()` | `{"class": "sklearn.preprocessing.MinMaxScaler"}` |
| `PLSRegression(n_components=10)` | `{"class": "...", "params": {"n_components": 10}}` |
| `{"model": PLSRegression()}` | `{"model": {"class": "..."}}` |

---

## DatasetConfigs

`DatasetConfigs` defines how to load and configure datasets.

### Constructor

```python
from nirs4all.data import DatasetConfigs

dataset = DatasetConfigs(
    configurations,              # Path(s) or configuration dict(s)
    task_type="auto",            # Force task type
    signal_type=None,            # Override signal type
    repetition=None,             # Metadata column that names the physical sample
    aggregate=None,              # Aggregation column or True
    aggregate_method=None,       # Aggregation method
    aggregate_exclude_outliers=None  # Exclude outliers before aggregation
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `configurations` | str, dict, list | *required* | Path, config dict, or list of either |
| `task_type` | str, list | `"auto"` | Task type per dataset |
| `signal_type` | str, list | `None` | Signal type override |
| `repetition` | str, list | `None` | Metadata column of the physical sample. Its scans stay in one fold |
| `aggregate` | str, bool, list | `None` | Aggregation setting |
| `aggregate_method` | str, list | `None` | Method: "mean", "median", "vote" |
| `aggregate_exclude_outliers` | bool, list | `None` | Leave out outliers by the modified z-score (limit 3.5) |

### Configuration Dictionary Keys

#### Data File Keys

| Key | Description | Example |
|-----|-------------|---------|
| `train_x` | Training features | `"spectra_train.csv"` |
| `train_y` | Training targets | `"targets_train.csv"` |
| `train_m` | Training metadata | `"metadata_train.csv"` |
| `test_x` | Test features | `"spectra_test.csv"` |
| `test_y` | Test targets | `"targets_test.csv"` |
| `test_m` | Test metadata | `"metadata_test.csv"` |

#### Parameter Keys

| Key | Description |
|-----|-------------|
| `train_x_params` | Parameters for `train_x` file |
| `train_y_params` | Parameters for `train_y` file |
| `test_x_params` | Parameters for `test_x` file |
| `global_params` | Parameters applied to all files |

#### File Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `delimiter` | str | `";"` | Column separator |
| `decimal_separator` | str | `"."` | Decimal point character |
| `has_header` | bool | `True` | First row is header |
| `header_unit` | str | `None` | Unit of the column names, `"nm"` or `"cm-1"`. It is not detected: a step that needs it asks for it |
| `signal_type` | str | `"auto"` | Spectral signal type |
| `na_policy` | str | `"auto"` | Missing value handling |
| `target_column` | str | `None` | Target column name (combined files) |
| `sheet_name` | str | first sheet | Excel sheet name |
| `key` | str | the only array | Array name in an `.npz` file. Required when it holds several |
| `variable` | str | the only array | Variable name in a `.mat` file. Required when it holds several |
| `member` | str | the only data file | File name in a `.zip`. Required when it holds several |
| `password` | str | `None` | Password of a `.zip` file with the ZipCrypto protection. AES is refused |
| `encoding` | str | `"utf-8"` | Encoding of a text file, such as `"cp1252"` or `"utf-16-le"`. A file in UTF-16 with a byte order mark needs nothing |
| `skiprows` | int or list | `0` | Number of lines above the table, or the positions from 0 of the lines to leave out |
| `skipfooter` | int | `0` | Number of lines to leave out at the end |
| `nrows` | int | all | Number of rows to read |
| `usecols` | list or str | all | Names or positions of the columns. For a worksheet, also letters: `"A:C,E"` |
| `names` | list | the header | Names of all the columns. Declare `has_header` too |
| `comment` | str | `None` | Text files: the character that starts a comment |
| `thousands` | str | `None` | Text files: the mark in `1,234.5` |
| `on_bad_lines` | str | `"error"` | Text files: `"warn"` or `"skip"` leaves out the rows with too many fields |
| `columns`, `filters` | list | all | Parquet: the columns, and the rows as `[["site", "==", "A"]]` |

#### Header Unit Options

| Value | Description |
|-------|-------------|
| `"nm"` | Wavelengths in nanometers |
| `"cm-1"` | Wavenumbers in cm⁻¹ |
| `"none"` | The column names have no unit |
| `"text"` | Text labels (ignored) |
| `"index"` | Numeric indices |

#### Signal Type Options

| Value | Description |
|-------|-------------|
| `"absorbance"` | Absorbance values |
| `"reflectance"` | Reflectance 0-1 |
| `"reflectance%"` | Reflectance 0-100 |
| `"transmittance"` | Transmittance 0-1 |
| `"transmittance%"` | Transmittance 0-100 |
| `"auto"` | Automatic detection |

#### NA Policy Options

| Value | Description |
|-------|-------------|
| `"auto"` | Same as `"abort"` |
| `"abort"` | Stop with an error on a missing value |
| `"remove_sample"` | Drop the rows with a missing value |
| `"remove_feature"` | Drop the bands with a missing value |
| `"replace"` | Fill as `na_fill_config` says, with 0 by default |
| `"ignore"` | Keep the missing values for a later step |

See {ref}`handle-missing-values` for the details.

### Task Type Options

| Value | Description |
|-------|-------------|
| `"auto"` | Auto-detect from targets |
| `"regression"` | Continuous target prediction |
| `"binary_classification"` | Two-class classification |
| `"multiclass_classification"` | Multi-class classification |

### Configuration Examples

#### Simple Path

```python
dataset = DatasetConfigs("path/to/data/")
```

#### Explicit Files

```python
dataset = DatasetConfigs({
    "train_x": "spectra_train.csv",
    "train_y": "targets_train.csv",
    "test_x": "spectra_test.csv",
    "test_y": "targets_test.csv"
})
```

#### With Parameters

```python
dataset = DatasetConfigs({
    "train_x": "spectra.csv",
    "train_y": "targets.csv",
    "train_x_params": {
        "header_unit": "nm",
        "signal_type": "reflectance",
        "delimiter": ";"
    },
    "train_y_params": {
        "has_header": True
    }
})
```

#### Multi-Source Dataset

```python
dataset = DatasetConfigs({
    "train_x": ["nir_spectra.csv", "markers.csv"],
    "train_y": "targets.csv",
    "train_x_params": [
        {"header_unit": "nm", "signal_type": "reflectance"},
        {"header_unit": "text"}
    ]
})
```

#### Multiple Datasets

```python
dataset = DatasetConfigs([
    "dataset1/",
    "dataset2/",
    {"train_x": "custom/spectra.csv", "train_y": "custom/targets.csv"}
])
```

### Using SpectroDataset Directly

For advanced use cases, `nirs4all.run()` also accepts `SpectroDataset` instances directly, bypassing `DatasetConfigs`:

```python
from nirs4all.data import SpectroDataset
import nirs4all

# Single SpectroDataset
result = nirs4all.run(pipeline, my_spectro_dataset)

# Multiple SpectroDataset instances (multi-dataset run)
result = nirs4all.run(pipeline, [dataset1, dataset2, dataset3])
```

This is useful when:
- Programmatically constructing datasets
- Chaining pipeline runs with transformed data

#### With Aggregation

```python
dataset = DatasetConfigs(
    "path/to/data/",
    aggregate="sample_id",           # Column name in metadata
    aggregate_method="mean",         # "mean", "median", or "vote"
    aggregate_exclude_outliers=True  # Remove outliers before aggregating
)
```

### Accessing Dataset Data

```python
dataset = DatasetConfigs("path/to/data/")

# Iterate over datasets
for ds in dataset.iter_datasets():
    print(f"Dataset: {ds.name}")
    print(f"  Samples: {ds.num_samples}")
    print(f"  Features: {ds.num_features}")
    print(f"  Task: {ds.task_type}")

# Get specific dataset by index
ds = dataset.get_dataset_at(0)

# Get all datasets as list
all_datasets = dataset.get_datasets()
```

---

## Complete Examples

### Full Pipeline Configuration

```python
import nirs4all
from nirs4all.data import DatasetConfigs
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from n4m import roles

# Pipeline definition

# Dataset configuration
dataset = DatasetConfigs({
    "train_x": "data/spectra.csv",
    "train_y": "data/protein.csv",
    "train_m": "data/samples.csv",
    "train_x_params": {
        "header_unit": "nm",
        "signal_type": "reflectance",
        "delimiter": ","
    }
}, task_type="regression", aggregate="sample_id")

# Run
result = nirs4all.run(
    pipeline=[
        roles.SNV(),
        MinMaxScaler(),
        {"y_processing": MinMaxScaler()},
        ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
        {"model": PLSRegression(n_components=10)}
    ],
    dataset=dataset,
    name="ProductionPipeline",
    verbose=1,
    save_artifacts=True,
)
```

### YAML Configuration File

**pipeline.yaml:**
```yaml
pipeline:
  # Preprocessing
  - class: n4m:preprocessing.scatter.snv

  - class: sklearn.preprocessing.MinMaxScaler

  # Target scaling
  - y_processing:
      class: sklearn.preprocessing.MinMaxScaler

  # Cross-validation
  - class: sklearn.model_selection.ShuffleSplit
    params:
      n_splits: 5
      test_size: 0.25
      random_state: 42

  # Model
  - model:
      class: sklearn.cross_decomposition.PLSRegression
      params:
        n_components: 10
```

**dataset.yaml:**
```yaml
train_x: data/spectra.csv
train_y: data/targets.csv
train_x_params:
  header_unit: nm
  signal_type: reflectance
  delimiter: ","
task_type: regression
```

**Python usage:**
```python
import nirs4all
from nirs4all.data import DatasetConfigs

dataset = DatasetConfigs("config/dataset.yaml")

result = nirs4all.run(
    pipeline="config/pipeline.yaml",
    dataset=dataset,
    name="YAMLPipeline",
    verbose=1,
)
```

## See Also

- {doc}`/reference/pipeline_syntax` - Complete pipeline syntax reference
- {doc}`/reference/generator_keywords` - Generator syntax (`_or_`, `_range_`)
- {doc}`/user_guide/data/loading_data` - Data loading guide
- {doc}`/concepts/index` - Core concepts overview

# Data Handling Examples

This section covers all the ways to load, configure, and work with data in NIRS4ALL. From simple numpy arrays to complex multi-source datasets, you'll learn the flexible input options available.

```{contents} On this page
:local:
:depth: 2
```

## Overview

| Example | Topic | Difficulty | Duration |
|---------|-------|------------|----------|
| [U01](#u01-flexible-inputs) | Flexible Inputs | ★☆☆☆☆ | ~2 min |
| [U02](#u02-multi-datasets) | Multi-Datasets | ★★☆☆☆ | ~3 min |
| [U03](#u03-multi-source-data) | Multi-Source Data | ★★★☆☆ | ~3 min |
| [U04](#u04-wavelength-handling) | Wavelength Handling | ★★☆☆☆ | ~3 min |
| [U05](#u05-sources-of-several-kinds) | Sources of Several Kinds | ★★★☆☆ | ~1 min |

---

## U01: Flexible Inputs

**Demonstrates all possible input formats for datasets and pipelines.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/02_data_handling/U01_flexible_inputs.py)

### What You'll Learn

- Direct numpy array input with `(X, y)` tuples
- Dictionary-based dataset configuration
- Partition info specification
- SpectroDataset object usage

### Input Format Overview

NIRS4ALL accepts datasets in multiple formats:

| Format | Example | Best For |
|--------|---------|----------|
| Folder path | `"sample_data/regression_2"` | Files with a header line |
| YAML or JSON file | `"sample_data/regression.yaml"` | A folder with its loading options |
| Tuple | `(X, y)` or `(X, y, partition_info)` | Quick experiments |
| Dictionary | `{"train_x": X_train, "test_x": X_test, ...}` | Explicit splits |
| DatasetConfigs | `DatasetConfigs("path")` | Full control |
| SpectroDataset | `SpectroDataset(name="my_data")` | Programmatic access |

### Simplest Approach: Direct Arrays

```python
import nirs4all
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from n4m import roles
from nirs4all.visualization import chart
import numpy as np
from sklearn.linear_model import Ridge

# Generate or load your data
X = np.random.randn(200, 100)
y = np.random.randn(200)

# Partition info: first 160 samples for training
partition_info = {"train": 160}

# Run directly with tuple
result = nirs4all.run(
    pipeline=[Ridge(alpha=1.0)],
    dataset=(X, y, partition_info),
    name="DirectArrays"
)
```

### Partition Info Options

```python
# Integer: first N samples = train
{"train": 160}

# Slice objects
{"train": slice(0, 150), "test": slice(150, 200)}

# Explicit indices
{"train": list(range(150)), "test": list(range(150, 200))}
```

Each integer selects a prefix. For a 160/40 split of 200 rows, use
`{"train": 160}`. Two integer prefixes would overlap. A slice, integer
index list or boolean mask selects rows in the original array. Negative
indices count from the end. Each position may appear only once across
all selectors.

With only a train selector, rows after the largest selected position
form the implicit test set. Gaps before that position stay unused.
For a noncontiguous split, pass both masks explicitly.

```python
train = np.arange(len(X)) % 5 != 0
partition_info = {"train": train, "test": ~train}
```

This tuple syntax applies to in-memory arrays. When loading positional
files, supply `train_x`, `train_y`, `test_x` and `test_y` separately.
The positional loader rejects a top-level row partition rule.

### Dictionary Configuration

```python
dataset_dict = {
    "name": "my_dataset",
    "train_x": X_train,
    "train_y": y_train,
    "test_x": X_test,
    "test_y": y_test
}

result = nirs4all.run(pipeline=pipeline, dataset=dataset_dict)
```

### Using SpectroDataset Directly

For maximum control, create a SpectroDataset object:

```python
from nirs4all.data import SpectroDataset

dataset = SpectroDataset(name="custom")
dataset.add_samples(X_train, indexes={"partition": "train"})
dataset.add_targets(y_train)
dataset.add_samples(X_test, indexes={"partition": "test"})
dataset.add_targets(y_test)

result = nirs4all.run(pipeline=pipeline, dataset=dataset)
```

---

## U02: Multi-Datasets

**Run the same pipeline on multiple datasets and compare results.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/02_data_handling/U02_multi_datasets.py)

### What You'll Learn

- Specifying multiple datasets as a list
- Per-dataset result access
- Cross-dataset comparison visualizations

### Specifying Multiple Datasets

Simply pass a list of dataset paths:

```python
data_paths = [
    'sample_data/regression.yaml',
    'sample_data/regression_2',
    'sample_data/regression_3'
]

result = nirs4all.run(
    pipeline=pipeline,
    dataset=data_paths,
    name="MultiDataset"
)
```

### Accessing Per-Dataset Results

```python
for dataset_name in result.per_dataset:
    top_models = result.top(n=3, dataset=dataset_name, rank_metric='rmse')
    print(f"Dataset: {dataset_name}")
    for model in top_models:
        print(f"  {model['model_name']}: RMSE={model['scores']['val']['rmse']:.4f}")
```

### Cross-Dataset Visualization

```python
# The charts of each dataset
for name, one in result.per_dataset.items():
    chart("score_heatmap", one, x="model", y="steps").save(f"{name}.svg")

# Best score of each dataset
for name, score in ((name, result.top(1, dataset=name)[0]["scores"]["val"]) for name in result.get_datasets()):
    print(name, score["rmse"])
```

### Use Cases

- **Generalization testing**: Does a model work well on different samples?
- **Dataset comparison**: Which datasets are most challenging?
- **Robust model selection**: Find models that work everywhere

---

## U03: Multi-Source Data

**Work with datasets that have multiple feature sources (e.g., NIR + markers).**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/02_data_handling/U03_multi_source.py)

### What You'll Learn

- Loading multi-source datasets
- Feature augmentation with generator syntax
- Basic multi-source handling

### Understanding Multi-Source Data

Multi-source datasets contain features from different instruments or measurement types:

```
Example: NIR spectrometer + wet chemistry markers
├── Source 1: NIR spectra (1000 wavelengths)
└── Source 2: Lab markers (10 chemical values)
```

### Data Structure

Multi-source data has multiple X files per partition:

```
sample_data/multi/
├── Xcal_1.gz      # Source 1 training features
├── Xcal_2.gz      # Source 2 training features
├── Xcal_3.gz      # Source 3 training features
├── Xval_1.csv.gz  # Source 1 test features
├── Xval_2.csv.gz  # Source 2 test features
├── Xval_3.csv.gz  # Source 3 test features
├── Ycal.csv.gz    # Training targets
└── Yval.csv.gz    # Test targets
```

These files have no header line. `sample_data/multi.yaml` names the folder and says so:

```yaml
folder: sample_data/multi
global_params:
  has_header: false
```

### Loading Multi-Source Data

```python
from nirs4all.data import DatasetConfigs

# Automatic loading
dataset_config = DatasetConfigs('sample_data/multi.yaml')

# NIRS4ALL automatically detects and loads all sources
result = nirs4all.run(
    pipeline=pipeline,
    dataset='sample_data/multi.yaml',
    name="MultiSource"
)
```

### Advanced: Source-Specific Processing

For per-source preprocessing (covered in Developer examples):

```python
from sklearn.feature_selection import VarianceThreshold
{"branch": {"by_source": True, "steps": {
    "source_0": [roles.SNV(), roles.FirstDerivative()],
    "source_1": [VarianceThreshold()],
}}}

# Join the sources side by side
{"merge": {"sources": "concat"}}
```

---

## U04: Wavelength Handling

**Handle wavelength grids: interpolation, downsampling, and unit conversion.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/02_data_handling/U04_wavelength_handling.py)

### What You'll Learn

- `Resampler` operator for wavelength interpolation
- Downsampling to fewer wavelengths
- Focusing on specific spectral regions

### Why Resample Wavelengths?

- **Instrument standardization**: Different spectrometers have different wavelength grids
- **Transfer learning**: Match wavelengths between training and inference instruments
- **Dimensionality reduction**: Reduce features while preserving spectral shape
- **Region focus**: Analyze specific spectral regions

### The Resampler Operator

```python
from n4m import roles
import numpy as np

# Target wavelengths (e.g., from a reference instrument)
target_wavelengths = np.linspace(1000, 2500, 100)

pipeline = [
    roles.Resampler(target_wavelengths=target_wavelengths, method='linear'),
    # ... rest of pipeline
]
```

### Common Resampling Scenarios

#### Match Another Dataset

```python
from n4m import roles
# Get wavelengths from reference dataset
ref_config = DatasetConfigs("reference_data")
ref_dataset = list(ref_config.iter_datasets())[0]
target_wl = ref_dataset.float_headers(0)

# Resample to match
roles.Resampler(target_wavelengths=target_wl)
```

#### Downsample

```python
from n4m import roles
# Reduce to 50 evenly-spaced points
target_wl = np.linspace(1000, 2500, 50)
roles.Resampler(target_wavelengths=target_wl)
```

#### Focus on Region

```python
from n4m import roles
# Focus on fingerprint region (e.g., 1400-1800 nm)
region_wl = np.linspace(1400, 1800, 100)
roles.Resampler(target_wavelengths=region_wl)
```

### Interpolation Methods

| Method | Description | Use Case |
|--------|-------------|----------|
| `'linear'` | Linear interpolation | Default, fast |
| `'cubic'` | Cubic spline | Smooth spectra |
| `'quadratic'` | Quadratic interpolation | Balance speed/smoothness |
| `'nearest'` | Nearest neighbor | Discrete features |

---

## U05: Sources of Several Kinds

**Train one model on the spectrum, the photo and the soil values of each leaf.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/02_data_handling/U05_sources_of_several_kinds.py)

### What You'll Learn

- Joining sources by the name of the sample
- Turning photos into columns with `TensorPCA`
- One model on all the columns, or one model for each source
- Samples without a photo

```python
from nirs4all.operators.models import TensorPCA

pipeline = [
    KFold(n_splits=5, shuffle=True, random_state=1),
    {"branch": {"by_source": True, "steps": {
        "nir": [roles.SNV(), StandardScaler()],
        "photo": [TensorPCA(4)],
        "soil": [StandardScaler()],
    }}},
    {"merge": {"sources": "concat"}},
    Ridge(),
]
```

The guide {doc}`/user_guide/data/multimodal` explains each step.

---

## Running These Examples

```bash
cd examples

# Run all data handling examples
./run.sh -n "U0*.py" -c user

# Run with plots
python user/02_data_handling/U04_wavelength_handling.py --plots --show
```

## Next Steps

After mastering data handling:

- **Preprocessing**: Apply NIRS-specific transformations
- **Models**: Compare different model architectures
- **Cross-Validation**: Choose the right validation strategy

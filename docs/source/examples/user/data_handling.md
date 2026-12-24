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
| [U05](#u05-synthetic-data) | Synthetic Data | ★★☆☆☆ | ~2 min |
| [U06](#u06-synthetic-advanced) | Advanced Synthetic Data | ★★★☆☆ | ~5 min |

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
    top_models = result.top(n=3, dataset_name=dataset_name, rank_metric='rmse', display_metrics=['rmse'])
    print(f"Dataset: {dataset_name}")
    for model in top_models:
        print(f"  {model['model_name']}: RMSE={model['rmse']:.4f}")
```

### Cross-Dataset Visualization

```python
analyzer = PredictionAnalyzer(result.predictions)

# Compare models across datasets
analyzer.plot_heatmap(
    x_var="model_name",
    y_var="dataset_name",
    display_metric='rmse'
)

# Dataset difficulty comparison
analyzer.plot_candlestick(
    variable="dataset_name",
    display_metric='rmse'
)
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
# Different preprocessing per source, named in the order of the files
{"branch": {"by_source": True, "steps": {
    "source_0": [roles.SNV(), FirstDerivative()],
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

## U05: Synthetic Data

**Generate synthetic NIRS spectra for testing and prototyping.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/02_data_handling/U05_synthetic_data.py)

### What You'll Learn

- Using `nirs4all.generate()` for quick dataset creation
- Convenience functions for regression and classification
- Configuring spectral complexity and components

### Basic Generation

```python
import nirs4all

# Generate a SpectroDataset
dataset = nirs4all.generate(n_samples=500, random_state=42)

# Or get raw numpy arrays
X, y = nirs4all.generate(n_samples=300, as_dataset=False)
```

### Regression Datasets

```python
dataset = nirs4all.generate.regression(
    n_samples=500,
    target_range=(0, 100),      # Scale targets
    target_component=0,          # Which component as target
    complexity="realistic",      # Noise level
    random_state=42
)
```

### Classification Datasets

```python
# Binary classification
dataset = nirs4all.generate.classification(
    n_samples=400,
    n_classes=2,
    class_separation=2.0,  # Well-separated classes
    random_state=42
)

# Imbalanced multiclass
dataset = nirs4all.generate.classification(
    n_samples=600,
    n_classes=3,
    class_weights=[0.5, 0.3, 0.2],
    random_state=42
)
```

### Complexity Levels

| Level | Description | Use Case |
|-------|-------------|----------|
| `"simple"` | Minimal noise | Unit tests, fast prototyping |
| `"realistic"` | Typical NIR noise/scatter | Development, validation |
| `"complex"` | High noise, artifacts | Robustness testing |

### Specifying Chemical Components

```python
dataset = nirs4all.generate(
    n_samples=400,
    components=["water", "protein", "lipid", "starch"],
    complexity="realistic"
)
```

Available components: `water`, `protein`, `lipid`, `starch`, `cellulose`, `chlorophyll`, `oil`, `nitrogen_compound`

### Direct Pipeline Integration

```python
# Generate and train in one call
result = nirs4all.run(
    pipeline=[StandardScaler(), PLSRegression(n_components=10)],
    dataset=nirs4all.generate.regression(n_samples=600, complexity="realistic"),
    name="SyntheticTest"
)
```

---

## U06: Synthetic Advanced

**Master the full synthetic data generation API for complex scenarios.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/02_data_handling/U06_synthetic_advanced.py)

### What You'll Learn

- Using `SyntheticDatasetBuilder` for full control
- Metadata generation (groups, repetitions)
- Multi-source datasets
- Batch effects simulation
- Non-linear target complexity for realistic benchmarks
- Exporting to files
- Matching real data characteristics

### SyntheticDatasetBuilder

For maximum control over synthetic data generation:

```python
from nirs4all.synthesis import SyntheticDatasetBuilder

# Full control over generation
builder = SyntheticDatasetBuilder(n_samples=500, random_state=42)
builder.with_features(
    wavelength_range=(1000, 2500),
    components=["water", "protein", "lipid"],
)

# Add batch effects
builder.with_batch_effects(n_batches=3)

# Add metadata
builder.with_metadata(n_groups=5)

# Generate dataset
dataset = builder.build()
```

### Multi-Source Synthetic Data

```python
# Create multi-source datasets
builder = SyntheticDatasetBuilder(n_samples=300, random_state=42)
builder.with_sources([
    {"name": "NIR", "type": "nir", "wavelength_range": (1000, 2500)},
    {"name": "markers", "type": "aux", "n_features": 10},
])

dataset = builder.build()
```

### Exporting to Files

```python
# Export for loader testing
SyntheticDatasetBuilder(n_samples=300, random_state=42).export("synthetic_data/")
# Creates: Xcal.csv, Ycal.csv, Xval.csv, Yval.csv
```

---

## Running These Examples

```bash
cd examples

# Run all data handling examples
./run.sh -n "U0*.py" -c user

# Run with plots
python user/02_data_handling/U05_synthetic_data.py --plots --show
```

## Next Steps

After mastering data handling:

- **Preprocessing**: Apply NIRS-specific transformations
- **Models**: Compare different model architectures
- **Cross-Validation**: Choose the right validation strategy

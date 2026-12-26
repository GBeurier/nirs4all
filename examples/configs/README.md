# Example Configuration Files for nirs4all

This directory contains reference configuration files for use with the nirs4all CLI and Python API.

## Directory Structure

```
configs/
├── pipelines/          # Pipeline configuration examples
│   ├── simple_pls.yaml        # Basic PLS regression pipeline
│   ├── advanced_preprocessing.yaml  # Pipeline with multiple preprocessing steps
│   ├── multi_model.json       # Pipeline testing multiple models
│   └── generator_search.yaml  # Hyperparameter search with generator syntax
│
└── datasets/           # Dataset configuration examples
    ├── regression_basic.yaml   # Basic regression dataset config
    ├── classification.json     # Classification dataset config
    └── multi_source.yaml       # Multi-source dataset config
```

## Usage

Run from the root of the Python SDK checkout. The regression example
uses the bundled headerless, gzip-compressed CSV files. The splitter
works on the 131 calibration samples. The final model predicts on 60
retained test samples.

```python
import nirs4all
from nirs4all.data import DatasetConfigs

dataset = DatasetConfigs("examples/configs/datasets/regression_basic.yaml")

with nirs4all.run("examples/configs/pipelines/simple_pls.yaml", dataset, name="simple_pls", workspace_path="workspace", verbose=1) as result:
    print(result.best["model_name"])
    test, = result.predictions.filter_predictions(partition="test", fold_id="final")
    print(test["y_pred"].shape)  # (60,)
```

## Configuration Validation

Validate the two files from the same directory.

```bash
nirs4all recipe-check --input examples/configs/pipelines/simple_pls.yaml
nirs4all dataset-check --input examples/configs/datasets/regression_basic.yaml
```

## Key Reference

### Pipeline Config Keys

| Key | Type | Description |
|-----|------|-------------|
| `pipeline` | list | List of pipeline steps (required) |
| `name` | string | Optional pipeline name |
| `description` | string | Optional description |

### Dataset Config Keys

| Key | Type | Description |
|-----|------|-------------|
| `train_x` | string/list | Path(s) to training features |
| `train_y` | string | Path to training targets |
| `test_x` | string/list | Path(s) to test features |
| `test_y` | string | Path to test targets |
| `task_type` | string | "regression", "binary_classification", "multiclass_classification", "auto" |
| `signal_type` | string | "absorbance", "reflectance", "transmittance", etc. |
| `aggregate` | string/bool | Column name or True for y-based aggregation |
| `global_params` | object | Loading parameters (delimiter, header_unit, etc.) |

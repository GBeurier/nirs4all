# Frequently Asked Questions

Common questions, errors, and solutions for nirs4all.

## Installation

### How do I install nirs4all?

```bash
pip install nirs4all
```

For GPU support with TensorFlow:
```bash
pip install nirs4all tensorflow[and-cuda]
```

### How do I verify my installation?

```bash
nirs4all --test-install
```

This checks all dependencies and reports available frameworks.

### Which Python versions are supported?

Python 3.11+ is required.

### Do I need TensorFlow, PyTorch, or JAX?

No. nirs4all works with scikit-learn only. Deep learning frameworks are optional and only needed if you want to use neural network models.

---

## Data Loading

### What file formats are supported?

- CSV (`.csv`)
- Excel (`.xlsx`, `.xls`)
- MATLAB (`.mat`)
- NumPy (`.npy`, `.npz`)
- Parquet (`.parquet`)

See {doc}`/user_guide/data/loading_data` for details.

### How do I specify which column is the target variable?

```python
from nirs4all.data import DatasetConfigs

# target_column goes inside global_params of the config dict
dataset = DatasetConfigs({
    "train_x": "data.csv",
    "global_params": {"target_column": "concentration"},
})
```

### How do I handle multiple data sources?

```python
dataset = DatasetConfigs({
    "train_x": ["nir.csv", "raman.csv"],
    "train_y": "targets.csv",
})
```

The rows of all files must be in the same order. The sources are named `source_0` and
`source_1`. See {doc}`/user_guide/pipelines/multi_source` to choose the names.

### Error: "Target array contains only NaN values. The dataset has no target"

Declare a targets file with `train_y`. If the target is a column of the feature file, name it:

```python
dataset = DatasetConfigs({
    "train_x": "data.csv",
    "global_params": {"target_column": "my_target"},
})
```

### Error: "source 'train_y' (... rows) is not row-aligned with 'train_x' (... rows)"

Your feature matrix and target array have different numbers of samples. Check your data file for:
- Missing rows in one of the files
- A file without a header line: the first row is read as the header
- A file with a header line that you declared without one

---

## Pipeline Execution

### How do I run a basic pipeline?

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit

result = nirs4all.run(
    pipeline=[
        ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
        PLSRegression(n_components=10),
    ],
    dataset="path/to/data"
)
```

### Why do I need cross-validation in my pipeline?

A splitter (for example `ShuffleSplit` or `KFold`) is used to:
- Measure each model on rows that it did not learn, and select the best one
- Generate out-of-fold predictions, which stacking and some branches need

Without a splitter, Core uses the validation rows or makes two folds.

### How do I save my results?

Results are automatically saved when using `save_artifacts=True`:

```python
import nirs4all

result = nirs4all.run(
    pipeline=pipeline,
    dataset=dataset,
    save_artifacts=True,
    workspace_path="workspace/",
)
```

### Several models and no splitter

Without a splitter, two folds compare the models, and a notice says so. Add a splitter
before your model to choose the folds:

```python
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),  # Add this
    PLSRegression(n_components=10),
]
```

### The run has no score

A recipe of transformations alone gives the transformed spectra. Add a model to have predictions and scores:

```python
from sklearn.preprocessing import MinMaxScaler
from n4m import roles

pipeline = [
    roles.SNV(),
    ShuffleSplit(n_splits=5, random_state=42),
    PLSRegression(n_components=10),  # Model step
]
```

---

## Preprocessing

### Which preprocessing should I use?

| Data Issue | Recommended Preprocessing |
|------------|---------------------------|
| Baseline drift | `roles.Detrend`, `roles.AsLS` |
| Scatter effects | `roles.SNV`, `MSC` |
| Noise | `roles.SavitzkyGolay`, `Gaussian` |
| Scale differences | `StandardScaler`, `MinMaxScaler` |
| Derivatives | `FirstDerivative`, `SecondDerivative` |

See {doc}`/user_guide/preprocessing/cheatsheet` for model-specific recommendations.

### Can I combine multiple preprocessings?

Yes, chain them in your pipeline:

```python
pipeline = [
    roles.SNV(),
    roles.SavitzkyGolay(window_length=11, polyorder=2, mode="interp"),
    roles.FirstDerivative(),
    ShuffleSplit(n_splits=5, random_state=42),
    PLSRegression(n_components=10),
]
```

### How do I compare different preprocessings?

Use `feature_augmentation`:

```python
pipeline = [
    {"feature_augmentation": [roles.SNV, roles.Detrend, roles.MSC], "action": "extend"},
    ShuffleSplit(n_splits=5, random_state=42),
    PLSRegression(n_components=10),
]

# Result will contain predictions for each preprocessing
```

---

## Models

### What models can I use?

Any scikit-learn compatible model:
- **Regression**: PLSRegression, RandomForestRegressor, SVR, etc.
- **Classification**: LogisticRegression, RandomForestClassifier, SVC, etc.
- **Deep Learning**: nicon, decon (with TensorFlow/PyTorch/JAX)

### How do I know if my task is regression or classification?

The model decides: a classifier reads the targets as classes, and a regressor as
quantities. A classifier is refused on measured values, such as 12.7. When you declare
the task of the dataset, a model for the other task is refused:
```python
dataset = DatasetConfigs("data/", task_type="regression")
```
See [Task Type](../data/loading_data.md#task-type).

### How do I tune hyperparameters?

Use `finetune_params`:

```python
{
    "model": PLSRegression(),
    "finetune_params": {
        "n_trials": 20,
        "sampler": "tpe",
        "model_params": {
            "n_components": ('int', 1, 20),
        }
    }
}
```

See {doc}`/user_guide/models/hyperparameter_tuning` for details.

### Which model for classification?

A regressor given text labels learns them as numbers. For classification, use a classifier:
- `nicon_classification` instead of `nicon`
- `RandomForestClassifier` instead of `RandomForestRegressor`

---

## Deep Learning

### How do I use neural networks?

```python
from nirs4all.operators.models.tensorflow.nicon import nicon

pipeline = [
    MinMaxScaler(),
    ShuffleSplit(n_splits=3, random_state=42),
    {
        'model': nicon,
        'train_params': {'epochs': 50, 'verbose': 1}
    }
]
```

### Error: "TensorFlow not installed"

Install TensorFlow:
```bash
pip install tensorflow
```

### Error: "CUDA out of memory"

Reduce batch size or use a smaller model:

```python
from nirs4all.operators.models.tensorflow.nicon import thin_nicon
{
    'model': thin_nicon,
    'train_params': {'batch_size': 8}  # Smaller batches
}
```

### Neural network training is slow

- Enable GPU: Install `tensorflow[and-cuda]` or `torch` with CUDA
- Reduce epochs for quick tests
- Stop poor trials early with `"pruner": "median"` or `"hyperband"`

---

## Results and Visualization

### How do I access prediction results?

```python
result = nirs4all.run(pipeline, dataset)

# The errors of the best model
print(result.best.score("cv.rmse"), result.best.score("test.rmse"))

# Its predictions, as a table
result.best.predictions("test").table()

# The five best models
result.models.top(5).table()
```

See {doc}`/user_guide/predictions/analyzing_results`.

### How do I visualize results?

```python
result.models.chart("top_models", n=10, file="top_models.svg")
result.models.chart("score_heatmap", x="name", y="preprocessings", file="heatmap.svg")
```

### How do I export my model for production?

```python
result.export("my_model.n4a")
```

---

## Performance

### Pipeline is slow. How do I speed it up?

1. **Reduce cross-validation folds**: `n_splits=3` instead of `n_splits=10`
2. **Use fewer trials**: Lower `n_trials` in `finetune_params`
3. **Use several CPU cores**: `nirs4all.run(..., n_jobs=4)`, or `n_jobs=-1` in the scikit-learn models
4. **Use GPU**: For neural networks
5. **Reduce preprocessing combinations**: Fewer items in `feature_augmentation`

### How much memory does nirs4all use?

Memory scales with:
- Dataset size (samples × features)
- Number of preprocessing variants
- Model complexity
- Cross-validation folds

For large datasets, process in batches or reduce `n_splits`.

### Can I run pipelines in parallel?

Yes. `nirs4all.run(..., n_jobs=4)` runs up to four fits at the same time, and the scores do not change.

---

## Troubleshooting

### Error: "No module named 'nirs4all'"

Install nirs4all:
```bash
pip install nirs4all
```

### Error: "AttributeError: module 'nirs4all' has no attribute..."

You may have an outdated version. Update:
```bash
pip install --upgrade nirs4all
```

### Plots don't display

- In scripts: Add `plt.show()` at the end
- In Jupyter: Use `%matplotlib inline`
- Set `plots_visible=True` in `nirs4all.run()`

### Results are NaN or infinite

Check your data for:
- Missing values
- Infinite values
- Division by zero in preprocessing
- Incompatible target scale

```python
import numpy as np

# Check data
print(np.isnan(X).any())  # NaN check
print(np.isinf(X).any())  # Inf check
```

### Memory error

Reduce memory usage:
```python
# Smaller cross-validation
ShuffleSplit(n_splits=3, test_size=0.2, random_state=42)  # Instead of 10 folds

# Process fewer variants
{"feature_augmentation": [roles.SNV, roles.Detrend]}  # Instead of 10 preprocessings
```

---

## Best Practices

### Preprocessing

1. **Always scale for neural networks**: Use `MinMaxScaler` or `StandardScaler`
2. **SNV before derivatives**: Apply scatter correction first
3. **Don't over-preprocess**: More isn't always better
4. **Match preprocessing to model**: See {doc}`/user_guide/preprocessing/cheatsheet`

### Cross-Validation

1. **Use enough folds**: Minimum 3, recommended 5-10
2. **Set random_state**: For reproducibility
3. **Use stratification for classification**: `StratifiedKFold`
4. **Consider group structure**: Use `GroupKFold` for grouped samples

### Model Selection

1. **Start with PLS**: Reliable baseline for NIRS
2. **Compare multiple models**: Use branching
3. **Don't overtune**: More trials ≠ better results
4. **Validate on held-out data**: Don't trust only CV scores

### Reproducibility

1. **Set random seeds**: `random_state=42` everywhere
2. **Save artifacts**: `save_artifacts=True`
3. **Version your data**: Track dataset versions
4. **Export configurations**: Save pipeline YAML

---

## Getting Help

### Where can I find more examples?

- `examples/user/` - User tutorials
- `examples/developer/` - Advanced examples
- `examples/reference/` - Reference implementations

### How do I report a bug?

Open an issue on GitHub with:
1. nirs4all version (`nirs4all --version`)
2. Python version
3. Error message and traceback
4. Minimal reproducible example

### Where can I ask questions?

- GitHub Discussions
- GitHub Issues (for bugs)

## See Also

- {doc}`/getting_started/installation` - Installation guide
- {doc}`/getting_started/quickstart` - Quick start tutorial
- {doc}`/migration/from_1_11` - From 1.11 to this version
- {doc}`/migration/python_1_11` - Changes of version 1.11
- {doc}`/migration/python_1_6` - Changes since version 1.6
- {doc}`/user_guide/troubleshooting/dataset_troubleshooting` - Dataset troubleshooting

# Troubleshooting

```{toctree}
:maxdepth: 2

dataset_troubleshooting
faq
```

| Page | Content |
| --- | --- |
| {doc}`dataset_troubleshooting` | The messages about a dataset, and what to change |
| {doc}`faq` | Frequent questions |
| {doc}`/migration/from_1_11` | What to change in a script of version 1.11 |
| {doc}`/migration/python_1_11` | What to change in a script of version 1.10 |
| {doc}`/migration/python_1_6` | What to change in a script of version 1.6 |

## Quick Fixes

### ImportError: No module named 'nirs4all'

```bash
pip install nirs4all
# or for development
pip install -e .
```

### TensorFlow/PyTorch not found

Install the optional dependency:
```bash
pip install nirs4all[tensorflow]  # or [torch], [jax]
```

### Out of Memory

```python
# Reduce batch size in deep learning models
pipeline = [
    {"model": decon, "train_params": {"batch_size": 16}}  # Smaller batch
]

# Or reduce cross-validation folds
from sklearn.model_selection import KFold
pipeline = [
    KFold(n_splits=3),  # Instead of 10
    {"model": ...}
]
```

### NaN in Predictions

Common causes:
1. **Missing values in data** - Use imputation or filtering
2. **Incompatible preprocessing** - Check spectral range
3. **Numerical instability** - Add `MinMaxScaler()` before model

## See Also

- {doc}`/getting_started/index` - Installation guide
- {doc}`/reference/cli` - Diagnostic commands

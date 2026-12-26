# Deep Learning Models

Train neural networks using TensorFlow, PyTorch, or JAX backends.

## Overview

nirs4all provides deep learning integration through three major frameworks:
- **TensorFlow/Keras**: Production-ready, extensive ecosystem
- **PyTorch**: Research-friendly, dynamic graphs
- **JAX**: High-performance, functional paradigm

All frameworks use the same pipeline syntax, making it easy to switch backends or compare performance.

## Built-in Architectures

nirs4all includes specialized architectures designed for spectroscopic data:

| Model | Description | Best For |
|-------|-------------|----------|
| `nicon` | NIRS-optimized CNN | General NIRS regression/classification |
| `decon` | Depthwise separable convolutions | Memory-efficient models |
| `thin_nicon` | Smaller NICON variant | Limited data scenarios |
| `transformer` | Transformer architecture | Long-range dependencies |

## Quick Start

### TensorFlow Example

```python
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler
from n4m import roles
from nirs4all.operators.models.tensorflow.nicon import nicon
import nirs4all

result = nirs4all.run(
    engine="dag-ml",
    pipeline=[
        ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
        roles.SNV(),
        MinMaxScaler(),
        {
            'model': nicon,
            'train_params': {
                'epochs': 50,
                'batch_size': 16,
                'learning_rate': 0.001,
                'verbose': 1
            }
        }
    ],
    dataset="sample_data/regression.yaml",
    name="DeepLearning"
)
```

### PyTorch Example

```python
from nirs4all.operators.models.pytorch.nicon import nicon

pipeline = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    roles.SNV(),
    MinMaxScaler(),
    {
        'model': nicon,
        'train_params': {
            'epochs': 50,
            'batch_size': 16,
            'learning_rate': 0.001,
            'verbose': 1
        }
    }
]
```

### JAX Example

```python
from nirs4all.operators.models.jax.nicon import nicon

pipeline = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    roles.SNV(),
    MinMaxScaler(),
    {
        'model': nicon,
        'train_params': {
            'epochs': 50,
            'batch_size': 16,
            'learning_rate': 0.001,
            'verbose': 0
        }
    }
]
```

With `engine="dag-ml"`, the built-in neural factories and directly supplied
PyTorch, Keras, or Flax models use the Python framework controllers for training
and `.n4a` replay. PyTorch convolutional models receive their recorded
channel-first input layout on replay. Multi-target regression predictions retain
all output columns; class selection applies only to classification tasks.

## Model Configuration

### train_params

Control the training process:

```python
{
    'model': nicon,
    'train_params': {
        'epochs': 100,           # Training epochs
        'batch_size': 32,        # Batch size
        'learning_rate': 0.001,  # Learning rate
        'verbose': 1,            # 0=silent, 1=progress, 2=detailed
    }
}
```

The rows are shuffled at each epoch, and the last batch can be smaller. If it has one
row, and a PyTorch network cannot normalize one row (`BatchNorm1d` after `Flatten`),
this row joins the batch before it. With `batch_size=1` such a network is refused.

PyTorch and JAX models learn from all the training rows, for every epoch, unless
you write `patience` or `validation_split`. Then a part of the training rows of
each fit watches the training: 20 %, or the part that `validation_split` gives.
The training stops after `patience` epochs without a better loss on these rows
(10 by default), and the network takes back its best weights. The rows are drawn
with the seed of the fit, with each class on both sides when it has enough rows.
They are never the held-out rows that give the score of a fold. TensorFlow
models always do this, with the last 20 % of the training rows, unless you write
`validation_split: 0`.

Each fit has its own seed, made from the `random_state` of the run: two runs
give the same scores on the processor. On a GPU, some operations have no
repeatable version.

A JAX model accepts these values of `loss`: `mse` (default) or `mae` for a
regression, and `crossentropy` (default) for a classification. The names of PyTorch
and Keras for these losses, such as `MSELoss`, work too. Another name is refused. Its initial weights and the order of its rows follow the `random_state` of
the run. Without one, the run takes a fixed seed and gives it in `result.random_state`.

A PyTorch network given as an object keeps its weights: every fold and the final
fit start from a copy of them. Use this for initial weights of your choice. Do
not give a network that already saw rows of the dataset, because the validation
rows of each fold are then known to it and the score is too good: in one example
an RMSE of 0.19 where a new network had 1.42. A run gives a warning when it can
see that the network was trained: it comes from a nirs4all result or `.n4a`
file, it still has the gradients of your own training loop, or its batch
normalization counted batches. It cannot see this for a copy of a network that
your own code trained, or for weights loaded with `load_state_dict`. For an
honest score, give a new network or its factory.

The same holds for a Keras network. The run sees that it was trained when its
optimizer counted steps, also after `keras.models.load_model`. It cannot see
this for a network that has only received weights (`set_weights`,
`load_weights`).

For TensorFlow pipelines, `custom_callbacks` and `cyclic_lr` are not currently
portable training controls. A public legacy run serializes custom callback
instances as strings, so Keras rejects them before fitting. With current Keras
3, the legacy cyclic-rate callback runs but cannot assign its learning rate;
the optimizer keeps its initial rate. DAG-ML rejects both controls explicitly.

JSON callback settings such as `early_stopping`, `reduce_lr_on_plateau`,
`reduce_lr_on_plateau_params`, and `best_model_memory` work in both the legacy
and DAG-ML TensorFlow training paths. They apply to each CV fit and the final
refit.

### Networks for classes

A network predicts your own labels, as a scikit-learn classifier does, and gives
the probability of each class.

| Outputs of a PyTorch network | Loss when you give none |
| --- | --- |
| One per class | `CrossEntropyLoss`, also when the network ends with a softmax |
| One, for two classes | `BCEWithLogitsLoss`, or `BCELoss` when the network ends with a sigmoid |

With more outputs than classes, the predictions use the first outputs only, and a
warning says so. One output for three classes or more fits the number of the
class, with `MSELoss` when you give no loss and a warning. Several outputs, but
fewer than classes, are refused. Classes are counted on the training rows. A
`loss` in `train_params` is used as you write it. `MSELoss` gives a warning,
because it fits the outputs to the number of the class as if it were a measured
value. In one example with three classes, the balanced accuracy was 0.52 with
`MSELoss` and 0.86 with `CrossEntropyLoss`. For a regression, the loss of a
PyTorch network is `MSELoss`.

### model_params

Customize the architecture:

```python
{
    'model': nicon,
    'model_params': {
        'filters1': 16,          # First conv layer filters
        'filters2': 64,          # Second conv layer filters
        'filters3': 32,          # Third conv layer filters
        'dense_units': 64,       # Dense layer units
        'dropout_rate': 0.2,     # Dropout probability
    },
    'train_params': {
        'epochs': 100,
        'verbose': 1
    }
}
```

## Available Models

### TensorFlow/Keras

```python
from nirs4all.operators.models.tensorflow.nicon import (
    # Regression
    nicon,                 # NICON architecture
    decon,                 # Depthwise convolution
    thin_nicon,            # Smaller NICON
    customizable_nicon,    # Configurable NICON
    customizable_decon,    # Configurable decon
    transformer,           # Transformer model

    # Classification
    nicon_classification,
    decon_classification,
    customizable_nicon_classification,
)
```

### PyTorch

```python
from nirs4all.operators.models.pytorch.nicon import (
    nicon,
    decon,
    thin_nicon,
    customizable_nicon,
    customizable_decon,
    transformer,

    # Classification
    nicon_classification,
    decon_classification,
)
```

### JAX

```python
from nirs4all.operators.models.jax.nicon import (
    nicon,
    decon,
    thin_nicon,
    customizable_nicon,
    customizable_decon,
    transformer,

    # Classification
    nicon_classification,
    decon_classification,
)
```

## Architecture Details

### nicon

CNN architecture optimized for NIRS data:

```
Input (n_features,)
    │
    ├── SpatialDropout1D
    ├── Conv1D (filters=8, kernel=7)
    ├── MaxPooling1D
    ├── BatchNorm
    ├── Conv1D (filters=64, kernel=5)
    ├── MaxPooling1D
    ├── BatchNorm
    ├── Conv1D (filters=32, kernel=3)
    ├── GlobalAveragePooling1D
    ├── Dense (128)
    ├── Dropout
    └── Dense (1)  # Output
```

**Strengths**: Robust to noise, captures local patterns
**Use for**: General NIRS regression and classification

### decon

Uses depthwise separable convolutions:

```
Input (n_features,)
    │
    ├── SpatialDropout1D
    ├── DepthwiseConv1D (kernel=7)
    ├── DepthwiseConv1D (kernel=7)
    ├── MaxPooling1D
    ├── BatchNorm
    ├── DepthwiseConv1D (kernel=5)
    ├── SeparableConv1D (filters=64)
    ├── Conv1D (filters=32)
    └── Dense layers
```

**Strengths**: Fewer parameters, memory-efficient
**Use for**: Limited computational resources, transfer learning

### transformer

Attention-based architecture:

**Strengths**: Captures long-range dependencies
**Use for**: High-resolution spectra, complex patterns

## GPU Configuration

### TensorFlow

```python
import tensorflow as tf

# List available GPUs
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs available: {gpus}")

# Enable memory growth (recommended)
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# Limit GPU memory (optional)
tf.config.set_logical_device_configuration(
    gpus[0],
    [tf.config.LogicalDeviceConfiguration(memory_limit=4096)]  # 4GB
)
```

### PyTorch

```python
import torch

# Check GPU availability
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {torch.cuda.get_device_name(0)}")

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

### JAX

```python
import jax

# Check available devices
print(f"Devices: {jax.devices()}")

# Force CPU if needed
jax.config.update('jax_platform_name', 'cpu')
```

## Comparing Deep Learning with Traditional Models

Use branching to compare approaches:

```python
from sklearn.cross_decomposition import PLSRegression
from nirs4all.operators.models.tensorflow.nicon import nicon

pipeline = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    roles.SNV(),
    MinMaxScaler(),

    {"branch": {
        "pls": [PLSRegression(n_components=10)],
        "nicon": [{
            'model': nicon,
            'train_params': {'epochs': 30, 'verbose': 0}
        }],
    }},
]

result = nirs4all.run(pipeline=pipeline, dataset="data/")

# Compare results
for pred in result.top(5):
    print(f"{pred.get('branch_name')}: RMSE={pred.get('rmse'):.4f}")
```

## Framework Comparison

| Aspect | TensorFlow | PyTorch | JAX |
|--------|------------|---------|-----|
| **Ecosystem** | Large, mature | Research-focused | High-performance |
| **Debugging** | Graph-based | Eager by default | Functional |
| **GPU support** | Excellent | Excellent | Excellent |
| **Model export** | SavedModel | TorchScript | ONNX |
| **Best for** | Production | Research | Performance |

### Cross-Framework Benchmark

```python
from nirs4all.utils.backend import TF_AVAILABLE, TORCH_AVAILABLE, JAX_AVAILABLE

results = {}

if TF_AVAILABLE:
    from nirs4all.operators.models.tensorflow.nicon import nicon as nicon_tf
    # Run TensorFlow pipeline...

if TORCH_AVAILABLE:
    from nirs4all.operators.models.pytorch.nicon import nicon as nicon_pt
    # Run PyTorch pipeline...

if JAX_AVAILABLE:
    from nirs4all.operators.models.jax.nicon import nicon as nicon_jax
    # Run JAX pipeline...
```

## Hyperparameter Tuning for Neural Networks

Use Optuna integration for automated architecture search:

```python
{
    'model': nicon,
    'finetune_params': {
        'n_trials': 50,
        'sampler': 'tpe',
        'model_params': {
            'filters1': [8, 16, 32],
            'filters2': [32, 64, 128],
            'dropout_rate': ('float', 0.1, 0.5),
        }
    },
    'train_params': {
        'epochs': 100,
        'verbose': 0
    }
}
```

## Best Practices

1. **Preprocess carefully**: Neural networks are sensitive to scale—always use `MinMaxScaler` or `StandardScaler`
2. **Start simple**: Begin with `nicon` or `decon` before custom architectures
3. **Choose the number of epochs**: compare values of `epochs` by cross-validation. Only TensorFlow models can stop early (see [train_params](#train_params))
4. **Batch size matters**: Smaller batches (16-32) often work better for spectral data
5. **Learning rate**: Start with 0.001, reduce if training is unstable
6. **Cross-validate**: Always use multiple folds to assess generalization
7. **Compare with baselines**: Neural networks don't always beat PLS for NIRS

## Troubleshooting

### "TensorFlow not installed"
```bash
pip install tensorflow
# or with GPU
pip install tensorflow[and-cuda]
```

### "CUDA out of memory"
- Reduce batch size
- Enable memory growth (TensorFlow)
- Use `thin_nicon` instead of `nicon`

### "Training is unstable"
- Reduce learning rate
- Add more regularization (dropout)
- Check for data preprocessing issues

### "Model doesn't improve"
- Increase epochs
- Check if data is properly scaled
- Try different architecture

## See Also

- {doc}`training` - Basic model training
- {doc}`hyperparameter_tuning` - Automated hyperparameter optimization
- {doc}`/user_guide/preprocessing/overview` - Preprocessing for deep learning
- [D03_tensorflow_models.py](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/03_deep_learning/D03_tensorflow_models.py) - TensorFlow examples
- [D01_pytorch_models.py](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/03_deep_learning/D01_pytorch_models.py) - PyTorch examples
- [D02_jax_models.py](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/03_deep_learning/D02_jax_models.py) - JAX examples

```{seealso}
**Related Examples:**
- [D01: PyTorch Models](../../../examples/developer/03_deep_learning/D01_pytorch_models.py) - PyTorch integration with @framework
- [D02: JAX Models](../../../examples/developer/03_deep_learning/D02_jax_models.py) - JAX/Flax integration with JIT
- [D03: TensorFlow Models](../../../examples/developer/03_deep_learning/D03_tensorflow_models.py) - TensorFlow/Keras models
```

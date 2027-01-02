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

A model of PyTorch, Keras or Flax works in the same way: give the object or its factory. Its
`.n4a` file holds the trained weights.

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
and Keras for these losses, such as `MSELoss`, work too. Another name is refused.

`loss` can also be yours: a function, a class or an object. Each library calls it in its own order.

| Library | Call |
| --- | --- |
| PyTorch | `loss(outputs, targets)` |
| Keras | `loss(targets, outputs)` |
| JAX | `loss(outputs, targets)` |

<!-- docs-test: skip, part of a step -->
```python
def asymmetric(outputs, targets):
    error = targets - outputs
    return torch.where(error > 0, 2 * error**2, error**2).mean()

{"model": network, "train_params": {"loss": asymmetric, "epochs": 50}}
```

For a classification, a PyTorch loss reads the classes as whole numbers from 0. A search can compare
losses: `"train_params": {"loss": {"_or_": ["MSELoss", asymmetric]}}`. A saved model holds the function.

The initial weights of a JAX model and the order of its rows follow the `random_state` of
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

For TensorFlow, `early_stopping`, `reduce_lr_on_plateau`, `reduce_lr_on_plateau_params`, `cyclic_lr`,
`cyclic_lr_params` and `best_model_memory` control the training of each fold and of the final model.
`cyclic_lr` moves the learning rate between `base_lr` and `max_lr` in `step_size` batches. `custom_callbacks`
in `train_params`, or `callbacks` in its `fit`, takes your own Keras callbacks. Each fit gets a new copy of them, in the state that they
have when you call `run`, so your object does not change. To read what a callback saw, let it write to a file.
An `EarlyStopping` in this list replaces the default one. Networks of PyTorch and JAX take no callbacks.

```python
import keras

{
    "model": nicon,
    "train_params": {
        "epochs": 200,
        "custom_callbacks": [keras.callbacks.EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True)],
    },
}
```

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

(network-input)=
### The input of a network

A network for spectra reads channels x wavelengths. `input_shape`, the first argument of a factory, has this shape,
in a search too. The steps before the network make the channels. Here each spectrum has 10 wavelengths:

| Recipe before the network | PyTorch | Keras and JAX |
| --- | --- | --- |
| One table | `(1, 10)` | `(10, 1)` |
| `{"feature_augmentation": [A, B], "action": "extend"}`: the spectra, `A` and `B` | `(3, 10)` | `(10, 3)` |
| The same, then other steps, which treat each view alone | `(3, 10)` | `(10, 3)` |
| Two sources, then the same `feature_augmentation` | `(3, 20)` | `(20, 3)` |
| Two sources, then `{"merge": {"sources": "stack"}}` | `(2, 10)` | `(10, 2)` |
| Two sources, without a merge or with `{"merge": {"sources": "concat"}}` | `(1, 20)` | `(20, 1)` |
| `{"concat_transform": [A, B]}` | `(1, 20)` | `(20, 1)` |
| Two branches, then `{"merge": "features"}` | `(1, 20)` | `(20, 1)` |
| `feature_augmentation` whose views have 10, 10 and 3 columns | `(1, 23)`, with a warning | `(23, 1)`, with a warning |

So the views of `feature_augmentation` are channels, the sources follow each other along the wavelengths, and a step that joins columns makes one line.
A network given as an object keeps its own input: one that starts with `Linear` or `Dense` reads a flat row, and one
whose first convolution has one channel reads one line, with a warning when the recipe has several views.

`force_layout` beside `model` chooses another input. For three views of 10 wavelengths:

| `force_layout` | Input of one sample |
| --- | --- |
| `2d` | `(30,)`: one view after the other |
| `2d_interleaved` | `(30,)`: the three values of the first wavelength, then those of the second |
| `3d` | `(3, 10)`, as PyTorch reads it |
| `3d_transpose` | `(10, 3)`, as Keras and JAX read it |

```python
pipeline = [
    {"feature_augmentation": [roles.SNV(), roles.FirstDerivative()], "action": "extend"},
    ShuffleSplit(n_splits=3, random_state=0),
    {"model": nicon, "train_params": {"epochs": 50}},
]
```

A saved network, `retrain` and a prediction keep this input. Other models always read the columns side by side.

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

# Configure the GPU before the first TensorFlow fit in a fresh process.
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs available: {gpus}")

# For growth instead of a limit, use tf.config.experimental.set_memory_growth(gpu, True) per GPU.
if gpus:
    tf.config.set_logical_device_configuration(
        gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=4096)]
    )
```

### PyTorch

```python
import torch

# Check GPU availability
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

### JAX

```python
import jax

# For CPU only, uncomment this before starting JAX.
# jax.config.update("jax_platforms", "cpu")
print(jax.devices())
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
    print(f"{pred['branch_name']}: RMSE={pred['scores']['val']['rmse']:.4f}")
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
from nirs4all.utils.backend import is_available

for library in ("tensorflow", "torch", "jax"):
    if is_available(library):
        print(f"{library} is installed")
```

## Hyperparameter Tuning for Neural Networks

`finetune_params` also searches the architecture:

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
- [D01: PyTorch Models](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/03_deep_learning/D01_pytorch_models.py) - PyTorch integration with @framework
- [D02: JAX Models](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/03_deep_learning/D02_jax_models.py) - JAX/Flax integration with JIT
- [D03: TensorFlow Models](https://github.com/GBeurier/nirs4all/blob/main/examples/developer/03_deep_learning/D03_tensorflow_models.py) - TensorFlow/Keras models
```

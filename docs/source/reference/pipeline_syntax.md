# Writing a Pipeline in nirs4all

This guide explains all possible syntaxes for defining pipeline steps in nirs4all, from simple operators to complex model configurations with hyperparameter optimization.

---

## Table of Contents

1. [Overview](#overview)
2. [Pipeline vs Pipeline Generator](#pipeline-vs-pipeline-generator)
3. [Basic Step Syntaxes](#basic-step-syntaxes)
4. [Model Step Syntaxes](#model-step-syntaxes)
5. [Generator Syntaxes](#generator-syntaxes)
6. [Branching and Merging Keywords](#branching-and-merging-keywords)
7. [File Formats](#file-formats)
8. [Syntax Reference Table](#syntax-reference-table)
9. [Serialization Rules](#serialization-rules)

---

## Overview

A **pipeline** in nirs4all is a list of processing steps that transform data and train/apply models. Each step can be:
- A **transformer** (preprocessing, feature engineering)
- A **cross-validator** (data splitting strategy)
- A **model** (for training or prediction)
- A **visualization** (charts, reports)
- A **special operator** (resampling, augmentation)

Pipelines are defined in Python as lists, and can be saved/loaded from JSON or YAML files.

### Philosophy

nirs4all accepts **multiple syntaxes** for maximum flexibility:
- **Python objects** (class, instance, function)
- **String references** (paths of classes, names of charts)
- **Dictionaries** (explicit configuration with parameters)

### One step, several writings

These four steps are the same step:

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from n4m import roles

StandardScaler                                  # Class
StandardScaler()                                # Instance
"sklearn.preprocessing.StandardScaler"          # Path of the class
{"class": "sklearn.preprocessing.StandardScaler", "params": {}}
```

---

## Pipeline vs Pipeline Generator

### Pipeline Definition

A **pipeline definition** is a concrete list of steps that will be executed sequentially:

```python
pipeline = [
    MinMaxScaler(),
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
    PLSRegression(n_components=10)
]
```

This creates **one pipeline** that will be run **once**.

### Pipeline Generator Definition

A **pipeline generator** uses special syntax (`_or_`, `_range_`) to define **multiple pipeline variations**:

```python
pipeline_generator = [
    roles.SNV(),
    {"_or_": [roles.Detrend, roles.FirstDerivative, roles.Gaussian]},  # Creates 3 variations
    PLSRegression(n_components=10)
]
```

This creates **three pipelines**:
1. `SNV → Detrend → PLSRegression(...)`
2. `SNV → FirstDerivative → PLSRegression(...)`
3. `SNV → Gaussian → PLSRegression(...)`

**Generator keys**:
- `_or_`: Choose between alternatives (creates N pipelines)
- `_range_`: Sweep parameter values (creates M pipelines)
- `pick`: Limit combinations (for feature augmentation)
- `count`: Randomly sample N configurations

Core expands the generators before the first fit.

---

## Basic Step Syntaxes

### 1. Class Reference (Uninstantiated)

**Syntax**: Pass a Python class directly.

```python
from sklearn.preprocessing import StandardScaler

pipeline = [
    StandardScaler  # Class, not instance
]
```

**Behavior**: nirs4all instantiates with **default parameters**.



---

### 2. Instance with Parameters

**Syntax**: Pass an instantiated object.

```python
from sklearn.preprocessing import MinMaxScaler

pipeline = [
    MinMaxScaler(feature_range=(0, 1))  # Default value
]
```


**Example with non-default parameter**:
```python
MinMaxScaler(feature_range=(0, 2))  # Non-default
```


---

### 3. String - Module Path

**Syntax**: Full module path to a class.

```python
pipeline = [
    "sklearn.preprocessing.StandardScaler"
]
```

**Behavior**: Same as class reference - instantiated with defaults.



---

### 4. String - Chart

**Syntax**: The name of a chart.

```python
pipeline = [
    "chart_2d"  # The spectra that the next step receives
]
```

{doc}`/user_guide/visualization/in_pipeline_charts` lists the charts.

---

### 5. Object - Trained Transformer from a File

**Syntax**: The path of the file, alone or under `preprocessing` or `y_processing`.

```python
pipeline = [
    "scaler.joblib",
    {"preprocessing": "encoder.onnx"},
    PLSRegression(10),
]
```

**Behavior**: The run uses the operator as it is. No fold and no final training fits it again. See
[the trained files](#trained-files) for the formats.

To train a loaded object again with its parameters, give the object: `joblib.load("scaler.joblib")`. To keep the training of
an object in memory, write `nirs4all.trained(scaler)` or `FrozenEstimator(scaler)` of scikit-learn.

---

### 6. Dictionary - Explicit Configuration

**Syntax**: Dict with `class` and optional `params` keys.

```python
pipeline = [
    {
        "class": "sklearn.preprocessing.StandardScaler"
    }
]
```


**With parameters**:
```python
pipeline = [
    {
        "class": "sklearn.model_selection.ShuffleSplit",
        "params": {
            "n_splits": 3,
            "test_size": 0.25
        }
    }
]
```



---

### 7. Dictionary - Special Operators

**Syntax**: Dict with operator-specific keys (e.g., `y_processing`, `feature_augmentation`).

```python
pipeline = [
    {"y_processing": MinMaxScaler},  # Target variable scaling
    {"feature_augmentation": roles.Detrend}  # Feature engineering
]
```


---

## Model Step Syntaxes

Models have additional complexity due to:
- Custom naming
- Training parameters
- Hyperparameter optimization (finetuning)
- Support for functions (not just classes)

### 1. Model - Instance

**Syntax**: Pass a model instance directly.

```python
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    PLSRegression(n_components=10)
]
```


**Note**: If all params are default, serializes to just the class string:
```python
PLSRegression()  # All defaults
```



---

### 2. Model - Dict with Name

**Syntax**: Dict with `model` and `name` keys.

```python
pipeline = [
    {
        "model": PLSRegression(n_components=10),
        "name": "PLS_10_components"
    }
]
```


**Purpose**: Custom naming for tracking specific models in results.

---

### 3. Model - Dict with Class and Params

**Syntax**: Nested dict structure.

```python
pipeline = [
    {
        "model": {
            "class": "sklearn.cross_decomposition.PLSRegression",
            "params": {
                "n_components": 10
            }
        }
    }
]
```


**With defaults only**:
```python
pipeline = [
    {
        "model": {
            "class": "sklearn.cross_decomposition.PLSRegression"
        }
    }
]
```



---

### 4. Model - Function (Neural Network)

**Syntax**: Pass a function that returns a model.

```python
from nirs4all.operators.models.tensorflow.nicon import nicon

pipeline = [
    nicon  # Function that builds a TensorFlow model
]
```


---

(trained-files)=
### 5. Model - Trained Model from a File

**Syntax**: The path of the file, under `model` or alone.

```python
pipeline = [
    KFold(5),
    {"model": "ridge.joblib"},
]
```

**Behavior**: The run uses the model as it is and gives its scores. No fold trains it. If the model saw rows of this dataset before,
its validation and test scores are too good: the run warns about it.

| File | Needs |
|---|---|
| `.joblib`, `.pkl`, `.pickle` | The library of the model |
| `.h5`, `.hdf5`, `.keras`, the folder of a `SavedModel` | TensorFlow |
| `.pt`, `.pth`, `.ckpt` | PyTorch |
| The folder of an AutoGluon `TabularPredictor` | AutoGluon |
| `.onnx` | ONNX Runtime, as the package `onnxruntime` |
| `.n4a` | Nothing else: this is a model of nirs4all |
| `.rds` | R with the package `nirs4all`, and `NIRS4ALL_HOST_R` with the path of its `Rscript` |

Some files hold the weights of a network and not its layers. Say which class or function makes the network, with its parameters:

```python
{"model": {"file": "weights.pt", "class": "my_module.MyNetwork", "params": {"channels": 8}}}
```

`framework` names the library when the name of the file does not say it: `{"file": "model.bin", "framework": "joblib"}`.

A trained model also prepares the columns of another one. Under `preprocessing`, it gives its predictions, or its probabilities:

```python
pipeline = [{"preprocessing": "network.keras"}, KFold(5), Ridge()]
```

The `.n4a` of `result.export` holds the trained operator, so another machine does not need the first file. `nirs4all.predict("ridge.joblib", X)`,
`nirs4all.calibrate` and `nirs4all.robustness` take these files alone.

:::{warning}
Pickle, joblib, PyTorch, Keras and R files can run code when they open. Open only a file that you trust.
:::

To train the model of a file again with its parameters, give the object: `{"model": joblib.load("ridge.joblib")}`.

---

### 6. Model - With Training Parameters

**Syntax**: Dict with `model` and `train_params` keys (for neural networks).

```python
from nirs4all.operators.models.tensorflow.nicon import nicon

pipeline = [
    {
        "model": nicon,
        "train_params": {
            "epochs": 250,
            "batch_size": 32,
            "verbose": 0
        }
    }
]
```


---

### 6b. Model - With Architecture Parameters (Customizable NN)

**Syntax**: Dict with `model`, `model_params`, and optional `train_params` keys.

Use `model_params` to customize neural network architecture (filters, kernel sizes, etc.) at training time without finetuning.

```python
from nirs4all.operators.models.pytorch.nicon import customizable_nicon

pipeline = [
    {
        "model": customizable_nicon,
        "name": "CustomNN",
        "model_params": {           # Architecture parameters
            "filters1": 32,
            "filters2": 64,
            "kernel_size1": 9,
            "dropout_rate": 0.3
        },
        "train_params": {           # Training loop parameters
            "epochs": 250,
            "batch_size": 32,
            "lr": 0.001
        }
    }
]
```

**Key distinction**:
- `model_params`: Parameters passed to the **model builder function** (architecture)
- `train_params`: Parameters for the **training loop** (epochs, batch size, optimizer settings)


**💡 Tip**: This is useful when you know the optimal architecture and want to train without finetuning overhead.

---

### 7. Model - With Hyperparameter Optimization (Finetuning)

**Syntax**: Dict with `model`, optional `name`, and `finetune_params` keys.

```python
pipeline = [
    {
        "model": PLSRegression(),
        "name": "PLS-Finetuned",
        "finetune_params": {
            "n_trials": 20,
            "eval_mode": "mean",
            "sampler": "grid",
            "model_params": {
                'n_components': ('int', 1, 30),  # Tuple: (type, min, max)
            }
        }
    }
]
```

**Finetuning parameters**:
- `n_trials`: Number of optimization trials
- `eval_mode`: how the fold scores rank a trial: "mean" (default) or "best", the best single fold
- `sampler`: How the search chooses the next trial ("tpe", "random", "sobol", "lhs", "grid", "ternary", "ga", "pso", "cmaes" or "gp_ei")
- `model_params`: Dict of parameters to optimize
  - Value format: `(type, min, max)` for ranges
  - Or list `[value1, value2, ...]` for categorical


---

### 8. Model - Neural Network with Finetuning

**Syntax**: Combine function models with hyperparameter optimization.

```python
from nirs4all.operators.models.tensorflow.nicon import customizable_nicon

pipeline = [
    {
        "model": customizable_nicon,
        "name": "NN-Optimized",
        "finetune_params": {
            "n_trials": 30,
            "sampler": "tpe",
            "model_params": {
                "filters_1": [8, 16, 32, 64],      # Categorical choices
                "filters_3": [8, 16, 32, 64]
            },
            "train_params": {
                "epochs": 10,
                "verbose": 0
            }
        },
        "train_params": {
            "epochs": 250,  # Final training after optimization
            "verbose": 0
        }
    }
]
```

**Two-stage training**:
1. `finetune_params.train_params`: Used during **hyperparameter search** (fewer epochs)
2. `train_params`: Used for **final training** with best parameters (more epochs)

---

### 9. Model - Your Own Class

**Syntax**: Import the class, or give its import path as a string. The module must
be importable from the folder where Python runs.

```python
pipeline = [
    {"model": "my_model.MyAwesomeModel"}   # Class MyAwesomeModel in my_model.py
]
```

**Behavior**: Same as `from my_model import MyAwesomeModel` followed by
`{"model": MyAwesomeModel()}`. The class needs `fit` and `predict`.

---

## Generator Syntaxes

Generators allow automatic creation of **multiple pipeline variations** for experimentation.

### 1. `_or_` - Alternative Choices

**Syntax**: Dict with `_or_` key containing a list of choices.

```python
from n4m.roles import Detrend, FirstDerivative, Gaussian

preprocessing_options = [Detrend, FirstDerivative, Gaussian, roles.SNV]

pipeline = [
    {"_or_": preprocessing_options}  # Creates 4 pipelines (one per choice)
]
```

**Expands to**: 4 separate pipelines, each using one preprocessing method.

---

### 2. `_or_` with `count` - Random Sampling

**Syntax**: Add `count` key to limit number of generated pipelines.

```python
pipeline = [
    {"_or_": preprocessing_options, "count": 2}  # Randomly select 2
]
```

**Expands to**: 2 pipelines (randomly sampled from 4 options).

---

### 3. `_or_` with `pick` - Combinations

**Syntax**: Add `pick` key to select N items at once (creates combinations).

```python
pipeline = [
    {"_or_": preprocessing_options, "pick": 2}  # Choose 2 at a time
]
```

**Expands to**: All combinations of 2 items from 4 options = 6 pipelines:
- `[Detrend, FirstDerivative]`
- `[Detrend, Gaussian]`
- `[Detrend, roles.SNV]`
- `[FirstDerivative, Gaussian]`
- `[FirstDerivative, roles.SNV]`
- `[Gaussian, roles.SNV]`

---

### 4. `_or_` with `pick` Range - Variable Size

**Syntax**: Use tuple `(from, to)` for pick range.

```python
pipeline = [
    {"_or_": preprocessing_options, "pick": (1, 2)}  # 1 or 2 items
]
```

**Expands to**: All combinations of pick 1 + all combinations of pick 2 = 4 + 6 = 10 pipelines.

---

### 5. `_or_` with `pick` and `count` - Limited Combinations

**Syntax**: Combine `pick` and `count` to randomly sample from combinations.

```python
pipeline = [
    {"feature_augmentation": {
        "_or_": preprocessing_options,
        "pick": (1, 2),
        "count": 5  # Randomly pick 5 combinations
    }}
]
```

**Expands to**: 5 randomly sampled pipelines from all possible 1-2 item combinations.

---

### 6. `_or_` with Nested Arrays - Second-Order Combinations

**Syntax**: Use list `[outer_size, inner_size]` for nested combinations (sub-pipelines).

```python
pipeline = [
    {"feature_augmentation": {
        "_or_": preprocessing_options,
        "pick": [1, 2], "then_pick": 2  # 2 sub-pipelines, each with 1-2 items
    }}
]
```

**Behavior**:
1. Creates all **inner combinations** of 1-2 items
2. Selects **outer combinations** (choose 2 sub-pipelines)

**Example expansion**:
```python
[
    [[Detrend], [FirstDerivative]],
    [[Detrend], [Gaussian]],
    [[Detrend, FirstDerivative], [Gaussian, roles.SNV]],
    ...
]
```

**Note**: `pick` and `then_pick` give combinations: the order does not matter. For permutations, use `arrange` and `then_arrange`.

---

### 7. `_range_` - Numeric Parameter Sweep

**Syntax**: Dict with `_range_` key and model configuration.

```python
pipeline = [
    {
        "_range_": [1, 12, 2],  # Start, end, step
        "param": "n_components",
        "model": {
            "class": "sklearn.cross_decomposition.PLSRegression"
        }
    }
]
```

**Expands to**: 6 pipelines with `n_components` = 1, 3, 5, 7, 9, 11.

**Alternative syntax** (dict):
```python
{
    "_range_": {"from": 1, "to": 12, "step": 2},
    "param": "n_components",
    "model": PLSRegression
}
```

---

### 8. `_range_` with `count` - Sampled Range

**Syntax**: Add `count` key to randomly sample from range.

```python
pipeline = [
    {
        "_range_": [1, 30],  # 30 values
        "count": 10,         # Sample 10 randomly
        "param": "n_components",
        "model": PLSRegression
    }
]
```

**Expands to**: 10 pipelines with randomly selected `n_components` values from 1-30.

---

## Branching and Merging Keywords

Pipeline branching creates parallel processing paths, and merging combines their outputs.

### `branch` - Create Parallel Pipelines

**Syntax**: Dict with `branch` key containing list or dict of sub-pipelines.

```python
from n4m import roles
# List syntax (anonymous branches)
{"branch": [
    [roles.SNV()],                    # Branch 0
    [roles.MSC()],                    # Branch 1
    [FirstDerivative()],        # Branch 2
]}

# Dict syntax (named branches)
{"branch": {
    "snv": [roles.SNV()],
    "msc": [roles.MSC()],
    "derivative": [FirstDerivative()],
}}

```

**Behavior**: Creates one path per branch. Until a `merge`, the steps after `branch` run on every branch. Each branch
fits its own copy: here a PCA and a Ridge with its own search, for each of the two branches.

```python
pipeline = [
    KFold(n_splits=5),
    {"branch": [[roles.SNV()], [roles.MSC()]]},
    PCA(n_components=5),
    {"model": Ridge(), "finetune_params": {"n_trials": 20, "model_params": {"alpha": ("float_log", 1e-3, 1e2)}}},
]
```

A generator gives one branch for each choice: `{"branch": {"_or_": [roles.SNV(), roles.MSC()]}}`.

---

### `merge` - Combine Branch Outputs

**Syntax**: Dict with `merge` key for combining branch outputs.

```python
# Simple string syntax
{"merge": "features"}      # Join the columns of all branches
{"merge": "predictions"}   # Out-of-fold predictions, for stacking
{"merge": "all"}           # Both features and predictions
{"merge": "concat"}        # Predictions of all groups of a by_metadata branch

# Features of some branches, by position
{"merge": {"features": [0, 2]}}

# One entry per branch, by position
{"merge": {
    "predictions": [
        {"branch": 0, "select": "best", "metric": "rmse"},
        {"branch": 1, "select": {"top_k": 2}, "metric": "r2"},
        {"branch": 2, "select": "all", "aggregate": "mean"},
    ]
}}

# Features from some branches, predictions from others
{"merge": {
    "features": [0, 1],
    "predictions": [{"branch": 2, "select": "best", "metric": "rmse"}],
}}
```

**Selection strategies (for predictions):**
- `"all"` - All models in the branch (default)
- `"best"` - Best model by metric
- `{"top_k": N}` - Top N models by metric

**Aggregation strategies (for predictions):**
- `"separate"` - Each model as a separate feature (default)
- `"mean"` - Simple average
- `"weighted_mean"` - Weighted by validation scores

After `merge`, the pipeline continues with one path. {doc}`/user_guide/pipelines/merging`
lists the options that `run` refuses.

---

### `by_source` - Per-Source Preprocessing

Every step before the model reads each source alone. For example,
`[SNV(), KFold(3), {"model": Ridge()}]` normalizes the spectrum of each source,
then Ridge reads the sources side by side. To give the joined row to a step, write
`{"merge_sources": "concat"}` before it. Use a `by_source` branch to give
different steps to the sources.

**Syntax**: `branch` with `by_source` and `steps`, then a merge of the sources.

```python
from n4m import roles
pipeline = [
    KFold(n_splits=5),
    {"branch": {"by_source": True, "steps": {
        "source_0": [roles.SNV(), FirstDerivative()],
        "source_1": [roles.MSC()],
    }}},
    {"merge": {"sources": "concat"}},
    {"model": PLSRegression(n_components=10)},
]
```

Different steps for each source need a splitter. Name every source. The sources of a list are named `source_0`, `source_1`, … in
order. A list under `steps` applies the same steps to each source. `concat` joins
the prepared sources side by side: shape `(n, sum_of_features)`.

`stack` gives a network one channel for each source, `dict` keeps the sources apart, and a list keeps the sources that it
names. `run` refuses the keyword `source_branch` and the options `average` and `weights`. See {doc}`/user_guide/pipelines/multi_source`.

---

### Branching and Merging Examples

**Example: Multi-Preprocessing Fusion**
```python
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": {
        "snv": [roles.SNV()],
        "msc": [roles.MSC()],
        "derivative": [FirstDerivative()],
    }},
    {"merge": "features"},
    PLSRegression(n_components=10),
]
```

**Example: Two-Level Stacking**
```python
from n4m import roles
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": {
        "pls": [roles.SNV(), PLSRegression(5)],
        "rf": [roles.MSC(), RandomForestRegressor()],
    }},
    {"merge": "predictions"},
    Ridge(alpha=0.1),  # Meta-model
]
```

**Example: Multi-Source Pipeline**
```python
pipeline = [
    ShuffleSplit(n_splits=5, random_state=42),
    {"branch": {"by_source": True, "steps": {
        "source_0": [roles.SNV(), FirstDerivative()],
        "source_1": [StandardScaler()],
    }}},
    {"merge": {"sources": "concat"}},
    PLSRegression(n_components=15),
]
```

A branch can hold another branch with its merge, and a second branch can follow a merge.

---

## File Formats

Pipelines can be defined in Python, JSON, or YAML.

### Python Format

```python
pipeline = [
    MinMaxScaler(),
    ShuffleSplit(n_splits=5, random_state=42),
    PLSRegression(n_components=10)
]

result = nirs4all.run(pipeline, dataset, name="my_pipeline")
```

---

### JSON Format

**File**: `pipeline.json`

```json
{
    "pipeline": [
        {
            "class": "sklearn.preprocessing.MinMaxScaler"
        },
        {
            "class": "sklearn.model_selection.ShuffleSplit",
            "params": {
                "n_splits": 5
            }
        },
        {
            "class": "sklearn.cross_decomposition.PLSRegression",
            "params": {
                "n_components": 10
            }
        }
    ]
}
```

**Run**:
```python
result = nirs4all.run("pipeline.json", dataset, name="my_pipeline")
```

---

### YAML Format

**File**: `pipeline.yaml`

```yaml
pipeline:
  - class: sklearn.preprocessing.MinMaxScaler

  - class: sklearn.model_selection.ShuffleSplit
    params:
      n_splits: 5

  - class: sklearn.cross_decomposition.PLSRegression
    params:
      n_components: 10
```

**Run**:
```python
result = nirs4all.run("pipeline.yaml", dataset, name="my_pipeline")
```

---

### Generator in YAML

```yaml
pipeline:
  - class: sklearn.preprocessing.MinMaxScaler

  - feature_augmentation:
      _or_:
        - class: n4m:preprocessing.baselines.detrend
        - class: n4m:preprocessing.derivatives.first_derivative
        - class: n4m:preprocessing.smoothing.gaussian
      pick: [1, 2]
      count: 5

  - class: sklearn.model_selection.ShuffleSplit
    params:
      n_splits: 5

  - _range_: [1, 12, 2]
    param: n_components
    model:
      class: sklearn.cross_decomposition.PLSRegression
```

**Note**: Tuples in Python become **lists** in JSON/YAML:
- Python: `('int', 1, 30)` → YAML: `["int", 1, 30]`

---

## Syntax Reference Table

| Syntax | Example | Use Case |
|--------|---------|----------|
| **Class** | `StandardScaler` | Default params |
| **Instance (defaults)** | `StandardScaler()` | Default params |
| **Instance (default values)** | `MinMaxScaler(feature_range=(0,1))` | Explicit defaults |
| **Instance (custom)** | `MinMaxScaler(feature_range=(0,2))` | Non-default params |
| **String (module)** | `"sklearn.preprocessing.StandardScaler"` | Portable reference |
| **String (chart)** | `"chart_2d"` | Chart of the rows at this place |
| **Dict (explicit, defaults)** | `{"class": "sklearn.preprocessing.StandardScaler"}` | Full control |
| **Dict (explicit, params)** | `{"class": "...", "params": {...}}` | Full control |
| **Dict (operator)** | `{"y_processing": MinMaxScaler}` | Special operator |
| **Model + Name** | `{"model": PLSRegression(), "name": "PLS-10"}` | Named model |
| **Function** | `nicon` | NN builder |
| **Model + Train** | `{"model": nicon, "train_params": {...}}` | NN with config |
| **Model + Finetune** | `{"model": PLSRegression(), "finetune_params": {...}}` | HPO |
| **Generator (_or_)** | `{"_or_": [A, B, C]}` | Alternatives |
| **Generator (_range_)** | `{"_range_": [1, 10, 2], "param": "n", "model": ...}` | Param sweep |
| **Generator + pick** | `{"_or_": [...], "pick": 2}` | Combinations |
| **Generator + count** | `{"_or_": [...], "count": 5}` | Random sample |
| **Nested generator** | `{"_or_": [...], "pick": [1,2], "then_pick": 2}` | Sub-pipelines |
| **Branch** | `{"branch": [[A], [B]]}` | Parallel paths |
| **Branch (named)** | `{"branch": {"a": [A], "b": [B]}}` | Named parallel |
| **Merge features** | `{"merge": "features"}` | Combine X |
| **Merge predictions** | `{"merge": "predictions"}` | Stack OOF preds |
| **Merge (dict)** | `{"merge": {"features": [0], "predictions": [{"branch": 1, "select": "best", "metric": "rmse"}]}}` | Fine control |
| **Source branch** | `{"branch": {"by_source": True, "steps": {"source_0": [A], "source_1": [B]}}}` | Per-source |
| **Merge sources** | `{"merge": {"sources": "concat"}}` | Combine sources |

---

## Best Practices

### ✅ Do

1. **Use any syntax you prefer** - they all run the same step:
   - Class: `StandardScaler`
   - Instance with defaults: `StandardScaler()`
   - Instance with custom params: `MinMaxScaler(feature_range=(0, 2))`
   - String: `"sklearn.preprocessing.StandardScaler"`
   - Dict: `{"class": "sklearn.preprocessing.StandardScaler"}`

2. **Use dicts for portability**: `{"class": "...", "params": {...}}` works in JSON/YAML files

3. **Name important models**: `{"model": PLSRegression(), "name": "PLS-Best"}`

4. **Use generators for experimentation**: `{"_or_": [...], "count": 10}`

### ❌ Avoid

1. **Mixing syntaxes unnecessarily**: Choose one style per project
2. **Paths of private modules**: Write the public import path
3. **Large generators**: The number of variants multiplies with each nested `_or_`

---

## Examples

### Example 1: Simple Regression Pipeline

```python
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import ShuffleSplit
from sklearn.cross_decomposition import PLSRegression

pipeline = [
    MinMaxScaler(),
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
    PLSRegression(n_components=10)
]
```

### Example 2: Multi-Model Comparison

```python
pipeline = [
    MinMaxScaler(),
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
    {"model": PLSRegression(n_components=5), "name": "PLS-5"},
    {"model": PLSRegression(n_components=10), "name": "PLS-10"},
    {"model": PLSRegression(n_components=15), "name": "PLS-15"}
]
```

### Example 3: Preprocessing Exploration

```python
from n4m import roles

pipeline = [
    roles.SNV(),
    {"_or_": [roles.Detrend, roles.FirstDerivative, roles.Gaussian]},  # 3 variations
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
    PLSRegression(n_components=10)
]
# Expands to 3 pipelines
```

### Example 4: Hyperparameter Optimization

```python
pipeline = [
    MinMaxScaler(),
    {"y_processing": MinMaxScaler()},
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
    {
        "model": PLSRegression(),
        "name": "PLS-Optimized",
        "finetune_params": {
            "n_trials": 50,
            "sampler": "tpe",
            "model_params": {
                'n_components': ('int', 1, 30)
            }
        }
    }
]
```

### Example 5: Complex Generator

```python
from n4m import roles

pipeline = [
    {"feature_augmentation": {
        "_or_": [Detrend, FirstDerivative, Gaussian, roles.SNV],
        "pick": (1, 2),  # 1 or 2 preprocessing steps
        "count": 5        # Random sample 5 combinations
    }},
    MinMaxScaler(),
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
    {
        "_range_": [5, 20, 5],  # 5, 10, 15, 20
        "param": "n_components",
        "model": PLSRegression
    }
]
# Expands to 5 * 4 = 20 pipelines
```

### Example 6: Neural Network with Training Config

```python
from nirs4all.operators.models.tensorflow.nicon import customizable_nicon

pipeline = [
    MinMaxScaler(),
    {"y_processing": MinMaxScaler()},
    ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),
    {
        "model": customizable_nicon,
        "name": "CustomNN",
        "finetune_params": {
            "n_trials": 30,
            "sampler": "tpe",
            "model_params": {
                "filters_1": [8, 16, 32, 64],
                "filters_2": [8, 16, 32, 64]
            },
            "train_params": {
                "epochs": 10,  # Fast training during search
                "verbose": 0
            }
        },
        "train_params": {
            "epochs": 250,  # Full training with best params
            "verbose": 1
        }
    }
]
```

---

## Troubleshooting

### Error: "could not determine a constructor for the tag 'tag:yaml.org,2002:python/tuple'"

YAML has no tuple. Write a list: `{"n_components": ["int", 1, 30]}`. Some parameters of scikit-learn accept only a
tuple. Write `{tuple: [...]}` for them, here in JSON:

```json
{"class": "sklearn.preprocessing.MinMaxScaler", "params": {"feature_range": {"tuple": [0.1, 0.9]}}}
```

### Too many variants

Each generator multiplies the number of variants. Keep a part of them with `count`, or use fewer choices:
`{"_or_": [...], "count": 100}`.

### Error: "Failed to import module.ClassName"

**Cause**: Invalid class path or missing dependency.

**Solutions**:
1. Check import path: `from sklearn.preprocessing import StandardScaler` → class path is `sklearn.preprocessing.StandardScaler`
2. Ensure dependencies installed: `pip install scikit-learn tensorflow torch`
3. Use instance instead: `StandardScaler()` instead of `"sklearn.preprocessing.StandardScaler"`

---

## See Also

- {doc}`operator_catalog` - All built-in nirs4all operators
- {doc}`cli` - Command-line interface reference
- {doc}`/user_guide/preprocessing/index` - Preprocessing guide
- {doc}`/user_guide/pipelines/branching` - Pipeline branching guide
- {doc}`/user_guide/pipelines/merging` - Branch and source merging guide
- {doc}`/user_guide/pipelines/multi_source` - Multi-source data handling
- {doc}`/developer/architecture` - What each package does

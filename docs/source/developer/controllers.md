# Controller System

DAG-ML schedules training and prediction. Python controllers implement
host operations such as data augmentation and framework-specific model
adapters. Use `nirs4all.run` to submit a training pipeline.

## Overview

For a host callback, `StepParser` produces a `ParsedStep` and
`ControllerRouter` checks the registered controllers. The lowest priority
number wins. Class names break ties. Matching identifies the handler and
does not by itself authorize an execution profile.

For example, the registry recognizes a `KFold` splitter and an sklearn
model. Calling either controller directly via `StepRunner` would bypass
the graph's training scope, so those calls raise an error. To compare raw
and preprocessed split distances, move the distance splitter in the public
pipeline declaration. See {doc}`pipeline_architecture`.

## Controller Base Class

An internal `OperatorController` defines how to match a step, which
sources it supports and what it does with its assigned data. Prediction
support defaults to `False`. See the [method signatures](#controller-methods-reference).

## Controller Registry

Importing a module that uses `@register_controller` adds the decorated
class to the process-local registry. A second registration with the same
module and class name has no effect. Use a fresh process for a test
that changes the registry.

## Keyword System

### Keyword Types

`StepParser` distinguishes serialization keys (such as `class`), options
(such as `params`) and workflow keywords (such as `model`). See
`SERIALIZATION_OPERATORS`, `RESERVED_KEYWORDS` and `WORKFLOW_KEYWORDS`
in `nirs4all/pipeline/steps/parser.py` for the complete lists.

### Keyword Prioritization

The parser checks serialization keys first. Otherwise, it looks for
a workflow keyword in the order defined by `WORKFLOW_KEYWORDS`. If
none matches, it considers the first remaining non-reserved key.
The public DAG compiler separately checks whether it can execute the
requested operation.

## Built-in Controllers

### Transform Controllers

| Controller | Priority | Keywords/Matches |
|------------|----------|------------------|
| `TransformerMixinController` | 10 | sklearn TransformerMixin objects |
| `YTransformerMixinController` | 5 | `y_processing` keyword |
| `FeatureAugmentationController` | 10 | `feature_augmentation` keyword |

### Model Controllers

| Controller | Priority | Keywords/Matches |
|------------|----------|------------------|
| `SklearnModelController` | 6 | sklearn estimators, `model` keyword |
| `TensorFlowModelController` | 4 | TensorFlow/Keras models |
| `PyTorchModelController` | 4 | PyTorch models |
| `JaxModelController` | 4 | JAX/Flax models |
| `MetaModelController` | 5 | `MetaModel` instances |

### Data Controllers

| Controller | Priority | Keywords/Matches |
|------------|----------|------------------|
| `BranchController` | 5 | `branch` keyword |
| `MergeController` | 5 | `merge`, `merge_sources`, `merge_predictions` keywords |

DAG-ML runs the branches, merges and `MetaModel` steps of `nirs4all.run`. When called
directly, `BranchController` runs duplication branches, `MergeController` joins their
features or the sources of a dataset, and both refuse the other forms with a
`NotImplementedError`, as `MetaModelController` always does.

### Splitter Controllers

| Controller | Priority | Keywords/Matches |
|------------|----------|------------------|
| `CrossValidatorController` | 10 | Splitter objects such as KFold |
| `FoldFileLoaderController` | 9 | Supported fold files |

## Writing Custom Controllers

### Step-by-Step Guide

Use the [public transformer example](../user_guide/python/index.md#custom-operators)
to add a Python transformation. The example below is for contributors
testing a callback inside the Python host. It reports the number of
selected rows for a single source and leaves the dataset unchanged.

```python
from nirs4all.controllers import OperatorController, register_controller
from nirs4all.pipeline.execution.result import StepOutput


@register_controller
class RowCountController(OperatorController):
    priority = 45

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == "row_count"

    @classmethod
    def use_multi_source(cls):
        return False

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        rows = dataset.x(context.selector, "2d")
        return context, StepOutput(metadata={"row_count": len(rows)})
```

### Important Considerations

#### Keyword Rules

Keep callback names distinct from built-in keywords, parser options and
serialization keys. Passing `{"row_count": True}` to `nirs4all.run` in
the example above would raise `[run/unsupported_shape]`. A new public
operation requires explicit support in the recipe and execution contracts.

#### Priority Guidelines

Choose the priority after comparing the handlers that can match the
same input. Keep custom matching narrow and test collision cases with
the built-in handlers.

#### Prediction Mode

Declare `supports_prediction_mode()` only for callbacks that can run on
fresh data. Persist any required fitted state, and verify that standalone
prediction uses it without fitting. Bundle replay also requires an explicit
serialization and loading contract for the chosen profile.

### Real-World Examples

#### Example 1: Baseline Correction

[Preprocessing basics](https://github.com/GBeurier/nirs4all/blob/main/examples/user/03_preprocessing/U01_preprocessing_basics.py)
combines `Detrend` with scatter correction and a Savitzky–Golay derivative.
Use the Methods role for the numerical transform.

#### Example 2: Outlier Detection

[Sample filtering](https://github.com/GBeurier/nirs4all/blob/main/examples/user/05_cross_validation/U03_sample_filtering.py)
compares several `YOutlierFilter` configurations and records exclusions.
Keep target-based decisions within the training population. Prediction
on new spectra must work without target values.

## Controller Methods Reference

### `matches(cls, step, operator, keyword) -> bool`

Determines if this controller should handle the step.

**Parameters:**
- `step`: Original step configuration (dict, string, or object)
- `operator`: Deserialized operator (if any)
- `keyword`: Extracted keyword (e.g., "model", "preprocessing")

**Returns:** `True` if this controller should handle the step

### `use_multi_source(cls) -> bool`

Indicates if the controller supports multi-source datasets.

**Returns:** `True` if the controller can process datasets with multiple feature sources

### `supports_prediction_mode(cls) -> bool`

Indicates if the controller should execute during prediction mode.

**Returns:** `True` if the controller should run when loading bundles or making predictions on new data

### `execute(...) -> Tuple[ExecutionContext, StepOutput]`

Executes the step logic.

**Parameters:**
- `step_info`: Parsed step containing operator, keyword, and metadata
- `dataset`: SpectroDataset to operate on
- `context`: ExecutionContext with pipeline state
- `runtime_context`: RuntimeContext with infrastructure (workspace, logging)
- `source`: Data source index (-1 for all sources)
- `mode`: "train" or "predict"
- `loaded_binaries`: Pre-loaded artifacts for prediction mode
- `prediction_store`: External store for model predictions

**Returns:** Tuple of (updated context, StepOutput with artifacts)

## Testing Custom Controllers

Run this after defining `RowCountController` in the same interpreter.

```python
from nirs4all.pipeline.steps.parser import StepParser
from nirs4all.pipeline.steps.router import ControllerRouter

step = {"row_count": True}
parsed = StepParser().parse(step)
handler = ControllerRouter().route(parsed, step)
assert isinstance(handler, RowCountController)
```

This checks dispatch alone. To check selection, create a dataset with
eight training rows and two external rows. Only the eight selected rows
should contribute to the count.

```python
import numpy as np
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext

data = SpectroDataset(name="example")
data.add_samples(np.ones((8, 4)), {"partition": "train"})
data.add_samples(np.zeros((2, 4)), {"partition": "test"})
context = ExecutionContext()
context.selector.partition = "train"
runtime = RuntimeContext(pipeline_uid="demo", operation_count=0)
_, out = handler.execute(parsed, data, context, runtime)
assert out.metadata == {"row_count": 8}, out.metadata
```

For a public integration, exercise the
real run and reopen the saved state in another process. Check predictions
against a reference with fitting disabled during replay.

## See Also

- {doc}`architecture` - High-level architecture overview
- {doc}`/reference/pipeline_syntax` - Complete pipeline syntax reference
- {doc}`/user_guide/pipelines/branching` - User-facing branching documentation
- {doc}`/examples/index` - Working examples

**Source files:**
- `nirs4all/controllers/registry.py` - Controller registration
- `nirs4all/controllers/controller.py` - Base controller class
- `nirs4all/controllers/transforms/` - Transform controllers
- `nirs4all/controllers/models/` - Model controllers

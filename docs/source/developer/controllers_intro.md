# Controllers Introduction

DAG-ML schedules fitting, evaluation and selection for
`nirs4all.run`. Use `nirs4all.predict` to apply the fitted state to new
data. Python adapters prepare inputs and call supported estimators,
transformers and data operations within the assigned scopes.

## Controller Philosophy

The pipeline declares the operation and its position. DAG-ML determines
which rows a model or transformer may fit, and which rows it may
transform or predict. The adapter implements the operation for its
framework while respecting that scope.

## Why Not Just Execute Directly?

Calling an estimator's `fit` on all available data skips the pipeline's
fold boundaries. Submit the pipeline through the public entry point.
This example runs a scaler and PLS regression inside three folds.

```python
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all

X = np.random.default_rng(42).normal(size=(30, 8))
y = X[:, 0] + 0.3 * X[:, 1]
with nirs4all.run(
    [StandardScaler(), KFold(n_splits=3), PLSRegression(n_components=2)],
    (X, y),
    engine="dag-ml",
    refit=False,
    save_artifacts=False,
    save_charts=False,
    verbose=0,
) as result:
    print(result.cv_best_score)
```

The general `dag-ml` profile supports admitted Python estimators and
compositions. The `native` profile requires its own portable recipe
contract. Both reject requests outside their supported profiles.

## Controller Registration Model

`@register_controller` adds a Python class to the registry used by
`ControllerRouter`. `StepRunner` uses that router for internal operations
such as augmentation and fitted preprocessing replay. Public DAG
lowering follows the supported recipe and adapter contracts. Registering
a class or matching a new keyword only changes internal dispatch.

## Controller Base Contract

An internal `OperatorController` implements `matches`, `use_multi_source`
and `execute`. It can declare prediction-mode support separately.
`execute` receives the parsed step, dataset, execution context and runtime
context. It returns the updated context with artifacts or a `StepOutput`.
See [Controller System](controllers.md) for the interface.

## Controller Families

### Transform Controllers

Transform controllers handle feature and target processing. DAG model
tasks use supported transformations scoped to their assigned rows.

### Model Controllers

The registry recognizes model types, and some framework adapters reuse
controller fit and predict primitives. Direct model execution through
`StepRunner` raises an error. Submit training through `nirs4all.run`.

### Data-Flow Controllers

Host operations include augmentation, tags, exclusions and feature
preparation. DAG-ML schedules supported branches and merges according to
the pipeline declaration.

### Splitter Controllers

`CrossValidatorController` and `FoldFileLoaderController` retain their
registry matches. Run a splitter or a fold file through `nirs4all.run`.
Direct local execution refuses both forms.

### Chart Controllers

Chart controllers render host diagnostics. A fold chart displays the
membership supplied by the run.

### Fallback Controller

`DummyController` logs unknown internal step matches. Unsupported public
recipes fail at the DAG boundary.

## Controller Family Map

The [pipeline architecture](pipeline_architecture.md) traces the DAG
scheduler, host operations and result projection.

## Controller Interaction Patterns

### Dataset Interaction

A host operation can read or update features, targets or metadata for its
assigned data view. Preserve row identities and their alignment.

### ExecutionContext Interaction

Internal operations use the context's selector for partition, processing,
layout and branch information. DAG tasks receive their authorized views
and fold identities through the task contract.

### Artifacts Interaction

The producer persists fitted state for replay. A replay operation loads
the captured state and applies it to new observations.

## Controller Priority Strategy

Within the internal router, the lowest numeric priority wins. Class
names break ties between controllers with the same priority.

## Controller Extension Pattern

(step-1-define-controller-class)=
(step-2-implement-execute-logic)=
(step-3-register-and-import)=

Use an existing estimator adapter when it covers the model. For a custom
Python transform, use the admitted sklearn contract with `fit`,
`transform` and `get_params`, an importable class and constructor
parameters that round-trip through the recipe. Check the real public
training and replay paths for the intended composition.

## Controller Extension Examples

(example-1-custom-transform-controller)=
(example-2-custom-keyword-controller)=

For an explicit process-worker integration, the SDK checkout includes
two installed-package examples using a provisional worker interface.

- [Packaged Ridge](https://github.com/GBeurier/nirs4all/tree/main/examples/developer/packaged_regressor)
  delegates fitting and state serialization to Methods.
- [Packaged SGD](https://github.com/GBeurier/nirs4all/tree/main/examples/developer/packaged_sgd)
  trains one scikit-learn estimator on successive chunks within an
  authorized fit and stores prediction state as JSON.

The host approves the worker's local interpreter, installation and
module. DAG-ML binds the declaration to the model node. Worker
installation and selection are explicit in both examples.

## Extension Quality Guidelines

Check feature and target alignment, fold-local fitting, and prediction
from the saved state. Test an unsupported configuration for refusal.
Install only worker packages you trust. Worker processes run with the
permissions of the launching account.

## Advanced Topics

The [data workflow](../concepts/data_workflow.md) explains how datasets
carry multiple sources and how processing state is selected. The
[pipeline workflow](../concepts/pipeline_workflow.md) explains branch
and fold execution.

## Next Steps

See [Controller System](controllers.md) for registry internals and the
[public interface reference](../reference/public_interfaces.md) for
supported entry points.

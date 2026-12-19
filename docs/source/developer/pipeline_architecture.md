# Pipeline Architecture Overview

## Public Training and Inference

Use the module-level API for public training, prediction, and explicit
retraining. The following example exports a supported general DAG result and
predicts from its captured fitted state.

```python
import nirs4all

with nirs4all.run(pipeline, dataset, engine="dag-ml") as result:
    archive = result.export("model.n4a")

prediction = nirs4all.predict(model=archive, data=X_new, engine="dag-ml")
```

Follow `nirs4all/api/run.py` to `pipeline/dagml/public_batch.py` and
`run_backend.py`. The backend normalizes the declaration, admits a supported
shape, and prepares feature and target views with sample identity. Profile
admission happens before execution. The in-process adapter and CLI routes
execute admitted graphs through DAG-ML. For portable Methods training and
archive prediction, use the relevant `native` contract in
{doc}`../reference/public_interfaces`.

DAG-ML schedules validation and full-training REFIT for supported requests.
Learned preprocessing must follow the fit scope of the model that consumes it.
For example, the representation at a distance splitter determines the split
geometry. Each learner then fits its own preprocessing on its training rows.
The SDK projects owner predictions and scores and retains fitted state only for
the scopes that were captured. See {doc}`../reference/workspace` for replay and
for the distinction between score evidence and fitted state.

## Data Flow

```mermaid
flowchart TD
    Run[Public run] --> Admission[Profile and shape admission]
    Admission --> Views[Dataset views and sample relations]
    Views --> Plan[Graph and fold plan]
    Plan --> DAG[DAG-ML runtime]
    DAG --> Methods[Native Methods controllers]
    DAG --> Host[Admitted Python host callbacks]
    DAG --> Result[Predictions, scores and REFIT state]
```

The retired Python scheduler and its refit executor remain comparison
implementations under `tests/`. Use `StepRunner` for individual host
callbacks such as augmentation, fitted transformation replay and controller
tests. Built-in split, fold-file and model controllers refuse direct
execution. Pass the ordered steps to `nirs4all.run` so DAG-ML owns the
training, validation and refit populations. The splitter may precede,
separate or follow supported feature transformations.

## Keyword and Controller System

### Step Configuration Parsing

`StepParser` represents a step as `ParsedStep`, including its operator,
keyword, original declaration, and metadata. A controller can receive a direct operator
or a step declaration.

```python
from sklearn.preprocessing import StandardScaler

direct = StandardScaler()
workflow = {"preprocessing": StandardScaler()}
serialized = {"class": "sklearn.preprocessing.StandardScaler"}
chart = "chart_2d"
subpipeline = [direct, workflow]
```

In a dictionary, the parser checks serialized component keys such as
`class`, `function`, and `instance` first. It then checks its ordered workflow
keys such as `model` and `preprocessing`, followed by the first non-reserved
custom key. Configuration fields such as `params`, `fit_inputs`, and
`force_layout` remain separate from the operator keyword. The complete lists
live in `pipeline/steps/parser.py`. See {doc}`../reference/pipeline_syntax`
for the public declaration formats.

### Controller Matching

`ControllerRouter` calls the registered classes' `matches()` methods and
selects a match by numeric priority, lowest number first. Equal priorities
are ordered by class name. The selected `OperatorController` receives the
parsed step, dataset, and contexts and returns the updated context and its
step result. `supports_prediction_mode()` controls whether `StepRunner`
invokes that controller during prediction or explanation.

## Adding a Controller

The following example demonstrates registry and step execution in a
controller-level test. Public admission of a new keyword is a separate
profile change.

```python
from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.registry import register_controller
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
from nirs4all.pipeline.execution.result import StepOutput
from nirs4all.pipeline.steps.step_runner import StepRunner


@register_controller
class ProbeController(OperatorController):
    priority = 45

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == "probe_rows"

    @classmethod
    def use_multi_source(cls):
        return True

    def execute(
        self, step_info, dataset, context, runtime_context,
        source=-1, mode="train", loaded_binaries=None, prediction_store=None,
    ):
        updated = context.copy()
        updated.custom["probe_rows"] = dataset.num_samples
        return updated, StepOutput()


dataset = SpectroDataset("controller_test")
runner = StepRunner(mode="train", show_spinner=False)
step = runner.execute(
    {"probe_rows": True},
    dataset,
    ExecutionContext(),
    RuntimeContext(step_runner=runner, save_artifacts=False, save_charts=False),
)
assert step.updated_context.custom["probe_rows"] == dataset.num_samples
```

Use a supported existing operator when the selected profile already covers
the operation. For a new operation, identify the scientific owner and extend
the profile adapter and capability checks alongside the implementation.

## Testing Custom Extensions

- Verify parser keyword selection, controller matching, and priority order.
  See `tests/unit/pipeline/steps/test_custom_extensibility.py`.
- Check the controller's context and dataset updates, named artifacts, and
  behavior in prediction mode.
- Exercise the public route with the profile selected explicitly. Include an
  unsupported shape and prove fit scope, sample alignment, and cold replay
  where the operation affects them.

See {doc}`architecture`, {doc}`controllers` and {doc}`outputs_vs_artifacts`.

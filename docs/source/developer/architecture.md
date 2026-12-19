# Architecture Overview

The Python SDK accepts pipeline and dataset specifications, prepares requests
for their owners, and exposes scores, predictions, and fitted state.

## System Overview

```mermaid
flowchart TD
    A[nirs4all.run] --> B[Profile selection]
    B --> C[General DAG request]
    B --> D[Portable Methods request]
    C --> E[DAG-ML execution]
    D --> E
    E --> F[Methods kernels or admitted host controllers]
    E --> G[Fold, selection and REFIT evidence]
    F --> G
    G --> H[SDK results and profile-specific persistence]
```

## Key Components

- **Public API.** `nirs4all/api/run.py` and `api/run_selection.py` select the
  requested or eligible profile before execution. Use
  `nirs4all.run(pipeline, dataset, engine="dag-ml")` for the general DAG profile.
  The portable Methods profile uses `engine="native"` and its own input and
  archive contracts.
- **General DAG dispatch.** `pipeline/dagml/public_batch.py` dispatches accepted
  combinations of pipeline and dataset specifications. `run_backend.py`
  materializes the inputs and selects a supported route through `run_paths.py`.
  DAG-ML owns scheduling, cross-validation, selection, and full-training REFIT.
  The SDK supplies host adapters and projects the resulting score evidence.
- **Operators.** Methods supplies native numerical kernels. The SDK supplies
  supported Python preprocessing and estimator adapters, including framework
  integrations. `dagml/node_runner.py` implements Python task callbacks for
  admitted graph nodes.
- **Controller steps.** `StepRunner`, `StepParser`, and `ControllerRouter`
  remain in `pipeline/steps/`. The SDK uses them in selected operations, such
  as preparing augmentation and its preprocessing prefix. The parser
  normalizes a step and the router chooses a registered controller. Some callers,
  including chart projection, select their own controller for a specific task.
- **Results and persistence.** The SDK exposes scored results through
  `RunResult` and captured replay through `nirs4all.predict` or a loaded session.
  Core owns the `.n4a` container and native project catalog. Storage supports
  different profiles for Python-host state, portable Methods state, and
  results-only history.

See {doc}`../reference/public_interfaces` for the accepted inputs and operations
of each profile.

## Data Flow

`SpectroDataset` carries feature sources, targets, metadata, sample identities,
and any declared partitions or folds. The SDK adapts those inputs to the
selected execution contract. Fold membership and predictions must stay aligned
by identity through filtering, augmentation, and replay.

Host controllers receive an `ExecutionContext` with a `DataSelector` for the
current view, a `PipelineState` for execution state, and `StepMetadata` for
step-local facts. Use context helpers such as `with_partition` and
`with_metadata` when changing the view or step state. `RuntimeContext` supplies
execution resources such as the artifact registry, artifact provider, and
trace recorder.

## Directory Structure

| Area | Source |
| --- | --- |
| Public training, prediction, session and retraining | `nirs4all/api/` |
| General DAG request preparation, execution and projection | `nirs4all/pipeline/dagml/` |
| Pipeline declarations, serialization and controller context | `nirs4all/pipeline/config/`, including `pipeline_config.py` and `context.py` |
| Step parsing, routing and controller implementation | `nirs4all/pipeline/steps/` and `nirs4all/controllers/` |
| Controller result types and artifact handling | `nirs4all/pipeline/execution/result.py` and `step_artifacts.py` |
| SDK workspaces, replay and model bundles | `nirs4all/pipeline/storage/` and `nirs4all/pipeline/bundle/` |

The historical `PipelineOrchestrator`, `PipelineExecutor`, `ExecutorBuilder`
and Python refit implementation live under `tests/` as comparison witnesses.
`pipeline/execution/executor.py` retains the serialized `_StepArtifactValue`
type at its original import path for readers of fitted state.

## Extension Points

Use the owner contract for new capabilities. An SDK controller module can
register a host handler with `@register_controller`. Registration affects
controller routing within the SDK. Public DAG admission follows the selected
profile and its supported operators. Test the admitted route and its refusal
case separately, with fold, target and fitted-state checks when the change
affects training.

## See Also

- {doc}`pipeline_architecture` for public execution flow and controller-level examples.
- {doc}`controllers` for the Python controller interface.
- {doc}`outputs_vs_artifacts` for scoped persistence and developer-facing outputs.
- {doc}`../reference/pipeline_syntax` for pipeline declarations and {doc}`../user_guide/pipelines/branching` for branching.

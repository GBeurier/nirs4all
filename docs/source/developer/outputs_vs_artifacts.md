# Outputs vs Artifacts: Serialization Architecture

## Overview

Artifacts are fitted state used for replay, such as models and transformers.
Outputs are files for inspection, such as chart images, HTML reports, and
numeric CSV. Scores and prediction arrays are result evidence. A score-only
result can retain those arrays while omitting replayable fitted state.

## Public DAG Persistence

The two save flags control model persistence and chart saving independently.

```python
import nirs4all

result = nirs4all.run(
    pipeline=pipeline,
    dataset=dataset,
    engine="dag-ml",
    workspace_path="runs/calibration",
    save_artifacts=True,
    save_charts=False,
)
```

- `save_artifacts=True` requests persistence of the supported captured fitted
  state. `save_artifacts=False` omits default model persistence. An explicit
  results path or workspace can still write run evidence, according to the
  chosen profile.
- `save_charts=True` writes supported requested chart steps. `plots_visible`
  controls interactive display separately. The general DAG chart projector
  writes run-specific reports under `<workspace>/charts/<id>/`. Their HTML
  paths are in each dataset result's `chart_reports` metadata. The reports
  can link to the image, numeric CSV, and JSON describing the plotted scope.
- For a general run in an SDK workspace, `workspace_projection.py` persists
  metadata and predictions through `WorkspaceStore`. Where the profile writes
  native results, look under `<workspace>/native_results/<run_id>/` or the
  explicit `results_path` for the manifest, score set, prediction Parquet,
  and any captured REFIT artifacts.
- Existing Core projects use the admitted project publication route. Follow
  {doc}`../reference/workspace` to query an experiment or replay explicitly
  trusted host state. The Core project layout is distinct from the SDK store.

For supported model exports, use `result.export("model.n4a")` and
`nirs4all.predict(model=archive, data=X_new, engine="dag-ml")` for general
Python-host replay. The export uses captured fitted state. Call
`nirs4all.retrain` when a new fit is intended. Use a trusted producer when
loading Python-host state. See {doc}`../user_guide/deployment/export_bundles`
for format-specific examples.

## Controller Outputs

`pipeline/execution/result.py` defines `StepOutput`. Its `artifacts` and
`outputs` fields both hold lists. A fitted step and a chart step populate different fields.

```python
from nirs4all.pipeline.execution.result import StepOutput


def fitted_step_output(context, fitted_model):
    return context, StepOutput(artifacts=[(fitted_model, "model", "joblib")])


def chart_step_output(context, png_bytes):
    return context, StepOutput(outputs=[(png_bytes, "spectral_plot", "png")])
```

A fitted artifact tuple carries the object, producer name, and format hint.
An output tuple carries the data, filename hint, and extension.
`StepOutput.metadata` can carry details for a caller, such as the samples
plotted by a chart controller.

For the host controller paths that use it, `StepRunner` returns the updated
context and the controller's outputs in a `StepResult`. Tuple artifacts
returned in a controller's artifact list are processed while the producing
step or branch still owns the trace. `process_step_artifacts` uses the
active registry or store with the caller's persistence settings. The
registry can also receive artifacts directly from controllers that own
fitted transformer persistence. The SDK keeps the serialized
`_StepArtifactValue` type at its original import path for older fitted
payloads.

The general DAG chart projector calls the chart controller on a captured
feature view and writes the presentation files. Returning `StepOutput` in a
controller-level test exercises the return contract. Public persistence is
verified by the caller's supported DAG route.

## See Also

- {doc}`architecture` for SDK and owner boundaries.
- {doc}`controllers` for the controller interface.
- {doc}`artifacts_internals` and {doc}`../reference/workspace` for storage and replay.

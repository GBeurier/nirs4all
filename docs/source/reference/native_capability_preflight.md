# Native Capability Preflight

This page is the public capability matrix for the locally qualified R2/R4
candidate. It does not announce a published package or installer. Release
availability and exact artifact digests remain controlled by the signed release
manifest.

The general API selects a profile before fitting. Unsupported operations
fail closed. Direct calls and Studio both refuse legacy execution.

## Check capabilities before execution

The following checks do not train a model or run a scientific operation:

```python
from nirs4all.api.explain import explain_preflight
from nirs4all.api.generate import generate_preflight
from nirs4all.api.retrain import retrain_preflight

decisions = [
    retrain_preflight(mode="full", engine="native"),
    explain_preflight(engine="native"),
    generate_preflight(engine="native"),
]

for decision in decisions:
    print(decision.to_dict())
    # Call decision.require() only when refusal should raise.
```

Static pipeline consumers can inspect syntax and effect support without loading
a dataset:

```console
nirs4all keyword-registry --schema
nirs4all keyword-registry
```

The registry preflights declared syntax and effects. Dynamic constraints are
still checked at the `run()` boundary before the affected scientific operation.

## Limitations and their preflight

| Public limitation | Preflight | Refusal/remediation |
| --- | --- | --- |
| Explicit and ambient `legacy` and `dual` requests are forbidden. | Resolve the requested profile with `nirs4all.pipeline.engine.resolve_engine(...)`. | `ExecutionProfileError` identifies the forbidden profile. |
| `allow_fallback=True` is not an execution route. | Call `resolve_engine(engine, allow_fallback=True)` before preparing data. | Both selectors refuse it. |
| Archive V2 native training accepts raw PLS or exact row-wise SNV (`ddof=0`) -> Savitzky-Golay (`mode="interp"`, `deriv=0`, `delta=1`) -> PLS, with KFold and explicit target names for multi-target data. | Use the keyword registry for static syntax, then call `run(..., engine="native")`; its compiler validates the complete shape before fitting. | `NativeArchiveTrainingError` describes the unsupported shape. Simplify the pipeline or select a supported DAG-ML profile. |
| `dag-ml` covers more of the pipeline language but not every operator shape. | Inspect the keyword registry, then use `run(..., engine="dag-ml")`; runtime validation occurs before the unsupported effect executes. | A structured `RtError` reports the missing capability and mitigation. There is no fallback. |
| A legacy Archive V1 loaded into a default-native `Session` is not silently replayed. | Inspect/convert it with `nirs4all-tools` before prediction. | Native prediction reports `legacy_archive_conversion_required`. Convert to a supported portable contract. |
| Retrain support depends on mode, engine, plugin selector, session state, and bundle contents. | `retrain_preflight(...).to_dict()` checks the mode and selector without opening the source. Execution also validates the fitted source. | For captured Python predictors, `engine="dag-ml"` supports full retraining and transfer with frozen preprocessing. Native Methods refit requires a supported native parent. Finetune and unknown plugins are refused. |
| Explain and synthetic generation remain Python-host features during this window. | `explain_preflight(...)` and `generate_preflight(...)`. | Use `engine="dag-ml"` for the supported Python library plugin. |
| Studio accepts only its bounded JSON scientific-job contract. It does not expose arbitrary Python objects, paths, workspaces, schedulers, HTTP, or persistence to CPython. | Validate through `studio_scientific_job_v1`; it checks the strict profile and complete request before execution. | `StudioScientificJobError` returns a stable code to the Rust control plane. No Python HTTP service or product fallback is started. |

Conversion tooling has a separate deterministic result contract: exit `0` means
success, `10` means unsupported input, and `20` means corrupt or structurally
invalid input. Conversion never mutates its source. See the
{doc}`/migration/python-to-native` guide before moving a rollback archive.

## Related contracts

- {doc}`public_interfaces` — complete Python and Studio boundary surfaces.
- {doc}`native_conformal_finetuning_release_audit` — bounded native tuning and
  conformal capability audit.
- {doc}`/migration/python-to-native` — explicit inspection and conversion flow.

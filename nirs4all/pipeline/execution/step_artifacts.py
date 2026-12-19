"""Handle controller step artifacts without constructing a pipeline executor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
    from nirs4all.pipeline.execution.preprocessing import PreprocessingReplay


def unpack_step_artifact(name: str, artifact: Any) -> tuple[str, Any]:
    """Resolve the fitted value and the producer's lookup name."""
    from nirs4all.pipeline.execution.executor import _StepArtifactValue

    return (artifact.name, artifact.value) if isinstance(artifact, _StepArtifactValue) else (name, artifact)


def process_step_artifacts(
    artifacts: list[Any],
    *,
    step_number: int,
    save_artifacts: bool,
    runtime_context: RuntimeContext | None = None,
    store: Any = None,
    branch_id: int | None = None,
    branch_name: str | None = None,
    context: ExecutionContext | None = None,
    replay: PreprocessingReplay | None = None,
) -> list[Any]:
    """Record fitted values and return the metadata for the active step."""
    from nirs4all.pipeline.execution.result import ArtifactMeta
    from nirs4all.pipeline.storage.artifacts.types import ArtifactRecord

    if runtime_context:
        store = runtime_context.store
    if replay is not None:
        replay.artifacts[step_number] = [(item[1], item[0]) for item in artifacts if isinstance(item, tuple) and len(item) >= 3]

    processed: list[Any] = []
    for artifact in artifacts:
        if isinstance(artifact, ArtifactRecord):
            processed.append(artifact.to_dict())
        elif isinstance(artifact, (ArtifactMeta, dict)):
            if branch_id is not None and isinstance(artifact, dict):
                artifact = {**artifact, "branch_id": branch_id, "branch_name": branch_name}
            processed.append(artifact)
        elif isinstance(artifact, tuple) and len(artifact) >= 2:
            obj, name = artifact[0], artifact[1]
            format_hint = artifact[2] if len(artifact) > 2 else None
            registry = getattr(runtime_context, "artifact_registry", None)
            if registry is not None and save_artifacts and runtime_context is not None:
                from nirs4all.controllers.transforms.transformer import TransformerMixinController
                from nirs4all.pipeline.config.context import ExecutionContext
                from nirs4all.pipeline.execution.executor import _StepArtifactValue

                record = TransformerMixinController()._persist_transformer(
                    runtime_context=runtime_context,
                    transformer=_StepArtifactValue(name, obj, replay),
                    name=name,
                    context=context or ExecutionContext(),
                    processing_index=runtime_context.next_processing_index(),
                    format_hint="joblib",
                )
                processed.append(record.to_dict())
            elif store and save_artifacts:
                if branch_id is not None:
                    name = f"{name}_b{branch_id}"
                artifact_id = store.save_artifact(
                    obj=obj,
                    operator_class=name,
                    artifact_type="step_artifact",
                    format=format_hint or "joblib",
                )
                processed.append({
                    "artifact_id": artifact_id,
                    "name": name,
                    "step_number": step_number,
                    "branch_id": branch_id,
                    "branch_name": branch_name,
                })
    return processed

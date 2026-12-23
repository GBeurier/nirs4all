"""Inputs that Studio needs to show one run, read from a workspace.

Dataset links, display names and presentation stay in Studio.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast


def _studio_splitter_config_payload(expanded_config: Any) -> dict[str, Any] | None:
    """Serialize the library-owned splitter projection for one pipeline."""
    from nirs4all.pipeline.analysis.splitter_config import extract_splitter_config

    splitter = extract_splitter_config(expanded_config)
    if splitter is None:
        return None
    return {
        "splitter_class": splitter.splitter_class,
        "reference": splitter.reference,
        "n_splits": splitter.n_splits,
        "shuffle": splitter.shuffle,
        "random_state": splitter.random_state,
        "test_size": splitter.test_size,
        "group_by": splitter.group_by,
    }


def studio_run_detail_http_inputs_v1(
    workspace_path: str | Path, run_id: str, *, expected_workspace_id: str | None = None, expected_revision: int | None = None,
) -> dict[str, Any] | None:
    """Return the Store/library-owned inputs for Studio run-detail HTTP.

    This is not the complete HTTP response. Dataset linking, Studio's CV label
    vocabulary, runtime compatibility aliases and rerun readiness remain in Studio.
    """
    from nirs4all.workspace._fields import canonical_optional_id
    from nirs4all.workspace._project import project_pin
    from nirs4all.workspace.store import WorkspaceStore

    project_pin(expected_workspace_id, expected_revision)
    canonical_run_id = canonical_optional_id(run_id, "run_id")
    if canonical_run_id is None:
        raise ValueError("run_id must be a canonical non-empty string")
    with WorkspaceStore.open_readonly(workspace_path) as store:
        store.check_identity(expected_workspace_id, expected_revision)
        run_detail = store.run_detail(canonical_run_id)
        runtime = store.run_runtime(canonical_run_id)
        if run_detail is None:
            return None
        if runtime is None:
            raise RuntimeError("studio run-detail runtime input disappeared during owner composition")

        for field in ("created_at", "completed_at"):
            if run_detail.get(field) is not None:
                run_detail[field] = run_detail[field].isoformat()

        raw_pipelines = run_detail.get("pipelines")
        if not isinstance(raw_pipelines, list) or not all(isinstance(pipeline, dict) for pipeline in raw_pipelines):
            raise RuntimeError("studio run-detail owner input requires an ordered pipeline list")
        pipelines = cast(list[dict[str, Any]], raw_pipelines)
        for pipeline in pipelines:
            for field in ("created_at", "completed_at"):
                pipeline[field] = pipeline[field].isoformat()
        pipeline_ids = [pipeline.get("pipeline_id") for pipeline in pipelines]

        raw_pipeline_runtime = runtime.get("pipeline_runtime")
        provenance = runtime.get("runtime_column_provenance")
        if (
            not isinstance(raw_pipeline_runtime, list)
            or not all(isinstance(row, dict) for row in raw_pipeline_runtime)
            or [row.get("pipeline_id") for row in raw_pipeline_runtime] != pipeline_ids
            or not isinstance(provenance, dict)
        ):
            raise RuntimeError("studio run-detail runtime input does not align with the owner pipeline order")

        pipeline_splitters = [
            {
                "pipeline_id": pipeline.get("pipeline_id"),
                "splitter": _studio_splitter_config_payload(pipeline.get("expanded_config")),
            }
            for pipeline in pipelines
        ]
        results = [
            {
                "id": pipeline.get("pipeline_id", ""),
                "run_id": pipeline.get("run_id", ""),
                "dataset": pipeline.get("dataset_name", ""),
                "pipeline_config": pipeline.get("name", ""),
                "pipeline_config_id": pipeline.get("pipeline_id", ""),
                "created_at": pipeline.get("created_at") or "",
                "best_score": pipeline.get("best_val"),
                "best_test_score": pipeline.get("best_test"),
                "metric": pipeline.get("metric", ""),
                "status": pipeline.get("status", ""),
                "duration_ms": pipeline.get("duration_ms"),
                "format": "store",
            }
            for pipeline in pipelines
        ]
        return {
            "source_branch": "core",
            "run_detail": run_detail,
            "pipeline_splitters": pipeline_splitters,
            "pipeline_runtime": raw_pipeline_runtime,
            "runtime_column_provenance": provenance,
            "results": results,
            "results_count": len(results),
        }


__all__ = ["studio_run_detail_http_inputs_v1"]

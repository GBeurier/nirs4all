"""Read the model catalogue from a pinned, read-only Core workspace."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from nirs4all.workspace.store import WorkspaceStore


def _retained_replay(store: WorkspaceStore, chain: dict[str, Any]) -> dict[str, Any] | None:
    digest = chain["fold_artifacts"].get("final")
    if digest is None:
        return None

    chain_id = chain["chain_id"]
    rows = store.get_chain_predictions(chain_id, fold_id="final").to_dicts()
    if not rows:
        return None  # A selection names a final prediction, and these were removed.
    # Use the actual final test descriptor when it exists. Full-train
    # experiments may also have an SDK display alias for that same row.
    (terminal,) = [row for row in rows if row["partition"] == "test"] or [
        row for row in rows if row["partition"] == "train"
    ]
    prediction = store.get_prediction(terminal["prediction_id"])
    if prediction is None:
        raise RuntimeError("Model catalogue final prediction is missing")
    metadata = prediction["result_metadata"]
    return {
        "runtime": "python",
        "artifact_scope": "full_training_refit",
        "artifact_fingerprint": f"sha256:{digest}",
        "cv_artifacts_available": False,
        "target_names": metadata["dagml_projection"]["target_names"],
        "selection": {
            "prediction_id": prediction["prediction_id"],
            "chain_id": chain_id,
            "fold_id": "final",
            "workspace_path": str(store.workspace_path),
            "result_metadata": metadata,
        },
    }


def read_model_catalogue(
    workspace_path: str | Path, *, max_models: int | None = None,
    expected_workspace_id: str | None = None, expected_revision: int | None = None,
) -> list[dict[str, Any]]:
    """Read linked native summaries and replay descriptors without hydrating a model.

    Args:
        workspace_path: Existing Core project directory.
        max_models: Optional positive host limit. A larger catalogue is refused
            before reading individual replay descriptors.
        expected_workspace_id: Optional workspace identity, paired with a revision.
        expected_revision: Optional pinned revision, paired with a workspace identity.

    Returns:
        One record with a descriptive `summary` and `chain` per recorded
        output. Only a retained Python REFIT carries a `chain["replay"]`
        selection. Historical fitted-step records are unavailable.
    """
    from nirs4all.workspace._project import project_pin

    if max_models is not None and (type(max_models) is not int or max_models < 1):
        raise ValueError("max_models must be a positive integer or None")
    project_pin(expected_workspace_id, expected_revision)
    with WorkspaceStore.open_readonly(workspace_path) as store:
        store.check_identity(expected_workspace_id, expected_revision)
        summaries = store.query_chain_summaries().to_dicts()
        if max_models is not None and len(summaries) > max_models:
            raise ValueError(f"Model catalogue exceeds the host bound of {max_models} models")
        result = []
        for summary in sorted(summaries, key=lambda row: row["chain_id"]):
            chain = store.get_chain(summary["chain_id"])
            pipeline = store.get_pipeline(summary["pipeline_id"])
            run = store.get_run(summary["native_run_id"])
            if chain is None or pipeline is None or run is None:
                raise RuntimeError("Model catalogue chain is missing its native descriptor")
            replay = _retained_replay(store, chain)
            created_at = pipeline["created_at"].isoformat()
            branch_path = chain["branch_path"]
            result.append({
                "summary": {**summary, "created_at": created_at},
                "chain": {
                    **chain,
                    "created_at": created_at,
                    "branch_path": json.loads(branch_path) if branch_path is not None else None,
                    "steps": None,
                    "fold_strategy": chain["fold_strategy"],
                    "relation_replay_manifest": run["summary"].get("relation_replay_manifest"),
                    "replay": replay,
                },
            })
        return result

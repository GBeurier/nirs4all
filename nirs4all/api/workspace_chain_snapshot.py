"""Editable constructor recipes for retained Core REFIT chains."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_SPLIT_KEYS = {"split", "group_by", "group", "ignore_repetition", "group_required", "aggregation", "y_aggregation"}


def _constructor_reference(spec: Any) -> str:
    """Read an inert constructor reference without importing its class."""
    reference = spec
    if isinstance(spec, dict) and set(spec) <= {"class", "params"} and isinstance(spec.get("params", {}), dict):
        reference = spec.get("class")
    if not isinstance(reference, str) or not reference.startswith(("sklearn.", "n4m:", "n4m.", "lightgbm.", "xgboost.", "catboost.")):
        raise ValueError("Chain snapshot requires concrete constructor declarations")
    if reference.rsplit(".", 1)[-1] in {"PredefinedSplit", "_CVIterableWrapper"}:
        raise ValueError("Chain snapshot cannot reuse dataset-bound split identities")
    return reference


def workspace_chain_snapshot(workspace_path: str | Path, chain_id: str) -> list[Any] | None:
    """Return the editable retained-chain recipe from a read-only Core project.

    Simple concrete recipes already record the constructions and splitter
    controls used for training. A generated, tuned or dataset-bound recipe
    requires a recorded concrete selection before it can be reopened this way.
    """
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs
    from nirs4all.workspace.store import WorkspaceStore

    with WorkspaceStore.open_readonly(workspace_path) as store:
        chain = store.get_chain(chain_id)
        if chain is None or not chain["fold_artifacts"].get("final"):
            return None
        pipeline = store.get_pipeline(chain["pipeline_id"])
        run = store.get_run(chain["native_run_id"])
        if pipeline is None or run is None:
            raise RuntimeError("Chain snapshot is missing its native recipe descriptor")

    steps = pipeline.get("original_template")
    provenance = run["summary"]
    if (not isinstance(steps, list) or not steps or PipelineConfigs._has_gen_keys(steps, skip_branch=False)
            or any(provenance.get(key) for key in ("tuning_profile", "fold_file_holdout", "relation_replay_manifest", "retrain_lineage"))):
        raise ValueError("Chain snapshot requires a recorded concrete recipe for the selected REFIT")

    terminal = steps[-1]
    if not isinstance(terminal, dict) or "model" not in terminal or set(terminal) - {"model", "name"}:
        raise ValueError("Chain snapshot requires one concrete terminal model without tuning controls")
    if _constructor_reference(terminal["model"]) != chain["model_class"]:
        raise ValueError("Chain snapshot recipe does not identify the retained model constructor")

    for step in steps[:-1]:
        if step is None:
            continue
        if isinstance(step, dict) and "split" in step and set(step) <= _SPLIT_KEYS:
            _constructor_reference(step["split"])
        elif isinstance(step, dict) and set(step) in ({"y_processing"}, {"preprocessing"}):
            _constructor_reference(next(iter(step.values())))
        else:
            _constructor_reference(step)
    return steps

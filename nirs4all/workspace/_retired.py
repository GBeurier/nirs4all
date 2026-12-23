"""Methods of the 1.10.0 workspace store that no longer exist, with what to use instead."""

from __future__ import annotations

from typing import Any

_RUN = ("nirs4all.run(..., workspace_path=...) stores a complete run. "
        "For a prediction made elsewhere, use nirs4all.save_workspace_predict_result(...).")
_NO_PART = "There is nothing to do: a run is stored complete or not at all."
_OBJECT = "nirs4all.run(..., workspace_path=...) stores the fitted model of a run. Save another object with joblib."
_NO_CACHE = "Nothing replaces it: runs do not reuse the fitted objects of earlier runs."
_LOAD = ("Use nirs4all.predict(data=X, chain_id=..., workspace_path=..., trust_host_state=True), "
         "or export_chain(chain_id, 'model.n4a').")
_SPACE = ("To free disk space, copy the workspace without its unused files: "
          "nirs4all_core.native_workspace(path, 'backup', read_only=True, destination=...).")
_LABEL = "Give the project name to the run: nirs4all.run(..., project='name')."
_NO_LABEL = "Nothing replaces it: a project is the name that a run has, set by nirs4all.run(..., project='name')."

STORE = {
    "AUTO_COMPACT_TOMBSTONE_THRESHOLD": _SPACE,
    "array_store": "Use get_prediction(prediction_id, load_arrays=True).",
    "begin_pipeline": _RUN,
    "cleanup_transient_artifacts": _NO_PART,
    "compact_arrays": _SPACE,
    "complete_pipeline": _RUN,
    "create_project": _LABEL,
    "delete_project": _NO_LABEL,
    "fail_pipeline": _RUN,
    "find_cached_artifact": _NO_CACHE,
    "gc_artifacts": _SPACE,
    "get_artifact_path": "Use Predictions(store=store).query('SELECT artifact_id, artifact_path FROM artifacts').",
    "get_or_create_project": _LABEL,
    "get_raw_input_predictor": _LOAD,
    "invalidate_dataset_cache": _NO_CACHE,
    "load_artifact": _LOAD,
    "log_step": "Nothing replaces it: a workspace does not store the log of each step.",
    "register_existing_artifact": _OBJECT,
    "save_artifact": _OBJECT,
    "save_artifact_with_cache_key": _OBJECT,
    "save_chain": _RUN,
    "save_prediction": _RUN,
    "set_run_project": _LABEL,
    "transaction": _NO_PART,
    "update_artifact_cache_key": _NO_CACHE,
    "update_project": _NO_LABEL,
    "vacuum": _SPACE,
}

PREDICTIONS = {
    "clean_dead_links": _NO_PART,
    "compact": _SPACE,
    "flush": _RUN,
    "register_store_backend": "Open the workspace with Predictions(store=store).",
}


def missing_attribute(owner: Any, name: str, retired: dict[str, str]) -> AttributeError:
    """Build the error for an unknown attribute. ``hasattr`` and ``getattr`` with a default work as usual."""
    kind = type(owner).__name__
    if name in retired:
        return AttributeError(f"{kind}.{name} was removed in nirs4all 1.11. {retired[name]}")
    return AttributeError(f"{kind!r} object has no attribute {name!r}", name=name, obj=owner)

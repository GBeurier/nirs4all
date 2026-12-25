"""Resolve a captured winner into fresh estimators for a full DAG retrain.

Sources follow the existing trusted-host artifact integrity policy. Cloning
their constructor parameters must not retain estimator objects, rerun a
generator search, or make these Python artifacts portable Core archives.
"""

from __future__ import annotations

import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from sklearn.pipeline import Pipeline

from nirs4all.data.bands import SourceBands
from nirs4all.pipeline.bundle.archived_classes import before_1_11, published_model
from nirs4all.pipeline.config.component_serialization import deserialize_component
from nirs4all.pipeline.dagml.detect import steps_with_fit_inputs
from nirs4all.pipeline.dagml.host_container import N4aSource, open_n4a_source
from nirs4all.pipeline.dagml.rt import RtError


def captured_training_spec(
    source: Any, *, mode: str = "full", new_model: Any = None, opened_source: N4aSource | None = None, trust_host_state: bool = False,
) -> tuple[list[Any], dict[str, Any], list[SourceBands] | None] | None:
    """Select a recorded host winner before execution, without a retry fallback.

    Return its steps, its lineage and the spectral bands that it was trained on.

    Existing bundles with a training specification retain their published
    replay behavior. Prediction dictionaries resolve only recorded workspace
    chains; caller-provided model objects or parameters are not authoritative.
    """
    from nirs4all.pipeline.dagml.general_archive import general_archive_manifest, load_general_archive
    from nirs4all.pipeline.dagml.host_workspace import chain_locator, open_host_refit, workspace_selection

    locator = chain_locator(source) and bool(source.get("workspace_path"))
    if trust_host_state and not locator and not workspace_selection(source):
        raise ValueError("trust_host_state requires a Python workspace selection")
    if isinstance(source, dict):
        workspace, chain_id = source.get("workspace_path"), source.get("chain_id")
        if locator or workspace_selection(source):
            if not isinstance(workspace, (str, Path)) or not isinstance(chain_id, str) or not chain_id:
                raise ValueError("Selected prediction has no retained workspace REFIT")
            with open_host_refit(Path(workspace), chain_id, selection=None if locator else source, trust_host_state=trust_host_state, retrain=True) as loaded:
                estimator, target_transform = _training_components(loaded, mode)
                experiment = loaded["workspace_source"]
            identity = {
                "source_kind": "workspace_chain", "source_chain_id": chain_id,
                "source_workspace_id": experiment.workspace_id, "source_run_sha256": experiment.sha256,
                "source_artifact_fingerprint": loaded["archive_fingerprint"],
                "source_integrity_verified": loaded["artifact_integrity_verified"],
                "source_random_state": loaded["manifest"].get("random_state"),
            }
        else:
            if not isinstance(workspace, (str, Path)) or not isinstance(chain_id, str) or not chain_id:
                return None
            raise ValueError("Retraining requires an intact Core workspace selection and trust_host_state=True")
    elif isinstance(source, (str, Path)):
        path = Path(source)
        with open_n4a_source(path) if opened_source is None else nullcontext(opened_source) as opened:
            manifest = None if path.is_symlink() else general_archive_manifest(path, source=opened)
            if manifest is None:
                return None
            if "dagml_generated_model_replay" in manifest:
                raise _unsupported("generated-view archives are prediction-only; retraining needs a new explicit provider run", mode)
            lineage = manifest.get("retrain_lineage")
            transfer_source = isinstance(lineage, dict) and lineage.get("training_contract") == "captured_preprocessing.transfer.v1"
            if mode == "full":
                host = opened.require_host()
                recorded = "train_pipeline.json" in host.namelist()
                # 1.10.0 recorded the frozen transforms of a transfer in this recipe.
                # They cannot be fitted again: start from the captured estimator, as it did.
                if recorded and not (transfer_source and b"FrozenTransferTransform" in host.read("train_pipeline.json")):
                    return None
            loaded = load_general_archive(path, source=opened)
            host = opened.require_host()
            unrecorded = new_model is None and "training_fit_inputs" not in manifest and "train_pipeline.json" in host.namelist()
            if unrecorded and any("model" in step for step in steps_with_fit_inputs(host.read_json("train_pipeline.json"))):
                warnings.warn(f"{path.name} comes from an earlier release: a transfer cannot read the `fit_inputs` of its model, and the new training uses sample weights 1. "
                              "To use the weight column, choose mode='full' or run the recipe on the new data.", UserWarning, stacklevel=5)
        estimator, target_transform = _training_components(loaded, mode)
        identity = {
            "source_kind": "n4a_bundle", "source_bundle": path.name,
            "source_bundle_sha256": loaded["archive_fingerprint"].removeprefix("sha256:"),
            "source_artifact_fingerprint": loaded["artifact"]["content_fingerprint"],
            "source_integrity_verified": loaded["artifact_integrity_verified"],
            "source_random_state": loaded["manifest"].get("random_state"),
        }
    else:
        return None

    from .general_transfer import fresh_training_estimator, frozen_fit_inputs, model_steps, transfer_training_steps

    if not isinstance(source, dict) and before_1_11(loaded["manifest"].get("nirs4all_version")):
        if mode == "transfer" and isinstance(estimator, Pipeline):  # It keeps the fitted preprocessing.
            estimator.steps[-1:] = published_model(estimator.steps[-1:])
        else:
            estimator, target_transform = published_model(estimator), target_transform if mode == "transfer" else published_model(target_transform)

    training_bands = loaded["manifest"].get("training_bands")
    row_steps = loaded["manifest"].get("training_row_steps", [])
    fit_inputs = loaded["manifest"].get("training_fit_inputs") or {}
    if isinstance(fit_inputs, str):
        raise _unsupported(f"mode={mode!r} cannot give the new training the `fit_inputs` of the recipe: {fit_inputs}. Run the recipe on the new data", mode)
    if isinstance(row_steps, str):
        other = "Use mode='full'" if mode == "transfer" else "Export the run and retrain from the .n4a file"
        raise _unsupported(f"mode={mode!r} cannot select or augment the new rows as the recipe did: {row_steps}. {other}, or run the recipe on the new data", mode)
    if mode == "transfer":
        try:
            steps = [*deserialize_component(row_steps), *transfer_training_steps(estimator, target_transform, new_model, fit_inputs)]
        except (TypeError, ValueError, RuntimeError) as error:
            raise _unsupported(f"captured transfer cannot initialize a fresh model: {error}", mode) from error
        return steps, {
            "schema_version": 1, "operation": "retrain", "mode": mode, "engine": "dag-ml",
            **identity, "training_contract": "captured_preprocessing.transfer.v1",
            "learned_state_reused": True, "preprocessing_frozen": True,
            "model_learned_state_reused": False, "parameter_search_repeated": False,
            "model_replaced": new_model is not None,
        }, training_bands

    if not callable(getattr(estimator, "fit", None)):
        raise _unsupported("the captured predictor has no training interface")
    try:
        fresh_model = fresh_training_estimator(estimator)
        fresh_target = fresh_training_estimator(target_transform)
    except (TypeError, ValueError, RuntimeError) as error:
        raise _unsupported(f"the captured estimator parameters cannot be cloned for a fresh full retrain: {error}") from error
    original_objects = _estimator_ids(estimator) | _estimator_ids(target_transform)
    if original_objects & (_estimator_ids(fresh_model) | _estimator_ids(fresh_target)):
        raise _unsupported("cloning retained a captured estimator; full retrain requires fresh trainable objects")
    steps = deserialize_component(row_steps)
    if fresh_target is not None:
        steps.append({"y_processing": fresh_target})
    steps.extend(model_steps(fresh_model, {**frozen_fit_inputs(estimator), **fit_inputs}))
    return steps, {
        "schema_version": 1, "operation": "retrain", "mode": "full", "engine": "dag-ml",
        **identity, "training_contract": "captured_estimator_parameters.v1",
        "learned_state_reused": False, "parameter_search_repeated": False,
    }, training_bands


def _training_components(loaded: dict[str, Any], mode: str) -> tuple[Any, Any]:
    from nirs4all.pipeline.dagml.ranked_refit import RankedRefits, selected_model

    from .result import _DagmlExportedModel

    wrapper = loaded["artifact"]["estimator"]
    if isinstance(wrapper, RankedRefits):
        wrapper = selected_model(wrapper, loaded["manifest"], None)
    if not isinstance(wrapper, _DagmlExportedModel):
        raise _unsupported("retrain requires a captured trainable estimator, not a prediction-only fusion wrapper", mode)
    return wrapper.estimator, wrapper.y_transform


def _estimator_ids(estimator: Any) -> set[int]:
    """Reject frozen/custom clones retaining the source or nested estimators."""
    if estimator is None:
        return set()
    parameters = estimator.get_params(deep=True)
    return {id(estimator), *(id(value) for value in parameters.values() if callable(getattr(value, "fit", None)))}


def _unsupported(message: str, mode: str = "full") -> RtError:
    return RtError.invalid_request(message, verb="run", unsupported_capability=f"dagml_{mode}_retrain_captured_predictor")

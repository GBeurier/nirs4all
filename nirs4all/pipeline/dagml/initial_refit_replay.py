"""Replay independent no-CV source outputs through the captured DAG package."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from nirs4all.data.bands import SourceBands, align_new_data, source_read
from nirs4all.data.multimodal import MultimodalSpectroDataset

from .dataset import _materialize_dataset
from .envelope import build_prediction_envelope
from .general_replay import _prediction_content_fingerprint
from .identity import mint_replay_identity
from .node_runner import _build_result, _stable_handle, _train_predict_ids


def _replay_sources(model: Any, data: Any) -> tuple[Any, list[np.ndarray]]:
    """Keep named source buffers typed while preparing the prediction envelope."""
    if isinstance(data, Mapping) and "sources" in data:
        from nirs4all_io import MultimodalDataset, TensorSource

        blocks = model._source_blocks(data)
        ids = data["sample_ids"]
        sources = {
            name: TensorSource(values, ids, representation_id="tabular_numeric")
            for name, values in zip(model.source_ids, blocks, strict=True)
        }
        return MultimodalSpectroDataset(MultimodalDataset(sources, sample_ids=ids, partitions=["predict"] * len(ids))), blocks

    spectro = _materialize_dataset(data)
    if isinstance(spectro, MultimodalSpectroDataset):
        axes = getattr(model, "feature_axes_cm1", (None,) * len(model.source_ids))
        expected_axes = dict(zip(model.source_ids, axes, strict=True))
        named_sources = {}
        for name, source in spectro.cohort.sources.items():
            if not isinstance(source.values, np.ndarray) or not np.all(source.presence_mask):
                raise ValueError(f"named source {name!r} requires a complete dense input")
            item: dict[str, Any] = {"sample_ids": source.sample_ids, "values": source.values}
            if expected_axes.get(name) is not None:
                coordinates = (source.axis_coordinates or {}).get("wavelength")
                unit = (source.axis_units or {}).get("wavelength")
                if coordinates is None or unit not in ("cm-1", "nm"):
                    raise ValueError(f"named source {name!r} requires a spectral axis in nm or cm-1")
                axis = np.asarray(coordinates, dtype=float)
                if np.any(axis <= 0):
                    raise ValueError(f"named source {name!r} requires positive spectral coordinates")
                item["feature_axis_cm1"] = 10_000_000.0 / axis if unit == "nm" else axis
            named_sources[name] = item
        return spectro, model._source_blocks({"sample_ids": spectro.sample_ids, "sources": named_sources})
    return spectro, model._source_blocks(np.asarray(spectro.x({}, layout="2d")))


def predict_initial_refit_output(
    package: dict[str, Any], model: Any, data: Any, topology: Mapping[str, Any],
    output_binding_id: str, target_names: list[str], *, sample_ids: list[str] | None = None,
    training_bands: list[SourceBands] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run a fresh PREDICT cohort against a no-splitter REFIT package and its host sidecars."""
    import dag_ml

    spectro, blocks = _replay_sources(model, data)
    aligned = align_new_data(training_bands, spectro, source_read({"dagml_independent_output_topology": topology}, output_binding_id))
    if aligned is not spectro:
        spectro, blocks = aligned, model._source_blocks(np.asarray(aligned.x({}, layout="2d")))
    identity = mint_replay_identity(spectro, sample_ids)
    storage_ids = identity.observation_ids()
    if not storage_ids:
        raise ValueError("initial full-refit replay requires prediction rows")
    current_envelope = build_prediction_envelope(spectro, identity)
    envelope = dag_ml.attach_predict_cohort_to_envelope(package["training_envelope"], {
        "role": "inference", "relations": current_envelope["coordinator_relations"],
        "target_names": target_names,
        "data_content_fingerprint": _prediction_content_fingerprint(spectro),
        "target_content_fingerprint": None,
    }).to_dict()
    by_binding = {entry["output_binding_id"]: entry for entry in topology["outputs"]}
    selected = by_binding[output_binding_id]
    native_output_id = selected["dagml_output_id"]
    by_node = {entry["producer_node"]: entry for entry in topology["outputs"]}
    native_bindings = {entry["node_id"]: entry for entry in package["outputs"]}
    artifact_handles = {
        artifact["record"]["artifact"]["id"]: {
            "handle": _stable_handle(f"initial-refit:{package['package_fingerprint']}:{artifact['record']['artifact']['id']}"),
            "kind": "model", "owner_controller": artifact["record"]["controller_id"],
        }
        for artifact in package["artifacts"] if artifact["load_mode"] == "host_sidecar"
    }
    positions = {sample_id: index for index, sample_id in enumerate(storage_ids)}

    def callback(task: dict[str, Any]) -> dict[str, Any]:
        if task["phase"] != "PREDICT":
            raise ValueError("initial full-refit package cannot execute a training phase during replay")
        node_id = task["node_plan"]["node_id"]
        entry = by_node.get(node_id)
        if entry is None:
            return _build_result(task, [], [], {})
        _, ids = _train_predict_ids(task)
        source_index = entry["source_index"]
        x = blocks[source_index][[positions[sample_id] for sample_id in ids]]
        prediction = np.asarray(model.members[source_index].predict_numeric(x), dtype=float).reshape(len(ids), -1)
        if prediction.shape != (len(ids), len(target_names)):
            raise ValueError("initial full-refit prediction width differs from target names")
        block = {
            "prediction_id": f"pred:{node_id}:initial:PREDICT", "producer_node": node_id,
            "producer_port": native_bindings[node_id]["port_name"],
            "partition": "final", "fold_id": None, "sample_ids": ids,
            "values": prediction.tolist(), "target_names": target_names,
        }
        return _build_result(task, [block], [], {})

    replay = dag_ml.replay_initial_full_refit_in_process(
        package, envelope, callback, artifact_handles, [native_output_id],
        f"run:nirs4all:initial-refit-predict:{package['package_fingerprint'][:16]}",
    )
    output = replay["replay_outcome"]["outputs"][0]
    if output["output_id"] != native_output_id:
        raise ValueError("initial full-refit replay returned a different output")
    prediction = output["prediction"]
    ids = prediction["sample_ids"]
    if len(ids) != len(set(ids)) or set(ids) != set(storage_ids) or prediction["target_names"] != target_names:
        raise ValueError("initial full-refit replay output identities or targets differ from input")
    by_id = dict(zip(ids, prediction["values"], strict=True))
    values = np.asarray([by_id[sample_id] for sample_id in storage_ids], dtype=float)
    from nirs4all.pipeline.dagml.target_capture import CapturedTargetTransform

    transform = model.members[selected["source_index"]].y_transform
    if isinstance(transform, CapturedTargetTransform):
        values = np.asarray(transform.decode(values))
    if len(target_names) == 1:
        values = values.ravel()
    return values, {
        "engine": "dag-ml", "execution_profile": "initial_full_refit_package_replay",
        "phase": "PREDICT", "package_fingerprint": package["package_fingerprint"],
        "replay_outcome": replay["replay_outcome"], "sample_ids": storage_ids,
        "target_names": target_names, "cross_validation": False, "training_performed": False,
        **({"source_sample_ids": storage_ids} if isinstance(spectro, MultimodalSpectroDataset) else {}),
    }

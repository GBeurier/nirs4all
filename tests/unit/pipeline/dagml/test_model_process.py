"""Contract tests for the provisional installed-regressor worker."""

from __future__ import annotations

from typing import Any
from unittest.mock import Mock

import dag_ml
import numpy as np
import pytest
from nirs4all_io import MultimodalDataset, TensorSource

from nirs4all.data.multimodal import MultimodalSpectroDataset
from nirs4all.pipeline.dagml._model_process import _Controller
from nirs4all.pipeline.dagml.envelope import build_envelope
from nirs4all.pipeline.dagml.folds import _group_ids_for_pool
from nirs4all.pipeline.dagml.identity import mint_identity
from nirs4all.pipeline.dagml.raw_training_lowerer import _array_content_fingerprint

IDS = ["b", "a", "c"]
DECLARATION = {
    "controller": {"controller_id": "controller:test", "controller_version": "1.0.0", "operator_kind": "model", "rng_policy": "externally_deterministic"},
    "operator": {"type": "test"}, "codec": "test-v1", "source": "nir",
}
NODE = {
    "node_id": "model:test", "kind": "model", "controller_id": "controller:test", "controller_version": "1.0.0", "input_nodes": [], "output_nodes": [],
    "params": {"alpha": 2.0}, "params_fingerprint": "test-fingerprint",
    "data_bindings": [{"node_id": "model:test", "input_name": "x", "source_ids": ["src0"], "metadata": {"source_index": {"src0": 0}}}],
}


def _config(training: bool, *, wavelength: float = 900.0, overlap: bool = False) -> dict[str, Any]:
    source = TensorSource(np.array([[1.0], [3.0], [2.0]]), ["a", "c", "b"], representation_id="signal_1d", axis_coordinates={"wavelength": [wavelength]})
    data = MultimodalDataset({"nir": source}, sample_ids=IDS, groups=["g", "g", "h"] if overlap else IDS, y=[20.0, 10.0, 30.0] if training else None,
                             target_names=["y"] if training else None, task_type="regression", partitions=["train" if training else "predict"] * 3)
    spectro = MultimodalSpectroDataset(data)
    assert data.groups is not None
    groups = _group_ids_for_pool([0, 1, 2], data.groups)
    envelope = build_envelope(spectro, mint_identity(spectro), group_by_sample=groups)
    envelope["data_content_fingerprint"] = spectro.content_hash()
    if training:
        envelope["target_content_fingerprint"] = _array_content_fingerprint("y", data.y)
    else:
        envelope["predict_cohort"] = {"role": "inference", "target_names": ["y"], "physical_sample_ids": IDS,
                                      "relations": envelope["coordinator_relations"], "data_content_fingerprint": spectro.content_hash()}
    return {"node": NODE, "training": training, "dataset": data.to_dict(), "envelopes": {"x": envelope},
            "fold_set": {"sample_ids": IDS, "folds": [{"fold_id": "fold0", "train_sample_ids": ["c", "a"], "validation_sample_ids": ["b"]}]},
            "manifest": dag_ml.derive_controller_manifest(DECLARATION["controller"]).to_dict(), "operator": DECLARATION["operator"]}


def _task(phase: str, **views: list[str]) -> dict[str, Any]:
    return {"phase": phase, "node_plan": NODE, "run_id": "run:test", "fold_id": "fold0" if phase == "FIT_CV" else None,
            "input_handles": {k: {"kind": "data_view", "owner_controller": "controller:data.provider", "handle": i} for i, k in enumerate(views)},
            "data_views": {k: {"partition": k, "sample_ids": ids, "source_ids": ["src0"], "include_excluded": k in {"fold_validation", "predict"}} for k, ids in views.items()}}


def test_fold_isolation_and_keyed_output() -> None:
    first, second = Mock(), Mock()
    first.predict.return_value = {"b": 4.0}
    second.predict.return_value = {"wrong": 4.0}
    worker = _Controller(_config(True), DECLARATION, Mock(side_effect=[first, second]))
    task = _task("FIT_CV", fold_train=["c", "a"], fold_validation=["b"])
    with pytest.raises(ValueError, match="bound sample"):
        worker.operator(_task("FIT_CV", fold_train=["c", "b"], fold_validation=["a"]))
    excluded = _task("FIT_CV", fold_train=["c", "a"], fold_validation=["b"])
    excluded["data_views"]["fold_train"]["include_excluded"] = True
    with pytest.raises(ValueError, match="bound sample"):
        worker.operator(excluded)
    with pytest.raises(ValueError, match="without prior state"):
        worker.operator({**task, "input_handles": {"fold": {"owner_controller": "controller:test", "kind": "model", "handle": 1}}})
    assert worker.operator(task)["artifacts"] == []
    x, y = first.fit.call_args.args
    assert x.sample_ids == ("c", "a")
    np.testing.assert_array_equal(x.values[:, 0], [3, 1])
    np.testing.assert_array_equal(y, [30, 10])
    first.close.assert_called_once()
    first.export_state.assert_not_called()
    with pytest.raises(ValueError, match="per sample ID"):
        worker.operator(task)
    second.close.assert_called_once()


def test_fixed_controller_without_parameters() -> None:
    config = _config(True)
    node = {key: value for key, value in NODE.items() if key != "params"}
    factory = Mock()
    factory.return_value.predict.return_value = {"b": 1.0}
    controller = _Controller({**config, "node": node}, DECLARATION, factory)
    task = _task("FIT_CV", fold_train=["c", "a"], fold_validation=["b"])
    with pytest.raises(ValueError, match="foreign model plan"):
        controller.operator(task)
    factory.assert_not_called()
    for plan in (node, {**node, "params": {}}):
        controller.operator({**task, "node_plan": plan})
        factory.assert_called_with({}, controller.schema)
    assert b'"params":{}' in controller.header


def test_replay_checks_identity_before_hydration_and_releases() -> None:
    model = Mock()
    model.predict.return_value = {"a": 1.0, "b": 2.0, "c": 3.0}
    model.export_state.return_value = b"fitted"
    trainer = _Controller(_config(True), DECLARATION, Mock(return_value=model))
    result = trainer.operator(_task("REFIT", full_train=IDS))
    assert result["predictions"][0]["values"] == [[2.0], [1.0], [3.0]]
    ref, = result["artifacts"]
    raw = bytes(trainer.artifact({"operation": "export", "artifact_id": ref["id"]}))
    trainer.close()
    model.close.assert_called_once()

    factory = Mock()
    replay = _Controller(_config(False), DECLARATION, factory)
    with pytest.raises(ValueError, match="Unsupported phase"):
        replay.operator(_task("REFIT", full_train=IDS))
    for before, after in ((b"test-v1", b"test-v2"), (b"model:test", b"model:other"), (b'"alpha":2.0', b'"alpha":3.0'), (b"signal_1d", b"foreign")):
        changed = raw.replace(before, after)
        assert changed != raw
        with pytest.raises(ValueError, match="Foreign model"):
            replay.artifact({"operation": "hydrate", "request": {**trainer.binding, "artifact": trainer._reference(changed)}, "payload": changed})
    factory.assert_not_called()
    request = {**trainer.binding, "artifact": ref}
    shifted = _Controller(_config(False, wavelength=910.0), DECLARATION, factory)
    with pytest.raises(ValueError, match="schema"):
        shifted.artifact({"operation": "hydrate", "request": request, "payload": raw})
    factory.assert_not_called()
    handle = replay.artifact({"operation": "hydrate", "request": request, "payload": raw})
    restored = factory.return_value
    restored.restore_state.assert_called_once_with(b"fitted")
    restored.predict.return_value = model.predict.return_value
    task = {**_task("PREDICT", predict=IDS), "artifact_inputs": {"x": request}, "input_handles": {"x": handle}}
    with pytest.raises(ValueError, match="foreign model plan"):
        replay.operator(task)
    task["node_plan"] = replay.node
    assert replay.operator(task)["regression_targets"] == []
    with pytest.raises(ValueError, match="foreign"):
        replay.artifact({"operation": "release", "handle": {**handle, "owner_controller": "other"}})
    replay.artifact({"operation": "release", "handle": handle})
    with pytest.raises(ValueError, match="foreign"):
        replay.operator(task)
    replay.close()
    restored.fit.assert_not_called()
    restored.close.assert_called_once()


def test_refuse_foreign_installation_and_labelled_replay() -> None:
    config = _config(True)
    with pytest.raises(ValueError, match="installed"):
        _Controller({**config, "manifest": {}}, DECLARATION, Mock())
    with pytest.raises(ValueError, match="target-free"):
        _Controller({**config, "training": False}, DECLARATION, Mock())


def test_reject_group_leakage_and_drop_failed_refit() -> None:
    factory = Mock()
    worker = _Controller(_config(True, overlap=True), DECLARATION, factory)
    with pytest.raises(ValueError, match="groups overlap"):
        worker.operator(_task("FIT_CV", fold_train=["c", "a"], fold_validation=["b"]))
    factory.assert_not_called()
    factory.return_value.export_state.return_value = b"fitted"
    factory.return_value.predict.return_value = {}
    with pytest.raises(ValueError, match="per sample ID"):
        worker.operator(_task("REFIT", full_train=IDS))
    assert worker.payload is worker.model is worker.reference is None
    factory.return_value.close.assert_called_once()

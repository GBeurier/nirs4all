"""Real portable controller/protocol tests, independent of transport witnesses."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from base64 import b64decode
from pathlib import Path

import numpy as np
import pytest

from nirs4all_core.methods.multimodal import MethodsMultimodalController, manifest_for_host
from scripts.multimodal_test_support import python_sources, replay_prediction_values


@pytest.fixture
def capture() -> dict:
    selected = os.environ.get("DAG_ML_U07_CAPTURE")
    if not selected:
        if os.environ.get("DAG_ML_REQUIRE_U07_NATIVE") == "1":
            pytest.fail("Mandatory actual canonical U07 capture is absent")
        pytest.skip("Requires the actual public SDK U07 native capture")
    value = json.loads(Path(selected).read_text())
    assert len(value["package"]["artifact_bindings"]) == 1
    assert len(value["search_result"]["trials"]) == 8
    return value


def controller(capture: dict, **kwargs) -> MethodsMultimodalController:
    return MethodsMultimodalController(operators=capture["operators"], sources=python_sources(capture["prediction_sources"]), targets=None,
        allow_fit=False, target_names=tuple(capture["target_names"]), source_ids=tuple(capture["source_ids"]), node_params=capture["node_params"], **kwargs)


def hydrate_message(capture: dict) -> dict:
    package = capture["package"]
    record = package["execution_bundle"]["refit_artifacts"][0]
    return {"operation": "hydrate", "request": {"artifact": copy.deepcopy(record["artifact"]), "controller_id": record["controller_id"], "node_id": record["node_id"], "params_fingerprint": record["params_fingerprint"]},
            "payload": list(b64decode(package["execution_bundle"]["raw_artifact_payloads"][record["artifact"]["id"]]))}


def resign(message: dict, wrapper: dict) -> None:
    raw = json.dumps(wrapper, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(raw).hexdigest()
    message["payload"] = list(raw)
    message["request"]["artifact"].update(uri=f"artifacts/{digest}.json", content_fingerprint=digest, size_bytes=len(raw))


def test_actual_python_complete_state_replays_without_fit(capture: dict) -> None:
    import dag_ml
    with controller(capture) as consumer:
        outcome = dag_ml.replay_loaded_predictor_package(capture["package"], capture["prediction_request"], capture["prediction_envelopes"], {}, consumer.operator,
            outcome_id="outcome:u07.controller", run_id="run:u07.controller", artifact_callback=consumer.artifact, trusted_controller_manifests=[manifest_for_host()]).to_dict()
        actual = replay_prediction_values(outcome, capture["prediction_sources"]["nir"]["sample_ids"], capture["target_names"])
        assert actual == pytest.approx(capture["expected_prediction"], rel=1e-7, abs=1e-7)
        assert [entry["operation"] for entry in consumer.audit] == ["hydrate", "PREDICT", "dispose", "release"]
        assert not consumer.models


@pytest.mark.parametrize("mutation", ["owner", "cross_pair", "unknown_plugin", "params", "shape", "axis", "recipe", "extra_field", "magic", "boolean_byte", "checksum"])
def test_actual_resigned_state_refusals_cleanup(capture: dict, mutation: str) -> None:
    message = hydrate_message(capture)
    wrapper = json.loads(bytes(message["payload"]))
    if mutation == "owner": message["request"]["controller_id"] = "controller:foreign"
    elif mutation == "cross_pair": message["request"]["artifact"]["plugin"] = "dagml.methods.r.multimodal"
    elif mutation == "unknown_plugin": message["request"]["artifact"]["plugin"] = "dagml.methods.unknown.multimodal"
    elif mutation == "params": wrapper["params_fingerprint"] = "0" * 64
    elif mutation == "shape": wrapper["source_schemas"]["image"]["input_shape"][0] += 1
    elif mutation == "axis": wrapper["source_schemas"]["nir"]["identity"] = '{"unit":"wrong"}'
    elif mutation == "recipe": wrapper["recipe"]["model"]["params"]["alpha"] += 1
    elif mutation == "extra_field": wrapper["pickle"] = "refused"
    elif mutation == "magic": wrapper["state"][0] = 0
    elif mutation == "boolean_byte": wrapper["state"][20] = True
    else: wrapper["state"][-1] ^= 1
    if mutation not in {"owner", "cross_pair", "unknown_plugin"}:
        resign(message, wrapper)
    with controller(capture) as consumer:
        with pytest.raises(Exception, match="(?i)owner|plugin|node|parameter|params|schema|shape|recipe|wrapper|byte|state|checksum|integrity|format|N4MF"):
            consumer.artifact(message)
        assert not consumer.models
        assert not consumer.artifacts
        assert not any(row["operation"] == "hydrate" for row in consumer.audit)


@pytest.mark.parametrize("owner", ["controller:foreign", "controller:methods.r.regression"])
def test_unknown_replay_owner_refused_without_native_import(capture: dict, owner: str) -> None:
    with pytest.raises(ValueError, match="closed multimodal producer"):
        controller(capture, controller_id=owner)


def test_current_trusted_manifest_refuses_before_host_hydration(capture: dict) -> None:
    import dag_ml
    with controller(capture) as consumer:
        manifest = manifest_for_host()
        manifest["controller_version"] = "1.0.1"
        with pytest.raises(Exception, match="(?i)controller|manifest|version"):
            dag_ml.replay_loaded_predictor_package(capture["package"], capture["prediction_request"], capture["prediction_envelopes"], {}, consumer.operator,
                outcome_id="outcome:u07.untrusted", run_id="run:u07.untrusted", artifact_callback=consumer.artifact, trusted_controller_manifests=[manifest])
        assert not consumer.audit


def test_raw_qualification_transport_preserves_declared_dtypes() -> None:
    sources = {
        "nir": {"sample_ids": ["s:/0", "s:/1"], "descriptor": {"dtype": "float32"}, "shape": [2, 1], "data": [1.25, 2.5]},
        "metadata": {"sample_ids": ["s:/0", "s:/1"], "descriptor": {"dtype": "<U4"}, "shape": [2, 2], "rows": [["1", ""], ["2", "µ"]]},
    }
    transported = python_sources(sources)
    assert transported["nir"]["values"].dtype == np.dtype("float32")
    assert transported["nir"]["values"].tolist() == [[1.25], [2.5]]
    assert transported["metadata"]["values"].dtype == np.dtype("<U4")
    assert transported["metadata"]["values"].tolist() == [["1", ""], ["2", "µ"]]


def test_empty_raw_sample_id_remains_refused(capture: dict) -> None:
    changed = copy.deepcopy(capture)
    changed["prediction_sources"]["nir"]["sample_ids"][0] = ""
    with pytest.raises(ValueError, match="Sample|sample.*IDs|unique strings"):
        controller(changed)

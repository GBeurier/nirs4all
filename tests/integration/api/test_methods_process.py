"""Fresh installed Methods workers behind the real DAG-ML CLI."""

from __future__ import annotations

import json
import os
import shutil
import sys
import sysconfig
from copy import deepcopy
from pathlib import Path

import dag_ml
import numpy as np
import pytest
from nirs4all_io import MultimodalDataset

import nirs4all
from nirs4all.pipeline.dagml.core_archive_replay import _decode_prediction
from nirs4all.pipeline.dagml.methods_process import _check_data, run_methods_process
from nirs4all.pipeline.dagml.raw_replay_lowerer import _source_outcome_fingerprint
from tests.integration.api.test_methods_multimodal_u07 import example, prepare_qualification
from tests.integration.parity._dagml_cli import dagml_cli_path

pytestmark = pytest.mark.skipif(os.name != "posix" or not dagml_cli_path().exists(), reason="requires POSIX and dag-ml-cli")


def test_u07_cli_training_and_cold_replay(tmp_path: Path) -> None:
    """Compare selected parameters, OOF evidence and RAW state with the SDK capture."""
    capture = prepare_qualification(tmp_path / "reference")
    site = tmp_path / "worker site"
    site.mkdir()
    for package in Path(sysconfig.get_path("purelib")).iterdir():
        if package.name != "nirs4all" and not package.name.endswith(".pth"):
            (site / package.name).symlink_to(package)
    (site / "nirs4all").symlink_to(Path(nirs4all.__file__).parent)
    launch = {"dagml_cli": str(dagml_cli_path()), "interpreter": sys.executable, "worker_site": site}
    training = tmp_path / "training"
    result = run_methods_process(
        **launch, workdir=training, dataset=example.make_cohort(capture["seed"]).to_dict(),
        request=capture["training_request"], inputs=capture["training_inputs"],
    )
    expected = capture["training_outcome"]
    for field in ("selected_variant_id", "oof_averages", "variant_oof_averages", "score_set", "outputs"):
        assert result["outcome"][field] == expected[field]
    package = result["portable_package"]
    assert package["fitted_artifact_mode"] == "portable_required"
    # Each execution owns its artifact ID through its distinct DAG run ID.
    # Resolve each RAW payload through the selected REFIT record and binding
    # before checking that the independent executions captured identical state.
    assert result["outcome"]["run_id"] != expected["run_id"]
    states = []
    for owner_package, owner_outcome in ((package, result["outcome"]), (capture["package"], expected)):
        bundle = owner_package["execution_bundle"]
        record, = bundle["refit_artifacts"]
        assert [record] == owner_outcome["execution_bundle"]["refit_artifacts"]
        artifact = record["artifact"]
        artifact_id = artifact["id"]
        assert owner_package["artifact_bindings"] == [{"artifact_id": artifact_id, "load_mode": "native_portable"}]
        assert set(bundle["raw_artifact_payloads"]) == {artifact_id}
        scope = {key: value for key, value in record.items() if key != "artifact"}
        metadata = {key: value for key, value in artifact.items() if key != "id"}
        states.append((scope, metadata, bundle["raw_artifact_payloads"][artifact_id]))
    assert states[0] == states[1]
    audit = json.loads((training / "lifecycle.json").read_text())
    test_ids = next(iter(capture["training_inputs"]["data_envelopes"].values()))["predict_cohort"]["physical_sample_ids"]
    fits = [event for event in audit if event["operation"] == "fit"]
    pool = {record["sample_id"] for record in capture["training_inputs"]["relations"]["records"]}
    assert pool.isdisjoint(test_ids)
    assert fits and all(set(event["sample_ids"]) <= pool for event in fits)
    assert [set(event["sample_ids"]) for event in fits if event["fold"] is None] == [pool]
    training_data = example.make_cohort(capture["seed"]).to_dict()
    envelopes = capture["training_inputs"]["data_envelopes"]
    for field, index in (("y", 0), ("y", -2), ("groups", 0), ("sample_ids", 0)):
        changed = deepcopy(training_data)
        items = changed[field] if field == "sample_ids" else changed[field]["values"]
        items[index], items[index + 1] = items[index + 1], items[index]
        with pytest.raises(ValueError, match="does not match"):
            _check_data(MultimodalDataset.from_dict(changed), envelopes, True)
    with pytest.raises(ValueError, match="target-free"):
        _check_data(MultimodalDataset.from_dict(training_data), capture["prediction_envelopes"], False)
    changed = deepcopy(capture["prediction_dataset"])
    changed["groups"]["values"][0] = "changed"
    with pytest.raises(ValueError, match="does not match"):
        _check_data(MultimodalDataset.from_dict(changed), capture["prediction_envelopes"], False)
    shutil.rmtree(training)
    shutil.rmtree(tmp_path / "reference")

    signed = dag_ml.sign_training_replay_request({
        **capture["prediction_request"], "source_outcome_fingerprint": _source_outcome_fingerprint(package),
        "request_fingerprint": "0" * 64,
    }).to_dict()
    replay = run_methods_process(
        **launch, workdir=tmp_path / "replay", dataset=capture["prediction_dataset"], request=signed,
        inputs={"envelopes": capture["prediction_envelopes"]}, package=package,
    )
    ids = next(iter(capture["prediction_envelopes"].values()))["predict_cohort"]["physical_sample_ids"]
    assert ids != capture["prediction_dataset"]["sample_ids"]
    values = _decode_prediction(replay, tuple(ids), target_names=("y",))
    by_id = dict(zip(ids, values, strict=True))
    actual = np.asarray([by_id[sample] for sample in capture["prediction_dataset"]["sample_ids"]])
    np.testing.assert_allclose(actual.ravel(), capture["expected_prediction"], atol=1e-10, rtol=1e-10)
    operations = [event["operation"] for event in json.loads((tmp_path / "replay/lifecycle.json").read_text())]
    assert operations == ["hydrate", "PREDICT", "dispose", "release"]

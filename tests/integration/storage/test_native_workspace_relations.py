"""Scientific report links and sample identities survive a cold Core backup."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from nirs4all_core import native_workspace

import nirs4all
from nirs4all.pipeline.dagml.conformal_contracts import CalibratedRunResult
from nirs4all.pipeline.dagml.tuning_contracts import TrialResult, TuningResult, parse_tuning_spec


@pytest.mark.skipif(not os.environ.get("NIRS4ALL_CORE_CLI"), reason="requires the native Core workspace CLI")
def test_backup_preserves_report_labels_and_prediction_identities(tmp_path: Path) -> None:
    project, backup = tmp_path / "project", tmp_path / "backup"
    identity = native_workspace(project, "create", project_id="grain")
    owner = {"run_id": "trial-7", "pipeline_id": "pipeline-1", "chain_id": "ridge"}
    tuning = TuningResult(
        tuning=parse_tuning_spec({"engine": "optuna", "space": {"model.alpha": [1, 2]}, "metric": "rmse", "direction": "minimize", "n_trials": 2, "sampler": "grid"}),
        best_params={"model.alpha": 2},
        best_value=0.25,
        trials=(
            TrialResult(number=0, params={"model.alpha": 1}, value=0.5, state="COMPLETE", diagnostics={}),
            TrialResult(number=1, params={"model.alpha": 2}, value=0.25, state="COMPLETE", diagnostics={}),
        ),
        optimizer="optuna",
    )
    tuning_id = nirs4all.save_workspace_tuning_result(project, tuning, **owner, metadata={"scope": "validation"})
    actual, predicted = np.array([9.0, 21.0]), np.array([10.0, 20.0])
    calibrated = nirs4all.calibrate(
        y_true=[1.0, 2.0, 3.0, 4.0],
        y_pred_calibration=[1.5, 2.0, 3.5, 4.0],
        y_pred=predicted,
        calibration_sample_ids=["c1", "c2", "c3", "c4"],
        prediction_sample_ids=["p1", "p2"],
        coverage=0.8,
    )
    assert isinstance(calibrated, CalibratedRunResult)
    prediction_id = nirs4all.save_workspace_predict_result(project, calibrated.to_predict_result(), dataset_name="grain")
    calibrated_labels = {**owner, "prediction_id": prediction_id}
    conformal_id = nirs4all.save_workspace_calibrated_result(project, calibrated, **calibrated_labels, metadata={"scope": "test"})
    report = nirs4all.robustness(calibrated.to_predict_result(), y_true=actual, metadata={"batch": ["a", "b"]}, slice_by=["batch"])
    report_labels = {**calibrated_labels, "conformal_id": conformal_id}
    report_id = nirs4all.save_workspace_robustness_report(project, report, **report_labels, metadata={"slice_by": ["batch"]})

    captured = native_workspace(project, "list", read_only=True)
    native_workspace(project, "backup", destination=str(backup), expected_revision=captured["revision"], read_only=True)
    project.rename(tmp_path / "source-offline")
    assert native_workspace(backup, "list", read_only=True) == captured
    assert captured["workspace_id"] == identity["workspace_id"]
    assert captured["project_id"] == "grain"
    # The host labels are evidence. They cannot fabricate completed native runs.
    assert captured["result"]["runs"] == []
    assert not (backup / "store.sqlite").exists()
    reloaded = nirs4all.load_workspace_predict_result(backup, prediction_id)
    np.testing.assert_array_equal(reloaded.y_pred, predicted)
    assert list(reloaded.sample_ids) == ["p1", "p2"]

    for key, original, expected, load in [
        (tuning_id, tuning, owner, nirs4all.load_workspace_tuning_result),
        (conformal_id, calibrated, calibrated_labels, nirs4all.load_workspace_calibrated_result),
        (report_id, report, report_labels, nirs4all.load_workspace_robustness_report),
    ]:
        [entry] = [row for row in captured["result"]["records"] if row["record_id"] == key]
        record = native_workspace(backup, "read_record", profile=entry["profile"], record_id=key, read_only=True)["result"]
        assert json.loads(record["payload_json"])["labels"] == expected
        assert load(backup, key).to_dict() == original.to_dict()
        assert load(backup, original.fingerprint).to_dict() == original.to_dict()

    with pytest.raises(RuntimeError, match="identity_conflict"):
        nirs4all.save_workspace_tuning_result(backup, tuning, tuning_id=tuning_id, **(owner | {"chain_id": "other"}))
    assert native_workspace(backup, "list", read_only=True) == captured

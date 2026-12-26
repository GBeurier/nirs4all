"""Scientific report links and sample identities survive a cold Core backup."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.dagml.training_contracts import tcv1_sha256
from nirs4all.pipeline.dagml.tuning_contracts import TrialResult, TuningResult, parse_tuning_spec
from nirs4all.workspace.store import WorkspaceStore


@pytest.mark.skipif(not os.environ.get("NIRS4ALL_CORE_CLI"), reason="requires the native Core workspace CLI")
def test_backup_preserves_report_labels_and_prediction_identities(tmp_path: Path) -> None:
    project, backup = tmp_path / "project", tmp_path / "backup"
    identity = native_workspace(project, "create", project_id="grain")
    x = np.random.default_rng(4).normal(size=(12, 3))
    nirs4all.run([KFold(3), Ridge()], (x, x[:, 0]), workspace_path=project, save_charts=False, verbose=0)
    with WorkspaceStore.open_readonly(project) as store:
        owner = store.query_chain_summaries().select("run_id", "pipeline_id", "chain_id").row(0, named=True)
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
    calibrated = nirs4all.calibrate_predictions([1.0, 2.0, 3.0, 4.0], [1.5, 2.0, 3.5, 4.0], ["c1", "c2", "c3", "c4"], coverages=0.8, training_ids=())
    prediction_id = nirs4all.save_workspace_predict_result(project, nirs4all.predict_calibrated(calibrated, predicted, ["p1", "p2"]), dataset_name="grain")
    calibrated_labels = {**owner, "prediction_id": prediction_id}
    conformal_id = nirs4all.save_workspace_calibrated_result(project, calibrated, **calibrated_labels, metadata={"scope": "test"})
    report = nirs4all.robustness(DummyRegressor().fit(x[:2], predicted), (x[:2], actual, ["p1", "p2"], {"batch": ["a", "b"]}), slice_by=["batch"])
    report_labels = {**calibrated_labels, "conformal_id": conformal_id}
    report_id = nirs4all.save_workspace_robustness_report(project, report, **report_labels, metadata={"slice_by": ["batch"]})

    captured = native_workspace(project, "list", read_only=True)
    native_workspace(project, "backup", destination=str(backup), expected_revision=captured["revision"], read_only=True)
    project.rename(tmp_path / "source-offline")
    assert native_workspace(backup, "list", read_only=True) == captured
    assert captured["workspace_id"] == identity["workspace_id"]
    assert captured["project_id"] == "grain"
    assert [run["run_id"] for run in captured["result"]["runs"]] == [owner["run_id"]]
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
        fingerprint = tcv1_sha256(original) if isinstance(original, dict) else original.fingerprint
        for name in (key, fingerprint):
            restored = load(backup, name)
            assert restored == original if isinstance(original, dict) else restored.to_dict() == original.to_dict()

    with pytest.raises(RuntimeError, match="identity_conflict"):
        nirs4all.save_workspace_tuning_result(backup, tuning, tuning_id=tuning_id, name="other", **owner)
    # A label cannot name a run that the workspace does not have.
    with pytest.raises(ValueError, match="chain_id.*'other'"):
        nirs4all.save_workspace_tuning_result(backup, tuning, **(owner | {"chain_id": "other"}))
    assert native_workspace(backup, "list", read_only=True) == captured

"""Round-trip public calibration and robustness reports in a native project."""

import os
from pathlib import Path

import numpy as np
import pytest
from nirs4all_core import native_workspace

import nirs4all

pytestmark = pytest.mark.skipif(not os.environ.get("NIRS4ALL_CORE_CLI"), reason="requires the native Core workspace CLI")

REPORT_ID = "season.2026"
SAMPLE_IDS = ["new.Z", "new.A", "new.M"]


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    project = tmp_path / "reports"
    native_workspace(project, "create", project_id="public-reports")
    return project


@pytest.fixture
def calibrated():
    return nirs4all.calibrate(
        y_true=[0.125, 0.25, 0.5, 0.75],
        y_pred_calibration=[0.0, 0.0, 0.0, 0.0],
        calibration_sample_ids=["cal.C", "cal.A", "cal.D", "cal.B"],
        calibration_groups=["instrument-a", "instrument-a", "instrument-b", "instrument-b"],
        y_pred=[12.0, -0.0, 8.0],
        prediction_sample_ids=SAMPLE_IDS,
        prediction_groups=["instrument-b", "instrument-a", "instrument-b"],
        group_by="group",
        coverage=[0.5, 0.875],
        target_name="zinc",
        result_metadata={"campaign": "harvest", "sample_ids": SAMPLE_IDS},
    )


def test_native_workspace_restores_grouped_calibration_by_id_and_fingerprint(workspace, calibrated):
    stored_id = nirs4all.save_workspace_calibrated_result(workspace, calibrated, conformal_id=REPORT_ID)
    assert stored_id == REPORT_ID
    assert not (workspace / "store.sqlite").exists()
    assert native_workspace(workspace, "verify_objects", read_only=True)["revision"] == 1

    original = calibrated.to_predict_result()
    for key in (stored_id, calibrated.fingerprint):
        restored = nirs4all.load_workspace_calibrated_result(workspace, key)
        assert restored.to_dict() == calibrated.to_dict()
        assert restored.sample_ids == tuple(SAMPLE_IDS)
        assert restored.prediction.group_keys == ('["instrument-b"]', '["instrument-a"]', '["instrument-b"]')
        prediction = nirs4all.load_workspace_calibrated_predict_result(workspace, key)
        assert prediction.sample_ids == prediction.metadata["sample_ids"] == SAMPLE_IDS
        assert prediction.metadata == original.metadata
        assert prediction.interval_coverages == (0.5, 0.875)
        assert prediction.conformal_guarantee_status == original.conformal_guarantee_status
        np.testing.assert_array_equal(prediction.y_pred, [12.0, -0.0, 8.0])
        assert np.signbit(prediction.y_pred[1])
        np.testing.assert_array_equal(prediction.interval(0.5).lower, [11.25, -0.25, 7.25])
        np.testing.assert_array_equal(prediction.interval(0.5).upper, [12.75, 0.25, 8.75])
        assert np.isneginf(prediction.interval(0.875).lower).all()
        assert np.isposinf(prediction.interval(0.875).upper).all()


def test_robustness_pins_cover_lookup_and_publication(workspace, calibrated, tmp_path):
    report = nirs4all.robustness(calibrated.to_predict_result(), y_true=[12.0, 0.125, 8.5])
    identity = native_workspace(workspace, "identity", read_only=True)
    pin = {"expected_workspace_id": identity["workspace_id"], "expected_revision": 0}
    save = nirs4all.save_workspace_robustness_report
    load = nirs4all.load_workspace_robustness_report
    with pytest.raises(ValueError, match="requires both"):
        save(workspace, report, expected_revision=0)
    with pytest.raises(FileNotFoundError):
        save(tmp_path / "missing", report, **pin)
    assert not (tmp_path / "missing").exists()
    key = save(workspace, report, **pin)
    with pytest.raises(RuntimeError, match="revision_conflict"):
        save(workspace, report, **pin)
    with pytest.raises(RuntimeError, match="revision_conflict"):
        load(workspace, report.fingerprint, **pin)
    with pytest.raises(RuntimeError, match="workspace_identity_mismatch"):
        load(workspace, key, expected_workspace_id="different", expected_revision=1)
    pin["expected_revision"] = 1
    assert load(workspace, report.fingerprint, **pin).to_dict() == report.to_dict()


def test_native_workspace_backup_preserves_reports_with_the_same_id(workspace, calibrated, tmp_path):
    report = nirs4all.robustness(
        calibrated.to_predict_result(),
        y_true=[12.0, 0.125, 8.5],
        metadata={"batch": ["old", "new", "old"]},
        slice_by=["batch"],
    )
    assert nirs4all.save_workspace_robustness_report(workspace, report, robustness_id=REPORT_ID) == REPORT_ID
    assert not (workspace / "store.sqlite").exists()
    assert nirs4all.save_workspace_calibrated_result(workspace, calibrated, conformal_id=REPORT_ID) == REPORT_ID

    backup = tmp_path / "backup"
    native_workspace(workspace, "backup", read_only=True, expected_revision=2, destination=str(backup))
    workspace.rename(tmp_path / "offline")
    assert native_workspace(backup, "verify_objects", read_only=True)["revision"] == 2
    for key in (REPORT_ID, report.fingerprint):
        restored = nirs4all.load_workspace_robustness_report(backup, key)
        assert restored.to_dict() == report.to_dict()
    for key in (REPORT_ID, calibrated.fingerprint):
        restored = nirs4all.load_workspace_calibrated_result(backup, key)
        assert restored.to_dict() == calibrated.to_dict()
    with pytest.raises(KeyError):
        nirs4all.load_workspace_calibrated_result(backup, report.fingerprint)
    with pytest.raises(KeyError):
        nirs4all.load_workspace_robustness_report(backup, calibrated.fingerprint)
    assert not (backup / "store.sqlite").exists()


def test_native_workspace_scores_singleton_column_with_vector_intervals(workspace, calibrated):
    key = nirs4all.save_workspace_calibrated_result(workspace, calibrated)
    prediction = nirs4all.load_workspace_calibrated_predict_result(workspace, key)
    prediction.y_pred = prediction.y_pred[:, None]
    truth = np.array([11.0, 0.0, 9.0])
    for observations in (truth, truth[:, None]):
        metrics = nirs4all.conformal_metrics(prediction, y_true=observations, sample_ids=SAMPLE_IDS)
        finite = metrics[0.5]
        assert (finite.n_samples, finite.n_covered, finite.n_missed_below, finite.n_missed_above) == (3, 1, 1, 1)
        assert metrics[0.875].n_covered == len(SAMPLE_IDS)
    assert prediction.y_pred.shape == (3, 1)
    assert prediction.interval(0.5).lower.shape == (3,)
    with pytest.raises(ValueError, match="row order"):
        nirs4all.conformal_metrics(prediction, y_true=truth[::-1], sample_ids=SAMPLE_IDS[::-1])
    with pytest.raises(ValueError, match="same shape"):
        nirs4all.conformal_metrics(prediction, y_true=np.column_stack([truth, truth]), sample_ids=SAMPLE_IDS)
    with pytest.raises(ValueError, match="not booleans"):
        nirs4all.conformal_metrics(prediction, y_true=[[11.0], [False], [9.0]], sample_ids=SAMPLE_IDS)
    prediction.y_pred = np.column_stack([truth, truth])
    with pytest.raises(ValueError, match="interval arrays must match"):
        nirs4all.conformal_metrics(prediction, y_true=truth, sample_ids=SAMPLE_IDS)


def test_reapplied_intervals_use_prediction_metadata_as_group_evidence(workspace):
    source = nirs4all.calibrate(
        y_true=[0.125, 0.25, 0.5, 0.75],
        y_pred_calibration=[0.0, 0.0, 0.0, 0.0],
        calibration_sample_ids=["cal.C", "cal.A", "cal.D", "cal.B"],
        calibration_metadata={"instrument": ["a", "a", "b", "b"]},
        y_pred=[12.0],
        prediction_sample_ids=["reference"],
        prediction_metadata={"instrument": ["a"]},
        group_by="instrument",
        coverage=0.5,
    )
    key = nirs4all.save_workspace_calibrated_result(workspace, source)
    restored = nirs4all.load_workspace_calibrated_result(workspace, key)
    rows = ["plot-b", "plot-a"]
    data = {"sample_ids": rows, "y_pred": [4.0, 5.0], "metadata": {"instrument": ["a", "b"]}}
    with pytest.raises(ValueError, match="missing required conformal group_by key 'instrument'"):
        nirs4all.predict(restored, data, coverage=0.5)

    evidence = {"instrument": ["b", "a"], "sample_ids": rows}
    prediction = nirs4all.predict(restored, {**data, "prediction_metadata": evidence}, coverage=0.5)
    assert prediction.sample_ids == rows
    assert prediction.metadata["instrument"] == ["a", "b"]
    np.testing.assert_array_equal(prediction.interval(0.5).lower, [3.25, 4.75])
    np.testing.assert_array_equal(prediction.interval(0.5).upper, [4.75, 5.25])
    with pytest.raises(ValueError, match="row order"):
        nirs4all.predict(restored, {**data, "prediction_metadata": {**evidence, "sample_ids": rows[::-1]}}, coverage=0.5)


def test_reapplied_intervals_follow_the_declared_groups_after_reopen(workspace, calibrated):
    key = nirs4all.save_workspace_calibrated_result(workspace, calibrated)
    restored = nirs4all.load_workspace_calibrated_result(workspace, key)
    rows = ["plot-b", "plot-a"]
    prediction = nirs4all.predict(
        model=restored,
        data={"sample_ids": rows, "groups": ["instrument-b", "instrument-a"], "y_pred": [4.0, 5.0]},
        coverage=0.5,
    )
    assert prediction.sample_ids == rows
    np.testing.assert_array_equal(prediction.interval(0.5).lower, [3.25, 4.75])
    np.testing.assert_array_equal(prediction.interval(0.5).upper, [4.75, 5.25])
    with pytest.raises(ValueError, match="absent from"):
        nirs4all.predict_calibrated(restored, y_pred=[1.0], prediction_sample_ids=["p"], prediction_groups=["unseen"])


def test_reapplied_joint_intervals_preserve_target_width_and_physical_rows(workspace):
    calibration = {
        "y_true": [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]],
        "y_pred_calibration": [[1.5, 10.0], [2.0, 21.0], [3.25, 30.0]],
        "calibration_sample_ids": ["ca", "cb", "cc"],
        "prediction_sample_ids": ["ref"],
        "coverage": 0.5,
        "multi_target": "joint_max",
    }
    source = nirs4all.calibrate(**calibration, y_pred=[[0.0, 1.0]])
    key = nirs4all.save_workspace_calibrated_result(workspace, source)
    restored = nirs4all.load_workspace_calibrated_result(workspace, key)
    rows = ["plot-b", "plot-a"]
    prediction = nirs4all.predict_calibrated(restored, y_pred=[[2.0, 5.0], [1.0, 3.0]], prediction_sample_ids=rows)
    assert prediction.sample_ids == rows
    assert "sample_ids" not in prediction.metadata
    np.testing.assert_array_equal(prediction.interval(0.5).lower, [[1.5, 4.5], [0.5, 2.5]])
    metrics = nirs4all.conformal_metrics(prediction, y_true=[[2.0, 5.3], [1.0, 4.0]], sample_ids=rows)[0.5]
    assert (metrics.n_samples, metrics.n_covered, metrics.n_missed_above) == (2, 1, 1)
    prediction.sample_indices = np.arange(2)
    assert nirs4all.conformal_metrics(prediction, y_true=prediction.y_pred, sample_ids=rows)[0.5].n_covered == 2
    prediction.sample_ids = None
    with pytest.raises(ValueError, match="lacks physical sample_ids"):
        nirs4all.conformal_metrics(prediction, y_true=prediction.y_pred, sample_ids=rows)
    with pytest.raises(ValueError, match="target width"):
        nirs4all.predict_calibrated(restored, y_pred=[[1.0]], prediction_sample_ids=["p"])
    with pytest.raises(ValueError, match="target width"):
        nirs4all.calibrate(**calibration, y_pred=[[0.0, 1.0, 2.0]])

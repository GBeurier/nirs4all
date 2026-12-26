"""Round-trip public calibration and robustness reports in a native project."""

import os
from pathlib import Path

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.dummy import DummyRegressor

import nirs4all
from nirs4all.pipeline.dagml.training_contracts import tcv1_sha256

pytestmark = pytest.mark.skipif(not os.environ.get("NIRS4ALL_CORE_CLI"), reason="requires the native Core workspace CLI")

REPORT_ID = "season.2026"
SAMPLE_IDS = ["new.Z", "new.A", "new.M"]


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    project = tmp_path / "reports"
    native_workspace(project, "create", project_id="public-reports")
    return project


CALIBRATION = {
    "y_true": [0.125, 0.25, 0.5, 0.75], "y_pred": [0.0] * 4, "sample_ids": ["cal.C", "cal.A", "cal.D", "cal.B"],
    "group_by": "instrument", "groups": {"instrument": ["a", "a", "b", "b"]}, "small_sample_policy": "unbounded", "training_ids": [],
}


@pytest.fixture
def calibrated():
    return nirs4all.calibrate_predictions(**CALIBRATION, coverages=[0.5, 0.875])


@pytest.fixture
def report():
    rows = ([[1.0], [2.0], [3.0]], [12.0, 0.125, 8.5], SAMPLE_IDS, {"batch": ["old", "new", "old"]})
    return nirs4all.robustness(DummyRegressor().fit([[0.0]], [8.0]), rows, slice_by="batch")


def test_native_workspace_restores_a_grouped_calibration_by_id_and_fingerprint(workspace, calibrated):
    stored_id = nirs4all.save_workspace_calibrated_result(workspace, calibrated, conformal_id=REPORT_ID)
    assert stored_id == REPORT_ID
    assert not (workspace / "store.sqlite").exists()
    assert native_workspace(workspace, "verify_objects", read_only=True)["revision"] == 1
    for key in (stored_id, tcv1_sha256(calibrated)):
        restored = nirs4all.load_workspace_calibrated_result(workspace, key)
        assert restored == calibrated
        prediction = nirs4all.predict_calibrated(restored, [12.0, -0.0, 8.0], SAMPLE_IDS, groups={"instrument": ["b", "a", "b"]})
        assert prediction.sample_ids == SAMPLE_IDS
        assert prediction.interval_coverages == (0.5, 0.875)
        np.testing.assert_array_equal(prediction.interval(0.5).lower, [11.25, -0.25, 7.25])
        np.testing.assert_array_equal(prediction.interval(0.5).upper, [12.75, 0.25, 8.75])
        assert np.isneginf(prediction.interval(0.875).lower).all()
        assert np.isposinf(prediction.interval(0.875).upper).all()


def test_robustness_pins_cover_lookup_and_publication(workspace, report, tmp_path):
    identity = native_workspace(workspace, "identity", read_only=True)
    pin = {"expected_workspace_id": identity["workspace_id"], "expected_revision": 0}
    save = nirs4all.save_workspace_robustness_report
    load = nirs4all.load_workspace_robustness_report
    fingerprint = tcv1_sha256(report)
    with pytest.raises(ValueError, match="requires both"):
        save(workspace, report, expected_revision=0)
    with pytest.raises(FileNotFoundError):
        save(tmp_path / "missing", report, **pin)
    assert not (tmp_path / "missing").exists()
    key = save(workspace, report, **pin)
    with pytest.raises(RuntimeError, match="revision_conflict"):
        save(workspace, report, **pin)
    with pytest.raises(RuntimeError, match="revision_conflict"):
        load(workspace, fingerprint, **pin)
    with pytest.raises(RuntimeError, match="workspace_identity_mismatch"):
        load(workspace, key, expected_workspace_id="different", expected_revision=1)
    pin["expected_revision"] = 1
    assert load(workspace, fingerprint, **pin) == report


def test_native_workspace_backup_preserves_reports_with_the_same_id(workspace, calibrated, report, tmp_path):
    assert nirs4all.save_workspace_robustness_report(workspace, report, robustness_id=REPORT_ID) == REPORT_ID
    assert not (workspace / "store.sqlite").exists()
    assert nirs4all.save_workspace_calibrated_result(workspace, calibrated, conformal_id=REPORT_ID) == REPORT_ID

    backup = tmp_path / "backup"
    native_workspace(workspace, "backup", read_only=True, expected_revision=2, destination=str(backup))
    workspace.rename(tmp_path / "offline")
    assert native_workspace(backup, "verify_objects", read_only=True)["revision"] == 2
    for key in (REPORT_ID, tcv1_sha256(report)):
        assert nirs4all.load_workspace_robustness_report(backup, key) == report
    for key in (REPORT_ID, tcv1_sha256(calibrated)):
        assert nirs4all.load_workspace_calibrated_result(backup, key) == calibrated
    with pytest.raises(KeyError):
        nirs4all.load_workspace_calibrated_result(backup, tcv1_sha256(report))
    with pytest.raises(KeyError):
        nirs4all.load_workspace_robustness_report(backup, tcv1_sha256(calibrated))
    assert not (backup / "store.sqlite").exists()


def test_reapplied_joint_intervals_preserve_target_width_and_physical_rows(workspace):
    source = nirs4all.calibrate_predictions(
        [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], [[1.5, 10.0], [2.0, 21.0], [3.25, 30.0]], ["ca", "cb", "cc"],
        coverages=0.5, multi_target_policy="joint_max", training_ids=())
    key = nirs4all.save_workspace_calibrated_result(workspace, source)
    restored = nirs4all.load_workspace_calibrated_result(workspace, key)
    rows = ["plot-b", "plot-a"]
    prediction = nirs4all.predict_calibrated(restored, [[2.0, 5.0], [1.0, 3.0]], rows)
    assert prediction.sample_ids == rows
    np.testing.assert_array_equal(prediction.interval(0.5).lower, [[1.5, 4.5], [0.5, 2.5]])
    # The first row holds its two targets, the second row misses one: one covered sample of two.
    [metrics] = nirs4all.conformal_metrics(prediction, [[2.0, 5.3], [1.0, 4.0]], sample_ids=rows)
    assert (metrics["n_units"], metrics["n_covered_units"]) == (2, 1)
    with pytest.raises(RuntimeError, match="needs 2 values"):
        nirs4all.predict_calibrated(restored, [[1.0]], ["p"])

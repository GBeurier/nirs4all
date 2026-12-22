"""Read verified prediction evidence across native workspace record families."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.cli.main import main
from nirs4all.data import SpectroDataset


def _invoke(path, capsys, *options, succeeds=True):
    argv = ["nirs4all", "workspace", "robustness", "evidence", "--workspace", str(path), "--json", *options]
    with patch("sys.argv", argv):
        if succeeds:
            main()
        else:
            with pytest.raises(SystemExit) as refused:
                main()
            assert refused.value.code == 1
    output = capsys.readouterr()
    if succeeds:
        return json.loads(output.out)
    assert not output.out
    return output.err


def _save(path, *, x=None):
    labels = ["lot.10", "lot.20"]
    prediction = nirs4all.PredictResult(y_pred=np.array([1.1, 1.9]), sample_ids=labels)
    return nirs4all.save_workspace_predict_result(
        path, prediction, dataset_name="coffee", X=x, model_name="Ridge",
        result_metadata={"robustness_evidence": {"predictor_bundle": "models/ridge.n4a", "publisher": "spectral-test"}},
    )


def _snapshot(path):
    return {entry.relative_to(path): entry.read_bytes() for entry in path.rglob("*") if entry.is_file()}


def test_evidence_keeps_evaluations_and_deduplicates_linked_outputs(tmp_path, capsys):
    project = tmp_path / "workspace"
    native_workspace(project, "create", project_id="cli-spectral")
    x = np.random.default_rng(42).normal(size=(30, 4)).astype(np.float32)
    y = (2 * x[:, 0] + np.sin(x[:, 1])).astype(np.float32)
    y[8] = np.nan
    dataset = SpectroDataset("coffee")
    dataset.set_task_type("regression")
    dataset.add_samples(x[:24], {"partition": "train"})
    dataset.add_samples(x[24:], {"partition": "test"})
    dataset.add_targets(y)
    with nirs4all.run(
        [KFold(3), Ridge()], dataset, workspace_path=project, engine="dag-ml",
        save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        original = {row["id"]: row["partition"] for row in result.predictions.to_dicts()}
    (linked,) = [prediction_id for prediction_id, role in original.items() if role == "prediction"]
    native = native_workspace(project, "read_prediction", prediction_id=linked, read_only=True)["result"]
    assert native["experiment_output"]["run_id"]
    ready = _save(project, x=np.array([[1.0, 10.0], [2.0, 20.0]]))
    absent = _save(project)
    assert nirs4all.load_workspace_predict_result(project, ready).spectral_replay_evidence_status["status"] == "ready_for_spectral_replay"
    before = _snapshot(project)
    with patch("joblib.load", side_effect=AssertionError("Inspecting evidence hydrated fitted state")):
        report = _invoke(project, capsys, "--dataset", "coffee")
        rows = {row["prediction_id"]: row for row in report["predictions"]}
        assert report["count"] == len(report["predictions"]) == len(rows) == len(original) + 2
        assert rows.keys() == original.keys() | {ready, absent}
        assert _invoke(project, capsys, "--id", linked)["predictions"] == [rows[linked]]
        evaluation = next(key for key, role in original.items() if role == "val")
        assert _invoke(project, capsys, "--id", evaluation)["predictions"] == [rows[evaluation]]
        assert {key: rows[key]["partition"] for key in original} == original
        assert rows[ready]["dataset_name"] == "coffee" and rows[ready]["model_name"] == "Ridge"
        assert rows[ready]["partition"] == "prediction"
        assert rows[ready]["publisher"] == "spectral-test"
        assert rows[ready]["spectral_replay_evidence_status"]["has_executable_X_or_spectra"] is True
        assert rows[absent]["spectral_replay_evidence_status"]["has_executable_X_or_spectra"] is False
        assert not rows[absent]["ready"]
        selected = _invoke(project, capsys, "--id", ready, "--ready-only", "--limit", "1")
        assert selected["count"] == selected["ready_count"] == 1
        assert selected["predictions"] == [rows[ready]]
        for filters in (("--id", absent, "--ready-only"), ("--id", ready, "--dataset", "other"), ("--id", "missing"), ("--limit", "0")):
            assert _invoke(project, capsys, *filters)["predictions"] == []
    assert _snapshot(project) == before


def test_retained_input_evidence_distinguishes_refit_from_cv(tmp_path, capsys, monkeypatch):
    project = tmp_path / "retained"
    x = np.arange(144, dtype=float).reshape((36, 4))
    y = np.sin(x[:, 0])
    data = {"train_x": x[:24], "test_x": x[24:], "train_y": y[:24], "test_y": y[24:]}
    with nirs4all.run([KFold(3), Ridge()], data, workspace_path=project, retain_inputs=True, verbose=0) as result:
        expected = {row["id"] for row in result.predictions.to_dicts() if row["fold_id"] == "final"}
    capsys.readouterr()
    monkeypatch.setattr("joblib.load", lambda *a, **k: pytest.fail("diagnostics loaded host state"))
    before = _snapshot(project)
    all_rows = _invoke(project, capsys)
    assert all_rows["count"] == 17
    assert all_rows["ready_count"] == 2
    for row in all_rows["predictions"]:
        status = row["spectral_replay_evidence_status"]
        assert status["has_executable_X_or_spectra"]
        if row["prediction_id"] in expected:
            assert row["ready"] and status["trust_host_state_required"]
            assert status["predictor_refit"]["chain_id"]
            assert status["predictor_bundle"] is None
        else:
            assert not row["ready"] and status["missing"] == ["predictor_bundle"]
    assert {r["prediction_id"] for r in _invoke(project, capsys, "--ready-only")["predictions"]} == expected
    assert _snapshot(project) == before


def test_evidence_refuses_corrupt_records_and_missing_project(tmp_path, capsys):
    missing = tmp_path / "missing"
    _invoke(missing, capsys, succeeds=False)
    assert not missing.exists()

    project = tmp_path / "workspace"
    prediction_id = _save(project, x=np.array([[1.0, 10.0], [2.0, 20.0]]))
    catalog = native_workspace(project, "list", read_only=True)
    (entry,) = catalog["result"]["predictions"]
    (project / "objects" / entry["sha256"]).write_bytes(b"damaged native object")
    before = _snapshot(project)
    assert "object_integrity" in _invoke(project, capsys, "--id", prediction_id, succeeds=False)
    assert _snapshot(project) == before

"""Inspect native workspace history through the SDK CLI."""

import json
import os
import sys

import pytest

import nirs4all
from nirs4all.cli.main import main
from nirs4all.pipeline.dagml.tuning_contracts import TrialResult, TuningResult, parse_tuning_spec

pytestmark = pytest.mark.skipif(not os.environ.get("NIRS4ALL_CORE_CLI"), reason="requires the native Core workspace CLI")


def test_native_workspace_history(tmp_path, monkeypatch, capsys):
    from nirs4all_core import native_workspace

    workspace = tmp_path / "history"
    native_workspace(workspace, "create", project_id="cli-history")

    def cli(*args: str, expected_exit: int = 0) -> str:
        monkeypatch.setattr(sys, "argv", ["nirs4all", "workspace", *args, "--workspace", str(workspace)])
        capsys.readouterr()
        try:
            main()
        except SystemExit as exc:
            assert exc.code == expected_exit
        else:
            assert expected_exit == 0
        captured = capsys.readouterr()
        if expected_exit:
            assert "not found: missing" in captured.err
        return captured.out

    assert json.loads(cli("tuning", "list", "--json")) == []
    tuning = TuningResult(
        tuning=parse_tuning_spec({"engine": "optuna", "space": {"alpha": [0.1, 1.0]}, "sampler": "grid", "n_trials": 2}),
        best_params={"alpha": 0.1},
        best_value=0.0,
        trials=(TrialResult(number=0, params={"alpha": 0.1}, value=0.0, state="COMPLETE", diagnostics={}),),
        optimizer="optuna",
    )
    calibrated = nirs4all.calibrate(
        y_true=[1.0, 2.0, 3.0, 4.0],
        y_pred_calibration=[0.5, 2.0, 3.0, 4.0],
        y_pred=[12.0, -0.0],
        calibration_sample_ids=["c1", "c2", "c3", "c4"],
        prediction_sample_ids=["new.Z", "new.A"],
        coverage=[0.5, 0.875],
        target_name="zinc",
    )
    report = nirs4all.robustness(
        calibrated.to_predict_result(), y_true=[12.0, 0.125], metadata={"batch": ["old", "new"]}, slice_by=["batch"],
    )

    key = "study.1"
    metadata = {"campaign": "récolte"}
    nirs4all.save_workspace_tuning_result(workspace, tuning, tuning_id=key, name="Original", metadata=metadata)
    nirs4all.save_workspace_calibrated_result(workspace, calibrated, conformal_id=key, name="Original", metadata=metadata)
    nirs4all.save_workspace_robustness_report(workspace, report, robustness_id=key, name="Original", metadata=metadata)
    nirs4all.save_workspace_tuning_result(workspace, tuning, tuning_id="study.2", name="Latest")

    def unexpected_execution(*args, **kwargs):
        pytest.fail("history inspection must not execute a study or pipeline")

    monkeypatch.setattr(nirs4all, "tune_native", unexpected_execution)
    monkeypatch.setattr(nirs4all, "run", unexpected_execution)
    revision = native_workspace(workspace, "identity", read_only=True)["revision"]

    cases = (
        ("tuning", tuning, ["--format", "json"], "result_json", {"engine": "optuna", "n_trials": 1}),
        ("conformal", calibrated, [], "result_json", {"target_name": "zinc", "coverages": "[0.5, 0.875]"}),
        ("robustness", report, ["--format", "json"], "report_json", {"scenario_count": 1, "slice_by": '["batch"]'}),
    )
    for kind, original, export_options, json_field, expected_columns in cases:
        page = ["--limit", "1", "--offset", "1"] if kind == "tuning" else []
        [row] = json.loads(cli(kind, "list", "--json", *page))
        assert row[f"{kind}_id"] == key
        assert row["name"] == "Original"
        assert row["created_at"] is None
        assert json.loads(row["metadata"]) == metadata
        assert row["result_fingerprint"] == original.fingerprint
        assert {field: row[field] for field in expected_columns} == expected_columns
        assert row[json_field] == original.to_json(indent=None)
        assert json.loads(cli(kind, "show", key, "--json")) == original.to_dict()
        assert cli(kind, "export", original.fingerprint, "--compact", *export_options) == original.to_json(indent=None)
        output = tmp_path / "exports" / f"{kind}.json"
        assert cli(kind, "export", key, "--output", str(output), *export_options) == ""
        assert output.read_text(encoding="utf-8") == original.to_json()
        missing_output = tmp_path / f"missing-{kind}.json"
        assert cli(kind, "export", "missing", "--output", str(missing_output), expected_exit=1) == ""
        assert not missing_output.exists()

    newest = json.loads(cli("tuning", "list", "--json", "--limit", "1"))
    assert [row["tuning_id"] for row in newest] == ["study.2"]
    assert cli("tuning", "export", key, "--compact") == tuning.to_summary_json(indent=None)
    assert cli("robustness", "export", key, "--format", "markdown") == report.to_markdown()
    prediction = json.loads(cli("conformal", "show", key, "--as-predict-result", "--json"))
    assert prediction["sample_ids"] == ["new.Z", "new.A"]
    assert sorted(prediction["intervals"]) == ["0.5", "0.875"]
    applied = json.loads(cli("conformal", "predict", calibrated.fingerprint, "--sample-ids", "fresh.B,fresh.A", "--y-pred", "20,10", "--json"))
    assert applied["sample_ids"] == ["fresh.B", "fresh.A"]
    assert applied["y_pred"] == [20.0, 10.0]
    assert applied["conformal_guarantee_status"]["status"] == "active"
    assert applied["intervals"]["0.5"]["lower"] == applied["intervals"]["0.5"]["upper"] == [20.0, 10.0]
    assert applied["intervals"]["0.875"]["lower"] == [float("-inf")] * 2
    assert applied["intervals"]["0.875"]["upper"] == [float("inf")] * 2
    assert native_workspace(workspace, "verify_objects", read_only=True)["revision"] == revision
    assert not (workspace / "store.sqlite").exists()

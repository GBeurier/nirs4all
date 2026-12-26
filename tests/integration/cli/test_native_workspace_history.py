"""Inspect native workspace history through the SDK CLI."""

import json
import os
import sys

import pytest
from sklearn.dummy import DummyRegressor

import nirs4all
from nirs4all.cli.main import main
from nirs4all.pipeline.dagml.training_contracts import tcv1_sha256
from nirs4all.pipeline.dagml.tuning_contracts import TrialResult, TuningResult, parse_tuning_spec

pytestmark = pytest.mark.skipif(not os.environ.get("NIRS4ALL_CORE_CLI"), reason="requires the native Core workspace CLI")


def test_native_workspace_history(tmp_path, monkeypatch, capsys):
    from nirs4all_core import native_workspace

    workspace = tmp_path / "history"
    native_workspace(workspace, "create", project_id="cli-history")

    def cli(*args: str, error: str | None = None) -> str:
        monkeypatch.setattr(sys, "argv", ["nirs4all", "workspace", *args, "--workspace", str(workspace)])
        capsys.readouterr()
        try:
            main()
        except SystemExit as exc:
            assert exc.code == (1 if error else 0)
        else:
            assert error is None
        captured = capsys.readouterr()
        if error:
            assert error in captured.err
        return captured.out

    assert json.loads(cli("tuning", "list", "--json")) == []
    tuning = TuningResult(
        tuning=parse_tuning_spec({"engine": "optuna", "space": {"alpha": [0.1, 1.0]}, "sampler": "grid", "n_trials": 2}),
        best_params={"alpha": 0.1},
        best_value=0.0,
        trials=(TrialResult(number=0, params={"alpha": 0.1}, value=0.0, state="COMPLETE", diagnostics={}),),
        optimizer="optuna",
    )
    calibrated = nirs4all.calibrate_predictions([1.0, 2.0, 3.0, 4.0], [0.5, 2.0, 3.0, 4.0], ["c1", "c2", "c3", "c4"],
                                                coverages=[0.5, 0.875], small_sample_policy="unbounded", training_ids=())
    rows = ([[1.0], [2.0]], [12.0, 0.125], ["new.Z", "new.A"], {"batch": ["old", "new"]})
    report = nirs4all.robustness(DummyRegressor().fit([[0.0]], [3.0]), rows, slice_by="batch", scenarios=[{"kind": "spectral_offset", "severity": 1.0}])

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
        ("conformal", calibrated, [], "calibration_json", {"guarantee": "active", "coverages": "[0.5, 0.875]"}),
        ("robustness", report, ["--format", "json"], "report_json", {"scenario_count": 1, "slice_by": '["batch"]'}),
    )
    fingerprints = {kind: original.fingerprint if kind == "tuning" else tcv1_sha256(original) for kind, original, *_ in cases}
    for kind, original, export_options, json_field, expected_columns in cases:
        public, compact = (original.to_dict(), ["--compact"]) if kind == "tuning" else (original, [])
        page = ["--limit", "1", "--offset", "1"] if kind == "tuning" else []
        [row] = json.loads(cli(kind, "list", "--json", *page))
        assert row[f"{kind}_id"] == key
        assert row["name"] == "Original"
        assert row["created_at"] is None
        assert json.loads(row["metadata"]) == metadata
        assert row["result_fingerprint"] == fingerprints[kind]
        assert {field: row[field] for field in expected_columns} == expected_columns
        assert json.loads(row[json_field]) == public
        assert json.loads(cli(kind, "show", key, "--json")) == public
        assert json.loads(cli(kind, "export", fingerprints[kind], *compact, *export_options)) == public
        output = tmp_path / "exports" / f"{kind}.json"
        assert cli(kind, "export", key, "--output", str(output), *export_options) == ""
        assert json.loads(output.read_text(encoding="utf-8")) == public
        missing_output = tmp_path / f"missing-{kind}.json"
        assert cli(kind, "export", "missing", "--output", str(missing_output), error="not found: missing") == ""
        assert not missing_output.exists()

    newest = json.loads(cli("tuning", "list", "--json", "--limit", "1"))
    assert [row["tuning_id"] for row in newest] == ["study.2"]
    assert cli("tuning", "export", key, "--compact") == tuning.to_summary_json(indent=None)
    applied = json.loads(cli("conformal", "predict", fingerprints["conformal"], "--sample-ids", "fresh.B,fresh.A", "--y-pred", "20,10", "--json"))
    assert applied["sample_ids"] == ["fresh.B", "fresh.A"]
    assert applied["y_pred"] == [20.0, 10.0]
    assert applied["conformal_guarantee_status"]["status"] == "active"
    assert applied["intervals"]["0.5"]["lower"] == applied["intervals"]["0.5"]["upper"] == [20.0, 10.0]
    assert applied["intervals"]["0.875"]["lower"] == [float("-inf")] * 2
    assert applied["intervals"]["0.875"]["upper"] == [float("inf")] * 2
    assert native_workspace(workspace, "verify_objects", read_only=True)["revision"] == revision
    assert not (workspace / "store.sqlite").exists()


    for kind, *_ in cases:
        profile = f"nirs4all.python.{kind}-result.v1"
        stored = native_workspace(workspace, "read_record", profile=profile, record_id=key, read_only=True)["result"]
        corrupted_provenance = {
            "tuning": ("score_scope", "other_objective", "unknown score scope"),
            "conformal": ("calibration", "guarantee", "was changed after it was saved"),
            "robustness": ("report", "mode", "was changed after it was saved"),
        }[kind]
        for field, value, error in (corrupted_provenance, *([("result", None, "fingerprint mismatch")] if kind == "tuning" else [])):
            document = json.loads(stored["payload_json"])
            if field == "result":
                document["result"]["optimizer"] = "different-optimizer"
            elif kind != "tuning":
                document["result"][field][value] = "altered"
            else:
                document["provenance"][field] = value
            corrupt_id = f"bad.{field}"
            native_workspace(
                workspace, "append_record", profile=profile, record_id=corrupt_id,
                fingerprint=fingerprints[kind], payload_json=json.dumps(document),
            )
            # Core stores host JSON opaquely, so this is a valid Core receipt
            # whose scientific payload or provenance the SDK must reject.
            assert cli(kind, "show", corrupt_id, "--json", error=error) == ""
            assert cli(kind, "list", "--limit", "1", "--json", error=error) == ""
        valid_page = json.loads(cli(kind, "list", "--limit", "1", "--offset", "2" if kind == "tuning" else "1", "--json"))
        assert valid_page[0]["result_fingerprint"] == fingerprints[kind]

    calls = []

    def track_native_workspace(path, operation, **kwargs):
        calls.append(operation)
        return native_workspace(path, operation, **kwargs)

    monkeypatch.setattr("nirs4all_core.native_workspace", track_native_workspace)
    tuning_page = json.loads(cli("tuning", "list", "--limit", "2", "--offset", "2", "--json"))
    assert [row["tuning_id"] for row in tuning_page] == ["study.2", key]
    assert [operation for operation in calls if operation != "identity"] == ["read_records"]

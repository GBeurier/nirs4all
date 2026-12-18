"""Reopen an offline v5 copy and check SDK relationships behind the Core inventory."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

import nirs4all
from nirs4all.cli.commands.workspace import workspace_copy_v5
from nirs4all.pipeline.dagml.conformal_contracts import CalibratedRunResult
from nirs4all.pipeline.dagml.tuning_contracts import TrialResult, TuningResult, parse_tuning_spec
from nirs4all.pipeline.storage import WorkspaceStore


def _save_results(store: WorkspaceStore, run_id: str) -> dict[str, str]:
    """Record a score-only chain with its tuning history and calibrated test predictions."""
    pipeline_id = store.begin_pipeline(run_id, "ridge", [{"model": "Ridge"}], [], "grain", "grain-hash")
    chain_id = store.save_chain(pipeline_id, [{"operator_class": "Ridge"}], 0, "Ridge", "", "score_only", {}, {})
    owner = {"run_id": run_id, "pipeline_id": pipeline_id, "chain_id": chain_id}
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
    store.save_tuning_result(tuning, **owner, metadata={"scope": "validation"})
    prediction_id = store.save_prediction(
        pipeline_id=pipeline_id, chain_id=chain_id, dataset_name="grain", model_name="Ridge", model_class="Ridge", fold_id="fold_0", partition="test",
        val_score=0.25, test_score=1.0, train_score=None, metric="rmse", task_type="regression", n_samples=2, n_features=3,
        scores={"test": {"rmse": 1.0}}, best_params=tuning.best_params, branch_id=None, branch_name=None, exclusion_count=0, exclusion_rate=0.0,
    )
    actual, predicted = np.array([9.0, 21.0]), np.array([10.0, 20.0])
    store.array_store.save_batch([{"prediction_id": prediction_id, "dataset_name": "grain", "y_true": actual, "y_pred": predicted}])
    calibrated = nirs4all.calibrate(
        y_true=[1.0, 2.0, 3.0, 4.0],
        y_pred_calibration=[1.5, 2.0, 3.5, 4.0],
        y_pred=predicted,
        calibration_sample_ids=["c1", "c2", "c3", "c4"],
        prediction_sample_ids=["p1", "p2"],
        coverage=0.8,
    )
    assert isinstance(calibrated, CalibratedRunResult)
    conformal_id = store.save_conformal_result(calibrated, **owner, prediction_id=prediction_id, metadata={"scope": "test"})
    report = nirs4all.robustness(calibrated.to_predict_result(), y_true=actual, metadata={"batch": ["a", "b"]}, slice_by=["batch"])
    store.save_robustness_result(report, **owner, prediction_id=prediction_id, conformal_id=conformal_id, metadata={"slice_by": ["batch"]})
    store.complete_pipeline(pipeline_id, best_val=0.25, best_test=1.0, metric="rmse", duration_ms=10)
    store.complete_run(run_id, {"metric": "rmse"})
    return {**owner, "prediction_id": prediction_id, "conformal_id": conformal_id}


def test_v5_copy_preserves_projects_attempts_and_result_links(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Exercise the SDK copy handler and compare Core and SDK views after backup and restore."""
    core = pytest.importorskip("nirs4all_core")
    if not callable(getattr(core, "native_workspace", None)):
        pytest.skip("the installed Core lacks native workspace support")
    source, native, backup, restored = (tmp_path / name for name in ("source", "native", "backup", "restored"))
    with WorkspaceStore(source) as store:
        project = store.create_project("grain")
        empty = store.create_project("empty")
        completed = store.begin_run("completed", {}, [{"name": "grain"}])
        store.set_run_project(completed, project)
        links = _save_results(store, completed)
        failed = store.begin_run("failed", {}, [])
        store.set_run_project(failed, empty)
        store.set_run_project(failed, project)
        failed_pipeline = store.begin_pipeline(failed, "bad input", [], [], "grain", "grain-hash")
        store.fail_pipeline(failed_pipeline, "private pipeline diagnostic")
        store.fail_run(failed, "private run diagnostic")
        running = store.begin_run("unassigned", {}, [])
        store.begin_pipeline(running, "loading", [], [], "grain", "grain-hash")
        store.update_project(project, "grain revised", description="Two attempts")

    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    workspace_copy_v5(Namespace(input=source, output=native, project_id="copied", metadata_only_id=[]))
    assert json.loads(capsys.readouterr().out)["checked_array_rows"] == 1
    workspace = core.native_workspace
    receipt = workspace(native, "verify_sdk_v5", source=str(source), read_only=True)
    workspace(native, "backup", destination=str(backup), read_only=True)
    with pytest.raises(RuntimeError, match=receipt["workspace_id"]):
        WorkspaceStore(backup)
    assert not (backup / "store.sqlite").exists()
    listing = workspace(backup, "list", read_only=True)["result"]
    attempts = {r["sdk_run_id"]: (r["sdk_project_id"], r["status"]) for r in listing["sdk_attempts"]}
    assert attempts == {completed: (project, "completed"), failed: (project, "failed"), running: (None, "running")}
    assert "private pipeline diagnostic" not in json.dumps(listing)
    assert "private run diagnostic" not in json.dumps(listing)
    workspace(backup, "restore_sdk_v5", destination=str(restored), read_only=True)
    assert workspace(backup, "verify_sdk_v5", source=str(restored), read_only=True)["result"] == receipt["result"]
    assert {p: p.read_bytes() for p in source.rglob("*") if p.is_file()} == before

    with WorkspaceStore.open_readonly(source) as old, WorkspaceStore.open_readonly(restored) as new:
        assert old.list_projects().sort("project_id").equals(new.list_projects().sort("project_id"))
        assert set(new.list_runs(project_id=project)["run_id"]) == {completed, failed}
        assert new.list_runs(project_id=empty).is_empty()
        for run_id, (project_id, status) in attempts.items():
            run = new.get_run(run_id)
            assert run is not None and run == old.get_run(run_id)
            assert (run["project_id"], run["status"]) == (project_id, status)
            assert new.list_pipelines(run_id).equals(old.list_pipelines(run_id))
        assert new.list_runs(status="failed")["error"].to_list() == ["private run diagnostic"]
        assert new.list_pipelines(failed)["error"].to_list() == ["private pipeline diagnostic"]
        chain = new.get_chain(links["chain_id"])
        assert chain is not None and chain == old.get_chain(links["chain_id"])
        assert chain["pipeline_id"] == links["pipeline_id"]
        prediction = new.get_prediction(links["prediction_id"], load_arrays=True)
        assert prediction is not None and prediction["chain_id"] == links["chain_id"]
        np.testing.assert_equal(prediction, old.get_prediction(links["prediction_id"], load_arrays=True))
        for kind in ("tuning", "conformal", "robustness"):
            query = f"list_{kind}_results"
            original = getattr(old, query)()
            assert original.equals(getattr(new, query)())
            (row,) = original.to_dicts()
            keys = ("run_id", "pipeline_id", "chain_id") if kind == "tuning" else links.keys()
            for key in keys:
                assert row[key] == links[key]
            loader = f"load_{kind}_result"
            result_id = row[f"{kind}_id"]
            expected = getattr(old, loader)(result_id).to_dict()
            assert getattr(new, loader)(result_id).to_dict() == expected
            assert getattr(new, loader)(row["result_fingerprint"]).to_dict() == expected

    # A reassignment leaves all counts intact. The original receipt must reject the changed copy.
    with WorkspaceStore(restored) as edited:
        edited.set_run_project(failed, empty)
    with pytest.raises(RuntimeError, match="sdk_database_mismatch"):
        workspace(backup, "verify_sdk_v5", source=str(restored), read_only=True)

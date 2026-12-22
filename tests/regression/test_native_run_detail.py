"""Read published SDK run details and Studio owner inputs from one Core revision."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict

import nirs4all
from nirs4all.pipeline.storage import WorkspaceStore, studio_run_detail_http_inputs_v1
from tests._core_reads import needs_read_at_revision


def _data():
    x = np.random.default_rng(42).normal(size=(30, 5)).astype(np.float32)
    return x, 2 * x[:, 0] + x[:, 1] ** 2


@pytest.fixture(scope="module")
def published_group(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("native-run-detail") / "project"
    native_workspace(workspace, "create", project_id="run-detail")
    x, y = _data()
    with WorkspaceStore(workspace) as writer:
        group_id = writer.begin_run("Ridge comparison café", {}, [])
    children = {}
    for folds, seed in ((3, 17), (4, 23)):
        with nirs4all.run(
            [KFold(folds, shuffle=True, random_state=seed), Ridge(alpha=folds)], (x, y, {"train": 24}),
            name=f"Ridge-{folds}", engine="dag-ml", workspace_path=workspace, store_run_id=group_id,
            save_artifacts=True, save_charts=False, verbose=0,
        ) as trained:
            (metadata,) = trained.per_dataset.values()
            assert metadata["run_id"] == group_id
        with open_workspace(workspace) as project:
            (child_id,) = {entry["run_id"] for entry in project.runs()} - children.keys()
        children[child_id] = (folds, seed)
    return workspace, group_id, children


def _snapshot(workspace):
    return {path.relative_to(workspace): path.read_bytes() for path in workspace.rglob("*") if path.is_file()}


def _pin(workspace):
    receipt = native_workspace(workspace, "identity", read_only=True)
    return {"expected_workspace_id": receipt["workspace_id"], "expected_revision": receipt["revision"]}


def test_native_run_detail_is_cold_deterministic_and_read_only(published_group):
    workspace, group_id, children = published_group
    before = _snapshot(workspace)
    with (
        patch("joblib.load", side_effect=AssertionError("run detail hydrated retained state")),
        patch.object(Ridge, "predict", side_effect=AssertionError("run detail executed prediction")),
        patch.object(Ridge, "fit", side_effect=AssertionError("run detail fitted a model")),
        open_workspace(workspace) as project,
        WorkspaceStore.open_readonly(workspace) as store,
    ):
        assert {entry["run_id"] for entry in project.runs() if entry["model_retained"]} == set(children)
        detail = store.run_detail(group_id)
        assert detail == store.run_detail(group_id)
        assert detail["run_id"] == group_id
        assert detail["name"] == "Ridge comparison café"
        assert detail["status"] == "running"
        assert detail["completed_at"] is None
        assert detail["log_summary"] == []
        assert len(detail["pipelines"]) == len(children)
        for pipeline in detail["pipelines"]:
            assert pipeline["run_id"] == group_id
            assert pipeline["engine"] == "dag-ml"
            assert pipeline == store.get_pipeline(pipeline["pipeline_id"])
        for child in children:
            assert store.get_run(child)["config"]["has_refit"] is True
        assert store.run_detail("missing-run") is None
        assert store.run_runtime("missing-run") is None
        with pytest.raises(RuntimeError, match="read-only"):
            store.complete_run(group_id, {})

    assert _snapshot(workspace) == before
    assert not (workspace / "store.sqlite").exists()


def test_native_run_detail_http_inputs_join_by_pipeline_identity(published_group):
    workspace, group_id, children = published_group
    pin = _pin(workspace)
    before = _snapshot(workspace)
    with patch("joblib.load", side_effect=AssertionError("HTTP owner hydrated retained state")), open_workspace(workspace) as project:
        payload = studio_run_detail_http_inputs_v1(workspace, group_id, **pin)
        repeated = studio_run_detail_http_inputs_v1(workspace, group_id, **pin)
        assert json.dumps(payload, allow_nan=False, sort_keys=True) == json.dumps(repeated, allow_nan=False, sort_keys=True)
        assert studio_run_detail_http_inputs_v1(workspace, "missing-run", **pin) is None
        assert list(payload) == [
            "source_branch", "run_detail", "pipeline_splitters", "pipeline_runtime", "runtime_column_provenance", "results", "results_count",
        ]
        assert payload["source_branch"] == "core"
        detail = payload["run_detail"]
        assert detail["run_id"] == group_id
        order = [pipeline["pipeline_id"] for pipeline in detail["pipelines"]]
        assert len(order) == len(set(order)) == payload["results_count"] == 2
        for field in ("pipeline_splitters", "pipeline_runtime"):
            assert [row["pipeline_id"] for row in payload[field]] == order
        assert [row["pipeline_config_id"] for row in payload["results"]] == order
        assert payload["runtime_column_provenance"]["engine"] == "core"
        assert payload["runtime_column_provenance"]["native_result_refs"] == "core"
        assert payload["runtime_column_provenance"]["fallback_policy"] == "absent"
        by_run = {entry["run_id"]: entry for entry in project.runs()}
        observed = set()
        for runtime, result in zip(payload["pipeline_runtime"], payload["results"], strict=True):
            (ref,) = runtime["native_result_refs"]
            child_id = ref["run_id"]
            observed.add(child_id)
            assert ref == {"run_id": child_id, "sha256": by_run[child_id]["sha256"]}
            assert runtime["engine"] == "dag-ml"
            assert runtime["fallback_policy"] is None
            assert runtime["runtime_manifest"]["requirements"] == by_run[child_id]["requirements"]
            (scores,) = project.score_summaries(child_id)
            assert scores["cv_fold_count"] == children[child_id][0]
            assert result["run_id"] == group_id
            assert result["metric"] == scores["metric"] == "rmse"
            # The pooled score of all validation rows, not the mean of the folds.
            folds, seed = children[child_id]
            x, y = _data()
            pooled = cross_val_predict(Ridge(alpha=folds), x[:24], y[:24], cv=KFold(folds, shuffle=True, random_state=seed))
            assert result["best_score"] == pytest.approx(root_mean_squared_error(y[:24], pooled), abs=2e-6)
            assert result["best_test_score"] == scores["final_scores"]["test"]["rmse"]
        assert observed == set(children)
    assert _snapshot(workspace) == before


def test_native_run_detail_http_inputs_report_the_published_splitter(published_group):
    workspace, group_id, children = published_group
    payload = studio_run_detail_http_inputs_v1(workspace, group_id, **_pin(workspace))
    assert len(payload["pipeline_splitters"]) == len(children)
    for pipeline, runtime, splitter_row in zip(
        payload["run_detail"]["pipelines"], payload["pipeline_runtime"], payload["pipeline_splitters"], strict=True,
    ):
        (ref,) = runtime["native_result_refs"]
        folds, seed = children[ref["run_id"]]
        assert runtime["pipeline_id"] == pipeline["pipeline_id"] == splitter_row["pipeline_id"]
        authored, = [step for step in pipeline["original_template"] if isinstance(step, dict) and step.get("class", "").endswith(".KFold")]
        assert authored["params"] == {"n_splits": folds, "shuffle": True, "random_state": seed}
        splitter = splitter_row["splitter"]
        assert splitter is not None, f"Native run detail lost the splitter for {ref['run_id']}"
        assert splitter["reference"].endswith(".KFold")
        assert {key: value for key, value in splitter.items() if key != "reference"} == {
            "splitter_class": "KFold", "n_splits": folds, "shuffle": True, "random_state": seed,
            "test_size": None, "group_by": None,
        }


def test_native_run_detail_http_owner_imports_no_studio_in_fresh_cpython(published_group):
    workspace, group_id, _ = published_group
    before = _snapshot(workspace)
    code = """
import json
import sys
from unittest.mock import patch

sys.path[:0] = json.loads(sys.argv[1])
blocked = ("fastapi", "tests._legacy_runner", "nirs4all.pipeline.runner")
sys.modules.update(dict.fromkeys(blocked))
from nirs4all.pipeline.storage import studio_run_detail_http_inputs_v1

with patch("joblib.load", side_effect=AssertionError("fresh run detail hydrated retained state")):
    payload = studio_run_detail_http_inputs_v1(sys.argv[2], sys.argv[3], **json.loads(sys.argv[4]))
assert all(sys.modules[name] is None for name in blocked)
assert not any(name.startswith("fastapi.") for name in sys.modules)
print(json.dumps(payload, allow_nan=False))
"""
    pin = _pin(workspace)
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code, json.dumps([p for p in sys.path if p]), str(workspace), group_id, json.dumps(pin)],
        check=True, capture_output=True, text=True, timeout=30,
    )
    assert json.loads(completed.stdout) == studio_run_detail_http_inputs_v1(workspace, group_id, **pin)
    assert _snapshot(workspace) == before


def test_native_run_detail_refuses_wrong_identity_and_corrupted_record(published_group, tmp_path):
    source, group_id, children = published_group
    other = tmp_path / "substituted"
    native_workspace(other, "create", project_id="run-detail")
    pin = _pin(source)
    with pytest.raises(RuntimeError, match="workspace_identity_mismatch"):
        studio_run_detail_http_inputs_v1(other, group_id, **pin)
    with pytest.raises(ValueError, match="requires both expected_workspace_id and expected_revision"):
        studio_run_detail_http_inputs_v1(source, group_id, expected_workspace_id=pin["expected_workspace_id"])

    corrupt = tmp_path / "corrupt"
    native_workspace(source, "backup", read_only=True, destination=str(corrupt), **pin)
    receipt = native_workspace(corrupt, "list", read_only=True)
    companion = next(
        record for record in receipt["result"]["records"]
        if record["profile"] == "nirs4all.python.run.v1" and record["record_id"] in children
    )
    blob = corrupt / "objects" / companion["sha256"]
    blob.write_bytes(blob.read_bytes() + b"[")
    before = _snapshot(corrupt)
    with pytest.raises(RuntimeError, match="object_integrity"):
        studio_run_detail_http_inputs_v1(corrupt, group_id, **_pin(corrupt))
    assert _snapshot(corrupt) == before


@needs_read_at_revision
def test_native_run_detail_http_inputs_keep_one_revision_during_a_commit(published_group, tmp_path, monkeypatch):
    source, group_id, children = published_group
    workspace = tmp_path / "concurrent"
    native_workspace(source, "backup", read_only=True, destination=str(workspace), **_pin(source))
    old_pin = _pin(workspace)
    original = WorkspaceStore.run_detail
    read_status = []

    def read_then_complete(store, run_id):
        detail = original(store, run_id)
        read_status.append(detail["status"])
        with WorkspaceStore(workspace) as writer:
            writer.complete_run(group_id, {"child_count": len(children)})
        return detail

    with monkeypatch.context() as hook:
        hook.setattr(WorkspaceStore, "run_detail", read_then_complete)
        during = studio_run_detail_http_inputs_v1(workspace, group_id, **old_pin)
    assert during["run_detail"]["status"] == "running" and during["run_detail"]["completed_at"] is None
    assert read_status == ["running"]

    new_pin = _pin(workspace)
    assert new_pin["expected_revision"] == old_pin["expected_revision"] + 1
    with pytest.raises(RuntimeError, match="revision_conflict"):
        studio_run_detail_http_inputs_v1(workspace, group_id, **old_pin)
    fresh = studio_run_detail_http_inputs_v1(workspace, group_id, **new_pin)
    assert fresh["run_detail"]["status"] == "completed"
    assert fresh["run_detail"]["summary"] == {"child_count": len(children)}
    assert fresh["run_detail"]["completed_at"]
    assert fresh["results_count"] == len(children)

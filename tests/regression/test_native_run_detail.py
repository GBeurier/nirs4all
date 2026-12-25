"""Read published SDK run details from Core."""

from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.storage import WorkspaceStore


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

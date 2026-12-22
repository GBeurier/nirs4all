"""Public retirement of SDK runs published to a Core project."""

from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.workspace.store import WorkspaceStore

_RUN = "nirs4all.python.run.v1"
_GROUP = "nirs4all.python.run-group.v1"
_END = "nirs4all.python.run-end.v1"
_SUMMARY = {"completed_pipelines": 2}


def _inventory(workspace):
    return native_workspace(workspace, "list", read_only=True)


def _active(inventory):
    return {entry["run_id"]: entry["sha256"] for entry in inventory["result"]["runs"]}


def _train(workspace, name, parent=None):
    before = _active(_inventory(workspace))
    x = np.random.default_rng(42).normal(size=(30, 5)).astype(np.float32)
    y = 2 * x[:, 0] + x[:, 1] ** 2
    with nirs4all.run(
        [KFold(3), Ridge()],
        (x, y, {"train": 24}),
        name=name,
        project="retirement-study",
        engine="dag-ml",
        workspace_path=workspace,
        store_run_id=parent,
        save_artifacts=True,
        save_charts=False,
        verbose=0,
    ):
        pass
    (run_id,) = set(_active(_inventory(workspace))) - before.keys()
    return run_id


@pytest.fixture
def workspace(tmp_path):
    project = tmp_path / "project"
    native_workspace(project, "create", project_id="run-removal")
    return project


@pytest.fixture
def running_group(workspace):
    with WorkspaceStore(workspace) as writer:
        group = writer.begin_run("Ridge comparison café", {}, [])
    children = [_train(workspace, f"Ridge {i}", group) for i in range(2)]
    assert len(set(children)) == 2
    return group, children


def test_delete_closed_group_atomically_and_preserve_history(workspace, running_group, tmp_path):
    group, children = running_group
    before = _inventory(workspace)
    with WorkspaceStore(workspace) as store:
        with pytest.raises(ValueError):
            store.delete_run(group)
        with pytest.raises(ValueError):
            store.delete_run(children[0])
    assert _inventory(workspace) == before

    with WorkspaceStore(workspace) as store:
        store.complete_run(group, _SUMMARY)

    before = _inventory(workspace)
    digests = _active(before)
    assert set(digests) == set(children)
    with open_workspace(workspace) as opened:
        group_history = opened.record(_GROUP, group)
        end_history = opened.record(_END, group)
        child_history = {child: opened.record(_RUN, child) for child in children}
    assert group_history is not None
    assert end_history is not None
    (group_digest,) = (row["sha256"] for row in before["result"]["records"] if (row["profile"], row["record_id"]) == (_GROUP, group))
    for child, companion in child_history.items():
        assert companion is not None
        assert {"kind": "run", "run_id": child, "sha256": digests[child]} in companion["references"]
        assert {"kind": "record", "profile": _GROUP, "record_id": group, "sha256": group_digest} in companion["references"]

    with patch("joblib.load", side_effect=AssertionError("retirement hydrated a model")):
        with WorkspaceStore(workspace) as store:
            store.check_identity(before["workspace_id"], before["revision"])
            assert len(store.run_detail(group)["pipelines"]) == 2
            with pytest.raises(ValueError):
                store.delete_run(children[0])
            assert _inventory(workspace) == before
            predictions = store.query_predictions(run_id=group).height
            # The group, and one pipeline and one chain for each of its two runs.
            assert store.delete_run(group) == 1 + 2 + 2 + predictions
            assert store.run_detail(group) is None

        after = _inventory(workspace)
        assert after["workspace_id"] == before["workspace_id"]
        assert after["revision"] == before["revision"] + 1
        assert _active(after) == {}
        assert {row["run_id"]: (row["sha256"], row["removed_revision"]) for row in after["result"]["removed_runs"]} == {child: (digests[child], after["revision"]) for child in children}

        backup = tmp_path / "backup"
        native_workspace(workspace, "backup", read_only=True, destination=str(backup))
        native_workspace(backup, "verify_objects", read_only=True)
        for root in (workspace, backup):
            with WorkspaceStore.open_readonly(root) as store:
                assert store.get_run(group) is None
                assert store.list_runs().is_empty()
                assert store.list_pipelines(run_id=group).is_empty()
                assert all(store.get_run(child) is None for child in children)
            with open_workspace(root) as opened:
                assert opened.record(_GROUP, group) == group_history
                assert opened.record(_END, group) == end_history
                assert {child: opened.record(_RUN, child) for child in children} == child_history


def test_existing_writer_never_creates_a_replacement_project(tmp_path):
    missing = tmp_path / "removed"
    with pytest.raises(FileNotFoundError):
        WorkspaceStore(missing, create=False)
    assert not missing.exists()


def test_delete_standalone_checks_permissions_identity_and_revision(workspace):
    run_id = _train(workspace, "Standalone Ridge")
    original = _inventory(workspace)
    with WorkspaceStore.open_readonly(workspace) as reader:
        assert reader.get_run(run_id)["run_id"] == run_id
        assert reader.list_runs(project_id="retirement-study")["run_id"].to_list() == [run_id]
        with pytest.raises(PermissionError):
            reader.delete_run(run_id)
    with WorkspaceStore(workspace) as stale:
        assert stale.delete_run("missing") == 0
        assert _inventory(workspace) == original

        with WorkspaceStore(workspace) as other:
            group = other.begin_run("Competing publication", {}, [])
            other.complete_run(group, {})
        current = _inventory(workspace)
        with pytest.raises(RuntimeError, match="revision_conflict"):
            stale.delete_run(run_id)
        assert _inventory(workspace) == current

    with WorkspaceStore(workspace) as writer:
        predictions = writer.query_predictions(run_id=run_id).height
        assert predictions
        assert writer.delete_run(run_id) == 3 + predictions
        assert writer.get_run(run_id) is None
        assert writer.get_run(group)["status"] == "completed"
        group_revision = _inventory(workspace)["revision"]
        assert writer.delete_run(group) == 1
        assert writer.get_run(group) is None
    after = _inventory(workspace)
    assert after["workspace_id"] == original["workspace_id"]
    assert after["revision"] == group_revision + 1
    assert not _active(after)
    with WorkspaceStore.open_readonly(workspace) as reader:
        assert reader.list_runs().is_empty()


def test_externally_retired_child_invalidates_closed_group_summary(workspace, running_group):
    group, (retired, remaining) = running_group
    with WorkspaceStore(workspace) as store:
        store.complete_run(group, _SUMMARY)
        assert store.get_run(group)["summary"] == _SUMMARY

    before = _inventory(workspace)
    native_workspace(
        workspace,
        "remove_run",
        run_id=retired,
        workspace_id=before["workspace_id"],
        expected_revision=before["revision"],
    )
    after = _inventory(workspace)
    with WorkspaceStore.open_readonly(workspace) as reader:
        group_detail = reader.run_detail(group)
        assert group_detail["pipelines"] == reader.run_detail(remaining)["pipelines"]
        assert group_detail["status"] == "incomplete"
        assert "removed" in group_detail["error"].lower()
        assert group_detail["summary"] is None
        assert len(group_detail["pipelines"]) == 1
        assert reader.get_run(retired) is None
        assert reader.get_run(remaining)["run_id"] == remaining
        listed = reader.list_runs().row(0, named=True)
        assert (listed["run_id"], listed["status"], listed["summary"]) == (group, "incomplete", None)
    with open_workspace(workspace) as project:
        assert project.record(_END, group) is not None
    assert _inventory(workspace) == after


def test_child_cannot_publish_after_group_completes(workspace, monkeypatch):
    with WorkspaceStore(workspace) as writer:
        group = writer.begin_run("Racing Ridge", {}, [])

    completed = []

    def complete_before_import(path, operation, **kwargs):
        if operation == "import_host_experiment":
            assert path == workspace
            assert not completed
            assert _active(_inventory(workspace)) == {}
            with WorkspaceStore(workspace) as writer:
                writer.complete_run(group, {"completed_pipelines": 0})
            completed.append(_inventory(workspace))
        return native_workspace(path, operation, **kwargs)

    monkeypatch.setattr("nirs4all_core.native_workspace", complete_before_import)
    with pytest.raises(RuntimeError, match="was closed before this result was published"):
        _train(workspace, "Late Ridge", group)

    assert len(completed) == 1
    assert _inventory(workspace) == completed[0]
    with WorkspaceStore.open_readonly(workspace) as reader:
        assert reader.get_run(group)["status"] == "completed"
        assert reader.list_pipelines(run_id=group).is_empty()

"""Read real history receipts without conflating runs, cohorts or model roles."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from nirs4all_io import Dataset
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.workspace.store import WorkspaceStore


@pytest.fixture(scope="module")
def published_history(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("native-history") / "project"
    native_workspace(workspace, "create", project_id="core-history")
    rng = np.random.default_rng(42)
    cohorts = {}
    for key, n, width in (("primary", 30, 4), ("other", 39, 7)):
        x = rng.normal(size=(n, width)).astype(np.float32)
        y = x[:, 0] + x[:, 1] ** 2
        train = n - 6
        data = SpectroDataset("corn")
        data.set_task_type("regression")
        data.add_samples(x[:train], indexes={"partition": "train"})
        data.add_samples(x[train:], indexes={"partition": "test"})
        data.add_targets(y)
        cohorts[key] = (data, x, y, train)

    runs = {}
    for name, label, key, retain, alpha in (
        ("First refit", "Project A", "primary", True, 0.1),
        ("Other cohort", "Other's lab", "other", False, 1.0),
        ("Latest CV", "Project A", "primary", False, 10.0),
    ):
        data, _, _, _ = cohorts[key]
        with nirs4all.run(
            [KFold(3), Ridge(alpha=alpha)], data, name=name, project=label, workspace_path=workspace,
            engine="dag-ml", refit=retain, save_artifacts=retain, retain_inputs=key == "primary",
            save_charts=False, verbose=0,
        ) as trained:
            (metadata,) = trained.per_dataset.values()
            runs[name] = metadata["run_id"]

    with WorkspaceStore(workspace) as writer:
        failed = [writer.begin_run(f"External failure {number}", {}, []) for number in (1, 2)]
        for run_id in failed:
            writer.fail_run(run_id, "worker refused the requested input")
        pending = writer.begin_run("Awaiting work", {}, [])
    return workspace, runs, cohorts, failed, pending


def _snapshot(path: Path):
    return {entry.relative_to(path): (entry.stat().st_mtime_ns, hashlib.sha256(entry.read_bytes()).hexdigest())
            for entry in path.rglob("*") if entry.is_file()}


@pytest.fixture
def cold_history(published_history):
    workspace, *_ = published_history
    before = _snapshot(workspace)
    with (
        patch("joblib.load", side_effect=AssertionError("history hydrated a fitted model")),
        open_workspace(workspace) as project,
        WorkspaceStore.open_readonly(workspace) as store,
    ):
        store.check_identity(project.workspace_id, project.revision)
        yield project, store
    assert _snapshot(workspace) == before
    assert not (workspace / "store.sqlite").exists()


def test_native_history_filters_project_and_status_before_paging(published_history, cold_history):
    _, runs, _, failed, pending = published_history
    _, store = cold_history
    label = "Project A"
    assert store.list_runs(project_id=label, limit=1, offset=0)["run_id"].to_list() == [runs["Latest CV"]]
    page = store.list_runs(project_id=label, limit=1, offset=1).to_dicts()
    (first,) = page
    assert first["run_id"] == runs["First refit"]
    assert first["name"] == "First refit"
    assert first["completed_at"] >= first["created_at"]
    assert store.list_runs(status="completed", project_id=label, limit=1, offset=2).is_empty()
    assert store.list_runs(project_id=label, limit=None).height == 2
    assert store.list_runs(project_id="Other's lab")["run_id"].to_list() == [runs["Other cohort"]]
    assert store.list_runs(project_id="Other").is_empty()

    assert store.list_runs(status="failed", limit=1, offset=1)["run_id"].to_list() == [failed[0]]
    assert store.list_runs(status="failed", limit=1, offset=2).is_empty()
    assert store.list_runs(status="failed", limit=None).height == len(failed)
    assert store.get_run(pending)["completed_at"] is None
    assert store.list_runs(limit=None).height == len(runs) + len(failed) + 1


def test_native_history_distinguishes_physical_folds_ensembles_and_refit(published_history, cold_history):
    _, runs, cohorts, _, pending = published_history
    project, store = cold_history
    _, x, _, train = cohorts["primary"]
    expected = {(partition, str(fold)): len(ids)
                for fold, (train_ids, val_ids) in enumerate(KFold(3).split(x[:train]))
                for partition, ids in (("train", train_ids), ("val", val_ids), ("test", x[train:]))}
    entries = {row["run_id"]: row for row in project.runs()}
    for name, retained in (("First refit", True), ("Latest CV", False)):
        run_id = runs[name]
        rows = list(store.iter_prediction_records(run_id=run_id, load_arrays=False))
        by_role = {(row["partition"], row["fold_id"]): row for row in rows}
        assert len(rows) == len(by_role) == len({row["prediction_id"] for row in rows})
        assert {role: row["n_samples"] for role, row in by_role.items() if role[1].isdigit()} == expected
        assert {role for role in by_role if role[1] in {"avg", "w_avg"}} == {
            (partition, fold) for partition in ("train", "val", "test") for fold in ("avg", "w_avg")
        }
        finals = [row for row in rows if row["fold_id"] == "final"]
        assert {row["partition"] for row in finals} == ({"train", "test"} if retained else set())
        assert len({row["chain_id"] for row in finals}) == int(retained)
        assert store.get_run(run_id)["summary"]["num_predictions"] == len(rows)

        (chain_id,) = {row["chain_id"] for row in rows}
        chain = store.get_chain(chain_id)
        assert chain["model_name"] == "Ridge"
        assert chain["cv_fold_count"] == 3
        assert entries[run_id]["model_retained"] is retained
        artifacts = chain["fold_artifacts"]
        assert artifacts == ({"final": entries[run_id]["members"]["host_state"]["sha256"]} if retained else {})
    assert not list(store.iter_prediction_records(run_id=pending))
    assert store.list_pipelines(run_id=pending).is_empty()


def test_native_history_names_model_classes_without_retained_state(published_history, cold_history):
    _, runs, _, _, _ = published_history
    _, store = cold_history
    expected = f"{Ridge.__module__}.{Ridge.__qualname__}"
    for name in ("First refit", "Latest CV"):
        run_id = runs[name]
        (row,) = store.query_chain_summaries(run_id=run_id).to_dicts()
        assert row["model_class"] == expected, f"Missing declared model type for {name}"
    by_class = store.query_chain_summaries(
        run_id=[runs["First refit"], runs["Latest CV"]], model_class=expected,
    )
    assert set(by_class["run_id"]) == {runs["First refit"], runs["Latest CV"]}


def test_native_history_dataset_metadata_is_linked_to_the_cohort(published_history, cold_history, tmp_path):
    workspace, runs, cohorts, _, _ = published_history
    project, store = cold_history
    data, x, y, train = cohorts["primary"]
    run_id = runs["First refit"]
    detail = store.get_run(run_id)
    other = store.get_run(runs["Other cohort"])
    (dataset,) = detail["datasets"]
    (other_dataset,) = other["datasets"]
    assert dataset["name"] == other_dataset["name"] == "corn"
    assert dataset["hash"] == data.content_hash()
    assert other_dataset["hash"] == cohorts["other"][0].content_hash() != dataset["hash"]

    companion = project.record("nirs4all.python.run.v1", run_id)
    (link,) = [ref for ref in companion["references"] if ref["kind"] == "dataset"]
    destination = tmp_path / "retained-inputs.json"
    native_workspace(
        workspace, "export_dataset", dataset_id=link["dataset_id"], destination=str(destination), read_only=True,
        expected_workspace_id=project.workspace_id, expected_revision=project.revision,
    )
    raw = destination.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == link["sha256"]
    source = Dataset.from_dict(json.loads(raw)).multimodal.sources["X"]
    np.testing.assert_array_equal(source.values, x)
    expected_by_id = dict(zip(source.sample_ids, y, strict=True))
    records = list(store.iter_prediction_records(run_id=run_id))
    cv_train, = [row for row in records if (row["partition"], row["fold_id"]) == ("train", "0")]
    final_test, = [row for row in records if (row["partition"], row["fold_id"]) == ("test", "final")]
    assert cv_train["n_samples"] == len(next(KFold(3).split(x[:train]))[0]) < len(source.sample_ids)
    assert final_test["n_samples"] == len(x) - train < len(source.sample_ids)
    assert final_test["sample_ids"] == list(source.sample_ids[train:])
    np.testing.assert_array_equal(np.ravel(final_test["y_true"]), [expected_by_id[key] for key in final_test["sample_ids"]])
    assert final_test["metric"] == "rmse" and final_test["task_type"] == "regression"
    with pytest.warns(UserWarning, match="several datasets"):
        ranked = store.query_top_chains(dataset_name="corn", metric="rmse", n=100)
    scores = ranked["cv_val_score"].drop_nulls().to_list()
    assert ranked.height == store.count_chain_summaries(dataset_name="corn", metric="rmse") and scores == sorted(scores)

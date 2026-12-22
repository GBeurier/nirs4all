"""Read-only workspace history and result summaries over real Core experiments."""

from datetime import datetime
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.workspace.store import WorkspaceStore


def _snapshot(path):
    return {
        item.relative_to(path): (sha256(item.read_bytes()).hexdigest(), item.stat().st_mtime_ns)
        for item in path.rglob("*")
        if item.is_file()
    }


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    path = tmp_path_factory.mktemp("history") / "project"
    native_workspace(path, "create", project_id="read-contract")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(38, 6)).astype(np.float32)
    y = (2 * x[:, 0] + x[:, 1] + x[:, 2] * 0.6 + 0.2 * x[:, 3] ** 2).astype(np.float32)
    train, test = slice(32), slice(32, None)
    data = SpectroDataset("corn")
    data.set_task_type("regression")
    data.add_samples(x[train], indexes={"partition": "train"})
    data.add_samples(x[test], indexes={"partition": "test"})
    data.add_targets(y)
    split = KFold(3, shuffle=True, random_state=42)
    records = {}
    for name, components, cv in (("few", 1, True), ("more", 3, True), ("tie", 3, True), ("refit only", 3, False)):
        pipeline = [MinMaxScaler(), {"model": PLSRegression(n_components=components)}]
        if cv:
            pipeline.insert(1, split)
        with nirs4all.run(
            pipeline, data, name=name, workspace_path=path, random_state=42,
            save_artifacts=True, save_charts=False, verbose=0,
        ) as result:
            (dataset_result,) = result.per_dataset.values()
            run_id = dataset_result["run_id"]
            rows = result.predictions.to_dicts(load_arrays=False)
            (chain_id,) = {row["chain_id"] for row in rows}
            records[name] = (run_id, chain_id, components, cv, len(rows))

    # Public lifecycle creates an actual active group with no published child.
    with WorkspaceStore(path) as writer:
        pending = writer.begin_run("awaiting children", config={}, datasets=[])

    expected = {}
    for components in (1, 3):
        model = make_pipeline(MinMaxScaler(), PLSRegression(n_components=components))
        residuals = []
        for fit, val in split.split(x[train]):
            values = model.fit(x[fit], y[fit]).predict(x[val])
            residuals.append(y[val].astype(float) - values)
        final = model.fit(x[train], y[train]).predict(x[test])
        expected[components] = (
            float(np.sqrt(np.mean(np.concatenate(residuals) ** 2))),
            float(np.mean([np.sqrt(np.mean(err ** 2)) for err in residuals])),
            float(np.sqrt(np.mean((y[test].astype(float) - final) ** 2))),
        )
    assert abs(expected[1][0] - expected[3][0]) > 0.01
    return path, records, pending, expected


@pytest.fixture
def readonly(published):
    path, records, pending, expected = published
    before = _snapshot(path)
    with patch("joblib.load", side_effect=AssertionError("summary hydrated fitted state")):
        with open_workspace(path) as project, WorkspaceStore.open_readonly(path) as store:
            store.check_identity(project.workspace_id, project.revision)
            yield project, store, records, pending, expected
    assert _snapshot(path) == before


def test_native_run_summary_lists_and_pages_actual_statuses(readonly):
    project, store, records, pending, _ = readonly
    ids = [record[0] for record in records.values()]
    assert [entry["run_id"] for entry in store.list_runs().to_dicts()] == [pending, *reversed(ids)]
    assert store.list_runs(status="completed", limit=1, offset=1)["run_id"].to_list() == [ids[-2]]
    assert store.list_runs(status="completed", limit=1, offset=len(ids)).is_empty()
    assert store.list_runs(status="running")["run_id"].to_list() == [pending]
    assert store.list_runs(status="failed").is_empty()
    assert store.list_runs(dataset="missing").is_empty()
    with pytest.raises(ValueError, match="non-negative"):
        store.list_runs(offset=-1)
    assert store.get_run("missing") is None
    active = store.get_run(pending)
    assert active["status"] == "running" and active["completed_at"] is None and active["summary"] is None
    assert store.list_pipelines(run_id=pending).is_empty()
    assert {row["run_id"] for row in project.runs()} == set(ids)

    for name, (run_id, _, _, _, rows) in records.items():
        detail = store.get_run(run_id)
        assert detail["name"] == name
        assert detail["status"] == "completed" and detail["error"] is None
        assert isinstance(detail["created_at"], datetime)
        assert isinstance(detail["completed_at"], datetime)
        assert detail["created_at"] <= detail["completed_at"]
        assert detail["datasets"][0]["name"] == "corn"
        assert detail["summary"]["num_predictions"] == rows


def test_native_ranking_ties_filters_and_pages_without_test_selection(readonly):
    _, store, records, _, expected = readonly
    measured = [(components, chain_id) for _, chain_id, components, cv, _ in records.values() if cv]
    tie_ids = [records["more"][1], records["tie"][1]]
    assert len(set(tie_ids)) == 2
    assert {store.get_chain(chain_id)["selection_val_score"] for chain_id in tie_ids} == {
        store.get_chain(tie_ids[0])["selection_val_score"],
    }
    for ascending, sign in ((True, 1), (False, -1)):
        order = [chain_id for _, chain_id in sorted(measured, key=lambda row: (sign * expected[row[0]][0], row[1]))]
        order.append(records["refit only"][1])  # No validation score: last in both directions.
        ranked = store.query_top_chains(dataset_name="corn", metric="rmse", ascending=ascending)
        assert ranked["chain_id"].to_list() == order
        assert store.query_top_chains(
            dataset_name="corn", metric="rmse", ascending=ascending, n=2, offset=2,
        )["chain_id"].to_list() == order[2:]
    assert store.query_top_chains(dataset_name="corn", metric="rmse", n=1, offset=4).is_empty()
    assert store.query_top_chains(dataset_name="another-dataset", metric="rmse").is_empty()
    assert store.query_top_chains(dataset_name="corn", metric="r2").is_empty()
    by_test = store.query_top_chains(dataset_name="corn", metric="rmse", score_column="final_test_score")
    assert by_test["chain_id"].to_list() == [chain_id for _, chain_id in sorted(
        (expected[components][2], chain_id) for _, chain_id, components, _, _ in records.values())]
    # There is a genuine held-out score for this output, but no validation score to rank it.
    unranked = store.get_chain(records["refit only"][1])
    assert unranked["selection_val_score"] is None
    assert unranked["final_test_score"] == pytest.approx(expected[3][2], abs=2e-6)


def test_native_summary_links_complete_descriptive_source_to_real_pipelines(readonly):
    project, store, records, _, expected = readonly
    summaries = store.query_chain_summaries(dataset_name="corn", metric="rmse").to_dicts()
    assert store.count_chain_summaries(dataset_name="corn", metric="rmse") == len(summaries) == len(records)
    assert store.count_chain_summaries(dataset_name="corn", metric="r2") == 0
    by_id = {row["chain_id"]: row for row in summaries}
    assert set(by_id) == {values[1] for values in records.values()}
    for run_id, chain_id, components, cv, _ in records.values():
        row = by_id[chain_id]
        owner, = project.score_summaries(run_id)
        pipeline = store.get_pipeline(row["pipeline_id"])
        assert pipeline["run_id"] == row["run_id"] == run_id
        assert pipeline["dataset_name"] == row["dataset_name"] == "corn"
        assert pipeline["metric"] == row["metric"] == owner["metric"] == "rmse"
        assert pipeline["status"] == row["pipeline_status"] == "completed"
        assert row["model_class"] == f"{PLSRegression.__module__}.{PLSRegression.__qualname__}"
        assert pipeline["original_template"][-1] == {
            "model": {"class": row["model_class"], "params": {"n_components": components}},
        }
        assert not store.get_chain_predictions(chain_id).is_empty()
        assert row["cv_fold_count"] == (3 if cv else 0)
        assert row["selection_basis"] == ("oof" if cv else "none")
        assert row["selection_val_score"] == owner["selection_val_score"]
        if cv:
            assert row["selection_val_score"] == pytest.approx(expected[components][0], abs=2e-6)
            assert row["cv_val_score"] == pytest.approx(expected[components][1], abs=2e-6)
            assert pipeline["best_val"] == row["selection_val_score"]
        else:
            assert row["selection_val_score"] is None
            assert pipeline["best_val"] is None
        assert pipeline["best_test"] == row["final_test_score"] == pytest.approx(expected[components][2], abs=2e-6)

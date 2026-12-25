"""Lists and rankings of a workspace read the runs that they need, one at a time."""

import nirs4all_core
import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.workspace import store as module
from nirs4all.workspace.store import WorkspaceStore
from tests.integration.api.test_multimodal_experimental_units import _cohort, _pipeline

pytestmark = pytest.mark.sklearn


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp("runs")
    x = np.random.default_rng(0).normal(size=(30, 4))
    for name in ("one", "two", "three", "four"):
        with nirs4all.run([KFold(2), {"_range_": [1, 3, 1], "param": "alpha", "model": Ridge()}], (x, x[:, 0] + 3, {"train": 24}),
                          name=name, workspace_path=path, save_charts=False, verbose=0):
            pass
    nirs4all.save_workspace_predict_result(path, nirs4all.PredictResult(y_pred=np.array([1.0, 2.0])))
    return path


@pytest.fixture
def reads(monkeypatch):
    """Record the operation and the run of each result that Core reads."""
    calls = []
    original = nirs4all_core.native_workspace

    def record(path, operation, **fields):
        if operation.startswith("query"):
            calls.append((operation, fields["run_id"]))
        return original(path, operation, **fields)

    monkeypatch.setattr(nirs4all_core, "native_workspace", record)
    return calls


def test_ranking_reads_the_score_summaries_only(folder, reads):
    with WorkspaceStore(folder) as store:
        first = store.query_top_chains(n=3)
        store.list_pipelines()
        assert store.query_top_chains(n=3).equals(first)
        runs = store.list_runs()["run_id"].to_list()
    assert sorted(reads) == sorted(("query_score_summaries", run) for run in runs)


def test_limited_list_reads_the_newest_run_only(folder, reads):
    with WorkspaceStore(folder) as store:
        page = store.query_predictions(limit=5)
        newest = store.list_runs(limit=1)["run_id"].to_list()
    assert reads == [("query", newest)]
    with WorkspaceStore(folder) as store:
        assert store.query_predictions()[:5].equals(page)


@pytest.mark.parametrize("times", ["as written", "same time", "overlap"])
def test_each_page_is_a_part_of_the_whole_list(folder, times):
    with WorkspaceStore(folder) as store:
        for at, (_, run) in enumerate(store._runs().values()):
            for chain in run["chains"]:
                for number, row in enumerate(chain["predictions"]):
                    if times == "same time":
                        row["created_at"] = "2026-12-25T10:00:00+00:00"
                    elif times == "overlap":  # Runs that start in one order and end in the other.
                        row["created_at"] = f"2026-12-25T1{at if number % 2 else 9 - at}:00:00+00:00"
        for filters in ({}, {"partition": "test"}, {"fold_id": "avg"}, {"fold_id": 1}):
            whole = store.query_predictions(**filters)
            assert whole.height
            for limit in (0, 1, 7, whole.height // 2, whole.height, whole.height + 1):
                for offset in (0, 1, 9):
                    page = store.query_predictions(limit=limit, offset=offset, **filters)
                    expected = whole[offset:offset + limit]
                    assert page.is_empty() if expected.is_empty() else page.equals(expected.select(page.columns))


def test_only_the_last_rows_stay_in_memory(folder, reads, monkeypatch):
    with WorkspaceStore(folder) as store:
        rows = store.query_predictions()
        assert len(reads) == 4
        assert store.query_predictions().equals(rows)
        assert len(reads) == 4
    monkeypatch.setattr(module, "_KEPT_ROWS", 1)
    with WorkspaceStore(folder) as store:
        assert store.query_predictions().equals(rows)
        assert len(store._listed) == 1


def test_pipeline_after_a_ranking_has_the_test_score_of_its_units(tmp_path):
    with nirs4all.run(_pipeline(), _cohort(), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        final, = result.predictions.filter_predictions(partition="test", fold_id="final")
    expected = final["result_metadata"]["dagml_projection"]["unit_test"]["metrics"]["rmse"]
    assert expected != final["test_score"]
    with WorkspaceStore(tmp_path) as store:
        store.query_top_chains()
        (row,) = store.list_pipelines().to_dicts()
    assert row["best_test"] == expected


def test_one_run_of_a_group_is_listed_alone(tmp_path):
    with WorkspaceStore(tmp_path) as store:
        group = store.begin_run("group", {}, [])
    x = np.random.default_rng(0).normal(size=(20, 3))
    for alpha in (1.0, 2.0):
        with nirs4all.run([KFold(2), Ridge(alpha)], (x, x[:, 0]), workspace_path=tmp_path, store_run_id=group, save_charts=False, verbose=0):
            pass
    with WorkspaceStore(tmp_path) as store:
        both = store.query_predictions(run_id=group)
        for member in both["native_run_id"].unique():
            page = store.query_predictions(run_id=member, limit=3)
            assert page.equals(both.filter(both["native_run_id"] == member)[:3])

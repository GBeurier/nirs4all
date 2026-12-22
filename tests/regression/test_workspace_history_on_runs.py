"""History pages, ranked chains and run details of a workspace, on runs made by ``nirs4all.run``.

``test_workspace_history_contract.py``, ``test_workspace_store_read_contract.py`` and
``test_workspace_summary_full_train_contract.py`` make the same checks on rows of the retired writer.
"""

import json

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.pipeline.storage import WorkspaceStore, studio_run_detail_http_inputs_v1

# A dataset holds spectra in single precision, so scikit-learn fits the same numbers.
X = np.random.default_rng(4).normal(size=(30, 4)).astype(np.float32)
Y = X[:, 0].astype(float) + X[:, 1].astype(float) ** 2
TRAIN = 21


def _run(path, steps, dataset="wheat", scale=1.0, *, test=True, **options):
    data = SpectroDataset(dataset)
    data.add_samples(X[:TRAIN], {"partition": "train"})
    if test:
        data.add_samples(X[TRAIN:], {"partition": "test"})
    data.add_targets(Y * scale if test else Y[:TRAIN] * scale)
    return nirs4all.run(steps, data, workspace_path=path, save_charts=False, verbose=0, **options)


def _cv(model, scale=1.0):
    """Mean of the validation RMSE of the folds with scikit-learn only."""
    return np.mean([
        root_mean_squared_error(Y[val] * scale, model.fit(X[fit], Y[fit] * scale).predict(X[val])) for fit, val in KFold(3).split(X[:TRAIN])
    ])


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    path = tmp_path_factory.mktemp("history") / "workspace"
    _run(path, [KFold(3), Ridge(1.0)], name="weak", project="harvest")
    _run(path, [KFold(3), Ridge(50.0)], name="strong", project="harvest")
    _run(path, [KFold(3), LinearRegression()], "corn", 10.0, name="corn")
    _run(path, [Ridge(2.0)], name="no folds")
    with WorkspaceStore(path) as store:
        store.fail_run(store.begin_run("bad", {}, [{"name": "wheat"}]), "boom")
    return path


@pytest.fixture
def store(history):
    with WorkspaceStore.open_readonly(history) as store:
        yield store


def _names(frame):
    return frame["name"].to_list() if frame.height else []


def test_filters_apply_before_the_page(store):
    project = store.get_project_by_name("harvest")["project_id"]
    assert _names(store.list_runs()) == ["bad", "no folds", "corn", "strong", "weak"]
    assert [_names(store.list_runs(project_id=project, limit=1, offset=i)) for i in range(3)] == [["strong"], ["weak"], []]
    assert _names(store.list_runs(status="completed", dataset="wheat", limit=2, offset=1)) == ["strong", "weak"]
    assert store.list_runs(limit=0).is_empty()
    (failed,) = store.list_runs(status="failed", limit=1).to_dicts()
    assert (failed["name"], failed["error"]) == ("bad", "boom")


def test_chains_are_ranked_without_a_score_last(store):
    weak, strong, corn = _cv(Ridge(1.0)), _cv(Ridge(50.0)), _cv(LinearRegression(), 10.0)

    def scores(**options):
        frame = store.query_top_chains(**options)
        return frame["cv_val_score"].to_list() if frame.height else []

    for ascending in (True, False):
        ranked = scores(n=10, ascending=ascending)
        np.testing.assert_allclose(ranked[:3], sorted([weak, strong, corn], reverse=not ascending), rtol=1e-6)
        assert ranked[3:] == [None]
    wheat = scores(n=10, dataset_name="wheat")
    np.testing.assert_allclose(wheat[:2], sorted([weak, strong]), rtol=1e-6)
    assert [scores(n=1, offset=i, dataset_name="wheat") for i in range(4)] == [[wheat[0]], [wheat[1]], [None], []]
    assert scores(n=0) == []


def test_counts_cover_the_whole_selection(store):
    assert store.count_chain_summaries() == 4
    assert store.count_chain_summaries(dataset_name="wheat", metric="rmse", task_type="regression") == 3
    assert store.count_chain_summaries(metric="r2") == store.count_chain_summaries(dataset_name="nope") == 0


def test_a_run_without_folds_has_final_scores_only(store):
    (chain,) = (row for row in store.query_chain_summaries().to_dicts() if row["cv_fold_count"] == 0)
    model = Ridge(2.0).fit(X[:TRAIN], Y[:TRAIN])
    assert chain["cv_val_score"] is None and chain["cv_scores"] is None
    assert chain["final_test_score"] == pytest.approx(root_mean_squared_error(Y[TRAIN:], model.predict(X[TRAIN:])), rel=1e-5)
    assert chain["final_train_score"] == pytest.approx(root_mean_squared_error(Y[:TRAIN], model.predict(X[:TRAIN])), rel=1e-5)


def test_a_run_on_training_data_only_has_a_training_score_only(tmp_path):
    path = tmp_path / "workspace"
    _run(path, [Ridge(2.0)], test=False)
    with WorkspaceStore.open_readonly(path) as store:
        (chain,) = store.query_chain_summaries().to_dicts()
    predicted = Ridge(2.0).fit(X[:TRAIN], Y[:TRAIN]).predict(X[:TRAIN])
    assert chain["final_train_score"] == pytest.approx(root_mean_squared_error(Y[:TRAIN], predicted), rel=1e-5)
    assert (chain["cv_val_score"], chain["cv_fold_count"], chain["final_test_score"]) == (None, 0, None)
    assert set(json.loads(chain["final_scores"])) == {"train"}


def test_a_score_that_appears_after_many_runs_without_it_is_read(tmp_path):
    """The table looked at its first 100 rows to choose the type of a column."""
    path = tmp_path / "workspace"
    _run(path, [KFold(3), {"model": {"_or_": [Ridge(alpha) for alpha in np.linspace(1, 9, 110)]}}], refit=False)
    _run(path, [KFold(3), Ridge(0.5)])
    expected = root_mean_squared_error(Y[TRAIN:], Ridge(0.5).fit(X[:TRAIN], Y[:TRAIN]).predict(X[TRAIN:]))
    with WorkspaceStore.open_readonly(path) as store:
        for frame in (store.query_chain_summaries(), store.query_top_chains(n=200, ascending=False)):
            scores = frame["final_test_score"]
            assert (len(scores), scores.null_count()) == (111, 110)
            assert scores.drop_nulls().item() == pytest.approx(expected, rel=1e-5)


def test_the_detail_of_a_run_is_json_and_reads_only(history, store):
    before = {item: item.read_bytes() for item in history.rglob("*") if item.is_file()}
    run_id = dict(store.list_runs().select("name", "run_id").iter_rows())["weak"]
    detail = store.get_studio_run_detail_v1(history, run_id)
    assert json.loads(json.dumps(detail, allow_nan=False)) == detail
    assert (detail["run_id"], detail["name"], detail["status"]) == (run_id, "weak", "completed")
    (pipeline,) = detail["pipelines"]
    assert (pipeline["dataset_name"], pipeline["metric"]) == ("wheat", "rmse")

    inputs = studio_run_detail_http_inputs_v1(history, run_id)
    json.dumps(inputs, allow_nan=False)
    (splitter,) = inputs["pipeline_splitters"]
    assert splitter["pipeline_id"] == pipeline["pipeline_id"]
    assert (splitter["splitter"]["splitter_class"], splitter["splitter"]["n_splits"]) == ("KFold", 3)
    assert inputs["results_count"] == len(inputs["results"]) == 1

    assert store.get_studio_run_detail_v1(history, "missing") is None
    assert studio_run_detail_http_inputs_v1(history, "missing") is None
    with pytest.raises(ValueError, match="canonical non-empty string"):
        store.get_studio_run_detail_v1(history, " x")
    with pytest.raises(FileNotFoundError):
        store.get_studio_run_detail_v1(history / "absent", run_id)
    assert {item: item.read_bytes() for item in history.rglob("*") if item.is_file()} == before

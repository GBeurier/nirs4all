"""Named branches without a merge are one run of the workspace. The expected numbers were measured on nirs4all 1.10.0."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from n4m.roles import GaussianNoise
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore

FOLDS = {"class": "sklearn.model_selection._split.KFold", "params": {"n_splits": 3}}
RIDGE = {"class": "sklearn.linear_model._ridge.Ridge", "params": {"alpha": 5.0}}
RECIPE = {"a": ["sklearn.preprocessing._data.MinMaxScaler", "sklearn.linear_model._ridge.Ridge"],
          "b": ["sklearn.preprocessing._data.StandardScaler", RIDGE]}
# Validation score (mean of the folds) and test score of the final model.
CROSS_VALIDATED = {"a": (1.038747561, 0.707103033), "b": (0.659933990, 0.460554899), "c": (0.533487388, 0.424875901)}


def _branches(*names):
    bodies = {"a": [MinMaxScaler(), Ridge(1.0)], "b": [StandardScaler(), Ridge(5.0)], "c": [PLSRegression(2)]}
    return {"branch": {name: bodies[name] for name in names}}


def _data(name="d"):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 8)).astype(np.float32)
    y = x @ rng.normal(size=8) + rng.normal(size=40) * 0.3
    return {"train_x": x[:30], "train_y": y[:30], "test_x": x[30:], "test_y": y[30:], "name": name}


def _run(pipeline, workspace, data=None, **options):
    return nirs4all.run(pipeline, data or _data(), workspace_path=workspace, name="h", save_charts=False, verbose=0, **options)


def _counts(store):
    return store.list_runs().height, store.query_chain_summaries().height, store.query_predictions().height


@pytest.mark.parametrize("names", ["ab", "abc"])
@pytest.mark.parametrize("folds", [True, False])
def test_branches_are_one_run_with_one_chain_for_each_branch(tmp_path: Path, names, folds):
    rows = 17 if folds else 3
    with _run([*([KFold(3)] if folds else []), _branches(*names)], tmp_path / "ws") as result:
        assert {info["run_id"] for info in result.per_dataset.values()} == {result.per_dataset["d"]["run_id"]}
        run_id = result.per_dataset["d"]["run_id"]
        assert result.artifacts_path == tmp_path / "ws"
        best = min(names, key=lambda name: CROSS_VALIDATED[name][0])

    with WorkspaceStore(tmp_path / "ws") as store:
        (run,) = store.list_runs().to_dicts()
        assert (run["run_id"], run["name"], run["status"], run["error"]) == (run_id, "h", "completed", None)
        branches = {**RECIPE, "c": [{"class": "sklearn.cross_decomposition._pls.PLSRegression", "params": {"n_components": 2}}]}
        recipe = json.loads(run["config"])["pipeline"]
        assert recipe[:-1] == ([FOLDS] if folds else [])
        assert recipe[-1]["branch"].keys() == set(names)
        assert {name: recipe[-1]["branch"][name] for name in "ab"} == {name: branches[name] for name in "ab"}
        (dataset,) = json.loads(run["datasets"])
        assert dataset["name"] == "d"
        summary = json.loads(run["summary"])
        assert (summary["execution_engine"], summary["execution_lane"], summary["num_predictions"], summary["evaluation"]) == (
            "dag-ml", "host_callback", rows * len(names), {})
        assert summary["cv_best_score"] == (pytest.approx({"b": 0.669035661, "c": 0.548433113}[best], rel=1e-6) if folds else None)

        chains = store.query_chain_summaries(run_id=run_id).sort("final_test_score", descending=True)
        expected = [CROSS_VALIDATED[name] for name in names]
        assert chains["cv_val_score"].to_list() == [pytest.approx(validation, rel=1e-6) if folds else None for validation, _ in expected]
        assert chains["final_test_score"].to_list() == pytest.approx([test for _, test in expected], rel=1e-6)
        predictions = store.query_predictions(run_id=run_id)
        assert {name: predictions.filter(branch_name=name).height for name in names} == dict.fromkeys(names, rows)

    script = "import json, sys; from nirs4all.pipeline.storage.workspace_store import WorkspaceStore as S; s = S(sys.argv[1]); r = s.list_runs()['run_id'].to_list(); print(json.dumps([r, s.query_predictions(run_id=r[0]).height]))"
    read = subprocess.run([sys.executable, "-c", script, str(tmp_path / "ws")], capture_output=True, text=True, check=True)
    assert json.loads(read.stdout.splitlines()[-1]) == [[run_id], rows * len(names)]


def test_removing_the_run_removes_every_branch(tmp_path: Path):
    with _run([KFold(3), _branches("a", "b")], tmp_path):
        pass
    with _run([KFold(3), Ridge(1.0)], tmp_path) as other:
        kept = other.per_dataset["d"]["run_id"]
    with WorkspaceStore(tmp_path) as store:
        assert _counts(store) == (2, 3, 51)
        (branches,) = set(store.list_runs()["run_id"]) - {kept}
        assert store.delete_run(branches) >= 34
        assert store.list_runs()["run_id"].to_list() == [kept]
        assert _counts(store) == (1, 1, 17)
    with WorkspaceStore.open_readonly(tmp_path) as store:
        assert _counts(store) == (1, 1, 17)


def test_every_branch_still_predicts_and_exports(tmp_path: Path):
    data = _data()
    with _run([KFold(3), _branches("a", "b")], tmp_path / "ws") as result:
        assert result.best["branch_name"] == "b"
        final = {row["branch_name"]: row for row in result.predictions.filter_predictions(fold_id="final", partition="test")}
        best = result.export(tmp_path / "best.n4a")
        files = {name: result.export(tmp_path / f"{name}.n4a", source=row) for name, row in final.items()}
    expected = {
        "a": Ridge(1.0).fit(MinMaxScaler().fit_transform(data["train_x"]), data["train_y"]).predict(MinMaxScaler().fit(data["train_x"]).transform(data["test_x"])),
        "b": Ridge(5.0).fit(StandardScaler().fit_transform(data["train_x"]), data["train_y"]).predict(StandardScaler().fit(data["train_x"]).transform(data["test_x"])),
    }
    np.testing.assert_allclose(np.ravel(nirs4all.predict(best, data["test_x"]).y_pred), expected["b"], rtol=1e-4)
    for name, row in final.items():
        stored = nirs4all.predict(chain_id=row["chain_id"], data=data["test_x"], workspace_path=tmp_path / "ws", trust_host_state=True)
        np.testing.assert_allclose(np.ravel(stored.y_pred), expected[name], rtol=1e-4)
        np.testing.assert_allclose(np.ravel(nirs4all.predict(files[name], data["test_x"]).y_pred), expected[name], rtol=1e-4)


def test_models_in_sequence_and_a_list_of_pipelines_stay_one_run_for_each_model(tmp_path: Path):
    for index, pipeline in enumerate(([KFold(3), StandardScaler(), Ridge(1.0), PLSRegression(2)], [[KFold(3), Ridge(1.0)], [KFold(3), PLSRegression(2)]])):
        with _run(pipeline, tmp_path / str(index)):
            pass
        with WorkspaceStore(tmp_path / str(index)) as store:
            assert sorted(store.list_runs()["name"]) == ["h_p0", "h_p1"]
            assert _counts(store) == (2, 2, 34)


@pytest.mark.filterwarnings("ignore")
def test_models_around_an_augmentation_are_one_run(tmp_path: Path):
    augmentation = {"sample_augmentation": {"transformers": [GaussianNoise(sigma=0.01)], "count": 1, "random_state": 1}}
    with _run([LinearRegression(), StandardScaler(), augmentation, Ridge(1.0)], tmp_path):
        pass
    with WorkspaceStore(tmp_path) as store:
        assert _counts(store) == (1, 2, 6)
        summary = json.loads(store.list_runs()["summary"][0])
        assert summary["execution_lane"] == "mixed" and summary["cv_best_score"] is None


def test_each_dataset_has_its_own_run(tmp_path: Path):
    with _run([KFold(3), _branches("a", "b")], tmp_path, [_data("d"), _data("e")], project="study"):
        pass
    with WorkspaceStore(tmp_path) as store:
        assert _counts(store) == (2, 4, 68)
        assert [store.list_runs(dataset=name).height for name in "de"] == [1, 1]
        assert store.list_runs()["project_id"].to_list() == ["study"] * 2


class _FailsToFit(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        raise ValueError("no fit")

    def predict(self, X):
        return X[:, 0]


class _FailsToSave(LinearRegression):
    def fit(self, X, y):
        self.callback_ = lambda: None  # pickle refuses it
        return super().fit(X, y)


def test_no_result_is_stored_when_a_later_branch_fails(tmp_path: Path):
    with pytest.raises(Exception, match="no fit"):
        _run([KFold(3), {"branch": {"a": [Ridge()], "b": [_FailsToFit()]}}], tmp_path / "ws")
    with WorkspaceStore(tmp_path / "ws") as store:
        assert _counts(store) == (1, 0, 0)
        assert store.list_runs()["status"].to_list() == ["failed"]


def test_nothing_is_stored_when_a_later_model_cannot_be_written(tmp_path: Path):
    with pytest.raises(Exception, match="did not store") as failure:
        _run([KFold(3), {"branch": {"a": [Ridge()], "b": [_FailsToSave()]}}], tmp_path / "ws")
    with WorkspaceStore(tmp_path / "ws") as store:
        assert _counts(store) == (0, 0, 0)
        assert store.list_pipelines().is_empty()
    assert failure.value.result.num_predictions == 34
    assert failure.value.result.export(tmp_path / "kept.n4a", source=failure.value.result.runs[0].best).is_file()


def test_the_run_of_a_caller_takes_the_branches_and_stays_open(tmp_path: Path):
    with WorkspaceStore(tmp_path) as store:
        run_id = store.begin_run("mine", {}, [{"name": "d"}])
    with _run([KFold(3), _branches("a", "b")], tmp_path, store_run_id=run_id) as result:
        assert result.per_dataset["d"]["run_id"] == run_id
    with WorkspaceStore(tmp_path) as store:
        assert store.list_runs().select("run_id", "status").rows() == [(run_id, "running")]
        assert _counts(store) == (1, 2, 34)


def test_a_session_remembers_one_run(tmp_path: Path):
    with nirs4all.session(workspace_path=tmp_path) as session:
        result = nirs4all.run([KFold(3), _branches("a", "b")], _data(), session=session, save_charts=False, verbose=0)
        assert [row["num_predictions"] for row in session.history] == [34]
        assert session.is_trained and result.best["branch_name"] == "b"
    with WorkspaceStore(tmp_path) as store:
        assert _counts(store) == (1, 2, 34)

"""The searches of ``finetune_params``: on the result, and read again from the workspace."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.workspace.store import WorkspaceStore

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(3)
X = RNG.normal(size=(48, 12)).cumsum(1)
Y = X[:, 5] * 0.4 + RNG.normal(size=48) * 0.2
PLS = {"model": PLSRegression(), "finetune_params": {"n_trials": 4, "sampler": "grid", "seed": 3, "approach": "grouped", "model_params": {"n_components": [1, 2, 3, 4]}}}


def _ridge(space, **options):
    return {"model": Ridge(), "finetune_params": {"n_trials": 5, "sampler": "random", "seed": 3, "model_params": space, **options}}


def _run(path, pipeline, data=(X, Y)):
    return nirs4all.run(pipeline, data, workspace_path=path, save_charts=False, verbose=0)


def _stored(path):
    """Read the searches with a new store, oldest first."""
    with WorkspaceStore(path) as store:
        rows = store.list_tuning_results(limit=1000).to_dicts()[::-1]
        return rows, [store.load_tuning_result(row["tuning_id"]) for row in rows], store.list_runs()["run_id"].to_list()


def test_each_fold_and_the_final_model_have_a_search_with_right_scores(tmp_path) -> None:
    result = _run(tmp_path, [KFold(3), PLS])
    searches = result.tuning_results
    assert [(s.trials[0].diagnostics["phase"], s.trials[0].diagnostics["fold_id"]) for s in searches] == [("FIT_CV", "0"), ("FIT_CV", "1"), ("FIT_CV", "2"), ("REFIT", None)]

    final = result.tuning_result
    assert final is searches[-1] or final.to_dict() == searches[-1].to_dict()
    assert dict(final.tuning.space) == {"n_components": [1, 2, 3, 4]}
    assert [trial.number for trial in final.trials] == [0, 1, 2, 3]
    assert {trial.state for trial in final.trials} == {"COMPLETE"}
    # The search of the final model uses the folds of the run, here on all rows.
    data = X.astype(np.float32)
    for trial in final.trials:
        folds = [np.sqrt(np.mean((np.ravel(PLSRegression(**trial.params).fit(data[a], Y[a]).predict(data[b])) - Y[b]) ** 2)) for a, b in KFold(3).split(data)]
        pooled = np.sqrt(np.mean((np.ravel(cross_val_predict(PLSRegression(**trial.params), data, Y, cv=KFold(3))) - Y) ** 2))
        assert min(abs(trial.value - np.mean(folds)), abs(trial.value - pooled)) < 1e-5
    best = min(final.trials, key=lambda trial: trial.value)
    assert result.tuning_best_params == best.params == result.best["best_params"]
    assert result.tuning_best_value == best.value

    rows, stored, runs = _stored(tmp_path)
    assert [search.to_dict() for search in stored] == [search.to_dict() for search in searches]
    assert {row["run_id"] for row in rows} <= set(runs)
    with WorkspaceStore(tmp_path) as store:
        assert all(store.get_chain(row["chain_id"]) is not None for row in rows)
        store.delete_run(rows[0]["run_id"])
        assert store.list_tuning_results().is_empty()


def test_a_stopped_trial_keeps_its_parameters(tmp_path) -> None:
    result = _run(tmp_path, [KFold(3), _ridge({"alpha": ("float_log", 1e-4, 1e6)}, pruner="median", n_trials=30)])
    trials = result.tuning_result.trials
    assert [trial.number for trial in sorted(trials, key=lambda trial: trial.number)] == list(range(30))
    pruned = [trial for trial in trials if trial.state == "PRUNED"]
    assert pruned
    assert all(trial.value is None and trial.params["alpha"] > 0 for trial in pruned)
    assert _stored(tmp_path)[1][-1].to_dict() == result.tuning_result.to_dict()


@pytest.mark.parametrize("space", [{"ridge__alpha": ("float", 0.1, 5.0)}, {"ridge": {"alpha": ("float", 0.1, 5.0)}}], ids=["flat", "nested"])
def test_a_step_parameter_has_one_name(tmp_path, space) -> None:
    model = {**_ridge(space), "model": make_pipeline(StandardScaler(), Ridge())}
    result = _run(tmp_path, [KFold(3), model])
    assert list(result.tuning_best_params) == ["ridge.alpha"]
    assert list(result.tuning_result.tuning.space) == ["ridge.alpha"]


def test_a_stack_gives_the_searches_of_each_base_model(tmp_path) -> None:
    stack = [KFold(3), {"branch": [[PLS], [_ridge({"alpha": ("float_log", 1e-3, 1e2)})]]}, {"merge": "predictions"}, {"model": Ridge()}]
    result = _run(tmp_path, stack)
    final = [search for search in result.tuning_results if search.trials[0].diagnostics["phase"] == "REFIT"]
    assert sorted(list(search.best_params) for search in final) == [["alpha"], ["n_components"]]
    # Two searches chose the final models, so there is no single answer.
    assert result.tuning_result is None
    assert result.tuning_best_params == {}
    assert [search.to_dict() for search in _stored(tmp_path)[1]] == [search.to_dict() for search in result.tuning_results]


def test_several_pipelines_store_their_searches_under_their_own_run(tmp_path) -> None:
    result = _run(tmp_path, [[KFold(3), PLS], [KFold(3), _ridge({"alpha": ("float_log", 1e-3, 1e2)})]])
    rows, stored, _ = _stored(tmp_path)
    assert len(result.tuning_results) == len(stored) == 8
    assert {tuple(search.best_params) for search in stored} == {("alpha",), ("n_components",)}


def test_a_run_without_a_search_has_no_trials(tmp_path) -> None:
    result = _run(tmp_path, [KFold(3), {"model": Ridge()}])
    assert (result.tuning_results, result.tuning_result, result.tuning_best_params, result.tuning_best_value) == ((), None, {}, None)
    assert _stored(tmp_path)[0] == []


def test_the_storage_address_is_not_copied(tmp_path) -> None:
    address = f"sqlite:///{tmp_path}/secret.db"
    result = _run(tmp_path / "workspace", [KFold(3), _ridge({"alpha": ("float_log", 1e-3, 1e2)}, storage=address, study_name="a")])
    assert "secret.db" not in str([search.to_dict() for search in result.tuning_results])

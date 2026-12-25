"""Host optimizer proposals with true DAG evaluation and isolated outer folds."""

import json
import sys
import warnings
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tests._runner_guard import forbid_pipeline_runner

_HISTORICAL = json.loads((Path(__file__).parents[1] / "parity" / "fixtures" / "host_finetune_reference.json").read_text(encoding="utf-8"))


@pytest.fixture
def historical_cv_score(request: pytest.FixtureRequest) -> float:
    """Return the measured SDK 1.10.0 score for this exact recipe and transport."""
    return _HISTORICAL["cases"][request.node.name]


def _data():
    rng = np.random.default_rng(234)
    X = rng.normal(size=(40, 6)).astype(np.float32)
    return X, (X @ np.arange(1.0, 7.0) + rng.normal(scale=0.25, size=40)).astype(np.float32)


def _assert_matches_scikit_learn(result, X, y, *, eval_mode="mean", splitter=None):
    """Recompute every inner search and the outer CV score of a PLS run without nirs4all."""
    def squared_errors(train, validation, params):
        model = PLSRegression(**params).fit(X[train], y[train].astype(float))
        return (model.predict(X[validation]).ravel() - y[validation]) ** 2

    history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history  # noqa: SLF001
    folds = KFold(len(history) - 1)
    rows = np.arange(len(X))
    outer = []
    for search, scope in zip(history, [*(train for train, _ in folds.split(X)), rows], strict=True):
        assert [int(sample.rsplit(".s", 1)[1]) for sample in search["scope"]["training_sample_ids"]] == scope.tolist()
        inner = [(scope[train], scope[validation]) for train, validation in (splitter or folds).split(scope)]
        for trial in search["trials"]:
            expected = [np.sqrt(np.mean(squared_errors(train, validation, trial["params"]))) for train, validation in inner]
            if "objective_fold_scores" in trial:
                np.testing.assert_allclose(list(trial["objective_fold_scores"].values()), expected, rtol=1e-6)
            assert trial["score"] == pytest.approx(np.mean(expected) if eval_mode == "mean" else min(expected), rel=1e-6)
        best = min(trial["score"] for trial in search["trials"])
        assert search["selected_params"] in [trial["params"] for trial in search["trials"] if trial["score"] == best]
        if search["scope"]["phase"] == "FIT_CV":
            outer.append(squared_errors(scope, np.setdiff1d(rows, scope), search["selected_params"]))
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean(np.concatenate(outer))), rel=1e-6)


def _run(X, y, tmp_path, *, sampler="grid", model_params=None, n_trials=2, approach="single", eval_mode="mean", splitter=None):
    import nirs4all

    return nirs4all.run(
        [StandardScaler(), splitter if splitter is not None else ShuffleSplit(2, test_size=0.25, random_state=42),
         {"model": PLSRegression(), "finetune_params": {
             "approach": approach, **({} if eval_mode is None else {"eval_mode": eval_mode}), "sampler": sampler, "verbose": 0, "seed": 42,
             "n_trials": n_trials, "model_params": model_params or {"n_components": [1, 2]},
         }}],
        (X, y), workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0,
    )


@pytest.mark.parametrize("sampler,space", [("grid", {"n_components": [1, 2]}), ("tpe", {"n_components": ("int", 1, 3)})])
def test_host_search_real_scores_selection_and_export(tmp_path, monkeypatch, sampler, space):
    import nirs4all
    from nirs4all.optimization.optuna import OptunaManager

    monkeypatch.setattr(OptunaManager, "finetune", lambda *args, **kwargs: pytest.fail("legacy optimizer execution"))
    forbid_pipeline_runner(monkeypatch)
    X, y = _data()
    result = _run(X, y, tmp_path, sampler=sampler, model_params=space)
    artifact = result._dagml_refit_artifacts[0]
    fitted = artifact["estimator"]
    evidence = fitted._nirs4all_host_hpo
    assert evidence["profile"] == "host_optimizer_search_v1" and evidence["portable"] is False
    assert evidence["scope"]["phase"] == "REFIT"
    assert len(evidence["trials"]) == 2
    assert evidence["evaluation"] == {"role": "inner_parameter_selection", "outer_validation_used": False, "test_used": False,
                                      "approach": "single", "inner_fold_count": 1, "score_reduction": "native_holdout"}
    train, val = next(ShuffleSplit(1, test_size=0.2, random_state=42).split(X))
    for trial in evidence["trials"]:
        expected = make_pipeline(StandardScaler(), PLSRegression(**trial["params"])).fit(X[train], y[train].astype(float))
        score = np.sqrt(np.mean((expected.predict(X[val]).ravel() - y[val]) ** 2))
        assert trial["score"] == pytest.approx(score, rel=1e-7, abs=1e-7)
        assert trial["scores"]["reports"]
    winner = min(evidence["trials"], key=lambda trial: (trial["score"], trial["trial_index"]))
    assert evidence["selected_params"] == winner["params"]
    assert fitted.steps[-1][1].get_params()["n_components"] == winner["params"]["n_components"]
    expected = fitted.predict(X[:7]).ravel()
    monkeypatch.setattr(PLSRegression, "fit", lambda *args, **kwargs: pytest.fail("export/replay fitted"))
    archive = tmp_path / "tuned.n4a"
    result.export(archive)
    np.testing.assert_array_equal(nirs4all.predict(archive, X[:7]).y_pred, expected)
    from nirs4all.pipeline.dagml.general_archive import load_general_archive

    recorded = load_general_archive(archive)["manifest"]["host_hpo"]
    assert recorded["portable"] is False
    assert [search["scope"]["phase"] for search in recorded["searches"]] == ["FIT_CV", "FIT_CV", "REFIT"]
    result.close()


@pytest.mark.parametrize("approach", ["single", "grouped", "individual"])
def test_outer_validation_poison_cannot_change_tuning_or_prediction(tmp_path, monkeypatch, approach):
    from nirs4all.pipeline.dagml import host_finetune

    X, y = _data()
    _, val = next(ShuffleSplit(2, test_size=0.25, random_state=42).split(X))
    original = host_finetune.run_scoped_finetune
    recorded = []

    def capture(*args, **kwargs):
        answer = original(*args, **kwargs)
        if kwargs["scope"]["fold_id"] == "fold0":
            recorded.append(answer)
        return answer

    monkeypatch.setattr(host_finetune, "run_scoped_finetune", capture)
    first = _run(X, y, tmp_path / "first", approach=approach)
    poisoned = y.copy()
    poisoned[val] += 10000
    second = _run(X, poisoned, tmp_path / "second", approach=approach)
    assert len(recorded) == 2
    assert recorded[0][0] == recorded[1][0]
    assert [trial["score"] for trial in recorded[0][1]["trials"]] == [trial["score"] for trial in recorded[1][1]["trials"]]
    rows = [result.predictions.filter_predictions(partition="val", fold_id="0", load_arrays=True)[0] for result in (first, second)]
    np.testing.assert_array_equal(rows[0]["y_pred"], rows[1]["y_pred"])
    first.close()
    second.close()


def test_grid_exhaustion_stops_before_budget_without_duplicate_trials(tmp_path):
    X, y = _data()
    result = _run(X, y, tmp_path, n_trials=5)
    evidence = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo
    assert len(evidence["trials"]) == 2
    assert {trial["params"]["n_components"] for trial in evidence["trials"]} == {1, 2}
    result.close()


def test_a_grid_larger_than_the_budget_gives_both_numbers(tmp_path):
    X, y = _data()
    with pytest.warns(UserWarning, match="has 2 combinations and n_trials is 1: 1 are not tried") as caught:
        _run(X, y, tmp_path, n_trials=1).close()
    assert sum("combinations" in str(item.message) for item in caught) == 1


def test_each_trial_fits_once_when_all_fail(tmp_path, monkeypatch):
    X, y = _data()
    calls = []

    def fail_fit(self, *args, **kwargs):
        calls.append(self.n_components)
        raise RuntimeError(f"deliberate failure {len(calls)}")

    monkeypatch.setattr(PLSRegression, "fit", fail_fit)
    with pytest.raises(Exception, match="deliberate failure 1"):
        _run(X, y, tmp_path, n_trials=5)
    assert sorted(calls) == [1, 2]


@pytest.mark.parametrize("eval_mode", [None, "best", "mean", "robust_best"])
@pytest.mark.parametrize("splitter", [KFold(3, shuffle=True, random_state=19), ShuffleSplit(2, test_size=0.25, random_state=42)])
def test_grouped_uses_exact_native_fold_reduction_and_inner_policy(tmp_path, monkeypatch, eval_mode, splitter):
    import nirs4all

    X, y = _data()
    ranks_by_mean = eval_mode in (None, "mean")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = _run(X, y, tmp_path, approach="grouped", eval_mode=eval_mode, splitter=splitter)
    assert any("ranks each candidate by the best of its" in str(item.message) for item in seen) is not ranks_by_mean
    fitted = result._dagml_refit_artifacts[0]["estimator"]
    evidence = fitted._nirs4all_host_hpo
    expected_folds = list(splitter.split(X, y))
    assert evidence["evaluation"]["inner_fold_count"] == len(expected_folds)
    for observed, (train, val) in zip(evidence["inner_cv"]["folds"], expected_folds, strict=True):
        np.testing.assert_array_equal(observed[0], train)
        np.testing.assert_array_equal(observed[1], val)
    for trial in evidence["trials"]:
        independent = []
        for train, val in expected_folds:
            model = make_pipeline(StandardScaler(), PLSRegression(**trial["params"])).fit(X[train], y[train].astype(float))
            independent.append(float(np.sqrt(np.mean((model.predict(X[val]).ravel() - y[val]) ** 2))))
        np.testing.assert_allclose(list(trial["objective_fold_scores"].values()), independent, rtol=1e-7, atol=1e-7)
        expected_score = np.mean(independent) if ranks_by_mean else min(independent)
        assert trial["score"] == pytest.approx(expected_score, rel=1e-7, abs=1e-7)
        assert trial["scores"]["reports"], "native reports remain evidence, not replaced by aggregate objectives"
    for search in fitted._nirs4all_host_hpo_history:
        outer_train = set(search["scope"]["training_sample_ids"])
        for fold in search["inner_cv"]["source_fold_rows"]:
            assert set(fold["train"]).isdisjoint(fold["validation"])
            assert set(fold["train"]) | set(fold["validation"]) <= outer_train
    expected = fitted.predict(X[:5]).ravel()
    monkeypatch.setattr(PLSRegression, "fit", lambda *args, **kwargs: pytest.fail("export cannot refit grouped winner"))
    archive = tmp_path / "grouped.n4a"
    result.export(archive)
    np.testing.assert_array_equal(nirs4all.predict(archive, X[:5]).y_pred, expected)
    result.close()


def test_individual_keeps_separate_fold_studies_and_fresh_refit_search(tmp_path):
    X, y = _data()
    result = _run(X, y, tmp_path, approach="individual", splitter=KFold(3, shuffle=True, random_state=19))
    history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history
    assert len(history) == 4
    assert [search["scope"]["phase"] for search in history] == ["FIT_CV"] * 3 + ["REFIT"]
    assert all(search["evaluation"]["approach"] == "individual" for search in history)
    assert all(search["evaluation"]["inner_fold_count"] == 1 for search in history)
    assert len({tuple(search["scope"]["training_sample_ids"]) for search in history}) == 4
    assert all(len(search["trials"]) == 2 for search in history)
    result.close()


def test_grouped_classification_keeps_subjects_disjoint_and_maximizes_native_accuracy(tmp_path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold

    import nirs4all
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.dagml.identity import mint_identity

    rng = np.random.default_rng(921)
    groups = np.repeat(np.arange(20), 4)
    X = rng.normal(size=(80, 5)).astype(np.float32)
    y = (groups % 2).astype(float)
    X[:, 0] += y
    dataset = SpectroDataset("grouped-classification")
    dataset.set_task_type("binary_classification")
    dataset.add_samples(X, indexes={"partition": "train"})
    dataset.add_targets(y)
    dataset.add_metadata(groups.reshape(-1, 1), headers=["subject"])
    identity = mint_identity(dataset)
    result = nirs4all.run(
        [StandardScaler(), {"split": GroupKFold(3), "group_by": "subject"},
         {"model": LogisticRegression(max_iter=300), "finetune_params": {
             "approach": "grouped", "sampler": "grid", "n_trials": 2,
             "model_params": {"C": [0.1, 10.0]}, "metric": "balanced_accuracy", "eval_mode": "best",
         }}], dataset, save_artifacts=False, save_charts=False, verbose=0, workspace_path=tmp_path,
    )
    fitted = result._dagml_refit_artifacts[0]["estimator"]
    for search in fitted._nirs4all_host_hpo_history:
        for fold in search["inner_cv"]["source_fold_rows"]:
            train_groups = {groups[identity.to_int(sample)] for sample in fold["train"]}
            val_groups = {groups[identity.to_int(sample)] for sample in fold["validation"]}
            assert train_groups.isdisjoint(val_groups)
    final = fitted._nirs4all_host_hpo
    for trial in final["trials"]:
        fold_scores = []
        for train, val in GroupKFold(3).split(X, y, groups):
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, **trial["params"])).fit(X[train], y[train])
            fold_scores.append(balanced_accuracy_score(y[val], model.predict(X[val])))
        assert trial["score"] == pytest.approx(max(fold_scores))
    winner = max(final["trials"], key=lambda trial: (trial["score"], -trial["trial_index"]))
    assert final["selected_params"] == winner["params"]
    result.close()


def test_private_inner_splitter_context_cannot_be_injected_by_public_config():
    from nirs4all.pipeline.dagml.host_finetune import validate_host_finetune

    with pytest.raises(NotImplementedError, match="__dagml_inner_splitter"):
        validate_host_finetune({"approach": "grouped", "n_trials": 2, "model_params": {"alpha": [1]},
                                "__dagml_inner_splitter": {"operator_json": "untrusted"}})


@pytest.mark.parametrize("mechanism", ["in_process"])
@pytest.mark.parametrize("approach", ["single", "grouped", "individual"])
def test_n4m_finetune_params_use_native_scoped_search_and_export(tmp_path, monkeypatch, mechanism, approach):
    pytest.importorskip("n4m")
    import nirs4all
    from nirs4all.optimization.n4m_engine import N4MFinetuneManager

    X, y = _data()
    pipeline = [KFold(2), {"model": PLSRegression(), "finetune_params": {
        "engine": "n4m", "sampler": "random", "seed": 7, "n_trials": 2, "approach": approach,
        "model_params": {"n_components": [1, 2]},
    }}]
    if mechanism == "subprocess":
        from tests.integration.parity._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    monkeypatch.setattr(N4MFinetuneManager, "finetune", lambda *args, **kwargs: pytest.fail("legacy n4m CV execution"))
    result = nirs4all.run(pipeline, (X, y), engine="dag-ml", save_charts=False)
    # A single inner split is one 80/20 holdout with seed 42.
    holdout = None if approach == "grouped" else ShuffleSplit(1, test_size=0.2, random_state=42)
    _assert_matches_scikit_learn(result, X, y, splitter=holdout)
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001
    history = fitted._nirs4all_host_hpo_history
    assert [search["scope"]["phase"] for search in history] == ["FIT_CV", "FIT_CV", "REFIT"]
    assert all(search["optimizer"]["name"] == "n4m" and len(search["trials"]) == 2 for search in history)
    for search in history:
        assert search["evaluation"]["approach"] == approach
        assert search["evaluation"]["inner_fold_count"] == (2 if approach == "grouped" else 1)
        assert search["selected_params"] in [trial["params"] for trial in search["trials"]]
        assert search["evaluation"]["outer_validation_used"] is False
    expected = fitted.predict(X[:4]).ravel()
    archive = result.export(tmp_path / "n4m_finetuned.n4a")
    np.testing.assert_allclose(nirs4all.predict(archive, X[:4]).y_pred, expected)
    result.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_optuna_storage_keeps_outer_training_scopes_separate(tmp_path, monkeypatch, mechanism):
    optuna = pytest.importorskip("optuna")
    import nirs4all

    X, y = _data()
    storage = f"sqlite:///{tmp_path / 'scoped_optuna.sqlite3'}"
    base = {"engine": "optuna", "approach": "grouped", "sampler": "random", "seed": 7,
            "n_trials": 2, "model_params": {"n_components": [1, 2]}, "storage": storage}
    if mechanism == "subprocess" and sys.platform == "win32":
        pytest.skip("the adapter launcher of dag-ml-cli is a shell script")
    if mechanism == "subprocess":
        from tests.integration.parity._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    pipeline = [KFold(2), {"model": PLSRegression(), "finetune_params": {**base, "study_name": "dag"}}]
    result = nirs4all.run(pipeline, (X, y), engine="dag-ml", save_charts=False)
    history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history  # noqa: SLF001
    names = [search["optimizer"]["study_name"] for search in history]
    assert len(names) == len(set(names)) == 3
    assert all(name.startswith("dag:scope:") for name in names)
    _assert_matches_scikit_learn(result, X, y)
    first_score = result.cv_best_score
    result.close()

    start = "^" if mechanism == "in_process" else ""
    with pytest.raises((ValueError, RuntimeError), match=rf"""{start}The storage already holds the study 'dag'\. Write "resume": True in finetune_params"""):
        nirs4all.run(pipeline, (X, y), engine="dag-ml", save_charts=False)
    resumed = nirs4all.run(
        [KFold(2), {"model": PLSRegression(), "finetune_params": {**base, "study_name": "dag", "resume": True}}],
        (X, y), engine="dag-ml", save_charts=False,
    )
    assert resumed.cv_best_score == pytest.approx(first_score)
    assert all(len(optuna.load_study(study_name=name, storage=storage).trials) == 2 for name in names)
    resumed.close()

    extended = nirs4all.run(
        [KFold(2), {"model": PLSRegression(), "finetune_params": {**base, "n_trials": 3, "study_name": "dag", "resume": True}}],
        (X, y), engine="dag-ml", save_charts=False,
    )
    assert all(len(optuna.load_study(study_name=name, storage=storage).trials) == 3 for name in names)
    _assert_matches_scikit_learn(extended, X, y)
    extended.close()

    changed_y = y.copy()
    changed_y[0] += 1
    with pytest.raises(Exception) as changed_content:
        nirs4all.run(
            [KFold(2), {"model": PLSRegression(), "finetune_params": {**base, "n_trials": 3, "study_name": "dag", "resume": True}}],
            (X, changed_y), engine="dag-ml", save_charts=False,
        )
    expected_mismatch = "checkpoint objective/graph/controller/data/fold binding mismatch" if mechanism == "in_process" else "dag-ml engine run failed"
    assert expected_mismatch in str(changed_content.value)

    unpaired = optuna.load_study(study_name=names[0], storage=storage)
    unpaired.set_user_attr("nirs4all_dagml_host_hpo_checkpoint_v1", None)
    with pytest.raises(Exception) as missing_pair:
        nirs4all.run(
            [KFold(2), {"model": PLSRegression(), "finetune_params": {**base, "n_trials": 3, "study_name": "dag", "resume": True}}],
            (X, y), engine="dag-ml", save_charts=False,
        )
    expected_error = "paired native DAG trial checkpoint" if mechanism == "in_process" else "dag-ml engine run failed"
    assert expected_error in str(missing_pair.value)


@pytest.mark.parametrize("mechanism", ["in_process"])
def test_optuna_phases_follow_native_budgets_and_replay(tmp_path, monkeypatch, mechanism):
    pytest.importorskip("optuna")
    import nirs4all
    from nirs4all.optimization.optuna import OptunaManager

    X, y = _data()
    settings = {"engine": "optuna", "approach": "grouped", "sampler": "grid", "seed": 7,
                "n_trials": 1, "phases": [{"n_trials": 1, "sampler": "random"},
                                          {"n_trials": 2, "sampler": "tpe"}],
                "model_params": {"n_components": ["int", 1, 3]}}
    pipeline = [KFold(2), {"model": PLSRegression(), "finetune_params": settings}]
    if mechanism == "subprocess":
        from tests.integration.parity._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    original_sampler = OptunaManager._create_sampler  # noqa: SLF001
    sampler_calls = []

    def record_sampler(self, sampler_type, params, seed=None):
        sampler_calls.append(sampler_type)
        return original_sampler(self, sampler_type, params, seed)

    monkeypatch.setattr(OptunaManager, "_create_sampler", record_sampler)
    result = nirs4all.run(pipeline, (X, y), engine="dag-ml", save_charts=False)
    history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history  # noqa: SLF001
    assert len(history) == 3
    _assert_matches_scikit_learn(result, X, y)
    assert all(len(search["trials"]) == 3 for search in history)
    assert all(search["optimizer"]["phase_trial_budgets"] == [1, 2] for search in history)
    if mechanism == "in_process":
        assert sampler_calls.count("random") == sampler_calls.count("tpe") == 3
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001
    expected = fitted.predict(X[:4]).ravel()
    archive = result.export(tmp_path / "phased.n4a")
    np.testing.assert_allclose(nirs4all.predict(archive, X[:4]).y_pred, expected)
    result.close()


def test_each_optuna_phase_tries_values_of_its_own():
    pytest.importorskip("optuna")
    import nirs4all

    X, y = _data()

    def tried(**budget):
        settings = {"engine": "optuna", "approach": "grouped", "seed": 7, "model_params": {"alpha": ["float", 0.1, 10.0]}, **budget}
        with nirs4all.run([KFold(2), {"model": Ridge(), "finetune_params": settings}], (X, y), save_charts=False) as result:
            history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history  # noqa: SLF001
        return [trial["params"]["alpha"] for trial in history[-1]["trials"]]

    phase = {"n_trials": 4, "sampler": "random"}
    values = tried(n_trials=8, phases=[phase, phase])
    assert len(set(values)) == 8
    assert values[:4] == tried(n_trials=4, sampler="random")
    assert len(tried(n_trials=8, phases=[phase, phase], seed=None)) == 8


@pytest.mark.parametrize("mechanism", ["in_process"])
def test_optuna_pruner_receives_native_fold_scores(tmp_path, monkeypatch, mechanism):
    optuna = pytest.importorskip("optuna")
    import nirs4all

    X, y = _data()
    storage = f"sqlite:///{tmp_path / 'pruned.sqlite3'}"
    settings = {"engine": "optuna", "approach": "grouped", "sampler": "random", "seed": 7,
                "n_trials": 3, "pruner": "median", "eval_mode": "mean", "storage": storage,
                "model_params": {"n_components": ["int", 1, 3]}}
    if mechanism == "subprocess":
        from tests.integration.parity._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    result = nirs4all.run(
        [KFold(2), {"model": PLSRegression(), "finetune_params": {**settings, "study_name": "dag-pruning"}}],
        (X, y), engine="dag-ml", save_charts=False,
    )
    history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history  # noqa: SLF001
    assert len(history) == 3
    _assert_matches_scikit_learn(result, X, y, eval_mode="mean")
    for search in history:
        study = optuna.load_study(study_name=search["optimizer"]["study_name"], storage=storage)
        assert len(study.trials) == 3
        assert all(set(trial.intermediate_values) == {0, 1} for trial in study.trials)
        assert len(search["trials"]) + len(search.get("pruned_trials", [])) == 3
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001
    archive = result.export(tmp_path / "pruned.n4a")
    np.testing.assert_allclose(nirs4all.predict(archive, X[:4]).y_pred, fitted.predict(X[:4]).ravel())
    result.close()


def test_optuna_pruned_trial_is_terminal_without_final_score(tmp_path, monkeypatch):
    optuna = pytest.importorskip("optuna")
    import nirs4all
    from nirs4all.optimization.optuna import OptunaManager

    class PruneSecond(optuna.pruners.BasePruner):
        def prune(self, study, trial):
            return trial.number == 1

    monkeypatch.setattr(OptunaManager, "_create_pruner", lambda self, kind: PruneSecond())
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    X, y = _data()
    storage = f"sqlite:///{tmp_path / 'forced_pruning.sqlite3'}"
    settings = {"engine": "optuna", "approach": "grouped", "sampler": "random", "seed": 7,
                "n_trials": 3, "pruner": "median", "eval_mode": "mean", "storage": storage,
                "study_name": "forced-pruning", "model_params": {"n_components": ["int", 1, 3]}}
    result = nirs4all.run(
        [KFold(2), {"model": PLSRegression(), "finetune_params": settings}],
        (X, y), engine="dag-ml", save_charts=False,
    )
    history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history  # noqa: SLF001
    for search in history:
        assert [trial["trial_index"] for trial in search["trials"]] == [0, 2]
        pruned = search["pruned_trials"]
        assert len(pruned) == 1 and pruned[0]["trial_index"] == 1
        assert len(pruned[0]["intermediate_scores"]) == 1
        assert pruned[0]["scores"]["reports"]
        study = optuna.load_study(study_name=search["optimizer"]["study_name"], storage=storage)
        assert study.trials[1].state == optuna.trial.TrialState.PRUNED
    result.close()


@pytest.mark.parametrize("mechanism", ["in_process"])
def test_n4m_pruner_uses_native_fold_feedback_and_replay(tmp_path, monkeypatch, mechanism, historical_cv_score):
    pytest.importorskip("n4m")
    import nirs4all

    X, y = _data()
    pipeline = [KFold(3), {"model": PLSRegression(), "finetune_params": {
        "engine": "n4m", "approach": "grouped", "sampler": "random", "seed": 7,
        "n_trials": 3, "pruner": "asha", "reduction_factor": 2, "n_startup_trials": 0,
        "model_params": {"n_components": ["int", 1, 3]},
    }}]

    if mechanism == "subprocess":
        from tests.integration.parity._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    result = nirs4all.run(pipeline, (X, y), engine="dag-ml", save_charts=False)
    assert result.cv_best_score == pytest.approx(historical_cv_score)
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001
    for search in fitted._nirs4all_host_hpo_history:
        assert len(search["trials"]) == 2
        assert len(search["pruned_trials"]) == 1
        assert search["pruned_trials"][0]["intermediate_scores"]
        assert search["pruned_trials"][0]["scores"]["reports"]
        assert search["selected_trial_index"] in {trial["trial_index"] for trial in search["trials"]}
    archive = result.export(tmp_path / "n4m_pruned.n4a")
    np.testing.assert_allclose(nirs4all.predict(archive, X[:4]).y_pred, fitted.predict(X[:4]).ravel())
    result.close()


@pytest.mark.parametrize("mechanism", ["in_process"])
def test_optuna_parallel_trials_legacy_oracle_and_native_window(tmp_path, monkeypatch, mechanism):
    pytest.importorskip("optuna")
    import nirs4all

    X, y = _data()
    pipeline = [KFold(2), {"model": PLSRegression(), "finetune_params": {
        "engine": "optuna", "approach": "grouped", "sampler": "random", "seed": 7,
        "n_trials": 2, "n_jobs": 2, "model_params": {"n_components": ["int", 1, 3]},
    }}]
    if mechanism == "subprocess":
        from tests.integration.parity._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    result = nirs4all.run(pipeline, (X, y), engine="dag-ml", save_charts=False, workspace_path=tmp_path)
    _assert_matches_scikit_learn(result, X, y)
    history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history  # noqa: SLF001
    assert all(len(search["trials"]) == 2 and search["selected_trial_index"] in {0, 1} for search in history)
    result.close()


@pytest.mark.parametrize(("n_jobs", "random_state"), [(2, None), (2, 0), (1, None)])
def test_parallel_trials_ask_for_the_seed_of_the_model(tmp_path, n_jobs, random_state):
    """The trials are threads that share the NumPy generator."""
    from sklearn.ensemble import RandomForestRegressor

    import nirs4all

    X, y = _data()
    settings = {"sampler": "random", "seed": 7, "n_trials": 2, "n_jobs": n_jobs, "model_params": {"max_depth": ("int", 1, 3)}}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nirs4all.run([KFold(2), {"model": RandomForestRegressor(3, random_state=random_state), "finetune_params": settings}],
                     (X, y), workspace_path=tmp_path, save_charts=False, verbose=0).close()
    assert any("RandomForestRegressor has no random_state" in str(item.message) for item in caught) == (n_jobs == 2 and random_state is None)


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_optuna_parallel_pruner_uses_native_fold_feedback(tmp_path, monkeypatch, mechanism):
    optuna = pytest.importorskip("optuna")
    import nirs4all
    from nirs4all.optimization.optuna import OptunaManager

    class PruneSecond(optuna.pruners.BasePruner):
        def prune(self, study, trial):
            return trial.number == 1

    monkeypatch.setattr(OptunaManager, "_create_pruner", lambda self, kind: PruneSecond())
    if mechanism == "subprocess" and sys.platform == "win32":
        pytest.skip("the adapter launcher of dag-ml-cli is a shell script")
    if mechanism == "subprocess":
        from tests.integration.parity._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    X, y = _data()
    settings = {"engine": "optuna", "approach": "grouped", "sampler": "random", "seed": 7,
                "n_trials": 3, "n_jobs": 2, "pruner": "median", "eval_mode": "mean",
                "model_params": {"n_components": ["int", 1, 3]}}
    result = nirs4all.run(
        [KFold(2), {"model": PLSRegression(), "finetune_params": settings}],
        (X, y), engine="dag-ml", save_charts=False, workspace_path=tmp_path,
    )
    history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history  # noqa: SLF001
    for search in history:
        if mechanism == "in_process":
            assert [trial["trial_index"] for trial in search["trials"]] == [0, 2]
            assert [trial["trial_index"] for trial in search["pruned_trials"]] == [1]
            assert len(search["pruned_trials"][0]["intermediate_scores"]) == 1
        else:
            assert len(search["trials"]) + len(search.get("pruned_trials", [])) == 3
    _assert_matches_scikit_learn(result, X, y, eval_mode="mean")
    result.close()


@pytest.mark.parametrize("mechanism", ["in_process"])
@pytest.mark.parametrize("pruner", ["none", "median"])
def test_optuna_parallel_storage_and_clean_resume(tmp_path, monkeypatch, mechanism, pruner):
    optuna = pytest.importorskip("optuna")
    import nirs4all

    if mechanism == "subprocess":
        from tests.integration.parity._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    X, y = _data()
    storage = f"sqlite:///{tmp_path / 'parallel.sqlite3'}"
    settings = {"engine": "optuna", "approach": "grouped", "sampler": "random", "seed": 7,
                "n_trials": 2, "n_jobs": 2, "pruner": pruner, "storage": storage,
                "study_name": "parallel-resume", "model_params": {"n_components": ["int", 1, 3]}}
    def pipeline(config):
        return [KFold(2), {"model": PLSRegression(), "finetune_params": config}]

    first = nirs4all.run(pipeline(settings), (X, y), engine="dag-ml", save_charts=False,
                         workspace_path=tmp_path / "first")
    searches = first._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history  # noqa: SLF001
    assert all(len(search["checkpoint"]["trials"]) == 2 for search in searches)
    assert all(len(optuna.load_study(study_name=search["optimizer"]["study_name"], storage=storage).trials) == 2
               for search in searches)
    _assert_matches_scikit_learn(first, X, y)
    first.close()
    resumed = nirs4all.run(pipeline({**settings, "n_trials": 3, "resume": True}), (X, y),
                            engine="dag-ml", save_charts=False, workspace_path=tmp_path / "resumed")
    searches = resumed._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history  # noqa: SLF001
    for search in searches:
        assert search["status"] == "completed"
        assert len(search["checkpoint"]["trials"]) == 3
        study = optuna.load_study(study_name=search["optimizer"]["study_name"], storage=storage)
        assert len(study.trials) == 3
        assert all(trial.state.is_finished() for trial in study.trials)
        assert all(set(trial.intermediate_values) == {0, 1} for trial in study.trials) if pruner == "median" else True
    _assert_matches_scikit_learn(resumed, X, y)
    resumed.close()


def test_optuna_parallel_storage_recovers_crash_between_tell_and_checkpoint(tmp_path, monkeypatch):
    optuna = pytest.importorskip("optuna")
    import nirs4all

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    X, y = _data()
    storage = f"sqlite:///{tmp_path / 'interrupted.sqlite3'}"
    settings = {"engine": "optuna", "approach": "grouped", "sampler": "random", "seed": 7,
                "n_trials": 3, "n_jobs": 2, "storage": storage, "study_name": "parallel-crash",
                "model_params": {"n_components": ["int", 1, 3]}}
    pipeline = [KFold(2), {"model": PLSRegression(), "finetune_params": settings}]
    original = optuna.Study.set_user_attr
    injected = False

    def fail_after_tell(self, key, value):
        nonlocal injected
        if not injected and key == "nirs4all_dagml_host_hpo_checkpoint_v1" and len(value["trials"]) == 1:
            injected = True
            raise RuntimeError("injected checkpoint interruption")
        return original(self, key, value)

    monkeypatch.setattr(optuna.Study, "set_user_attr", fail_after_tell)
    with pytest.raises(Exception, match="injected checkpoint interruption"):
        nirs4all.run(pipeline, (X, y), engine="dag-ml", save_charts=False,
                     workspace_path=tmp_path / "interrupted")
    assert injected
    monkeypatch.setattr(optuna.Study, "set_user_attr", original)
    resumed = nirs4all.run(
        [KFold(2), {"model": PLSRegression(), "finetune_params": {**settings, "resume": True}}],
        (X, y), engine="dag-ml", save_charts=False, workspace_path=tmp_path / "resumed",
    )
    searches = resumed._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history  # noqa: SLF001
    for search in searches:
        assert [trial["state"] for trial in search["checkpoint"]["trials"]] == ["complete"] * 3  # The second trial had not ended: it ran again.
        study = optuna.load_study(study_name=search["optimizer"]["study_name"], storage=storage)
        assert len(study.trials) == 3
        assert all(trial.state.is_finished() for trial in study.trials)
        assert len(search["checkpoint"]["trials"]) == 3
    resumed.close()


def test_n4m_n_jobs_matches_legacy_sequential_contract(tmp_path, historical_cv_score):
    pytest.importorskip("n4m")
    import nirs4all

    X, y = _data()
    pipeline = [KFold(2), {"model": PLSRegression(), "finetune_params": {
        "engine": "n4m", "approach": "grouped", "sampler": "random", "seed": 7,
        "n_trials": 2, "n_jobs": 2, "model_params": {"n_components": ["int", 1, 3]},
    }}]
    dag = nirs4all.run(pipeline, (X, y), engine="dag-ml", save_charts=False, workspace_path=tmp_path)
    assert dag.cv_best_score == pytest.approx(historical_cv_score)
    dag.close()


@pytest.mark.parametrize("engine", ["native", "methods", "libn4m"])
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_legacy_n4m_engine_aliases_route_to_native_host_search(tmp_path, monkeypatch, engine, mechanism, historical_cv_score):
    pytest.importorskip("n4m")
    import nirs4all

    if mechanism == "subprocess" and sys.platform == "win32":
        pytest.skip("the adapter launcher of dag-ml-cli is a shell script")
    if mechanism == "subprocess":
        from tests.integration.parity._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")
    X, y = _data()
    pipeline = [KFold(2), {"model": PLSRegression(), "finetune_params": {
        "engine": engine, "approach": "grouped", "sampler": "random", "seed": 7,
        "n_trials": 1, "model_params": {"n_components": [1, 2]},
    }}]
    result = nirs4all.run(pipeline, (X, y), engine="dag-ml", save_charts=False, workspace_path=tmp_path)
    assert result.cv_best_score == pytest.approx(historical_cv_score)
    history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history  # noqa: SLF001
    assert all(search["optimizer"]["name"] == "n4m" for search in history)
    result.close()


def test_forced_first_trial_is_not_a_resume(tmp_path):
    import nirs4all

    result = nirs4all.run(
        [
            KFold(2),
            {
                "model": PLSRegression(),
                "finetune_params": {
                    "sampler": "tpe",
                    "n_trials": 2,
                    "seed": 42,
                    "approach": "single",
                    "model_params": {"n_components": ("int", 1, 3)},
                    "force_params": {"n_components": 3},
                },
            },
        ],
        _data(),
        workspace_path=tmp_path,
        save_artifacts=False,
        save_charts=False,
        verbose=0,
    )
    trials = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo["trials"]
    assert len(trials) == 2
    assert trials[0]["params"] == {"n_components": 3}
    result.close()


def test_operator_choices_keep_their_own_conditional_parameters(tmp_path):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline

    import nirs4all
    from nirs4all.pipeline.dagml.operator_parameters import decode_constructor_value

    estimator = Pipeline([("est", PLSRegression())])
    options = {"pls": PLSRegression(), "ridge": Ridge()}
    params = {
        "est": {"type": "categorical", "options": options},
        "est__n_components": {"type": "int", "min": 1, "max": 3, "when": {"est": "pls"}},
        "est__alpha": {"type": "float_log", "min": 0.1, "max": 3.0, "when": {"est": "ridge"}},
    }
    tuning = {"engine": "n4m", "sampler": "tpe", "n_trials": 4, "seed": 42, "approach": "single", "model_params": params}
    result = nirs4all.run(
        [KFold(2), {"model": estimator, "finetune_params": tuning}],
        _data(), workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0,
    )
    fitted = result._dagml_refit_artifacts[0]["estimator"]
    selected = fitted._nirs4all_host_hpo["selected_params"]
    x, y = _data()
    train, val = next(ShuffleSplit(1, test_size=0.2, random_state=42).split(x))
    for trial in fitted._nirs4all_host_hpo["trials"]:
        candidate = Pipeline([("est", PLSRegression())]).set_params(**decode_constructor_value(trial["params"]))
        predicted = candidate.fit(x[train], y[train].astype(float)).predict(x[val]).ravel()
        assert trial["score"] == pytest.approx(np.sqrt(np.mean((predicted - y[val]) ** 2)), rel=1e-6)
    key = "alpha" if isinstance(fitted.named_steps["est"], Ridge) else "n_components"
    assert fitted.get_params()[f"est__{key}"] == selected[f"est__{key}"]
    result.close()


@pytest.mark.parametrize("before", [[], [StandardScaler()]])
@pytest.mark.parametrize("name", ["SNV", "FirstDerivative"])
def test_a_search_behind_a_methods_step_fits_that_step_in_each_inner_fold(tmp_path, monkeypatch, before, name):
    """The search gets the rows of the final model, not the source, and no state of its validation rows."""
    from sklearn.base import BaseEstimator, TransformerMixin

    import nirs4all

    roles = pytest.importorskip("n4m.roles")

    class HostStep(TransformerMixin, BaseEstimator):
        def fit(self, X, y=None):
            self.role_ = getattr(roles, name)().fit(X, y)
            return self

        def transform(self, X):
            return self.role_.transform(X)

    module = ModuleType("host_step_of_methods")
    HostStep.__module__, HostStep.__qualname__ = module.__name__, "HostStep"
    module.HostStep = HostStep
    monkeypatch.setitem(sys.modules, module.__name__, module)
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.normal(size=(60, 50)), axis=1) + 5
    y = X[:, 10] - X[:, 30]

    def score(step):
        search = {"n_trials": 3, "sampler": "tpe", "seed": 42, "model_params": {"alpha": ("float", 0.001, 5.0)}}
        with nirs4all.run([*before, step, KFold(3), {"model": Ridge(), "finetune_params": search}], (X, y),
                          workspace_path=tmp_path / type(step).__name__, save_charts=False, verbose=0) as result:
            return result.cv_best_score

    # The host route passes the output of StandardScaler on as float32.
    assert score(getattr(roles, name)()) == pytest.approx(score(HostStep()), abs=1e-6)


@pytest.mark.parametrize("engine", ["optuna", "n4m"])
def test_a_searched_training_parameter_reaches_the_final_model(engine, tmp_path):
    """A fixed value of ``train_params`` serves the trials only."""
    import nirs4all

    X, y = _data()

    def fitted(sampled, **step):
        search = {"engine": engine, "n_trials": 8, "seed": 1, "sampler": "random", "model_params": {"fit_intercept": [True, False]}, "train_params": sampled}
        with nirs4all.run([KFold(3), {"model": Ridge(alpha=7.0), "finetune_params": search, **step}], (X, y), workspace_path=tmp_path, verbose=0, save_charts=False) as result:
            return result._dagml_refit_artifacts[0]["estimator"].get_params(), result.tuning_result.best_params  # noqa: SLF001

    model, best = fitted({"alpha": [0.001, 5000.0], "tol": 0.01})
    assert model["alpha"] == best["alpha"] == 0.001
    assert model["tol"] == Ridge().tol
    assert fitted({"alpha": [0.001, 5000.0]}, train_params={"alpha": 3.0})[0]["alpha"] == 3.0

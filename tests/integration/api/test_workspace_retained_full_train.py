"""Public retained no-CV experiments in a Core native workspace."""

import warnings

import numpy as np
import pytest
from n4m import roles
from nirs4all_core import native_workspace
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge

import nirs4all
from nirs4all.pipeline.dagml.full_train import NoSplitEvaluationWarning
from nirs4all.workspace.store import WorkspaceStore


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    path = tmp_path / "core"
    native_workspace(path, "create", project_id="retained-full-train")
    return path


def _run(pipeline, data, project):
    with warnings.catch_warnings(record=True) as caught:
        result = nirs4all.run(
            pipeline, data, engine="dag-ml", workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
        )
    assert any(isinstance(item.message, NoSplitEvaluationWarning) for item in caught)
    return result


def _read_full_train(project, result, *, has_test, producers):
    assert np.isnan(result.cv_best_score)
    metadata, = result.per_dataset.values()
    assert metadata["evaluation"]["test_used_for_selection"] is False
    run_id = metadata["run_id"]
    query = native_workspace(project, "query", run_id=run_id, read_only=True)["result"]
    summaries = native_workspace(project, "query_score_summaries", run_id=run_id, read_only=True)["result"]
    assert query["score_set"] == result._dagml_score_set
    assert {report["partition"] for report in query["score_set"]["reports"]} == (
        {"final", "test"} if has_test else {"final"}
    )
    assert all(report.get("fold_id") is None for report in query["score_set"]["reports"])
    rows = query["predictions"]
    assert {row["partition"] for row in rows} == ({"train", "test"} if has_test else {"train"})
    assert len(rows) == producers * (2 if has_test else 1)
    assert len(summaries) == producers
    for summary in summaries:
        assert summary["cv_fold_count"] == 0
        assert summary["cv_scores"] == {}
        assert set(summary["final_scores"]) == ({"train", "test"} if has_test else {"train"})
    return run_id, rows


def _replay(selection, x, row):
    ids = row["sample_ids"][::-1]
    result = nirs4all.predict(model=selection, data={"X": x[::-1], "sample_ids": ids}, trust_host_state=True)
    assert result.sample_ids == ids
    np.testing.assert_array_equal(result.y_pred.ravel(), row["y_pred"][::-1])


@pytest.mark.parametrize(("method", "has_test"), [("ridge", False), ("ridge", True), ("cppls", True)])
def test_retained_full_train_replays_without_native_cv_or_validation(project, method, has_test):
    x = np.random.default_rng(42).normal(size=(30, 5)).astype(np.float32)
    y = (1.3 * x[:, 0] + x[:, 1] + 2).astype(np.float32)
    n_train = 24 if has_test else len(x)
    model = Ridge() if method == "ridge" else roles.CPPLS(n_components=2)
    cohort = {"x_train": x[:n_train], "y_train": y[:n_train]}
    if has_test:
        cohort.update(x_test=x[n_train:], y_test=y[n_train:])
    with _run([model], cohort, project) as result:
        run_id, rows = _read_full_train(project, result, has_test=has_test, producers=1)
        if method == "cppls":
            assert result.execution_lane == "native_methods"
        selected = result.best
        partition = "test" if has_test else "train"
        assert selected["partition"] == partition and selected["chain_id"] == run_id
        retained, = [row for row in rows if row["partition"] == partition]
        indices = list(range(n_train, len(x))) if has_test else list(range(n_train))
        assert retained["sample_indices"] == indices
        np.testing.assert_array_equal(retained["y_true"], y[indices])
        _replay(selected, x[indices], retained)
    with WorkspaceStore.open_readonly(project) as history:
        run, = history.list_runs().to_dicts()
        assert run["run_id"] == run_id and run["status"] == "completed"


def test_retained_full_train_independent_children_require_explicit_replay(project, tmp_path):
    x = np.arange(15, dtype=np.float32).reshape(-1, 1)
    y = 2 * x[:, 0]
    cohort = {"x_train": x[:12], "y_train": y[:12], "x_test": x[12:], "y_test": y[12:]}
    with _run([LinearRegression(), DummyRegressor()], cohort, project) as result:
        assert result.best == {}
        with pytest.raises(ValueError, match="Cannot identify the source run"):
            result.export(tmp_path / "ambiguous.n4a")
        observed = {}
        for child in result.runs:
            run_id, rows = _read_full_train(project, child, has_test=True, producers=1)
            final, = [row for row in rows if row["partition"] == "test"]
            selection = child.best
            assert selection["chain_id"] == run_id
            _replay(selection, x[12:], final)
            observed[final["model_name"]] = run_id
        assert set(observed) == {"LinearRegression", "DummyRegressor"}
    with WorkspaceStore.open_readonly(project) as history:
        assert {row["run_id"] for row in history.list_runs().to_dicts()} == set(observed.values())


def test_retained_full_train_checkpoint_terminal_does_not_depend_on_test_labels(project):
    train = np.linspace(-2, 2, 12, dtype=np.float32).reshape(-1, 1)
    heldout = np.array([[3.0], [4.0], [5.0]], dtype=np.float32)
    run_ids = []
    observed_test_rankings = []
    terminal_predictions = []
    for labels in (2 * heldout[:, 0], np.zeros(3, dtype=np.float32)):
        pipeline = [
            {"model": LinearRegression()},
            {"sample_augmentation": {
                "transformers": [roles.GaussianNoise(sigma=0.01)],
                "count": 1, "selection": "all", "random_state": 42,
            }},
            {"model": DummyRegressor()},
        ]
        cohort = {"x_train": train, "y_train": 2 * train[:, 0], "x_test": heldout, "y_test": labels}
        with _run(pipeline, cohort, project) as result:
            catalog = native_workspace(project, "list", read_only=True)["result"]
            assert len(catalog["runs"]) == len(run_ids) + 1, "One checkpoint sequence must publish one experiment"
            run_id, rows = _read_full_train(project, result, has_test=True, producers=2)
            run_ids.append(run_id)
            measured = {row["model_name"]: row for row in rows if row["partition"] == "test"}
            observed_test_rankings.append(min(measured, key=lambda name: measured[name]["test_score"]))
            terminal = measured["DummyRegressor"]
            np.testing.assert_array_equal(terminal["y_true"], labels)
            terminal_predictions.append(terminal["y_pred"])
            explicit = {row["model_name"]: row for row in result.predictions.to_dicts() if row["partition"] == "test"}
            assert result.best["model_name"] == "DummyRegressor"
            assert result.best["id"] == explicit["DummyRegressor"]["id"]
            _replay(explicit["DummyRegressor"], heldout, terminal)
            with pytest.raises(ValueError, match="no retained workspace REFIT"):
                nirs4all.predict(model=explicit["LinearRegression"], data=heldout, trust_host_state=True)
        with WorkspaceStore.open_readonly(project) as history:
            chains = {row["model_name"]: row for row in history.query_chain_summaries(run_id=run_id).to_dicts()}
            assert set(chains) == {"LinearRegression", "DummyRegressor"}
            assert history.get_chain(chains["LinearRegression"]["chain_id"])["fold_artifacts"] == {}
            assert set(history.get_chain(chains["DummyRegressor"]["chain_id"])["fold_artifacts"]) == {"final"}
    assert observed_test_rankings == ["LinearRegression", "DummyRegressor"]
    np.testing.assert_array_equal(terminal_predictions[0], terminal_predictions[1])
    with WorkspaceStore.open_readonly(project) as history:
        assert [row["run_id"] for row in history.list_runs().to_dicts()] == run_ids[::-1]

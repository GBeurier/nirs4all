"""Retain comparable branch endpoints without selecting checkpoints or test labels."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace, open_workspace
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.workspace.store import WorkspaceStore


def _cohorts():
    train = np.linspace(-2, 2, 24, dtype=np.float32).reshape(-1, 1)
    heldout = np.array([[3.0], [-4.0], [1.5], [5.0], [-3.0]], dtype=np.float32)
    return train, 3 * train[:, 0] + 1, heldout


def _project_run(project, pipeline, train, truth, heldout, test_truth):
    dataset = SpectroDataset("branch-cohort")
    dataset.set_task_type("regression")
    dataset.add_samples(train, indexes={"partition": "train"})
    dataset.add_samples(heldout, indexes={"partition": "test"})
    dataset.add_targets(np.concatenate([truth, test_truth]))
    native_workspace(project, "create", project_id="branch-checkpoints")
    return nirs4all.run(
        pipeline, dataset, engine="dag-ml", workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    )


def _read_chains(project):
    """Match the SDK grouping to native experiment and producer identity."""
    with patch("joblib.load", side_effect=AssertionError("reading scores hydrated fitted state")):
        with WorkspaceStore.open_readonly(project) as store, open_workspace(project) as workspace:
            by_model = {}
            for summary in store.query_chain_summaries(metric="rmse").to_dicts():
                chain_id = summary["chain_id"]
                chain = store.get_chain(chain_id)
                assert chain is not None
                run_id = summary["native_run_id"]
                producer = (summary["producer_node"], summary["producer_port"])
                raw = [
                    row for row in workspace.query_predictions(run_id)
                    if row["variant_id"] == summary["variant_id"]
                    and (
                        row["score_links"][row["partition"]]["report"]["producer_node"],
                        row["score_links"][row["partition"]]["report"].get("producer_port"),
                    ) == producer
                ]
                test_rows = store.get_chain_predictions(chain_id, partition="test", fold_id="final").to_dicts()
                selection = None
                if test_rows:
                    test_row, = test_rows
                    selection = store.get_prediction(test_row["prediction_id"], load_arrays=True)
                    assert selection is not None
                    final, = [r for r in raw if (r["partition"], r["fold_id"]) == ("test", "final")]
                    assert selection["sample_ids"] == final["sample_ids"]
                    assert len(set(final["sample_ids"])) == len(final["sample_ids"])
                    assert selection["test_score"] == final["test_score"] == summary["final_test_score"]
                    np.testing.assert_array_equal(np.ravel(selection["y_pred"]), np.ravel(final["y_pred"]))
                name = summary["model_name"]
                assert name not in by_model
                by_model[name] = (summary, chain, raw, selection)
            return by_model


def _verify_endpoint(project, record, start, heldout, test_truth, expected):
    summary, chain, raw, selection = record
    assert set(chain["fold_artifacts"]) == {"final"}
    assert selection is not None
    final, = [row for row in raw if (row["partition"], row["fold_id"]) == ("test", "final")]
    np.testing.assert_array_equal(final["sample_indices"], np.arange(start, start + len(heldout)))
    np.testing.assert_array_equal(np.ravel(final["y_true"]), test_truth)
    np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=2e-6, atol=2e-6)
    ids = list(reversed(final["sample_ids"]))
    assert selection["chain_id"] == summary["chain_id"]
    replay = nirs4all.predict(
        selection, {"X": heldout[::-1], "sample_ids": ids}, workspace_path=project, trust_host_state=True, verbose=0,
    )
    assert replay.sample_ids == ids
    np.testing.assert_allclose(np.ravel(replay.y_pred), expected[::-1], rtol=2e-6, atol=2e-6)
    return ids


def _rmse(truth, points):
    return float(np.sqrt(np.mean((np.asarray(truth, dtype=float) - np.asarray(points, dtype=float)) ** 2)))


def test_no_cv_named_branches_keep_independent_retained_endpoints(tmp_path: Path):
    train, truth, heldout = _cohorts()
    model_factories = {"LinearRegression": LinearRegression, "DummyRegressor": DummyRegressor}
    predictions = {name: factory().fit(train, truth).predict(heldout) for name, factory in model_factories.items()}
    ranking = []
    for index, test_truth in enumerate(predictions.values()):
        project = tmp_path / f"no-cv.{index}"
        pipeline = [{"branch": {"line": [LinearRegression()], "constant": [DummyRegressor()]}}]
        with _project_run(project, pipeline, train, truth, heldout, test_truth) as result:
            assert not result.best_final
            assert not result.best and not result.cv_best and np.isnan(result.best_rmse)
            with pytest.raises(ValueError, match="Independent outputs require an explicit source"):
                result.export(tmp_path / "ambiguous.n4a")
            for child in result.runs:
                row = child.best_final
                exported = result.export(tmp_path / f"{index}-{row['branch_name']}.n4a", chain_id=row["chain_id"])
                restored = nirs4all.predict(exported, heldout, verbose=0)
                np.testing.assert_allclose(np.ravel(restored.y_pred), predictions[row["model_name"]], rtol=2e-6, atol=2e-6)

        chains = _read_chains(project)
        assert set(chains) == set(model_factories)
        with WorkspaceStore.open_readonly(project) as workspace:
            ranked = workspace.query_top_chains()
            assert set(ranked["model_name"]) == set(model_factories) and ranked["cv_val_score"].to_list() == [None, None]
            assert {row["branch_name"] for row in workspace.query_chain_summaries().to_dicts()} == {"line", "constant"}
        ids = {}
        for name, record in chains.items():
            summary, _, raw, _ = record
            assert summary["cv_fold_count"] == 0
            assert summary["cv_val_score"] is None
            assert {row["partition"] for row in raw} == {"train", "test"}
            assert summary["final_test_score"] == pytest.approx(_rmse(test_truth, predictions[name]), abs=2e-6)
            ids[name] = _verify_endpoint(project, record, len(train), heldout, test_truth, predictions[name])
        assert ids["LinearRegression"] == ids["DummyRegressor"]
        ranking.append(min(chains, key=lambda model: chains[model][0]["final_test_score"]))
        assert not (project / "store.sqlite").exists()
    assert ranking == ["LinearRegression", "DummyRegressor"]


def test_cv_selects_only_retained_branch_endpoints_and_keeps_intermediate_scores(tmp_path: Path):
    train, truth, heldout = _cohorts()
    model_factories = {"LinearRegression": LinearRegression, "DummyRegressor": DummyRegressor, "Ridge": lambda: Ridge(alpha=15)}
    folds = list(KFold(3).split(train))
    expected_cv = {}
    predictions = {}
    for model, factory in model_factories.items():
        expected_cv[model] = [
            _rmse(truth[val], factory().fit(train[fit], truth[fit]).predict(train[val]))
            for fit, val in folds
        ]
        predictions[model] = factory().fit(train, truth).predict(heldout)
    assert np.mean(expected_cv["LinearRegression"]) < np.mean(expected_cv["Ridge"]) < np.mean(expected_cv["DummyRegressor"])

    observed = []
    heldout_rankings = []
    for index, test_truth in enumerate((predictions["LinearRegression"], predictions["DummyRegressor"])):
        project = tmp_path / f"cv.{index}"
        pipeline = [KFold(3), {"branch": {"checkpoint": [LinearRegression(), DummyRegressor()], "ridge": [Ridge(alpha=15)]}}]
        with _project_run(project, pipeline, train, truth, heldout, test_truth) as result:
            assert result.best_final["model_name"] == "Ridge"
            assert result.cv_best["branch_name"] == "ridge"
            checkpoint = result.runs[0].cv_best
            with pytest.raises(ValueError, match="checkpoint"):
                result.export(tmp_path / "early.n4a", chain_id=checkpoint["chain_id"])

        chains = _read_chains(project)
        assert set(chains) == set(model_factories)
        with WorkspaceStore.open_readonly(project) as workspace:
            assert workspace.query_top_chains()["model_name"].to_list() == ["Ridge", "DummyRegressor"]
            assert chains["LinearRegression"][0]["output_role"] == "checkpoint"
            assert chains["LinearRegression"][0]["branch_id"] == chains["DummyRegressor"][0]["branch_id"]
            assert chains["Ridge"][0]["branch_name"] == "ridge"
        fold_ids = {}
        grouped_scores = {}
        for name, (summary, chain, raw, _) in chains.items():
            assert summary["cv_fold_count"] == len(folds)
            val_rows = {
                frozenset(row["sample_indices"]): row for row in raw
                if row["partition"] == "val" and row["fold_id"] not in {"avg", "w_avg", "macro", "final"}
            }
            assert len(val_rows) == len(folds)
            fold_ids[name] = []
            for fold_index, (_, val) in enumerate(folds):
                row = val_rows[frozenset(val)]
                assert row["val_score"] == pytest.approx(expected_cv[name][fold_index], abs=2e-6)
                fold_ids[name].append(tuple(row["sample_ids"]))
            assert summary["cv_val_score"] == pytest.approx(np.mean(expected_cv[name]), abs=2e-6)
            grouped_scores[name] = summary["cv_val_score"]
            if name == "LinearRegression":
                assert chain["fold_artifacts"] == {}
            else:
                _verify_endpoint(project, chains[name], len(train), heldout, test_truth, predictions[name])
        assert fold_ids["LinearRegression"] == fold_ids["Ridge"] == fold_ids["DummyRegressor"]
        assert grouped_scores["LinearRegression"] < grouped_scores["Ridge"] < grouped_scores["DummyRegressor"]
        observed.append(grouped_scores)
        heldout_rankings.append(min(("Ridge", "DummyRegressor"), key=lambda name: chains[name][0]["final_test_score"]))
        assert not (project / "store.sqlite").exists()
    assert heldout_rankings == ["Ridge", "DummyRegressor"]
    assert observed[0] == observed[1]


def test_independent_splits_have_no_implicit_winner_even_with_the_same_model_class(tmp_path: Path):
    train, truth, heldout = _cohorts()
    means = {}
    for name, folds, alpha in (("first", 2, 1), ("second", 3, 10)):
        means[name] = np.mean([_rmse(truth[val], Ridge(alpha=alpha).fit(train[fit], truth[fit]).predict(train[val]))
                               for fit, val in KFold(folds).split(train)])
    project = tmp_path / "different-folds"
    pipeline = [{"branch": {
        "first": [KFold(2), Ridge(alpha=1)],
        "second": [KFold(3), Ridge(alpha=10)],
    }}]
    with _project_run(project, pipeline, train, truth, heldout, heldout[:, 0]) as result:
        assert not result.cv_best and not result.best_final and not result.best
        assert np.isnan(result.cv_best_score)
        with pytest.raises(ValueError, match="Independent outputs"):
            result.export(tmp_path / "implicit.n4a")
        assert {child.best_final["branch_name"] for child in result.runs} == {"first", "second"}
        assert len({child.best_final["chain_id"] for child in result.runs}) == 2
        for child in result.runs:
            endpoint = child.best_final
            alpha = 1 if endpoint["branch_name"] == "first" else 10
            expected = Ridge(alpha=alpha).fit(train, truth).predict(heldout)
            target = tmp_path / f"{endpoint['branch_name']}.n4a"
            export = result.export(target, chain_id=endpoint["chain_id"])
            np.testing.assert_allclose(nirs4all.predict(export, heldout, verbose=0).y_pred.ravel(), expected, rtol=2e-6, atol=2e-6)
    with WorkspaceStore.open_readonly(project) as workspace:
        ranked = workspace.query_top_chains()
    # The list describes the two outputs. It does not make one of them the result of the run.
    assert ranked["branch_name"].to_list() == sorted(means, key=means.__getitem__)
    np.testing.assert_allclose(ranked["cv_val_score"], sorted(means.values()), rtol=2e-6, atol=2e-6)

"""Workspace ranking uses the mean of the folds and keeps the selection score."""

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.workspace.store import WorkspaceStore

_X = np.arange(-6, 6, dtype=float).reshape(-1, 1)
_Y = np.array([6, -12, -14, -4, -11, -6, 3, 10, 2, 3, 11, 7], dtype=float)
_HELDOUT = np.array([[-7.0], [1.5], [6.0]])
_HELDOUT_Y = np.array([-1.0, 4.0, 2.0])
_ALPHAS = {"light": 0.2, "strong": 45.0}


def _run(path, truth, splitter, heldout_truth):
    dataset = SpectroDataset("validation-cohort")
    dataset.set_task_type("regression")
    dataset.add_samples(_X, indexes={"partition": "train"})
    dataset.add_samples(_HELDOUT, indexes={"partition": "test"})
    dataset.add_targets(np.concatenate([truth, heldout_truth]))
    branches = {name: [Ridge(alpha=alpha)] for name, alpha in _ALPHAS.items()}
    return nirs4all.run(
        [splitter, {"branch": branches}], dataset, engine="dag-ml", workspace_path=path,
        save_artifacts=True, save_charts=False, verbose=0,
    )


def _fold_means(truth, splitter):
    return [
        np.mean([np.sqrt(np.mean((truth[val] - Ridge(alpha=alpha).fit(_X[fit], truth[fit]).predict(_X[val])) ** 2))
                 for fit, val in splitter.split(_X)])
        for alpha in _ALPHAS.values()
    ]


def test_workspace_ranks_fold_means_and_keeps_the_pooled_selection(tmp_path):
    splitter = KFold(3)
    expected = {}
    for branch, alpha in _ALPHAS.items():
        oof = np.empty_like(_Y)
        fold_rmse = []
        for fit, val in splitter.split(_X):
            oof[val] = Ridge(alpha=alpha).fit(_X[fit], _Y[fit]).predict(_X[val])
            fold_rmse.append(np.sqrt(np.mean(np.square(_Y[val] - oof[val]))))
        expected[branch] = (float(np.sqrt(np.mean(np.square(_Y - oof)))), float(np.mean(fold_rmse)))
    assert expected["light"][0] - expected["strong"][0] > 0.35
    assert expected["strong"][1] - expected["light"][1] > 0.30

    path = tmp_path / "workspace"
    native_workspace(path, "create", project_id="selection-score")
    with _run(path, _Y, splitter, _HELDOUT_Y) as result:
        assert result.cv_best["branch_name"] == "strong"
        assert result.cv_best_score == pytest.approx(expected["strong"][0], abs=2e-6)
        assert result.best_final["branch_name"] == "strong"
        winning_chain = result.best_final["chain_id"]

    with WorkspaceStore.open_readonly(path) as store:
        ranked = store.query_top_chains(metric="rmse").to_dicts()
        assert [row["branch_name"] for row in ranked] == ["light", "strong"]
        selected = store.query_top_chains(metric="rmse", score_column="selection_val_score").to_dicts()
        assert [row["branch_name"] for row in selected] == ["strong", "light"]
        assert selected[0]["chain_id"] == winning_chain
        for row in ranked:
            selection, descriptive = expected[row["branch_name"]]
            assert row["cv_fold_count"] == 3
            assert row["selection_basis"] == "oof"
            assert row["selection_val_score"] == pytest.approx(selection, abs=2e-6)
            assert row["cv_val_score"] == pytest.approx(descriptive, abs=2e-6)


@pytest.mark.parametrize("change", ["training_targets", "fold_membership", "heldout_targets"])
def test_workspace_lists_runs_of_different_validation_cohorts(tmp_path, change):
    path = tmp_path / "workspace"
    native_workspace(path, "create", project_id="selection-cohort")
    truth, splitter, heldout_truth = _Y.copy(), KFold(3), _HELDOUT_Y.copy()
    means = _fold_means(truth, splitter)
    with _run(path, truth, splitter, heldout_truth):
        pass
    if change == "training_targets":
        truth[0] += 5
    elif change == "fold_membership":
        splitter = KFold(3, shuffle=True, random_state=27)
    else:
        heldout_truth += 20
    means += _fold_means(truth, splitter)
    with _run(path, truth, splitter, heldout_truth):
        pass

    with WorkspaceStore.open_readonly(path) as store:
        summaries = store.query_chain_summaries(metric="rmse").to_dicts()
        assert len(summaries) == 4
        assert all(row["cv_fold_count"] == 3 for row in summaries)
        assert len({row["dataset_name"] for row in summaries}) == 1
        ranked = store.query_top_chains(metric="rmse").to_dicts()
        assert [row["cv_val_score"] for row in ranked] == pytest.approx(sorted(means), abs=2e-6)
        if change == "heldout_targets":
            assert [row["branch_name"] for row in ranked] == ["light", "light", "strong", "strong"]
            for first, second in (ranked[:2], ranked[2:]):
                assert first["selection_val_score"] == second["selection_val_score"]
                assert first["final_test_score"] != second["final_test_score"]

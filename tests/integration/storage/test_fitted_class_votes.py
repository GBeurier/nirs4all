"""Fitted sklearn fold classifiers must replay as votes in their original label space."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.model_selection import KFold
from sklearn.svm import LinearSVC

import nirs4all
from nirs4all.pipeline.bundle import BundleLoader
from nirs4all.workspace.store import WorkspaceStore
from tests._legacy_store.workspace_store import WorkspaceStore as PublishedStore


def _votes_in_the_workspace(project: Path, X: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Train three folds whose classifiers give the expected votes, and read their vote back."""
    directions = np.where(expected == 7, 1, -1)
    # Each fold learns the two other pairs, which sum to its direction.
    pairs = 0.1 * (directions.sum(axis=0) / 2 - directions)
    train = np.asarray([row for pair in pairs for row in (-pair, pair)])
    data = {"x_train": train, "y_train": np.tile([-2, 7], 3), "x_test": X, "y_test": np.array([-2, 7, -2])}
    nirs4all.run([KFold(3), LinearSVC(dual=False)], data, workspace_path=project, refit=False, save_charts=False, verbose=0).close()
    with patch.object(LinearSVC, "fit", side_effect=AssertionError("Reading must not fit a classifier")), WorkspaceStore.open_readonly(project) as store:
        rows = {row["fold_id"]: row for row in store.iter_prediction_records() if row["partition"] == "test"}
    labels = {}
    for fold in ("0", "1", "2", "avg"):
        names = np.asarray(rows[fold]["result_metadata"]["dagml_projection"]["classification_axis"]["label_names"], dtype=np.int64)
        labels[fold] = names[np.ravel(rows[fold]["y_pred"]).astype(int)]
    np.testing.assert_array_equal([labels[fold] for fold in ("0", "1", "2")], expected[:, ::-1])
    return labels["avg"]


def _votes_of_an_archive(project: Path, X: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Read an archive of three fold classifiers, written by the store of nirs4all 1.10.0."""
    with PublishedStore(project) as store:
        run = store.begin_run("votes", {}, [{"name": "synthetic"}])
        pipeline = store.begin_pipeline(run, "votes", [{"model": "LinearSVC"}], [], "synthetic", "hash")
        folds = {}
        for fold, votes in enumerate(expected):
            direction = np.where(votes == 7, 1, -1)
            model = LinearSVC(dual=False).fit([-direction, direction], [-2, 7])
            np.testing.assert_array_equal(model.predict(X), votes[::-1])
            folds[f"fold_{fold}"] = store.save_artifact(model, "LinearSVC", "model", "joblib")
        chain = store.save_chain(pipeline, [{"step_idx": 1}], 1, "LinearSVC", "", "per_fold", folds, {})
        archive = store.export_chain(chain, project / "model.n4a")
    with patch.object(LinearSVC, "fit", side_effect=AssertionError("Replay must not fit a classifier")), BundleLoader(archive) as loader:
        return np.asarray(loader.predict(X))


@pytest.mark.sklearn
@pytest.mark.parametrize("route", ["store", "n4a"])
def test_fitted_class_votes_preserve_labels_and_sample_order(tmp_path: Path, route: str) -> None:
    """Each fold dissents on a different row, so no single classifier gives the majority."""
    votes = np.array([[7, 7, 7], [-2, -2, 7], [-2, 7, -2]])
    read = _votes_in_the_workspace if route == "store" else _votes_of_an_archive
    actual = read(tmp_path / "workspace", np.eye(3)[::-1], votes)
    np.testing.assert_array_equal(actual, np.array([7, 7, -2]), strict=True)


def test_vote_keeps_each_target_and_refuses_incomplete_weights() -> None:
    from nirs4all.data.ensemble_utils import EnsembleUtils

    outputs = [np.array([[-8, 41], [3, 82]]), np.array([[3, 41], [-8, 41]])]
    np.testing.assert_array_equal(EnsembleUtils.compute_hard_voting(outputs), [[-8, 41], [-8, 41]])
    np.testing.assert_array_equal(EnsembleUtils.compute_hard_voting(outputs, np.array([3, 1])), outputs[0])
    for weights in ([1], [1, 0, 0], [1, -1], [0, 0], [1, np.nan]):
        with pytest.raises(ValueError, match="weights"):
            EnsembleUtils.compute_hard_voting(outputs, np.array(weights))
    with pytest.raises(ValueError, match="class domain"):
        EnsembleUtils.compute_hard_voting(outputs, n_classes=83)


def test_regression_replay_preserves_signed_weights() -> None:
    from nirs4all.data.fitted_folds import combine_fitted_folds

    predictions = [np.array([3.0, -4.0]), np.array([1.0, 2.0])]
    actual = combine_fitted_folds([object(), object()], predictions, np.array([-1.0, 3.0]))
    np.testing.assert_array_equal(actual, [0.0, 5.0])

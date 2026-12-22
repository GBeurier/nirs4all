"""Fitted sklearn fold classifiers must replay as votes in their original label space."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.svm import LinearSVC

from nirs4all.pipeline.bundle import BundleLoader
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore


@pytest.mark.sklearn
@pytest.mark.parametrize("route", ["store", "n4a"])
def test_fitted_class_votes_preserve_labels_and_sample_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    """Each fold dissents on a different row, so no single classifier gives the majority."""
    X = np.eye(3)
    with WorkspaceStore(tmp_path / "workspace") as store:
        run = store.begin_run("votes", {}, [{"name": "synthetic"}])
        pipeline = store.begin_pipeline(run, "votes", [{"model": "LinearSVC"}], [], "synthetic", "hash")
        folds = {}
        votes = []
        for fold, direction in enumerate(np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1]])):
            model = LinearSVC(dual=False).fit([-direction, direction], [-2, 7])
            votes.append(model.predict(X))
            folds[f"fold_{fold}"] = store.save_artifact(model, "LinearSVC", "model", "joblib")
        np.testing.assert_array_equal(votes, [[7, 7, 7], [-2, -2, 7], [-2, 7, -2]])
        chain = store.save_chain(pipeline, [{"step_idx": 1}], 1, "LinearSVC", "", "per_fold", folds, {})

        monkeypatch.setattr(LinearSVC, "fit", lambda *args, **kwargs: pytest.fail("Replay must not fit a classifier"))
        if route == "store":
            actual = store.replay_chain(chain, X[::-1])
        else:
            with BundleLoader(store.export_chain(chain, tmp_path / "model.n4a")) as loader:
                actual = loader.predict(X[::-1])

        np.testing.assert_array_equal(actual, np.array([7, 7, -2], dtype=votes[0].dtype), strict=True)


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

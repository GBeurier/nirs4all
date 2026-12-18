"""Overlapping validation folds must vote on class IDs before model selection."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
from sklearn.neighbors import KNeighborsClassifier

import nirs4all
from nirs4all.data import SpectroDataset


@pytest.mark.sklearn
def test_repeated_classification_selects_by_sample_vote(tmp_path: Path) -> None:
    """Averaging class numbers chooses one neighbour instead of three."""
    rng = np.random.default_rng(50)
    X = rng.normal(size=(30, 4))
    groups = np.r_[np.tile(np.arange(12), 2), np.tile(np.arange(12, 15), 2)]
    y = groups % 3
    data = SpectroDataset("repeated-classification")
    data.add_samples(X, {"partition": ["train"] * 24 + ["test"] * 6})
    data.add_targets(y)
    data.add_metadata(groups[:, None], headers=["specimen"])
    data.set_repetition("specimen")
    data.set_task_type("classification")

    # Split the 12 training specimens independently of the SDK's repetition
    # wrapper. Pool each row's held-out votes, breaking ties by lowest class ID.
    splitter = GroupShuffleSplit(n_splits=3, test_size=0.4, random_state=42)
    folds = list(splitter.split(X[:24], y[:24], groups[:24]))
    expected = {}
    scores = {}
    for k in (1, 3):
        votes: dict[int, list[int]] = defaultdict(list)
        for train, val in folds:
            model = KNeighborsClassifier(k).fit(X[train], y[train])
            for sample, label in zip(val, model.predict(X[val]), strict=True):
                votes[sample].append(label)
        expected[k] = {sample: np.bincount(labels).argmax() for sample, labels in votes.items()}
        scores[k] = balanced_accuracy_score(y[list(expected[k])], list(expected[k].values()))
    assert scores[3] > scores[1]

    pipeline = [
        ShuffleSplit(n_splits=3, test_size=0.4, random_state=42),
        {"_or_": [{"model": KNeighborsClassifier(k)} for k in (1, 3)]},
    ]
    archive = tmp_path / "winner.n4a"
    with nirs4all.run(pipeline, data, engine="dag-ml", verbose=0, workspace_path=tmp_path / "workspace") as result:
        rows = {(row["fold_id"], row["partition"]): row for row in result.predictions.to_dicts()}
        assert result.cv_best_score == pytest.approx(scores[3], abs=1e-14)
        for i, (train, val) in enumerate(folds):
            assert set(rows[str(i), "train"]["sample_indices"]) == set(train)
            assert set(rows[str(i), "val"]["sample_indices"]) == set(val)
        for fold in ("avg", "w_avg"):
            row = rows[fold, "val"]
            ids = row["sample_indices"]
            assert sorted(ids) == sorted(expected[3])
            labels = [expected[3][sample] for sample in ids]
            np.testing.assert_array_equal(row["y_true"], y[ids])
            np.testing.assert_array_equal(row["y_pred"], labels)
            metrics = row["scores"]["val"]
            assert metrics["accuracy"] == pytest.approx(accuracy_score(y[ids], labels), abs=1e-14)
            assert metrics["balanced_accuracy"] == pytest.approx(scores[3], abs=1e-14)
            assert metrics["f1"] == pytest.approx(f1_score(y[ids], labels, average="weighted"), abs=1e-14)

        refit = KNeighborsClassifier(3).fit(X[:24], y[:24])
        test = rows["final", "test"]
        ids = test["sample_indices"]
        assert sorted(ids) == list(range(24, 30))
        held_out = refit.predict(X[ids])
        np.testing.assert_array_equal(test["y_true"], y[ids])
        np.testing.assert_array_equal(test["y_pred"], held_out)
        assert result.final_score == pytest.approx(balanced_accuracy_score(y[ids], held_out), abs=1e-14)
        result.export(archive)

    fresh = rng.normal(size=(7, 4))
    replay = nirs4all.predict(archive, fresh, engine="dag-ml")
    np.testing.assert_array_equal(replay.values.ravel(), refit.predict(fresh))

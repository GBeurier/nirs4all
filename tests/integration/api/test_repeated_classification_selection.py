"""Overlapping validation folds average the class probabilities of a row before the choice of the model."""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit, RepeatedStratifiedKFold, ShuffleSplit, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

import nirs4all
from nirs4all import RunResult
from nirs4all.data import SpectroDataset


@pytest.mark.sklearn
@pytest.mark.parametrize("refit", [True, False])
def test_repeated_classification_selects_by_mean_probability(tmp_path: Path, refit: bool) -> None:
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
    # wrapper. Average each row's held-out probabilities, breaking ties by lowest class ID.
    splitter = GroupShuffleSplit(n_splits=3, test_size=0.4, random_state=42)
    folds = list(splitter.split(X[:24], y[:24], groups[:24]))
    expected = {}
    scores = {}
    for k in (1, 3):
        totals = np.zeros((24, 3))
        for train, val in folds:
            model = KNeighborsClassifier(k).fit(X[train], y[train])
            totals[np.ix_(val, model.classes_)] += model.predict_proba(X[val])
        expected[k] = {sample: totals[sample].round(9).argmax() for sample in np.flatnonzero(totals.any(axis=1))}
        scores[k] = balanced_accuracy_score(y[list(expected[k])], list(expected[k].values()))
    winner = max(scores, key=scores.__getitem__)
    assert scores[1] != scores[3]

    pipeline = [
        ShuffleSplit(n_splits=3, test_size=0.4, random_state=42),
        {"_or_": [{"model": KNeighborsClassifier(k)} for k in (1, 3)]},
    ]
    archive = tmp_path / "winner.n4a"
    result = nirs4all.run(pipeline, data, verbose=0, workspace_path=tmp_path / "workspace", refit=refit)
    assert isinstance(result, RunResult)
    with result:
        entries = result.predictions.to_dicts()
        assert result.cv_best_score == pytest.approx(scores[winner], abs=1e-14)
        for k in (1, 3):
            own = [r for r in entries if r["params"]["n_neighbors"] == k]
            rows = {(row["fold_id"], row["partition"]): row for row in own}
            assert len(rows) == len(own)
            assert (("final", "test") in rows) == (refit and k == winner)
            for i, (train, val) in enumerate(folds):
                if k == winner:  # The other candidates have validation rows only.
                    assert set(rows[f"fold{i}", "train"]["sample_indices"]) == set(train)
                assert set(rows[f"fold{i}", "val"]["sample_indices"]) == set(val)
            row = rows["avg", "val"]
            ids = row["sample_indices"]
            assert sorted(ids) == sorted(expected[k])
            labels = [expected[k][sample] for sample in ids]
            np.testing.assert_array_equal(row["y_true"], y[ids])
            np.testing.assert_array_equal(row["y_pred"], labels)
            metrics = row["scores"]["val"]
            assert metrics["accuracy"] == pytest.approx(accuracy_score(y[ids], labels), abs=1e-14)
            assert metrics["balanced_accuracy"] == pytest.approx(scores[k], abs=1e-14)

        if not refit:
            assert all(row["fold_id"] != "final" for row in entries)
            return
        fitted = KNeighborsClassifier(winner).fit(X[:24], y[:24])
        test, = [r for r in entries if r["fold_id"] == "final" and r["partition"] == "test"]
        ids = test["sample_indices"]
        assert sorted(ids) == list(range(24, 30))
        held_out = fitted.predict(X[ids])
        np.testing.assert_array_equal(test["y_true"], y[ids])
        np.testing.assert_array_equal(test["y_pred"], held_out)
        assert result.final_score == pytest.approx(balanced_accuracy_score(y[ids], held_out), abs=1e-14)
        result.export(archive)

    fresh = rng.normal(size=(7, 4))
    replay = nirs4all.predict(archive, fresh)
    np.testing.assert_array_equal(replay.values.ravel(), fitted.predict(fresh))


@pytest.mark.sklearn
def test_folds_average_probabilities_after_a_methods_step(tmp_path: Path) -> None:
    """The mean probabilities choose among classifiers behind an n4m transformer. 1.10.0 voted, and gave 0.396051."""
    rng = np.random.default_rng(11)
    y = rng.choice(3, size=130, p=(0.45, 0.3, 0.25))
    X = rng.normal(size=(130, 12))
    X[:, :3] += np.eye(3)[y] * 0.9
    X = X.astype(np.float32)
    data = SpectroDataset("votes")
    data.add_samples(X, {"partition": ["train"] * 90 + ["test"] * 40})
    data.add_targets(y)

    splitter, neighbours = ShuffleSplit(5, test_size=0.3, random_state=1), (1, 3, 5, 9)
    smooth = roles.Gaussian().fit_transform(X[:90])  # Each row is smoothed by itself, so the folds share the result.
    scores: dict[str, list[float]] = {"vote": [], "mean": []}
    for k in neighbours:
        votes, distributions = np.zeros((90, 3)), np.zeros((90, 3))
        for train, validation in splitter.split(X[:90]):
            fitted = KNeighborsClassifier(k).fit(smooth[train], y[train])
            votes[validation, fitted.predict(smooth[validation])] += 1
            distributions[validation] += fitted.predict_proba(smooth[validation])
        seen = np.flatnonzero(votes.sum(axis=1))
        for rule, totals in (("vote", votes), ("mean", distributions)):
            scores[rule].append(balanced_accuracy_score(y[seen], totals[seen].round(9).argmax(axis=1)))
    assert max(scores["vote"]) == pytest.approx(0.396051, abs=1e-6)
    assert max(scores["vote"]) != pytest.approx(max(scores["mean"]), abs=1e-3)

    pipeline = [roles.Gaussian(), splitter, {"_or_": [{"model": KNeighborsClassifier(k)} for k in neighbours]}]
    with nirs4all.run(pipeline, data, verbose=0, save_charts=False, workspace_path=tmp_path, random_state=0) as result:
        assert isinstance(result, RunResult)
        measured = [row["val_score"] for row in result.predictions.filter_predictions(partition="val", fold_id="avg")]
        assert sorted(measured) == pytest.approx(sorted(scores["mean"]), abs=1e-12)
        assert result.cv_best_score == pytest.approx(max(scores["mean"]), abs=1e-12)

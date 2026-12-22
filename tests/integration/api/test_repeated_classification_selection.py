"""Overlapping validation folds must vote on class IDs before model selection."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, RepeatedStratifiedKFold, ShuffleSplit, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

import nirs4all
from nirs4all.api.result import RunResult
from nirs4all.data import SpectroDataset


@pytest.mark.sklearn
@pytest.mark.parametrize("refit", [True, False])
def test_repeated_classification_selects_by_sample_vote(tmp_path: Path, refit: bool) -> None:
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
    result = nirs4all.run(pipeline, data, engine="dag-ml", verbose=0, workspace_path=tmp_path / "workspace", refit=refit)
    assert isinstance(result, RunResult)
    with result:
        entries = result.predictions.to_dicts()
        assert result.cv_best_score == pytest.approx(scores[3], abs=1e-14)
        assert result._dagml_selection_decision
        assert result._dagml_selection_decision["selected_candidate_id"] == "1"
        for k, variant in ((1, "variant:v0"), (3, "variant:base")):
            own = [r for r in entries if r["result_metadata"]["dagml_projection"]["variant_id"] == variant]
            rows = {(row["fold_id"], row["partition"]): row for row in own}
            assert len(rows) == len(own)
            assert (("final", "test") in rows) == (refit and k == 3)
            for i, (train, val) in enumerate(folds):
                assert set(rows[str(i), "train"]["sample_indices"]) == set(train)
                assert set(rows[str(i), "val"]["sample_indices"]) == set(val)
            for fold in ("avg", "w_avg"):
                row = rows[fold, "val"]
                ids = row["sample_indices"]
                assert sorted(ids) == sorted(expected[k])
                labels = [expected[k][sample] for sample in ids]
                np.testing.assert_array_equal(row["y_true"], y[ids])
                np.testing.assert_array_equal(row["y_pred"], labels)
                metrics = row["scores"]["val"]
                assert metrics["accuracy"] == pytest.approx(accuracy_score(y[ids], labels), abs=1e-14)
                assert metrics["balanced_accuracy"] == pytest.approx(scores[k], abs=1e-14)
                assert metrics["f1"] == pytest.approx(f1_score(y[ids], labels, average="weighted"), abs=1e-14)

        if not refit:
            assert not result._dagml_refit_artifacts
            assert all(row["fold_id"] != "final" for row in entries)
            return
        fitted = KNeighborsClassifier(3).fit(X[:24], y[:24])
        test, = [r for r in entries if r["fold_id"] == "final" and r["partition"] == "test"]
        ids = test["sample_indices"]
        assert sorted(ids) == list(range(24, 30))
        held_out = fitted.predict(X[ids])
        np.testing.assert_array_equal(test["y_true"], y[ids])
        np.testing.assert_array_equal(test["y_pred"], held_out)
        assert result.final_score == pytest.approx(balanced_accuracy_score(y[ids], held_out), abs=1e-14)
        result.export(archive)

    fresh = rng.normal(size=(7, 4))
    replay = nirs4all.predict(archive, fresh, engine="dag-ml")
    np.testing.assert_array_equal(replay.values.ravel(), fitted.predict(fresh))


def _validation_evidence(steps: list, splitter, X: np.ndarray, y: np.ndarray, workspace: Path) -> tuple[set[str], list[dict]]:
    """Nodes that sent validation probabilities, and the stored rows of the last model."""
    data = SpectroDataset("votes")
    data.add_samples(X, {"partition": ["train"] * 60 + ["test"] * 30})
    data.add_targets(y)
    result = nirs4all.run([splitter, *steps], data, engine="dag-ml", verbose=0, workspace_path=workspace, random_state=0, save_charts=False)
    assert isinstance(result, RunResult)
    with result:
        frames = [frame.get("result", frame) for frame in result._dagml_node_results or []]
        senders = {block["producer_node"] for frame in frames for block in frame.get("classification_probabilities") or ()
                   if block["partition"] == "validation"}
        rows = result.predictions.filter_predictions(load_arrays=True)
        last = steps[-1]["model"]
        return senders, [row for row in rows if type(last).__name__ in row["model_name"]]


@pytest.mark.sklearn
@pytest.mark.parametrize("stacked", [False, True])
def test_folds_that_repeat_samples_vote(tmp_path: Path, stacked: bool) -> None:
    """A mean of the fold probabilities would give another class for some samples."""
    rng = np.random.default_rng(0)
    y = rng.choice(3, size=90, p=(0.45, 0.3, 0.25))
    X = rng.normal(size=(90, 12))
    X[:, :3] += np.eye(3)[y] * 0.9
    steps: list = [{"model": LogisticRegression(max_iter=500)}]
    if stacked:
        members = [[{"model": LogisticRegression(max_iter=500)}], [{"model": KNeighborsClassifier(5)}]]
        steps = [{"branch": members}, {"merge": "predictions"}, {"model": LogisticRegression(max_iter=500, C=0.3)}]

    repeated = RepeatedStratifiedKFold(n_splits=3, n_repeats=4, random_state=0)
    senders, rows = _validation_evidence(steps, repeated, X, y, tmp_path / "repeated")
    assert not senders
    votes = np.zeros((60, 3))
    if stacked:
        for row in rows:
            if row["partition"] == "val" and str(row["fold_id"]).isdigit():
                votes[row["sample_indices"], np.asarray(row["y_pred"], dtype=int).ravel()] += 1
    else:
        for train, validation in repeated.split(X[:60], y[:60]):
            fitted = LogisticRegression(max_iter=500).fit(X[train], y[train])
            votes[validation, fitted.predict(X[validation])] += 1
    assert (votes.sum(axis=1) == 4).all()
    average, = [row for row in rows if row["fold_id"] == "avg" and row["partition"] == "val"]
    np.testing.assert_array_equal(np.ravel(average["y_pred"]), votes.argmax(axis=1)[average["sample_indices"]])
    assert average["val_score"] == pytest.approx(balanced_accuracy_score(y[:60], votes.argmax(axis=1)), abs=1e-14)

    senders, rows = _validation_evidence(steps, StratifiedKFold(3), X, y, tmp_path / "plain")
    assert senders
    validated = [row for row in rows if row["partition"] == "val" and str(row["fold_id"]).isdigit()]
    assert len(validated) == 3
    assert all(np.shape(row["y_proba"]) == (len(row["sample_indices"]), 3) for row in validated)


@pytest.mark.sklearn
def test_folds_vote_after_a_methods_step(tmp_path: Path) -> None:
    """The votes choose among scikit-learn classifiers behind an n4m transformer. 1.10.0 gives 0.396051."""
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
            scores[rule].append(balanced_accuracy_score(y[seen], totals[seen].argmax(axis=1)))
    assert max(scores["vote"]) == pytest.approx(0.396051, abs=1e-6)
    assert max(scores["vote"]) != pytest.approx(max(scores["mean"]), abs=1e-3)

    pipeline = [roles.Gaussian(), splitter, {"_or_": [{"model": KNeighborsClassifier(k)} for k in neighbours]}]
    with nirs4all.run(pipeline, data, verbose=0, save_charts=False, workspace_path=tmp_path, random_state=0) as result:
        assert isinstance(result, RunResult)
        measured = [row["val_score"] for row in result.predictions.filter_predictions(partition="val", fold_id="avg")]
        assert sorted(measured) == pytest.approx(sorted(scores["vote"]), abs=1e-12)
        assert result.cv_best_score == pytest.approx(max(scores["vote"]), abs=1e-12)

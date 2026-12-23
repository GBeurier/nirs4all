"""Class of a specimen that was scanned several times: the vote of its scans, or their mean probability."""

import json
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, ShuffleSplit
from sklearn.neighbors import KNeighborsClassifier

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.visualization.reports import TabReportManager

TRAIN, TEST = slice(0, 88), slice(88, 120)
PLANT = np.repeat(np.arange(30), 4)
_RNG = np.random.default_rng(5)
CLASS = np.r_[_RNG.permutation(np.arange(22) % 3), _RNG.permutation(np.arange(8) % 3)][PLANT]
X = _RNG.normal(size=(120, 8))
X[:, :3] += np.eye(3)[CLASS]


def _dataset(method: str | None) -> SpectroDataset:
    data = SpectroDataset("plants")
    for partition, rows in (("train", TRAIN), ("test", TEST)):
        data.add_samples(X[rows], {"partition": partition})
        data.add_targets(CLASS[rows])
        data.add_metadata(np.array([f"p{plant:02d}" for plant in PLANT[rows]], dtype=object).reshape(-1, 1), headers=["plant"])
    data.set_repetition("plant")
    data.set_aggregate("plant")
    if method:
        data.set_aggregate_method(method)
    return data


def _scores_by_hand(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    plants = np.unique(PLANT[TEST])
    truth = [CLASS[PLANT == plant][0] for plant in plants]
    scans = [PLANT[TEST] == plant for plant in plants]
    return {
        "vote": balanced_accuracy_score(truth, [np.bincount(labels[rows].astype(int)).argmax() for rows in scans]),
        "mean": balanced_accuracy_score(truth, [probabilities[rows].mean(axis=0).argmax() for rows in scans]),
    }


# The scores of nirs4all 1.10.0 on this recipe, for fold 0 and for the final model.
@pytest.mark.parametrize(("method", "rule", "published"), [
    (None, "vote", {"0": 0.833333, "final": 0.777778}),
    ("mean", "vote", {"0": 0.833333, "final": 0.777778}),
    ("vote", "mean", {"0": 0.5, "final": 1.0}),
])
def test_scikit_learn_classifier(tmp_path: Path, method: str | None, rule: str, published: dict[str, float]) -> None:
    model, spectra = KNeighborsClassifier(3), X.astype(np.float32)
    folds = {"0": next(GroupKFold(3).split(spectra[TRAIN], CLASS[TRAIN], PLANT[TRAIN]))[0], "final": np.arange(88)}
    expected = {}
    for fold, rows in folds.items():
        model.fit(spectra[rows], CLASS[rows])
        expected[fold] = _scores_by_hand(model.predict(spectra[TEST]), model.predict_proba(spectra[TEST]))
        assert expected[fold]["vote"] != expected[fold]["mean"]
        assert expected[fold][rule] == pytest.approx(published[fold], abs=1e-6)

    with nirs4all.run([GroupKFold(3), {"model": model}], _dataset(method), verbose=0, save_charts=False, workspace_path=tmp_path) as result:
        for predictions in (result.predictions, Predictions.from_workspace(tmp_path)):
            top = predictions.top(10, rank_metric="balanced_accuracy", rank_partition="test", by_repetition="plant")
            rows = predictions.filter_predictions(partition="test", load_arrays=True)
            for fold in folds:
                assert next(row for row in top if row["fold_id"] == fold)["test_score"] == pytest.approx(expected[fold][rule])
                assert next(row for row in rows if row["fold_id"] == fold)["y_proba"].shape == (32, 3)
                twin = next(row for row in rows if row["fold_id"] == f"{fold}_agg")
                scores = twin["scores"] if isinstance(twin["scores"], dict) else json.loads(twin["scores"])
                assert scores["test"]["balanced_accuracy"] == pytest.approx(expected[fold][rule])
            final = next(row for row in rows if row["fold_id"] == "final")
            report = TabReportManager.generate_per_model_summary(
                [final], ascending=False, metric="balanced_accuracy", aggregate="plant", predictions=predictions,
            )
            assert f"{expected['final'][rule]:.4f}" in str(report)


@pytest.mark.parametrize("method", [None, "vote"])
def test_methods_classifier_votes(tmp_path: Path, method: str | None) -> None:
    """1.10.0 gives 0.833333 for the final model with both settings."""
    recipe = [GroupKFold(3), {"model": roles.PLSLogistic(n_components=3)}]
    with nirs4all.run(recipe, _dataset(method), verbose=0, save_charts=False, workspace_path=tmp_path) as result:
        for predictions in (result.predictions, Predictions.from_workspace(tmp_path)):
            top = predictions.top(10, rank_metric="balanced_accuracy", rank_partition="test", by_repetition="plant")
            for row in predictions.filter_predictions(partition="test", load_arrays=True):
                if row["fold_id"].endswith("_agg"):
                    continue
                expected = _scores_by_hand(np.ravel(row["y_pred"]), row["y_proba"])["vote"]
                assert next(item for item in top if item["fold_id"] == row["fold_id"])["test_score"] == pytest.approx(expected)
                if row["fold_id"] == "final":
                    assert expected == pytest.approx(0.833333, abs=1e-6)


def test_repeated_folds_keep_the_probabilities_of_each_fold(tmp_path: Path) -> None:
    """Folds that share samples vote on "avg" and "w_avg" of the validation. All other rows average the scans, as in 1.10.0."""
    model, spectra, splitter = KNeighborsClassifier(3), X.astype(np.float32), ShuffleSplit(3, test_size=0.4, random_state=0)
    expected, votes = {}, np.zeros((88, 3))
    for fold, (train, held_out) in enumerate(splitter.split(np.arange(22))):
        model.fit(*(values[np.isin(PLANT, train)] for values in (spectra, CLASS)))
        for partition, rows in (("train", np.isin(PLANT, train)), ("val", np.isin(PLANT, held_out)), ("test", PLANT >= 22)):
            expected[partition, str(fold)] = np.flatnonzero(rows), model.predict_proba(spectra[rows])
        rows = np.flatnonzero(np.isin(PLANT, held_out))
        votes[rows, model.predict(spectra[rows])] += 1
    model.fit(spectra[TRAIN], CLASS[TRAIN])
    expected["test", "final"] = np.arange(88, 120), model.predict_proba(spectra[TEST])
    seen = np.flatnonzero(votes.sum(axis=1))

    # The scores of nirs4all 1.10.0 by plant. The votes of the scans give 0.777778 for the final model.
    published = {
        ("val", "0"): 0.733333, ("val", "1"): 0.5, ("val", "2"): 0.611111,
        ("test", "0"): 0.5, ("test", "1"): 0.722222, ("test", "2"): 0.611111, ("test", "final"): 1.0,
    }
    with nirs4all.run([splitter, {"model": KNeighborsClassifier(3)}], _dataset("vote"), verbose=0, save_charts=False, workspace_path=tmp_path) as result:
        for predictions in (result.predictions, Predictions.from_workspace(tmp_path)):
            stored = {(row["partition"], row["fold_id"]): row for row in predictions.filter_predictions(load_arrays=True)}
            for key, (rows, probabilities) in expected.items():
                order = np.argsort(stored[key]["sample_indices"])
                np.testing.assert_array_equal(np.asarray(stored[key]["sample_indices"])[order], rows)
                np.testing.assert_allclose(stored[key]["y_proba"][order], probabilities, atol=1e-12)
            for (partition, fold), score in published.items():
                rows, probabilities = expected[partition, fold]
                plants = np.unique(PLANT[rows])
                truth = [CLASS[PLANT == plant][0] for plant in plants]
                by_hand = balanced_accuracy_score(truth, [probabilities[PLANT[rows] == plant].mean(axis=0).argmax() for plant in plants])
                assert by_hand == pytest.approx(score, abs=1e-6)
                assert stored[partition, f"{fold}_agg"][f"{partition}_score"] == pytest.approx(by_hand)
            for fold in ("avg", "w_avg"):
                row = stored["val", fold]
                order = np.argsort(row["sample_indices"])
                np.testing.assert_array_equal(np.asarray(row["sample_indices"])[order], seen)
                np.testing.assert_array_equal(np.ravel(row["y_pred"])[order], votes[seen].argmax(axis=1))
                assert np.size(row["y_proba"]) == 0
                assert row["val_score"] == pytest.approx(balanced_accuracy_score(CLASS[seen], votes[seen].argmax(axis=1)))
                assert stored["val", f"{fold}_agg"]["val_score"] == pytest.approx(0.333333, abs=1e-6)


def test_the_median_of_class_labels_is_their_vote(tmp_path: Path) -> None:
    """The run keeps its scores. In 1.10.0 a tie between classes 0 and 1 became 0.5, which is no class."""
    recipe = [GroupKFold(3), KNeighborsClassifier(3)]
    with nirs4all.run(recipe, _dataset("mean"), workspace_path=tmp_path / "mean", refit=True, verbose=0, save_charts=False) as result:
        expected = result.predictions.to_dicts()
    with (
        pytest.warns(UserWarning, match="Class labels have no median"),
        nirs4all.run(recipe, _dataset("median"), workspace_path=tmp_path / "median", refit=True, verbose=0, save_charts=False) as result,
    ):
        rows = result.predictions.to_dicts()
    assert any(row["fold_id"] == "final_agg" for row in rows)
    for row, vote in zip(rows, expected, strict=True):
        assert (row["fold_id"], row["partition"]) == (vote["fold_id"], vote["partition"])
        np.testing.assert_array_equal(row["y_pred"], vote["y_pred"])
        assert row["scores"] == vote["scores"]

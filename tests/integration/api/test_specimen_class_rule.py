"""Class of a specimen that was scanned several times: the vote of its scans, or their mean probability."""

import json
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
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

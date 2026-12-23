"""Datasets with several scans for each specimen, trained without cross-validation."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, root_mean_squared_error
from sklearn.neighbors import KNeighborsClassifier

import nirs4all
from nirs4all.data import SpectroDataset

SPECIMEN = np.repeat(np.arange(16), 2)
TRAIN, TEST = slice(0, 24), slice(24, 32)
_RNG = np.random.default_rng(0)
X = _RNG.normal(size=(32, 5))
VALUE = X[::2, 0][SPECIMEN]


def _dataset(target: np.ndarray, task: str, repetition: bool) -> SpectroDataset:
    data = SpectroDataset("scans")
    for partition, rows in (("train", TRAIN), ("test", TEST)):
        data.add_samples(X[rows], {"partition": partition})
        data.add_targets(target[rows])
        data.add_metadata(np.array([f"s{item:02d}" for item in SPECIMEN[rows]], dtype=object).reshape(-1, 1), headers=["specimen"])
    data.set_task_type(task)
    if repetition:
        data.set_repetition("specimen")
    data.set_aggregate("specimen")
    return data


@pytest.mark.parametrize("repetition", [True, False], ids=["repetition", "aggregate"])
@pytest.mark.parametrize("target", [VALUE, np.round(10 * VALUE)], ids=["real", "whole-number"])
def test_a_regression_reports_its_test_error(tmp_path: Path, target: np.ndarray, repetition: bool) -> None:
    """The scores of a run without folds hold class metrics, which the means of the specimens do not have."""
    predicted = Ridge().fit(X[TRAIN], target[TRAIN]).predict(X[TEST])
    with nirs4all.run([Ridge()], _dataset(target, "regression", repetition), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        assert result.final_score == pytest.approx(root_mean_squared_error(target[TEST], predicted), rel=1e-5)
        assert sorted(row["partition"] for row in result.predictions.iter_entries()) == ["test", "train", "val"]
        (specimens,) = result.predictions.top(1, rank_partition="test", rank_metric="rmse", by_repetition="specimen")
    means = predicted.reshape(-1, 2).mean(axis=1)
    np.testing.assert_allclose(np.ravel(specimens["y_pred"]), means, rtol=1e-5)
    assert specimens["rank_score"] == pytest.approx(root_mean_squared_error(target[TEST][::2], means), rel=1e-5)


def test_a_classifier_reports_its_test_accuracy(tmp_path: Path) -> None:
    target = (VALUE > 0).astype(int)
    predicted = KNeighborsClassifier(3).fit(X[TRAIN], target[TRAIN]).predict(X[TEST])
    data = _dataset(target, "binary_classification", True)
    with nirs4all.run([KNeighborsClassifier(3)], data, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        assert sorted(row["partition"] for row in result.predictions.iter_entries()) == ["test", "train", "val"]
        assert result.best["scores"]["test"]["accuracy"] == accuracy_score(target[TEST], predicted)

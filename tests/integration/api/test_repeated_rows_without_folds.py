"""Datasets with several scans for each specimen, trained without cross-validation."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, root_mean_squared_error
from sklearn.neighbors import KNeighborsClassifier

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import lines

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
        assert result.best.score_on("scan").score(partition="test") == pytest.approx(root_mean_squared_error(target[TEST], predicted), rel=1e-5)
        specimens = result.best.predictions("test").average_scans()
    means = predicted.reshape(-1, 2).mean(axis=1)
    np.testing.assert_allclose(specimens.predicted, means, rtol=1e-5)
    assert specimens.score("rmse") == pytest.approx(root_mean_squared_error(target[TEST][::2], means), rel=1e-5)


def test_a_classifier_reports_its_test_accuracy(tmp_path: Path) -> None:
    target = (VALUE > 0).astype(int)
    predicted = KNeighborsClassifier(3).fit(X[TRAIN], target[TRAIN]).predict(X[TEST])
    data = _dataset(target, "binary_classification", True)
    with nirs4all.run([KNeighborsClassifier(3)], data, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        assert result.best.score_on("scan").score("test.accuracy") == accuracy_score(target[TEST], predicted)
        assert {row["partition"] for row in lines(result, fold="refit")} == {"train", "test"}

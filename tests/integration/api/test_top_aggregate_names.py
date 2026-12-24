"""``top(aggregate=...)`` scores one value for each specimen, as ``by_repetition`` does."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset

SPECIMENS, SCANS, TRAIN_ROWS = 14, 3, 30


@pytest.fixture(scope="module")
def scans(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    specimen = np.repeat([f"s{index:02d}" for index in range(SPECIMENS)], SCANS).astype(object)
    x = np.repeat(rng.normal(size=(SPECIMENS, 5)), SCANS, axis=0) + 0.6 * rng.normal(size=(SPECIMENS * SCANS, 5))
    y = np.repeat(rng.normal(size=SPECIMENS), SCANS)
    dataset = SpectroDataset("scans")
    for part, rows in (("train", slice(0, TRAIN_ROWS)), ("test", slice(TRAIN_ROWS, None))):
        dataset.add_samples(x[rows], {"partition": part})
        dataset.add_targets(y[rows])
    dataset.add_metadata(specimen[:, None], headers=["sid"])
    dataset.set_repetition("sid")
    result = nirs4all.run([KFold(3), {"model": Ridge()}], dataset, engine="dag-ml", verbose=0, save_charts=False,
                          workspace_path=tmp_path_factory.mktemp("top"), random_state=0)
    prediction = Ridge().fit(x[:TRAIN_ROWS], y[:TRAIN_ROWS]).predict(x[TRAIN_ROWS:])
    return result, y[TRAIN_ROWS:].reshape(-1, SCANS), prediction.reshape(-1, SCANS)


def _top(result: Any, **options: Any) -> Any:
    return result.top(1, score_scope="refit", display_metrics=["rmse"], **options)[0]


def _rmse(truth: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.sqrt(np.mean((truth - prediction) ** 2)))


@pytest.mark.parametrize("method", ["mean", "median"])
def test_top_aggregate_scores_specimens(scans: tuple[Any, np.ndarray, np.ndarray], method: str) -> None:
    result, truth, prediction = scans
    reduce = getattr(np, method)
    expected = _rmse(reduce(truth, axis=1), reduce(prediction, axis=1))
    assert abs(expected - _rmse(truth, prediction)) > 1e-3
    top = _top(result, aggregate="sid", aggregate_method=method)
    assert len(np.ravel(top["y_pred"])) == len(truth)
    assert top["rmse"] == pytest.approx(expected, abs=1e-6)


def test_top_without_aggregation_scores_scans(scans: tuple[Any, np.ndarray, np.ndarray]) -> None:
    result, truth, prediction = scans
    for options in ({}, {"aggregate": None}, {"aggregate": False}):
        assert _top(result, **options)["rmse"] == pytest.approx(_rmse(truth, prediction), abs=1e-6)


def test_top_warns_about_an_unknown_aggregation_column(scans: tuple[Any, np.ndarray, np.ndarray]) -> None:
    with pytest.warns(UserWarning, match="'nothing' not found"):
        _top(scans[0], aggregate="nothing")


def test_by_repetition_uses_the_method_of_the_dataset(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(42, 5)), np.repeat(rng.normal(size=14), 3)
    dataset = SpectroDataset("median")
    dataset.add_samples(x, {"partition": "train"})
    dataset.add_targets(y)
    dataset.add_metadata(np.repeat([f"s{index:02d}" for index in range(14)], 3).astype(object)[:, None], headers=["sid"])
    dataset.set_repetition("sid")
    dataset.set_aggregate("sid")
    dataset.set_aggregate_method("median")
    with nirs4all.run([KFold(3), {"model": Ridge()}], dataset, workspace_path=tmp_path, verbose=0, save_charts=False) as result:
        declared, = result.predictions.filter_predictions(partition="val", fold_id="0_agg")
        rmse = {
            method: next(row["rmse"] for row in result.top(3, score_scope="folds", by_repetition="sid", display_metrics=["rmse"],
                                                           display_partition="val", repetition_method=method) if str(row["fold_id"]) == "0")
            for method in (None, "median", "mean")
        }
    assert rmse[None] == rmse["median"] == pytest.approx(declared["val_score"], abs=1e-6)
    assert abs(rmse["mean"] - rmse[None]) > 1e-3


def _named_scans(names: np.ndarray) -> tuple[SpectroDataset, np.ndarray, np.ndarray]:
    """24 scans with these names, their targets and the out-of-fold predictions of scikit-learn."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(24, 5))
    y = x[:, 0] * 3 + rng.normal(size=24)
    dataset = SpectroDataset("names")
    dataset.add_samples(x, {"partition": "train"})
    dataset.add_targets(y)
    dataset.add_metadata(names.reshape(-1, 1), headers=["sid"])
    predicted = np.empty(24)
    for train, validation in KFold(3).split(x):
        predicted[validation] = Ridge().fit(x[train], y[train]).predict(x[validation])
    return dataset, y, predicted


@pytest.mark.parametrize("empty", [[], [3, 8]], ids=["all names", "two empty names"])
def test_aggregate_puts_the_empty_names_in_one_group(empty: list[int]) -> None:
    names = np.array([f"s{index // 2:02d}" for index in range(24)], dtype=object)
    names[empty] = None
    dataset, y, predicted = _named_scans(names)
    dataset.set_aggregate("sid")
    result = nirs4all.run([KFold(3), Ridge()], dataset, verbose=0, save_artifacts=False, save_charts=False)
    assert result.cv_best_score == pytest.approx(_rmse(y, predicted), abs=1e-6)
    groups = [[row for row in range(24) if names[row] == name] for name in dict.fromkeys(names)]
    row, = [row for row in result.predictions.filter_predictions(partition="val") if row["fold_id"] == "avg_agg"]
    expected = _rmse(np.array([y[rows].mean() for rows in groups]), np.array([predicted[rows].mean() for rows in groups]))
    assert row["val_score"] == pytest.approx(expected, abs=1e-6)


def test_the_workspace_stores_numpy_numbers_as_names(tmp_path: Path) -> None:
    names = np.empty(24, dtype=object)
    names[:] = list(np.arange(24) // 2 + 1)
    assert isinstance(names[0], np.int64)
    dataset, y, predicted = _named_scans(names)
    dataset.set_repetition("sid")
    result = nirs4all.run([KFold(3), Ridge()], dataset, verbose=0, workspace_path=tmp_path, save_charts=False)
    assert result.cv_best_score == pytest.approx(_rmse(y, predicted), abs=1e-6)

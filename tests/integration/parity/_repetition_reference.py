"""Independent direct fits on the disjoint E04 calibration and test scans."""

from pathlib import Path
from typing import Any

import numpy as np
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit

from tests._historical_snv import HistoricalSNV

from ._datasets import dataset_path


def _specimens(partition: str, dtype: type, folder: Path | None = None) -> tuple[set[str], np.ndarray, np.ndarray]:
    historical = folder is not None  # Its repetitions have different targets. The first one is the target of the specimen.
    folder = folder or Path(dataset_path("aggregate_mean"))
    labels = np.loadtxt(folder / f"M{partition}.csv", delimiter=";", dtype=str, skiprows=1)[:, 0]
    spectra = np.loadtxt(folder / f"X{partition}.csv", delimiter=";", dtype=dtype, skiprows=1)
    targets = np.loadtxt(folder / f"Y{partition}.csv", delimiter=";", dtype=dtype, skiprows=1)
    names = list(dict.fromkeys(labels))
    rows = np.stack([np.flatnonzero(labels == label) for label in names])
    assert rows.shape[1] == 3 and (historical or np.all(np.ptp(targets[rows], axis=1) == 0))
    return set(names), spectra[rows].reshape(len(names), -1), targets[rows[:, 0]]


def each_scan_cv_score(folder: Path) -> float:
    """Score SNV on each of the three scans and PLS on the joined row, on the training file of ``folder``."""
    _, x, y = _specimens("cal", np.float64, folder)
    blocks = [(scan - scan.mean(axis=1, keepdims=True)) / scan.std(axis=1, keepdims=True) for scan in np.split(x, 3, axis=1)]
    features = np.hstack(blocks)
    estimates: dict[int, list[float]] = {}
    for train, validation in ShuffleSplit(3, random_state=42).split(x):
        for index, value in zip(validation, PLSRegression(n_components=10).fit(features[train], y[train]).predict(features[validation]).ravel(), strict=True):
            estimates.setdefault(int(index), []).append(float(value))
    return float(np.sqrt(np.mean([(y[index] - np.mean(values)) ** 2 for index, values in estimates.items()])))


def assert_repetition_holdout(result: Any, *, profile: str) -> None:
    """Check the current run's held-out points and scores."""
    final, = result.predictions.filter_predictions(partition="test", fold_id="final")
    assert_repetition_measurement(
        result.cv_best_score, final, (result.best_score, result.best_rmse, result.best_r2), profile=profile,
    )


def assert_repetition_measurement(
    cv_score: float,
    final: dict[str, Any],
    scores: tuple[float, float, float],
    *,
    profile: str,
) -> None:
    """Check the reported scope against the direct sklearn fit.

    Public SNV acts on each scan when the scans are sources (``each_scan``), and on
    the full row when they are processings (``joined``). Historically the sources
    profile normalized only the first block and the processing profile fed
    raw values to both candidates. The historical executor also stored its
    spectra and targets as float32; the current run keeps the float64 source values.
    """
    current = profile in {"joined", "each_scan"}
    dtype = np.float64 if current else np.float32
    calibration, x, y = _specimens("cal", dtype)
    test, x_test, y_test = _specimens("val", dtype)
    assert calibration.isdisjoint(test) and (len(y), len(y_test)) == (16, 4)

    def predict(train: np.ndarray, query: np.ndarray) -> np.ndarray:
        features, inputs = x[train], query
        if profile == "each_scan":
            blocks = [[roles.SNV().fit_transform(scan) for scan in np.split(rows, 3, axis=1)] for rows in (features, inputs)]
            features, inputs = (np.hstack(scans) for scans in blocks)
        elif profile != "historical_raw":
            width = x.shape[1] // 3 if profile == "historical_first_scan" else x.shape[1]
            transform = (roles.SNV() if profile == "joined" else HistoricalSNV()).fit(features[:, :width])
            features = np.hstack((transform.transform(features[:, :width]), features[:, width:]))
            inputs = np.hstack((transform.transform(inputs[:, :width]), inputs[:, width:]))
        return PLSRegression(n_components=10).fit(features, y[train]).predict(inputs).ravel()

    estimates: dict[int, list[float]] = {}
    for train, validation in ShuffleSplit(3, random_state=42).split(x):
        for index, value in zip(validation, predict(train, x[validation]), strict=True):
            estimates.setdefault(int(index), []).append(float(value))
    assert len(estimates) == 5 and len(estimates[1]) == 2
    expected = [np.mean(values) for values in estimates.values()]
    errors = y[list(estimates)] - expected
    if not current:
        errors = np.array([float(y[i]) - value for i, values in estimates.items() for value in values])
    score = np.sqrt(np.mean(errors ** 2))
    np.testing.assert_allclose(cv_score, score, rtol=0, atol=1e-8)
    np.testing.assert_array_equal(final["sample_indices"], np.arange(len(y), len(y) + len(y_test)))
    np.testing.assert_array_equal(np.ravel(final["y_true"]), y_test)
    predicted = predict(np.arange(len(y)), x_test)
    np.testing.assert_allclose(np.ravel(final["y_pred"]), predicted, rtol=0, atol=1e-8)
    residuals = np.square(y_test - predicted)
    rmse = np.sqrt(np.mean(residuals))
    r2 = 1 - residuals.sum() / np.square(y_test.astype(float) - y_test.astype(float).mean()).sum()
    np.testing.assert_allclose(scores, [rmse, rmse, r2], rtol=0, atol=1e-8)

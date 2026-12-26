"""SPXY chooses on the spectra as they are at its place in the recipe, and each fit has the training rows only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from n4m.model_selection.splitters import SPXY as ProceduralSPXY
from n4m.roles import SNV, SPXY
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler

import nirs4all


def _spxy_reference(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Choose calibration rows by joint Euclidean maximin distance in NumPy."""
    dx = np.linalg.norm(x[:, None] - x[None, :], axis=2)
    dy = np.abs(y[:, None] - y[None, :])
    distance = dx / dx.max() + dy / dy.max()
    train = list(np.unravel_index(distance.argmax(), distance.shape))
    available = np.ones(len(x), dtype=bool)
    available[train] = False
    while len(train) < len(x) - int(np.ceil(0.3 * len(x))):
        remaining = np.flatnonzero(available)
        next_row = remaining[distance[np.ix_(train, remaining)].min(axis=0).argmax()]
        train.append(next_row)
        available[next_row] = False
    return np.asarray(train), np.flatnonzero(available)


@pytest.mark.parametrize("procedural", [False, True], ids=["role", "procedural"])
@pytest.mark.parametrize("position", ["before-scaler", "after-scaler", "between-snv-and-scaler"])
def test_spxy_chooses_at_its_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, position: str, procedural: bool) -> None:
    x = np.random.default_rng(42).standard_normal((29, 7)).astype(np.float32)
    y = x[:, 0] + x[:, 3] ** 2
    dataset = (x, y, {"train": 24})
    calibration, test = np.arange(24), np.arange(24, 29)

    split = ProceduralSPXY(test_size=0.3) if procedural else SPXY(test_size=0.3)
    matrix = x.astype(np.float64)
    if position == "between-snv-and-scaler":
        steps = [SNV(), split, StandardScaler()]
        features = (matrix - matrix.mean(axis=1, keepdims=True)) / matrix.std(axis=1, keepdims=True)
    elif position == "after-scaler":
        steps = [StandardScaler(), split]
        features = matrix
    else:
        steps = [split, StandardScaler()]
        features = matrix
    calibration_scaled = StandardScaler().fit_transform(features[calibration])
    geometry = calibration_scaled if position == "after-scaler" else features[calibration]
    misplaced = features[calibration] if position == "after-scaler" else calibration_scaled
    train, valid = _spxy_reference(geometry, y[calibration].astype(np.float64))
    _, wrong_valid = _spxy_reference(misplaced, y[calibration].astype(np.float64))
    assert set(valid) != set(wrong_valid)
    if position == "between-snv-and-scaler":
        _, raw_valid = _spxy_reference(matrix[calibration], y[calibration].astype(np.float64))
        assert set(valid) != set(raw_valid)

    fold_scaler = StandardScaler().fit(features[train])
    fold_x = fold_scaler.transform(features[train])
    assert not np.allclose(fold_x, calibration_scaled[train])
    fold_model = PLSRegression(2).fit(fold_x, y[train])
    expected_validation = fold_model.predict(fold_scaler.transform(features[valid]))
    refit_scaler = StandardScaler().fit(features[calibration])
    refit_model = PLSRegression(2).fit(calibration_scaled, y[calibration])
    expected_test = refit_model.predict(refit_scaler.transform(features[test]))

    fitted_cohorts: list[tuple[np.ndarray, np.ndarray]] = []
    fit = PLSRegression.fit

    def track_fit(model: PLSRegression, fit_x: np.ndarray, fit_y: np.ndarray) -> PLSRegression:
        fitted_cohorts.append((np.asarray(fit_x).copy(), np.asarray(fit_y).ravel().copy()))
        return fit(model, fit_x, fit_y)

    monkeypatch.setattr(PLSRegression, "fit", track_fit)
    result = nirs4all.run(
        [*steps, PLSRegression(2)], dataset,
        workspace_path=tmp_path / "project", save_charts=False, verbose=0,
    )
    assert isinstance(result, nirs4all.RunResult)
    with result:
        (cv_x, cv_y), (refit_x, refit_y) = fitted_cohorts
        np.testing.assert_array_equal(cv_y, y[train])
        np.testing.assert_allclose(cv_x, fold_x, atol=1e-6)
        np.testing.assert_array_equal(refit_y, y[calibration])
        np.testing.assert_allclose(refit_x, calibration_scaled, atol=1e-6)
        (row,) = result.predictions.filter_predictions(partition="val", fold_id="fold0")
        np.testing.assert_array_equal(np.sort(row["sample_indices"]), valid)
        order = np.argsort(row["sample_indices"])
        np.testing.assert_allclose(np.ravel(row["y_pred"])[order], np.ravel(expected_validation), atol=1e-6)
        archive = result.export(tmp_path / "model.n4a")

    order = np.array([3, 0, 4, 1, 2])
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[test[order]]).y_pred), np.ravel(expected_test)[order], atol=1e-6)

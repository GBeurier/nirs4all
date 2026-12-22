"""Axis of the augmenters of one step, against NumPy."""

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge

import nirs4all

AXIS = np.linspace(1100, 2280, 60)
SPECTRA = 0.5 + 0.3 * np.exp(-(((AXIS - 1700) / 120) ** 2)) + np.linspace(0, 0.2, 24)[:, None]
TARGETS = np.arange(24) + 0.25


def _generated(tmp_path, monkeypatch, **step) -> tuple[np.ndarray, np.ndarray]:
    """Rows that the step adds to the training set, and the original row of each."""
    np.savetxt(tmp_path / "x.csv", SPECTRA, delimiter=";", header=";".join(f"{value:.6f}" for value in AXIS), comments="", fmt="%.9f")
    np.savetxt(tmp_path / "y.csv", TARGETS, header="y", comments="", fmt="%.6f")
    config = {"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), "global_params": {"header_unit": "nm"}}
    fits = []
    fit = Ridge.fit
    monkeypatch.setattr(Ridge, "fit", lambda model, X, y, **options: (fits.append((np.array(X), np.ravel(y))), fit(model, X, y, **options))[1])
    with nirs4all.run([{"sample_augmentation": step}, {"model": Ridge()}], config, verbose=0, save_charts=False):
        pass
    monkeypatch.undo()
    rows, targets = max(fits, key=lambda item: len(item[0]))
    return rows[24:], np.round(targets[24:] - 0.25).astype(int)


@pytest.mark.parametrize("noise_first", [True, False])
def test_drift_uses_nm_beside_an_augmenter_without_an_axis(tmp_path, monkeypatch, noise_first) -> None:
    drift, noise = roles.LinearDrift(seed=3), roles.GaussianNoise(seed=9)
    rows, origins = _generated(tmp_path, monkeypatch, transformers=[noise, drift] if noise_first else [drift, noise], selection="all", count=2)
    assert len(rows) == 48
    drifted = slice(24, None) if noise_first else slice(None, 24)
    rng = [np.random.default_rng(3 + row) for row in range(24)]
    expected = [spectrum + draw.uniform(-0.05, 0.05) + draw.uniform(-0.01, 0.01) * (AXIS - AXIS.mean()) for spectrum, draw in zip(SPECTRA, rng, strict=True)]
    np.testing.assert_array_equal(origins[drifted], np.arange(24))
    np.testing.assert_allclose(rows[drifted], expected, rtol=0, atol=2e-6)


def test_temperature_runs_after_an_augmenter_without_an_axis(tmp_path, monkeypatch) -> None:
    temperature = roles.Temperature(temperature_delta=10.0, seed=1)
    alone, _ = _generated(tmp_path, monkeypatch, transformers=[temperature], count=1)
    beside, _ = _generated(tmp_path, monkeypatch, transformers=[roles.GaussianNoise(seed=9), temperature], selection="all", count=2)
    np.testing.assert_array_equal(beside[24:], alone)

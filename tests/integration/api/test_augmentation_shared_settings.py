"""Axis and shared draws of the augmenters of one step, against NumPy."""

import numpy as np
import pytest
from n4m import roles
from sklearn.base import BaseEstimator, TransformerMixin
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


class _GainInPlace(TransformerMixin, BaseEstimator):
    """Writes its result into the array that it receives."""

    def __init__(self, gain: float = 1.5) -> None:
        self.gain = gain

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X *= self.gain
        return X


def test_an_augmenter_that_changes_its_input_leaves_the_others_alone(tmp_path, monkeypatch) -> None:
    gains = [1.5, 0.5, 2.0]
    rows, origins = _generated(tmp_path, monkeypatch, transformers=[_GainInPlace(gain) for gain in gains], selection="all", count=3)
    np.testing.assert_array_equal(origins, np.tile(np.arange(24), 3))
    np.testing.assert_allclose(rows, np.vstack([gain * SPECTRA for gain in gains]), rtol=1e-5)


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


@pytest.mark.parametrize("declared_on_step", [True, False])
def test_batch_scope_shares_one_gain_in_each_copy(tmp_path, monkeypatch, declared_on_step) -> None:
    """A gain that all rows share is the ratio of a generated row to its original."""
    gain = roles.MultiplicativeNoise(sigma_gain=0.1, seed=7, **({} if declared_on_step else {"variation_scope": "batch"}))
    scope = {"variation_scope": "batch"} if declared_on_step else {}
    rows, origins = _generated(tmp_path, monkeypatch, transformers=[gain], count=3, **scope)
    ratios = (rows / SPECTRA[origins]).reshape(3, 24, 60)
    np.testing.assert_array_equal(origins, np.tile(np.arange(24), 3))
    np.testing.assert_allclose(ratios, np.broadcast_to(ratios[:, :1, :1], ratios.shape), rtol=1e-5)
    assert len(np.unique(ratios[:, 0, 0].round(4))) == 3

    single, _ = _generated(tmp_path, monkeypatch, transformers=[gain], count=1, **scope)
    np.testing.assert_array_equal(rows[:24], single)


def test_batch_scope_draws_again_for_each_copy_of_each_augmenter(tmp_path, monkeypatch) -> None:
    """Two gains, four copies of 24 rows: 4 draws x 24 originals = 96 different rows."""
    gains = [roles.MultiplicativeNoise(sigma_gain=0.1, seed=seed, variation_scope="batch") for seed in (7, 20)]
    rows, origins = _generated(tmp_path, monkeypatch, transformers=gains, selection="all", count=4)
    np.testing.assert_array_equal(origins, np.tile(np.repeat(np.arange(24), 2), 2))
    ratios = (rows / SPECTRA[origins]).reshape(2, 24, 2, 60)
    np.testing.assert_allclose(ratios, np.broadcast_to(ratios[:, :1, :, :1], ratios.shape), rtol=1e-5)
    assert len(np.unique(ratios[:, 0, :, 0].round(4))) == 4
    assert len(np.unique(rows.round(6), axis=0)) == 4 * 24

    for position, gain in enumerate(gains):
        alone, _ = _generated(tmp_path, monkeypatch, transformers=[gain], count=2)
        np.testing.assert_array_equal(rows[48 * position:][:48].reshape(24, 2, 60).swapaxes(0, 1).reshape(48, 60), alone)

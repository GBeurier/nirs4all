"""An augmenter that works in nm, on a CSV file whose axis has no declared unit."""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge

import nirs4all


def _largest_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, axis: np.ndarray, unit: str | None) -> float:
    """Change of a synthetic row at 10 degrees more."""
    nm = axis if axis.max() < 3000 else 1e7 / axis
    rows = 0.5 + 0.4 * np.exp(-(((nm - 1450) / 60) ** 2)) + 0.6 * np.exp(-(((nm - 1930) / 60) ** 2)) + np.linspace(0, 0.2, 12)[:, None]
    np.savetxt(tmp_path / "x.csv", rows, delimiter=";", header=";".join(f"{value:g}" for value in axis), comments="", fmt="%.6f")
    np.savetxt(tmp_path / "y.csv", np.linspace(0, 1.7, 12), header="y", comments="", fmt="%.6f")
    config = {"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), **({"global_params": {"header_unit": unit}} if unit else {})}
    fits: list[np.ndarray] = []
    fit = Ridge.fit
    monkeypatch.setattr(Ridge, "fit", lambda model, X, y, **options: (fits.append(np.array(X)), fit(model, X, y, **options))[1])
    step = {"transformers": [roles.Temperature(temperature_delta=10.0, seed=0)], "count": 1}
    with nirs4all.run([{"sample_augmentation": step}, {"model": Ridge()}], config, verbose=0, save_charts=False):
        pass
    monkeypatch.undo()
    fitted = max(fits, key=len)
    assert len(fitted) == 24
    return float(np.abs(fitted[12:] - fitted[:12]).max())


@pytest.mark.parametrize("axis", [np.arange(1100.0, 2481.0, 20.0), np.arange(4000.0, 10001.0, 100.0)], ids=["nm", "cm-1"])
def test_an_axis_without_a_unit_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, axis: np.ndarray) -> None:
    """1.10 read every axis as cm-1: the bands of an axis in nm lay elsewhere, and nothing changed."""
    with pytest.raises(ValueError, match="wavelengths of the spectra with their unit: give `header_unit`"):
        _largest_change(tmp_path, monkeypatch, axis, None)


@pytest.mark.parametrize(("axis", "unit"), [(np.arange(1100.0, 2481.0, 20.0), "nm"), (np.arange(4000.0, 10001.0, 100.0), "cm-1")], ids=["nm", "cm-1"])
def test_a_declared_unit_gives_the_bands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, axis: np.ndarray, unit: str) -> None:
    assert _largest_change(tmp_path, monkeypatch, axis, unit) > 0.01

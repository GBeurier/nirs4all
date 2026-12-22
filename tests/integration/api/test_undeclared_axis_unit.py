"""An augmenter that works in nm, on a CSV file whose axis has no declared unit."""

import warnings
from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge

import nirs4all


def _largest_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, axis: np.ndarray, unit: str | None) -> tuple[float, list[str]]:
    """Change of a synthetic row at 10 degrees more, and the messages about the axis."""
    nm = axis if axis.max() < 3000 else 1e7 / axis
    rows = 0.5 + 0.4 * np.exp(-(((nm - 1450) / 60) ** 2)) + 0.6 * np.exp(-(((nm - 1930) / 60) ** 2)) + np.linspace(0, 0.2, 12)[:, None]
    np.savetxt(tmp_path / "x.csv", rows, delimiter=";", header=";".join(f"{value:g}" for value in axis), comments="", fmt="%.6f")
    np.savetxt(tmp_path / "y.csv", np.linspace(0, 1.7, 12), header="y", comments="", fmt="%.6f")
    config = {"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), **({"global_params": {"header_unit": unit}} if unit else {})}
    fits: list[np.ndarray] = []
    fit = Ridge.fit
    monkeypatch.setattr(Ridge, "fit", lambda model, X, y, **options: (fits.append(np.array(X)), fit(model, X, y, **options))[1])
    step = {"transformers": [roles.Temperature(temperature_delta=10.0, seed=0)], "count": 1}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with nirs4all.run([{"sample_augmentation": step}, {"model": Ridge()}], config, verbose=0, save_charts=False):
            pass
    monkeypatch.undo()
    fitted = max(fits, key=len)
    assert len(fitted) == 24
    return float(np.abs(fitted[12:] - fitted[:12]).max()), [str(item.message) for item in caught if "no declared unit" in str(item.message)]


def test_wavelengths_without_a_unit_are_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The columns are read as cm-1, so the bands lie elsewhere and nothing changes."""
    axis = np.arange(1100.0, 2481.0, 20.0)
    change, messages = _largest_change(tmp_path, monkeypatch, axis, None)
    assert change == 0.0
    assert messages
    # 1e7 / 2480 and 1e7 / 1100
    assert "4032 to 9091 nm" in messages[0]
    assert 'header_unit: "nm"' in messages[0]

    change, messages = _largest_change(tmp_path, monkeypatch, axis, "nm")
    assert change > 0.01
    assert not messages
    assert not _largest_change(tmp_path, monkeypatch, axis, "cm-1")[1]


def test_wavenumbers_without_a_unit_are_right_and_silent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    axis = np.arange(4000.0, 10001.0, 100.0)
    undeclared, messages = _largest_change(tmp_path, monkeypatch, axis, None)
    assert not messages
    assert undeclared == _largest_change(tmp_path, monkeypatch, axis, "cm-1")[0] > 0.01

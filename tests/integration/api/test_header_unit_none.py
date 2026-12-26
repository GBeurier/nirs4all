"""``header_unit: none`` declares a file without a header row, so its first row is a sample."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import DatasetConfigs

RNG = np.random.default_rng(3)
X = RNG.normal(size=(24, 6)) + 5
Y = X[:, 0] * 2 + RNG.normal(size=24) * 0.2


def files(folder, header: bool, suffix: str = "csv") -> dict[str, str]:
    frames = {"train_x": pd.DataFrame(X, columns=[str(1000 + 10 * i) for i in range(6)]), "train_y": pd.DataFrame({"protein": Y})}
    paths = {}
    for name, frame in frames.items():
        paths[name] = str(folder / f"{name}.{suffix}")
        if suffix == "csv":
            frame.to_csv(paths[name], sep=";", index=False, header=header)
        else:
            frame.to_excel(paths[name], index=False, header=header)
    return paths


@pytest.mark.parametrize("params", ["global_params", "train_x_params"])
def test_the_first_row_is_a_sample(tmp_path, params):
    config = {**files(tmp_path, header=False), params: {"header_unit": "none"}}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        data = DatasetConfigs(config).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), X, rtol=1e-6)
    np.testing.assert_allclose(np.ravel(data.y({})), Y, rtol=1e-6)
    result = nirs4all.run([KFold(4), {"model": Ridge()}], DatasetConfigs(config), verbose=0, save_artifacts=False, save_charts=False)
    x = X.astype(np.float32)
    errors = [Y[val] - Ridge().fit(x[train], Y[train]).predict(x[val]) for train, val in KFold(4).split(x)]
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean(np.concatenate(errors) ** 2)), rel=1e-5)


def test_text_classes_without_header_keep_their_first_row(tmp_path):
    config = files(tmp_path, header=False)
    classes = np.where(Y > np.median(Y), "high", "low")
    pd.Series(classes).to_csv(config["train_y"], index=False, header=False)
    data = DatasetConfigs({**config, "global_params": {"header_unit": "none"}}).get_dataset_at(0)
    assert data.x({}).shape == (24, 6)
    codes = np.ravel(data.y({}))
    assert len(codes) == 24
    np.testing.assert_array_equal(codes == codes[0], classes == classes[0])


def test_an_excel_sheet_without_header(tmp_path):
    pytest.importorskip("openpyxl")
    data = DatasetConfigs({**files(tmp_path, header=False, suffix="xlsx"), "global_params": {"header_unit": "none"}}).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), X, rtol=1e-6)


@pytest.mark.parametrize("extra", [{}, {"has_header": True}])
def test_a_real_header_stays_a_header(tmp_path, extra):
    data = DatasetConfigs({**files(tmp_path, header=True), "global_params": {"header_unit": "none", **extra}}).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), X, rtol=1e-6)


def test_a_declared_header_row_of_numbers_is_skipped(tmp_path):
    data = DatasetConfigs({**files(tmp_path, header=False), "global_params": {"header_unit": "none", "has_header": True}}).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), X[1:], rtol=1e-6)


STEADY = np.sort(RNG.random((8, 4)), axis=1)[:, ::-1]


def write(path, values, names=None) -> str:
    frame = pd.DataFrame(values, columns=names)
    if path.suffix == ".xlsx":
        frame.to_excel(path, index=False, header=names is not None)
    else:
        frame.to_csv(path, sep=";", index=False, header=names is not None)
    return str(path)


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_a_first_row_that_rises_or_falls_steadily_is_a_sample(tmp_path, suffix):
    if suffix == "xlsx":
        pytest.importorskip("openpyxl")
    config = {"train_x": write(tmp_path / f"x.{suffix}", STEADY), "global_params": {"header_unit": "none"}}
    np.testing.assert_allclose(DatasetConfigs(config).get_dataset_at(0).x({}), STEADY, rtol=1e-6)
    config["train_y"] = write(tmp_path / f"y.{suffix}", np.arange(8) + 0.5)
    data = DatasetConfigs(config).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), STEADY, rtol=1e-6)
    np.testing.assert_allclose(np.ravel(data.y({})), np.arange(8) + 0.5)


@pytest.mark.parametrize(("bands", "scale"), [
    pytest.param(["1", "2", "3", "4"], 1, id="bands above the values"),
    pytest.param(["1", "2", "3", "4"], 5, id="bands among the values"),
    pytest.param(["3.86", "7.72", "11.57", "15.43"], 20, id="rounded to two decimals"),
    pytest.param(["950.0", "950.3", "950.6", "951.0"], 1000, id="rounded to one decimal"),
])
@pytest.mark.parametrize("target", ["0", "protein"])
def test_evenly_spaced_bands_stay_a_header(tmp_path, bands, scale, target):
    config = {
        "train_x": write(tmp_path / "x.csv", STEADY * scale, bands),
        "train_y": write(tmp_path / "y.csv", np.arange(8) + 0.5, [target]),
        "train_m": write(tmp_path / "m.csv", np.arange(16).reshape(8, 2), ["0", "1"]),
        "global_params": {"header_unit": "none"},
    }
    data = DatasetConfigs(config).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), STEADY * scale, rtol=1e-6)
    np.testing.assert_allclose(np.ravel(data.y({})), np.arange(8) + 0.5)
    name = "train_m__1" if "1" in bands else "1"  # The name of a band is not free for the metadata.
    assert data.metadata_column(name).tolist() == list(range(1, 16, 2))


def test_a_target_file_that_is_one_row_longer_is_refused(tmp_path):
    """Its first row is a measured value, not a name written by pandas."""
    config = {
        "train_x": write(tmp_path / "x.csv", STEADY, ["1", "2", "3", "4"]),
        "train_y": write(tmp_path / "y.csv", np.arange(9) + 0.5),
        "global_params": {"header_unit": "none"},
    }
    with pytest.raises(ValueError, match=r"'train_y' \(9 rows\) is not row-aligned with 'train_x' \(8 rows\)"):
        DatasetConfigs(config).get_dataset_at(0)

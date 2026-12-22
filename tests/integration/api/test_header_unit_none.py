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

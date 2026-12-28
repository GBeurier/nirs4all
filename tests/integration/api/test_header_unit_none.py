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


@pytest.mark.parametrize("params", ["global_params", "train_x_params"])
def test_the_first_row_is_a_sample(tmp_path, params):
    pd.DataFrame(X).to_csv(tmp_path / "x.csv", sep=";", index=False, header=False)
    pd.DataFrame(Y).to_csv(tmp_path / "y.csv", sep=";", index=False, header=False)
    config = {"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), params: {"header_unit": "none"}}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        data = DatasetConfigs(config).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), X, rtol=1e-6)
    np.testing.assert_allclose(np.ravel(data.y({})), Y, rtol=1e-6)
    result = nirs4all.run([KFold(4), {"model": Ridge()}], DatasetConfigs(config), verbose=0, save_artifacts=False, save_charts=False)
    x = X.astype(np.float32)
    errors = [Y[val] - Ridge().fit(x[train], Y[train]).predict(x[val]) for train, val in KFold(4).split(x)]
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean(np.concatenate(errors) ** 2)), rel=1e-5)

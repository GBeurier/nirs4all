"""``target_column`` names the target inside the feature file. The target is never a feature."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import DatasetConfigs

RNG = np.random.default_rng(7)
X = RNG.normal(size=(30, 6)) + 5
Y = X[:, 0] * 2 + RNG.normal(size=30) * 0.2
AXIS = [str(1000 + 10 * index) for index in range(6)]
QUIET = {"verbose": 0, "save_artifacts": False, "save_charts": False}


def table(folder, name: str) -> str:
    frame = pd.DataFrame(X, columns=AXIS)
    frame.insert(3, "protein", Y)
    path = folder / name
    if name.endswith(".csv"):
        frame.to_csv(path, sep=";", index=False)
    elif name.endswith(".xlsx"):
        pytest.importorskip("openpyxl")
        frame.to_excel(path, index=False)
    else:
        pytest.importorskip("pyarrow")
        frame.to_parquet(path)
    return str(path)


@pytest.mark.parametrize("where", ["global_params", "train_x_params", None])
@pytest.mark.parametrize("name", ["all.csv", "all.xlsx", "all.parquet"])
def test_the_named_column_is_the_target(tmp_path, name, where):
    option = {"target_column": "protein"}
    config = {"train_x": table(tmp_path, name), **(option if where is None else {where: option})}
    data = DatasetConfigs(config).get_dataset_at(0)
    np.testing.assert_allclose(data.x({}), X, rtol=1e-6)
    np.testing.assert_allclose(np.ravel(data.y({})), Y, rtol=1e-6)
    assert data.headers(0) == AXIS
    result = nirs4all.run([KFold(5), {"model": Ridge()}], DatasetConfigs(config), **QUIET)
    x = X.astype(np.float32)
    errors = [Y[val] - Ridge().fit(x[train], Y[train]).predict(x[val]) for train, val in KFold(5).split(x)]
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean(np.concatenate(errors) ** 2)), rel=1e-5)

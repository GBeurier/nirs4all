"""Named branches without a merge are one run of the workspace. The expected numbers were measured on nirs4all 1.10.0."""

from pathlib import Path

import numpy as np
import pytest
from n4m.roles import GaussianNoise
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from tests._core_reads import predict_stored


def _branches(*names):
    bodies = {"a": [MinMaxScaler(), Ridge(1.0)], "b": [StandardScaler(), Ridge(5.0)], "c": [PLSRegression(2)]}
    return {"branch": {name: bodies[name] for name in names}}


def _data(name="d"):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 8)).astype(np.float32)
    y = x @ rng.normal(size=8) + rng.normal(size=40) * 0.3
    return {"train_x": x[:30], "train_y": y[:30], "test_x": x[30:], "test_y": y[30:], "name": name}


def _run(pipeline, workspace, data=None, **options):
    return nirs4all.run(pipeline, data or _data(), workspace_path=workspace, name="h", save_charts=False, verbose=0, **options)


def test_the_best_branch_predicts_from_a_file_and_from_the_workspace(tmp_path: Path):
    data = _data()
    with _run([KFold(3), _branches("a", "b")], tmp_path / "ws") as result:
        assert result.best["branch_name"] == "b"
        run_id, archive = result.run_id, result.export(tmp_path / "best.n4a")
    scaler = StandardScaler().fit(data["train_x"])
    expected = Ridge(5.0).fit(scaler.transform(data["train_x"]), data["train_y"]).predict(scaler.transform(data["test_x"]))
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, data["test_x"]).y_pred), expected, rtol=1e-4)
    np.testing.assert_allclose(np.ravel(predict_stored(tmp_path / "ws", run_id, data["test_x"]).y_pred), expected, rtol=1e-4)

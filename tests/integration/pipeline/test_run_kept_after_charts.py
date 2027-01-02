"""A chart never loses a run, and a run stores the transformer networks."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold

import nirs4all
from tests._core_reads import lines, numbers

pytestmark = pytest.mark.sklearn

_RNG = np.random.default_rng(0)
Y = np.c_[_RNG.normal(size=60), _RNG.normal(size=60)]
X = Y @ _RNG.normal(size=(2, 20)) + _RNG.normal(size=(60, 20))


def _check(result: nirs4all.Results) -> None:
    """The final model gives the predictions of scikit-learn."""
    expected = PLSRegression(2).fit(X[:45], Y[:45]).predict(X[45:])
    row, = (row for row in lines(result, partition="test") if row["fold"] == "refit")
    np.testing.assert_allclose(row["predicted"], expected, atol=1e-6)
    assert row["rows"].score("rmse") == pytest.approx(root_mean_squared_error(Y[45:], expected), abs=1e-6)


class _FailingModel(PLSRegression):
    def fit(self, X: Any, y: Any) -> Any:
        raise RuntimeError("this model cannot be trained")


def test_the_error_of_a_model_beside_a_chart_stops_the_run(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="this model cannot be trained"):
        nirs4all.run(["chart_2d", KFold(3), _FailingModel(2)], (X, Y, {"train": 45}), save_charts=True, workspace_path=tmp_path / "ws", verbose=0)


@pytest.mark.parametrize("name", [
    "transformer", "transformer_VG", "transformer_model", "transformer_classification", "transformer_VG_classification", "transformer_model_classification",
])
def test_transformer_is_stored(name: str, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    network = getattr(importlib.import_module("nirs4all.operators.models.pytorch.nicon"), name)
    target = (Y[:, 0] > 0).astype(int) if "classification" in name else Y[:, 0]
    pipeline = [KFold(2), {"model": network, "train_params": {"epochs": 1}}]
    with nirs4all.run(pipeline, (X, target, {"train": 45}), workspace_path=tmp_path / "ws", verbose=0, random_state=0) as result:
        row, = (row for row in lines(result, partition="test") if row["fold"] == "refit")
        archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(numbers(nirs4all.predict(archive, X[45:]).predicted), np.ravel(row["predicted"]), atol=1e-6)


@pytest.mark.parametrize("step", ["chart_2d", "chart_3d"])
def test_spectra_chart_with_two_targets(step: str, tmp_path: Path) -> None:
    with nirs4all.run([step, KFold(3), PLSRegression(2)], (X, Y, {"train": 45}), save_charts=True, workspace_path=tmp_path / "ws", verbose=0) as result:
        _check(result)
    assert [path for path in (tmp_path / "ws").rglob("*") if path.suffix in {".png", ".svg"} and path.stat().st_size]

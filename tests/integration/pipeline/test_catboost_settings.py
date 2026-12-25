"""CatBoost trains with the settings of the recipe, or the recipe is refused."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.pipeline import PipelineConfigs
from nirs4all.pipeline.config.component_serialization import refuse_catboost_settings
from nirs4all.pipeline.dagml.host_dependencies import _read_files

catboost = pytest.importorskip("catboost")
pytestmark = pytest.mark.sklearn

_RNG = np.random.default_rng(3)
X = _RNG.normal(size=(60, 8))
Y = X @ _RNG.normal(size=8) + 3
SETTINGS = {"iterations": 20, "depth": 2, "learning_rate": 0.3, "verbose": 0, "allow_writing_files": False}


@pytest.fixture(autouse=True)
def _forget_the_installed_files() -> Iterator[None]:
    """Another test needs the list of the CatBoost files not to be in memory."""
    yield
    _read_files.cache_clear()


@pytest.mark.parametrize("steps", [
    lambda model: [model],
    lambda model: [make_pipeline(StandardScaler(), model)],
    lambda model: [{"_or_": [StandardScaler(), MinMaxScaler()]}, model],
], ids=["alone", "in a Pipeline", "after a choice"])
@pytest.mark.parametrize("form", [list, PipelineConfigs])
def test_a_dictionary_of_settings_is_refused(steps: Any, form: Any, tmp_path: Path) -> None:
    with pytest.raises(TypeError, match=r"CatBoost takes its settings as one dictionary.*CatBoostRegressor\(\*\*settings\)"):
        nirs4all.run(form([KFold(3), *steps(catboost.CatBoost(SETTINGS))]), (X, Y, {"train": 45}), workspace_path=tmp_path / "ws", verbose=0)


def test_the_regressor_keeps_its_settings(tmp_path: Path) -> None:
    expected = catboost.CatBoostRegressor(**SETTINGS).fit(X[:45], Y[:45]).predict(X[45:])
    with nirs4all.run([KFold(3), catboost.CatBoostRegressor(**SETTINGS)], (X, Y, {"train": 45}), workspace_path=tmp_path / "ws", verbose=0) as result:
        assert result.best["test_score"] == pytest.approx(root_mean_squared_error(Y[45:], expected), abs=1e-6)


def test_another_class_with_one_dictionary_gets_no_text_about_catboost() -> None:
    class Own:
        def __init__(self, params: dict[str, Any]) -> None:
            self.settings = params

        def get_params(self, deep: bool = True) -> dict[str, Any]:
            return self.settings

    refuse_catboost_settings(Own({"a": 1}), {"a": 1})

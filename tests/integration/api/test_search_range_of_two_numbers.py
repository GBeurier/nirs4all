"""A tuple of two numbers is a range of the search, and a list holds the values to try."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline import PipelineConfigs
from nirs4all.pipeline.dagml.host_finetune import validate_host_finetune

pytestmark = pytest.mark.sklearn

TRIED: list[int] = []


class CountedPLS(PLSRegression):
    """Note the number of components of each fit."""

    def fit(self, X: Any, y: Any) -> CountedPLS:
        TRIED.append(self.n_components)
        return super().fit(X, y)


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    scores = rng.normal(size=(60, 3))
    X = scores @ rng.normal(size=(3, 12)) + 0.4 * rng.normal(size=(60, 12))
    return X, scores.sum(axis=1) + 0.3 * rng.normal(size=60)


class NamedLikeOptions(CountedPLS):
    """Its parameters have the names of the keys that describe one search."""

    def __init__(self, n_components: int = 2, type: str = "a", choices: int = 1, values: int = 1) -> None:
        super().__init__(n_components)
        self.type, self.choices, self.values = type, choices, values


def _search(space: Any, path: Path, **options: Any) -> tuple[set[int], int]:
    TRIED.clear()
    search = {"n_trials": 12, "sampler": "grid", "seed": 1, "model_params": {"n_components": space}, **options}
    with nirs4all.run([KFold(3), {"model": CountedPLS(), "finetune_params": search}], _data(), workspace_path=path, save_charts=False, verbose=0) as result:
        return set(TRIED), result.best_final["best_params"]["n_components"]


def _best_by_hand(candidates: list[int]) -> int:
    """The mean of the fold errors of scikit-learn decides."""
    X, y = _data()

    def error(k: int) -> float:
        fits = [(PLSRegression(k).fit(X[a], y[a]), b) for a, b in KFold(3).split(X)]
        return float(np.mean([np.sqrt(np.mean((model.predict(X[b]).ravel() - y[b]) ** 2)) for model, b in fits]))

    return min(candidates, key=error)


@pytest.mark.parametrize("space", [(1, 6), (np.int64(1), np.int64(6)), ("int", 1, 6), {"type": "int", "min": 1, "max": 6}], ids=["tuple", "numpy", "int", "dict"])
def test_a_tuple_of_two_whole_numbers_tries_every_value_between_them(space: Any, tmp_path: Path) -> None:
    pytest.importorskip("optuna")
    assert _search(space, tmp_path) == ({1, 2, 3, 4, 5, 6}, _best_by_hand([1, 2, 3, 4, 5, 6]))


@pytest.mark.parametrize("space", [[1, 6], {"type": "categorical", "choices": (1, 6)}], ids=["list", "choices"])
def test_a_list_tries_its_own_values(space: Any, tmp_path: Path) -> None:
    pytest.importorskip("optuna")
    assert _search(space, tmp_path) == ({1, 6}, _best_by_hand([1, 6]))


def test_the_n4m_optimizer_reads_the_same_range(tmp_path: Path) -> None:
    assert _search((1, 6), tmp_path, engine="n4m", sampler="random") == _search(("int", 1, 6), tmp_path, engine="n4m", sampler="random")


@pytest.mark.parametrize("form", [list, PipelineConfigs])
def test_a_range_gives_its_smallest_value_first(form: Any, tmp_path: Path) -> None:
    pytest.importorskip("optuna")
    recipe = form([KFold(3), {"model": CountedPLS(), "finetune_params": {"n_trials": 2, "model_params": {"n_components": (6, 1)}}}])
    with pytest.raises(ValueError, match=r"\(6, 1\) of 'n_components' must give its smallest value first. Write the list \[6, 1\]"):
        nirs4all.run(recipe, _data(), workspace_path=tmp_path, save_charts=False, verbose=0)


@pytest.mark.parametrize("name, value", [("type", "a"), ("choices", 1), ("values", 1)])
def test_a_parameter_can_have_the_name_of_an_option(name: str, value: Any, tmp_path: Path) -> None:
    pytest.importorskip("optuna")
    TRIED.clear()
    search = {"n_trials": 6, "sampler": "grid", "seed": 1, "model_params": {"n_components": (1, 6), name: [value]}}
    with nirs4all.run([KFold(3), {"model": NamedLikeOptions(), "finetune_params": search}], _data(), workspace_path=tmp_path, save_charts=False, verbose=0):
        assert set(TRIED) == {1, 2, 3, 4, 5, 6}


def test_a_tuple_in_the_options_of_the_training_is_a_value() -> None:
    """The model receives it as it is written. Only the parameters themselves are searched."""
    search = {"n_trials": 2, "model_params": {"n_components": [1, 2]}, "train_params": {"optimizer": {"betas": (0.9, 0.999)}, "rate": (0.1, 1.0)}}
    normalized = validate_host_finetune(search)["train_params"]
    assert normalized == {"optimizer": {"betas": (0.9, 0.999)}, "rate": {"type": "float", "min": 0.1, "max": 1.0}}

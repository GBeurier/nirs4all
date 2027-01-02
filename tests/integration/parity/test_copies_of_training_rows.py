"""The scores of recipes that copy their training rows, computed again with scikit-learn.

The rows of each fit are recorded just after the augmentation. The test checks that they are the training rows
of the fit and noisy copies of them, then fits the rest of the recipe on them with scikit-learn.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from n4m import roles
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.data.config import DatasetConfigs
from tests._core_reads import lines

from ._datasets import dataset_path

pytestmark = pytest.mark.parity

FOLDS = KFold(n_splits=3, shuffle=True, random_state=42)
_SEEN: list[tuple[np.ndarray, np.ndarray]] = []


class Seen(TransformerMixin, BaseEstimator):
    """Changes nothing, and records the rows of each fit."""

    def fit(self, X: Any, y: Any = None) -> Seen:
        _SEEN.append((np.array(X, dtype=float), np.ravel(y).astype(float)))
        return self

    def transform(self, X: Any) -> Any:
        return X


@pytest.fixture(autouse=True)
def _no_rows_of_another_test() -> Iterator[None]:
    _SEEN.clear()
    yield
    _SEEN.clear()


def _copies(seed: int = 42) -> dict[str, Any]:
    return {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1, "selection": "all", "random_state": seed}}


def _snv() -> Any:
    return FunctionTransformer(lambda x: (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True))


def _pls() -> Any:
    return PLSRegression(n_components=3)


def _inside(y: np.ndarray) -> np.ndarray:
    """The rows that the interquartile rule with the factor 1 keeps."""
    low, high = np.percentile(y, [25, 75])
    return (y >= low - (high - low)) & (y <= high + (high - low))


def _rows(x: np.ndarray, y: np.ndarray, copies: int) -> tuple[np.ndarray, np.ndarray]:
    """The recorded fit on these training rows, after a check of its copies."""
    count = len(x)
    found = [(rows, targets) for rows, targets in _SEEN if len(rows) == count * (copies + 1) and np.allclose(rows[:count], x, rtol=0, atol=1e-9)]
    assert found, "no fit learned from exactly these training rows"
    rows, targets = found[0]
    np.testing.assert_array_equal(targets, np.tile(y, copies + 1))
    noise = [rows[count * (number + 1):count * (number + 2)] - x for number in range(copies)]
    for one in noise:
        assert 1e-3 < one.std() < 2e-2 and abs(one.mean()) < 1e-3
    if copies == 2:
        assert not np.array_equal(*noise)
    return rows, targets


def _scores(data: tuple[np.ndarray, ...], before: Callable[[], Any], after: Callable[[], Any], copies: int = 1, exclude: bool = False, folds: Any = FOLDS, final: bool = True) -> tuple[float, float]:
    """The error of the pooled validation rows, and that of the final model on the test rows."""
    x, y, x_test, y_test = data

    def predict(rows: np.ndarray, new: np.ndarray) -> np.ndarray:
        kept = rows[_inside(y[rows])] if exclude else rows
        first = before().fit(x[kept])
        return np.ravel(after().fit(*_rows(first.transform(x[kept]), y[kept], copies)).predict(first.transform(new)))

    held_out = np.empty(len(y))
    for train, validation in folds.split(x):
        held_out[validation] = predict(train, x[validation])
    return root_mean_squared_error(y, held_out), root_mean_squared_error(y_test, predict(np.arange(len(y)), x_test)) if final else np.nan


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, ...]:
    dataset = DatasetConfigs(dataset_path("regression")).get_dataset_at(0)
    parts = [(dataset.x({"partition": part}, layout="2d"), dataset.y({"partition": part})) for part in ("train", "test")]
    return tuple(np.asarray(values, dtype=float) if values.ndim == 2 and values.shape[1] > 1 else np.ravel(values).astype(float) for part in parts for values in map(np.asarray, part))


def _same() -> Any:
    return FunctionTransformer()


BRANCH = [{"branch": [[roles.SNV()], [StandardScaler()]]}, {"merge": "features"}]
EXCLUDE = {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]}
RECIPES: dict[str, tuple[list[Any], dict[str, Any]]] = {
    "copies": ([_copies(), Seen(), FOLDS, {"model": _pls()}], {"before": _same, "after": _pls}),
    "splitter first": ([FOLDS, _copies(), Seen(), {"model": _pls()}], {"before": _same, "after": _pls}),
    "two steps of copies": ([_copies(), _copies(43), Seen(), FOLDS, {"model": _pls()}], {"before": _same, "after": _pls, "copies": 2}),
    "branches after the copies": ([_copies(), Seen(), FOLDS, *BRANCH, {"model": _pls()}],
                                  {"before": _same, "after": lambda: make_pipeline(make_union(_snv(), StandardScaler()), _pls())}),
    "branches before the copies": ([*BRANCH, _copies(), Seen(), FOLDS, {"model": _pls()}], {"before": lambda: make_union(_snv(), StandardScaler()), "after": _pls}),
    "excluded rows get no copy": ([EXCLUDE, _copies(), Seen(), FOLDS, {"model": _pls()}], {"before": _same, "after": _pls, "exclude": True}),
    "copies leave with their excluded rows": ([_copies(), EXCLUDE, Seen(), FOLDS, {"model": _pls()}], {"before": _same, "after": _pls, "exclude": True}),
    "a scaler learns from the copies": ([_copies(), Seen(), StandardScaler(), FOLDS, {"model": Ridge()}], {"before": _same, "after": lambda: make_pipeline(StandardScaler(), Ridge())}),
}


@pytest.mark.parametrize("name", RECIPES)
def test_a_recipe_with_copies_gives_the_scores_of_scikit_learn(data: tuple[np.ndarray, ...], name: str, tmp_path: Path) -> None:
    steps, by_hand = RECIPES[name]
    result = nirs4all.run(steps, dataset_path("regression"), save_charts=False, verbose=0)
    assert (result.best.score(), result.best.score("test.rmse")) == pytest.approx(_scores(data, **by_hand), abs=1e-8)
    predicted = nirs4all.predict(result.export(tmp_path / "model.n4a"), data[2]).predicted
    assert root_mean_squared_error(data[3], np.ravel(predicted)) == pytest.approx(result.best.score("test.rmse"), abs=1e-8)


@pytest.mark.parametrize("first", [False, True], ids=["choice after the copies", "choice before the copies"])
@pytest.mark.parametrize("refit", [True, False])
def test_the_best_of_two_steps_is_chosen_on_rows_without_copies(data: tuple[np.ndarray, ...], first: bool, refit: bool) -> None:
    choice = {"_or_": [roles.SNV(), StandardScaler()]}
    steps = [choice, _copies(), Seen()] if first else [_copies(), Seen(), choice]
    result = nirs4all.run([*steps, FOLDS, {"model": _pls()}], dataset_path("regression"), refit=refit, save_charts=False, verbose=0)
    by_hand = [{"before": step, "after": _pls} if first else {"before": _same, "after": lambda step=step: make_pipeline(step(), _pls())} for step in (_snv, StandardScaler)]
    errors = [_scores(data, **one, final=False)[0] for one in by_hand]
    assert result.best.score() == pytest.approx(min(errors), abs=1e-8)
    if refit:
        assert result.best.score("test.rmse") == pytest.approx(_scores(data, **by_hand[int(np.argmin(errors))])[1], abs=1e-8)
    else:
        assert {row["partition"] for row in lines(result)} == {"train", "val", "test"}


@pytest.mark.parametrize("before", ["nothing", "a scaler", "copies and a scaler"])
def test_a_model_before_the_copies_does_not_learn_from_them(data: tuple[np.ndarray, ...], before: str) -> None:
    """The second model reads the steps before the first one, and those between the two."""
    between = {"nothing": [], "a scaler": [StandardScaler()], "copies and a scaler": [_copies(43), StandardScaler()]}[before]
    recipe = [FOLDS, {"model": _pls()}, *between, _copies(), Seen(), {"model": Ridge()}]
    result = nirs4all.run(recipe, dataset_path("regression"), save_charts=False, verbose=0)
    x, y = data[:2]
    plain = np.empty(len(y))
    for train, validation in FOLDS.split(x):
        plain[validation] = np.ravel(_pls().fit(x[train], y[train]).predict(x[validation]))
    assert result.models.filter(name="PLSRegression")[0].score() == pytest.approx(root_mean_squared_error(y, plain), abs=1e-8)
    if before != "copies and a scaler":
        expected = _scores(data, StandardScaler if between else _same, Ridge, final=False)[0]
        assert result.models.filter(name="Ridge")[0].score() == pytest.approx(expected, abs=1e-8)
        return
    # The scaler learned from the first copies, so its scale is read from the originals.
    held_out = np.empty(len(y))
    for train, validation in FOLDS.split(x):
        count = len(train)
        rows, targets = next(one for one in _SEEN if np.array_equal(one[1], np.tile(y[train], 3)))
        scale, shift = np.array([np.polyfit(x[train, column], rows[:count, column], 1) for column in range(x.shape[1])]).T
        assert not np.allclose(1 / scale, x[train].std(axis=0), rtol=1e-6)
        assert np.abs(rows[:2 * count].mean(axis=0)).max() < 1e-9  # The scaled originals and first copies.
        assert 1e-3 < (rows[2 * count:] - rows[:count]).std() < 1e-2
        held_out[validation] = Ridge().fit(rows, targets).predict(x[validation] * scale + shift)
    assert result.models.filter(name="Ridge")[0].score() == pytest.approx(root_mean_squared_error(y, held_out), abs=1e-6)


def test_the_copies_of_resampled_rows() -> None:
    rng = np.random.default_rng(56)
    x = rng.normal(size=(20, 12))
    y = x[:, 2] - x[:, 5]
    axis, target = np.linspace(1000, 1200, 12), np.linspace(1010, 1190, 12)
    dataset = SpectroDataset("resampled")
    dataset.add_samples(x[:16], {"partition": "train"}, wavelengths=[str(value) for value in axis], unit="cm-1")
    dataset.add_samples(x[16:], {"partition": "test"})
    dataset.add_targets(y)
    result = nirs4all.run([roles.Resampler(target_wavelengths=target), _copies(), Seen(), KFold(2), {"model": Ridge()}], dataset, save_charts=False, verbose=0)

    def resampled() -> Any:
        return FunctionTransformer(lambda rows: np.array([np.interp(target, axis, row) for row in rows]))

    expected = _scores((x[:16], y[:16], x[16:], y[16:]), resampled, Ridge, folds=KFold(2))
    assert (result.best.score(), result.best.score("test.rmse")) == pytest.approx(expected, abs=1e-8)


def test_copies_made_before_the_split_leave_the_groups_of_their_rows() -> None:
    x = np.random.default_rng(57).normal(size=(20, 12))
    y, batch = x[:, 2] - x[:, 5], np.tile(["b", "a", "d", "c", "a"], 4)
    dataset = SpectroDataset("batches")
    dataset.add_samples(x[:16], {"partition": "train"})
    dataset.add_samples(x[16:], {"partition": "test"})
    dataset.add_targets(y)
    dataset.add_metadata(pd.DataFrame({"batch": [*batch[:16], "t", "t", "t", "t"]}))
    steps = [_copies(), Seen(), {"split": GroupKFold(3), "group_by": "batch"}, {"model": Ridge()}]
    result = nirs4all.run(steps, dataset, save_charts=False, verbose=0)
    folds = SimpleNamespace(split=lambda rows: GroupKFold(3).split(rows, groups=batch[:16]))
    expected = _scores((x[:16], y[:16], x[16:], y[16:]), _same, Ridge, folds=folds)
    assert (result.best.score(), result.best.score("test.rmse")) == pytest.approx(expected, abs=1e-8)

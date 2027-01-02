"""Copies of the training rows at every place of a recipe, computed again with scikit-learn.

The augmenter draws nothing, so each reference is exact. A copy is made from the training rows of its fold,
beside the originals; a row to validate or to test never gets one and no score reads one.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from tests._core_reads import lines

RNG = np.random.default_rng(12)
X = RNG.normal(size=(60, 14)).cumsum(axis=1) / 4 + 3
Y = 3 * (X[:, 3] - X[:, 9]) + RNG.normal(size=60) * 0.2 + 30
Y[[4, 17]] += 60  # Two outliers of the target, in the training rows
TRAIN = 45
CV = KFold(3, shuffle=True, random_state=2)
#: From training rows and targets to the predictions of other rows.
Oracle = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


class Bend(TransformerMixin, BaseEstimator):
    """Another curve for each row, without a random draw."""

    def __init__(self, size: float = 0.05) -> None:
        self.size = size

    def fit(self, X: Any, y: Any = None) -> Bend:
        return self

    def transform(self, X: Any) -> np.ndarray:
        return X + self.size * np.sin(np.arange(X.shape[1]) * 1.7 + 9 * X.mean(axis=1, keepdims=True))


def _copies(size: float = 0.05) -> dict[str, Any]:
    return {"sample_augmentation": {"transformers": [Bend(size)], "count": 1, "selection": "all"}}


def _bent(rows: np.ndarray, size: float = 0.05) -> np.ndarray:
    return np.vstack([rows, Bend(size).transform(rows)])


def _model(rows: np.ndarray, y: np.ndarray, query: np.ndarray, model: Any = None) -> np.ndarray:
    return np.ravel(clone(model or PLSRegression(3)).fit(rows, np.resize(y, len(rows))).predict(query))


def _after(step: Any) -> Oracle:
    """The step learns from the originals and their copies."""
    def oracle(rows: np.ndarray, y: np.ndarray, query: np.ndarray) -> np.ndarray:
        fitted = clone(step).fit(_bent(rows))
        return _model(fitted.transform(_bent(rows)), y, fitted.transform(query))
    return oracle


def _before(step: Any) -> Oracle:
    """The step learns from the originals, and the copies are made of its result."""
    def oracle(rows: np.ndarray, y: np.ndarray, query: np.ndarray) -> np.ndarray:
        fitted = clone(step).fit(rows)
        return _model(_bent(fitted.transform(rows)), y, fitted.transform(query))
    return oracle


def _between(rows: np.ndarray, y: np.ndarray, query: np.ndarray) -> np.ndarray:
    """The second step copies the originals, and not the copies of the first one."""
    scaler = StandardScaler().fit(_bent(rows))
    scaled = scaler.transform(_bent(rows))
    return _model(np.vstack([scaled, Bend(0.2).transform(scaled[:len(rows)])]), y, scaler.transform(query))


def _views(rows: np.ndarray, y: np.ndarray, query: np.ndarray) -> np.ndarray:
    scaler, snv = StandardScaler().fit(_bent(rows)), roles.SNV()
    join = lambda part: np.hstack([snv.fit_transform(part), scaler.transform(part)])  # noqa: E731
    return _model(join(_bent(rows)), y, join(query))


def _views_first(rows: np.ndarray, y: np.ndarray, query: np.ndarray) -> np.ndarray:
    scaler, snv = StandardScaler().fit(rows), roles.SNV()
    join = lambda part: np.hstack([snv.fit_transform(part), scaler.transform(part)])  # noqa: E731
    return _model(_bent(join(rows)), y, join(query))


def _mean_of_models(rows: np.ndarray, y: np.ndarray, query: np.ndarray) -> np.ndarray:
    return (_model(_bent(rows), y, query) + _model(_bent(rows), y, query, Ridge())) / 2


def _without_outliers(rows: np.ndarray, y: np.ndarray, query: np.ndarray) -> np.ndarray:
    low, high = np.percentile(y, [25, 75])
    kept = (y >= low - 1.5 * (high - low)) & (y <= high + 1.5 * (high - low))
    assert not kept.all() or len(rows) < TRAIN
    return _model(_bent(rows[kept]), y[kept], query)


VIEWS = [{"branch": [[roles.SNV()], [StandardScaler()]]}, {"merge": "features"}]
MODEL = {"model": PLSRegression(3)}
OUTLIERS = {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.5)]}
CASES: dict[str, tuple[list[Any], Oracle]] = {
    "alone": ([_copies(), CV, MODEL], lambda rows, y, query: _model(_bent(rows), y, query)),
    "after the splitter": ([CV, _copies(), MODEL], lambda rows, y, query: _model(_bent(rows), y, query)),
    "before a scaler": ([_copies(), StandardScaler(), CV, MODEL], _after(StandardScaler())),
    "after a scaler": ([StandardScaler(), _copies(), CV, MODEL], _before(StandardScaler())),
    "on each side of a scaler": ([_copies(), StandardScaler(), _copies(0.2), CV, MODEL], _between),
    "scaled target": ([{"y_processing": StandardScaler()}, _copies(), CV, MODEL], lambda rows, y, query: _model(_bent(rows), y, query)),
    "before branches": ([_copies(), CV, *VIEWS, MODEL], _views),
    "after branches": ([*VIEWS, _copies(), CV, MODEL], _views_first),
    "before a mean of models": ([_copies(), CV, {"branch": [[MODEL], [{"model": Ridge()}]]}, {"merge": "mean"}], _mean_of_models),
    "after an exclusion": ([OUTLIERS, _copies(), CV, MODEL], _without_outliers),
}


@pytest.mark.parametrize("case", CASES)
def test_the_copies_of_the_training_rows_equal_scikit_learn(case: str, tmp_path: Path) -> None:
    recipe, oracle = CASES[case]
    x, y = X[:TRAIN], Y[:TRAIN]
    with nirs4all.run(recipe, (X, Y, {"train": TRAIN}), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        rows = {(row["partition"], row["fold"]): row for row in lines(result)}
        archive = result.export(tmp_path / "model.n4a")
    for fold, (train, held_out) in enumerate(CV.split(x)):
        found = rows["cv", f"fold{fold}"]
        np.testing.assert_array_equal(np.sort(found["positions"]), held_out)
        np.testing.assert_allclose(np.ravel(found["predicted"]), oracle(x[train], y[train], X[found["positions"]]), rtol=1e-9)
    final = oracle(x, y, X[TRAIN:])
    np.testing.assert_allclose(np.ravel(rows["test", "refit"]["predicted"]), final, rtol=1e-9)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, X[TRAIN:], verbose=0).predicted), final, rtol=1e-9)


@pytest.mark.parametrize("before", [True, False])
def test_a_choice_beside_an_augmentation_keeps_the_best_error(before: bool, tmp_path: Path) -> None:
    choice = {"_or_": [roles.SNV(), StandardScaler()]}
    steps = [choice, _copies()] if before else [_copies(), choice]
    errors = []
    for step in choice["_or_"]:
        predicted, oracle = np.empty(TRAIN), (_before if before else _after)(step)
        for train, held_out in CV.split(X[:TRAIN]):
            predicted[held_out] = oracle(X[train], Y[train], X[held_out])
        errors.append(np.sqrt(np.mean((predicted - Y[:TRAIN]) ** 2)))
    with nirs4all.run([*steps, CV, MODEL], (X, Y, {"train": TRAIN}), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        assert result.best.score() == pytest.approx(min(errors), rel=1e-9)


def test_a_noise_of_methods_draws_again_for_each_row_and_the_run_repeats_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No two values share a draw, and the noise has the size that the recipe asks for."""
    fits: list[np.ndarray] = []
    fit = PLSRegression.fit
    monkeypatch.setattr(PLSRegression, "fit", lambda model, X, y: (fits.append(np.array(X)), fit(model, X, y))[1])
    recipe = [{"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)], "count": 1, "random_state": 42}}, CV, MODEL]
    for run in range(2):
        nirs4all.run(recipe, (X, Y, {"train": TRAIN}), workspace_path=tmp_path / str(run), save_charts=False, verbose=0).close()
    first, second = np.split(np.array([len(rows) for rows in fits]), 2)
    np.testing.assert_array_equal(first, second)
    ours, again = fits[len(fits) // 2 - 1], fits[-1]
    np.testing.assert_array_equal(ours, again)
    noise = ours[TRAIN:] - ours[:TRAIN]
    assert np.unique(noise.round(12)).size == noise.size
    # `sigma` is a part of the standard deviation of the spectrum. 630 draws give it within 10 %.
    assert np.sqrt(np.mean((noise / X[:TRAIN].std(axis=1, keepdims=True)) ** 2)) == pytest.approx(0.01, rel=0.1)

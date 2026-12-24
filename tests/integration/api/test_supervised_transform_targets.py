"""A transform that learns from targets receives every training target and no test target."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline

import nirs4all
from nirs4all.data.dataset import SpectroDataset


class _TargetScores(TransformerMixin, BaseEstimator):
    """Least-squares scores: one output column per target."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> _TargetScores:
        y = np.asarray(y)
        self.regression_ = LinearRegression().fit(X, y.reshape(len(y), -1))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.regression_.predict(np.asarray(X))


class _OptionalTarget(TransformerMixin, BaseEstimator):
    """Centre the columns, and shift them by the mean target when one is given."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> _OptionalTarget:
        self.shift_ = np.mean(X, axis=0) + (0.0 if y is None else np.square(np.mean(y)))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.square(np.asarray(X) - self.shift_)


class _Copy(TransformerMixin, BaseEstimator):
    """Augment with an exact copy, so that least squares keeps the same solution."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> _Copy:
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.array(X, copy=True)


def _data(n_targets: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    X = rng.normal(size=(78, 8)).astype(np.float32)
    y = X @ rng.normal(size=(8, n_targets)) + 0.3 * rng.normal(size=(78, n_targets))
    return X, y


def _final_test_predictions(pipeline: list[Any], X: np.ndarray, y: np.ndarray) -> np.ndarray:
    dataset = SpectroDataset("supervised")
    for partition, rows in (("train", slice(0, 60)), ("test", slice(60, None))):
        dataset.add_samples(X[rows], {"partition": partition}, headers=[str(1000 + i) for i in range(8)], header_unit="nm")
        dataset.add_targets(y[rows])
    result = nirs4all.run(pipeline, dataset, verbose=0, save_artifacts=False, save_charts=False, plots_visible=False, random_state=0)
    row, = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
    return np.asarray(row["y_pred"]).reshape(18, -1)


AUGMENT = {"sample_augmentation": {"transformers": [_Copy()], "count": 1, "selection": "all", "random_state": 0}}
FIT_ON_ALL = {"preprocessing": _TargetScores(), "fit_on_all": True}


@pytest.mark.parametrize("steps", [
    [KFold(3), _TargetScores()],
    [KFold(3), AUGMENT, _TargetScores()],
    [AUGMENT, KFold(3), _TargetScores()],
    [_TargetScores(), KFold(3), AUGMENT],
    [KFold(3), FIT_ON_ALL],
], ids=["plain", "after-augmentation", "augmentation-first", "before-augmentation", "fit-on-all"])
def test_every_target_reaches_a_supervised_transform(steps: list[Any]) -> None:
    X, y = _data(2)
    expected = make_pipeline(_TargetScores(), LinearRegression()).fit(X[:60], y[:60]).predict(X[60:])
    np.testing.assert_allclose(_final_test_predictions([*steps, LinearRegression()], X, y), expected, atol=1e-4)


@pytest.mark.parametrize("steps", [[KFold(3), FIT_ON_ALL], [FIT_ON_ALL, KFold(3), AUGMENT]], ids=["fold", "before-augmentation"])
def test_fit_on_all_never_gives_test_targets_to_a_supervised_transform(steps: list[Any]) -> None:
    X, y = _data(1)
    expected = make_pipeline(_TargetScores(), LinearRegression()).fit(X[:60], y[:60]).predict(X[60:])
    for test_targets in (y[60:], np.full((18, 1), 1000.0)):
        predictions = _final_test_predictions([*steps, LinearRegression()], X, np.vstack([y[:60], test_targets]))
        np.testing.assert_allclose(predictions, expected.reshape(18, 1), atol=1e-4)


class _Centre(_OptionalTarget):
    """Takes ``y`` as scikit-learn asks, and does not read it."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> _Centre:
        self.shift_ = np.mean(X, axis=0)
        return self


class _Correlated(_OptionalTarget):
    """Weight the columns by their covariance with the target, read in a comprehension."""

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> _Correlated:
        self.shift_ = np.array([0.0 if y is None else np.mean(column * np.ravel(y)) for column in np.asarray(X).T])
        return self


@pytest.mark.parametrize("transform", [_Centre(), _OptionalTarget(), _Correlated()], ids=["ignores-y", "reads-y", "reads-y-in-a-comprehension"])
def test_fit_on_all_uses_all_spectra_unless_the_transform_reads_the_targets(transform: Any) -> None:
    X, y = _data(1)
    X[60:] += 5.0
    y[60:] = 1000.0
    reads_y = not isinstance(transform, _Centre)
    fitted = clone(transform).fit(X[:60], y[:60]) if reads_y else clone(transform).fit(X)
    expected = LinearRegression().fit(fitted.transform(X[:60]), y[:60]).predict(fitted.transform(X[60:]))
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        predictions = _final_test_predictions([KFold(3), {"preprocessing": transform, "fit_on_all": True}, LinearRegression()], X, y)
    np.testing.assert_allclose(predictions, expected, rtol=1e-3)
    assert any("`fit_on_all` has no effect" in str(item.message) for item in given) == reads_y


def test_a_supervised_transform_learns_from_targets_before_a_multi_block_model() -> None:
    """Each source gets its own transform, fitted with the training targets."""
    X, y = _data(1)
    blocks = [X[:, :5], X[:, 3:] * 2]
    dataset = SpectroDataset("blocks")
    for partition, rows in (("train", slice(0, 60)), ("test", slice(60, None))):
        dataset.add_samples([block[rows] for block in blocks], {"partition": partition})
        dataset.add_targets(y[rows, 0])
    result = nirs4all.run([KFold(3), _TargetScores(), {"model": roles.MBPLS(n_components=1)}], dataset, verbose=0, save_artifacts=False, random_state=0)
    final = next(row for row in result.predictions.filter_predictions(load_arrays=True) if str(row["fold_id"]) == "final" and row["partition"] == "test")

    scores = [LinearRegression().fit(block[:60], y[:60, 0]).predict(block) for block in blocks]
    features = np.column_stack(scores)
    model = roles.MBPLS(n_components=1)
    model.fit(features[:60], y[:60, 0], blocks=[1, 1])
    np.testing.assert_allclose(np.ravel(final["y_pred"]), np.ravel(model.predict(features[60:])), rtol=1e-5)

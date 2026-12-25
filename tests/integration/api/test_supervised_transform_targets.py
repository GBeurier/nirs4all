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
from sklearn.pipeline import Pipeline, make_pipeline, make_union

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


def _undocumented(function: Any) -> Any:
    """A decorator without ``functools.wraps`` hides the arguments of ``fit``."""
    def call(*args: Any, **options: Any) -> Any:
        return function(*args, **options)
    return call


class _Decorated(_OptionalTarget):
    fit = _undocumented(_OptionalTarget.fit)


class _OtherName(_OptionalTarget):
    def fit(self, X: np.ndarray, target: np.ndarray | None = None) -> Any:
        return super().fit(X, target)


class _Arguments(_OptionalTarget):
    def fit(self, X: np.ndarray, *args: Any) -> Any:
        return super().fit(X, args[0])


class _Weights(_OptionalTarget):
    """The Pipeline of scikit-learn gives ``y`` here too: it is the second argument."""

    def fit(self, X: np.ndarray, sample_weight: np.ndarray | None = None) -> Any:
        self.shift_ = np.average(X, axis=0, weights=None if sample_weight is None else np.square(np.ravel(sample_weight)))
        return self


class _UnusedArguments(_Centre):
    def fit(self, X: np.ndarray, *args: Any) -> Any:
        return super().fit(X)


@pytest.mark.parametrize("transform", [
    _Centre(), _UnusedArguments(), make_pipeline(_Centre()), _OptionalTarget(), _Correlated(),
    _OtherName(), _Decorated(), _Arguments(), _Weights(), make_pipeline(_OptionalTarget()), make_union(_Centre(), _OtherName()),
], ids=["ignores-y", "ignores-args", "pipeline-ignores-y", "reads-y", "reads-y-in-a-comprehension",
        "other-name", "decorated", "args", "sample-weight", "pipeline", "union"])
def test_fit_on_all_uses_all_spectra_unless_the_transform_reads_the_targets(transform: Any) -> None:
    X, y = _data(1)
    X[60:] += 5.0
    y[60:] = 1000.0
    reads_y = not isinstance(transform[-1] if isinstance(transform, Pipeline) else transform, _Centre)
    fitted = clone(transform).fit(X[:60], y[:60, 0]) if reads_y else clone(transform).fit(X)
    expected = LinearRegression().fit(fitted.transform(X[:60]), y[:60]).predict(fitted.transform(X[60:]))
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        predictions = _final_test_predictions([KFold(3), {"preprocessing": transform, "fit_on_all": True}, LinearRegression()], X, y)
    np.testing.assert_allclose(predictions, expected, rtol=1e-3)
    assert any("`fit_on_all` has no effect" in str(item.message) for item in given) == reads_y


@pytest.mark.parametrize("transform", [_OptionalTarget(), _Arguments(), _Centre(), _UnusedArguments()], ids=["reads-y", "args", "ignores-y", "ignores-args"])
@pytest.mark.parametrize("first", [True, False], ids=["before-augmentation", "after-augmentation"])
def test_the_warning_about_fit_on_all_comes_once_beside_an_augmentation(transform: Any, first: bool) -> None:
    X, y = _data(1)
    X[60:] += 5.0
    reads_y = not isinstance(transform, _Centre)
    step = {"preprocessing": transform, "fit_on_all": True}
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        predictions = _final_test_predictions([step, KFold(3), AUGMENT, LinearRegression()] if first else [KFold(3), AUGMENT, step, LinearRegression()], X, y)
    assert sum("`fit_on_all` has no effect" in str(item.message) for item in given) == reads_y
    if reads_y:
        fitted = clone(transform).fit(X[:60], y[:60, 0])
        expected = LinearRegression().fit(fitted.transform(X[:60]), y[:60]).predict(fitted.transform(X[60:]))
        np.testing.assert_allclose(predictions, expected, rtol=1e-3)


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

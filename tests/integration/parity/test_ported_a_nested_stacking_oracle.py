"""Stacked meta-models recomputed with direct sklearn fits.

The historical tests checked chained, scoped and partially covered meta-models
only through finite scores and replay. These tests recompute every fold
prediction, every level score and the refit without calling the SDK or DAG-ML.
The meta learner must see out-of-fold base predictions only, at every depth.
Published SDK 1.10.0 gives the same values in float32.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.models.meta import BranchScope, MetaModel, StackingConfig

pytestmark = pytest.mark.parity

_N_TRAIN = 60
_LEVEL_ALPHAS = (0.1, 1.0, 10.0, 3.0)


class _NestedStack:
    """Reference stack: complete, disjoint inner halves supply the meta training rows."""

    def __init__(self, x: np.ndarray, y: np.ndarray, bases: list[Callable[[], Any]], alphas: tuple[float, ...]) -> None:
        self.x, self.y, self.bases, self.alphas = x, y, bases, alphas

    def predict(self, level: int, rows: np.ndarray, query: np.ndarray) -> np.ndarray:
        """Predictions of ``level`` fitted on ``rows`` alone. Level 0 holds the base models."""
        if level == 0:
            return np.column_stack([base().fit(self.x[rows], self.y[rows]).predict(query).ravel() for base in self.bases])
        ordered = np.asarray(sorted(rows, key=lambda row: str(int(row))))
        features = np.empty((len(ordered), len(self.bases) if level == 1 else 1))
        for half in range(2):
            held_out = np.arange(len(ordered)) % 2 == half
            features[held_out] = self.predict(level - 1, ordered[~held_out], self.x[ordered[held_out]])
        meta = Ridge(alpha=self.alphas[level - 1]).fit(features, self.y[ordered])
        return meta.predict(self.predict(level - 1, rows, query)).reshape(-1, 1)

    def cross_validate(self, level: int, folds: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """One out-of-fold prediction per training row for a partitioning splitter."""
        oof = np.empty((len(self.y), len(self.bases) if level == 0 else 1))
        for train, validation in folds:
            oof[validation] = self.predict(level, train, self.x[validation])
        return oof

    def refit(self, level: int, folds: list[tuple[np.ndarray, np.ndarray]], query: np.ndarray) -> np.ndarray:
        """Full-training refit: each meta learner is fitted on the outer CV predictions below it."""
        if level == 0:
            return self.predict(0, np.arange(len(self.y)), query)
        meta = Ridge(alpha=self.alphas[level - 1]).fit(self.cross_validate(level - 1, folds), self.y)
        return meta.predict(self.refit(level - 1, folds, query)).reshape(-1, 1)


def _rmse(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.ravel(left) - np.ravel(right)) ** 2)))


@pytest.fixture
def cohort() -> tuple[SpectroDataset, np.ndarray, np.ndarray]:
    x, y = make_regression(n_samples=72, n_features=6, noise=5, random_state=3)
    y += 300  # A missing intercept or a zero-filled feature must be visible.
    dataset = SpectroDataset("nested_stack")
    dataset.add_samples(x[:_N_TRAIN], {"partition": "train"})
    dataset.add_samples(x[_N_TRAIN:], {"partition": "test"})
    dataset.add_targets(y)
    return dataset, x, y


def _assert_fold_rows(rows: list[dict[str, Any]], expected: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    folds = {str(row["fold_id"]): row for row in rows if row["partition"] == "val" and str(row["fold_id"]).removeprefix("fold").isdigit()}
    assert folds.keys() == expected.keys()
    for fold, (validation, points) in expected.items():
        by_sample = dict(zip(validation.tolist(), np.ravel(points), strict=True))
        assert sorted(folds[fold]["sample_indices"]) == sorted(by_sample)
        np.testing.assert_allclose(
            np.ravel(folds[fold]["y_pred"]), [by_sample[sample] for sample in folds[fold]["sample_indices"]], rtol=1e-9,
        )


@pytest.mark.parametrize("levels", [1, 2, 4])
def test_every_meta_level_scores_nested_oof_and_the_refit_replays(tmp_path, cohort, levels: int) -> None:
    dataset, x, y = cohort
    splitter = KFold(2, shuffle=True, random_state=3)
    pipeline: list[Any] = [splitter, Ridge(alpha=5.0)]
    source = "Ridge"
    for level in range(1, levels + 1):
        pipeline.append({"model": MetaModel(
            Ridge(alpha=_LEVEL_ALPHAS[level - 1]), source_models=[source], name=f"meta{level}",
        )})
        source = f"meta{level}"

    x_train, y_train, x_test, y_test = x[:_N_TRAIN], y[:_N_TRAIN], x[_N_TRAIN:], y[_N_TRAIN:]
    folds = list(splitter.split(x_train))
    stack = _NestedStack(x_train, y_train, [lambda: Ridge(alpha=5.0)], _LEVEL_ALPHAS)
    with nirs4all.run(pipeline, dataset, workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        for level, name in enumerate(["Ridge", *(f"meta{level}" for level in range(1, levels + 1))]):
            (average,), (test,) = (result.filter(model_name=name, partition=part, fold_id=fold) for part, fold in (("val", "avg"), ("test", "final")))
            assert average["val_score"] == pytest.approx(_rmse(stack.cross_validate(level, folds), y_train), rel=1e-9)
            assert test["test_score"] == pytest.approx(_rmse(stack.refit(level, folds, x_test), y_test), rel=1e-9)
        rows = result.filter(model_name=source)
        _assert_fold_rows(rows, {
            f"fold{fold}": (validation, stack.predict(levels, train, x_train[validation]))
            for fold, (train, validation) in enumerate(folds)
        })
        assert result.cv_best_score == pytest.approx(_rmse(stack.cross_validate(levels, folds), y_train), rel=1e-9)
        expected = stack.refit(levels, folds, x_test).ravel()
        (final,) = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"]
        assert list(final["sample_indices"]) == list(range(_N_TRAIN, len(y)))
        np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=1e-9)
        archive = result.export(tmp_path / "stack.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x_test).y_pred), expected, rtol=1e-6)


def test_the_scope_of_all_branches_gives_every_base_prediction_to_the_meta_learner(tmp_path, cohort) -> None:
    dataset, x, y = cohort
    splitter = KFold(2, shuffle=True, random_state=3)
    factories: list[Callable[[], Any]] = [lambda: PLSRegression(n_components=2), lambda: Ridge(alpha=100.0)]
    steps = [{"branch": {"pls": [{"model": factories[0]()}], "ridge": [{"model": factories[1]()}]}}]
    meta = MetaModel(Ridge(alpha=0.1), stacking_config=StackingConfig(branch_scope=BranchScope.ALL_BRANCHES))

    x_train, y_train, x_test = x[:_N_TRAIN], y[:_N_TRAIN], x[_N_TRAIN:]
    folds = list(splitter.split(x_train))
    stack = _NestedStack(x_train, y_train, factories, (0.1,))
    other = _NestedStack(x_train, y_train, factories[:1], (0.1,))
    with nirs4all.run([splitter, *steps, {"model": meta}], dataset, workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        rows = [row for row in result.predictions.filter_predictions() if row["model_name"] == "MetaModel_Ridge"]
        _assert_fold_rows(rows, {
            f"fold{fold}": (validation, stack.predict(1, train, x_train[validation]))
            for fold, (train, validation) in enumerate(folds)
        })
        expected = stack.refit(1, folds, x_test).ravel()
        assert np.max(np.abs(expected - other.refit(1, folds, x_test).ravel())) > 1
        (final,) = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"]
        np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=1e-9)

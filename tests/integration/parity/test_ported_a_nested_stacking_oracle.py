"""Stacked meta-models recomputed with direct sklearn fits.

The historical tests checked chained, scoped and partially covered meta-models
only through finite scores and replay. These tests recompute every fold
prediction, every level score and the refit without calling the SDK or DAG-ML.
The meta learner must see out-of-fold base predictions only, at every depth.
Published SDK 1.10.0 gives the same values on float32-rounded targets.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.models.meta import BranchScope, CoverageStrategy, MetaModel, StackingConfig

from ._dagml_cli import dagml_cli_path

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
    return dataset, x.astype(np.float32), y


def _select_transport(monkeypatch: pytest.MonkeyPatch, mechanism: str) -> None:
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")


def _assert_fold_rows(rows: list[dict[str, Any]], expected: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    folds = {str(row["fold_id"]): row for row in rows if row["partition"] == "val" and str(row["fold_id"]).isdigit()}
    assert folds.keys() == expected.keys()
    for fold, (validation, points) in expected.items():
        by_sample = dict(zip(validation.tolist(), np.ravel(points), strict=True))
        assert sorted(folds[fold]["sample_indices"]) == sorted(by_sample)
        np.testing.assert_allclose(
            np.ravel(folds[fold]["y_pred"]), [by_sample[sample] for sample in folds[fold]["sample_indices"]], rtol=1e-9,
        )


@pytest.mark.parametrize(("levels", "mechanism"), [(1, "in_process"), (2, "in_process"), (2, "subprocess"), (4, "in_process"), (4, "subprocess")])
def test_every_meta_level_scores_nested_oof_and_the_refit_replays(tmp_path, monkeypatch, cohort, levels: int, mechanism: str) -> None:
    _select_transport(monkeypatch, mechanism)
    dataset, x, y = cohort
    splitter = KFold(2, shuffle=True, random_state=3)
    pipeline: list[Any] = [splitter, Ridge(alpha=5.0)]
    source = "Ridge"
    for level in range(1, levels + 1):
        pipeline.append({"model": MetaModel(
            Ridge(alpha=_LEVEL_ALPHAS[level - 1]), source_models=[source], name=f"meta{level}",
            stacking_config=StackingConfig(max_level=4),
        )})
        source = f"meta{level}"

    x_train, y_train, x_test, y_test = x[:_N_TRAIN], y[:_N_TRAIN], x[_N_TRAIN:], y[_N_TRAIN:]
    folds = list(splitter.split(x_train))
    stack = _NestedStack(x_train, y_train, [lambda: Ridge(alpha=5.0)], _LEVEL_ALPHAS)
    with nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        reports = {
            (report["producer_node"], report["partition"], report.get("fold_id")): report["metrics"]["rmse"]
            for report in result._dagml_score_set["reports"]  # noqa: SLF001 - intermediate levels have no public row.
        }
        nodes = ["branch:0.node:0", "merge:stack", *(f"merge:stack.level{level}" for level in range(2, levels + 1))]
        for level, node in enumerate(nodes):
            assert reports[node, "validation", "avg"] == pytest.approx(_rmse(stack.cross_validate(level, folds), y_train), rel=1e-9)
            assert reports[node, "test", None] == pytest.approx(_rmse(stack.refit(level, folds, x_test), y_test), rel=1e-9)

        rows = result.predictions.filter_predictions(load_arrays=True)
        _assert_fold_rows(rows, {
            str(fold): (validation, stack.predict(levels, train, x_train[validation]))
            for fold, (train, validation) in enumerate(folds)
        })
        assert result.cv_best_score == pytest.approx(_rmse(stack.cross_validate(levels, folds), y_train), rel=1e-9)
        expected = stack.refit(levels, folds, x_test).ravel()
        (final,) = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"]
        assert final["sample_indices"] == list(range(_N_TRAIN, len(y)))
        np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=1e-9)
        archive = result.export(tmp_path / "stack.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x_test).y_pred), expected, rtol=1e-6)


@pytest.mark.parametrize("scope", ["specified", "all_branches"])
def test_branch_scope_decides_which_base_predictions_reach_the_meta_learner(tmp_path, cohort, scope: str) -> None:
    dataset, x, y = cohort
    splitter = KFold(2, shuffle=True, random_state=3)
    factories: list[Callable[[], Any]] = [lambda: PLSRegression(n_components=2), lambda: Ridge(alpha=100.0)]
    if scope == "specified":
        used = factories[:1]
        steps: list[Any] = [factory() for factory in factories]
        meta = MetaModel(Ridge(alpha=0.1), source_models=["PLSRegression"], stacking_config=StackingConfig(branch_scope=BranchScope.SPECIFIED))
    else:
        used = factories
        steps = [{"branch": {"pls": [{"model": factories[0]()}], "ridge": [{"model": factories[1]()}]}}]
        meta = MetaModel(Ridge(alpha=0.1), stacking_config=StackingConfig(branch_scope=BranchScope.ALL_BRANCHES))

    x_train, y_train, x_test = x[:_N_TRAIN], y[:_N_TRAIN], x[_N_TRAIN:]
    folds = list(splitter.split(x_train))
    stack = _NestedStack(x_train, y_train, used, (0.1,))
    other = _NestedStack(x_train, y_train, factories if scope == "specified" else factories[:1], (0.1,))
    with nirs4all.run([splitter, *steps, {"model": meta}], dataset, engine="dag-ml", workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        rows = [row for row in result.predictions.filter_predictions(load_arrays=True) if row["model_name"] == "MetaModel_Ridge"]
        views = {row["branch_id"] for row in rows}
        for view in views:
            _assert_fold_rows([row for row in rows if row["branch_id"] == view], {
                str(fold): (validation, stack.predict(1, train, x_train[validation]))
                for fold, (train, validation) in enumerate(folds)
            })
        expected = stack.refit(1, folds, x_test).ravel()
        assert np.max(np.abs(expected - other.refit(1, folds, x_test).ravel())) > 1
        finals = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"]
        assert len(finals) == len(views)
        for row in finals:
            np.testing.assert_allclose(np.ravel(row["y_pred"]), expected, rtol=1e-9)


@pytest.mark.parametrize("strategy", [
    CoverageStrategy.STRICT, CoverageStrategy.DROP_INCOMPLETE, CoverageStrategy.IMPUTE_MEAN, CoverageStrategy.IMPUTE_ZERO, CoverageStrategy.IMPUTE_FOLD_MEAN,
])
def test_partial_outer_coverage_never_puts_imputed_rows_in_the_meta_fit(tmp_path, cohort, strategy: CoverageStrategy) -> None:
    """Complete inner predictions replace the sparse outer ones that the private pre-1.7 engine dropped or filled."""
    dataset, x, y = cohort
    splitter = ShuffleSplit(n_splits=3, test_size=0.2, random_state=42)
    x_train, y_train, x_test, y_test = x[:_N_TRAIN], y[:_N_TRAIN], x[_N_TRAIN:], y[_N_TRAIN:]
    folds = list(splitter.split(x_train))
    covered = {int(row) for _, validation in folds for row in validation}
    assert 0.3 < len(covered) / _N_TRAIN < 0.8
    ratio = 1.0 if strategy == CoverageStrategy.STRICT else 0.3  # STRICT accepts partial outer coverage and checks no share
    pipeline = [
        splitter, PLSRegression(n_components=2), Ridge(alpha=100.0),
        {"model": MetaModel(Ridge(alpha=1.0), stacking_config=StackingConfig(coverage_strategy=strategy, min_coverage_ratio=ratio))},
    ]
    stack = _NestedStack(x_train, y_train, [lambda: PLSRegression(n_components=2), lambda: Ridge(alpha=100.0)], (1.0,))
    with nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        rows = result.predictions.filter_predictions(load_arrays=True)
        by_fold = {
            str(fold): (validation, stack.predict(1, train, x_train[validation]))
            for fold, (train, validation) in enumerate(folds)
        }
        _assert_fold_rows(rows, by_fold)
        # A row validated by several folds contributes its mean prediction once.
        repeated: dict[int, list[float]] = {row: [] for row in sorted(covered)}
        for validation, points in by_fold.values():
            for row, point in zip(validation, np.ravel(points), strict=True):
                repeated[int(row)].append(float(point))
        pooled = np.array([np.mean(points) for points in repeated.values()])
        assert result.cv_best_score == pytest.approx(_rmse(pooled, y_train[list(repeated)]), rel=1e-9)
        expected = stack.predict(1, np.arange(_N_TRAIN), x_test).ravel()
        (final,) = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"]
        np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=1e-9)
        assert result.best_rmse == pytest.approx(_rmse(expected, y_test), rel=1e-9)

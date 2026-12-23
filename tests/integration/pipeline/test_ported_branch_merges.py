"""Merged branches: the terminal model must see exactly the declared columns, fitted in its own scope.

Replaces the 1.10.0 merge tests, which checked only that a merged pipeline returned rows. An independent
scikit-learn computation rebuilds every merged matrix: branch transforms fitted on the training rows,
out-of-fold predictions produced inside those rows, model selection, reductions and the original block.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from n4m.roles import FirstDerivative
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate
from nirs4all.pipeline.dagml.rt import RtError

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 48, 60
TOLERANCE = 5e-6
Rows = np.ndarray
Folds = Sequence[tuple[Rows, Rows]]


@dataclass
class Branch:
    """One authored branch: transforms, then alternative models fitted on their output."""

    transforms: list[Any]
    models: list[Any] = field(default_factory=list)

    def steps(self) -> list[Any]:
        return [*map(clone, self.transforms), *({"model": clone(model)} for model in self.models)]


@dataclass
class Case:
    splitter: Any
    branches: list[Branch]
    merge: Any
    terminals: list[Any]
    # Declared columns: ("original",), ("features", branch) or ("predictions", branch, select, metric, aggregate).
    columns: list[tuple[Any, ...]]
    prefix: list[Any] = field(default_factory=list)
    names: tuple[str, ...] | None = None


def _kfold() -> KFold:
    return KFold(n_splits=3, shuffle=True, random_state=42)


def _shuffle(n_splits: int = 2) -> ShuffleSplit:
    return ShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=42)


def _pls(*components: int) -> list[PLSRegression]:
    return [PLSRegression(n_components=n) for n in components]


def _predictions(branch: int, select: Any = "all", metric: str = "rmse", aggregate: str = "separate") -> tuple[Any, ...]:
    return "predictions", branch, select, metric, aggregate


SNV, MSC, SG = StandardNormalVariate(), roles.MSC(), SavitzkyGolay()
SNV_ONLY, MSC_ONLY, SG_ONLY = Branch([SNV]), Branch([MSC]), Branch([SG])

FEATURES: dict[str, Case] = {
    "two": Case(_shuffle(3), [SNV_ONLY, MSC_ONLY], "features", [Ridge()], [("features", 0), ("features", 1)]),
    "two-named": Case(_shuffle(3), [SNV_ONLY, MSC_ONLY], "features", [Ridge()], [("features", 0), ("features", 1)], names=("z", "a")),
    "three": Case(_shuffle(3), [SNV_ONLY, MSC_ONLY, SG_ONLY], "features", [Ridge()], [("features", 0), ("features", 1), ("features", 2)]),
    "two-of-three": Case(_shuffle(3), [SNV_ONLY, MSC_ONLY, SG_ONLY], {"features": [0, 2]}, [Ridge()], [("features", 0), ("features", 2)]),
    "one-of-two": Case(_shuffle(3), [SNV_ONLY, MSC_ONLY], {"features": [0]}, [Ridge()], [("features", 0)]),
    "one-methods-chain-of-two": Case(_shuffle(3), [MSC_ONLY, Branch([roles.SNV(), StandardScaler()])], {"features": [1]}, [Ridge()], [("features", 1)]),
    "chains": Case(_shuffle(3), [Branch([SNV, StandardScaler()]), Branch([MSC, MinMaxScaler()])], "features", [Ridge()],
                   [("features", 0), ("features", 1)]),
    "different-widths": Case(_shuffle(3), [Branch([SNV, PCA(4)]), Branch([MSC, PCA(9)])], "features", [Ridge()],
                             [("features", 0), ("features", 1)]),
    "pls": Case(_shuffle(3), [SNV_ONLY, MSC_ONLY], "features", _pls(5), [("features", 0), ("features", 1)]),
    "two-terminals": Case(_shuffle(3), [SNV_ONLY, MSC_ONLY], "features", [Ridge(), *_pls(5)], [("features", 0), ("features", 1)]),
    "original": Case(_shuffle(), [SNV_ONLY], {"features": "all", "include_original": True}, [Ridge()],
                     [("original",), ("features", 0)], prefix=[MinMaxScaler()]),
}

_PLS5, _MSC_PLS5 = Branch([SNV], _pls(5)), Branch([MSC], _pls(5))
_MSC_RIDGE = Branch([MSC], [Ridge(alpha=1.0)])
_THREE_PLS = Branch([SNV], _pls(3, 5, 7))

PREDICTIONS: dict[str, Case] = {
    "two": Case(_kfold(), [_PLS5, _MSC_PLS5], "predictions", [Ridge()], [_predictions(0), _predictions(1)]),
    "two-shuffled": Case(_shuffle(), [_PLS5, _MSC_PLS5], "predictions", [Ridge()], [_predictions(0), _predictions(1)]),
    "three-lasso": Case(_kfold(), [_PLS5, Branch([MSC], _pls(3)), Branch([SG], [Ridge()])], "predictions", [Lasso(alpha=0.1, tol=1e-12)],
                        [_predictions(0), _predictions(1), _predictions(2)]),
    "two-of-three": Case(_kfold(), [_PLS5, Branch([MSC], [Ridge(alpha=0.1)]), Branch([SG], _pls(3))], {"predictions": [0, 2]}, [Ridge()],
                         [_predictions(0), _predictions(2)]),
    "two-models-in-a-branch": Case(_kfold(), [Branch([SNV], [*_pls(5), Ridge(alpha=0.5)]), Branch([MSC], _pls(3))], "predictions",
                                   [Lasso(alpha=0.1, tol=1e-12)], [_predictions(0), _predictions(1)]),
    "three-and-one-models": Case(_kfold(), [_THREE_PLS, _MSC_RIDGE], "predictions", [LinearRegression()], [_predictions(0), _predictions(1)]),
    "indices": Case(_shuffle(), [_PLS5, _MSC_RIDGE], {"predictions": [0, 1]}, [LinearRegression()], [_predictions(0), _predictions(1)]),
    "select-all": Case(_shuffle(), [_PLS5, _MSC_RIDGE], {"predictions": [{"branch": 0, "select": "all"}, {"branch": 1, "select": "all"}]},
                       [LinearRegression()], [_predictions(0), _predictions(1)]),
    "select-best": Case(_shuffle(), [_PLS5, _MSC_RIDGE], {"predictions": [
        {"branch": 0, "select": "best", "metric": "rmse"}, {"branch": 1, "select": "best", "metric": "rmse"}]},
        [LinearRegression()], [_predictions(0, 1), _predictions(1, 1)]),
    "best-of-one": Case(_shuffle(), [_PLS5], {"predictions": [{"branch": 0, "select": "best", "metric": "rmse"}]}, [LinearRegression()],
                        [_predictions(0, 1)]),
    "top-two": Case(_shuffle(), [_THREE_PLS], {"predictions": [{"branch": 0, "select": {"top_k": 2}, "metric": "rmse"}]},
                    [LinearRegression()], [_predictions(0, 2)]),
    "top-k-above-available": Case(_shuffle(), [_PLS5], {"predictions": [{"branch": 0, "select": {"top_k": 10}, "metric": "rmse"}]},
                                  [LinearRegression()], [_predictions(0, 10)]),
    "separate": Case(_shuffle(), [_PLS5, _MSC_RIDGE], {"predictions": [{"branch": 0, "aggregate": "separate"}, {"branch": 1, "aggregate": "separate"}]},
                     [LinearRegression()], [_predictions(0), _predictions(1)]),
    "mean": Case(_shuffle(), [_THREE_PLS], {"predictions": [{"branch": 0, "aggregate": "mean"}]}, [LinearRegression()],
                 [_predictions(0, aggregate="mean")]),
    "mean-five-folds": Case(_shuffle(5), [Branch([SNV], _pls(5, 7))], {"predictions": [{"branch": 0, "aggregate": "mean"}]}, [LinearRegression()],
                            [_predictions(0, aggregate="mean")]),
    "weighted-mean": Case(_shuffle(), [_THREE_PLS], {"predictions": [{"branch": 0, "aggregate": "weighted_mean", "metric": "rmse"}]},
                          [LinearRegression()], [_predictions(0, aggregate="weighted_mean")]),
    "mean-and-separate": Case(_kfold(), [_THREE_PLS, _MSC_RIDGE], {"predictions": [
        {"branch": 0, "aggregate": "mean"}, {"branch": 1, "aggregate": "separate"}]}, [LinearRegression()],
        [_predictions(0, aggregate="mean"), _predictions(1)]),
    "best-and-mean": Case(_shuffle(), [Branch([SNV], _pls(3, 5)), Branch([MSC], [Ridge(alpha=0.5), Ridge(alpha=1.0)])], {"predictions": [
        {"branch": 0, "select": "best", "metric": "rmse", "aggregate": "separate"}, {"branch": 1, "select": "all", "aggregate": "mean"}]},
        [LinearRegression()], [_predictions(0, 1), _predictions(1, aggregate="mean")]),
    "mean-of-top-two": Case(_shuffle(), [Branch([SNV], _pls(2, 4, 6, 8))], {"predictions": [
        {"branch": 0, "select": {"top_k": 2}, "metric": "rmse", "aggregate": "mean"}]}, [LinearRegression()],
        [_predictions(0, 2, aggregate="mean")]),
    **{f"best-by-{metric}": Case(_shuffle(), [Branch([SNV], _pls(1, 3, 5))], {"predictions": [{"branch": 0, "select": "best", "metric": metric}]},
                                 [LinearRegression()], [_predictions(0, 1, metric)]) for metric in ("rmse", "mae", "r2")},
    "original": Case(_kfold(), [_PLS5, Branch([MSC], _pls(3))], {"predictions": "all", "include_original": True}, [Ridge()],
                     [("original",), _predictions(0), _predictions(1)]),
}


def _select(branch: int, select: Any = "all", metric: str = "rmse") -> dict[str, Any]:
    return {"branch": branch, "select": select, "metric": metric}


_PCA6 = Branch([MSC, PCA(6)])

MIXED: dict[str, Case] = {
    "predictions-then-features": Case(_kfold(), [_PLS5, Branch([MSC, StandardScaler()])], {"predictions": [_select(0)], "features": [1]}, [Ridge()],
                                      [_predictions(0), ("features", 1)]),
    "features-then-predictions": Case(_kfold(), [Branch([SNV, PCA(6)]), _MSC_PLS5], {"features": [0], "predictions": [_select(1)]}, [Ridge()],
                                      [_predictions(1), ("features", 0)]),
    "two-feature-branches": Case(_kfold(), [_PLS5, _PCA6, Branch([SG, StandardScaler()])], {"predictions": [_select(0)], "features": [1, 2]}, [Ridge()],
                                 [_predictions(0), ("features", 1), ("features", 2)]),
    "two-prediction-branches": Case(_kfold(), [_PLS5, Branch([MSC], [Ridge(alpha=0.5)]), Branch([SG, PCA(8)])],
                                    {"predictions": [_select(0), _select(1)], "features": [2]}, [Ridge()],
                                    [_predictions(0), _predictions(1), ("features", 2)]),
}

# The same merges with several models in the prediction branch.
MIXED_CANDIDATES: dict[str, Case] = {
    "best": Case(_kfold(), [_THREE_PLS, _PCA6], {"predictions": [_select(0, "best")], "features": [1]}, [Ridge()],
                 [_predictions(0, 1), ("features", 1)]),
    "best-derivative": Case(_kfold(), [Branch([SNV, FirstDerivative(delta=1.0, edge_order=2)], _pls(5, 10)), _PCA6],
                            {"predictions": [_select(0, "best")], "features": [1]}, [Ridge(alpha=0.5)], [_predictions(0, 1), ("features", 1)]),
}

# Documented (user_guide/pipelines/merging.md) and run by the private engine of the 1.10.0 test suite.
# Published 1.10.0 refused them before any fit.
REFUSED: dict[str, Case] = {
    "features-original": FEATURES.pop("original"),
    "features-two-terminals": FEATURES.pop("two-terminals"),
    "predictions-original": PREDICTIONS.pop("original"),
    "predictions-two-of-three": PREDICTIONS.pop("two-of-three"),
    "predictions-indices": PREDICTIONS.pop("indices"),
    **{f"one-branch-{name}": PREDICTIONS.pop(name) for name in (
        "best-of-one", "top-two", "top-k-above-available", "mean", "mean-five-folds", "weighted-mean", "mean-of-top-two",
        "best-by-rmse", "best-by-mae", "best-by-r2")},
    "mixed-indices": Case(_kfold(), [_PLS5, SG_ONLY], {"predictions": [0], "features": [1]}, [Ridge()], [_predictions(0), ("features", 1)]),
    "mixed-mean": Case(_kfold(), [Branch([SNV], _pls(3, 5)), Branch([MSC, StandardScaler()])],
                       {"predictions": [{"branch": 0, "select": "all", "aggregate": "mean"}], "features": [1]}, [Ridge()],
                       [_predictions(0, aggregate="mean"), ("features", 1)]),
    "mixed-mean-of-two-classes": Case(_kfold(), [Branch([SNV], [*_pls(5), Ridge(alpha=0.1)]), Branch([MSC, MinMaxScaler()])],
                                      {"predictions": [{"branch": 0, "aggregate": "mean"}], "features": [1]}, [Ridge(alpha=1e-3)],
                                      [_predictions(0, aggregate="mean"), ("features", 1)]),
    "mixed-original": Case(_kfold(), [_PLS5, _PCA6], {"predictions": [_select(0)], "features": [1], "include_original": True}, [Ridge()],
                           [("original",), _predictions(0), ("features", 1)]),
}

# Every refused one-branch selection has a supported form: the same selector beside a second branch.
for _name, _case in list(REFUSED.items()):
    if _name.startswith("one-branch-"):
        PREDICTIONS[_name.removeprefix("one-branch-")] = replace(
            _case, branches=[*_case.branches, _MSC_RIDGE], columns=[*_case.columns, _predictions(1)],
            merge={"predictions": [*_case.merge["predictions"], {"branch": 1, "select": "all"}]})
REFUSED["two-branches-top-k-above-available"] = PREDICTIONS.pop("top-k-above-available")
REFUSED["predictions-original-resampled-folds"] = replace(REFUSED["predictions-original"], splitter=_shuffle())
REFUSED["one-feature-branch"] = Case(_shuffle(3), [Branch([PCA(4)])], "features", [Ridge()], [("features", 0)])
REFUSED["predictions-two-terminals"] = replace(REFUSED["predictions-two-of-three"], terminals=[Ridge(), *_pls(2)])
# A seeded forest reads its columns in order: original features, branch features, predictions.
REFUSED["mixed-original-order"] = replace(
    REFUSED["mixed-original"], terminals=[RandomForestRegressor(n_estimators=5, random_state=0)], columns=[("original",), ("features", 1), _predictions(0)])
PREDICTIONS["two-of-three-selectors"] = replace(REFUSED["predictions-two-of-three"], merge={"predictions": [{"branch": 0}, {"branch": 2}]})


@pytest.fixture(scope="module")
def cohort() -> tuple[Rows, Rows, Rows]:
    rng = np.random.default_rng(42)
    x = (rng.normal(size=(TOTAL, 24)) + np.linspace(1, 4, 24)).astype(np.float32)
    y = x[:, :5].sum(axis=1) + 0.4 * x[:, 7] ** 2 + rng.normal(scale=0.1, size=TOTAL)
    unseen = (rng.normal(size=(7, 24)) + np.linspace(1, 4, 24)).astype(np.float32)
    return x, y, unseen


def _inner_folds(ids: Rows) -> Folds:
    """Two folds inside the training rows, alternating over the sorted sample identities."""
    order = np.asarray(sorted(ids, key=lambda index: f"s{index}"))
    return [(order[1::2], order[::2]), (order[::2], order[1::2])]


_SCORE: dict[str, Callable[..., float]] = {
    "rmse": root_mean_squared_error, "mae": mean_absolute_error, "r2": lambda truth, points: -r2_score(truth, points),
}


def _terminal_points(case: Case, terminal: Any, x: Rows, y: Rows, fit: Rows, splits: Folds, ranking: Folds, evaluate: Rows) -> Rows:
    """Fit the merge and its terminal on ``fit``.

    ``splits`` supply its out-of-fold columns; ``ranking`` the errors that select and weight branch models.
    """
    train_blocks, future_blocks = [], []

    def fitted(steps: list[Any], ids: Rows) -> Any:
        return make_pipeline(*(clone(step) for step in [*case.prefix, *steps])).fit(x[ids], y[ids])

    for column in case.columns:
        if column[0] == "original":
            model = fitted([FunctionTransformer()], fit)
            train_blocks.append(model.transform(x[fit]))
            future_blocks.append(model.transform(evaluate))
        elif column[0] == "features":
            model = fitted(case.branches[column[1]].transforms, fit)
            train_blocks.append(model.transform(x[fit]))
            future_blocks.append(model.transform(evaluate))
        else:
            _, index, select, metric, aggregate = column
            branch = case.branches[index]
            points = np.full((len(x), len(branch.models)), np.nan)
            future = np.empty((len(evaluate), len(branch.models)))
            errors = np.empty((len(ranking), len(branch.models)))
            for candidate, estimator in enumerate(branch.models):
                for inner_fit, inner_validation in splits:
                    points[inner_validation, candidate] = np.ravel(
                        fitted([*branch.transforms, estimator], inner_fit).predict(x[inner_validation]))
                for fold, (ranked_fit, ranked) in enumerate(ranking):
                    measured = np.ravel(fitted([*branch.transforms, estimator], ranked_fit).predict(x[ranked]))
                    errors[fold, candidate] = _SCORE[metric](y[ranked], measured)
                future[:, candidate] = np.ravel(fitted([*branch.transforms, estimator], fit).predict(evaluate))
            error = errors.mean(axis=0)
            kept = np.arange(len(error)) if select == "all" else np.argsort(error, kind="stable")[:select]
            assert not np.isnan(points[fit]).any()
            oof, future = points[fit][:, kept], future[:, kept]
            if aggregate != "separate":
                weights = 1 / (error[kept] + 1e-10) if aggregate == "weighted_mean" else None
                oof = np.average(oof, axis=1, weights=weights)[:, None]
                future = np.average(future, axis=1, weights=weights)[:, None]
            train_blocks.append(oof)
            future_blocks.append(future)
    matrix = np.hstack(train_blocks).astype(float)
    return np.ravel(clone(terminal).fit(matrix, y[fit]).predict(np.hstack(future_blocks).astype(float)))


def _pipeline(case: Case) -> list[Any]:
    branches: Any = [branch.steps() for branch in case.branches]
    if case.names:
        branches = dict(zip(case.names, branches, strict=True))
    return [case.splitter, *map(clone, case.prefix), {"branch": branches}, {"merge": case.merge},
            *({"model": clone(terminal)} for terminal in case.terminals)]


def _check(row: dict[str, Any], ids: Rows, expected: Rows, y: Rows) -> None:
    indices = np.asarray(row["sample_indices"])
    assert sorted(indices) == sorted(ids)
    aligned = np.asarray([dict(zip(ids, expected, strict=True))[index] for index in indices])
    np.testing.assert_array_equal(np.ravel(row["y_true"]), y[indices])
    np.testing.assert_allclose(np.ravel(row["y_pred"]), aligned, rtol=TOLERANCE, atol=TOLERANCE)
    assert row[f"{row['partition']}_score"] == pytest.approx(root_mean_squared_error(y[indices], aligned), abs=TOLERANCE)


def _check_merge(case: Case, cohort: tuple[Rows, Rows, Rows], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **options: Any) -> None:
    x, y, unseen = cohort
    train, test = np.arange(TRAIN), np.arange(TRAIN, TOTAL)
    folds = list(case.splitter.split(x[:TRAIN]))
    # REFIT ranks branch models on the outer validation folds. A partition also supplies the terminal
    # columns; repeated or partial validation cannot, so they come from two folds of the training rows.
    refit_splits = folds if isinstance(case.splitter, KFold) else _inner_folds(train)
    fold_scores = []
    with nirs4all.run(_pipeline(case), (x, y, {"train": TRAIN}), engine="dag-ml", workspace_path=tmp_path / "workspace",
                      save_charts=False, verbose=0, **options) as result:
        rows = result.predictions.to_dicts()
        for terminal in case.terminals:
            mine = {(row["partition"], str(row["fold_id"])): row for row in rows
                    if not row["branch_name"] and row["model_name"].removeprefix("MetaModel_") == type(terminal).__name__}
            scores = []
            for fold, (fit, validation) in enumerate(folds):
                expected = _terminal_points(case, terminal, x, y, fit, _inner_folds(fit), _inner_folds(fit), x[validation])
                _check(mine["val", str(fold)], validation, expected, y)
                scores.append(root_mean_squared_error(y[validation], expected))
            _check(mine["test", "final"], test, _terminal_points(case, terminal, x, y, train, refit_splits, folds, x[test]), y)
            fold_scores.append(np.mean(scores))
        winner = case.terminals[int(np.argmin(fold_scores))]
        assert result.best_final["model_name"].removeprefix("MetaModel_") == type(winner).__name__
        assert not result.best_final["branch_name"]
        archive = result.export(tmp_path / "merged.n4a")

    for cls in (StandardNormalVariate, roles.MSC, SavitzkyGolay, FirstDerivative, StandardScaler, MinMaxScaler, PCA, PLSRegression, Ridge, Lasso, LinearRegression):
        monkeypatch.setattr(cls, "fit", lambda *args, **kwargs: pytest.fail("prediction fitted an operator"))
    ids = [f"unseen-{index}" for index in reversed(range(len(unseen)))]
    replay = nirs4all.predict(archive, {"X": unseen[::-1], "sample_ids": ids}, verbose=0)
    monkeypatch.undo()
    assert replay.sample_ids == ids
    expected = _terminal_points(case, winner, x, y, train, refit_splits, folds, unseen)
    np.testing.assert_allclose(np.ravel(replay.y_pred), expected[::-1], rtol=TOLERANCE, atol=TOLERANCE)


@pytest.mark.parametrize("name", FEATURES)
def test_feature_merge_fits_branches_inside_each_training_scope(name, cohort, tmp_path, monkeypatch) -> None:
    _check_merge(FEATURES[name], cohort, tmp_path, monkeypatch)


@pytest.mark.parametrize("name", PREDICTIONS)
def test_prediction_merge_stacks_out_of_fold_columns(name, cohort, tmp_path, monkeypatch) -> None:
    _check_merge(PREDICTIONS[name], cohort, tmp_path, monkeypatch)


@pytest.mark.parametrize("name", MIXED)
def test_mixed_merge_joins_out_of_fold_columns_and_features(name, cohort, tmp_path, monkeypatch) -> None:
    _check_merge(MIXED[name], cohort, tmp_path, monkeypatch)


@pytest.mark.parametrize("name", MIXED_CANDIDATES)
def test_mixed_merge_selects_among_branch_models(name, cohort, tmp_path, monkeypatch) -> None:
    _check_merge(MIXED_CANDIDATES[name], cohort, tmp_path, monkeypatch, save_artifacts=False)


# DAG-ML refuses these: a top_k above the number of models, and an average that joins features.
STILL_REFUSED = {"one-branch-top-k-above-available", "two-branches-top-k-above-available", "mixed-mean", "mixed-mean-of-two-classes"}


@pytest.mark.parametrize("name", [
    pytest.param(name, marks=pytest.mark.xfail(raises=(RtError, ValueError), strict=True, reason="documented merge form refused by DAG-ML"))
    if name in STILL_REFUSED else name for name in REFUSED])
def test_refused_merge_forms_match_recomputed_columns(name, cohort, tmp_path, monkeypatch) -> None:
    _check_merge(REFUSED[name], cohort, tmp_path, monkeypatch)


def test_mixed_merge_selecting_a_branch_model_can_be_saved(cohort, tmp_path, monkeypatch) -> None:
    _check_merge(MIXED_CANDIDATES["best"], cohort, tmp_path, monkeypatch)


# id: (branches or None, merge step). None of these may reach a terminal model.
INVALID: dict[str, tuple[list[Branch] | None, Any]] = {
    "features-without-branch": (None, "features"),
    "predictions-without-branch": (None, "predictions"),
    "feature-index-out-of-range": ([SNV_ONLY, MSC_ONLY], {"features": [0, 5]}),
    "prediction-index-out-of-range": ([_PLS5, _MSC_PLS5], {"predictions": [{"branch": 0}, {"branch": 5}]}),
    "predictions-without-model": ([SNV_ONLY, MSC_ONLY], "predictions"),
    "predictions-with-one-modelless-branch": ([_PLS5, MSC_ONLY], "predictions"),
    "selected-modelless-branch": ([_PLS5, MSC_ONLY], {"predictions": [{"branch": 0}, {"branch": 1}]}),
    "mixed-modelless-branch": ([SNV_ONLY, MSC_ONLY], {"predictions": [_select(0)], "features": [1]}),
    "unsafe-training-predictions": ([_PLS5, _MSC_PLS5], {"predictions": "all", "unsafe": True}),
}


@pytest.mark.parametrize("name", INVALID)
def test_invalid_merge_is_refused_before_the_terminal_fit(name, cohort, tmp_path, monkeypatch) -> None:
    """In particular ``unsafe`` in-sample prediction columns are never silently accepted."""
    x, y, _ = cohort
    branches, merge = INVALID[name]
    monkeypatch.setattr(LinearRegression, "fit", lambda *args, **kwargs: pytest.fail("an invalid merge was trained"))
    steps = [] if branches is None else [{"branch": [branch.steps() for branch in branches]}]
    with pytest.raises(RtError):
        nirs4all.run([_kfold(), *steps, {"merge": merge}, {"model": LinearRegression()}], (x, y, {"train": TRAIN}), engine="dag-ml",
                     workspace_path=tmp_path, save_charts=False, verbose=0)


def test_mixed_merge_refuses_training_rows_without_out_of_fold_predictions(cohort, tmp_path) -> None:
    """Published 1.10.0 refuses this too. The private engine of its test suite filled the rows with column means, then zeros."""
    x, y, _ = cohort
    case = replace(MIXED["predictions-then-features"], splitter=_shuffle())
    with pytest.raises(RtError, match="do not cover the refit sample universe"):
        nirs4all.run(_pipeline(case), (x, y, {"train": TRAIN}), engine="dag-ml", workspace_path=tmp_path, save_charts=False, verbose=0)

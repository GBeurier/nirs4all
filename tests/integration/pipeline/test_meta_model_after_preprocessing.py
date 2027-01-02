"""The stacking recipes of the user guide against nested scikit-learn fits.

Each base model fits the steps that precede it, on the rows of its own fit. The meta-model learns from
out-of-fold predictions, in target units: a target transform applies to the base models only.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, StandardScaler

import nirs4all
from nirs4all.operators.models import BranchScope, MetaModel, StackingConfig
from tests._core_reads import lines, numbers, predict_stored

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 60, 76
TOLERANCE = 5e-6
Rows = np.ndarray
Folds = Sequence[tuple[Rows, Rows]]
# A base model of the oracle: its feature steps, its target transform, its estimator.
Base = tuple[list[Any], Any, Any]


@pytest.fixture(scope="module")
def cohort() -> tuple[Rows, Rows]:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(TOTAL, 12)).cumsum(axis=1) + 5
    return x, 3 * (x[:, 3] - x[:, 8]) + 0.2 * x[:, 1] ** 2 + rng.normal(scale=0.3, size=TOTAL) + 40


def _splitter() -> KFold:
    return KFold(5, shuffle=True, random_state=42)


def _forest() -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=10, random_state=1)


def _halves(ids: Rows) -> Folds:
    """Two folds inside the training rows, alternating over the sorted sample identities."""
    order = np.asarray(sorted(ids, key=lambda index: f"s{index}"))
    return [(order[1::2], order[::2]), (order[::2], order[1::2])]


def _columns(bases: list[Base], x: Rows, y: Rows, fit: Rows, splits: Folds, query: Rows) -> tuple[Rows, Rows]:
    """Out-of-fold columns of the rows of ``fit``, and the columns of ``query`` from models fitted on all of ``fit``."""
    train, future = np.empty((len(y), len(bases))), np.empty((len(query), len(bases)))
    for column, (steps, target, estimator) in enumerate(bases):
        def fitted(ids: Rows, steps: list[Any] = steps, target: Any = target, estimator: Any = estimator) -> Any:
            chain = make_pipeline(*map(clone, steps), clone(estimator))
            return (TransformedTargetRegressor(chain, transformer=clone(target)) if target is not None else chain).fit(x[ids], y[ids])

        for inner, held_out in splits:
            train[held_out, column] = np.ravel(fitted(inner).predict(x[held_out]))
        future[:, column] = np.ravel(fitted(fit).predict(query))
    return train[fit], future


SCALE = MinMaxScaler()
QUANTILE = QuantileTransformer(n_quantiles=20)
PLS3, PLS5, PLS10 = (PLSRegression(count) for count in (3, 5, 10))
TWO: list[Base] = [([SCALE], None, PLS5), ([SCALE], None, _forest())]
ALL_BRANCHES = StackingConfig(branch_scope=BranchScope.ALL_BRANCHES)

# id: (steps, base models in column order, meta estimator). The meta estimators depend on the scale of their target.
CASES: dict[str, tuple[list[Any], list[Base], Any]] = {
    "guide-first-example": ([SCALE, _splitter(), PLS5, _forest(), {"model": MetaModel(Ridge(alpha=1.0))}], TWO, Ridge(alpha=1.0)),
    "named-sources": ([
        SCALE, _splitter(), {"model": PLS3, "name": "PLS_3"}, {"model": PLS5, "name": "PLS_5"}, {"model": PLS10, "name": "PLS_10"}, _forest(),
        {"model": MetaModel(Ridge(), source_models=["PLS_10", "PLS_3"])},
    ], [([SCALE], None, PLS10), ([SCALE], None, PLS3)], Ridge()),
    "target-transform": ([SCALE, {"y_processing": QUANTILE}, _splitter(), PLS5, Ridge(), {"model": MetaModel(Lasso(alpha=2.0))}],
                         [([SCALE], QUANTILE, PLS5), ([SCALE], QUANTILE, Ridge())], Lasso(alpha=2.0)),
    "steps-between-models": ([_splitter(), PLS5, StandardScaler(), Ridge(), {"y_processing": QUANTILE}, PCA(4), Ridge(alpha=2.0), {"model": MetaModel(Lasso(alpha=0.5))}],
                             [([], None, PLS5), ([StandardScaler()], None, Ridge()), ([StandardScaler(), PCA(4)], QUANTILE, Ridge(alpha=2.0))], Lasso(alpha=0.5)),
    "branches-after-target-transform": ([
        SCALE, {"y_processing": QUANTILE}, _splitter(), {"branch": [[PLS5], [PCA(4), Ridge()]]}, {"merge": "predictions"}, {"model": Lasso(alpha=2.0)},
    ], [([SCALE], QUANTILE, PLS5), ([SCALE, PCA(4)], QUANTILE, Ridge())], Lasso(alpha=2.0)),
    "branches-of-every-scope": ([
        SCALE, _splitter(), {"branch": [[PLS5], [PCA(4), Ridge()]]}, {"merge": "predictions"}, {"model": MetaModel(Ridge(), stacking_config=ALL_BRANCHES)},
    ], [([SCALE], None, PLS5), ([SCALE, PCA(4)], None, Ridge())], Ridge()),
}


def _meta_rows(result: Any, name: str) -> dict[tuple[str, str], dict[str, Any]]:
    return {(row["partition"], str(row["fold"])): row for row in lines(result) if row["name"] == name}


@pytest.mark.parametrize("name", CASES)
def test_guide_stack_equals_nested_fits_and_replays(name: str, cohort: Any, tmp_path: Path) -> None:
    x, y = cohort
    steps, bases, learner = CASES[name]
    train, test = np.arange(TRAIN), np.arange(TRAIN, TOTAL)
    folds = list(_splitter().split(train))
    unseen = x[TRAIN:][::-1] + 0.25

    def expected(fit: Rows, splits: Folds, query: Rows) -> Rows:
        columns, future = _columns(bases, x, y, fit, splits, query)
        return np.ravel(clone(learner).fit(columns, y[fit]).predict(future))

    with nirs4all.run(steps, (x, y, {"train": TRAIN}), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        final = result.best
        rows = _meta_rows(result, final.name)
        for fold, (fit, validation) in enumerate(folds):
            row = rows["cv", f"fold{fold}"]
            assert sorted(row["positions"]) == sorted(validation)
            np.testing.assert_allclose(np.ravel(row["predicted"]), expected(fit, _halves(fit), x[row["positions"]]), rtol=TOLERANCE, atol=TOLERANCE)
        row = rows["test", "refit"]
        assert sorted(row["positions"]) == sorted(test)
        np.testing.assert_allclose(np.ravel(row["predicted"]), expected(train, folds, x[row["positions"]]), rtol=TOLERANCE, atol=TOLERANCE)
        archive = result.export(tmp_path / "stack.n4a")
        run_id = result.best.run

    points = expected(train, folds, unseen)
    np.save(tmp_path / "unseen.npy", unseen)
    code = ("import json, sys, numpy as np, nirs4all; "
            "print(json.dumps(np.ravel(nirs4all.predict(sys.argv[1], np.load(sys.argv[2])).predicted).tolist()))")
    cold = subprocess.run([sys.executable, "-c", code, str(archive), str(tmp_path / "unseen.npy")], check=True, capture_output=True, text=True)
    np.testing.assert_allclose(json.loads(cold.stdout.splitlines()[-1]), points, rtol=TOLERANCE, atol=TOLERANCE)
    np.testing.assert_allclose(np.ravel(numbers(predict_stored(tmp_path / "workspace", run_id, unseen).predicted)), points, rtol=TOLERANCE, atol=TOLERANCE)

    moved = y[::-1].copy()
    again = nirs4all.retrain(archive, (x, moved, {"train": TRAIN}), mode="full", save_charts=False, verbose=0)
    columns, future = _columns(bases, x, moved, train, folds, x[again.best.predictions("test").positions])
    np.testing.assert_allclose(np.ravel(numbers(again.best.predictions("test").predicted)), np.ravel(clone(learner).fit(columns, moved[:TRAIN]).predict(future)), rtol=TOLERANCE, atol=TOLERANCE)


def test_second_level_reads_every_earlier_model(cohort: Any, tmp_path: Path) -> None:
    """Pattern 5 of the guide. The second meta-model learns from the base models and from the first meta-model."""
    x, y = cohort
    steps = [SCALE, _splitter(), {"model": PLS3, "name": "PLS_L0"}, {"model": PLS10, "name": "PLS10_L0"}, _forest(),
             {"model": MetaModel(Ridge(), source_models=["PLS_L0", "PLS10_L0"]), "name": "Meta_L1"}, {"model": MetaModel(Lasso(alpha=0.1)), "name": "Meta_L2"}]
    bases: list[Base] = [([SCALE], None, PLS3), ([SCALE], None, PLS10), ([SCALE], None, _forest())]
    with nirs4all.run(steps, (x, y, {"train": TRAIN}), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        row = _meta_rows(result, "Meta_L2")["test", "refit"]
    train, folds = np.arange(TRAIN), list(_splitter().split(np.arange(TRAIN)))
    query = x[row["positions"]]
    columns, future = _columns(bases, x, y, train, folds, query)
    # The first meta-model gives its out-of-fold column from a stack of its own inside each training fold.
    level_one = np.empty(TRAIN)
    for fit, validation in folds:
        inner, held_out = _columns(bases[:2], x, y, fit, _halves(fit), x[validation])
        level_one[validation] = Ridge().fit(inner, y[fit]).predict(held_out)
    last = Ridge().fit(columns[:, :2], y[:TRAIN]).predict(future[:, :2])
    points = Lasso(alpha=0.1).fit(np.column_stack([columns, level_one]), y[:TRAIN]).predict(np.column_stack([future, last]))
    np.testing.assert_allclose(np.ravel(row["predicted"]), points, rtol=1e-4, atol=1e-4)


def test_classifier_stack_after_a_scaler_reads_probabilities(cohort: Any, tmp_path: Path) -> None:
    """Pattern 6 of the guide."""
    x, continuous = cohort
    y = (continuous > np.median(continuous)).astype(int)
    splitter = StratifiedKFold(4, shuffle=True, random_state=0)
    models = [RandomForestClassifier(n_estimators=10, random_state=0), LinearDiscriminantAnalysis()]
    steps = [SCALE, splitter, *models, {"model": MetaModel(LogisticRegression(), use_proba=True)}]
    with nirs4all.run(steps, (x, y, {"train": TRAIN}), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        final = result.best
    columns, future = np.empty((TRAIN, 2)), np.empty((TOTAL - TRAIN, 2))
    for column, model in enumerate(models):
        for fit, held_out in splitter.split(x[:TRAIN], y[:TRAIN]):
            columns[held_out, column] = make_pipeline(clone(SCALE), clone(model)).fit(x[fit], y[fit]).predict_proba(x[held_out])[:, 1]
        future[:, column] = make_pipeline(clone(SCALE), clone(model)).fit(x[:TRAIN], y[:TRAIN]).predict_proba(x[final.predictions("test").positions])[:, 1]
    meta = LogisticRegression().fit(columns, y[:TRAIN])
    np.testing.assert_array_equal(np.ravel(numbers(final.predictions("test").predicted)), meta.predict(future))
    np.testing.assert_allclose(np.asarray(final.predictions("test").probabilities).reshape(-1, 2), meta.predict_proba(future), atol=1e-6)


def test_an_unknown_source_model_is_refused_before_any_fit(cohort: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = cohort
    monkeypatch.setattr(Ridge, "fit", lambda *args, **options: pytest.fail("a refused stack was trained"))
    steps = [SCALE, {"model": Ridge(), "name": "Base"}, {"model": Ridge(), "name": "R"}, {"model": MetaModel(Ridge(), source_models=["Ridge"])}]
    with pytest.raises(ValueError, match="(?s)Ridge.*Base.*R"):
        nirs4all.run([KFold(3), *steps], (x, y, {"train": TRAIN}), workspace_path=tmp_path, save_charts=False, verbose=0)

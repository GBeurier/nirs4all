"""Choices that Core runs and the SDK refused: with a fold file of one fold, and between whole branches whose features are merged.

One fold with choices is a validation set: its error chooses the candidate, and the final model learns from all its rows.
The expected values fit every candidate directly, with the estimators of ``n4m.roles`` or scikit-learn.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

import nirs4all

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 36, 42
ONE = [(list(range(24)), list(range(24, 36)))]
THREE = [([row for row in range(TRAIN) if row % 3 != fold], list(range(fold, TRAIN, 3))) for fold in range(3)]


def _n4m(method: str, **params: Any) -> dict[str, Any]:
    return {"class": f"n4m:{method}", "params": params}


SNV, NORMALIZE, DETREND = _n4m("preprocessing.scatter.snv"), _n4m("preprocessing.scaling.normalize"), _n4m("preprocessing.baselines.detrend", polyorder=1)
OPERATORS = [roles.SNV(), roles.Normalize(), roles.Detrend(polyorder=1)]
SCALERS = [StandardScaler(), MinMaxScaler(), RobustScaler()]
PLS = "models.pls.pls_regression"

CASES: dict[str, tuple[Any, list[Any], list[Any]]] = {
    "or": (
        ONE,
        [{"_or_": [_n4m("preprocessing.scatter.piecewise_snv", window_size=4), _n4m("preprocessing.scatter.piecewise_snv", window_size=5)]},
         {"model": _n4m("models.ensembles.bagging_pls", n_components=2, n_estimators=10, seed=91)}],
        [make_pipeline(roles.PiecewiseSNV(window_size=size), roles.BaggingPLS(n_components=2, n_estimators=10, seed=91)) for size in (4, 5)],
    ),
    "or-sklearn": (ONE, [{"_or_": SCALERS}, {"model": Ridge()}], [make_pipeline(scaler, Ridge()) for scaler in SCALERS]),
    "range": (
        ONE,
        [SNV, {"model": _n4m("models.pls.pcr", scale_x=True), "_range_": {"from": 3, "to": 1, "step": -1}, "param": "n_components"}],
        [make_pipeline(roles.SNV(), roles.PCR(n_components=count, scale_x=True)) for count in (3, 2, 1)],
    ),
    "grid-sklearn": (ONE, [StandardScaler(), {"model": Ridge(), "_grid_": {"alpha": [0.1, 10.0]}}], [make_pipeline(StandardScaler(), Ridge(alpha=alpha)) for alpha in (0.1, 10.0)]),
    "pick": (
        ONE, [{"_or_": [SNV, NORMALIZE, DETREND], "pick": 2}, {"model": _n4m(PLS, n_components=2)}],
        [make_pipeline(*pair, roles.PLSRegression(n_components=2)) for pair in combinations(OPERATORS, 2)],
    ),
    "pick-sklearn": (ONE, [{"_or_": SCALERS, "pick": 2}, {"model": Ridge()}], [make_pipeline(*pair, Ridge()) for pair in combinations(SCALERS, 2)]),
    "chain": (ONE, [{"_chain_": [NORMALIZE, DETREND]}, {"model": _n4m(PLS, n_components=2)}], [make_pipeline(step, roles.PLSRegression(n_components=2)) for step in OPERATORS[1:]]),
    "chain-sklearn": (ONE, [{"_chain_": SCALERS}, {"model": Ridge()}], [make_pipeline(scaler, Ridge()) for scaler in SCALERS]),
    "splitter-of-one-fold-sklearn": (ShuffleSplit(1, test_size=0.25, random_state=3), [{"_or_": SCALERS}, {"model": Ridge()}], [make_pipeline(scaler, Ridge()) for scaler in SCALERS]),
    "branches": (
        THREE,
        [{"_or_": [{"branch": [[SNV], [NORMALIZE]]}, {"branch": [[DETREND], [NORMALIZE]]}]}, {"merge": "features"},
         {"model": _n4m(PLS), "_grid_": {"n_components": [1, 3], "scale_x": [True, False]}}],
        [make_pipeline(make_union(first, roles.Normalize()), roles.PLSRegression(n_components=count, scale_x=scale))
         for first in (roles.SNV(), roles.Detrend(polyorder=1)) for count in (1, 3) for scale in (True, False)],
    ),
    "branches-sklearn": (
        THREE,
        [RobustScaler(), {"_or_": [{"branch": [[StandardScaler()], [MinMaxScaler()]]}, {"branch": {"a": [MinMaxScaler()], "b": [RobustScaler()]}}]},
         {"merge": "features"}, {"model": Ridge()}],
        [make_pipeline(RobustScaler(), make_union(*pair), Ridge()) for pair in ((StandardScaler(), MinMaxScaler()), (MinMaxScaler(), RobustScaler()))],
    ),
    "branches-of-several-steps": (
        ONE,
        [{"_or_": [{"branch": [[SNV], [NORMALIZE]]}, {"branch": [[SNV], [DETREND, NORMALIZE]]}]}, {"merge": "features"}, {"model": _n4m("models.pls.pcr", n_components=2)}],
        [make_pipeline(make_union(roles.SNV(), second), roles.PCR(n_components=2)) for second in (roles.Normalize(), make_pipeline(roles.Detrend(polyorder=1), roles.Normalize()))],
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_the_error_of_the_folds_chooses_the_candidate(case: str, tmp_path: Path) -> None:
    folds, recipe, candidates = CASES[case]
    rng = np.random.default_rng(4)
    # The SDK stores 32-bit spectra. scikit-learn reads them as they are, and n4m as 64-bit numbers.
    x = np.float32(rng.normal(size=(TOTAL, 14)).cumsum(axis=1) + 8)
    if "sklearn" not in case:
        x = x.astype(float)
    y = 3 * (x[:, 3] - x[:, 9]) + rng.normal(size=TOTAL) + 30
    x_train, y_train = x[:TRAIN], y[:TRAIN]
    if isinstance(folds, list):
        splitter: Any = str(tmp_path / "folds.json")
        Path(splitter).write_text(json.dumps([{"train": train, "val": val} for train, val in folds]))
    else:
        splitter, folds = folds, [(train.tolist(), val.tolist()) for train, val in folds.split(x_train)]

    rows = np.concatenate([val for _, val in folds])
    held_out = [np.concatenate([np.ravel(clone(model).fit(x_train[train], y_train[train]).predict(x_train[val])) for train, val in folds]) for model in candidates]
    errors = [root_mean_squared_error(y_train[rows], values) for values in held_out]
    best = int(np.argmin(errors))

    result = nirs4all.run([{"split": splitter}, *recipe], (x_train, y_train), workspace_path=tmp_path / "workspace", verbose=0, save_charts=False, plots_visible=False)

    label = "avg" if len(folds) > 1 else None
    found = [row for row in result.predictions.filter_predictions(partition="val") if label is None or row["fold_id"] == label]
    np.testing.assert_allclose(sorted(row["val_score"] for row in found), sorted(errors), rtol=1e-9)
    assert result.cv_best_score == pytest.approx(errors[best], rel=1e-9)
    (chosen,) = [row for row in found if row["config_name"] == result.cv_best["config_name"]]
    order = np.argsort(rows)
    np.testing.assert_array_equal(np.sort(chosen["sample_indices"]), rows[order])
    np.testing.assert_allclose(np.ravel(chosen["y_pred"])[np.argsort(chosen["sample_indices"])], held_out[best][order], rtol=1e-9)

    final = clone(candidates[best]).fit(x_train, y_train).predict(x[TRAIN:])
    archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[TRAIN:], verbose=0).y_pred), np.ravel(final), rtol=1e-9)
    result.close()

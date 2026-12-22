"""Nested step lists recomputed with scikit-learn, fold by fold and after replay.

The frozen tests compared a nested list with the same flat list. Both could share one
error, so each recipe is compared here with direct fits on the declared training rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all

from ._dagml_cli import dagml_cli_path

pytestmark = [pytest.mark.parity]

_CV = KFold(2)
# Replay tolerance of the original comparison; the spectra are stored as float32.
_TOLERANCE = 1e-5
_SCALED = make_pipeline(StandardScaler(), MinMaxScaler(), Ridge(alpha=1.0))
_WRAPPED = {"preprocessing": StandardScaler()}
_RECIPES: dict[str, tuple[list[Any], list[Any]]] = {
    "transforms": ([[StandardScaler(), MinMaxScaler()], _CV, Ridge(alpha=1.0)], [_SCALED]),
    "wrapped_transforms": ([[_WRAPPED, MinMaxScaler()], _CV, Ridge(alpha=1.0)], [_SCALED]),
    "transforms_and_splitter": ([[_CV, StandardScaler(), MinMaxScaler()], Ridge(alpha=1.0)], [_SCALED]),
    "wrapped_transforms_and_splitter": ([[_CV, _WRAPPED, MinMaxScaler()], Ridge(alpha=1.0)], [_SCALED]),
    "models": ([_CV, [Ridge(alpha=0.1), Ridge(alpha=5.0)]], [Ridge(alpha=0.1), Ridge(alpha=5.0)]),
    "transform_and_model": ([_CV, [StandardScaler(), Ridge(alpha=1.0)]], [make_pipeline(StandardScaler(), Ridge(alpha=1.0))]),
}


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("recipe", list(_RECIPES))
def test_nested_list_fits_inside_each_fold_and_replays_the_best_model(tmp_path, monkeypatch, mechanism: str, recipe: str) -> None:
    """Transforms learn on fold training rows, and the lowest OOF error chooses the refit."""
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")
    rng = np.random.default_rng(123)
    # Unequal column scales make a transform learned on the wrong rows visible.
    x = (rng.normal(size=(18, 8)) * np.arange(1, 9)).astype(np.float32)
    y = 2 * x[:, 0] - x[:, 1] + rng.normal(size=18)
    pipeline, estimators = _RECIPES[recipe]

    folds = list(_CV.split(x))
    oof = [np.empty_like(y) for _ in estimators]
    for estimator, values in zip(estimators, oof, strict=True):
        for train, validation in folds:
            values[validation] = clone(estimator).fit(x[train], y[train]).predict(x[validation])
    errors = [np.sqrt(np.mean((y - values) ** 2)) for values in oof]

    with nirs4all.run(pipeline, (x, y), engine="dag-ml", allow_fallback=False, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = result.predictions.filter_predictions(partition="val", load_arrays=True)
        for fold, (_, validation) in enumerate(folds):
            shown = [row for row in rows if str(row["fold_id"]) == str(fold)]
            assert len(shown) == len(estimators)
            assert all(sorted(row["sample_indices"]) == sorted(validation) for row in shown)
            gaps = np.asarray([[np.abs(np.ravel(row["y_pred"]) - values[row["sample_indices"]]).max() for values in oof] for row in shown])
            # Each displayed model matches one recomputed model, and no two share it.
            assert sorted(gaps.argmin(axis=1)) == list(range(len(estimators)))
            assert gaps.min(axis=1).max() <= _TOLERANCE
        assert result.cv_best_score == pytest.approx(min(errors), abs=_TOLERANCE)
        replayed = np.asarray(nirs4all.predict(result.export(tmp_path / "nested.n4a"), x[:4]).y_pred).ravel()
    best = clone(estimators[int(np.argmin(errors))]).fit(x, y)
    np.testing.assert_allclose(replayed, best.predict(x[:4]), rtol=0, atol=_TOLERANCE)

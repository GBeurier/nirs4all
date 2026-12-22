"""Consecutive models with a step between them, recomputed with scikit-learn.

The stored reference rows check each refit on the test rows. This module checks the
cross-validation of the same recipes: the first model ignores the later step, and the second
model learns that step on the training rows of each fold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

import nirs4all

from ._dagml_cli import dagml_cli_path

pytestmark = [pytest.mark.parity]

_TRAIN, _ROWS = 30, 34
_CV = KFold(2, shuffle=True, random_state=1)
_RIDGE = Ridge(alpha=5.0)
_FILTER = roles.YOutlierFilter(method="iqr", threshold=1.0)
_STAGES: dict[str, tuple[Any, Any]] = {
    "preprocessing": (StandardScaler(), make_pipeline(StandardScaler(), _RIDGE)),
    "y_processing": ({"y_processing": MinMaxScaler()}, TransformedTargetRegressor(_RIDGE, transformer=MinMaxScaler())),
    "feature_augmentation": (
        {"feature_augmentation": [StandardScaler()], "action": "add"},
        make_pipeline(make_union(FunctionTransformer(), StandardScaler()), _RIDGE),
    ),
    "concat_transform": (
        {"concat_transform": [StandardScaler(), MinMaxScaler()]}, make_pipeline(make_union(StandardScaler(), MinMaxScaler()), _RIDGE),
    ),
    "exclude": ({"exclude": [_FILTER]}, _RIDGE),
}


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("stage", list(_STAGES))
def test_step_between_models_is_learned_in_each_fold_of_the_second_model(tmp_path, monkeypatch, mechanism: str, stage: str) -> None:
    """Fold predictions, pooled scores, the ranking and both refits match direct fits."""
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")
    rng = np.random.default_rng(804)
    # Unequal column scales and shifts make a step learned on the wrong rows visible.
    x = (rng.normal(size=(_ROWS, 8)) * np.arange(1, 9) + np.arange(8)).astype(np.float32)
    y = 2 * x[:, 0].astype(float) - x[:, 1] + rng.normal(size=_ROWS)
    if stage == "exclude":
        y[3] = 60.0
    step, second = _STAGES[stage]
    models = {"PLSRegression": PLSRegression(n_components=2), "Ridge": second}

    def predict(model: str, fit: np.ndarray, query: np.ndarray) -> np.ndarray:
        if stage == "exclude" and model == "Ridge":
            kept = clone(_FILTER).fit(x[fit], y[fit]).get_mask(x[fit], y[fit])
            # The filter must act, but only where the outlier is a training row.
            assert (3 in fit) == (3 in fit[~kept])
            fit = fit[kept]
        return np.asarray(clone(models[model]).fit(x[fit], y[fit]).predict(x[query])).ravel()

    folds = list(_CV.split(x[:_TRAIN]))
    pipeline = [_CV, {"model": PLSRegression(n_components=2)}, step, {"model": _RIDGE}]
    with nirs4all.run(pipeline, (x, y, {"train": _TRAIN}), engine="dag-ml", allow_fallback=False, workspace_path=tmp_path,
                      save_artifacts=False, save_charts=False, verbose=0) as result:
        rows = result.predictions.filter_predictions(load_arrays=True)
        best = result.cv_best
    errors = {}
    for model in models:
        shown = {(row["partition"], str(row["fold_id"])): row for row in rows if row["model_name"] == model}
        oof = np.full(_TRAIN, np.nan)
        for fold, (train, validation) in enumerate(folds):
            row = shown["val", str(fold)]
            samples = np.asarray(row["sample_indices"])
            assert sorted(samples) == sorted(validation)
            oof[samples] = predict(model, train, samples)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), oof[samples], rtol=0, atol=1e-5)
        errors[model] = np.sqrt(np.mean((y[:_TRAIN] - oof) ** 2))
        assert shown["val", "avg"]["val_score"] == pytest.approx(errors[model], abs=1e-5)
        final = shown["test", "final"]
        assert sorted(final["sample_indices"]) == list(range(_TRAIN, _ROWS))
        np.testing.assert_allclose(np.ravel(final["y_pred"]), predict(model, np.arange(_TRAIN), np.asarray(final["sample_indices"])), rtol=0, atol=1e-5)
    assert best["model_name"] == min(errors, key=errors.__getitem__)
    assert best["val_score"] == pytest.approx(min(errors.values()), abs=1e-5)

"""Training identities, the winner score and failed searches of ``run(tuning=...)``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all

_RNG = np.random.default_rng(1)
X = _RNG.normal(size=(40, 4))
Y = X[:, 0] + 0.4 * _RNG.normal(size=40)
TRAIN, SCORE, HELD_OUT = slice(0, 24), slice(24, 32), slice(32, 40)
SAMPLES = [f"sample-{index}" for index in range(24)]
GROUPS = [f"batch-{index % 6}" for index in range(24)]


class _IdentityRidge(RegressorMixin, BaseEstimator):
    """A model whose ``fit`` names the sample identities."""

    received: list[Any] = []

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def fit(self, X: Any, y: Any, sample_ids: Any = None) -> _IdentityRidge:
        self.received.append(sample_ids)
        self.ridge_ = Ridge(alpha=self.alpha).fit(X, y)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.ridge_.predict(X)


def _tune(model: Any, path: str, values: list[float], workspace: Path, data: Any, **winner: Any) -> Any:
    tuning: dict[str, Any] = {
        "engine": "optuna", "sampler": "grid", "n_trials": len(values), "space": {path: values},
        "metric": "rmse", "direction": "minimize", "score_data": {"X": X[SCORE], "y": Y[SCORE]},
    }
    if winner:
        tuning["winner"] = {"X": X[HELD_OUT], "metric": "rmse", **winner}
    return nirs4all.run(model, data, engine="dag-ml", workspace_path=workspace, tuning=tuning, verbose=0)


def _rmse(truth: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.sqrt(np.mean((truth - prediction) ** 2)))


@pytest.mark.parametrize(
    ("model", "path", "fit_options"),
    [
        (Ridge(), "alpha", {}),
        (make_pipeline(StandardScaler(), Ridge()), "ridge__alpha", {}),
        (TransformedTargetRegressor(Ridge()), "regressor__alpha", {}),
        (GridSearchCV(Ridge(), {"fit_intercept": [True, False]}, cv=GroupKFold(3)), "estimator__alpha", {"groups": GROUPS}),
    ],
    ids=["ridge", "pipeline", "transformed_target", "grid_search_by_group"],
)
def test_training_identities_do_not_reach_a_scikit_learn_model(model: Any, path: str, fit_options: dict[str, Any], tmp_path: Path) -> None:
    values = [0.05, 80.0]
    fitted = [clone(model).set_params(**{path: value}).fit(X[TRAIN], Y[TRAIN], **fit_options) for value in values]
    scores = [_rmse(Y[SCORE], estimator.predict(X[SCORE])) for estimator in fitted]
    expected = fitted[int(np.argmin(scores))].predict(X[HELD_OUT])

    result = _tune([{"model": model}], path, values, tmp_path, (X[TRAIN], Y[TRAIN], SAMPLES, GROUPS, None),
                   y_true=Y[HELD_OUT], score=_rmse(Y[HELD_OUT], expected))

    np.testing.assert_allclose([trial.value for trial in result.tuning_result.trials], scores, rtol=1e-9)
    np.testing.assert_allclose(np.ravel(result.filter(fold_id="final")[0]["y_pred"]), expected, rtol=1e-9)


def test_training_identities_reach_a_model_that_names_them(tmp_path: Path) -> None:
    _IdentityRidge.received.clear()
    result = _tune([StandardScaler(), {"model": _IdentityRidge()}], "model.alpha", [0.5], tmp_path, (X[TRAIN], Y[TRAIN], SAMPLES, GROUPS, None))
    assert [trial.state for trial in result.tuning_result.trials] == ["COMPLETE"]
    assert [list(received) for received in _IdentityRidge.received] == [SAMPLES, SAMPLES]


def _held_out_predictions(alpha: float) -> np.ndarray:
    return Ridge(alpha=alpha).fit(X[TRAIN], Y[TRAIN]).predict(X[HELD_OUT])


def test_winner_score_is_the_metric_of_the_winner_predictions(tmp_path: Path) -> None:
    computed = _rmse(Y[HELD_OUT], _held_out_predictions(0.5))
    assert abs(computed - 0.3) > 0.05
    with pytest.warns(UserWarning, match="winner score 0.3 is not the rmse"):
        result = _tune([{"model": Ridge()}], "alpha", [0.5], tmp_path, (X[TRAIN], Y[TRAIN]), y_true=Y[HELD_OUT], score=0.3)
    [row] = result.filter(fold_id="final")
    np.testing.assert_allclose(np.ravel(row["y_pred"]), _held_out_predictions(0.5), rtol=1e-9)
    assert result.best_score == pytest.approx(computed, rel=1e-9)
    assert row["scores"]["test"]["rmse"] == pytest.approx(computed, rel=1e-9)


def test_winner_score_without_true_values_is_the_given_one(tmp_path: Path) -> None:
    result = _tune([{"model": Ridge()}], "alpha", [0.5], tmp_path, (X[TRAIN], Y[TRAIN]), score=0.3)
    assert result.best_score == 0.3


def test_search_without_a_completed_trial_says_so(tmp_path: Path) -> None:
    for alpha in (-1.0, -2.0):
        with pytest.raises(ValueError, match="alpha"):
            Ridge(alpha=alpha).fit(X[TRAIN], Y[TRAIN])
    with pytest.warns(UserWarning, match=r"None of the 2 tuning trials completed.*alpha"):
        result = _tune([{"model": Ridge()}], "alpha", [-1.0, -2.0], tmp_path / "search", (X[TRAIN], Y[TRAIN]))
    assert result.tuning_best_params == {}
    assert {trial.state for trial in result.tuning_result.trials} == {"FAIL"}
    with pytest.raises(ValueError, match="None of the 2 tuning trials completed"):
        _tune([{"model": Ridge()}], "alpha", [-1.0, -2.0], tmp_path / "winner", (X[TRAIN], Y[TRAIN]), y_true=Y[HELD_OUT], score=0.3)

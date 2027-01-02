"""Training identities, the winner score and failed searches of ``run(tuning=...)``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import BaggingRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import interval, searches

_RNG = np.random.default_rng(1)
X = _RNG.normal(size=(40, 4))
Y = X[:, 0] + 0.4 * _RNG.normal(size=40)
TRAIN, SCORE, HELD_OUT = slice(0, 24), slice(24, 32), slice(32, 40)
SAMPLES = [f"sample-{index}" for index in range(24)]
GROUPS = [f"batch-{index % 6}" for index in range(24)]
NAMED = {"X": X[TRAIN], "y": Y[TRAIN], "sample_ids": SAMPLES, "groups": GROUPS}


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


def _tune(model: Any, path: str, values: list[float], workspace: Path, data: Any) -> Any:
    tuning: dict[str, Any] = {
        "engine": "optuna", "sampler": "grid", "n_trials": len(values), "space": {path: values},
        "metric": "rmse", "direction": "minimize", "score_data": {"X": X[SCORE], "y": Y[SCORE]},
    }
    return nirs4all.run(model, data, workspace_path=workspace, tuning=tuning, verbose=0)


def _trial_scores(result: Any) -> dict[float, float]:
    """Score of each value of the one searched parameter. The grid sampler visits the values in its own order."""
    return {next(iter(trial["params"].values())): trial["score"] for trial in searches(result)[0]["trials"]}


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

    result = _tune([{"model": model}], path, values, tmp_path, NAMED)

    assert _trial_scores(result) == pytest.approx(dict(zip(values, scores, strict=True)), rel=1e-9)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(result, X[HELD_OUT]).predicted), expected, rtol=1e-9)


class _IdentityPredictor(_IdentityRidge):
    """A model whose ``predict`` names the sample identities."""

    predicted: list[Any] = []

    def fit(self, X: Any, y: Any) -> _IdentityPredictor:
        super().fit(X, y)
        return self

    def predict(self, X: Any, sample_ids: Any = None) -> np.ndarray:
        self.predicted.append(sample_ids)
        return super().predict(X)


@pytest.mark.parametrize(
    ("model", "path"),
    [
        (make_pipeline(StandardScaler(), Ridge()), "ridge__alpha"),
        (TransformedTargetRegressor(make_pipeline(StandardScaler(), Ridge())), "regressor__ridge__alpha"),
        (BaggingRegressor(Ridge(), random_state=0), "estimator__alpha"),
        (StackingRegressor([("ridge", Ridge())], Ridge()), "final_estimator__alpha"),
    ],
    ids=["pipeline", "transformed_target", "bagging", "stacking"],
)
def test_scored_identities_do_not_reach_a_scikit_learn_model(model: Any, path: str, tmp_path: Path) -> None:
    values = [0.05, 80.0]
    fitted = [clone(model).set_params(**{path: value}).fit(X[TRAIN], Y[TRAIN]) for value in values]
    scores = [_rmse(Y[SCORE], estimator.predict(X[SCORE])) for estimator in fitted]
    scored = {"X": X[SCORE], "y": Y[SCORE], "sample_ids": [f"scored-{index}" for index in range(8)]}

    result = nirs4all.run([{"model": model}], NAMED, workspace_path=tmp_path, verbose=0, tuning={
        "engine": "optuna", "sampler": "grid", "n_trials": 2, "space": {path: values}, "metric": "rmse", "direction": "minimize", "score_data": scored,
    })
    assert _trial_scores(result) == pytest.approx(dict(zip(values, scores, strict=True)), rel=1e-9)

    # The same models as the predictor of a calibration dataset: 8 samples, 50 %, rank ceil(9 * 0.5) = 5.
    assert _calibrated_radius(fitted[0]) == pytest.approx(np.sort(np.abs(Y[SCORE] - fitted[0].predict(X[SCORE])))[4], rel=1e-5)


def test_scored_identities_reach_the_last_step_that_names_them() -> None:
    model = make_pipeline(StandardScaler(), _IdentityPredictor()).fit(X[TRAIN], Y[TRAIN])
    _IdentityPredictor.predicted.clear()
    _calibrated_radius(model)
    [received] = _IdentityPredictor.predicted
    assert list(received) == [f"scored-{index}" for index in range(8)]


class _LabelledPredictor(RegressorMixin, BaseEstimator):
    """A model that is right only when it receives the names, the groups and the metadata of its rows."""

    def __init__(self, alpha: float = 0.0) -> None:
        self.alpha = alpha

    def fit(self, X: Any, y: Any) -> _LabelledPredictor:
        self.fitted_ = True
        return self

    def predict(self, X: Any, *, sample_ids: Any = None, groups: Any = None, metadata: Any = None) -> np.ndarray:
        named = groups is not None and metadata is not None and [f"{group} {row['site']}" for group, row in zip(groups, metadata, strict=True)] == list(sample_ids)
        return np.full(len(X), float(self.alpha) if named else 99.0)


def _labelled(rows: slice, target: float) -> dict[str, Any]:
    count = len(X[rows])
    groups, sites = [f"batch-{row // 2}" for row in range(count)], [f"site-{row}" for row in range(count)]
    names = [f"{group} {site}" for group, site in zip(groups, sites, strict=True)]
    return {"X": X[rows], "y": np.full(count, target), "sample_ids": names, "groups": groups, "metadata": {"site": sites}}


@pytest.mark.parametrize("column", [list, lambda cells: pd.Series(cells, index=range(24, 32)), pd.DataFrame], ids=["list", "series", "frame"])
def test_scored_groups_and_metadata_reach_a_model_that_names_them(column: Any, tmp_path: Path) -> None:
    scored = _labelled(SCORE, 5.0)
    if column is pd.DataFrame:
        scored["metadata"] = pd.DataFrame(scored["metadata"], index=range(24, 32))
    else:
        scored["metadata"] = {"site": column(scored["metadata"]["site"])}
    result = nirs4all.run([{"model": _LabelledPredictor()}], (X[TRAIN], Y[TRAIN]), workspace_path=tmp_path, verbose=0, tuning={
        "engine": "optuna", "sampler": "grid", "n_trials": 2, "space": {"alpha": [0.0, 5.0]}, "metric": "rmse", "direction": "minimize",
        "score_data": scored,
    })
    assert _trial_scores(result) == {0.0: 5.0, 5.0: 0.0}
    # The chosen model later, from its run and from its file.
    rows = _labelled(HELD_OUT, 5.0)
    for model in (result, result.export(tmp_path / "model.n4a")):
        np.testing.assert_array_equal(np.ravel(nirs4all.predict(model, {name: part for name, part in rows.items() if name != "y"}).predicted), 5.0)


def test_calibration_groups_and_metadata_reach_a_model_that_names_them() -> None:
    model = _LabelledPredictor(5.0).fit(X[TRAIN], Y[TRAIN])
    calibration = nirs4all.calibrate(model, _labelled(SCORE, 5.0), coverages=0.5, training_ids=())
    assert interval(nirs4all.predict_calibrated(calibration, nirs4all.predictions([0.0], ["new"])), 0.5).upper[0] == 0.0


def _calibrated_radius(predictor: Any) -> float:
    dataset = SpectroDataset("calibration")
    dataset.add_samples(X[SCORE].astype(np.float32), {"partition": "test"})
    dataset.add_targets(Y[SCORE])
    dataset.add_metadata(np.array([[f"scored-{index}"] for index in range(8)], dtype=object), headers=["sample"])
    dataset.set_identity_columns(sample_id="sample")
    calibration = nirs4all.calibrate(predictor, dataset, coverages=0.5, training_ids=())
    return float(interval(nirs4all.predict_calibrated(calibration, nirs4all.predictions([0.0], ["new"])), 0.5).upper[0])


def test_training_identities_reach_a_model_that_names_them(tmp_path: Path) -> None:
    _IdentityRidge.received.clear()
    result = _tune([StandardScaler(), {"model": _IdentityRidge()}], "model.alpha", [0.5], tmp_path, NAMED)
    assert [trial["state"] for trial in searches(result)[0]["trials"]] == ["completed"]
    assert _IdentityRidge.received and all(list(received) == SAMPLES for received in _IdentityRidge.received)


def test_search_without_a_completed_trial_says_so(tmp_path: Path) -> None:
    for alpha in (-1.0, -2.0):
        with pytest.raises(ValueError, match="alpha"):
            Ridge(alpha=alpha).fit(X[TRAIN], Y[TRAIN])
    with pytest.raises(ValueError, match=r"The 'alpha' parameter of Ridge must be a float in the range(.|\n)*This error occurred in trial 0 "):
        _tune([{"model": Ridge()}], "alpha", [-1.0, -2.0], tmp_path / "search", (X[TRAIN], Y[TRAIN]))


@pytest.mark.parametrize("name", ["s{}", "lot{}"])
def test_training_samples_cannot_score_a_search(name: str, tmp_path: Path) -> None:
    names = [name.format(row) for row in range(24)]
    scored = {"X": X[:8], "y": Y[:8], "sample_ids": names[:8]}
    tuning = {"engine": "optuna", "sampler": "grid", "n_trials": 1, "space": {"alpha": [1.0]}, "metric": "rmse", "score_data": scored}
    with pytest.raises(ValueError, match=f"`{names[0]}` is also in the dataset"):
        nirs4all.run([{"model": Ridge()}], {"X": X[TRAIN], "y": Y[TRAIN], "sample_ids": names}, workspace_path=tmp_path, verbose=0, tuning=tuning)

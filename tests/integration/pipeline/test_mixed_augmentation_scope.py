"""Fit-only synthetic observations must never replace a mixed OOF row."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

import nirs4all

from ._cold_replay import run_cold_replay


def _pipeline() -> list[Any]:
    return [
        KFold(3, shuffle=True, random_state=42),
        {"sample_augmentation": {
            "transformers": [{"class": "n4m:augmentation.noise.gaussian_noise", "params": {"sigma": 0.03}}],
            "count": 2, "selection": "random", "random_state": 42,
        }},
        {"branch": {"base": [Ridge(alpha=1), Ridge(alpha=2)], "spectra": [StandardScaler()]}},
        {"merge": {"predictions": [{"branch": "base", "select": "all", "metric": "rmse"}], "features": ["spectra"]}},
        Ridge(alpha=0.5),
    ]


class _HalfwayToMean(TransformerMixin, BaseEstimator):
    """An augmenter that learns from data: each child is halfway to the fitted mean."""

    def fit(self, X: np.ndarray, y: Any = None) -> "_HalfwayToMean":
        self.mean_ = np.asarray(X).mean(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X) + self.mean_) / 2


def test_fitted_augmenter_never_learns_from_its_own_children(monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.random.default_rng(3).standard_normal((20, 6)).astype(np.float32)
    original = {row.tobytes() for row in x}
    fits = []
    fit = Ridge.fit

    def track(model: Ridge, features: np.ndarray, targets: np.ndarray, **options: Any) -> Ridge:
        fits.append(np.asarray(features, dtype=np.float32))
        return fit(model, features, targets, **options)

    monkeypatch.setattr(Ridge, "fit", track)
    pipeline = [KFold(2), {"sample_augmentation": {"transformers": [_HalfwayToMean()], "count": 1}}, Ridge()]
    nirs4all.run(pipeline, (x, x[:, 0]), verbose=0, save_artifacts=False, save_charts=False)
    assert sorted(map(len, fits)) == [20, 20, 40]
    for rows in fits:
        known = np.array([row.tobytes() in original for row in rows])
        parents, children = rows[known], rows[~known]
        expected = (parents + parents.mean(axis=0)) / 2
        np.testing.assert_allclose(children[np.lexsort(children.T)], expected[np.lexsort(expected.T)], atol=1e-6)


class _Shift(TransformerMixin, BaseEstimator):
    """An augmenter without randomness: scikit-learn can fit on the same rows."""

    def fit(self, X: np.ndarray, y: Any = None) -> "_Shift":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X) * 1.1 + 0.3


@pytest.mark.parametrize("step", [
    {"model": {"class": "sklearn.neighbors.KNeighborsRegressor", "params": {"n_neighbors": {"_or_": [2, 5]}}}},
    {"_grid_": {"n_neighbors": [2, 5]}, "model": KNeighborsRegressor},
    {"_or_": [{"model": KNeighborsRegressor(2)}, {"model": KNeighborsRegressor(5)}]},
], ids=["parameter", "grid", "models"])
def test_choices_after_an_augmentation_are_compared_on_the_measured_rows(step: dict[str, Any], tmp_path: Path) -> None:
    """Each choice learns from the training rows and their children. The one with the lowest validation error is kept."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(48, 4)).astype(np.float32)
    y = x[:, 0] - x[:, 1] + rng.normal(scale=2, size=48)
    splitter = KFold(3, shuffle=True, random_state=1)

    def predict(neighbors: int, fit: np.ndarray, query: np.ndarray) -> np.ndarray:
        rows = np.concatenate([x[fit], _Shift().transform(x[fit])])
        return np.asarray(KNeighborsRegressor(neighbors).fit(rows, np.tile(y[fit], 2)).predict(x[query]))

    errors = {}
    for neighbors in (2, 5):
        pooled = np.empty(36)
        for fit, held_out in splitter.split(pooled):
            pooled[held_out] = predict(neighbors, fit, held_out)
        errors[neighbors] = root_mean_squared_error(y[:36], pooled)
    best = min(errors, key=errors.__getitem__)
    assert best == 5  # The last choice: a run that reads the first one only is wrong.
    pipeline = [splitter, {"sample_augmentation": {"transformers": [_Shift()], "count": 1, "selection": "all"}}, step]
    with nirs4all.run(pipeline, (x, y, {"train": 36}), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        final = result.final
        assert result.cv_best_score == pytest.approx(errors[best], rel=1e-6)
    np.testing.assert_allclose(np.ravel(final["y_pred"]), predict(best, np.arange(36), np.asarray(final["sample_indices"])), rtol=1e-6)


@pytest.mark.parametrize("kind", ["regression", "text_classes"])
@pytest.mark.parametrize("first_before_the_augmentation", [False, True])
def test_models_around_an_augmentation_keep_every_row_of_their_own_run(kind: str, first_before_the_augmentation: bool, tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(90, 8))
    score = X[:, 0] + 0.4 * rng.normal(size=90)
    y, cv, first, second = (
        (score, KFold(3), Ridge(), KNeighborsRegressor(3)) if kind == "regression"
        else (np.where(score > np.median(score), "wheat", "barley"), StratifiedKFold(3), LogisticRegression(), RidgeClassifier())
    )
    noise = {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.05)], "count": 1, "selection": "all", "random_state": 42}}

    def rows(name: str, steps: list[Any]) -> dict[Any, Any]:
        result = nirs4all.run([cv, *steps], (X, y, {"train": 60}), workspace_path=tmp_path / name, save_charts=False, verbose=0)
        return {(row["model_name"], row["partition"], row["fold_id"]): row for row in result.predictions.filter_predictions()}

    first_alone = [{"model": first}] if first_before_the_augmentation else [noise, {"model": first}]
    alone = {**rows("first", first_alone), **rows("second", [noise, {"model": second}])}
    both = rows("both", [*first_alone, *([noise] if first_before_the_augmentation else []), {"model": second}])

    # Only the best of the two models gets training rows, test rows and a final model.
    assert {key for key in both if key[1] == "val"} == {key for key in alone if key[1] == "val"}
    for key, row in both.items():
        assert len(row["y_pred"]) > 0, key
        for field in ("sample_indices", "y_true", "y_pred", "y_proba", "val_score", "test_score"):
            np.testing.assert_array_equal(row[field], alone[key][field], err_msg=f"{key} {field}")

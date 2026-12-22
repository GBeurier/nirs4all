"""Models, preprocessing, sampled views, target classes and augmenters against direct scikit-learn fits.

Strengthens 1.10.0 example pipelines which only checked that predictions exist or are finite.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from n4m.roles import FirstDerivative, Gaussian
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler
from sklearn.svm import SVR

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 48, 60
AXIS = np.linspace(1100, 2200, 40)
SPLIT = ShuffleSplit(n_splits=2, test_size=0.25, random_state=42)


@pytest.fixture(scope="module")
def cohort() -> tuple[np.ndarray, np.ndarray]:
    """Smooth spectra with one informative band."""
    rng = np.random.default_rng(3)
    y = rng.uniform(5, 50, size=TOTAL)
    bands = np.stack([np.exp(-((AXIS - centre) / 120) ** 2) for centre in (1300, 1600, 1950)])
    x = np.column_stack([y / 50, rng.uniform(0.2, 1, size=(TOTAL, 2))]) @ bands + 0.3 + rng.normal(scale=0.003, size=(TOTAL, len(AXIS)))
    return x.astype(np.float32), y


def _run(steps: list[Any], cohort: Any, folder: Path, **options: Any) -> list[dict[str, Any]]:
    x, y = cohort
    data = SpectroDataset("operators")
    data.add_samples(x[:TRAIN], {"partition": "train"}, headers=[str(value) for value in AXIS], header_unit="nm")
    data.add_samples(x[TRAIN:], {"partition": "test"})
    data.add_targets(y)
    with nirs4all.run(steps, data, engine="dag-ml", workspace_path=folder, save_artifacts=False, save_charts=False, verbose=0, **options) as result:
        return result.predictions.filter_predictions(load_arrays=True)


def _scopes(x: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
    return {**{("val", str(fold)): fit for fold, (fit, _) in enumerate(SPLIT.split(x[:TRAIN]))}, ("test", "final"): np.arange(TRAIN)}


def _matches(rows: list[dict[str, Any]], model: Any, cohort: Any, *, final: bool = True) -> bool:
    """Whether each fold, and the REFIT, equal ``model`` fitted on their training rows."""
    x, y = cohort
    measured = {(row["partition"], str(row["fold_id"])): row for row in rows}
    for scope, fit in _scopes(x).items():
        if scope == ("test", "final") and not final:
            continue
        indices = np.asarray(measured[scope]["sample_indices"])
        if set(indices) & set(fit):
            return False
        expected = np.ravel(clone(model).fit(x[fit], y[fit]).predict(x[indices]))
        if not np.allclose(np.ravel(measured[scope]["y_pred"]), expected, rtol=2e-5, atol=2e-4):
            return False
    return True


def test_each_model_of_a_sequence_is_fitted_alone_on_the_shared_preprocessing(cohort: Any, tmp_path: Path) -> None:
    models = {
        "PLS_4": PLSRegression(4), "PLS_8": PLSRegression(8), "Forest": RandomForestRegressor(n_estimators=10, random_state=42), "Net": ElasticNet(alpha=0.01, random_state=42),
        "Boosting": GradientBoostingRegressor(n_estimators=5, random_state=42), "SVR": SVR(kernel="linear", C=1.0),
        "MLP": MLPRegressor(hidden_layer_sizes=(10,), max_iter=100, random_state=42),
    }
    steps = [MinMaxScaler(feature_range=(0.1, 0.8)), roles.MSC(), SPLIT, {"y_processing": MinMaxScaler()}, *({"model": model, "name": name} for name, model in models.items())]
    rows = _run(steps, cohort, tmp_path)
    assert {row["model_name"] for row in rows} == set(models)
    # After min-max scaling the MSC reference is nearly flat, so single precision is not enough for the oracle.
    double = cohort[0].astype(np.float64), cohort[1]
    for name, model in models.items():
        oracle = TransformedTargetRegressor(make_pipeline(MinMaxScaler(feature_range=(0.1, 0.8)), roles.MSC(), model), transformer=MinMaxScaler())
        assert _matches([row for row in rows if row["model_name"] == name], oracle, double), name


def test_target_scaling_reaches_the_models_inside_each_branch(cohort: Any, tmp_path: Path) -> None:
    """The penalty of a Lasso depends on the target scale, so an ignored scaling changes the result."""
    branches = {"standard": (StandardScaler(), Lasso(alpha=0.02)), "wide": (MinMaxScaler(feature_range=(0, 2)), Lasso(alpha=0.01))}
    steps = [MinMaxScaler(), {"y_processing": MinMaxScaler()}, SPLIT, {"branch": {name: list(branch) for name, branch in branches.items()}}]
    rows = _run(steps, cohort, tmp_path)
    assert {row["branch_name"] for row in rows} == set(branches)
    for name, branch in branches.items():
        own = [row for row in rows if row["branch_name"] == name]
        chain = make_pipeline(MinMaxScaler(), *map(clone, branch))
        assert _matches(own, TransformedTargetRegressor(chain, transformer=MinMaxScaler()), cohort), name
        assert not _matches(own, chain, cohort), name


@pytest.mark.parametrize("transforms", [
    [roles.Detrend()], [FirstDerivative()], [Gaussian()], [StandardNormalVariate()], [SavitzkyGolay()], [StandardScaler(), roles.Detrend(), Gaussian()],
], ids=["detrend", "derivative", "gaussian", "snv", "savgol", "chain"])
def test_preprocessing_is_learned_on_the_training_rows_of_each_scope(transforms: list[Any], cohort: Any, tmp_path: Path) -> None:
    rows = _run([*transforms, SPLIT, PLSRegression(3)], cohort, tmp_path)
    assert _matches(rows, make_pipeline(*map(clone, transforms), PLSRegression(3)), cohort)
    if isinstance(transforms[0], StandardScaler):
        return
    assert not _matches(rows, PLSRegression(3), cohort)  # The operator changes the result.


@pytest.mark.parametrize("pick, count", [(1, 3), ((1, 2), 2)], ids=["one-view", "one-or-two-views"])
def test_sampled_views_are_distinct_declared_combinations(pick: Any, count: int, cohort: Any, tmp_path: Path) -> None:
    operators = [roles.Detrend, FirstDerivative, Gaussian, StandardNormalVariate]
    steps = [MinMaxScaler(), {"feature_augmentation": {"_or_": operators, "pick": pick, "count": count}}, SPLIT, PLSRegression(5)]
    rows = _run(steps, cohort, tmp_path, random_state=42, refit=False)
    variants: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        variants.setdefault(row["result_metadata"]["dagml_projection"]["variant_id"], []).append(row)
    assert len(variants) == count
    sizes = (1,) if pick == 1 else (1, 2)
    declared = [views for size in sizes for views in combinations(range(len(operators)), size)]
    found = []
    for own in variants.values():
        matching = []
        for views in declared:
            # The order of two views does not change a PLS prediction.
            union = FeatureUnion([("raw", FunctionTransformer()), *((str(index), operators[index]()) for index in views)])
            if _matches(own, make_pipeline(MinMaxScaler(), union, PLSRegression(5)), cohort, final=False):
                matching.append(views)
        assert len(matching) == 1
        found.extend(matching)
    assert len(set(found)) == count


@pytest.mark.xfail(raises=RuntimeError, strict=True, reason="workspace publication loses the trained classifier of a discretized target; published 1.10.0 returns it")
def test_discretized_targets_train_a_classifier_on_the_declared_ranges(cohort: Any, tmp_path: Path) -> None:
    x, y = cohort
    edges = [15, 25, 35, 45]
    classes = np.digitize(y, edges)
    rows = _run([StandardScaler(), SPLIT, {"y_processing": roles.RangeDiscretizer(edges=edges)}, RandomForestClassifier(n_estimators=15, max_depth=5, random_state=42)], cohort, tmp_path)
    measured = {(row["partition"], str(row["fold_id"])): row for row in rows}
    for scope, fit in _scopes(x).items():
        row = measured[scope]
        indices = np.asarray(row["sample_indices"])
        assert not set(indices) & set(fit)
        fitted = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=15, max_depth=5, random_state=42)).fit(x[fit], classes[fit])
        np.testing.assert_array_equal(np.ravel(row["y_true"]), classes[indices])
        np.testing.assert_array_equal(np.ravel(row["y_pred"]), fitted.predict(x[indices]))


@pytest.mark.parametrize("augmenters", [
    [roles.Temperature(use_temp_range=True, temp_low=5, temp_high=10, seed=42)], [roles.Moisture(use_aw_range=True, aw_low=0.1, aw_high=0.2, seed=42)],
    [roles.ParticleSize(use_size_range=True, size_range_low_um=20, size_range_high_um=100, seed=42)], [roles.EMSCDistort(polynomial_order=2, seed=42)],
    [roles.Temperature(use_temp_range=True, temp_low=5, temp_high=10, seed=42), roles.EMSCDistort(polynomial_order=2, seed=42)],
], ids=["temperature", "moisture", "particle-size", "emsc", "combined"])
def test_environmental_augmenters_add_changed_copies_of_training_rows_only(augmenters: list[Any], cohort: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    x, y = cohort
    fitted: list[tuple[np.ndarray, np.ndarray]] = []
    fit = Ridge.fit

    def capture(self: Any, features: Any, target: Any, *args: Any, **kwargs: Any) -> Any:
        fitted.append((np.array(features), np.ravel(target).copy()))
        return fit(self, features, target, *args, **kwargs)

    with monkeypatch.context() as observed:
        observed.setattr(Ridge, "fit", capture)
        rows = _run([{"sample_augmentation": {"transformers": augmenters, "count": 1}}, SPLIT, Ridge()], cohort, tmp_path)
    scopes = _scopes(x)
    assert len(fitted) == len(scopes)
    expected = {tuple(rows_in_scope): scope for scope, rows_in_scope in ((scope, sorted(ids)) for scope, ids in scopes.items())}
    for features, target in fitted:
        parents = np.array([int(np.abs(y - value).argmin()) for value in target])  # Targets are distinct.
        np.testing.assert_allclose(target, y[parents], rtol=1e-6)
        distance = np.abs(features - x[parents]).max(axis=1)
        originals = distance < 1e-6
        assert sorted(parents[originals]) == sorted(parents[~originals])  # One changed child per training row.
        assert np.isfinite(features).all()
        scope = expected.pop(tuple(sorted(parents[originals])))
        row, = [row for row in rows if (row["partition"], str(row["fold_id"])) == scope]
        points = Ridge().fit(features, target).predict(x[row["sample_indices"]])
        np.testing.assert_allclose(np.ravel(row["y_pred"]), points, rtol=1e-4, atol=1e-3)  # Held-out rows stay unchanged.
    assert not expected

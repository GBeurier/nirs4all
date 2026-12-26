"""A sweep beside a model with fixed parameters trains the same models as scikit-learn."""

import numpy as np
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR

import nirs4all

RIDGE = "sklearn.linear_model.Ridge"
FOLDS = {"class": "sklearn.model_selection.KFold", "params": {"n_splits": 3}}
SWEEPS = {
    "grid": ({"_grid_": {"fit_intercept": [True, False], "alpha": [0.1, 5.0]}}, [(True, 0.1), (True, 5.0), (False, 0.1), (False, 5.0)]),
    "zip": ({"_zip_": {"fit_intercept": [True, False], "alpha": [0.1, 5.0]}}, [(True, 0.1), (False, 5.0)]),
}


@pytest.fixture
def data():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 5))
    return X, 3.0 + X @ np.arange(5) + rng.normal(size=30)


@pytest.mark.parametrize("sweep", SWEEPS)
def test_scores_of_every_variant(sweep, data, tmp_path):
    X, y = data
    keywords, variants = SWEEPS[sweep]
    step = {"model": {"class": RIDGE, "params": {"positive": True, "alpha": 99.0}}, **keywords}
    result = nirs4all.run([FOLDS, step], (X, y), workspace_path=tmp_path, verbose=0, save_charts=False)

    expected = []
    for fit_intercept, alpha in variants:
        for fold, (train, val) in enumerate(KFold(3).split(X)):
            model = Ridge(positive=True, fit_intercept=fit_intercept, alpha=alpha).fit(X[train], y[train])
            expected.append((f"fold{fold}", np.sqrt(np.mean((model.predict(X[val]) - y[val]) ** 2))))
    rows = [row for row in result.predictions.filter_predictions(partition="val") if row["fold_id"].startswith("fold")]
    assert len({row["config_name"] for row in rows}) == len(variants)
    actual = sorted((str(row["fold_id"]), row["val_score"]) for row in rows)
    assert [fold for fold, _ in actual] == [fold for fold, _ in sorted(expected)]
    np.testing.assert_allclose([score for _, score in actual], [score for _, score in sorted(expected)], rtol=1e-6)


PCA_STEP = {"class": "sklearn.decomposition.PCA", "params": {"whiten": True}}
RANGES = [(0, 2), (0, 5)]
STEP_SWEEPS = {
    "target_grid": ({"y_processing": MinMaxScaler(clip=True), "_grid_": {"feature_range": RANGES}}, [
        TransformedTargetRegressor(SVR(), transformer=MinMaxScaler(feature_range, clip=True)) for feature_range in RANGES]),
    "target_zip": ({"y_processing": MinMaxScaler(clip=True), "_zip_": {"feature_range": RANGES, "clip": [False, True]}}, [
        TransformedTargetRegressor(SVR(), transformer=MinMaxScaler(feature_range, clip=clip)) for feature_range, clip in zip(RANGES, (False, True), strict=True)]),
    "class_grid": ({**PCA_STEP, "_grid_": {"n_components": [1, 3]}}, [make_pipeline(PCA(n, whiten=True), SVR()) for n in (1, 3)]),
    "class_zip": ({**PCA_STEP, "_zip_": {"n_components": [1, 3], "whiten": [True, False]}}, [
        make_pipeline(PCA(n, whiten=whiten), SVR()) for n, whiten in ((1, True), (3, False))]),
    "class_without_params": ({"class": "sklearn.decomposition.PCA", "_grid_": {"n_components": [1, 3]}}, [make_pipeline(PCA(n), SVR()) for n in (1, 3)]),
}


@pytest.mark.parametrize("sweep", STEP_SWEEPS)
def test_sweep_beside_a_target_or_class_step(sweep, data, tmp_path):
    X, y = data
    step, references = STEP_SWEEPS[sweep]
    result = nirs4all.run([FOLDS, step, {"model": SVR()}], (X, y), workspace_path=tmp_path, verbose=0, save_charts=False)
    expected = [
        np.sqrt(np.mean((reference.fit(X[train], y[train]).predict(X[val]) - y[val]) ** 2))
        for reference in references for train, val in KFold(3).split(X)
    ]
    actual = [row["val_score"] for row in result.predictions.filter_predictions(partition="val") if row["fold_id"].startswith("fold")]
    np.testing.assert_allclose(sorted(actual), sorted(expected), rtol=1e-5)


@pytest.mark.parametrize("keywords", [SWEEPS["zip"][0], {"_grid_": {"alpha": [0.1, 5.0]}}])
def test_sweep_without_splitter(keywords, data, tmp_path):
    step = {"model": {"class": RIDGE, "params": {"positive": True}}, **keywords}
    result = nirs4all.run([step], data, workspace_path=tmp_path, verbose=0, save_charts=False)
    assert len({row["config_name"] for row in result.predictions.filter_predictions()}) == 2


def test_grid_beside_a_fixed_parameter_with_one_fold(tmp_path):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 8))
    y = X @ rng.normal(size=8) + 3 + 0.3 * rng.normal(size=60)
    splitter = ShuffleSplit(1, test_size=0.25, random_state=1)
    train, val = next(splitter.split(X[:45]))

    def rmse(alpha, fit, score):
        return np.sqrt(np.mean((Ridge(alpha, fit_intercept=False).fit(X[fit], y[fit]).predict(X[score]) - y[score]) ** 2))

    step = {"_grid_": {"alpha": [0.1, 10.0]}, "model": Ridge(fit_intercept=False)}
    result = nirs4all.run([splitter, step], (X, y, {"train": 45}), workspace_path=tmp_path, verbose=0, save_charts=False)
    scores = [rmse(alpha, train, val) for alpha in (0.1, 10.0)]
    rows = [row for row in result.predictions.filter_predictions(partition="val") if str(row["fold_id"]) == "fold0"]
    np.testing.assert_allclose(sorted(row["val_score"] for row in rows), sorted(scores), rtol=1e-6)
    best = (0.1, 10.0)[int(np.argmin(scores))]
    assert result.best["test_score"] == pytest.approx(rmse(best, slice(45), slice(45, None)), rel=1e-6)


def test_run_warns_about_an_unknown_constraint_member(data, tmp_path):
    scaler = "sklearn.preprocessing.MinMaxScaler"
    generator = {"_or_": [scaler, "sklearn.preprocessing.StandardScaler", None], "pick": 2, "_mutex_": [["MinMaxScalr", None]]}
    with pytest.warns(UserWarning, match="'MinMaxScalr' not in choices.*Possible members: .*MinMaxScaler"):
        result = nirs4all.run([FOLDS, generator, {"model": RIDGE}], data, workspace_path=tmp_path, verbose=0, save_charts=False)
    assert len({row["config_name"] for row in result.predictions.filter_predictions(partition="val")}) == 3


@pytest.mark.parametrize(("sweep", "alone"), [
    ("class_grid", [{"class": "sklearn.decomposition.PCA", "params": {"whiten": True, "n_components": n}} for n in (1, 3)]),
    ("target_grid", [{"y_processing": MinMaxScaler(feature_range, clip=True)} for feature_range in RANGES]),
], ids=["class_grid", "target_grid"])
def test_step_sweep_in_a_branch_of_a_stack_scores_as_one_recipe_for_each_value(sweep, alone, data, tmp_path):
    def scores(step):
        branches = {"branch": [[step, {"model": SVR()}], [{"model": Ridge()}]]}
        result = nirs4all.run([FOLDS, branches, {"merge": "predictions"}, {"model": Ridge()}], data, workspace_path=tmp_path, verbose=0, save_charts=False)
        return [row["val_score"] for row in result.top(None)]

    expected = [score for step in alone for score in scores(step)]
    np.testing.assert_allclose(sorted(scores(STEP_SWEEPS[sweep][0])), sorted(expected), rtol=1e-9)

"""A sweep beside a model with fixed parameters trains the same models as scikit-learn."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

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
            expected.append((str(fold), np.sqrt(np.mean((model.predict(X[val]) - y[val]) ** 2))))
    rows = [row for row in result.predictions.filter_predictions(partition="val") if str(row["fold_id"]) in "012"]
    assert len({row["config_name"] for row in rows}) == len(variants)
    actual = sorted((str(row["fold_id"]), row["val_score"]) for row in rows)
    assert [fold for fold, _ in actual] == [fold for fold, _ in sorted(expected)]
    np.testing.assert_allclose([score for _, score in actual], [score for _, score in sorted(expected)], rtol=1e-6)


@pytest.mark.parametrize("keywords", [SWEEPS["zip"][0], {"_grid_": {"alpha": [0.1, 5.0]}}])
def test_sweep_without_splitter(keywords, data, tmp_path):
    step = {"model": {"class": RIDGE, "params": {"positive": True}}, **keywords}
    result = nirs4all.run([step], data, workspace_path=tmp_path, verbose=0, save_charts=False)
    assert len({row["config_name"] for row in result.predictions.filter_predictions()}) == 2


def test_run_warns_about_an_unknown_constraint_member(data, tmp_path):
    scaler = "sklearn.preprocessing.MinMaxScaler"
    generator = {"_or_": [scaler, "sklearn.preprocessing.StandardScaler", None], "pick": 2, "_mutex_": [["MinMaxScalr", None]]}
    with pytest.warns(UserWarning, match="'MinMaxScalr' not in choices.*Possible members: .*MinMaxScaler"):
        result = nirs4all.run([FOLDS, generator, {"model": RIDGE}], data, workspace_path=tmp_path, verbose=0, save_charts=False)
    assert len({row["config_name"] for row in result.predictions.filter_predictions(partition="val")}) == 3

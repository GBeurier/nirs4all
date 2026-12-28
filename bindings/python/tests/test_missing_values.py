"""Missing values of the features, against fits of scikit-learn."""

import os

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core._dataset import dataset
from nirs4all_core._native_pipeline import NativePipeline, run_pipeline
from nirs4all_core._sklearn_host import SklearnHost
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, StandardScaler

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

RNG = np.random.default_rng(5)
X = RNG.normal(size=(24, 5)) + 3
Y = 3 * X[:, 0] + RNG.normal(size=24) / 5
for row, column in [(1, 0), (4, 2), (4, 3), (9, 1), (10, 2), (16, 2), (22, 0), (22, 4)]:
    X[row, column] = np.nan
NAMES = [f"r{row}" for row in range(24)]
NEW = np.where(RNG.random((6, 5)) < 0.2, np.nan, X[[0, 2, 3, 5, 6, 7]] + 0.1)
NEW[0, 1] = np.nan


def held_out(result):
    blocks = [entry["predictions"] for entry in result.outcome["oof_averages"]]
    block = next(block for block in blocks if block["fold_id"] == "avg")
    return {unit["id"]: value[0] for unit, value in zip(block["unit_ids"], block["values"], strict=True)}


def predicted(result, x):
    return np.array(result.predict(x)["outputs"][0]["predictions"][0]["values"])[:, 0]


def record(x=X):
    return dataset({"spectra": x}, y=Y, sample_ids=NAMES).to_dict()


def run(steps, x=X):
    return run_pipeline(record(x), [KFold(4), *steps], host=SklearnHost())


def check(result, model, tmp_path):
    rows = held_out(result)
    for fit, held in KFold(4).split(X):
        expected = np.ravel(clone(model).fit(X[fit], Y[fit]).predict(X[held]))
        np.testing.assert_allclose([rows[NAMES[row]] for row in held], expected, rtol=0, atol=1e-9)
    expected = np.ravel(clone(model).fit(X, Y).predict(NEW))
    saved = NativePipeline.load(result.export(tmp_path / "model.n4a"), host=SklearnHost())
    for trained in (result, saved):
        np.testing.assert_allclose(predicted(trained, NEW), expected, rtol=0, atol=1e-9)
        listed = trained.predict(dataset=dataset({"spectra": NEW}, sample_ids=NAMES[:6]).to_dict())
        values = np.ravel(listed["outputs"][0]["predictions"][0]["values"])
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-9)


PASS = FunctionTransformer(np.negative)


@pytest.mark.parametrize("steps, model", [
    ([SimpleImputer(), StandardScaler(), Ridge()], make_pipeline(SimpleImputer(), StandardScaler(), Ridge())),
    ([PASS, SimpleImputer(strategy="median"), Ridge()], make_pipeline(PASS, SimpleImputer(strategy="median"), Ridge())),
    ([HistGradientBoostingRegressor(max_iter=5, min_samples_leaf=3)], HistGradientBoostingRegressor(max_iter=5, min_samples_leaf=3)),
    (
        [{"branch": {"filled": [SimpleImputer()], "marks": [MissingIndicator(features="all")]}}, {"merge": "features"}, Ridge()],
        make_pipeline(make_union(SimpleImputer(), MissingIndicator(features="all")), Ridge()),
    ),
    # A step that asks for it reads a number in the place of each missing value.
    ([{"preprocessing": StandardScaler(), "na_policy": "replace", "fill_value": 3.0}, Ridge()],
     make_pipeline(SimpleImputer(strategy="constant", fill_value=3.0), StandardScaler(), Ridge())),
], ids=["imputer", "later-imputer", "model", "branch", "na_policy"])
def test_host_operators_receive_nan(steps, model, tmp_path):
    check(run(steps), model, tmp_path)


def test_copies_of_training_rows_keep_their_missing_values():
    steps = [{"sample_augmentation": {"transformers": [PASS], "count": 1}}, SimpleImputer(), Ridge()]
    rows = held_out(run(steps))
    for fit, held in KFold(4).split(X):
        x, y = np.concatenate([X[fit], -X[fit]]), np.concatenate([Y[fit], Y[fit]])
        expected = make_pipeline(SimpleImputer(), Ridge()).fit(x, y).predict(X[held])
        np.testing.assert_allclose([rows[NAMES[row]] for row in held], expected, rtol=0, atol=1e-9)


def test_a_search_reads_the_rows_with_their_missing_values():
    result = run([SimpleImputer(), {"_grid_": {"alpha": [0.01, 100.0]}, "model": Ridge()}])
    expected = make_pipeline(SimpleImputer(), Ridge(0.01)).fit(X, Y).predict(NEW)
    np.testing.assert_allclose(predicted(result, NEW), expected, rtol=0, atol=1e-9)


def test_an_explanation_reads_rows_with_missing_values():
    """The values are those of the rows with the numbers that the imputer writes, whose Shapley values are known."""
    result = run([SimpleImputer(), Ridge()])
    model = make_pipeline(SimpleImputer(), Ridge()).fit(X, Y)
    filled = model[0].transform(NEW)
    expected = model[1].coef_ * (filled - filled.mean(axis=0))
    for method in ("exact", "auto"):
        answer = result.explain(NEW, method=method, n_background=6)
        np.testing.assert_allclose(np.asarray(answer["attributions"])[:, :, 0], expected, rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="have no value"):
        result.explain(NEW, baseline="mean")


def test_a_method_refuses_a_missing_value_with_its_name_and_the_count():
    with pytest.raises(ValueError, match=r"rows have missing values .*standard_scale.*put an imputer before this step"):
        run(["n4m:preprocessing.scaling.standard_scale", Ridge()])
    result = run([SimpleImputer(), "n4m:preprocessing.scaling.standard_scale", Ridge()])
    expected = make_pipeline(SimpleImputer(), StandardScaler(), Ridge()).fit(X, Y).predict(NEW)
    np.testing.assert_allclose(predicted(result, NEW), expected, rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="infinite"):
        record(np.where(np.isnan(X), np.inf, X))

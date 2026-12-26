"""Core runs a recipe and calls scikit-learn for its operators. The recipes of the
`host.sklearn.*` scenarios check the numbers of each form; these tests check the host itself."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
from nirs4all_core import NativePipeline, SklearnHost, run_pipeline, write_recipe
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeRegressor

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

DATA = Path(os.environ.get("NIRS4ALL_CONFORMANCE", Path(__file__).resolve().parents[3] / "conformance")) / "scenarios" / "data"
RECORD = json.loads((DATA / "native_composition_12x3.json").read_text())
CLASSES = json.loads((DATA / "native_composition_12x3.classes.json").read_text())
FOLDS = [([i for i in range(12) if i % 3 != k], [i for i in range(12) if i % 3 == k]) for k in range(3)]
X = np.asarray(RECORD["dataset"]["sources"][0]["array"]["values"])[:12]
Y = np.asarray(RECORD["dataset"]["y"]["values"])[:12]


def held_out(result):
    block = next(block["predictions"] for block in result.outcome["oof_averages"] if block["predictions"]["fold_id"] == "avg")
    rows = {unit["id"]: value[0] for unit, value in zip(block["unit_ids"], block["values"], strict=True)}
    return np.array([rows[f"r{i}"] for i in range(12)])


def predicted(result, x):
    return np.array(result.predict(x)["outputs"][0]["predictions"][0]["values"])[:, 0]


def by_hand(model, folds=FOLDS):
    out = np.empty(12)
    for train, held in folds:
        out[held] = np.ravel(model().fit(X[train], Y[train]).predict(X[held]))
    return out


def seeds(result):
    return [warning for warning in result.outcome["warnings"] if " received " in warning]


@pytest.mark.parametrize("steps, model", [
    ([StandardScaler(), PLSRegression(n_components=2)], lambda: make_pipeline(StandardScaler(), PLSRegression(n_components=2))),
    ([StandardScaler, {"model": Ridge(alpha=0.25)}], lambda: make_pipeline(StandardScaler(), Ridge(alpha=0.25))),
    # A whole pipeline, and a function that no JSON recipe can hold.
    ([make_pipeline(PCA(2), Ridge())], lambda: make_pipeline(PCA(2), Ridge())),
    ([FunctionTransformer(np.tanh), Ridge()], lambda: make_pipeline(FunctionTransformer(np.tanh), Ridge())),
    # A fixed seed is the one of the user, in each fold and in the refit.
    ([RandomForestRegressor(n_estimators=5, random_state=7)], lambda: RandomForestRegressor(n_estimators=5, random_state=7)),
])
def test_a_recipe_gives_the_numbers_of_scikit_learn(steps, model):
    before = [repr(step) for step in steps]
    result = run_pipeline(RECORD, steps, host=SklearnHost())
    np.testing.assert_allclose(held_out(result), by_hand(model), rtol=0, atol=1e-9)
    np.testing.assert_allclose(predicted(result, X), np.ravel(model().fit(X, Y).predict(X)), rtol=0, atol=1e-9)
    again = result.retrain(RECORD)
    np.testing.assert_allclose(predicted(again, X), predicted(result, X), rtol=0, atol=1e-9)
    assert before == [repr(step) for step in steps]


def test_each_generated_value_is_a_model():
    recipe = [{"_range_": [1, 3, 1], "param": "n_components", "model": PLSRegression}]
    result = run_pipeline(RECORD, recipe, host=SklearnHost())
    scores = [np.sqrt(np.mean((by_hand(lambda n=n: PLSRegression(n)) - Y) ** 2)) for n in (1, 2, 3)]
    selection, = result.outcome["execution_bundle"]["selections"].values()
    np.testing.assert_allclose([row["score"] for row in selection["ranked_candidates"]], sorted(scores), rtol=0, atol=1e-9)


def test_a_splitter_of_scikit_learn_gives_the_folds():
    record = json.loads(json.dumps(RECORD))
    record["fold_ids"] = [None] * 14
    result = run_pipeline(record, [KFold(4, shuffle=True, random_state=3), Ridge()], host=SklearnHost())
    folds = KFold(4, shuffle=True, random_state=3).split(X)
    np.testing.assert_allclose(held_out(result), by_hand(Ridge, folds), rtol=0, atol=1e-9)
    # The seed of the run reaches a splitter that has none.
    result = run_pipeline(record, [KFold(4, shuffle=True), Ridge(random_state=0)], host=SklearnHost())
    assert "`python:sklearn.model_selection.KFold` received 91 (random_state)" in seeds(result)[0]
    with pytest.raises(ValueError, match="GroupKFold.*group"):
        run_pipeline(record, [GroupKFold(3), Ridge()], host=SklearnHost())


def test_a_splitter_that_reads_no_feature_can_follow_the_scaler():
    data = json.loads(json.dumps(RECORD))
    data["fold_ids"] = [None] * len(data["fold_ids"])
    splitter = KFold(3, shuffle=True, random_state=4)
    result = run_pipeline(data, [StandardScaler(), splitter, Ridge(alpha=0.25)], host=SklearnHost())
    model = make_pipeline(StandardScaler(), Ridge(alpha=0.25))
    np.testing.assert_allclose(held_out(result), by_hand(lambda: model, splitter.split(X)), rtol=1e-10)


def test_a_class_of_n4m_is_written_by_its_name():
    from n4m import roles
    from nirs4all_core.methods import UnsupportedRecipe

    def refuse(operator):
        raise AssertionError(operator)

    snv, sparse = "n4m:preprocessing.scatter.snv", roles.SavitzkyGolay(window_length=7)
    named = {"class": "n4m:preprocessing.derivatives.savitzky_golay", "params": {"window_length": 7}}
    assert write_recipe([roles.SNV, roles.SNV(), "n4m.roles.SNV", sparse], refuse) == [snv, snv, snv, named]
    kennard = roles.KennardStone(test_size=0.25)
    assert write_recipe([kennard], refuse) == [{"split": {"class": "n4m:splitters.kennard_stone", "params": {"test_size": 0.25}}}]
    with pytest.raises(UnsupportedRecipe, match="n4m.roles"):
        write_recipe([type("Local", (), {"__module__": "n4m.somewhere"})], refuse)


def test_a_classifier_gives_its_probabilities():
    result = run_pipeline(CLASSES, [RandomForestClassifier(n_estimators=5, random_state=1)], host=SklearnHost())
    y = np.asarray(CLASSES["dataset"]["y"]["values"])[:12]
    model = RandomForestClassifier(n_estimators=5, random_state=1).fit(X, y)
    answer = result.predict(X)
    np.testing.assert_array_equal(np.array(answer["outputs"][0]["predictions"][0]["values"])[:, 0], model.predict(X))
    block, = answer["classification_probabilities"]
    np.testing.assert_allclose(block["values"], model.predict_proba(X), rtol=0, atol=1e-12)


def test_a_run_without_a_seed_is_repeated_and_says_the_seeds():
    recipe = [StandardScaler(), make_pipeline(PCA(2, svd_solver="randomized"), RandomForestRegressor(n_estimators=5))]
    first, second = (run_pipeline(RECORD, recipe, host=SklearnHost()) for _ in range(2))
    np.testing.assert_array_equal(held_out(first), held_out(second))
    np.testing.assert_array_equal(predicted(first, X), predicted(second, X))
    notice, = seeds(first)
    assert notice.startswith("no random_state given: seed 91 used for the run; step `")
    assert "(pca__random_state, randomforestregressor__random_state)" in notice
    seeded = {"pipeline": recipe, "root_seed": 5}
    other = run_pipeline(RECORD, {"schema": "dag-ml.pipeline-dsl.v1", "dsl": seeded}, host=SklearnHost())
    assert not np.array_equal(held_out(first), held_out(other))


class GlobalNoise(TransformerMixin, BaseEstimator):
    """Draws from the generator of NumPy, as code without `random_state` does."""

    def fit(self, X, y=None):
        self.weights_ = np.random.rand(X.shape[1])
        return self

    def transform(self, X):
        return X * self.weights_


def test_a_global_generator_is_seeded_then_put_back():
    np.random.seed(123)
    expected = np.random.RandomState(123).rand()
    first = run_pipeline(RECORD, [GlobalNoise(), Ridge(random_state=0)], host=SklearnHost())
    assert np.random.rand() == expected
    second = run_pipeline(RECORD, [GlobalNoise(), Ridge(random_state=0)], host=SklearnHost())
    np.testing.assert_array_equal(held_out(first), held_out(second))
    assert "GlobalNoise` received" in seeds(first)[0] and "(global NumPy generator)" in seeds(first)[0]


class Broken(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        raise KeyError("no such column")

    def predict(self, X):
        return X[:, 0]


def test_an_error_of_the_library_keeps_its_text():
    with pytest.raises(ValueError, match=r"PLSRegression` failed in Fit at step `model:compat.0`, fold `fold:declared:0`: ValueError: `n_components` upper bound"):
        run_pipeline(RECORD, [PLSRegression(n_components=50)], host=SklearnHost())
    with pytest.raises(ValueError, match="Broken` failed in Fit .*KeyError: 'no such column'"):
        run_pipeline(RECORD, [Broken()], host=SklearnHost())
    # A choice goes on without parameters that the data refuse, not without a broken model.
    result = run_pipeline(RECORD, [{"model": {"_or_": [PLSRegression(n_components=50), Ridge()]}}], host=SklearnHost())
    assert any("upper bound" in warning for warning in result.outcome["warnings"])


def test_the_refusals_name_the_operator():
    recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": ["sklearn.linear_model.Ridge"]}
    with pytest.raises((RuntimeError, ValueError), match="sklearn.linear_model.Ridge.* has no host for the operators of another library"):
        run_pipeline(RECORD, recipe)
    with pytest.raises(ValueError, match="the `python` host does not have it"):
        run_pipeline(RECORD, ["sklearn.linear_model.NoSuchModel"], host=SklearnHost())


def test_a_stored_model_needs_its_host(tmp_path):
    path = run_pipeline(RECORD, [Ridge()], host=SklearnHost()).export(tmp_path / "model.json")
    with pytest.raises((RuntimeError, ValueError), match="needs a `python` host that has it"):
        NativePipeline.load(path).predict(X)


def test_a_number_keeps_its_type():
    # For max_samples, 1.0 is all rows and 1 is one row.
    host = SklearnHost()
    recipe = host.recipe(RandomForestRegressor(max_samples=1.0))
    made = host._make(recipe["class"].removeprefix("python:"), json.loads(json.dumps(recipe["params"])))
    assert repr(made.max_samples) == "1.0"
    generated = run_pipeline(RECORD, pipeline=[{"_range_": [1, 3], "param": "max_depth", "model": DecisionTreeRegressor(random_state=1)}], host=host)
    assert len(generated.outcome["oof_averages"]) >= 1


def test_a_search_replaces_a_parameter_without_default():
    space = {"engine": "n4m", "n_trials": 3, "seed": 3, "model_params": {"max_depth": {"type": "int", "low": 1, "high": 4}}}
    result = run_pipeline(RECORD, pipeline=[{"model": DecisionTreeRegressor(random_state=1), "finetune_params": space}], host=SklearnHost())
    assert np.isfinite(held_out(result)).all()

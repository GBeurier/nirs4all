"""A recipe gives the values of scikit-learn in each form in which a user can write it."""

import json

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

import nirs4all
from nirs4all.operators.models import MetaModel
from nirs4all.workspace import open_workspace
from tests._core_reads import predict_stored

_RNG = np.random.default_rng(1)
_T = _RNG.normal(size=(60, 4))
X = (_T @ _RNG.normal(size=(4, 12)) + 0.3 * _RNG.normal(size=(60, 12))) * np.linspace(1, 40, 12) + 100
Y = _T @ [1.0, -0.6, 0.4, 0.2] + 0.2 * _RNG.normal(size=60) + 10


def _rmse(*steps):
    return float(np.sqrt(np.mean((cross_val_predict(make_pipeline(*steps), X, Y, cv=KFold(3)).ravel() - Y) ** 2)))


def _score(recipe, tmp_path, **options):
    with nirs4all.run(recipe, (X, Y), verbose=0, save_charts=False, workspace_path=tmp_path / "ws", **options) as result:
        return result.cv_best_score


@pytest.mark.parametrize("choice", [
    {"_or_": [StandardScaler(), MinMaxScaler()]},
    {"_or_": [StandardScaler(), MinMaxScaler(), None], "pick": 1},
    {"_cartesian_": [{"_or_": [StandardScaler(), MinMaxScaler()]}, {"_or_": [None]}]},
], ids=["or", "pick", "cartesian"])
def test_a_choice_can_be_written_under_the_word_preprocessing(tmp_path, choice):
    expected = min(_rmse(scaler, Ridge(5)) for scaler in (StandardScaler(), MinMaxScaler()))
    without_step = _rmse(Ridge(5)) if None in choice.get("_or_", ()) else np.inf
    score = _score([KFold(3), {"preprocessing": choice}, Ridge(5)], tmp_path)
    assert score == pytest.approx(min(expected, without_step), rel=1e-4)


@pytest.mark.parametrize("seed", [None, 3, 42])
def test_a_chain_with_a_count_keeps_its_first_choices(tmp_path, seed):
    """The seed of the run draws the other generators. Only `_seed_` in the step makes a chain a random draw."""
    recipe = [KFold(3), {"_chain_": [RobustScaler(), MinMaxScaler(), StandardScaler()], "count": 1}, Ridge(5)]
    assert _score(recipe, tmp_path, random_state=seed) == pytest.approx(_rmse(RobustScaler(), Ridge(5)), rel=1e-4)


@pytest.mark.parametrize("sampler", ["grid", "random"])
@pytest.mark.parametrize("values", [(1, 2, 3), np.arange(1, 4)], ids=["tuple", "array"])
def test_a_search_reads_a_tuple_or_an_array_of_values(tmp_path, values, sampler):
    pytest.importorskip("optuna")

    def search(choices):
        params = {"n_trials": 9, "sampler": sampler, "model_params": {"n_components": choices}}
        return _score([KFold(3), {"model": PLSRegression(), "finetune_params": params}], tmp_path, random_state=0)

    assert search(values) == search([1, 2, 3])


def test_a_recipe_with_an_infinite_parameter_is_stored(tmp_path):
    selector = SelectFromModel(Ridge(), threshold=-np.inf, max_features=5)
    with nirs4all.run([KFold(3), selector, Ridge(5)], (X, Y), verbose=0, save_charts=False, workspace_path=tmp_path / "ws") as result:
        assert result.cv_best_score == pytest.approx(_rmse(selector, Ridge(5)), rel=1e-4)
        exported = result.export(tmp_path / "model.n4a")
    expected = make_pipeline(selector, Ridge(5)).fit(X, Y).predict(X)
    np.testing.assert_allclose(np.asarray(nirs4all.predict(exported, X).y_pred).ravel(), expected, rtol=1e-4)
    with open_workspace(tmp_path / "ws") as workspace:
        (run,) = workspace.runs()
    np.testing.assert_allclose(np.ravel(predict_stored(tmp_path / "ws", run["run_id"], X).y_pred), expected, rtol=1e-4)


class _Scaled(RegressorMixin, BaseEstimator):
    """A Ridge that takes its parameters through **kwargs, as the classes of XGBoost and LightGBM do."""

    def __init__(self, **options):
        self.options = options

    def get_params(self, deep=True):
        return {"alpha": 1.0, "fit_intercept": True, **self.options}

    def set_params(self, **options):
        self.options.update(options)
        return self

    def fit(self, X, y):
        self.model_ = Ridge(**self.get_params()).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


def _with_options(kind):
    if kind == "own class":
        return _Scaled(alpha=500.0)
    if kind == "xgboost":
        return pytest.importorskip("xgboost").XGBRegressor(n_estimators=12, learning_rate=0.3, max_depth=2, n_jobs=1)
    return pytest.importorskip("lightgbm").LGBMRegressor(
        n_estimators=12, min_child_samples=5, feature_fraction=0.4, feature_fraction_seed=3, n_jobs=1, verbose=-1)


@pytest.mark.parametrize("kind", ["own class", "xgboost", "lightgbm"])
@pytest.mark.parametrize("place", ["alone", "choice", "pipeline", "retrain"])
def test_a_model_keeps_the_parameters_that_it_takes_through_kwargs(tmp_path, place, kind):
    """The run used the defaults of the class without a message, also in SDK 1.10.0."""
    model, x = _with_options(kind), X.astype(np.float32)
    steps = {"choice": [{"_or_": [RobustScaler(), RobustScaler()]}, model], "pipeline": [make_pipeline(RobustScaler(), model)]}
    options = {"verbose": 0, "random_state": 0}
    with nirs4all.run([KFold(3), *steps.get(place, [RobustScaler(), model])], (x, Y), save_charts=False, **options) as result:
        file, score = result.export(tmp_path / "model.n4a"), result.cv_best_score
    if place == "retrain":
        with nirs4all.retrain(file, (x, Y), mode="full", **options) as again:
            file = again.export(tmp_path / "again.n4a")
    by_hand = make_pipeline(RobustScaler(), clone(model))
    folds = cross_val_predict(by_hand, x, Y, cv=KFold(3)).ravel()
    assert score == pytest.approx(np.sqrt(np.mean((folds - Y) ** 2)), rel=1e-4)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(file, x).y_pred), by_hand.fit(x, Y).predict(x), rtol=1e-4)


def test_a_tuple_of_steps_can_hold_models_in_branches(tmp_path):
    recipe = [KFold(3), {"branch": {"a": [Ridge(5)], "b": [PLSRegression(1)]}}]
    assert _score(tuple(recipe), tmp_path) == pytest.approx(min(_rmse(Ridge(5)), _rmse(PLSRegression(1))), rel=1e-4)


class _Hidden(BaseEstimator):
    """A step whose setting is not in the arguments of its class."""

    def __init__(self):
        self.bands = object()

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


def test_a_recipe_of_the_workspace_runs_as_it_was_written(tmp_path):
    steps = [KFold(3), StandardScaler(), {"model": {"_or_": [Ridge(5), PLSRegression(2)]}}]
    with nirs4all.run(steps, (X, Y), verbose=0, save_charts=False, workspace_path=tmp_path / "ws") as result:
        expected = result.cv_best_score
    with open_workspace(tmp_path / "ws") as workspace:
        workspace.save_recipe("objects", steps)
        workspace.save_recipe("run", from_run=workspace.runs()[0]["run_id"])
        kept = [workspace.recipe(name)["pipeline"] for name in ("objects", "run")]
        with pytest.raises(ValueError, match="Step 2 holds a `.*_Hidden` that has no words"):
            workspace.save_recipe("hidden", [KFold(3), _Hidden(), Ridge(5)])
    assert set(kept[0]) == {"schema", "dsl"}
    (tmp_path / "recipe.json").write_text(json.dumps(kept[0]), encoding="utf-8")
    kept.append(tmp_path / "recipe.json")
    assert [_score(recipe, tmp_path) for recipe in kept] == [expected] * 3
    with pytest.raises(ValueError, match="key `schema`: expected `dag-ml.pipeline-dsl.v1`"):
        _score({"schema": "other", "dsl": steps}, tmp_path)


@pytest.mark.parametrize("merge", [[], [{"merge": "predictions"}]], ids=["short", "merge"])
def test_a_choice_of_stacks_is_the_choice_of_their_last_models(tmp_path, merge):
    """A `MetaModel` stands for a merge and a model, also inside a generator."""
    models = [KFold(3), {"branch": [[PLSRegression(2)], [Ridge(5)]]}]
    plain = _score([*models, {"merge": "predictions"}, {"model": {"_or_": [Ridge(0.1), Ridge(1e3)]}}], tmp_path)
    if not merge:
        models = [KFold(3), PLSRegression(2), Ridge(5)]
    choice = {"model": {"_or_": [MetaModel(Ridge(0.1)), MetaModel(Ridge(1e3))]}}
    assert _score([*models, *merge, choice], tmp_path) == pytest.approx(plain, rel=1e-12)


@pytest.mark.parametrize("nothing", [[], [None]], ids=["empty", "none"])
def test_a_branch_without_steps_reads_the_features_as_they_are(tmp_path, nothing):
    recipe = [KFold(3), {"branch": {"scaled": [StandardScaler()], "raw": nothing}}, Ridge(5)]
    with nirs4all.run(recipe, (X, Y), verbose=0, save_charts=False, workspace_path=tmp_path / "ws") as result:
        scores = sorted(row["val_score"] for row in result.top(2))
    assert scores == pytest.approx(sorted([_rmse(Ridge(5)), _rmse(StandardScaler(), Ridge(5))]), rel=1e-4)


def test_the_search_of_a_stack_runs_with_the_two_engines(tmp_path):
    pytest.importorskip("optuna")
    stack = [KFold(3), PLSRegression(2), Ridge(5)]
    params = {"n_trials": 3, "sampler": "grid", "model_params": {"alpha": [0.1, 10.0, 1e4]}}
    scores = [_score([*stack, {"model": MetaModel(Ridge()), "finetune_params": {**params, **engine}}], tmp_path) for engine in ({}, {"engine": "optuna"})]
    assert scores[0] == pytest.approx(scores[1], rel=1e-12)
    written = [_score([*stack, {"model": MetaModel(Ridge(alpha))}], tmp_path) for alpha in params["model_params"]["alpha"]]
    assert min(written) * 0.99 <= scores[0] < max(written)


def test_an_array_of_steps_is_a_list_of_steps(tmp_path):
    steps = [KFold(3), StandardScaler(), Ridge(5)]
    assert _score(np.array(steps, dtype=object), tmp_path / "array") == pytest.approx(_rmse(*steps[1:]), rel=1e-9)


def test_the_targets_keep_the_names_that_the_arrays_declare(tmp_path):
    y = np.c_[Y, Y**2]
    data = {"X": X, "y": y, "target_names": ["protein", "moisture"]}
    result = nirs4all.run([KFold(3), Ridge(5)], data, verbose=0, save_charts=False, workspace_path=tmp_path / "ws")
    answer = nirs4all.predict(result.export(tmp_path / "model.n4a"), X)
    assert answer.metadata["target_names"] == ["protein", "moisture"]
    np.testing.assert_allclose(answer.y_pred, Ridge(5).fit(X, y).predict(X), rtol=1e-9)
    for names, message in ((["protein"], "2 targets need one name each"), (["protein", "protein"], r'2 targets need one name each, got \["protein","protein"\]')):
        with pytest.raises(ValueError, match=message):
            nirs4all.run([KFold(3), Ridge(5)], {**data, "target_names": names}, verbose=0, save_charts=False, save_artifacts=False)

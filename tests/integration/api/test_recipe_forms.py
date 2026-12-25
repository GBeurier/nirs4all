"""A recipe gives the values of scikit-learn in each form in which a user can write it."""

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
from nirs4all.pipeline.config.generator import expand_spec
from nirs4all.workspace.store import WorkspaceStore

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
    with WorkspaceStore(tmp_path / "ws") as store:
        (pipeline_id,) = store.list_pipelines()["pipeline_id"].to_list()
        step = store.get_pipeline(pipeline_id)["expanded_config"][1]
    assert step["params"]["threshold"] == -np.inf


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


@pytest.mark.parametrize("form", [tuple, lambda steps: np.array([*steps, None], dtype=object)[:-1]], ids=["tuple", "array"])
def test_a_tuple_or_an_array_of_steps_can_hold_models_in_branches(tmp_path, form):
    recipe = [KFold(3), {"branch": {"a": [Ridge(5)], "b": [PLSRegression(1)]}}]
    assert _score(form(recipe), tmp_path) == pytest.approx(min(_rmse(Ridge(5)), _rmse(PLSRegression(1))), rel=1e-4)


@pytest.mark.parametrize("number", [int, np.int64, np.float32])
def test_a_range_can_hold_numpy_numbers(number):
    assert expand_spec({"_range_": [number(1), number(5), number(2)]}) == [1, 3, 5]
    assert expand_spec({"_range_": {"from": number(1), "to": number(5), "step": 2}}) == [1, 3, 5]
    assert expand_spec({"_log_range_": {"from": number(1), "to": number(100), "num": 3}}) == pytest.approx([1, 10, 100])

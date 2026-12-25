"""A setting that the user writes is used in every place of a recipe, or a message names it. The referee is the computation by hand."""

import copy
import decimal
import enum
import functools
import operator
import pathlib
import warnings

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LogisticRegression, Ridge, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold, ShuffleSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.pipeline import PipelineConfigs


class Holder(TransformerMixin, BaseEstimator):
    def __init__(self, value=None):
        self.value = value

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return X

_RNG = np.random.default_rng(0)
X = _RNG.normal(size=(60, 6))
Y = X**3 @ np.array([1.0, -0.6, 0.4, 0.2, 0.1, -0.1]) * 0.3 + 0.1 * _RNG.normal(size=60) + 5


def _by_hand(*steps):
    """RMSECV of the very objects of the user: copies, no clone from the constructor."""
    predicted = np.empty(len(Y))
    for train, test in KFold(3).split(X):
        fitted, held_out = X[train], X[test]
        *transformers, model = copy.deepcopy(steps)
        for step in transformers:
            fitted, held_out = step.fit(fitted, Y[train]).transform(fitted), step.transform(held_out)
        predicted[test] = np.ravel(model.fit(fitted, Y[train]).predict(held_out))
    return float(np.sqrt(np.mean((predicted - Y) ** 2)))


def _run(recipe, tmp_path, data=(X, Y)):
    return nirs4all.run(recipe, data, verbose=0, save_charts=False, random_state=0, workspace_path=tmp_path / "ws")


@pytest.mark.parametrize("place", ["alone", "pipeline", "choice", "retrain"])
def test_one_column_is_not_all_columns(tmp_path, place):
    forest = RandomForestRegressor(n_estimators=10, max_features=1, random_state=0)
    step = {"alone": forest, "pipeline": make_pipeline(forest), "choice": {"_or_": [forest]}, "retrain": forest}[place]
    with _run([KFold(3), step], tmp_path) as result:
        score = result.cv_best_score
        if place == "retrain":
            path = result.export(tmp_path / "model.n4a")
    if place == "retrain":
        with nirs4all.retrain(path, (X, Y), verbose=0, save_charts=False) as again:
            score = again.cv_best_score
    assert score == pytest.approx(_by_hand(forest), rel=1e-6)


def _forest():
    return RandomForestRegressor(n_estimators=5, random_state=np.random.RandomState(4))


@pytest.mark.parametrize("recipe", [
    [KFold(3), make_pipeline(_forest())], [KFold(3), TransformedTargetRegressor(_forest())], [KFold(3), {"_or_": [make_pipeline(_forest()), Ridge()]}],
    [KFold(3, shuffle=True, random_state=np.random.RandomState(4)), {"model": Ridge(), "alpha": {"_range_": [1, 3]}}],
], ids=["pipeline", "inside a model", "choice", "splitter beside a range"])
def test_a_random_state_without_text_form_is_refused(tmp_path, recipe):
    with pytest.raises(Exception, match=r"(RandomForestRegressor|KFold) cannot keep random_state=RandomState\(.*Write a whole number, such as random_state=4"):
        _run(recipe, tmp_path)


@pytest.mark.parametrize("value", [{3}, [1, {3}], pathlib.Path("a"), decimal.Decimal(3), b"a", 3 + 1j, slice(3), np.random.default_rng(4), expit], ids=lambda value: type(value).__name__)
def test_a_value_without_text_form_is_refused_in_a_pipeline(tmp_path, value):
    with pytest.raises(Exception, match="Holder cannot keep value=.*Write a"):
        _run([KFold(3), make_pipeline(Holder(value), Ridge())], tmp_path)


@pytest.mark.parametrize("step", [FunctionTransformer(np.fix), FunctionTransformer(operator.neg), Holder(np.dtype("float32")), Holder(set()), Holder((1, "a")), Holder(np.arange(3))],
                         ids=["numpy function", "operator", "dtype", "empty set", "tuple", "array"])
def test_a_value_with_a_text_form_still_runs_in_a_pipeline(tmp_path, step):
    with _run([KFold(3), make_pipeline(step, Ridge())], tmp_path) as result:
        assert result.cv_best_score == pytest.approx(_by_hand(step, Ridge()), rel=1e-5)


class Kind(enum.Enum):
    PLAIN = 1
    CUBE = 3


class Number(enum.IntEnum):
    CUBE = 3


class PowerRidge(Ridge):
    """A model that compares its argument with the members of an Enum."""

    def __init__(self, kind=None, alpha=1.0):
        super().__init__(alpha=alpha)
        self.kind = kind

    def _bend(self, X):
        return X**3 if self.kind is Kind.CUBE or self.kind is Number.CUBE else X

    def fit(self, X, y):
        return super().fit(self._bend(X), y)

    def predict(self, X):
        return super().predict(self._bend(X))


def near(distances):
    return 1 / (distances + 1) ** 2


@pytest.mark.parametrize("steps", [
    [RidgeCV([0.1, 300.0], cv=KFold(5))], [GridSearchCV(Ridge(), {"alpha": [0.1, 300.0]}, cv=KFold(4))], [LassoCV(cv=ShuffleSplit(3, random_state=1), random_state=0)],
    [KNeighborsRegressor(weights=near)], [TransformedTargetRegressor(Ridge(), func=np.log, inverse_func=np.exp)], [FunctionTransformer(np.cbrt), Ridge()],
    [PowerRidge(Kind.CUBE)], [PowerRidge(Number.CUBE)],
], ids=["splitter", "splitter of a search", "random splitter", "function", "numpy functions", "numpy function of a step", "enum", "whole number enum"])
@pytest.mark.parametrize("place", ["alone", "choice"])
def test_an_object_or_a_function_as_an_argument_is_used(tmp_path, steps, place):
    *before, model = steps
    with _run([KFold(3), *before, {"_or_": [model]} if place == "choice" else model], tmp_path) as result:
        assert result.cv_best_score == pytest.approx(_by_hand(*steps), rel=1e-5)
        path = result.export(tmp_path / "model.n4a")
    fitted = X
    for step in before:
        fitted = step.fit_transform(fitted)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(path, X[:4], verbose=0).y_pred), copy.deepcopy(model).fit(fitted, Y).predict(fitted[:4]), rtol=1e-4)


def test_a_search_tries_the_objects_that_it_names(tmp_path):
    def search(model, **space):
        with _run([KFold(3), {"model": model, "finetune_params": {"n_trials": 2, "sampler": "grid", "model_params": space}}], tmp_path) as result:
            return result.cv_best_score

    assert search(PowerRidge(), kind=[Kind.PLAIN, Kind.CUBE]) == pytest.approx(_by_hand(PowerRidge(Kind.CUBE)), rel=1e-5)
    with pytest.raises(Exception, match="finetune_params cannot keep .*lambda"):
        search(KNeighborsRegressor(), weights=["uniform", lambda distances: 1 / distances])


@pytest.mark.parametrize("step, message", [
    (_forest(), "cannot keep random_state=RandomState.*Write a whole number, such as random_state=4"), (KNeighborsRegressor(weights=lambda distances: 1 / distances), "cannot keep weights=<function"),
    (FunctionTransformer(lambda X: X), "cannot keep func=<function"), (Holder({3}), r"cannot keep value=\{3\}"), (Holder(expit), "cannot keep value=<ufunc 'expit'>"),
    (functools.partial(Ridge, 3), r"such as Ridge\(\.\.\.\)"),
], ids=["random state", "lambda", "lambda of a step", "set", "other ufunc", "partial"])
def test_a_value_without_text_form_is_refused_in_a_step(tmp_path, step, message):
    with pytest.raises(Exception, match=message):
        _run([KFold(3), step, Ridge()], tmp_path)


def test_a_random_state_of_the_splitter_alone_still_runs(tmp_path):
    folds = KFold(3, shuffle=True, random_state=np.random.RandomState(4))
    predicted = np.empty(len(Y))
    for train, test in copy.deepcopy(folds).split(X):
        predicted[test] = Ridge().fit(X[train], Y[train]).predict(X[test])
    with _run([folds, Ridge()], tmp_path) as result:
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((predicted - Y) ** 2)), rel=1e-5)


@pytest.mark.parametrize("model", [LogisticRegression(class_weight={0: 1, 1: 40}), make_pipeline(LogisticRegression(class_weight={0: 1, 1: 40})),
                                   GridSearchCV(LogisticRegression(), {"class_weight": [{0: 1, 1: 40}]})], ids=["alone", "pipeline", "search"])
def test_a_class_weight_with_number_keys_can_be_trained_again(tmp_path, model):
    labels = (Y > np.quantile(Y, 0.8)).astype(int)
    with _run([KFold(3), model], tmp_path, (X, labels)) as result:
        score, path = result.cv_best_score, result.export(tmp_path / "model.n4a")
    for again in ("again.n4a", "third.n4a"):
        with nirs4all.retrain(path, (X, labels), verbose=0, save_charts=False) as trained:
            assert trained.cv_best_score == score
            path = trained.export(tmp_path / again)


def _network(outputs=1, activation=None, **compiled):
    keras = pytest.importorskip("keras")
    keras.utils.set_random_seed(3)
    made = keras.Sequential([keras.layers.Input((6,)), keras.layers.Dense(8, activation="relu"), keras.layers.Dense(outputs, activation=activation)])
    if compiled:
        made.compile(**compiled)
    return made


def _trained(network, y=Y, **train_params):
    """Predictions of a network after the training of one fold."""
    import keras

    from nirs4all.pipeline.dagml.framework_estimator import DagMLFrameworkEstimator, framework_model_params

    task = {"task_type": "multiclass_classification", "num_classes": 3} if y.dtype.kind == "i" else {}
    keras.utils.set_random_seed(5)
    return DagMLFrameworkEstimator(**framework_model_params(network), **task, **{"epochs": 5, "batch_size": 8, **train_params}).fit(X, y).model_.predict(X, verbose=0)


@pytest.mark.tensorflow
def test_a_compiled_keras_network_keeps_its_optimizer_and_loss(tmp_path):
    keras = pytest.importorskip("keras")

    def score(network, **train_params):
        fit = {"epochs": 20, "batch_size": 8, "patience": 1000, "best_model_memory": False, **train_params}
        with _run([KFold(3), {"model": network, "train_params": fit}], tmp_path) as result:
            return result.cv_best_score

    def compiled():
        return _network(optimizer=keras.optimizers.SGD(0.05), loss="mae")

    predicted = np.empty(len(Y))
    for train, test in KFold(3).split(X):
        model = compiled()
        model.fit(X[train].astype("float32"), Y[train], validation_split=0.2, epochs=20, batch_size=8, verbose=0)
        predicted[test] = model.predict(X[test].astype("float32"), verbose=0).ravel()
    by_hand = float(np.sqrt(np.mean((predicted - Y) ** 2)))
    # The run shuffles the rows of an epoch with its own seed.
    assert score(compiled()) == pytest.approx(by_hand, rel=0.05)


@pytest.mark.tensorflow
def test_the_settings_of_a_run_replace_only_those_that_they_name():
    keras = pytest.importorskip("keras")

    def compiled(rate=0.05):
        return _network(optimizer=keras.optimizers.SGD(rate, momentum=0.5), loss="mae", metrics=["mse"])

    schedule = keras.optimizers.schedules.ExponentialDecay(0.05, 20, 0.5)
    sgd = keras.optimizers.SGD
    for network, named, same in [
        (compiled(), {}, {"compile_params": {"optimizer": sgd(0.05, momentum=0.5), "loss": "mae"}}),
        (compiled(schedule), {}, {"compile_params": {"optimizer": sgd(schedule, momentum=0.5), "loss": "mae"}}),
        (compiled(schedule), {"lr": 0.02}, {"compile_params": {"optimizer": sgd(0.02, momentum=0.5), "loss": "mae"}}),
        (compiled(), {"loss": keras.losses.Huber(0.3)}, {"compile_params": {"optimizer": sgd(0.05, momentum=0.5), "loss": keras.losses.Huber(0.3)}}),
        (_network(optimizer="sgd", loss=keras.losses.Huber(0.3)), {}, {"compile_params": {"optimizer": "sgd", "loss": keras.losses.Huber(0.3)}}),
        (compiled(), {"optimizer": "Adam"}, {"loss": "mae"}),
        (compiled(), {"compile_params": {"loss": "mse"}}, {"compile_params": {"optimizer": sgd(0.05, momentum=0.5), "loss": "mse"}}),
        (compiled(), {"optimizer": "adam", "loss": "mse"}, {}),
    ]:
        np.testing.assert_array_equal(_trained(network, **named), _trained(_network(), **same))


@pytest.mark.tensorflow
def test_a_compiled_classifier_learns_from_class_numbers():
    keras = pytest.importorskip("keras")
    labels = np.digitize(Y, np.quantile(Y, [1 / 3, 2 / 3])).astype(int)
    expected = _trained(_network(3, "softmax"), labels, optimizer="sgd", lr=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for loss, metrics in (("categorical_crossentropy", [keras.metrics.AUC()]), ("sparse_categorical_crossentropy", None)):
            network = _network(3, "softmax", optimizer=keras.optimizers.SGD(0.05), loss=loss, metrics=metrics)
            np.testing.assert_array_equal(_trained(network, labels), expected)
    network = _network(3, "softmax", optimizer=keras.optimizers.SGD(0.05), loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.2))
    with pytest.warns(UserWarning, match="trained with 'sparse_categorical_crossentropy'"):
        np.testing.assert_array_equal(_trained(network, labels), expected)


def _said(steps):
    """The warnings about the keys of a recipe."""
    from nirs4all.pipeline.config.step_options import warn_unused_step_keys

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_unused_step_keys(steps)
    return " ".join(str(warning.message) for warning in caught)


@pytest.mark.parametrize(("key", "step"), [
    ("steps", {"model": PLSRegression(), "n_components": {"_range_": {"from": 1, "to": 5, "steps": 2}}}),
    ("logg", {"model": Ridge(), "finetune_params": {"n_trials": 3, "model_params": {"alpha": {"type": "float", "min": 0.1, "max": 9.0, "logg": True}}}}),
    ("operation", {"concat_transform": {"operations": [StandardScaler()], "operation": 1}}),
    ("target_size", {"sample_augmentation": {"transformers": [StandardScaler()], "target_size": 40}}),
    ("probability", {"sample_augmentation": {"transformers": [{"transformer": StandardScaler(), "probability": 0.1}]}}),
    ("param", {"class": "sklearn.pipeline.Pipeline", "params": {"steps": [["a", {"class": "sklearn.decomposition.PCA", "param": {"n_components": 2}}]]}}),
    ("param", {"instance": "sklearn.linear_model.Ridge", "param": {"alpha": 2}}),
])
def test_an_unknown_key_of_a_value_gives_a_warning(key, step):
    assert repr(key) in _said([step])


def test_the_known_keys_of_a_value_give_no_warning():
    space = {"alpha": {"type": "float", "min": 0.1, "max": 9.0, "log": True}, "tol": ("float", 1e-5, 1e-3), "solver": {"type": "categorical", "choices": ["svd"]}}
    assert _said([
        {"sample_augmentation": {"transformers": [{"transformer": StandardScaler(), "variation_scope": "batch"}], "balance": "y", "target_size": 40}},
        {"concat_transform": {"operations": [StandardScaler(), MinMaxScaler()]}},
        {"model": Ridge(), "alpha": {"_log_range_": {"from": 1, "to": 9, "num": 2}}},
        {"model": Ridge(), "finetune_params": {"n_trials": 3, "model_params": space}},
    ]) == ""


def test_an_unknown_key_at_the_root_of_a_recipe_gives_a_warning(tmp_path):
    with pytest.warns(UserWarning, match="random_stat"), _run({"pipeline": [KFold(3), Ridge()], "name": "mine", "random_stat": 3}, tmp_path):
        pass


def _files(tmp_path):
    np.savetxt(tmp_path / "x.csv", X, delimiter=";", header=";".join(map(str, range(6))), comments="")
    np.savetxt(tmp_path / "y.csv", Y, header="y", comments="")
    np.savetxt(tmp_path / "m.csv", np.repeat(np.arange(20), 3), fmt="s%d", header="sample_id", comments="")
    return {"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), "train_group": str(tmp_path / "m.csv")}


def test_an_unknown_key_of_a_dataset_of_files_gives_a_warning(tmp_path):
    known = {**_files(tmp_path), "task": "regression", "train_x_param": {"delimiter": ";"}, "delimiter": ";"}
    with pytest.warns(UserWarning, match="'global_param'"):
        DatasetConfigs({**known, "global_param": {"header_unit": "nm"}})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DatasetConfigs(known)


def test_a_mapping_is_not_the_column_of_an_aggregation(tmp_path):
    with pytest.raises(ValueError, match="takes the name of one column.*'aggregate_method': 'mean'"):
        DatasetConfigs({**_files(tmp_path), "aggregation": {"group_by": "sample_id", "method": "mean"}})


class Power(TransformerMixin, BaseEstimator):
    def __init__(self, power=1.0):
        self.power = power

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X**self.power


class PassedOn(Power):
    def __init__(self, label="a", **kwargs):
        super().__init__(**kwargs)
        self.label = label


class SetByTheClass(Power):
    def __init__(self, label="a", **kwargs):
        super().__init__(power=3.0, **kwargs)
        self.label = label


class KeptTogether(Power):
    def __init__(self, label="a", **kwargs):
        self.label = label
        self.kwargs = kwargs

    def transform(self, X):
        return X ** self.kwargs["power"]


class Renamed(Power):
    def __init__(self, power=1.0):
        self.p = power


@pytest.mark.parametrize("step", [PassedOn(power=3.0), SetByTheClass("b"), KeptTogether(power=3.0)], ids=lambda step: type(step).__name__)
@pytest.mark.parametrize("place", ["alone", "pipeline", "choice"])
def test_an_argument_passed_to_the_parent_class_is_used(tmp_path, step, place):
    recipe = {"alone": [step, Ridge()], "pipeline": [make_pipeline(step, Ridge())], "choice": [{"_or_": [step]}, Ridge()]}[place]
    with _run([KFold(3), *recipe], tmp_path) as result:
        assert result.cv_best_score == pytest.approx(_by_hand(step, Ridge()), rel=1e-5)
        path = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(nirs4all.predict(path, X[:4], verbose=0).y_pred.ravel(), Ridge().fit(X**3, Y).predict(X[:4] ** 3), rtol=1e-4)


@pytest.mark.parametrize("recipe", [[Renamed(3.0), Ridge()], [make_pipeline(Renamed(3.0), Ridge())]], ids=["alone", "pipeline"])
def test_an_argument_kept_under_another_name_is_refused(tmp_path, recipe):
    with pytest.raises(Exception, match="Renamed does not keep its argument 'power'.*Write self.power = power"):
        _run([KFold(3), *recipe], tmp_path)


def test_the_training_settings_of_a_search_keep_number_keys(tmp_path):
    labels = (Y > np.median(Y)).astype(int)
    search = {"n_trials": 1, "sampler": "grid", "model_params": {"C": [0.3]}, "train_params": {"class_weight": {0: 1, 1: 40}}}
    with _run([KFold(3), {"model": LogisticRegression(), "finetune_params": search}], tmp_path, (X, labels)) as result:
        score = result.cv_best_score
        assert result.tuning_result.trials[0].params == {"C": 0.3, "class_weight.0": 1, "class_weight.1": 40}
    with _run([KFold(3), LogisticRegression(C=0.3)], tmp_path, (X, labels)) as result:  # These settings serve the search only.
        assert score == result.cv_best_score


@pytest.mark.parametrize("kind", ["datetime64[ns]", "datetime64[D]", object])
def test_a_date_with_a_time_is_refused_as_a_class_and_its_text_is_used(tmp_path, kind):
    days = np.array(["2020-01-01T08", "2021-01-01T08"], dtype="datetime64[us]")[(Y > np.median(Y)).astype(int)].astype(kind)
    with pytest.raises(Exception, match=r"y\.astype\(str\)"):
        _run([KFold(3), LogisticRegression()], tmp_path, (X, days))
    with _run([KFold(3), LogisticRegression()], tmp_path, (X, days.astype(str))) as result:
        path = result.export(tmp_path / "model.n4a")
    assert nirs4all.predict(path, X, verbose=0).y_pred.ravel().tolist() == LogisticRegression().fit(X, days.astype(str)).predict(X).tolist()


def test_several_final_models_of_pipeline_configs_name_the_list_form(tmp_path):
    from n4m import roles

    recipe = [KFold(3), {"_or_": [roles.SNV(), StandardScaler()]}, Ridge()]
    with pytest.raises(Exception, match="give the list of steps to run"):
        nirs4all.run(PipelineConfigs(recipe), (X, Y), refit={"top_k": 2}, verbose=0, save_charts=False, workspace_path=tmp_path / "a")
    nirs4all.run(recipe, (X, Y), refit={"top_k": 2}, verbose=0, save_charts=False, workspace_path=tmp_path / "b").close()

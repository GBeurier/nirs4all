"""A setting that the user writes is used in every place of a recipe, or a message names it. The referee is the computation by hand."""

import copy
import decimal
import operator
import pathlib
import warnings

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

import nirs4all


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


@pytest.mark.parametrize("value", [{3}, [1, {3}], pathlib.Path("a"), decimal.Decimal(3), b"a", 3 + 1j, slice(3), np.random.default_rng(4), np.log1p], ids=lambda value: type(value).__name__)
def test_a_value_without_text_form_is_refused_in_a_pipeline(tmp_path, value):
    with pytest.raises(Exception, match="Holder cannot keep value=.*Write a"):
        _run([KFold(3), make_pipeline(Holder(value), Ridge())], tmp_path)


@pytest.mark.parametrize("step", [FunctionTransformer(np.fix), FunctionTransformer(operator.neg), Holder(np.dtype("float32")), Holder(set()), Holder((1, "a")), Holder(np.arange(3))],
                         ids=["numpy function", "operator", "dtype", "empty set", "tuple", "array"])
def test_a_value_with_a_text_form_still_runs_in_a_pipeline(tmp_path, step):
    with _run([KFold(3), make_pipeline(step, Ridge())], tmp_path) as result:
        assert result.cv_best_score == pytest.approx(_by_hand(step, Ridge()), rel=1e-5)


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

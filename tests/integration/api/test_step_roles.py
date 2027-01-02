"""Classes with several roles: each result is the one of the same recipe in scikit-learn alone."""

import warnings

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import IsolationForest, StackingRegressor
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from tests._core_reads import lines, numbers

RNG = np.random.default_rng(0)
X = RNG.normal(size=(60, 8)).astype(np.float32)
Y = X[:, 0] + X[:, 1] ** 2 + RNG.normal(size=60) * 0.2
WHOLE = np.round(Y * 6 + 30)
TEXT = np.array(["low", "middle", "high"])[np.digitize(X[:, 0] + RNG.normal(size=60) * 0.3, [-0.4, 0.4])]
CV = KFold(3, shuffle=True, random_state=1)


class GatedRidge(RegressorMixin, BaseEstimator):
    """A regressor that keeps a classifier in ``model``."""

    def __init__(self, model=None):
        self.model = model

    def fit(self, X, y):
        self.ridge_ = Ridge().fit(X, y)
        return self

    def predict(self, X):
        return self.ridge_.predict(X)


class IterativeRidge(RegressorMixin, BaseEstimator):
    """``steps`` is a number here, not the steps of a Pipeline."""

    def __init__(self, steps=3):
        self.steps = steps

    def fit(self, X, y):
        self.ridge_ = Ridge(self.steps).fit(X, y)
        return self

    def predict(self, X):
        return self.ridge_.predict(X)


class PLSDA(PLSRegression, ClassifierMixin):
    """scikit-learn takes its tag from the first base and calls it a regressor."""

    def fit(self, X, y):
        self.classes_, codes = np.unique(y, return_inverse=True)
        return super().fit(X, np.eye(len(self.classes_))[codes])

    def predict(self, X):
        return self.classes_[np.argmax(super().predict(X), axis=1)]


class NearestMean(ClassifierMixin, BaseEstimator):
    def __init__(self, shrink=0.0):
        self.shrink = shrink

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.means_ = np.stack([X[y == label].mean(axis=0) for label in self.classes_]) * (1 - self.shrink)
        return self

    def predict(self, X):
        return self.classes_[np.argmin(((np.asarray(X)[:, None] - self.means_) ** 2).sum(axis=2), axis=1)]


class Threshold(BaseEstimator):
    """A classifier without a mixin, on a regressor."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.fitted_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return (np.ravel(self.fitted_.predict(X)) >= 0.5).astype(int)


class AboveMedian(BaseEstimator):
    """A regressor without a mixin, on a classifier."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.fitted_ = clone(self.estimator).fit(X, np.ravel(y) > np.median(y))
        return self

    def predict(self, X):
        return self.fitted_.predict_proba(X)[:, 1]


class SplitBands(TransformerMixin, BaseEstimator):
    """A transformer with a method named ``split``."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def split(self, X):
        return X[:, ::2], X[:, 1::2]

    def transform(self, X):
        even, odd = self.split(np.asarray(X))
        return even * odd


def out_of_fold(model, y):
    predicted = np.empty(len(y), dtype=y.dtype)
    for train, held_out in CV.split(X):
        predicted[held_out] = np.ravel(clone(model).fit(X[train], y[train]).predict(X[held_out]))
    return predicted


def rmse(model, y):
    return np.sqrt(np.mean((out_of_fold(model, y) - y) ** 2))


def run(recipe, y, folder):
    return nirs4all.run(recipe, (X, y), workspace_path=folder / "workspace", save_charts=False, verbose=0, random_state=0)


@pytest.mark.parametrize("step", [RFE(Ridge(), n_features_to_select=3), make_pipeline(StandardScaler(), RFE(Ridge(), n_features_to_select=3))], ids=["RFE", "Pipeline"])
def test_a_transformer_that_also_predicts_is_a_step_in_a_choice(tmp_path, step):
    with run([CV, {"_or_": [step, MinMaxScaler()]}, Ridge()], Y, tmp_path) as result:
        scores = sorted(row["score"] for row in lines(result, partition="cv", fold="folds"))
    expected = [rmse(make_pipeline(first, Ridge()), Y) for first in (step, MinMaxScaler())]
    np.testing.assert_allclose(scores, sorted(expected), rtol=1e-4)


@pytest.mark.parametrize(("model", "y"), [
    pytest.param(StackingRegressor([("a", Ridge()), ("b", PLSRegression(3))]), WHOLE, id="stack without a final model, whole numbers"),
    pytest.param(GatedRidge(LogisticRegression()), WHOLE, id="regressor that holds a classifier"),
    pytest.param(GridSearchCV(GatedRidge(), {"model": [None]}, cv=3), WHOLE, id="search around an own regressor"),
])
def test_a_regressor_is_scored_as_a_regressor(tmp_path, model, y):
    with run([CV, model], y, tmp_path) as result:
        assert result.best.score() == pytest.approx(rmse(model, y), rel=1e-4)


@pytest.mark.parametrize("recipe", [(CV, StandardScaler(), Ridge()), make_pipeline(StandardScaler(), Ridge())], ids=["tuple", "Pipeline"])
def test_a_recipe_can_be_a_tuple_or_a_pipeline(tmp_path, recipe):
    with run(recipe, Y, tmp_path) as result:
        archive = result.export(tmp_path / "model.n4a")
    expected = make_pipeline(StandardScaler(), Ridge()).fit(X, Y).predict(X)
    np.testing.assert_allclose(np.ravel(numbers(nirs4all.predict(archive, X).predicted)), expected, atol=1e-5)


def test_the_last_model_of_a_stack_can_have_an_attribute_steps(tmp_path):
    recipe = [CV, {"branch": [[Ridge()], [PLSRegression(3)]]}, {"merge": "predictions"}]
    with run([*recipe, IterativeRidge(3)], Y, tmp_path) as own, run([*recipe, Ridge(3)], Y, tmp_path) as plain:
        assert own.best.score() == plain.best.score()


@pytest.mark.parametrize("model", [PLSDA(2), GridSearchCV(NearestMean(), {"shrink": [0.0, 0.2]}, cv=3)], ids=["PLSRegression first", "search around an own classifier"])
def test_a_classifier_is_scored_as_a_classifier_and_returns_its_classes(tmp_path, model):
    with run([CV, model], TEXT, tmp_path) as result:
        assert result.best.score() == pytest.approx(balanced_accuracy_score(TEXT, out_of_fold(model, TEXT)))
        archive = result.export(tmp_path / "model.n4a")
    assert np.ravel(numbers(nirs4all.predict(archive, X).predicted)).tolist() == clone(model).fit(X, TEXT).predict(X).tolist()


def test_the_estimator_inside_an_own_class_does_not_give_the_task(tmp_path):
    """The targets give it, as for any class that declares no task."""
    classes = (Y > np.median(Y)).astype(int)
    with run([CV, Threshold(Ridge())], classes, tmp_path) as result:
        assert result.best.score() == pytest.approx(balanced_accuracy_score(classes, out_of_fold(Threshold(Ridge()), classes)))
    model = AboveMedian(LogisticRegression())
    with run([CV, model], Y, tmp_path) as result:
        assert result.best.score() == pytest.approx(rmse(model, Y), rel=1e-4)


def test_a_transformer_with_a_method_split_runs_in_a_branch(tmp_path):
    with run([CV, {"branch": [[SplitBands()], [StandardScaler()]]}, {"merge": "features"}, Ridge()], Y, tmp_path) as result:
        score = result.best.score()
    joined = np.empty(60)
    for train, held_out in CV.split(X):
        blocks = [clone(step).fit(X[train]) for step in (SplitBands(), StandardScaler())]
        features = [np.column_stack([step.transform(X[rows]) for step in blocks]) for rows in (train, held_out)]
        joined[held_out] = Ridge().fit(features[0], Y[train]).predict(features[1])
    assert score == pytest.approx(np.sqrt(np.mean((joined - Y) ** 2)), rel=1e-4)


@pytest.mark.parametrize(("steps", "name"), [
    ([RFE(Ridge()), Ridge()], "RFE"),
    ([make_pipeline(StandardScaler(), KMeans(3, random_state=0)), {"model": Ridge()}], "Pipeline"),
    ([RFE(Ridge()), {"_or_": [Ridge(), PLSRegression(2)]}], "RFE"),
    ([{"preprocessing": RFE(Ridge())}, Ridge()], None),
    ([make_pipeline(StandardScaler(), PLSRegression(2)), Ridge()], None),
    ([Ridge(), RFE(Ridge())], None),
], ids=["selector", "clusters", "before-a-choice", "declared", "two-models", "last"])
def test_a_step_that_runs_as_a_second_model_gives_one_warning(tmp_path, steps, name):
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        nirs4all.run([CV, *steps], (X, Y), workspace_path=tmp_path, save_charts=False, verbose=0).close()
    messages = [str(item.message) for item in given if "runs as a model of its own" in str(item.message)]
    assert [message.split()[0] for message in messages] == ([name] if name else [])
    assert all(f"{{'preprocessing': {name}(...)}}" in message for message in messages)


def test_an_outlier_detector_of_scikit_learn_names_the_filter_to_use(tmp_path):
    with pytest.raises(Exception, match="IsolationForest` does not mark rows.*x_outlier"):
        nirs4all.run([CV, {"exclude": IsolationForest()}, Ridge()], (X, Y), workspace_path=tmp_path, save_charts=False, verbose=0)

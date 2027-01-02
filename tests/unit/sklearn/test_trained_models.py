"""A model of `nirs4all.run` as an estimator of scikit-learn."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

import nirs4all
from nirs4all.sklearn import NIRSPipeline, NIRSPipelineClassifier

X = np.random.default_rng(13).normal(size=(90, 5)) * 100 + 50


def _train(model, y):
    return nirs4all.run([StandardScaler(), KFold(3), {"model": model}], (X, y), save_artifacts=False, save_charts=False, verbose=0)


@pytest.fixture(scope="module")
def regression():
    return _train(Ridge(), X[:, 0] - 0.5 * X[:, 1] ** 2)


def test_a_regression_model_predicts_and_scores_as_scikit_learn(regression, tmp_path):
    y = X[:, 0] - 0.5 * X[:, 1] ** 2
    expected = make_pipeline(StandardScaler(), Ridge()).fit(X, y).predict(X)
    of_file = NIRSPipeline.from_bundle(regression.export(tmp_path / "model.n4a"))
    for model in (NIRSPipeline.from_result(regression), NIRSPipeline.from_result(regression, regression.best), of_file):
        check_is_fitted(model)
        assert model.model_name == "Ridge"
        np.testing.assert_allclose(np.ravel(model.predict(X)), expected, rtol=1e-9)
        assert model.score(X, y) == pytest.approx(r2_score(y, expected))


def test_the_package_shap_explains_its_predictions(regression):
    shap = pytest.importorskip("shap")
    model = NIRSPipeline.from_result(regression)
    background = shap.kmeans(X, 4)
    values = np.asarray(shap.KernelExplainer(lambda rows: np.ravel(model.predict(rows)), background).shap_values(X[:6], silent=True))
    assert values.shape == (6, 5)
    # The values of a linear model with this background: the slope times the distance to the mean of the centers.
    slopes = Ridge().fit(StandardScaler().fit_transform(X), X[:, 0] - 0.5 * X[:, 1] ** 2).coef_ / X.std(axis=0)
    center = np.average(background.data, axis=0, weights=background.weights)
    np.testing.assert_allclose(values, slopes * (X[:6] - center), rtol=1e-6, atol=1e-6)


def test_a_clone_and_a_copy_predict_as_the_trained_model(regression):
    for model in (NIRSPipeline.from_result(regression), NIRSPipeline.from_result(regression, regression.best)):
        expected = model.predict(X)
        for other in (clone(model), copy.deepcopy(model)):
            np.testing.assert_array_equal(other.predict(X), expected)
    with copy.deepcopy(regression) as other:
        assert other.best.id == regression.best.id
    np.testing.assert_array_equal(regression.predict(X).predicted, expected)  # Only the copy is closed.


def test_a_classification_model_gives_the_probability_of_each_class():
    y = np.where(X[:, 0] + X[:, 1] > 100, "ripe", "green")
    model = NIRSPipelineClassifier.from_result(_train(LogisticRegression(), y))
    expected = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    assert is_classifier(model)
    assert list(model.classes_) == ["green", "ripe"]
    np.testing.assert_allclose(model.predict_proba(X), expected.predict_proba(X), rtol=1e-6)
    np.testing.assert_array_equal(np.ravel(model.predict(X)), expected.predict(X))
    assert model.score(X, y) == accuracy_score(y, expected.predict(X))


def test_a_regression_model_has_no_probabilities(regression):
    with pytest.raises(AttributeError, match="no probabilities"):
        NIRSPipelineClassifier.from_result(regression).predict_proba(X)


@pytest.mark.parametrize("kind", [NIRSPipeline, NIRSPipelineClassifier])
def test_an_estimator_without_model_says_how_to_get_one(kind, tmp_path):
    empty = clone(kind())
    assert empty.get_params() == {"model": None}
    with pytest.raises(NotFittedError):
        check_is_fitted(empty)
    with pytest.raises(ValueError, match="from_result"):
        empty.predict(X)
    with pytest.raises(NotImplementedError, match=r"nirs4all\.run"):
        empty.fit(X, X[:, 0])
    with pytest.raises(FileNotFoundError, match="missing.n4a"):
        kind.from_bundle(tmp_path / "missing.n4a")


def test_the_text_of_an_estimator_names_its_model_and_classes(regression):
    assert repr(NIRSPipeline()) == "NIRSPipeline(not fitted)"
    assert repr(NIRSPipeline.from_result(regression)) == "NIRSPipeline(fitted, model='Ridge')"
    kinds = NIRSPipelineClassifier.from_result(_train(LogisticRegression(), np.where(X[:, 0] > 50, "ripe", "green")))
    assert repr(kinds) == "NIRSPipelineClassifier(fitted, model='LogisticRegression', n_classes=2)"
    labels = kinds.predict(X.tolist())
    assert isinstance(labels, np.ndarray) and labels.shape == (90,)
    np.testing.assert_array_equal(labels, kinds.predict(X))


@pytest.mark.parametrize("kind", [NIRSPipeline, NIRSPipelineClassifier])
def test_a_closed_run_and_an_unknown_parameter_are_refused(kind):
    with _train(Ridge(), X[:, 0]) as closed:
        pass
    with pytest.raises(ValueError, match="are closed"):
        kind.from_result(closed)
    with pytest.raises(ValueError, match="'depth'"):
        kind().set_params(depth=3)

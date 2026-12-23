"""Contract tests for native n4m POP-PLS and the Python classifier surface."""

import numpy as np
import pytest
from n4m.model_selection.aom_search import POPPLSRegressor as NativePOPPLSRegressor
from sklearn.base import clone, is_classifier

from nirs4all.operators.models import POPPLSRegressor as PublicPOPPLSRegressor
from nirs4all.operators.models.sklearn.pop_pls import POPPLSRegressor
from nirs4all.operators.models.sklearn.pop_pls_classifier import POPPLSClassifier


@pytest.fixture
def binary_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 40))
    labels = np.array(["classA", "classB"])
    return X, labels[(X[:, :3].sum(axis=1) > 0).astype(int)]


@pytest.fixture
def multiclass_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(43)
    X = rng.normal(size=(90, 40))
    scores = X[:, :3].sum(axis=1)
    y = np.where(scores < -0.5, "low", np.where(scores > 0.5, "high", "mid"))
    return X, y


class TestNativePOPPLSRegressor:
    def test_public_exports_are_the_n4m_estimator(self) -> None:
        assert POPPLSRegressor is NativePOPPLSRegressor
        assert PublicPOPPLSRegressor is NativePOPPLSRegressor


class TestPOPPLSClassifier:
    """The classifier remains Python-owned until n4m exposes that surface."""

    def test_binary_fit_predict(self, binary_data: tuple[np.ndarray, np.ndarray]) -> None:
        X, y = binary_data
        model = POPPLSClassifier(n_components=5).fit(X, y)
        predictions = model.predict(X)
        assert predictions.shape == y.shape
        assert set(predictions) <= set(y)

    def test_binary_predict_proba(self, binary_data: tuple[np.ndarray, np.ndarray]) -> None:
        X, y = binary_data
        probabilities = POPPLSClassifier(n_components=5).fit(X, y).predict_proba(X)
        assert probabilities.shape == (len(y), 2)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-10)
        assert np.all((probabilities >= 0) & (probabilities <= 1))

    def test_multiclass_fit_predict(self, multiclass_data: tuple[np.ndarray, np.ndarray]) -> None:
        X, y = multiclass_data
        model = POPPLSClassifier(n_components=5).fit(X, y)
        predictions = model.predict(X)
        assert predictions.shape == y.shape
        assert set(predictions) <= set(y)
        np.testing.assert_array_equal(model.classes_, np.unique(y))

    def test_multiclass_predict_proba(self, multiclass_data: tuple[np.ndarray, np.ndarray]) -> None:
        X, y = multiclass_data
        model = POPPLSClassifier(n_components=5).fit(X, y)
        probabilities = model.predict_proba(X)
        assert probabilities.shape == (len(y), len(np.unique(y)))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-10)

    def test_sklearn_contract(self) -> None:
        model = POPPLSClassifier(n_components=5, max_components=8)
        assert is_classifier(model)
        cloned = clone(model)
        assert cloned is not model
        assert cloned.get_params() == model.get_params()

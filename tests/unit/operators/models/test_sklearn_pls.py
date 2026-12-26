"""Tests for sklearn PLS model operators."""


import numpy as np
import pytest
from sklearn.datasets import make_regression


def _jax_available() -> bool:
    """Check if JAX is available."""
    try:
        import jax  # noqa: F401

        return True
    except ImportError:
        return False


from nirs4all.operators.models.sklearn.oklmpls import OKLMPLS, IdentityFeaturizer, PolynomialFeaturizer, RBFFeaturizer


class TestOKLMPLS:
    """Test suite for OKLMPLS (Online Koopman Latent-Mode PLS)."""

    @pytest.fixture
    def regression_data(self):
        """Generate regression data."""
        X, y = make_regression(
            n_samples=100,
            n_features=50,
            n_informative=10,
            random_state=42
        )
        return X, y

    @pytest.fixture
    def time_series_data(self):
        """Generate time-series-like regression data with temporal structure."""
        np.random.seed(42)
        n_samples = 100
        n_features = 50

        # Create time-correlated features
        X = np.zeros((n_samples, n_features))
        X[0] = np.random.randn(n_features)
        for t in range(1, n_samples):
            X[t] = 0.8 * X[t-1] + 0.2 * np.random.randn(n_features)

        # Target depends on first few features
        y = X[:, :5].sum(axis=1) + 0.1 * np.random.randn(n_samples)

        return X, y

    def test_init_default(self):
        """Test OKLMPLS initialization with default parameters."""
        model = OKLMPLS()
        assert model.n_components == 5
        assert model.lambda_dyn == 1.0
        assert model.lambda_reg_y == 1.0
        assert model.max_iter == 50
        assert model.backend == 'numpy'

    def test_init_custom(self):
        """Test OKLMPLS initialization with custom parameters."""
        model = OKLMPLS(
            n_components=10,
            lambda_dyn=2.0,
            lambda_reg_y=0.5,
            max_iter=100,
            backend='numpy',
        )
        assert model.n_components == 10
        assert model.lambda_dyn == 2.0
        assert model.lambda_reg_y == 0.5
        assert model.max_iter == 100

    def test_fit_basic(self, regression_data):
        """Test OKLMPLS basic fit."""
        X, y = regression_data
        model = OKLMPLS(n_components=5, max_iter=10, backend='numpy')

        result = model.fit(X, y)

        assert result is model
        assert hasattr(model, 'W_')
        assert hasattr(model, 'F_')
        assert hasattr(model, 'B_')
        assert hasattr(model, 'n_iter_')
        assert hasattr(model, 'n_features_in_')
        assert model.n_features_in_ == 50

    def test_fit_with_dynamics(self, time_series_data):
        """Test OKLMPLS fit with dynamics constraint."""
        X, y = time_series_data
        model = OKLMPLS(n_components=5, lambda_dyn=1.0, max_iter=20, backend='numpy')

        model.fit(X, y)

        # Check dynamics matrix is learned
        assert model.F_.shape == (5, 5)
        # F should not be identity (learned something)
        assert not np.allclose(model.F_, np.eye(5))

    def test_fit_no_dynamics(self, regression_data):
        """Test OKLMPLS fit without dynamics constraint."""
        X, y = regression_data
        model = OKLMPLS(n_components=5, lambda_dyn=0.0, max_iter=20, backend='numpy')

        model.fit(X, y)

        # F should remain close to identity
        assert model.F_.shape == (5, 5)

    def test_predict(self, regression_data):
        """Test OKLMPLS predict."""
        X, y = regression_data
        model = OKLMPLS(n_components=5, max_iter=10, backend='numpy')
        model.fit(X, y)

        predictions = model.predict(X)

        assert predictions.shape == y.shape
        assert not np.isnan(predictions).any()

    def test_predict_multivariate_y(self, regression_data):
        """Test OKLMPLS with multivariate Y."""
        X, _ = regression_data
        Y = np.random.randn(100, 3)

        model = OKLMPLS(n_components=5, max_iter=10, backend='numpy')
        model.fit(X, Y)

        predictions = model.predict(X)

        assert predictions.shape == Y.shape

    def test_transform(self, regression_data):
        """Test OKLMPLS transform."""
        X, y = regression_data
        model = OKLMPLS(n_components=5, max_iter=10, backend='numpy')
        model.fit(X, y)

        T = model.transform(X)

        assert T.shape == (100, 5)
        assert not np.isnan(T).any()

    def test_predict_dynamic(self, time_series_data):
        """Test OKLMPLS predict_dynamic for future predictions."""
        X, y = time_series_data
        model = OKLMPLS(n_components=5, lambda_dyn=1.0, max_iter=20, backend='numpy')
        model.fit(X, y)

        future_preds = model.predict_dynamic(X, n_steps=5)

        assert future_preds.shape == (5,)
        assert not np.isnan(future_preds).any()

    def test_with_polynomial_featurizer(self, regression_data):
        """Test OKLMPLS with polynomial featurizer."""
        X, y = regression_data
        featurizer = PolynomialFeaturizer(degree=2)
        model = OKLMPLS(n_components=5, featurizer=featurizer, max_iter=10)

        model.fit(X, y)
        predictions = model.predict(X)

        assert predictions.shape == y.shape

    def test_with_rbf_featurizer(self, regression_data):
        """Test OKLMPLS with RBF featurizer."""
        X, y = regression_data
        featurizer = RBFFeaturizer(n_components=50, gamma=0.1, random_state=42)
        model = OKLMPLS(n_components=5, featurizer=featurizer, max_iter=10)

        model.fit(X, y)
        predictions = model.predict(X)

        assert predictions.shape == y.shape

    def test_warm_start_pls(self, regression_data):
        """Test OKLMPLS with warm start from PLS."""
        X, y = regression_data

        model_cold = OKLMPLS(n_components=5, warm_start_pls=False, max_iter=10)
        model_warm = OKLMPLS(n_components=5, warm_start_pls=True, max_iter=10)

        model_cold.fit(X, y)
        model_warm.fit(X, y)

        # Both should produce valid predictions
        pred_cold = model_cold.predict(X)
        pred_warm = model_warm.predict(X)

        assert pred_cold.shape == y.shape
        assert pred_warm.shape == y.shape

    def test_standardize_false(self, regression_data):
        """Test OKLMPLS without standardization."""
        X, y = regression_data
        model = OKLMPLS(n_components=5, standardize=False, max_iter=10)

        model.fit(X, y)
        predictions = model.predict(X)

        assert predictions.shape == y.shape

    def test_get_params(self):
        """Test OKLMPLS get_params."""
        model = OKLMPLS(n_components=10, lambda_dyn=2.0, backend='numpy')

        params = model.get_params()

        assert params['n_components'] == 10
        assert params['lambda_dyn'] == 2.0
        assert params['backend'] == 'numpy'

    def test_set_params(self):
        """Test OKLMPLS set_params."""
        model = OKLMPLS(n_components=5)

        result = model.set_params(n_components=10, lambda_dyn=2.0)

        assert result is model
        assert model.n_components == 10
        assert model.lambda_dyn == 2.0

    def test_sklearn_clone_compatibility(self, regression_data):
        """Test that OKLMPLS works with sklearn clone."""
        from sklearn.base import clone

        model = OKLMPLS(n_components=7, lambda_dyn=1.5)
        cloned = clone(model)

        assert cloned.n_components == 7
        assert cloned.lambda_dyn == 1.5
        assert cloned is not model

    def test_sklearn_cross_val_score(self, regression_data):
        """Test that OKLMPLS works with sklearn cross_val_score."""
        from sklearn.model_selection import cross_val_score

        X, y = regression_data
        model = OKLMPLS(n_components=5, max_iter=10, backend='numpy')

        scores = cross_val_score(model, X, y, cv=3, scoring='r2')

        assert len(scores) == 3

    def test_invalid_backend_raises(self, regression_data):
        """Test that invalid backend raises ValueError."""
        X, y = regression_data
        model = OKLMPLS(n_components=5, backend='invalid')

        with pytest.raises(ValueError, match="backend must be"):
            model.fit(X, y)

    def test_repr(self):
        """Test OKLMPLS __repr__ method."""
        model = OKLMPLS(n_components=5, lambda_dyn=1.0, lambda_reg_y=1.0)

        repr_str = repr(model)

        assert 'OKLMPLS' in repr_str
        assert 'n_components=5' in repr_str
        assert 'lambda_dyn=1.0' in repr_str

class TestIdentityFeaturizer:
    """Test suite for IdentityFeaturizer."""

    def test_fit_transform(self):
        """Test IdentityFeaturizer fit and transform."""
        X = np.random.randn(50, 20)
        featurizer = IdentityFeaturizer()

        result = featurizer.fit_transform(X)

        np.testing.assert_array_equal(result, X)

    def test_transform_only(self):
        """Test IdentityFeaturizer transform without fit."""
        X = np.random.randn(50, 20)
        featurizer = IdentityFeaturizer()
        featurizer.fit(X)

        result = featurizer.transform(X)

        np.testing.assert_array_equal(result, X)

class TestPolynomialFeaturizer:
    """Test suite for PolynomialFeaturizer."""

    def test_degree_2_include_original(self):
        """Test PolynomialFeaturizer with degree=2."""
        X = np.random.randn(50, 10)
        featurizer = PolynomialFeaturizer(degree=2, include_original=True)

        result = featurizer.fit_transform(X)

        # Original + squared = 2 * n_features
        assert result.shape == (50, 20)

    def test_degree_3(self):
        """Test PolynomialFeaturizer with degree=3."""
        X = np.random.randn(50, 10)
        featurizer = PolynomialFeaturizer(degree=3, include_original=True)

        result = featurizer.fit_transform(X)

        # Original + squared + cubed = 3 * n_features
        assert result.shape == (50, 30)

    def test_without_original(self):
        """Test PolynomialFeaturizer without original features."""
        X = np.random.randn(50, 10)
        featurizer = PolynomialFeaturizer(degree=2, include_original=False)

        result = featurizer.fit_transform(X)

        # Only squared = n_features
        assert result.shape == (50, 10)
        np.testing.assert_array_equal(result, X ** 2)

class TestRBFFeaturizer:
    """Test suite for RBFFeaturizer."""

    def test_fit_transform(self):
        """Test RBFFeaturizer fit and transform."""
        X = np.random.randn(50, 20)
        featurizer = RBFFeaturizer(n_components=100, gamma=0.1, random_state=42)

        result = featurizer.fit_transform(X)

        assert result.shape == (50, 100)
        assert not np.isnan(result).any()

    def test_random_state_reproducibility(self):
        """Test RBFFeaturizer reproducibility with random_state."""
        X = np.random.randn(50, 20)

        featurizer1 = RBFFeaturizer(n_components=50, random_state=42)
        featurizer2 = RBFFeaturizer(n_components=50, random_state=42)

        result1 = featurizer1.fit_transform(X)
        result2 = featurizer2.fit_transform(X)

        np.testing.assert_array_equal(result1, result2)

@pytest.mark.xdist_group("gpu")
class TestOKLMPLSBackendParity:
    """Test OKLMPLS produces similar results with NumPy and JAX backends."""

    @pytest.fixture
    def regression_data(self):
        """Generate regression data."""
        X, y = make_regression(
            n_samples=100,
            n_features=50,
            n_informative=10,
            random_state=42
        )
        return X, y

    @pytest.mark.skipif(not _jax_available(), reason="JAX not installed")
    def test_oklmpls_backend_parity(self, regression_data):
        """Test OKLMPLS produces similar results with both backends."""
        X, y = regression_data

        model_numpy = OKLMPLS(n_components=5, max_iter=20, backend='numpy')
        model_jax = OKLMPLS(n_components=5, max_iter=20, backend='jax')

        model_numpy.fit(X, y)
        model_jax.fit(X, y)

        pred_numpy = model_numpy.predict(X)
        pred_jax = model_jax.predict(X)

        # Predictions should be similar (not identical due to different optimization paths)
        corr = np.corrcoef(pred_numpy, pred_jax)[0, 1]
        assert corr > 0.9, f"OKLMPLS: Low correlation between backends: {corr}"


class TestScientificAuditFollowup:
    """Seed, final projection and estimator contracts from OM1-19/21/22/25."""

    @pytest.mark.parametrize("backend", ["numpy", "jax"])
    def test_oklmpls_seed_and_final_coefficients(self, backend):
        if backend == "jax":
            pytest.importorskip("jax")
        from nirs4all.operators.models.sklearn.oklmpls import OKLMPLS
        rng = np.random.default_rng(63)
        X = rng.normal(size=(30, 8))
        y = 2 * X[:, 0] - X[:, 4]
        params = {"n_components": 3, "warm_start_pls": False, "max_iter": 1, "backend": backend,
                  "standardize": False, "lambda_dyn": 1.0}
        first = OKLMPLS(**params, random_state=1).fit(X, y)
        repeat = OKLMPLS(**params, random_state=1).fit(X, y)
        other = OKLMPLS(**params, random_state=2).fit(X, y)
        np.testing.assert_allclose(first.predict(X), repeat.predict(X), atol=1e-8)
        assert np.max(np.abs(first.predict(X) - other.predict(X))) > 1e-3
        scores = first.transform(X)
        expected_b = np.linalg.solve(scores.T @ scores + 1e-8 * np.eye(3), scores.T @ y[:, None])
        expected_f = np.linalg.solve(scores[:-1].T @ scores[:-1] + 1e-8 * np.eye(3), scores[:-1].T @ scores[1:]).T
        np.testing.assert_allclose(first.B_, expected_b, atol=1e-8)
        np.testing.assert_allclose(first.F_, expected_f, atol=1e-8)

    def test_oklmpls_nested_featurizer_parameters(self):
        from sklearn.base import clone

        from nirs4all.operators.models.sklearn.oklmpls import OKLMPLS, PolynomialFeaturizer
        model = OKLMPLS(featurizer=PolynomialFeaturizer(degree=2))
        assert model.get_params(deep=True)["featurizer__degree"] == 2
        assert "featurizer__degree" not in model.get_params(deep=False)
        assert model.set_params(featurizer__degree=3) is model
        assert model.featurizer.degree == 3
        replica = clone(model)
        assert replica.featurizer is not model.featurizer
        assert replica.get_params()["featurizer__degree"] == 3
        with pytest.raises(ValueError, match="degre"):
            model.set_params(featurizer__degre=4)

    @pytest.mark.parametrize("name", ["OKLMPLS"])
    def test_other_estimators_validate_parameters_and_unfitted_prediction(self, name):
        from sklearn.exceptions import NotFittedError

        from nirs4all.operators.models import sklearn as models
        estimator = getattr(models, name)()
        with pytest.raises(ValueError, match="n_componets"):
            estimator.set_params(n_componets=2)
        assert estimator.set_params(n_components=2) is estimator
        with pytest.raises(NotFittedError):
            estimator.predict(np.zeros((3, 8)))

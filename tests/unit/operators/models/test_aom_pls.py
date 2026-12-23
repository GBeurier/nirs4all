"""Contract tests for native n4m AOM-PLS and shared operator helpers."""

import numpy as np
import pytest
from n4m.model_selection.aom_search import AOMPLSRegressor
from n4m.model_selection.aom_search import AOMPLSRegressor as NativeAOMPLSRegressor
from n4m.model_selection.aom_search import AOMPLSRegressor as PublicAOMPLSRegressor

from nirs4all.operators.models.sklearn.aom_pls import ComposedOperator, DetrendProjectionOperator, IdentityOperator, LinearSpectralOperator, SavitzkyGolayOperator, default_operator_bank


class TestOperatorAdjoint:
    """Keep the linear-operator contracts used by AOM classifiers and Ridge."""

    def _check_adjoint(self, op: LinearSpectralOperator, p: int = 80) -> None:
        op.fit(np.zeros((1, p)))
        rng = np.random.default_rng(4)
        for _ in range(3):
            x = rng.normal(size=(1, p))
            y = rng.normal(size=p)
            np.testing.assert_allclose(
                np.dot(op.transform(x).ravel(), y),
                np.dot(x.ravel(), op.adjoint_vec(y)),
                rtol=0.0,
                atol=1e-8,
            )

    @pytest.mark.parametrize(
        "operator",
        [
            IdentityOperator(),
            SavitzkyGolayOperator(window_length=11, polyorder=2, deriv=0),
            SavitzkyGolayOperator(window_length=11, polyorder=2, deriv=1),
            DetrendProjectionOperator(degree=1),
            DetrendProjectionOperator(degree=2),
            ComposedOperator(
                [
                    DetrendProjectionOperator(degree=1),
                    SavitzkyGolayOperator(window_length=11, polyorder=2, deriv=1),
                ]
            ),
        ],
    )
    def test_adjoint_identity(self, operator: LinearSpectralOperator) -> None:
        self._check_adjoint(operator)

    def test_default_bank_adjoint_identity(self) -> None:
        for operator in default_operator_bank(p=80):
            self._check_adjoint(operator)


class TestOperatorProperties:
    def test_identity_is_identity(self) -> None:
        operator = IdentityOperator().fit(np.zeros((1, 40)))
        X = np.arange(120, dtype=float).reshape(3, 40)
        np.testing.assert_array_equal(operator.transform(X), X)

    def test_detrend_removes_linear_trend(self) -> None:
        operator = DetrendProjectionOperator(degree=1).fit(np.zeros((1, 80)))
        result = operator.transform(np.linspace(0, 10, 80).reshape(1, -1))
        assert np.max(np.abs(result)) < 1e-10

    def test_smoothing_reduces_noise(self) -> None:
        operator = SavitzkyGolayOperator(window_length=11, polyorder=2).fit(np.zeros((1, 80)))
        rng = np.random.default_rng(9)
        signal = np.sin(np.linspace(0, 4 * np.pi, 80))
        noisy = signal + 0.3 * rng.normal(size=80)
        smoothed = operator.transform(noisy.reshape(1, -1)).ravel()
        assert np.std(smoothed - signal) < np.std(noisy - signal)

    def test_default_bank_contains_identity(self) -> None:
        bank = default_operator_bank(p=80)
        assert any(isinstance(operator, IdentityOperator) for operator in bank)
        assert 8 <= len(bank) <= 120


class TestNativeAOMPLSRegressor:
    def test_public_exports_are_the_n4m_estimator(self) -> None:
        assert AOMPLSRegressor is NativeAOMPLSRegressor
        assert PublicAOMPLSRegressor is NativeAOMPLSRegressor

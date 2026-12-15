"""Native selector order, scope and N4ME serialization."""

import numpy as np
import pytest
from n4m import roles
from sklearn.base import clone


@pytest.mark.parametrize("role", [
    roles.CARS(n_components=2, n_runs=10, seed=42, fit_samples_ratio=0.8, n_variables_ratio_end=0.1),
    roles.UVE(n_components=2, resampling="monte_carlo", n_runs=20, noise_seed=42, ratio=0.8, threshold_percentile=99, min_features=2),
])
def test_selector_replay(role):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(64, 32))
    y = X[:, 3] * 4 + X[:, 15] + rng.normal(size=64) * 0.1
    fitted = clone(role).fit(X[:52], y[:52])
    indices = fitted.get_support(indices=True)
    assert 0 < len(indices) <= X.shape[1]
    np.testing.assert_array_equal(indices, np.sort(fitted.selected_indices_))
    restored = roles.NativeEstimator.from_n4me(fitted.to_n4me())
    for op in (fitted, restored, clone(role).fit(X[:52], y[:52])):
        np.testing.assert_array_equal(op.transform(X[52:]), X[52:, indices])
        np.testing.assert_array_equal(op.get_support(indices=True), indices)

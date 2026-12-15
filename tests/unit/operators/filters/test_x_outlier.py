"""Check native sample masks and their training diagnostics."""

import numpy as np
import pytest
from n4m import N4MError, roles
from sklearn.base import clone

from nirs4all.operators.filters.native import NativeRoleFilter


@pytest.mark.parametrize("method", ['mahalanobis', 'robust_mahalanobis', 'pca_residual', 'pca_leverage', 'isolation_forest', 'lof'])
def test_training_scores_and_export_refusal(method):
    X = np.random.default_rng(42).normal(size=(80, 5))
    X[-1] *= 100
    role = roles.XOutlierFilter(method=method, n_components=3, seed=7, diagnostics=True)
    host = NativeRoleFilter(role, reason="outlier", tag_name="excluded").fit(X)
    assert host.exclusion_reason == "outlier"
    assert host.tag_name == "excluded"
    scores = role.fit_result_["scores"].ravel()
    mask = host.get_mask(X)
    assert scores.shape == mask.shape == (80,)
    assert np.isfinite(scores).all()
    assert mask.any() and (~mask).any()
    np.testing.assert_array_equal(clone(role).fit(X).get_mask(X), mask)
    with pytest.raises(N4MError, match="not serializable"):
        role.to_n4me(allow_training_rows=True)

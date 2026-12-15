"""Check native sample masks and their training diagnostics."""

import numpy as np
import pytest
from n4m import roles
from sklearn.base import clone

from nirs4all.operators.filters.native import NativeRoleFilter


@pytest.mark.parametrize("method", ['pca', 'hat'])
def test_training_scores_and_replay(method):
    X = np.random.default_rng(42).normal(size=(80, 5))
    X[-1] *= 100
    role = roles.HighLeverageFilter(method=method, n_components=3)
    host = NativeRoleFilter(role, reason="outlier", tag_name="excluded").fit(X)
    assert host.exclusion_reason == "outlier"
    assert host.tag_name == "excluded"
    scores = role.fit_result_["leverages"].ravel()
    mask = host.get_mask(X)
    assert scores.shape == mask.shape == (80,)
    assert np.isfinite(scores).all()
    assert not mask[-1]
    np.testing.assert_array_equal(clone(role).fit(X).get_mask(X), mask)
    np.testing.assert_array_equal(roles.NativeEstimator.from_n4me(role.to_n4me(allow_training_rows=True)).get_mask(X), mask)

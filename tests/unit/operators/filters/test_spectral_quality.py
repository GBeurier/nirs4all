"""Keep nonfinite raw evidence until the Methods quality filter judges it."""

import numpy as np
from n4m import roles

from nirs4all.pipeline.dagml.methods_operands import filter_mask


def test_nonfinite_spectral_evidence_is_preserved_in_pool_order():
    x = np.array([[0, 1, 2], [1, 1, 1], [1, np.nan, 2], [1, 2, np.inf], [-1, 3, 7]])
    role = roles.SpectralQualityFilter(diagnostics=True, min_variance=0.1, min_value=0,
                                       max_value=5, max_nan_ratio=0, max_zero_ratio=0.5)
    keep = filter_mask(role, x, None, [91, 4, 20, 1, 10])
    np.testing.assert_array_equal(keep, [True, False, False, False, False])
    checks = role.fit(x).fit_result_
    np.testing.assert_array_equal(checks["checks"].all(axis=1), keep)
    np.testing.assert_array_equal(checks["checks"][:, list(checks["conditions"]).index("inf")], [1, 1, 1, 0, 1])

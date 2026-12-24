"""Target bounds use observed training rows only."""

import numpy as np
import pytest
from n4m import roles

from nirs4all.pipeline.dagml.methods_operands import filter_mask


@pytest.mark.parametrize("method", ["iqr", "mad", "zscore", "percentile"])
def test_missing_targets_are_excluded_in_input_order(method):
    x = np.arange(10.0)[:, None]
    y = np.array([3, 5, 7, 9, 10, 14, 16, 20, 91, np.nan])
    ids = [9, 30, 2, 41, 5, 7, 8, 3, 18, 19]
    # Of nine values, none is 3 standard deviations away (at most 8/3): the default would keep 91.
    role = roles.YOutlierFilter(method=method, diagnostics=True, threshold=1.5 if method == "zscore" else 0)
    mask = filter_mask(role, x, y, ids)
    assert not mask[-1] and not mask[-2]
    result = role.fit(x, y).fit_result_
    assert result["center"] == pytest.approx(np.nanmean(y) if method == "zscore" else 10)
    np.testing.assert_array_equal(mask, (y >= result["lower_bound"]) & (y <= result["upper_bound"]))
    np.testing.assert_array_equal(mask[:-1], filter_mask(role, x[:-1], y[:-1], ids[:-1]))

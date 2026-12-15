import numpy as np
import pytest
from n4m import roles
from sklearn.base import clone


@pytest.mark.parametrize("value", [3.5, None])
def test_training_centers_for_valid_ordinal_ids(value):
    values = np.full((41, 1), value) if value else np.linspace(0, 10, 41).reshape(-1, 1)
    operator = clone(roles.IntegerKBinsDiscretizer(n_bins=5, return_centers=True)).fit(values)
    result = operator.fit_result_
    centers = result["bin_centers"].ravel()
    np.testing.assert_allclose(centers, [3.5] if value else [1, 3, 5, 7, 9])
    np.testing.assert_array_equal(result["bin_offsets"], [0, len(centers)])
    labels = operator.transform(values).astype(int)
    np.testing.assert_array_equal(centers[labels], centers[np.searchsorted([2, 4, 6, 8], values, side="right")] if not value else values)


def test_fixed_edges_have_no_fabricated_outer_centers():
    operator = roles.RangeDiscretizer(edges=[2, 4]).fit([[0], [6]])
    np.testing.assert_array_equal(operator.transform([[1], [2], [4], [6]]).ravel(), [0, 1, 2, 2])
    assert not hasattr(operator, "inverse_transform")


def test_integer_bins_honors_set_params_before_fitting():
    operator = roles.IntegerKBinsDiscretizer(return_centers=True).set_params(n_bins=2)
    transformed = operator.fit_transform(np.arange(20).reshape(-1, 1))
    assert len(np.unique(transformed)) == 2

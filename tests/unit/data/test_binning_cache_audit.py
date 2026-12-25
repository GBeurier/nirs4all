"""Regression tests for the boundaries of the bins."""

import numpy as np
import pytest

from nirs4all.data.binning import BinningCalculator


@pytest.mark.parametrize("strategy", ["quantile", "equal_width"])
@pytest.mark.parametrize("bins", [2, 5, 10])
def test_binning_uses_exactly_requested_number_of_intervals(strategy, bins):
    values = np.linspace(0, 1, 100)
    labels, edges = BinningCalculator.bin_continuous_targets(values, bins, strategy)
    assert edges.shape == (bins + 1,)
    assert np.unique(labels).tolist() == list(range(bins))
    assert labels[0] == 0
    assert labels[-1] == bins - 1
    assert np.bincount(labels).min() >= 9  # Minimum is part of the first interval, never a singleton.


@pytest.mark.parametrize("strategy", ["quantile", "equal_width"])
def test_binning_boundaries_and_constant_values(strategy):
    labels, _ = BinningCalculator.bin_continuous_targets(np.array([0., .2, .4, .6, .8, 1.]), 5, strategy)
    assert labels.min() == 0
    assert labels.max() == 4
    assert labels[0] == labels[1]
    labels, _ = BinningCalculator.bin_continuous_targets(np.ones(20), 5, strategy)
    assert np.unique(labels).tolist() == [0]

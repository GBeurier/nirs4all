"""Numbers close to the largest float, and an empty prediction: the intervals and metrics are those of NumPy."""

from __future__ import annotations

import numpy as np
import pytest

import nirs4all

COVERAGE = 0.5
HALF_WIDTH = 1e308  # the three calibration errors, so also their order statistic of rank 2


def _calibrate(points: list[float], half_width: float = HALF_WIDTH):
    calibration = nirs4all.calibrate_predictions([half_width] * 3, [0.0] * 3, ["c0", "c1", "c2"], coverages=COVERAGE, training_ids=())
    return nirs4all.predict_calibrated(calibration, points, [f"p{row}" for row in range(len(points))])


@pytest.mark.parametrize("points", [[1e308, 0.0], [-1e308, 0.0], [0.0, 1.0]], ids=["upper", "lower", "width"])
def test_an_endpoint_or_a_width_beyond_the_float_range_is_infinite(points: list[float]) -> None:
    calibrated = _calibrate(points)
    with np.errstate(over="ignore"):
        lower, upper = np.array(points) - HALF_WIDTH, np.array(points) + HALF_WIDTH
        width = upper - lower
    interval = calibrated.interval(COVERAGE)
    np.testing.assert_array_equal(interval.lower, lower)
    np.testing.assert_array_equal(interval.upper, upper)
    assert (np.mean(width), np.median(width)) == (np.inf, np.inf)  # JSON has no infinite number: Core writes None.
    [result] = nirs4all.conformal_metrics(calibrated, points)
    assert result["unit_coverage"] == 1.0
    assert [result["row_metrics"][name] for name in ("mean_width", "median_width", "mean_interval_score")] == [None] * 3


def test_a_penalty_beyond_the_float_range_leaves_the_width_finite() -> None:
    [result] = nirs4all.conformal_metrics(_calibrate([0.0, 0.0], half_width=1.0), [1e308, 1.0])
    metrics = result["row_metrics"]
    assert (metrics["mean_width"], metrics["mean_interval_score"]) == (2.0, None)
    assert (metrics["n_covered"], metrics["n_missed_above"]) == (1, 1)


def test_an_empty_prediction_has_empty_intervals() -> None:
    interval = _calibrate([]).interval(COVERAGE)
    assert np.shape(interval.lower) == np.shape(interval.upper) == (0,)

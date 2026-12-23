"""Numbers close to the largest float, and an empty prediction: the intervals and metrics are those of NumPy."""

from __future__ import annotations

import numpy as np
import pytest

import nirs4all

COVERAGE = 0.5
HALF_WIDTH = 1e308  # the three calibration errors, so also their order statistic of rank 2


def _calibrate(points: list[float], half_width: float = HALF_WIDTH):
    return nirs4all.calibrate(
        y_true=[half_width] * 3, y_pred_calibration=[0.0] * 3, y_pred=points, coverage=COVERAGE,
        calibration_sample_ids=["c0", "c1", "c2"], prediction_sample_ids=[f"p{row}" for row in range(len(points))],
    )


@pytest.mark.parametrize("points", [[1e308, 0.0], [-1e308, 0.0], [0.0, 1.0]], ids=["upper", "lower", "width"])
def test_an_endpoint_or_a_width_beyond_the_float_range_is_infinite(points: list[float]) -> None:
    calibrated = _calibrate(points)
    reloaded = type(calibrated).from_dict(calibrated.to_dict())
    with np.errstate(over="ignore"):
        lower, upper = np.array(points) - HALF_WIDTH, np.array(points) + HALF_WIDTH
        width = upper - lower
    for result in (calibrated, reloaded):
        interval = result.prediction.interval(COVERAGE)
        np.testing.assert_array_equal(interval.lower, lower)
        np.testing.assert_array_equal(interval.upper, upper)
        metrics = nirs4all.conformal_metrics(result, y_true=points)[COVERAGE]
        assert metrics.observed_coverage == 1.0
        assert (metrics.mean_width, metrics.median_width) == (np.mean(width), np.median(width)) == (np.inf, np.inf)
        assert metrics.mean_interval_score == np.inf


def test_a_penalty_beyond_the_float_range_leaves_the_width_finite() -> None:
    metrics = nirs4all.conformal_metrics(_calibrate([0.0, 0.0], half_width=1.0), y_true=[1e308, 1.0])[COVERAGE]
    assert (metrics.mean_width, metrics.mean_interval_score) == (2.0, np.inf)
    assert (metrics.n_covered, metrics.n_missed_above) == (1, 1)


def test_an_empty_prediction_has_empty_intervals() -> None:
    interval = _calibrate([]).prediction.interval(COVERAGE)
    assert np.shape(interval.lower) == np.shape(interval.upper) == (0,)

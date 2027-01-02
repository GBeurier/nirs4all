"""Interval widths from a calibration dataset use the measured targets.

The reference is the split conformal quantile, computed here from the residuals
of the same scikit-learn model.
"""

from math import ceil

import numpy as np
import pytest
from sklearn.linear_model import Ridge

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import interval

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(3)
X = RNG.normal(size=(60, 6)).astype(np.float32)
PROTEIN = np.round(30 + 5 * X[:, 0] + 2 * X[:, 1] + RNG.normal(0, 0.5, 60), 2)
WHOLE = np.round(PROTEIN).astype(int)
FIT, HELD, NEW = slice(0, 24), slice(24, 48), slice(48, 60)


def _half_width(targets: np.ndarray, model: Ridge) -> np.ndarray:
    dataset = SpectroDataset("calibration")
    dataset.add_samples(X[HELD], {"partition": "test"})
    dataset.add_targets(targets[HELD])
    calibration = nirs4all.calibrate(model, dataset, coverages=0.8, training_ids=())
    new = nirs4all.predictions(model.predict(X[NEW]), [f"new_{row}" for row in range(12)])
    limits = interval(nirs4all.predict_calibrated(calibration, new), 0.8)
    return (limits.upper - limits.lower) / 2


@pytest.mark.parametrize(("given", "measured"), [(PROTEIN, PROTEIN), (WHOLE, WHOLE), (PROTEIN.astype(str), PROTEIN), (WHOLE.astype(str), WHOLE)],
                         ids=["decimals", "whole numbers", "decimals as text", "whole numbers as text"])
def test_half_width_is_the_conformal_quantile_of_the_residuals(given: np.ndarray, measured: np.ndarray) -> None:
    model = Ridge().fit(X[FIT], measured[FIT])
    residuals = np.sort(np.abs(measured[HELD] - model.predict(X[HELD])))
    np.testing.assert_allclose(_half_width(given, model), residuals[ceil(25 * 0.8) - 1], rtol=1e-5)


def test_a_cell_without_a_number_is_named_and_refused() -> None:
    targets = PROTEIN.astype(str).astype(object)
    targets[30] = "<LOD"
    with pytest.raises(RuntimeError, match="truth of row 6 is not a number"):
        _half_width(targets, Ridge().fit(X[FIT], PROTEIN[FIT]))

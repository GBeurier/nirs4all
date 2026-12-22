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
    dataset.add_metadata(np.array([f"held_{row}" for row in range(24)], dtype=object)[:, None], headers=["Sample_ID"])
    result = nirs4all.calibrate(
        {"dataset": dataset, "selector": {"partition": "test"}, "sample_id_column": "Sample_ID", "predictor": model},
        y_pred=model.predict(X[NEW]), prediction_sample_ids=[f"new_{row}" for row in range(12)], coverage=0.8,
    )
    interval = result.to_predict_result().interval(0.8)
    return np.ravel(np.asarray(interval.upper) - np.asarray(interval.lower)) / 2


@pytest.mark.parametrize(("given", "measured"), [(PROTEIN, PROTEIN), (WHOLE, WHOLE), (PROTEIN.astype(str), PROTEIN), (WHOLE.astype(str), WHOLE)],
                         ids=["decimals", "whole numbers", "decimals as text", "whole numbers as text"])
def test_half_width_is_the_conformal_quantile_of_the_residuals(given: np.ndarray, measured: np.ndarray) -> None:
    model = Ridge().fit(X[FIT], measured[FIT])
    residuals = np.sort(np.abs(measured[HELD] - model.predict(X[HELD])))
    np.testing.assert_allclose(_half_width(given, model), residuals[ceil(25 * 0.8) - 1], rtol=1e-5)


def test_a_cell_without_a_number_is_named_and_refused() -> None:
    targets = PROTEIN.astype(str).astype(object)
    targets[30] = "<LOD"
    with pytest.warns(UserWarning, match="row 6: '<LOD'"), pytest.raises(ValueError, match="finite"):
        _half_width(targets, Ridge().fit(X[FIT], PROTEIN[FIT]))

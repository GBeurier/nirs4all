"""
U06 - Prediction Intervals and Robustness
==========================================

Say how far a prediction can be from the truth, and how the errors grow when the spectra change.

This tutorial covers:

* Keeping samples aside to calibrate the intervals
* Reading the lower and the upper bound of each prediction
* Checking the coverage on samples that nothing used
* Measuring the errors with noise, an offset and a shift

Prerequisites
-------------
Complete :ref:`U01_save_load_predict` first.

Next Steps
----------
See the guide :doc:`/user_guide/models/calibration_and_robustness`.

Duration: ~1 minute
Difficulty: ★★★☆☆
"""

import numpy as np
from n4m import roles
from sklearn.model_selection import KFold

import nirs4all

# =============================================================================
# Section 1: Three groups of samples
# =============================================================================
# One band grows with the protein content, another one with the water.
rng = np.random.default_rng(0)
band = np.linspace(1100, 2500, 150)
protein, water = rng.uniform(9, 16, 300), rng.normal(size=300)
X = (
    1
    + 0.02 * protein[:, None] * np.exp(-(((band - 2180) / 60) ** 2))
    + 0.05 * water[:, None] * np.exp(-(((band - 1940) / 50) ** 2))
    + rng.normal(0, 0.01, (300, 150))
)
y = protein + rng.normal(0, 0.3, 300)  # the laboratory has its own error
names = [f"sample {number}" for number in range(300)]

train, calibration, new = slice(0, 150), slice(150, 220), slice(220, 300)

# =============================================================================
# Section 2: A model, then its intervals
# =============================================================================
result = nirs4all.run(
    [KFold(n_splits=5, shuffle=True, random_state=1), roles.PLSRegression(n_components=3)],
    {"X": X[train], "y": y[train], "metadata": {"sample_id": names[train]}},
    random_state=1,
    verbose=0,
)
print(f"Cross-validation RMSE: {result.best.score('cv.rmse'):.2f}")

calibrated = nirs4all.calibrate(result, (X[calibration], y[calibration], names[calibration]), coverages=[0.8, 0.95])
prediction = result.predict(X[new], sample_ids=names[new])
intervals = nirs4all.predict_calibrated(calibrated, prediction)

print("\nThe first new samples, with an interval that holds the truth 95 times in 100:")
table = intervals.intervals
bounds = table[table["coverage"] == 0.95].reset_index(drop=True)
for at in range(4):
    print(f"  {names[new][at]}: {prediction.predicted[at]:.2f}, between {bounds.lower[at]:.2f} and {bounds.upper[at]:.2f}. Measured: {y[new][at]:.2f}")

print("\nThe check on the 80 new samples:")
for line in nirs4all.conformal_metrics(intervals, y[new]):
    print(f"  asked {line['coverage']:.0%}, found {line['unit_coverage']:.0%}")

# =============================================================================
# Section 3: The errors when the spectra change
# =============================================================================
report = nirs4all.robustness(
    result,
    {"X": X[new], "y": y[new], "sample_ids": names[new]},
    calibration={"data": (X[calibration], y[calibration], names[calibration]), "coverages": [0.95]},
    scenarios=[
        {"kind": "spectral_noise", "severity": 0.1, "random_state": 1},
        {"kind": "spectral_offset", "severity": 0.02},
        {"kind": "spectral_shift", "severity": 1},
    ],
)
print("\nThe same samples with changed spectra:")
rows = nirs4all.robustness_rows(report)
print(rows[[name for name in ("scenario", "rmse", "bias", "observed_coverage", "coverage") if name in rows]].to_string(index=False))
print("\nA change that makes the errors grow also breaks the promise of the intervals: calibrate again on the new instrument.")

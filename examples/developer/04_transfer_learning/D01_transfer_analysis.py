"""
D01 - Transfer Analysis: Preprocessing for a Second Instrument
==============================================================

``auto_transfer_preproc`` compares preprocessing steps by how close they bring the
spectra of a second instrument to those of the first one, and runs the best one.

This tutorial covers:

* The error of a calibration on another instrument
* The choice of the steps, and the measures behind it
* Several chains compared by the cross-validation

Prerequisites
-------------
- 01_quickstart/U02_basic_regression for pipeline basics

Next Steps
----------
See D02_retrain_modes for model retraining strategies.

Duration: ~1 minute
Difficulty: ★★★★☆
"""

import argparse

import numpy as np
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all

parser = argparse.ArgumentParser(description="D01 Transfer Analysis Example")
parser.add_argument("--plots", action="store_true", help="Generate plots")
parser.add_argument("--show", action="store_true", help="Display plots interactively")
args = parser.parse_args()

# =============================================================================
# Section 1: Two instruments
# =============================================================================
print("\n" + "=" * 60)
print("D01 - Preprocessing for a second instrument")
print("=" * 60)

rng = np.random.default_rng(42)
TRAIN = 80
band = np.linspace(0, np.pi, 60)
y = rng.uniform(5, 25, size=120)
X = 1 + np.outer(y, np.sin(band) ** 2) / 25 + 0.3 * np.outer(rng.normal(size=120), np.cos(band)) + rng.normal(scale=0.005, size=(120, 60))
# The second instrument measures the test rows with another gain and offset.
X[TRAIN:] = 1.3 * X[TRAIN:] + 0.4
print(f"\n{TRAIN} training rows of instrument A, {len(X) - TRAIN} test rows of instrument B")


def run(*steps):
    pipeline = [*steps, KFold(n_splits=3, shuffle=True, random_state=1), {"model": PLSRegression(n_components=4)}]
    return nirs4all.run(pipeline, (X, y, {"train": TRAIN}), save_charts=args.plots or args.show, plots_visible=args.show, verbose=0)


# =============================================================================
# Section 2: Choose the steps
# =============================================================================
print("\n" + "-" * 60)
print("The error on instrument B")
print("-" * 60)

candidates = [roles.SNV(), roles.MSC(), StandardScaler(), roles.FirstDerivative()]
raw = run()
chosen = run({"auto_transfer_preproc": {"preprocessing_spec": candidates, "n_components": 4}})
print(f"\n  Without preprocessing: RMSE {raw.best.score('test.rmse'):.3f}")
print(f"  With the chosen steps: RMSE {chosen.best.score('test.rmse'):.3f}")

# =============================================================================
# Section 3: Let the folds compare the best chains
# =============================================================================
print("\n" + "-" * 60)
print("Several chains")
print("-" * 60)
print("""
The choice above reads spectra only. With `top_k`, the cross-validation compares the best
chains with the targets of the training rows. `depth: 2` also tries two steps in a row.
""")

several = run({"auto_transfer_preproc": {"preprocessing_spec": candidates, "n_components": 4, "depth": 2, "top_k": 3}})
print(f"  Best of three chains: RMSE {several.best.score('test.rmse'):.3f}")

print("""
Keep in mind:
  - close spectra do not prove good predictions: measure the error on reference values
    of the second instrument;
  - the test spectra take part in the choice. Keep other rows of the second instrument
    for an independent measurement.

Next: D02_retrain_modes.py
""")

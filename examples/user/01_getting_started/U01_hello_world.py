"""
U01 - Hello World: Your First nirs4all Pipeline
================================================

Train a calibration model on spectra, read its errors, save it and predict new spectra.

This tutorial covers:

* A recipe: the list of the steps, from the spectra to the model
* ``nirs4all.run()``, which trains and compares
* The errors of the model
* The file of the model, and predictions with it

Prerequisites
-------------
None - this is the starting point!

Next Steps
----------
See :ref:`U02_basic_regression` to compare several preprocessings.

Duration: ~1 minute
Difficulty: ★☆☆☆☆
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all

parser = argparse.ArgumentParser(description="U01 Hello World Example")
parser.add_argument("--plots", action="store_true", help="Save plots")
parser.add_argument("--show", action="store_true", help="Display plots interactively")
args = parser.parse_args()

# =============================================================================
# Section 1: Write the recipe
# =============================================================================
print("\n" + "=" * 60)
print("U01 - Hello World: Your First nirs4all Pipeline")
print("=" * 60)

pipeline = [
    roles.SNV(),                                                  # Correct the scatter of each spectrum
    roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1),  # First derivative
    KFold(n_splits=5, shuffle=True, random_state=1),              # Five folds to measure the error
    PLSRegression(n_components=10),                               # The model
]

# =============================================================================
# Section 2: Train
# =============================================================================
result = nirs4all.run(
    pipeline,
    "sample_data/regression.yaml",
    name="HelloWorld",
    random_state=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show,
)

# =============================================================================
# Section 3: Read the errors
# =============================================================================
print("\nThe error of the model (RMSE, in the unit of the target):")
print(f"   in cross-validation: {result.best.score('cv.rmse'):.2f}")
print(f"   on the test rows:    {result.best.score('test.rmse'):.2f}   R2: {result.best.score('test.r2'):.2f}")

best = result.best
print(f"\nThe final model: {best.name} after {best.preprocessings}")
print(f"   learned from the {best.n_train} training rows of the dataset `{best.dataset}`")

# =============================================================================
# Section 4: Save the model and predict
# =============================================================================
with tempfile.TemporaryDirectory() as folder:
    model = result.export(Path(folder) / "hello_world.n4a")
    # The spectra of the test rows stand for new samples: one row for each sample, one column for each band.
    new_spectra = np.loadtxt("sample_data/regression/Xval.csv.gz", delimiter=";")
    prediction = nirs4all.predict(model, new_spectra)
    print(f"\nPredictions of the saved model for {len(prediction)} spectra, the first three:")
    print("  ", prediction.predicted[:3].round(1))

print("""
What we learned:
1. A recipe is a list: the steps on the spectra, the folds, the model
2. nirs4all.run() trains it and measures the error on rows that the model did not see
3. result.export() saves the final model, and nirs4all.predict() uses it

Next: U02_basic_regression.py - Compare several preprocessings
""")

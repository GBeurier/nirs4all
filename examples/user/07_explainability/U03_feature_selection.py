"""
U03 - Feature Selection: CARS and MC-UVE
========================================

Select informative wavelengths for improved models.

This tutorial covers:

* CARS (Competitive Adaptive Reweighted Sampling)
* MC-UVE (Monte-Carlo Uninformative Variable Elimination)
* Comparing selection methods
* Integration in pipelines

Prerequisites
-------------
Complete :ref:`U02_shap_sklearn` first.

Duration: ~5 minutes
Difficulty: ★★★☆☆
"""

import argparse

import matplotlib.pyplot as plt
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all

parser = argparse.ArgumentParser(description="Compare wavelength selection by validation RMSE")
parser.add_argument("--plots", action="store_true", help="Save a comparison plot")
parser.add_argument("--show", action="store_true", help="Show the comparison plot")
args = parser.parse_args()

# One observation per physical sample. Subsample a fixed grid independently
# of the targets to keep this demonstration short.
X, y = nirs4all.generate(engine="dag-ml", n_samples=120, random_state=42, as_dataset=False)
# The generated concentrations are multi-target. Select one analyte.
dataset = (X[:, ::10], y[:, 0])
rank = 5

# CARS removes variables geometrically, then uses inner validation to
# select a subset. Its inner folds stay inside the outer training fold.
cars = roles.CARS(
    n_components=rank, n_runs=10, fit_samples_ratio=0.8,
    n_variables_ratio_end=0.2, n_folds=5, seed=42,
)

# Monte Carlo UVE compares coefficient stability with the 99th
# percentile for artificial noise variables across subsamples.
# Keep at least as many variables as the following PLS model needs.
mcuve = roles.UVE(
    resampling="monte_carlo", ratio=0.8, n_components=rank, n_runs=20,
    threshold_percentile=99, min_features=rank, noise_seed=42,
)

scores = {}
for name, steps in [("Baseline", []), ("CARS", [cars]), ("MC-UVE", [mcuve])]:
    # DAG fits each selector on training rows and applies the same
    # fitted column mask to that fold's validation rows.
    pipeline = [*steps, KFold(n_splits=3, shuffle=True, random_state=42), {"model": PLSRegression(n_components=rank)}]
    result = nirs4all.run(engine="dag-ml", pipeline=pipeline, dataset=dataset, name=name, save_artifacts=False, verbose=0)
    assert isinstance(result, nirs4all.RunResult)
    with result:
        scores[name] = result.cv_best_score
        print(f"{name:<12} validation RMSE {scores[name]:.5f}")

print("Lowest validation RMSE", min(scores, key=scores.__getitem__))

if args.plots or args.show:
    fig, ax = plt.subplots(layout="constrained")
    ax.barh(list(scores), list(scores.values()))
    ax.set_xlabel("Validation RMSE")
    if args.plots:
        fig.savefig("feature_selection.png")
    if args.show:
        plt.show()
    plt.close(fig)

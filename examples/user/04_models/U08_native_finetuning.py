"""
U08 - The search of n4m
=======================

Tune hyperparameters with the optimizer of ``n4m``, the default engine of ``finetune_params``.

* The optimizer is the same in Python, R, Octave and the browser. A fixed ``seed`` gives the same trials in each.
* Samplers: ``random, sobol, lhs, grid, ternary, ga, pso, cmaes, tpe, gp_ei``.
* Pruners: ``median, successive_halving, hyperband, racing``.

``"engine": "optuna"`` runs the same search with Optuna.

Prerequisites
-------------
Complete :ref:`U02_hyperparameter_tuning` first.

Duration: ~1 minute
Difficulty: ★★★☆☆
"""
import argparse

from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all

parser = argparse.ArgumentParser(description="U08 Native Finetuning Example")
parser.parse_args()

print("\n" + "=" * 60)
print("U08 - Native Finetuning (n4m engine)")
print("=" * 60)

# =============================================================================
# Section 1: TPE
# =============================================================================
print("\n" + "-" * 60)
print("Section 1: TPE")
print("-" * 60)
print("""
A search runs in each fold, and one more chooses the parameters of the final model.
""")

result_tpe = nirs4all.run(
    pipeline=[
        roles.SNV(),
        MinMaxScaler(),
        ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
        {
            "model": PLSRegression(),
            "name": "PLS-n4m-TPE",
            "finetune_params": {
                "engine": "n4m",
                "n_trials": 20,
                "sampler": "tpe",           # tree-structured Parzen estimator
                "metric": "rmse",
                "seed": 42,
                "verbose": 1,
                "model_params": {
                    "n_components": ("int", 1, 30),
                },
            },
        },
    ],
    dataset="sample_data/regression.yaml",
    name="n4m-TPE",
    verbose=1,
)
print(f"\nBest RMSE (native TPE): {result_tpe.best.score('cv.rmse'):.4f}")

# =============================================================================
# Section 2: CMA-ES for continuous params + log-scale
# =============================================================================
print("\n" + "-" * 60)
print("Section 2: CMA-ES on a log-scale regularization")
print("-" * 60)
print("""
CMA-ES is a strong choice for smooth, continuous search spaces such as a
regularization strength spanning several orders of magnitude.
""")

result_cmaes = nirs4all.run(
    pipeline=[
        roles.SNV(),
        ShuffleSplit(n_splits=3, random_state=42),
        {
            "model": Ridge(),
            "name": "Ridge-n4m-CMAES",
            "finetune_params": {
                "engine": "n4m",
                "n_trials": 25,
                "sampler": "cmaes",
                "metric": "r2",             # maximize R2 (direction auto-inferred)
                "seed": 42,
                "verbose": 1,
                "model_params": {
                    "alpha": ("float_log", 1e-4, 1e2),
                    "fit_intercept": [True, False],
                },
            },
        },
    ],
    dataset="sample_data/regression.yaml",
    name="n4m-CMAES",
    verbose=1,
)
print(f"\nBest R2 (native CMA-ES): {result_cmaes.best.score('test.r2'):.4f}")

# =============================================================================
# Section 3: Early stopping with a native pruner
# =============================================================================
print("\n" + "-" * 60)
print("Section 3: Pruning unpromising trials (median rule)")
print("-" * 60)
print("""
Pruners stop unpromising trials early using the per-fold score stream.
Native pruners: median, successive_halving (ASHA), hyperband, racing.
(`racing` is the fold-safe choice when folds are exchangeable.)
""")

result_pruned = nirs4all.run(
    pipeline=[
        roles.SNV(),
        ShuffleSplit(n_splits=4, random_state=42),
        {
            "model": PLSRegression(),
            "name": "PLS-n4m-Pruned",
            "finetune_params": {
                "engine": "n4m",
                "n_trials": 20,
                "sampler": "tpe",
                "pruner": "median",
                "seed": 42,
                "verbose": 1,
                "model_params": {
                    "n_components": ("int", 1, 30),
                },
            },
        },
    ],
    dataset="sample_data/regression.yaml",
    name="n4m-Pruned",
    verbose=1,
)
print(f"\nBest RMSE (native + median pruner): {result_pruned.best.score('cv.rmse'):.4f}")

# =============================================================================
# Section 4: Conditional attributes (object__attribute in the search space)
# =============================================================================
print("\n" + "-" * 60)
print("Section 4: Conditional hyperparameters (`when` clause)")
print("-" * 60)
print("""
Some attributes only matter for a particular choice of another attribute — e.g.
an SVR's `gamma` is only relevant for the RBF/poly kernels, and `degree` only for
poly. A `when` clause makes a parameter active *only* when a sibling categorical
takes a given value, so the sampler never wastes trials on irrelevant dimensions
and the model is built with exactly the right attributes.
""")

from sklearn.svm import SVR

result_cond = nirs4all.run(
    pipeline=[
        roles.SNV(),
        ShuffleSplit(n_splits=3, random_state=42),
        {
            "model": SVR(),
            "name": "SVR-n4m-Conditional",
            "finetune_params": {
                "engine": "n4m",
                "n_trials": 20,
                "sampler": "tpe",           # tree-structured — handles conditional spaces
                "metric": "rmse",
                "seed": 42,
                "verbose": 1,
                "model_params": {
                    "kernel": ["linear", "rbf", "poly"],
                    "C": ("float_log", 1e-1, 1e3),
                    # gamma only when kernel is rbf or poly:
                    "gamma": {"type": "float_log", "min": 1e-4, "max": 1e1,
                              "when": {"kernel": ["rbf", "poly"]}},
                    # degree only when kernel is poly:
                    "degree": {"type": "int", "min": 2, "max": 4,
                               "when": {"kernel": "poly"}},
                },
            },
        },
    ],
    dataset="sample_data/regression.yaml",
    name="n4m-Conditional",
    verbose=1,
)
print(f"\nBest RMSE (conditional SVR): {result_cond.best.score('cv.rmse'):.4f}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
A search:

  {
    "model": PLSRegression(),
    "finetune_params": {
      "engine": "n4m",                 # the default
      "n_trials": 30,
      "sampler": "tpe",                # random|sobol|lhs|ternary|ga|pso|cmaes|tpe|gp_ei
      "pruner": "median",              # none|median|successive_halving|hyperband|racing
      "metric": "rmse",                # direction auto-inferred
      "seed": 42,                      # same seed -> same trials in every binding
      "model_params": {
        "n_components": ("int", 1, 30),
      },
    }
  }

Same seed + same data -> identical trial sequence in Python, R, MATLAB and WASM.
""")

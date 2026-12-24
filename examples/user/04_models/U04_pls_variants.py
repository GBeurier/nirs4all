"""U04 - Compare partial least squares variants on held-out folds.

Use validation scores for comparisons. Standardization, feature selection
and model fitting all happen on the training rows of each fold.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from n4m import roles
from nirs4all_core import N4mRolePipeline
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all

parser = argparse.ArgumentParser(description="Compare PLS variants")
parser.add_argument("--plots", action="store_true", help="Plot cross-validation scores")
parser.add_argument("--show", action="store_true", help="Display plots interactively")
args = parser.parse_args()

# Use matching component counts. OPLS counts the orthogonal direction in
# its total rank. Sparse NIPALS thresholds both cross-product updates.
regressors = {
    "sklearn PLS": PLSRegression(n_components=5),
    "SIMPLS": roles.PLSRegression(n_components=5, solver="simpls"),
    "IKPLS": roles.PLSRegression(n_components=5, solver="kernel_algorithm", kernel_variant="ikpls1"),
    "OPLS": roles.OPLS(n_components=6, pls_components=5),
    "Sparse PLS": roles.PLSRegression(n_components=5, solver="nipals", sparse_alpha=0.1, tol=1e-12),
    "Huber PLS": roles.RobustPLS(n_components=5, weighting="huber", max_irls_iter=50, scale_x=True, scale_y=True, tol=1e-6),
}


def evaluate(name, estimator, dataset, preprocessing=()):
    """Evaluate one model on the same deterministic folds as its peers."""
    with nirs4all.run(
        pipeline=[*preprocessing, KFold(3, shuffle=True, random_state=42), {"model": estimator}],
        dataset=dataset,
        name=name,
        engine="dag-ml",
        save_artifacts=False,
        verbose=0,
    ) as result:
        print(f"{name:<22} {result.cv_best_score:.5f}")
        return result.cv_best_score


print("Regression validation RMSE")
scores = {name: evaluate(name, estimator, "sample_data/regression.yaml") for name, estimator in regressors.items()}

# Kernel PLS retains training rows. Use a separate in-memory example with
# generated samples and keep its fitted state out of exported archives.
X = np.random.default_rng(42).normal(size=(60, 10))
y = X[:, 0] - 2 * X[:, 1]
kernel = roles.KernelPLS(n_components=5, kernel="linear", scale_y=True)
recipe = {"pipeline": [{"class": "n4m:models.pls.kernel", "params": {
    key: value for key, value in kernel.get_params().items() if value is not None
}}]}
fitted = N4mRolePipeline.fit_recipe(recipe, X[:48], y[:48])
print("Kernel PLS synthetic query predictions", fitted.predict(X[48:]))

# Select one interval by inner validation, then fit a separate unscaled
# SIMPLS model on those columns. No retained test labels enter the search.
interval = roles.IntervalSelect(
    n_components=5, interval_width=200, interval_step=200, search="forward_stepwise",
    max_steps=1, scoring="r2", component_selection="fixed", cv=3,
)
scores["Interval PLS"] = evaluate(
    "Interval PLS", roles.PLSRegression(n_components=5, solver="simpls", scale_x=False, scale_y=False),
    "sample_data/regression.yaml", [{"preprocessing": interval, "fit_inputs": {"fold_ids": {"inner_cv": {"kind": "kfold", "n_splits": 3}}}}],
)

# The discriminant heads predict the class with the highest response.
# These responses are not calibrated probabilities.
print("Classification validation scores")
evaluate("PLS-DA", roles.PLSDA(n_components=5), "sample_data/classification")
evaluate("OPLS-DA", roles.OPLSDA(n_components=6, pls_components=5), "sample_data/classification")

if args.plots or args.show:
    _, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.barh(list(scores), list(scores.values()))
    ax.set_xlabel("Validation RMSE")
    if args.show:
        plt.show()
    else:
        plt.close()

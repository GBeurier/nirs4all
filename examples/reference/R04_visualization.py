"""
R04 - Prediction Analysis & Visualization Reference
===================================================

Reference for reading predictions and drawing results with the models of a result.

This reference covers:

* The predictions of a model (``model.predictions``)
* The charts of Core: ``top_models``, ``measured_predicted``, ``residuals``,
  ``score_heatmap`` and ``score_distribution``
* Their options (``n``, ``score``, ``partition``) and their two renderers

This example uses the sample files of ``sample_data/regression.yaml`` and runs
without files by default (pass ``--plots`` to save the charts).

Prerequisites
-------------
Complete :ref:`U04_visualization` for the tutorial walkthrough.

Duration: ~1 minute
Difficulty: **
"""

import argparse

import nirs4all

parser = argparse.ArgumentParser(description="R04 Prediction Analysis & Visualization Reference")
parser.add_argument("--plots", action="store_true", help="Save the charts")
parser.add_argument("--show", action="store_true", help="Display figures interactively")
args = parser.parse_args()

print("=" * 60)
print("R04 - Prediction Analysis & Visualization Reference")
print("=" * 60)

# -----------------------------------------------------------------------------
# 1. Produce predictions: several models so the charts have something to compare
# -----------------------------------------------------------------------------
from sklearn.cross_decomposition import PLSRegression  # noqa: E402
from sklearn.linear_model import ElasticNet, Ridge  # noqa: E402
from sklearn.model_selection import ShuffleSplit  # noqa: E402
from sklearn.preprocessing import MinMaxScaler  # noqa: E402

result = nirs4all.run(
    pipeline=[
        MinMaxScaler(),
        {"y_processing": MinMaxScaler()},
        ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
        {"_or_": [
            {"model": PLSRegression(n_components=5), "name": "PLS-5"},
            {"model": PLSRegression(n_components=10), "name": "PLS-10"},
            {"model": Ridge(alpha=1.0), "name": "Ridge"},
            {"model": ElasticNet(alpha=0.1), "name": "ElasticNet"},
        ]},
    ],
    dataset="sample_data/regression.yaml",
    name="R04_visualization",
    verbose=0,
    plots_visible=False,
)

# -----------------------------------------------------------------------------
# 2. The predictions of the best model
# -----------------------------------------------------------------------------
best = result.best
rows = best.predictions("test")
print(f"\n{len(result.models)} models, the best one: {best.name}  (cross-validation RMSE={best.score('cv.rmse'):.4f})")
print(f"{len(rows)} test rows, RMSE={rows.score('rmse'):.4f}")
print(rows.table().head())

# -----------------------------------------------------------------------------
# 3. Charts of the run. Core computes the numbers of each one
# -----------------------------------------------------------------------------
charts = {
    # Predicted against measured values, and residuals, of the best models
    "top_models": result.models.chart("top_models", n=3),
    # The same, ranked by R2 and with the test rows only
    "top_models_r2_test": result.models.sort("cv.r2").chart("top_models", n=3, partition="test"),
    # One cell for each model and preprocessing
    "score_heatmap": result.models.chart("score_heatmap", x="name", y="preprocessings"),
    # The scores of all folds
    "score_distribution": result.models.chart("score_distribution", folds=True),
    # The test rows of the best model
    "residuals": rows.chart("residuals"),
}
for name, drawn in charts.items():
    print(f"{name:20} {drawn.description['title']}")
    if args.plots:
        drawn.save(f"workspace/figures/R04_{name}.svg")  # Core draws SVG and PNG
    if args.show:
        drawn.figure()  # The same numbers in a matplotlib window

if args.show:
    import matplotlib.pyplot as plt

    plt.show()

print("\nDone. (pass --plots to save the charts, --show to display them)")

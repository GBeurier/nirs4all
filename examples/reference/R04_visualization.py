"""
R04 - Prediction Analysis & Visualization Reference
===================================================

Reference for inspecting predictions and producing result charts with the
public ``Predictions`` object, the ``chart`` function and ``PredictionAnalyzer``.

This reference covers:

* Accessing predictions from a ``RunResult`` (``result.predictions``)
* The charts of Core: ``top_models``, ``observed_predicted``, ``residuals``,
  ``score_heatmap`` and ``score_distribution``
* Their options (``metric``, ``rank_partition``, ``scope``) and their two renderers
* The score spread of each model with ``PredictionAnalyzer.plot_candlestick``

This example uses the sample files of ``sample_data/regression`` and runs
without files by default (pass ``--plots`` to save the charts).

Prerequisites
-------------
Complete :ref:`U04_visualization` for the tutorial walkthrough.

Duration: ~1 minute
Difficulty: **
"""

import argparse

import nirs4all
from nirs4all.visualization import PredictionAnalyzer, chart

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
    engine="dag-ml",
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
# 2. The Predictions object lives on the result
# -----------------------------------------------------------------------------
predictions = result.predictions
print(f"\nresult.num_predictions = {result.num_predictions}")
print(f"best model = {result.best['model_name']}  (RMSE={result.best_rmse:.4f})")

# -----------------------------------------------------------------------------
# 3. Charts of the run. Core computes the numbers of each one
# -----------------------------------------------------------------------------
charts = {
    # Predicted against observed values, and residuals, of the best models on validation
    "top_models": chart("top_models", result, k=3),
    # The same, ranked by R2 and with the test rows only
    "top_models_r2_test": chart("top_models", result, k=3, metric="r2", partition="test"),
    # One cell for each model and preprocessing
    "score_heatmap": chart("score_heatmap", result, x="model", y="steps"),
    # The scores of all folds
    "score_distribution": chart("score_distribution", result, scope="cv"),
}
for name, drawn in charts.items():
    print(f"{name:20} {drawn.description['title']}")
    if args.plots:
        drawn.save(f"workspace/figures/R04_{name}.svg")  # Core draws SVG and PNG
    if args.show:
        drawn.figure()  # The same numbers in a matplotlib window

# -----------------------------------------------------------------------------
# 4. PredictionAnalyzer: the spread of the scores of each model
# -----------------------------------------------------------------------------
analyzer = PredictionAnalyzer(predictions, save=args.plots or args.show)
analyzer.plot_candlestick(variable="model_name", display_metric="rmse")
print("plot_candlestick(variable='model_name')")

if args.show:
    import matplotlib.pyplot as plt

    plt.show()

print("\nDone. (pass --plots to save the charts, --show to display them)")

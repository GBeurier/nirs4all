"""R03 - Pipeline keyword integration checks.

Exercise the public DAG profiles separately. Tagging and exclusion operate
on training samples, preprocessing creates views, and stacking combines
out-of-fold predictions. A mixed prediction and raw-feature merge with
branch-local selection has no public lowering. See D05_meta_stacking for
a host estimator with feature passthrough.
"""

import argparse

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.operators.filters import YOutlierFilter
from nirs4all.operators.transforms import FirstDerivative
from nirs4all.operators.transforms import MultiplicativeScatterCorrection as MSC
from nirs4all.operators.transforms import StandardNormalVariate as SNV

parser = argparse.ArgumentParser(description="R03 keyword integration checks")
parser.add_argument("--plots", action="store_true", help="Save plots")
parser.add_argument("--show", action="store_true", help="Display plots interactively")
parser.add_argument("--verbose", "-v", type=int, default=1, help="Verbosity level")
args = parser.parse_args()


def run_profile(name, pipeline):
    """Run the same physical folds and report validation performance."""
    result = nirs4all.run(
        pipeline=pipeline,
        dataset="sample_data/regression",
        name=name,
        verbose=args.verbose,
        save_charts=args.plots or args.show,
        plots_visible=args.show,
    )
    assert np.isfinite(result.cv_best_score)
    print(f"{name} RMSECV: {result.cv_best_score:.4f}")
    return result


cv = KFold(n_splits=3, shuffle=True, random_state=42)
run_profile("Training population", [
    {"tag": YOutlierFilter(method="zscore", threshold=3.0, tag_name="zscore_outlier")},
    {"tag": YOutlierFilter(method="iqr", threshold=3.0, tag_name="iqr_outlier")},
    {"exclude": YOutlierFilter(method="zscore", threshold=4.0)},
    cv,
    Ridge(),
])

run_profile("Augmented views", [
    {"preprocessing": MinMaxScaler()},
    {"y_processing": StandardScaler()},
    {"feature_augmentation": [SNV(), FirstDerivative()], "action": "replace"},
    cv,
    {"concat_transform": [PCA(n_components=15), TruncatedSVD(n_components=10, random_state=42)]},
    PLSRegression(n_components=10),
])

# The inner validation scores choose one prediction from each of the
# first two branches and two from the third. Retained test data cannot
# participate in that selection.
stack = run_profile("Selected predictions", [
    cv,
    {"branch": [
        [SNV(), {"model": PLSRegression(n_components=10)}, {"model": Ridge()}],
        [MSC(), {"model": RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42)}, {"model": Ridge()}],
        [FirstDerivative(), {"model": PLSRegression(n_components=10)}, {"model": PLSRegression(n_components=5)},
         {"model": GradientBoostingRegressor(n_estimators=10, max_depth=5, random_state=42)}],
    ]},
    {"merge": {"predictions": [
        {"branch": 0, "select": "best", "metric": "rmse"},
        {"branch": 1, "select": "best", "metric": "rmse"},
        {"branch": 2, "select": {"top_k": 2}, "metric": "r2"},
    ]}},
    {"model": RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42)},
])

# Check the actual fitted input width after the final OOF refit.
meta = next(a["estimator"] for a in stack._dagml_refit_artifacts if a["controller_id"] == "controller:nirs4all.meta_model")
assert meta.n_features_in_ == 4
print(f"Final stack uses {meta.n_features_in_} OOF features")

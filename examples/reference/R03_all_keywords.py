"""R03 - Fold-local preprocessing and selection of predictions across branches.

The final random forest learns from four out-of-fold predictions. PLS_Latent
uses latent features and RF_Smoothed fits a random forest after MSC. On this
dataset, PLS_5 and PLS_10 rank highest by mean fold R² in the derivative branch.
"""

import argparse

import numpy as np
from n4m import roles
from n4m.roles import FirstDerivative
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.config import DatasetConfigs

parser = argparse.ArgumentParser(description="R03 keyword integration checks")
parser.add_argument("--plots", action="store_true", help="Save plots")
parser.add_argument("--show", action="store_true", help="Display plots interactively")
parser.add_argument("--verbose", "-v", type=int, default=1, help="Verbosity level")
args = parser.parse_args()

dataset = DatasetConfigs("sample_data/multi.yaml")

complex_pipeline = [
    # =========================================================================
    # KEYWORD 2: y_processing
    # Target preprocessing - normalize y values
    # =========================================================================
    {"y_processing": StandardScaler()},

    # =========================================================================
    # KEYWORD 3: tag (v2)
    # Tag outliers without removing them - for analysis
    # =========================================================================
    {"tag": roles.YOutlierFilter(method="zscore", threshold=3.0)},
    {"tag": roles.YOutlierFilter(method="iqr", threshold=3.0)},

    # =========================================================================
    # KEYWORD 4: exclude (v2)
    # Exclude extreme outliers from training (keeps them for prediction)
    # =========================================================================
    {"exclude": roles.YOutlierFilter(method="zscore", threshold=4.0)},

    # =========================================================================
    # KEYWORD 5: feature_augmentation (replace mode)
    # Create multiple preprocessing views
    # Note: Using "replace" instead of "extend" to avoid source multiplication
    # Note: by_source branch tested separately in D04_merge_sources.py and D06_separation_branches.py
    # =========================================================================
    {
        "feature_augmentation": [
            roles.SNV,
            FirstDerivative,
        ],
        "action": "replace",
    },

    # =========================================================================
    # Cross-validation splitter
    # =========================================================================
    KFold(n_splits=3, shuffle=True, random_state=42),

    # =========================================================================
    # KEYWORD 9: branch (duplication branch)
    # Create parallel execution paths - same samples, different preprocessing
    # =========================================================================
    {
        "branch": {
            # Branch 0: PLS with latent features
            "pls_latent": [
                roles.SNV(),
                # KEYWORD 1: preprocessing
                # Fit scales on each training fold, after the scatter correction.
                {"preprocessing": StandardScaler()},
                # KEYWORD 10: concat_transform
                {
                    "concat_transform": [
                        PCA(n_components=15),
                        TruncatedSVD(n_components=10, random_state=42),
                    ]
                },
                {"name": "PLS_Latent", "model": PLSRegression(n_components=10)},
            ],

            # Branch 1: Random Forest with scatter correction
            "rf_smoothed": [
                roles.MSC(),
                {"name": "RF_Smoothed", "model": RandomForestRegressor(
                    n_estimators=10,
                    max_depth=5,
                    random_state=42,
                    n_jobs=1,
                )},
            ],

            # Branch 2: PLS and gradient boosting with derivatives
            "gbr_derivative": [
                FirstDerivative(),
                {"name": "PLS_10", "model": PLSRegression(n_components=10)},
                {"name": "PLS_5", "model": PLSRegression(n_components=5)},
                {"name": "GBR_Derivative", "model": GradientBoostingRegressor(
                    n_estimators=10,
                    max_depth=5,
                    random_state=42,
                )},
            ],
        }
    },

    # =========================================================================
    # KEYWORD 11: merge with prediction selection
    # =========================================================================
    {"merge": {
        "predictions": [
            {"branch": 0, "select": "best", "metric": "rmse"},
            {"branch": 1, "select": "best", "metric": "rmse"},
            {"branch": 2, "select": {"top_k": 2}, "metric": "r2"},
        ],
    }},

    # =========================================================================
    # Final meta-learner
    # =========================================================================
    {"name": "Meta_RF", "model": RandomForestRegressor(
        n_estimators=10,
        max_depth=5,
        random_state=42,
        n_jobs=1,
    )},
]

# =============================================================================

result = nirs4all.run(
    pipeline=complex_pipeline, dataset=dataset, name="R03_All_Keywords_Test",
    refit=True, verbose=args.verbose, random_state=42,
    save_artifacts=False,  # This example reads the scores and the predictions of the open result only
    save_charts=args.plots or args.show, plots_visible=args.show,
)
assert np.isfinite(result.best.score("cv.rmse"))
final = result.best
assert np.isfinite(final.predictions("test").predicted).all()
print(f"Final model: {final.name}, RMSECV {result.best.score('cv.rmse'):.4f}, test RMSE {result.best.score('test.rmse'):.4f}")

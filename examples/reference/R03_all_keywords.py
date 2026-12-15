"""R03 - Fold-local preprocessing, branch stacks and mixed feature selection.

Three branches train their own Ridge stacks. The final forest receives four
ranked OOF predictions and the processed derivative features of branch 2.
"""

import argparse

import numpy as np
from n4m import roles
from n4m.roles import FirstDerivative
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.config import DatasetConfigs
from nirs4all.operators.filters.native import NativeRoleFilter
from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.meta import CoverageStrategy, StackingConfig
from nirs4all.operators.transforms import StandardNormalVariate as SNV

parser = argparse.ArgumentParser(description="R03 keyword integration checks")
parser.add_argument("--plots", action="store_true", help="Save plots")
parser.add_argument("--show", action="store_true", help="Display plots interactively")
parser.add_argument("--verbose", "-v", type=int, default=1, help="Verbosity level")
args = parser.parse_args()

dataset = DatasetConfigs("sample_data/multi")
training_data = dataset.get_dataset_at(0)
component_slots = len(training_data.index_column("sample", {"partition": "train"}))

complex_pipeline = [
    # =========================================================================
    # KEYWORD 1: preprocessing
    # Fit scales on each training fold. Min-max scaling gives one spectrum
    # all zeros in this dataset, so its MSC slope would be zero.
    # =========================================================================
    {"preprocessing": StandardScaler()},

    # =========================================================================
    # KEYWORD 2: y_processing
    # Target preprocessing - normalize y values
    # =========================================================================
    {"y_processing": StandardScaler()},

    # =========================================================================
    # KEYWORD 3: tag (v2)
    # Tag outliers without removing them - for analysis
    # =========================================================================
    {"tag": NativeRoleFilter(roles.YOutlierFilter(method="zscore", threshold=3.0), tag_name="zscore_outlier")},
    {"tag": NativeRoleFilter(roles.YOutlierFilter(method="iqr", threshold=3.0), tag_name="iqr_outlier")},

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
            SNV,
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
                SNV(),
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

            # Branch 2: Gradient Boosting with derivatives
            "gbr_derivative": [
                FirstDerivative(),
                {"name": "PLS_10", "model": PLSRegression(n_components=10)},
                {"name": "PLS_5", "model": PLSRegression(n_components=5)},
                PCA(n_components=0.999),
                {"name": "GBR_Derivative", "model": GradientBoostingRegressor(
                    n_estimators=10,
                    max_depth=5,
                    random_state=42,
                )},
            ],
        }
    },

    # =========================================================================
    # MetaModel inside branch mode (branch-aware stacking)
    # =========================================================================
    {
        "name": "Ridge_MetaModel",
        "model": MetaModel(
            model=Ridge(alpha=1.0),
            stacking_config=StackingConfig(
                coverage_strategy=CoverageStrategy.DROP_INCOMPLETE,
                min_coverage_ratio=0.95,
            ),
        ),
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
        "features": [2],
        # A variance threshold learns a different rank in each fold. Reserve
        # one slot per training sample per source, padding unused PCs with zeros.
        "feature_widths": [component_slots],
        "on_missing": "warn",
        "output_as": "features",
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
    engine="dag-ml", refit=True, verbose=args.verbose, random_state=42,
    save_charts=args.plots or args.show, plots_visible=args.show,
)
assert np.isfinite(result.cv_best_score)
rows = result.predictions.to_dicts()
cv_meta_widths = {row["n_features"] for row in rows if row["partition"] == "val"}
final_meta = [row for row in rows if str(row["fold_id"]) == "final" and row["partition"] == "test"]
assert final_meta, "The declared final mixed stacking refit must execute."
assert cv_meta_widths == {row["n_features"] for row in final_meta}
assert cv_meta_widths == {4 + training_data.features_sources() * component_slots}
assert np.isfinite(final_meta[0]["y_pred"]).all()
print(f"Final mixed meta-model refit: {final_meta[0]['n_features']} features, RMSECV {result.cv_best_score:.4f}")

"""D04 - Independent branches and model-level parallelism.

The DAG scheduler controls branch execution. Set n_jobs on estimators
that implement it. Branch syntax alone makes no concurrency guarantee.
"""

from pathlib import Path

from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.splitters.splitters import SPXYGFold
from nirs4all.operators.transforms import MultiplicativeScatterCorrection, SavitzkyGolay, StandardNormalVariate

DATASET_PATH = str(Path(__file__).resolve().parents[2] / "sample_data" / "regression")

# =============================================================================
# Example 1: Independent Execution
# =============================================================================

print("=" * 80)
print("Example 1: Independent Branch Execution")
print("=" * 80)

pipeline_basic = [
    SPXYGFold(n_splits=3, random_state=42),
    {
        "branch": [
            [StandardNormalVariate(), PLSRegression(n_components=10)],
            [MultiplicativeScatterCorrection(), Ridge(alpha=1.0)],
            [StandardScaler(), RandomForestRegressor(n_estimators=50, n_jobs=1, random_state=42)],
        ],

    },
]


result = nirs4all.run(
    engine="dag-ml",
    pipeline=pipeline_basic,
    dataset=DATASET_PATH,
    verbose=2,
)

print(f"\nBest RMSE: {result.best_rmse:.4f}")

# =============================================================================
# Example 2: Explicit n_jobs Control
# =============================================================================

print("\n" + "=" * 80)
print("Example 2: Explicit n_jobs Control")
print("=" * 80)

pipeline_explicit = [
    SPXYGFold(n_splits=3, random_state=42),
    {
        "branch": {
            "snv_pls": [StandardNormalVariate(), PLSRegression(n_components=10)],
            "msc_ridge": [MultiplicativeScatterCorrection(), Ridge(alpha=1.0)],
            "forest": [StandardScaler(), RandomForestRegressor(n_estimators=100, n_jobs=2, random_state=42)],
        },
    },
]

result = nirs4all.run(
    engine="dag-ml",
    pipeline=pipeline_explicit,
    dataset=DATASET_PATH,
    verbose=2,
)

print(f"\nBest RMSE: {result.best_rmse:.4f}")

# =============================================================================
# Example 3: Named preprocessing branches with a common split
# =============================================================================

pipeline_named = [
    SPXYGFold(n_splits=3, random_state=42),
    {
        "branch": {
            "preprocessing_a": [StandardNormalVariate(), PLSRegression(n_components=10)],
            "preprocessing_b": [MultiplicativeScatterCorrection(), SavitzkyGolay(), PLSRegression(n_components=10)],
            "preprocessing_c": [StandardScaler(), Ridge(alpha=1.0)],
        },
    },
]

result = nirs4all.run(
    engine="dag-ml",
    pipeline=pipeline_named,
    dataset=DATASET_PATH,
    verbose=2,
)

print(f"\nBest RMSE: {result.best_rmse:.4f}")

# =============================================================================
# Example 4: Budget inner parallelism for the estimator
# =============================================================================

# Only the forest uses multiple workers. Keep the same seed across budgets
# and check that parallel prediction has no effect on the validation score.
for workers in (1, 2):
    run = nirs4all.run(
        pipeline=[
            SPXYGFold(n_splits=3, random_state=42),
            StandardScaler(),
            RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=workers),
        ],
        dataset=DATASET_PATH,
        verbose=0,
    )
    print(f"Forest ({workers} workers) RMSECV: {run.cv_best_score:.4f}")
    if workers == 1:
        baseline = run.cv_best_score
    else:
        assert abs(baseline - run.cv_best_score) < 1e-10

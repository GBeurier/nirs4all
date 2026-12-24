"""
U07 - AOM Panoply: AOM-PLS, AOM-Ridge, Blender, chains
=======================================================

Compare the AOM models on one user-defined split.

This tutorial covers:

* AOM-PLS with operator-bank selection
* AOM-Ridge with one selected operator, with all operators and with learned weights
* AOMRidgeBlender, a convex blend of AOM-Ridge variants
* AOMChainRidgePLS, which selects chains of operators

Every model comes from ``n4m``.

Duration: ~2-5 minutes
Difficulty: *****
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from n4m import roles
from n4m.model_selection.aom_search import AOMPLSRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler

import nirs4all

EXAMPLES_ROOT = Path(__file__).resolve().parents[2]


def _load_example_helpers():
    if str(EXAMPLES_ROOT) not in sys.path:
        sys.path.insert(0, str(EXAMPLES_ROOT))
    from example_utils import get_example_output_path, validate_result

    return get_example_output_path, validate_result


get_example_output_path, validate_result = _load_example_helpers()


parser = argparse.ArgumentParser(description="U07 AOM model panoply")
parser.add_argument("--plots", action="store_true", help="Generate plots")
parser.add_argument("--show", action="store_true", help="Display plots interactively")
args = parser.parse_args()


print("\n" + "=" * 60)
print("U07 - AOM Panoply")
print("=" * 60)
print("""
This example uses one user-defined KFold split for the whole pipeline.
AOMPLSRegressor uses these same folds for its internal CV, because its step sets
train_params.use_pipeline_folds_for_aom. The nodes of n4m.roles make their own
cv folds inside the training rows of each outer fold.
""")


AOM_SPLIT_REQUIRED = {"use_pipeline_folds_for_aom": "required"}

# Replace this step with {"split": GroupKFold(n_splits=4), "group_by": "sample_id"}
# when grouped samples must stay together. AOMPLSRegressor will receive that
# grouped split too. The nodes of n4m.roles do not know the groups.
user_split = KFold(n_splits=4, shuffle=True, random_state=42)

pipeline = [
    MinMaxScaler(),
    roles.SNV(),
    user_split,
    {"model": PLSRegression(n_components=5, scale=False), "name": "PLS-5"},
    {
        "model": AOMPLSRegressor(
            max_components=5,
            operators=None,
            cv=4,
            scale_x=False,
        ),
        "name": "AOMPLS-compact",
        "train_params": AOM_SPLIT_REQUIRED,
    },
    {"model": roles.AOMRidgeGlobal(cv=4), "name": "AOMRidge-global"},
    {"model": roles.AOMRidgeSuperblock(cv=4), "name": "AOMRidge-superblock"},
    {"model": roles.AOMRidgeMKLSuperblock(cv=4), "name": "AOMRidge-mkl"},
    {"model": roles.AOMRidgeBlender(cv=4), "name": "AOMRidge-blender"},
    {"model": roles.AOMChainRidgePLS(pls_components=(2, 5), cv=4), "name": "AOM-chains"},
]

result = nirs4all.run(
    pipeline=pipeline,
    dataset=str(EXAMPLES_ROOT / "sample_data" / "regression"),
    name="U07_AOM_Panoply",
    verbose=1,
    random_state=42,
)
validate_result(result, "U07_AOM_Panoply", min_predictions=5)

print("\nTop AOM panoply results:")
top_rows = result.top(n=10, display_partition="val", display_metrics=["rmse", "r2"])
for rank, pred in enumerate(top_rows, 1):
    model_name = str(pred.get("model_name", "Unknown"))
    rmse = pred.get("rmse", float("nan"))
    r2 = pred.get("r2", float("nan"))
    print(f"  {rank:2d}. {model_name:<24s} RMSE={rmse:.4f}  R2={r2:.4f}")

print("""
Split note:
  AOMPLSRegressor receives the folds of the pipeline as fold_ids. "required"
  refuses the run when the pipeline cannot give compatible folds.
  The other AOM models use their own cv folds.
""")

if args.plots:
    labels = [str(pred.get("model_name", "Unknown")) for pred in top_rows]
    rmses = [float(pred.get("rmse", 0.0)) for pred in top_rows]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(len(labels)), rmses, color="#2f6f73")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("RMSE")
    ax.set_title("U07 AOM panoply comparison")
    fig.tight_layout()
    if args.show:
        plt.show()
    else:
        out = get_example_output_path("U07_aom_panoply", "aom_panoply_rmse.png")
        fig.savefig(out, dpi=130)
        print(f"Plot saved to {out}")

print("\nDone.")

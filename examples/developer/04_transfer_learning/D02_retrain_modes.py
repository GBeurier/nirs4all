"""
D02 - Retrain Modes: Model Retraining and Transfer Strategies
==============================================================

nirs4all provides multiple retraining modes for adapting trained
models to new data.

This tutorial covers:

* Full and transfer retraining
* Practical retraining workflows
* When to use each mode

Prerequisites
-------------
- 01_quickstart/U02_basic_regression for pipeline basics
- D01_transfer_analysis for transfer concepts

Next Steps
----------
See D03_pca_geometry for preprocessing quality analysis.

Duration: ~5 minutes
Difficulty: ★★★★☆
"""

# Standard library imports
import argparse
from pathlib import Path

from n4m import roles

# Third-party imports
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# NIRS4All imports
import nirs4all
from nirs4all.data import DatasetConfigs

# Parse command-line arguments
parser = argparse.ArgumentParser(description='D02 Retrain Modes Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Introduction
# =============================================================================
print("\n" + "=" * 60)
print("D02 - Retrain Modes: Model Adaptation Strategies")
print("=" * 60)

print("""
nirs4all.retrain() provides different modes for model adaptation:

  Mode       │ Description
  ───────────┼─────────────────────────────────────────
  'full'     │ Retrain entire pipeline from scratch
  'transfer' │ Freeze preprocessing, retrain model

Each mode suits different scenarios.
""")

# =============================================================================
# Section 1: Initial Training
# =============================================================================
print("\n" + "-" * 60)
print("Example 1: Initial Training (Create Base Model)")
print("-" * 60)


# Train and save
result = nirs4all.run(
    pipeline=[
        ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
        roles.SNV(),
        MinMaxScaler(),
        {"y_processing": StandardScaler()},
        PLSRegression(n_components=10),
    ],
    dataset="sample_data/regression.yaml",
    name="BaseModel",
    verbose=1,
    save_artifacts=True,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nBase model trained: RMSE = {result.best.score('test.rmse'):.4f}")

# Export the model for retraining
export_path = Path("D02_base_model.n4a")
result.export(export_path)
print(f"Model exported to: {export_path}")

# =============================================================================
# Section 2: Full Retrain Mode
# =============================================================================
print("\n" + "-" * 60)
print("Example 2: Full Retrain Mode")
print("-" * 60)

print("""
mode='full' retrains everything from scratch.
Use when: Completely new dataset with different distribution.

    nirs4all.retrain(
        source=result.best,
        data="new_dataset/",
        mode='full'
    )
""")

# Retrain on same data (demonstration)
result_full = nirs4all.retrain(
    source=result.best,
    data="sample_data/regression.yaml",
    mode='full'
)

print(f"\nFull retrain: RMSE = {result_full.best.score('test.rmse'):.4f}")
print("  All steps retrained from scratch")

# =============================================================================
# Section 3: Transfer Mode
# =============================================================================
print("\n" + "-" * 60)
print("Example 3: Transfer Mode")
print("-" * 60)

print("""
mode='transfer' keeps preprocessing frozen, retrains model only.
Use when: New instrument, similar samples.
It learns from all the rows that you give and has no scores: the answer is the new model.

    Preprocessing   │ Model
    ────────────────┼──────────────
    FROZEN          │ RETRAINED
    (SNV, MinMax-   │ (PLSRegression
     Scaler, y_proc)│  learns new)
""")

X_new = DatasetConfigs("sample_data/regression.yaml").get_datasets()[0].x({"partition": "test"}, layout="2d")[:3]

model_transfer = nirs4all.retrain(
    source=result.best,
    data="sample_data/regression.yaml",
    mode='transfer',

)

print(f"\nTransfer retrain, first predictions: {model_transfer.predict(X_new).predicted}")
print("  Preprocessing frozen, only model retrained")

# =============================================================================
# Section 4: Retrain from Exported Bundle
# =============================================================================
print("\n" + "-" * 60)
print("Example 4: Retrain from Exported Bundle")
print("-" * 60)

print("""
You can retrain from an exported .n4a bundle file:

    nirs4all.retrain(
        source="model.n4a",
        data="new_data/",
        mode='transfer'
    )

This is useful for sharing models between teams.
""")

# Retrain from the exported bundle
model_from_bundle = nirs4all.retrain(
    source=str(export_path),
    data="sample_data/regression.yaml",
    mode='transfer'
)

print(f"\nRetrain from bundle, first predictions: {model_from_bundle.predict(X_new).predicted}")
print("  Loaded pipeline from .n4a bundle and retrained model")

# =============================================================================
# Section 5: Retraining Workflow
# =============================================================================
print("\n" + "-" * 60)
print("Example 5: Practical Retraining Workflow")
print("-" * 60)

print("""
📋 Retraining Decision Tree:

  New Dataset
      │
      ▼
  Same domain? ─────No────▶ mode='full'
      │
     Yes
      │
      ▼
  Same instrument? ───No───▶ mode='transfer'
      │
     Yes
      │
      ▼
  mode='full'
""")

# =============================================================================
# Section 6: Retraining with Different Models
# =============================================================================
print("\n" + "-" * 60)
print("Example 6: Retraining with Different Models")
print("-" * 60)

print("""
Replace the model during retrain:

    from sklearn.ensemble import RandomForestRegressor

    nirs4all.retrain(
        source=result.best,
        data="new_data/",
        mode='transfer',
        new_model=RandomForestRegressor(n_estimators=100)
    )

Keeps preprocessing, uses different model.
""")

from sklearn.ensemble import RandomForestRegressor

model_with_forest = nirs4all.retrain(
    source=result.best,
    data="sample_data/regression.yaml",
    mode='transfer',
    new_model=RandomForestRegressor(n_estimators=50, random_state=42),

)

print(f"\nTransfer with RF, first predictions: {model_with_forest.predict(X_new).predicted}")
print("  Same preprocessing, different model")

# =============================================================================
# Section 7: Mode Comparison
# =============================================================================
print("\n" + "-" * 60)
print("Example 7: Mode Comparison Summary")
print("-" * 60)

print("""
📊 Retrain Mode Comparison:

┌────────────┬─────────────┬─────────────┬────────────────────────┐
│ Mode       │ Preprocessing│ Model       │ When to Use            │
├────────────┼─────────────┼─────────────┼────────────────────────┤
│ full       │ Retrain     │ Retrain     │ New domain/instrument  │
│ transfer   │ Frozen      │ Retrain     │ Same preproc works     │
└────────────┴─────────────┴─────────────┴────────────────────────┘
""")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
What we learned:
1. 'full' mode: Complete retrain from scratch
2. 'transfer' mode: Keep preprocessing, retrain model
3. new_model: Replace model during retrain

Key function:
    nirs4all.retrain(
        source=result.best,  # or "model.n4a"
        data="new_data/",
        mode='transfer'|'full',
        new_model=...,  # Optional model replacement
    )

Next: D03_pca_geometry.py - PCA geometry for preprocessing quality
""")

if args.show:
    import matplotlib.pyplot as plt
    plt.show()

"""
D03 - Merge Basics: Combining Branch Outputs
=============================================

After branching, use ``merge`` to combine outputs and continue with
a single pipeline path.

This tutorial covers:

* Feature merging: concatenate features from branches (duplication branches)
* Prediction merging: collect OOF predictions for stacking
* Mixed merging: combine features and predictions selectively
* Per-branch selection and aggregation
* Concat merging: reassemble samples from separation branches

Merge for Branch Types:
  - **Duplication branches**: Use "features" or "predictions" merge
  - **Separation branches**: Use "concat" merge to reassemble samples

Prerequisites
-------------
- D01_branching_basics for understanding branches

Next Steps
----------
See D04_merge_sources for multi-source data handling.
See D06_separation_branches for separation branch examples.

Duration: ~5 minutes
Difficulty: ★★★★☆
"""

# Standard library imports
import argparse

from n4m.roles import FirstDerivative

# Third-party imports
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all.operators.transforms import MultiplicativeScatterCorrection as MSC
from nirs4all.operators.transforms import SavitzkyGolay
from nirs4all.operators.transforms import StandardNormalVariate as SNV

# Parse command-line arguments
parser = argparse.ArgumentParser(description='D03 Merge Basics Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Introduction
# =============================================================================
print("\n" + "=" * 60)
print("D03 - Merge Basics: Combining Branch Outputs")
print("=" * 60)

print("""
After branching, the pipeline has N parallel contexts. The ``merge`` step
combines these into a single path for further processing.

Merge modes for DUPLICATION branches (same samples, different preprocessing):
  "features"    - Concatenate feature matrices horizontally
  "predictions" - Collect OOF predictions (for stacking)
  {...}         - Mixed selection with dict syntax

Merge mode for SEPARATION branches (different samples per branch):
  "concat"      - Reassemble samples in original order

Important: ``merge`` ALWAYS exits branch mode.
""")

# =============================================================================
# Section 1: Feature Merging
# =============================================================================
print("\n" + "-" * 60)
print("Example 1: Feature Merging")
print("-" * 60)

print("""
Feature merging concatenates X matrices from all branches horizontally.
Use case: Combine multiple preprocessing views into one feature space.

     Before merge:              After merge:
     ┌────────────┐
     │ Branch 0   │  shape: (n, p)
     ├────────────┤                   ┌─────────────────────────────┐
     │ Branch 1   │  shape: (n, p) →  │ Merged X                    │
     ├────────────┤                   └─────────────────────────────┘
     │ Branch 2   │  shape: (n, p)              shape: (n, 3*p)
     └────────────┘
""")

pipeline_feature_merge = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    {"branch": {
        "snv": [MinMaxScaler(), SNV()],
        "msc": [MinMaxScaler(), MSC()],
        "derivative": [MinMaxScaler(), FirstDerivative()],
    }},
    {"merge": "features"},
    {"model": PLSRegression(n_components=5)},
]

result_feature = nirs4all.run(
    engine="dag-ml",
    pipeline=pipeline_feature_merge,
    dataset="sample_data/regression",
    name="FeatureMerge",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nPredictions after feature merge: {result_feature.num_predictions}")
# After merge, we're back to single-path (no branch column)
print("Branch mode: exited (single pipeline path)")

# =============================================================================
# Section 2: Prediction Merging (Stacking Level 1)
# =============================================================================
print("\n" + "-" * 60)
print("Example 2: Prediction Merging (Stacking)")
print("-" * 60)

print("""
Prediction merging collects OOF (Out-Of-Fold) predictions from branches.
This is the foundation for stacking:

     Before merge:              After merge:
     ┌────────────┐
     │ Branch 0   │  pred: (n,)
     ├────────────┤                   ┌──────────────────────┐
     │ Branch 1   │  pred: (n,)  →    │ Meta X               │
     ├────────────┤                   └──────────────────────┘
     │ Branch 2   │  pred: (n,)              shape: (n, 3)
     └────────────┘

The predictions become features for a meta-model (Level 2).
""")

pipeline_prediction_merge = [
    MinMaxScaler(),
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    {"branch": {
        "pls": [SNV(), PLSRegression(n_components=5)],
        "ridge": [MSC(), Ridge(alpha=1.0)],
        "rf": [FirstDerivative(), RandomForestRegressor(n_estimators=50, random_state=42)],
    }},
    {"merge": "predictions"},  # Collect OOF predictions
    Ridge(alpha=0.1),  # Meta-model trains on stacked predictions
]

result_prediction = nirs4all.run(
    engine="dag-ml",
    pipeline=pipeline_prediction_merge,
    dataset="sample_data/regression",
    name="PredictionMerge",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nMeta-model predictions: {result_prediction.num_predictions}")
print("This is basic 2-level stacking!")

# =============================================================================
# Section 3: Mixed Merging
# =============================================================================
print("\n" + "-" * 60)
print("Example 3: Mixed Merging")
print("-" * 60)

print("""
The DAG profile does not admit a mixed features/predictions merge.
Here a sklearn stack passes the original spectra to its final Ridge
alongside the out-of-fold predictions from two spectral preprocessing
chains. DAG-ML evaluates this host estimator on the outer folds.
""")

pipeline_mixed_merge = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    {"model": StackingRegressor(
        estimators=[
            ("snv", make_pipeline(MinMaxScaler(), SNV(), Ridge())),
            ("msc", make_pipeline(MinMaxScaler(), MSC(), Ridge())),
        ],
        final_estimator=Ridge(alpha=0.1),
        passthrough=True,
        cv=3,
    )},
]

result_mixed = nirs4all.run(
    engine="dag-ml",
    pipeline=pipeline_mixed_merge,
    dataset="sample_data/regression",
    name="MixedMerge",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nMixed merge predictions: {result_mixed.num_predictions}")

# =============================================================================
# Section 4: Per-Branch Selection
# =============================================================================
print("\n" + "-" * 60)
print("Example 4: Per-Branch Selection")
print("-" * 60)

print("""
Select the desired bodies before constructing the feature merge.
The two selected branches retain their declared order.
""")

choices = [SNV(), MSC(), SavitzkyGolay(window_length=11, polyorder=2), FirstDerivative()]
pipeline_selection = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    {"branch": [[MinMaxScaler(), choices[i]] for i in (0, 3)]},
    {"merge": "features"},
    {"model": PLSRegression(n_components=5)},
]

result_selection = nirs4all.run(
    engine="dag-ml",
    pipeline=pipeline_selection,
    dataset="sample_data/regression",
    name="BranchSelection",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nSelected branch merge: {result_selection.num_predictions}")

# =============================================================================
# Section 5: Aggregation Instead of Concatenation
# =============================================================================
print("\n" + "-" * 60)
print("Example 5: Aggregation Instead of Concatenation")
print("-" * 60)

print("""
Mean prediction fusion fits a separate regressor for each branch
and averages the predictions for matching sample identities.
""")

pipeline_aggregation = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    {"branch": [
        [MinMaxScaler(), transform, {"model": PLSRegression(n_components=5)}]
        for transform in (SNV(), MSC(), FirstDerivative())
    ]},
    {"merge": "mean"},
]

result_aggregation = nirs4all.run(
    engine="dag-ml",
    pipeline=pipeline_aggregation,
    dataset="sample_data/regression",
    name="FeatureAggregation",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nMean prediction fusion: {result_aggregation.num_predictions}")

# =============================================================================
# Section 6: Nested Branching with Sequential Merges
# =============================================================================
print("\n" + "-" * 60)
print("Example 6: Nested Branching with Sequential Merges")
print("-" * 60)

print("""
A sklearn FeatureUnion concatenates two transforms within each base
model. DAG-ML assembles their out-of-fold predictions for the meta-model.
""")

pipeline_nested = [
    MinMaxScaler(),
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    {"branch": {
        "pls": [make_union(SNV(), MSC()), {"model": PLSRegression(n_components=5)}],
        "ridge": [make_union(SNV(), MSC()), {"model": Ridge(alpha=1.0)}],
    }},
    {"merge": "predictions"},
    {"model": Ridge(alpha=0.1)},
]

result_nested = nirs4all.run(
    engine="dag-ml",
    pipeline=pipeline_nested,
    dataset="sample_data/regression",
    name="NestedBranching",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nNested branching predictions: {result_nested.num_predictions}")

# =============================================================================
# Section 7: Merge with Original Features
# =============================================================================
print("\n" + "-" * 60)
print("Example 7: Merge with Original Features")
print("-" * 60)

print("""
Keep the scaled spectrum via an explicit identity transform.
The remaining branches compute SNV and first derivative features.
""")

pipeline_with_original = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    {"branch": {
        "original": [MinMaxScaler(), FunctionTransformer()],
        "snv": [MinMaxScaler(), SNV()],
        "derivative": [MinMaxScaler(), FirstDerivative()],
    }},
    {"merge": "features"},
    {"model": PLSRegression(n_components=5)},
]

result_with_original = nirs4all.run(
    engine="dag-ml",
    pipeline=pipeline_with_original,
    dataset="sample_data/regression",
    name="MergeWithOriginal",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nMerge with original: {result_with_original.num_predictions}")

# =============================================================================
# Section 8: Concat Merge for Separation Branches
# =============================================================================
print("\n" + "-" * 60)
print("Example 8: Concat Merge for Separation Branches")
print("-" * 60)

print("""
When using SEPARATION branches (by_tag, by_metadata, by_filter), samples
are split across branches. Use "concat" merge to reassemble them:

     Before merge (separation):     After concat merge:
     ┌────────────┐
     │ Branch A   │  samples 0,2,4  ┌────────────────────────────┐
     ├────────────┤              →  │ All samples in order       │
     │ Branch B   │  samples 1,3,5  └────────────────────────────┘
     └────────────┘                        samples 0,1,2,3,4,5

Syntax: {"merge": "concat"}

Important: "concat" merge only works with separation branches.
It preserves original sample order regardless of which branch processed them.
""")

# Example concept (not executed as it needs specific dataset with metadata)
pipeline_concat_concept: list[object] = [
    # Assume we have a dataset with "farm" metadata
    # {"branch": {"by_metadata": "farm", "steps": [SNV()]}},
    # {"merge": "concat"},  # Reassemble samples from all farms
    # PLSRegression(n_components=5),
]

print("""
Example pipeline with separation branch and concat merge:

  pipeline = [
      {"branch": {"by_metadata": "farm", "steps": [SNV()]}},
      {"merge": "concat"},  # Reassemble samples in original order
      PLSRegression(n_components=5),
  ]

See D06_separation_branches.py for full working examples.
""")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
What we learned:
1. "features" merge: horizontal concatenation of X matrices
2. "predictions" merge: collect OOF predictions for stacking
3. Mix original features and OOF predictions with sklearn passthrough
4. Per-branch selection: filter branches by name or index
5. Mean fusion of sample-aligned predictions
6. Nested preprocessing with FeatureUnion and prediction stacking
7. Identity branch to preserve pre-branch features
8. "concat" merge: reassemble samples from separation branches

Key concepts:
- merge ALWAYS exits branch mode
- Prediction merge reconstructs OOF to prevent data leakage
- Use "concat" for separation branches (by_tag, by_metadata, by_filter)
- Use dict syntax for fine-grained control

Next: D04_merge_sources.py - Multi-source data handling
      D06_separation_branches.py - Separation branch examples
""")

if args.show:
    import matplotlib.pyplot as plt
    plt.show()

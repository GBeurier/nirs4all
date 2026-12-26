"""
D01 - Branching Basics: Introduction to Pipeline Branching
===========================================================

Pipeline branching enables running multiple parallel sub-pipelines ("branches"),
each with its own preprocessing context while sharing common upstream state.

This tutorial covers:

* Basic branching with list syntax (duplication branches)
* Named branches with dictionary syntax
* Generator-based branching with ``_or_``
* Multi-step branches with Y processing
* In-branch model training
* Branch comparison visualization
* Introduction to separation branches (by_tag, by_metadata, by_source)

Branch Types:
  - **Duplication branches**: Same samples, different preprocessing (default)
  - **Separation branches**: Different samples, parallel processing (by_tag, by_metadata, by_filter, by_source)

Prerequisites
-------------
- U02_basic_regression for pipeline basics

Next Steps
----------
After this example, see :ref:`D03_merge_basics` to join the branches.
See :ref:`D06_separation_branches` for full separation branch documentation.

Duration: ~5 minutes
Difficulty: ★★★☆☆
"""

# Standard library imports
import argparse

from n4m import roles
from n4m.roles import FirstDerivative, SecondDerivative

# Third-party imports
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import StandardScaler

# NIRS4All imports
import nirs4all
from nirs4all.visualization import chart


def branch_names(result):
    """The names of the branches of a run."""
    return sorted({row["branch_name"] for row in result.filter() if row.get("branch_name")})


# Parse command-line arguments
parser = argparse.ArgumentParser(description='D01 Branching Basics Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Basic Branching with List Syntax
# =============================================================================
print("\n" + "=" * 60)
print("D01 - Branching Basics")
print("=" * 60)

print("""
Pipeline branching allows testing multiple preprocessing strategies
in a single run. Each branch:
  - Shares upstream state (data loading, initial preprocessing, splits)
  - Has independent X and Y processing contexts
  - Can contain its own models

Let's start with the simplest form: list syntax.
""")

print("\n" + "-" * 60)
print("Example 1: Basic List Syntax")
print("-" * 60)

# The simplest form of branching uses a list of lists
# Each inner list defines the steps for one branch
pipeline_basic = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    {"branch": [
        [roles.SNV(), {"model": PLSRegression(n_components=5)}],              # Branch 0: SNV preprocessing
        [roles.MSC(), {"model": PLSRegression(n_components=5)}],              # Branch 1: MSC preprocessing
        [FirstDerivative(), {"model": PLSRegression(n_components=5)}],  # Branch 2: First derivative
    ]},
]

print("Pipeline structure:")
print("  1. ShuffleSplit")
print("  2. Branch: [SNV | MSC | FirstDerivative]")
print("  3. PLSRegression (runs 3 times, once per branch)")

result_basic = nirs4all.run(
    pipeline=pipeline_basic,
    dataset="sample_data/regression.yaml",
    name="BasicBranching",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nTotal predictions: {result_basic.num_predictions}")
branches = branch_names(result_basic)
print(f"Branches: {branches}")

# =============================================================================
# Section 2: Named Branches with Dictionary Syntax
# =============================================================================
print("\n" + "-" * 60)
print("Example 2: Named Branches with Dictionary Syntax")
print("-" * 60)

print("""
Dictionary syntax gives meaningful names to branches.
These names appear in predictions and visualizations.
""")

pipeline_named = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    {"branch": {
        "snv": [roles.SNV(), {"model": PLSRegression(n_components=5)}],
        "msc": [roles.MSC(), {"model": PLSRegression(n_components=5)}],
        "savgol": [roles.SavitzkyGolay(window_length=11, polyorder=2, mode="interp"), {"model": PLSRegression(n_components=5)}],
        "derivative": [FirstDerivative(), {"model": PLSRegression(n_components=5)}],
    }},
]

result_named = nirs4all.run(
    pipeline=pipeline_named,
    dataset="sample_data/regression.yaml",
    name="NamedBranches",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nBranch names: {branch_names(result_named)}")

# =============================================================================
# Section 3: Generator-Based Branching
# =============================================================================
print("\n" + "-" * 60)
print("Example 3: Generator-Based Branching")
print("-" * 60)

print("""
Use an _or_ generator for preprocessing candidates with a shared estimator.
This is useful when comparing many preprocessing options.
""")

pipeline_generator = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    {"_or_": [roles.SNV(), roles.MSC(), FirstDerivative(), SecondDerivative()]},
    {"model": PLSRegression(n_components=5)},
]

result_generator = nirs4all.run(
    pipeline=pipeline_generator,
    dataset="sample_data/regression.yaml",
    name="GeneratorBranches",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nGenerated configurations: {result_generator.predictions.get_unique_values('config_name')}")

# =============================================================================
# Section 4: Multi-Step Branches with Y Processing
# =============================================================================
print("\n" + "-" * 60)
print("Example 4: Multi-Step Branches with Y Processing")
print("-" * 60)

print("""
Branches can contain multiple steps, including Y processing.
Each branch maintains independent X and Y processing state.
""")

pipeline_multistep = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    {"branch": {
        "snv_scaled_y": [
            roles.SNV(),
            {"y_processing": StandardScaler()},  # Branch-specific Y scaling
            {"model": PLSRegression(n_components=5)},
        ],
        "msc_raw_y": [
            roles.MSC(),
            # No Y processing - uses numeric targets directly
            {"model": PLSRegression(n_components=5)},
        ],
        "derivative_savgol": [
            FirstDerivative(),
            roles.SavitzkyGolay(window_length=11, polyorder=2, mode="interp"),
            {"model": PLSRegression(n_components=5)},
        ],
    }},
]

result_multistep = nirs4all.run(
    pipeline=pipeline_multistep,
    dataset="sample_data/regression.yaml",
    name="MultiStepBranches",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nMulti-step branches: {branch_names(result_multistep)}")

# =============================================================================
# Section 5: In-Branch Model Training
# =============================================================================
print("\n" + "-" * 60)
print("Example 5: In-Branch Model Training")
print("-" * 60)

print("""
Models can be placed inside branches to train different models
with different preprocessing strategies.
""")

pipeline_in_branch = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    {"branch": {
        "snv_pls5": [roles.SNV(), PLSRegression(n_components=5)],
        "snv_pls10": [roles.SNV(), PLSRegression(n_components=10)],
        "msc_pls5": [roles.MSC(), PLSRegression(n_components=5)],
        "msc_pls10": [roles.MSC(), PLSRegression(n_components=10)],
    }},
]

result_in_branch = nirs4all.run(
    pipeline=pipeline_in_branch,
    dataset="sample_data/regression.yaml",
    name="InBranchModels",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nIn-branch model predictions: {result_in_branch.num_predictions}")
print(f"Branches: {branch_names(result_in_branch)}")

# =============================================================================
# Section 6: Introduction to Separation Branches
# =============================================================================
print("\n" + "-" * 60)
print("Example 6: Introduction to Separation Branches")
print("-" * 60)

print("""
All examples so far use "duplication branches" - each branch processes
the SAME samples with different preprocessing.

There's another type: "separation branches" - each branch processes
DIFFERENT samples based on some criterion:

  by_tag:      Branch by tag values (from outlier detection, etc.)
  by_metadata: Branch by metadata column (e.g., instrument, farm)
  by_filter:   Branch by filter result (pass/fail)
  by_source:   Branch by feature source (for multi-source datasets)

Example: Branch by metadata column
""")

# Simple example of separation branching by metadata
pipeline_separation = [
    ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
    # This branches by the "farm" metadata column
    # Each unique farm value creates a separate branch
    {"branch": {
        "by_metadata": "farm",  # Each farm gets its own branch
        "steps": [roles.SNV(), {"model": PLSRegression(n_components=5)}],       # Same preprocessing for all
    }},
]

print("""Pipeline structure:
  1. ShuffleSplit
  2. Branch by metadata "farm": Samples with farm=A go to branch A, etc.
  3. PLSRegression (trains once per farm)

Note: Separation branches require "concat" merge to reassemble predictions.
See D06_separation_branches.py for complete examples.
""")

# =============================================================================
# Section 7: Branch Comparison Visualization
# =============================================================================
print("\n" + "-" * 60)
print("Example 7: Branch Comparison Visualization")
print("-" * 60)

print("""
Each row of a result names its branch, and a heatmap compares the branches fold by fold:
chart("score_heatmap", result, x="steps", y="fold")
""")

print("\nBest validation score of each branch:")
for row in result_in_branch.top(20):
    print(f"  {row['branch_name']}: {row['model_name']} {row['val_score']:.4f}")

if args.plots or args.show:
    heatmap = chart("score_heatmap", result_in_branch, x="steps", y="fold", scope="cv", partition="val")
    heatmap.save("charts/branch_heatmap.svg")
    if args.show:
        heatmap.figure()
    print("Created branch × fold heatmap")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
What we learned:
1. Branching enables parallel preprocessing experiments
2. List syntax: [branch1, branch2, branch3]
3. Dict syntax: {"name1": branch1, "name2": branch2} for named branches
4. Generator syntax: {"_or_": [options]} for dynamic branches
5. Branches can contain multiple steps and Y processing
6. Models inside branches train independently
7. Two branch types: duplication (same samples) vs separation (different samples)

Branch Types Summary:
  DUPLICATION (default):    {"branch": [[SNV()], [MSC()]]}
  SEPARATION by_tag:        {"branch": {"by_tag": "outlier", ...}}
  SEPARATION by_metadata:   {"branch": {"by_metadata": "farm", ...}}
  SEPARATION by_filter:     {"branch": {"by_filter": Filter(), ...}}
  SEPARATION by_source:     {"branch": {"by_source": True, ...}}

Key benefits:
- Single dataset load, no redundant I/O
- Shared splits across all branches
- Easy comparison with visualization tools

Next: D06_separation_branches.py - Full separation branch documentation
""")

if args.show:
    import matplotlib.pyplot as plt
    plt.show()

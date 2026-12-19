"""
U02 - Group Splitting: Handling Grouped/Clustered Data
=======================================================

Prevent data leakage when samples are grouped.

This tutorial covers:

* Why group splitting matters
* GroupKFold and StratifiedGroupKFold
* Automatic group-awareness via repetition
* Visualizing group assignments

Prerequisites
-------------
Complete :ref:`U01_cv_strategies` first.

Next Steps
----------
See :ref:`U03_sample_filtering` for sample selection.

Duration: ~4 minutes
Difficulty: ★★★☆☆
"""

# Standard library imports
import argparse

# Third-party imports
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    ShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
)

# NIRS4All imports
import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.transforms import StandardNormalVariate

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U02 Group Splitting Example')
parser.add_argument('--plots', action='store_true', help='Save plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# Each specimen has three scans and a single class. The external test set
# contains different specimens from those used to design the CV folds.
dataset_path = "sample_datasets/E06_repeated_classification"

# =============================================================================
# Section 1: Why Group Splitting?
# =============================================================================
print("\n" + "=" * 60)
print("U02 - Group Splitting")
print("=" * 60)

print("""
Group splitting prevents DATA LEAKAGE in clustered data.

Common scenarios requiring group splitting:

  📊 REPEATED MEASUREMENTS
     Multiple spectra from the same sample
     → Keep all measurements together

  📈 BIOLOGICAL SAMPLES
     Multiple measurements per patient/animal
     → Never split patient across train/test

  📉 TEMPORAL REPLICATES
     Measurements at different times from same source
     → Group by source identifier

Without proper group splitting:
  ❌ Model memorizes sample patterns
  ❌ Overly optimistic performance estimates
  ❌ Poor generalization to new samples
""")

# =============================================================================
# Section 2: GroupKFold - Native Group Splitter
# =============================================================================
print("\n" + "-" * 60)
print("Section 2: GroupKFold - Native Group Splitter")
print("-" * 60)

print("""
GroupKFold is sklearn's group-aware K-fold splitter.
All samples from the same group stay together.
""")


result_groupkfold = nirs4all.run(
    engine="dag-ml",
    pipeline=[
        # Visualize samples by sample_id before split
        "fold_sample_id",

        # GroupKFold with group parameter
        {"split": GroupKFold(n_splits=3), "group": "sample_id"},

        # Visualize after split - groups respected!
        "fold_sample_id",

        {"model": RandomForestClassifier(n_estimators=50, random_state=42)},
    ],
    dataset=dataset_path,
    name="GroupKFold",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nGroupKFold CV balanced accuracy {result_groupkfold.cv_best_score:.1%}")
print("Note: Each validation fold holds out complete sample_id groups.")

# =============================================================================
# Section 3: StratifiedGroupKFold - Groups + Stratification
# =============================================================================
print("\n" + "-" * 60)
print("Section 3: StratifiedGroupKFold - Groups + Stratification")
print("-" * 60)

print("""
StratifiedGroupKFold combines:
  - Group awareness (groups stay together)
  - Stratification (class balance preserved)
""")


result_strat_group = nirs4all.run(
    engine="dag-ml",
    pipeline=[
        "fold_sample_id",

        {"split": StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42),
         "group": "sample_id"},

        "fold_chart",
        {"model": RandomForestClassifier(n_estimators=50, random_state=42)},
    ],
    dataset=dataset_path,
    name="StratifiedGroupKFold",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nStratifiedGroupKFold CV balanced accuracy {result_strat_group.cv_best_score:.1%}")
print("Note: Stratification approximates class proportions subject to group boundaries.")

# =============================================================================
# Section 4: Automatic Group Support via repetition
# =============================================================================
print("\n" + "-" * 60)
print("Section 4: Automatic Group Support via repetition")
print("-" * 60)

print("""
DatasetConfigs uses repetition to keep measurements of each specimen together.
Works with KFold, ShuffleSplit, StratifiedKFold, etc.

How it works:
  1. Define repetition column once in DatasetConfigs
  2. Use a splitter that supports repetition groups
  3. Use group_by for additional grouping columns
""")

# KFold with repetition - automatic group awareness

result_auto = nirs4all.run(
    engine="dag-ml",
    pipeline=[
        "fold_sample_id",

        # KFold automatically respects repetition groups!
        KFold(n_splits=3, shuffle=True, random_state=42),

        "fold_sample_id",
        {"model": RandomForestClassifier(n_estimators=50, random_state=42)},
    ],
    dataset=DatasetConfigs(dataset_path, repetition="sample_id"),
    name="AutoGroup_KFold",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nKFold + repetition CV balanced accuracy {result_auto.cv_best_score:.1%}")

# =============================================================================
# Section 5: ShuffleSplit with repetition
# =============================================================================
print("\n" + "-" * 60)
print("Section 5: ShuffleSplit with repetition")
print("-" * 60)

print("""
ShuffleSplit explicitly ignores groups in sklearn.
With repetition defined, nirs4all automatically makes it group-aware!
A row may be held out more than once. For hard predictions, each row
contributes one class vote result to the validation score.
""")


result_shuffle_group = nirs4all.run(
    engine="dag-ml",
    pipeline=[
        ShuffleSplit(n_splits=5, test_size=0.25, random_state=42),

        "fold_chart",
        {"model": RandomForestClassifier(n_estimators=50, random_state=42)},
    ],
    dataset=DatasetConfigs(dataset_path, repetition="sample_id"),
    name="AutoGroup_Shuffle",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nShuffleSplit + repetition CV balanced accuracy {result_shuffle_group.cv_best_score:.1%}")

# =============================================================================
# Section 6: StratifiedKFold with repetition
# =============================================================================
print("\n" + "-" * 60)
print("Section 6: StratifiedKFold with repetition")
print("-" * 60)

print("""
Combine stratification with group awareness using repetition.
Use y_aggregation to specify how to aggregate targets within groups.
""")


result_strat_auto = nirs4all.run(
    engine="dag-ml",
    pipeline=[
        {"split": StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
         "y_aggregation": "mode"},  # Use mode for classification targets

        "fold_chart",
        {"model": RandomForestClassifier(n_estimators=50, random_state=42)},
    ],
    dataset=DatasetConfigs(dataset_path, repetition="sample_id"),
    name="AutoGroup_Stratified",
    verbose=1,
    save_charts=args.plots or args.show,
    plots_visible=args.show
)

print(f"\nStratifiedKFold + repetition CV balanced accuracy {result_strat_auto.cv_best_score:.1%}")

# =============================================================================
# Section 7: Comparison Without vs With Group Splitting
# =============================================================================
print("\n" + "-" * 60)
print("Section 7: Comparison - No Groups vs With Groups")
print("-" * 60)

print("""
Comparing performance WITH and WITHOUT group-aware splitting.
Without group splitting: often overly optimistic!
""")

# WITHOUT group splitting (leakage possible)

result_no_group = nirs4all.run(
    engine="dag-ml",
    pipeline=[
        StandardNormalVariate(),
        KFold(n_splits=3, shuffle=True, random_state=42),  # No group awareness
        {"model": RandomForestClassifier(n_estimators=50, random_state=42)},
    ],
    dataset=dataset_path,
    name="NoGroup",
    verbose=0
)

# WITH group splitting via repetition

result_with_group = nirs4all.run(
    engine="dag-ml",
    pipeline=[
        StandardNormalVariate(),
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": RandomForestClassifier(n_estimators=50, random_state=42)},
    ],
    dataset=DatasetConfigs(dataset_path, repetition="sample_id"),
    name="WithGroup",
    verbose=0
)

# Compare the held-out folds. Both final models can see the same training
# rows during refit, so their test scores cannot diagnose leakage in CV.
print("\nCV balanced accuracy")
print(f"   Without group splitting  {result_no_group.cv_best_score:.1%}")
print(f"   With group splitting     {result_with_group.cv_best_score:.1%}")

if result_no_group.cv_best_score > result_with_group.cv_best_score:
    print("Sharing specimens across folds may inflate the ungrouped score.")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
Group Splitting Methods:

  RECOMMENDED: Use repetition in DatasetConfigs (group by specimen):
    DatasetConfigs("path", repetition="sample_id")
    # These splitters respect the repetition groups:
    KFold(n_splits=3)
    ShuffleSplit(n_splits=5)
    StratifiedKFold(n_splits=3)

  NATIVE GROUP SPLITTERS (still work with explicit "group" parameter):
    {"split": GroupKFold(n_splits=3), "group": "sample_id"}
    {"split": StratifiedGroupKFold(n_splits=3), "group": "sample_id"}

  ADDITIONAL GROUPING (combine with repetition):
    {"split": KFold(n_splits=3), "group_by": ["Year", "Location"]}
    # Groups by (sample_id, Year, Location) tuples

  OPT-OUT of repetition grouping:
    {"split": KFold(n_splits=3), "ignore_repetition": True}

y_aggregation Options (for stratified splitters):
  "mode"   - Most common value (classification)
  "mean"   - Average value (regression)

When to Use Group Splitting:
  ✓ Repeated measurements per sample
  ✓ Multiple spectra per individual
  ✓ Technical replicates
  ✓ Batch effects by sample source

Visualization:
  "fold_sample_id" - Visualize samples by sample_id column
  "fold_chart"     - Visualize train/test split

Next: U03_sample_filtering.py - Filter samples in pipeline
""")

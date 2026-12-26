"""
D03 - Repetition Transform: Handling Repeated Measurements
===========================================================

rep_to_sources and rep_to_pp reshape repeated scans into one row per material.

This tutorial covers:

* The repeated measurements problem
* rep_to_sources: one source per scan
* One model per scan, with a branch by source
* rep_to_pp: one view per scan
* How to choose

Prerequisites
-------------
- 01_branching/D04_merge_sources for multi-source concepts

Next Steps
----------
See 06_internals/D01_session_workflow for session management.

Duration: ~1 minute
Difficulty: ★★★★☆
"""

# Standard library imports
import argparse

# Third-party imports
import numpy as np
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

# NIRS4All imports
import nirs4all
from nirs4all.data.dataset import SpectroDataset

# Parse command-line arguments
parser = argparse.ArgumentParser(description='D03 Repetition Transform Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: The Repeated Measurements Problem
# =============================================================================
print("\n" + "=" * 60)
print("D03 - Repetition Transform: Handling Repeated Measurements")
print("=" * 60)

print("""
30 materials are scanned 3 times each. The dataset has 90 rows, one per scan.
The metadata column Sample_ID says which rows are the same material.

The scans of one material must stay in the same fold. The two keywords of this
example do it by making one row per material, before the splitter.
""")

N_MATERIALS, N_SCANS, N_WAVELENGTHS = 30, 3, 100
rng = np.random.default_rng(42)
spectra = np.cumsum(rng.normal(size=(N_MATERIALS, N_WAVELENGTHS)), axis=1) + 50
targets = spectra[:, 30] - spectra[:, 60]
scans = np.repeat(spectra, N_SCANS, axis=0) + rng.normal(scale=0.1, size=(N_MATERIALS * N_SCANS, N_WAVELENGTHS))
sample_ids = np.repeat(np.arange(N_MATERIALS), N_SCANS)


def make_dataset() -> SpectroDataset:
    """Build the dataset with 24 materials to train and 6 to test."""
    dataset = SpectroDataset("three_scans_per_material")
    n_train = 24 * N_SCANS
    dataset.add_samples(scans[:n_train], {"partition": "train"})
    dataset.add_samples(scans[n_train:], {"partition": "test"})
    dataset.add_metadata(sample_ids.reshape(-1, 1), headers=["Sample_ID"])
    dataset.add_targets(np.repeat(targets, N_SCANS).reshape(-1, 1))
    return dataset


def run(title: str, pipeline: list) -> None:
    """Run a pipeline and print its scores."""
    result = nirs4all.run(pipeline, make_dataset(), save_artifacts=False, verbose=0, plots_visible=args.show)
    test_rows = len(result.best["y_pred"])
    print(f"{title}: validation RMSE = {result.best_score:.3f}, {test_rows} predictions in the best entry")


splitter = KFold(n_splits=3, shuffle=True, random_state=42)

# =============================================================================
# Section 2: rep_to_sources - One Source per Scan
# =============================================================================
print("\n" + "-" * 60)
print("Example 2: rep_to_sources - One Source per Scan")
print("-" * 60)

print("""
Before: 1 source of 90 rows x 100 wavelengths
After:  3 sources of 30 rows x 100 wavelengths, named rep_0, rep_1 and rep_2
""")

rep_to_sources = {"rep_to_sources": {
    "column": "Sample_ID",
    "expected_reps": N_SCANS,
    "on_unequal": "error",       # or "pad", "drop", "truncate"
    "source_names": "rep_{i}",
}}

run("rep_to_sources", [rep_to_sources, splitter, {"model": PLSRegression(n_components=5)}])

# =============================================================================
# Section 3: One Model per Scan
# =============================================================================
print("\n" + "-" * 60)
print("Example 3: One Model per Scan")
print("-" * 60)

print("""
A branch by source runs the same steps on each scan and fits one model for each.
The merge gives the mean of the three predictions.
The preprocessing also sees one scan at a time without the branch.
""")

run("branch by source", [
    rep_to_sources,
    splitter,
    {"branch": {"by_source": True, "steps": [roles.SNV(), {"model": PLSRegression(n_components=5)}]}},
    {"merge": "mean"},
])

# =============================================================================
# Section 4: rep_to_pp - One View per Scan
# =============================================================================
print("\n" + "-" * 60)
print("Example 4: rep_to_pp - One View per Scan")
print("-" * 60)

print("""
Before: 1 source of 90 rows x 100 wavelengths
After:  1 source of 30 rows x 3 views x 100 wavelengths

The scans are not averaged. A flat model such as PLS reads the views side by side.
""")

run("rep_to_pp", [
    {"rep_to_pp": {"column": "Sample_ID", "expected_reps": N_SCANS}},
    splitter,
    {"model": PLSRegression(n_components=5)},
])

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
Which one to use:
  - Keep one row per scan and one reported prediction per material:
    declare DatasetConfigs(..., repetition="Sample_ID"). No reshape is needed.
  - Compare the scans, with one model for each: rep_to_sources, then a branch by source.
  - One model reads all the scans of a material: rep_to_sources.
  - A model reads several views of one material: rep_to_pp.

Put the reshape before the splitter, because it changes the rows.

Next: 06_internals/D01_session_workflow.py - Session management
""")

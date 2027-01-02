"""
D04 - Merge Sources: Multi-Source Data Handling
================================================

A dataset can hold several sources, such as NIR and Raman spectra, or the spectra of
two instruments. A ``by_source`` branch prepares each source apart, and a merge joins them.

This tutorial covers:

* A model on the joined sources
* One preprocessing for each source
* The selection of features in one source
* The comparison of models on the joined sources

Syntax:
  - Branch by source: {"branch": {"by_source": True, "steps": {...}}}
  - Merge sources: {"merge": {"sources": "concat"}}

Prerequisites
-------------
- D03_merge_basics for understanding merge operations

Next Steps
----------
See D05_meta_stacking for advanced stacking patterns.

Duration: ~2 minutes
Difficulty: ★★★★☆
"""

# Standard library imports
import argparse

from n4m import roles
from n4m.roles import FirstDerivative

# Third-party imports
from sklearn.cross_decomposition import PLSRegression
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import StandardScaler

# NIRS4All imports
import nirs4all

# Parse command-line arguments
parser = argparse.ArgumentParser(description='D04 Merge Sources Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Introduction
# =============================================================================
print("\n" + "=" * 60)
print("D04 - Merge Sources: Multi-Source Data Handling")
print("=" * 60)

print("""
Each sample of the dataset `sample_data/multi.yaml` has three spectra, one for each source.
The sources are named source_0, source_1 and source_2, in the order of the files.

    {"branch": {"by_source": True, "steps": {...}}}  - Steps for each source
    {"merge": {"sources": "concat"}}                 - Join the prepared sources
""")


def train(name, *steps):
    """Train a recipe on the three sources, and print its validation score."""
    result = nirs4all.run(
        pipeline=[ShuffleSplit(n_splits=3, test_size=0.2, random_state=42), *steps],
        dataset="sample_data/multi.yaml",
        name=name,
        verbose=0,
        save_artifacts=False,  # This example reads the scores and the predictions of the open result only
        save_charts=args.plots or args.show,
        plots_visible=args.show,
    )
    print(f"{name}: RMSECV {result.best.score('cv.rmse'):.4f}, test RMSE {result.best.score('test.rmse'):.4f}")
    return result


# =============================================================================
# Section 1: One Model on the Joined Sources
# =============================================================================
print("\n" + "-" * 60)
print("Example 1: One Model on the Joined Sources")
print("-" * 60)

print("""
Without a branch, the model reads the columns of the three sources side by side.
""")

train("joined", PLSRegression(n_components=5))

# =============================================================================
# Section 2: One Preprocessing for Each Source
# =============================================================================
print("\n" + "-" * 60)
print("Example 2: One Preprocessing for Each Source")
print("-" * 60)

print("""
`steps` names every source of the dataset. A source without preprocessing has a scaler here.
""")

by_source = {"branch": {"by_source": True, "steps": {
    "source_0": [roles.SNV(), roles.SavitzkyGolay(window_length=11, polyorder=2, mode="interp"), FirstDerivative()],
    "source_1": [roles.MSC(), FirstDerivative()],
    "source_2": [StandardScaler()],
}}}
join = {"merge": {"sources": "concat"}}

train("prepared_apart", by_source, join, PLSRegression(n_components=5))

# =============================================================================
# Section 3: Select Features in One Source
# =============================================================================
print("\n" + "-" * 60)
print("Example 3: Select Features in One Source")
print("-" * 60)

print("""
A branch can keep fewer columns of its source. The merge joins what is left.
""")

selected = {"branch": {"by_source": True, "steps": {
    "source_0": [roles.SNV(), VarianceThreshold(threshold=0.01)],  # Remove low-variance wavelengths
    "source_1": [StandardScaler()],
    "source_2": [StandardScaler()],
}}}

train("selected_features", selected, join, PLSRegression(n_components=5))

# =============================================================================
# Section 4: Compare Models on the Joined Sources
# =============================================================================
print("\n" + "-" * 60)
print("Example 4: Compare Models on the Joined Sources")
print("-" * 60)

print("""
After the merge, a branch that copies the samples compares several models.
""")

result = train("compared_models", by_source, join, {"branch": {
    "pls": [PLSRegression(n_components=5)],
    "pls_more": [PLSRegression(n_components=10)],
}})
for model in result.models.top(2):
    print(f"  {model.branch}: RMSECV {model.score('cv.rmse'):.4f}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
What we learned:
1. A by_source branch gives each source its own steps, and names every source
2. {"merge": {"sources": "concat"}} joins the prepared sources side by side
3. Steps, branches and models after the merge read the joined features

Use cases:
- Two spectrometers, such as NIR and Raman
- A portable and a benchtop instrument
- Spectra and laboratory values

Next: D05_meta_stacking.py - Advanced stacking patterns with MetaModel
""")

if args.show:
    import matplotlib.pyplot as plt
    plt.show()

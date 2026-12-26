"""
U02 - Feature Augmentation: Several Views of Each Spectrum
===========================================================

Give one model the spectrum, its SNV and its derivative side by side.

This tutorial covers:

* The step ``feature_augmentation``: one model that reads several views
* The option ``action``: which views a second step reads
* A search of the best views with ``_or_`` and ``pick``

Prerequisites
-------------
Complete :ref:`U01_preprocessing_basics` first.

Next Steps
----------
See :ref:`U03_sample_augmentation` for data augmentation.

Duration: ~2 minutes
Difficulty: ★★★☆☆
"""

import argparse

from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.visualization import chart, show_figures

parser = argparse.ArgumentParser(description="U02 Feature Augmentation Example")
parser.add_argument("--plots", action="store_true", help="Generate plots")
parser.add_argument("--show", action="store_true", help="Display plots interactively")
args = parser.parse_args()

BANDS = 2151
derivative = roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1)


def train(*steps):
    """Train the steps and a PLS on the same folds."""
    pipeline = [KFold(5, shuffle=True, random_state=1), *steps, PLSRegression(n_components=10)]
    return nirs4all.run(pipeline, "sample_data/regression.yaml", random_state=1, verbose=0, save_artifacts=False)


# =============================================================================
# Section 1: Several views of each spectrum
# =============================================================================
print("\n" + "=" * 60)
print("U02 - Feature Augmentation")
print("=" * 60)
print("""
A model can read several views of a spectrum: the spectrum itself, its SNV, its derivative.
`feature_augmentation` puts them side by side in one long row. It makes one model, not one
model for each view.
""")

recipes = {
    "The spectrum": [],
    "Its SNV": [roles.SNV()],
    "Its derivative": [derivative],
    "The three views": [{"feature_augmentation": [roles.SNV(), derivative]}],
}
for name, steps in recipes.items():
    result = train(*steps)
    print(f"   {name:<16} validation RMSE {result.cv_best_score:6.2f}   {result.best['n_features'] // BANDS} view(s)")

# =============================================================================
# Section 2: A second augmentation, and its action
# =============================================================================
print("\n" + "-" * 60)
print("The option `action`")
print("-" * 60)
print("""
In a recipe with two augmentations, `action` says which views the second one reads:

   action    Each operator reads   The next steps change
   add       every view            every view               (default)
   extend    the first view        every view
   replace   every view            the new views only

The earlier views always reach the model. Here the first step makes two views, the spectrum
and its SNV, and the second step has one operator, the derivative:
""")

for action in ("extend", "add", "replace"):
    result = train({"feature_augmentation": [roles.SNV()]}, {"feature_augmentation": [derivative], "action": action})
    print(f"   {action:<8} {result.best['n_features'] // BANDS} views   validation RMSE {result.cv_best_score:6.2f}")

print("""
With `extend`, the derivative reads the spectrum only: three views. With `add` and `replace`
it reads the spectrum and its SNV: four views.
""")

# =============================================================================
# Section 3: Search the views
# =============================================================================
print("-" * 60)
print("Search the best pair of views")
print("-" * 60)

search = train({"feature_augmentation": {"_or_": [roles.SNV(), roles.MSC(), roles.Detrend(), derivative], "pick": 2}})
print("\nSix pairs of four operators, beside the spectrum:")
for row in search.top(3):
    print(f"   {row['preprocessings']:<28} validation RMSE {row['val_score']:.2f}   R2 {row['scores']['val']['r2']:.2f}")

best = search.best
print(f"\nThe final model reads: {best['preprocessings']}")
print(f"   test RMSE {best['test_score']:.2f} on {best['n_samples']} rows, R2 {best['scores']['test']['r2']:.2f}")

if args.plots or args.show:
    picture = chart("score_heatmap", search, x="model", y="steps", scope="cv")
    if args.plots:
        print(f"\nChart: {picture.save('feature_views.svg')}")
    if args.show:
        show_figures(picture.figure())

print("""
What we learned:
1. feature_augmentation puts several views in one row, for one model
2. More views do not always help: compare them in cross-validation
3. {"_or_": [...], "pick": 2} tries each pair of views, and keeps the best

To keep the new views without the spectrum itself, use `concat_transform` with the same list.

Next: U03_sample_augmentation.py - More training rows
""")

"""
U03 - Basic Classification: NIRS Classification with Multiple Models
=====================================================================

Classification pipeline with Random Forest, XGBoost, and confusion matrix visualization.

This tutorial covers:

* Setting up a classification pipeline
* Using multiple classifiers (Random Forest, XGBoost)
* Confusion matrix visualization
* Classification metrics (accuracy, balanced accuracy)

Prerequisites
-------------
Complete :ref:`U02_basic_regression` first.

Next Steps
----------
See :ref:`U04_visualization` for advanced visualization techniques.

Duration: ~2 minutes
Difficulty: ★★☆☆☆
"""

# Standard library imports
import argparse

import matplotlib.pyplot as plt
from n4m import roles

# Third-party imports
from sklearn.discriminant_analysis import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ShuffleSplit

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

# NIRS4All imports
from n4m.roles import FirstDerivative, Haar

import nirs4all

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U03 Basic Classification Example')
parser.add_argument('--plots', action='store_true', help='Save plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Build Classification Pipeline
# =============================================================================
print("\n" + "=" * 60)
print("U03 - Basic Classification Pipeline")
print("=" * 60)

# Build the pipeline
pipeline = [
    # Visualize target distribution
    "y_chart",

    # Feature augmentation with preprocessing options
    {
        "feature_augmentation": [
            FirstDerivative,
            roles.SNV,
            Haar,
            roles.MSC
        ]
    },

    # Feature scaling
    StandardScaler(),

    # Cross-validation
    ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),

    # Visualization of fold distribution
    "fold_chart",

]

classifiers = [
    {
        "model": RandomForestClassifier(
            n_estimators=50,
            max_depth=8,
            random_state=42,
            verbose=0
        ),
        "name": "RandomForest"
    },
]

# Add XGBoost if available
if HAS_XGBOOST:
    classifiers.append({
        "model": XGBClassifier(n_estimators=20, max_depth=5, verbosity=0, random_state=42),
        "name": "XGBoost"
    })
    print("   ✓ XGBoost is available")
else:
    print("   ⚠ XGBoost not installed - using Random Forest only")

pipeline.append({"_or_": classifiers})

print("\n📋 Classification Pipeline:")
print("   • Feature augmentation with 4 preprocessing options")
print("   • StandardScaler for feature normalization")
print("   • 3-fold ShuffleSplit cross-validation")
print(f"   • {2 if HAS_XGBOOST else 1} classifier(s)")

# =============================================================================
# Section 2: Train the Pipeline
# =============================================================================
print("\n" + "-" * 60)
print("Training Pipeline")
print("-" * 60)

result = nirs4all.run(
    pipeline=pipeline,
    dataset="sample_data/binary.yaml",
    name="BasicClassification",
    verbose=1,
    save_artifacts=True,
    save_charts=args.plots or args.show,
    plots_visible=args.show,
    random_state=42
)

print("\n📊 Training complete!")
print(f"   Compared models: {len(result.models)}")

# =============================================================================
# Section 3: Display Results
# =============================================================================
print("\n" + "-" * 60)
print("Top 5 Models by Balanced Accuracy")
print("-" * 60)

for i, model in enumerate(result.models.top(5, by="cv.balanced_accuracy"), 1):
    print(f"{i}. {model.name}")
    print(f"   accuracy: {model.score('cv.accuracy'):.4f} | balanced accuracy: {model.score('cv.balanced_accuracy'):.4f}")
    print(f"   Preprocessing: {model.preprocessings}")

# =============================================================================
# Section 4: Visualize Results
# =============================================================================
print("\n" + "-" * 60)
print("Creating Visualizations")
print("-" * 60)

charts = {
    "confusion_matrix": result.models.chart("confusion_matrix", n=4, partition="cv"),
    "models_and_steps": result.models.chart("score_heatmap", x="name", y="preprocessings"),
    "f1": result.models.chart("score_distribution", score="cv.f1", folds=True),
}
for name, drawn in charts.items():
    if args.plots:
        drawn.save(f"workspace/figures/U03_{name}.svg")  # Core draws SVG and PNG
    if args.show:
        drawn.figure()  # The same numbers in a matplotlib window
print(f"   ✓ Created {', '.join(charts)}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
What we learned:
1. Classification pipeline setup with sklearn classifiers
2. Feature augmentation for preprocessing exploration
3. Classification metrics: accuracy, balanced accuracy
4. Confusion matrix visualization

Key classification metrics:
  accuracy         - Overall correct predictions
  balanced_accuracy - Average of the recall of the classes (for classes of different sizes)

Key visualization:
  result.models.chart("confusion_matrix", n=4)  - Confusion matrices of the four best models

Dataset formats supported:
  - Folder path: auto-detects X/Y files
  - Dict with explicit paths and params
  - Tuple: (X, y) numpy arrays

Next: U04_visualization.py - Advanced visualization techniques
""")

if args.show:
    plt.show()

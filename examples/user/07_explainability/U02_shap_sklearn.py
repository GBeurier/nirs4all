"""
U02 - SHAP with sklearn Wrapper: Advanced Analysis
===================================================

Use SHAP with NIRSPipeline for advanced model analysis.

This tutorial covers:

* SHAP with NIRSPipeline wrapper
* An explainer of the package shap
* Feature importance extraction
* Integration with sklearn tools

Prerequisites
-------------
Complete :ref:`U01_shap_basics` first.
Requires: pip install shap

Next Steps
----------
See :ref:`U03_feature_selection` for wavelength selection.

Duration: ~5 minutes
Difficulty: ★★★☆☆
"""

# Standard library imports
import argparse

# Third-party imports
import numpy as np
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.sklearn import NIRSPipeline

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U02 SHAP sklearn Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Why SHAP with sklearn Wrapper?
# =============================================================================
print("\n" + "=" * 60)
print("U02 - SHAP with sklearn Wrapper")
print("=" * 60)

print("""
Using SHAP with NIRSPipeline gives you:

  🔧 DIRECT SHAP INTEGRATION
     - Use standard SHAP explainers
     - Custom analysis workflows

  📊 FLEXIBILITY
     - Custom background samples
     - Fine-grained control

  📈 ADVANCED ANALYSIS
     - Feature importance ranking
     - Interaction effects
     - Custom visualizations
""")

# =============================================================================
# Section 2: Check SHAP Installation
# =============================================================================
print("\n" + "-" * 60)
print("Section 2: Check SHAP Installation")
print("-" * 60)

try:
    import shap
    SHAP_AVAILABLE = True
    print("✓ SHAP is installed")
except ImportError:
    SHAP_AVAILABLE = False
    print("✗ SHAP not installed")
    print("  Install with: pip install shap")
    print("  Continuing with limited examples...")

# =============================================================================
# Section 3: Train and Wrap Model
# =============================================================================
print("\n" + "-" * 60)
print("Section 3: Train and Wrap Model")
print("-" * 60)

# Train a model

result = nirs4all.run(
    pipeline=[
        roles.SNV(),
        MinMaxScaler(),
        ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
        {"model": PLSRegression(n_components=10)}
    ],
    dataset="sample_data/regression.yaml",
    name="shap_sklearn",
    verbose=1,
    save_artifacts=True,
    plots_visible=False
)

print("\nTraining complete!")
print(f"  RMSE: {result.best.score('test.rmse'):.4f}")
r2_val = result.best.score("test.r2")
print(f"  R²: {r2_val:.4f}" if not np.isnan(r2_val) else "  R²: (see test metrics)")

# Wrap for sklearn
pipe = NIRSPipeline.from_result(result)
print(f"\n✓ NIRSPipeline created: {pipe.model_name}")

# =============================================================================
# Section 4: Get Data for SHAP
# =============================================================================
print("\n" + "-" * 60)
print("Section 4: Prepare Data for SHAP")
print("-" * 60)

# Load dataset
dataset = DatasetConfigs("sample_data/regression.yaml")
X: np.ndarray = np.empty(0)
y: np.ndarray = np.empty(0)
for config, name in dataset.configs:
    ds = dataset.get_dataset(config, name)
    X_data = ds.x({})
    assert isinstance(X_data, np.ndarray)
    X = X_data
    y = ds.y({})
    break

print(f"Data shape: X={X.shape}, y={y.shape}")

# Define background and test samples
background = X[:50]  # Background samples for SHAP
test_samples = X[50:60]  # Samples to explain

print(f"Background samples: {background.shape}")
print(f"Test samples: {test_samples.shape}")

# =============================================================================
# Section 5: SHAP with KernelExplainer
# =============================================================================
print("\n" + "-" * 60)
print("Section 5: SHAP with KernelExplainer")
print("-" * 60)

if SHAP_AVAILABLE:
    print("""
    KernelExplainer works with any model.
    It uses the NIRSPipeline's predict function.
    """)

    # Create Kernel SHAP explainer
    print("Creating SHAP explainer...")

    # Use kmeans for background summary (faster)
    background_summary = shap.kmeans(background, 10)

    explainer = shap.KernelExplainer(
        pipe.predict,  # Use wrapper's predict
        background_summary
    )

    # With only 100 masks, some of the 2,151 bands have identical mask columns.
    # Use a larger, reproducible sample and check additivity before ranking bands.
    print("Computing SHAP values...")
    np.random.seed(0)
    shap_values = explainer.shap_values(test_samples, nsamples=512)
    np.testing.assert_allclose(
        explainer.expected_value + shap_values.sum(axis=1),
        pipe.predict(test_samples).reshape(-1),
        rtol=1e-8,
        atol=1e-8,
        equal_nan=False,
        err_msg="Kernel SHAP values do not reconstruct the predictions. Increase nsamples or group the bands.",
    )

    print(f"SHAP values shape: {shap_values.shape}")

    # Feature importance
    feature_importance = np.mean(np.abs(shap_values), axis=0)
    print("\nTop 10 features by estimated mean absolute SHAP value:")
    top_indices = np.argsort(feature_importance)[-10:][::-1]
    for i, idx in enumerate(top_indices, 1):
        print(f"  {i}. Feature {idx}: {feature_importance[idx]:.4f}")
else:
    print("SHAP not available - skipping example")

# =============================================================================
# Section 6: Feature Importance Summary
# =============================================================================
print("\n" + "-" * 60)
print("Section 6: Feature Importance Summary")
print("-" * 60)

if SHAP_AVAILABLE:
    print("""
    Extract overall feature importance from SHAP values.
    """)

    # Average the band importances in each region, including the last partial bin.
    n_features = len(feature_importance)
    bin_size = 20
    region_importances = []
    for start in range(0, n_features, bin_size):
        end = min(start + bin_size, n_features)
        region_importances.append((start, end, np.mean(feature_importance[start:end])))

    print(f"\nSpectral region importance (bin_size={bin_size}, end excluded):")
    for start, end, region_importance in region_importances[:5]:
        print(f"  Region {start}-{end}: {region_importance:.4f}")

    best_region = max(region_importances, key=lambda x: x[2])
    print(f"\nHighest estimated importance by region: {best_region[0]}-{best_region[1]}")
else:
    print("SHAP not available - skipping example")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
SHAP with sklearn Wrapper:

  1. TRAIN AND WRAP:
     result = nirs4all.run(pipeline=..., dataset=...)
     pipe = NIRSPipeline.from_result(result)

  2. KERNEL EXPLAINER (any model):
     background = shap.kmeans(X, 10)
     explainer = shap.KernelExplainer(pipe.predict, background)
     np.random.seed(0)
     shap_values = explainer.shap_values(X_test, nsamples=512)

  3. FEATURE IMPORTANCE:
     importance = np.mean(np.abs(shap_values), axis=0)
     top_features = np.argsort(importance)[-10:][::-1]

Tips:
  - Use shap.kmeans() for efficient background
  - Rankings depend on the sampled masks. Check several seeds and larger budgets before interpreting individual bands.
  - nirs4all.explain(result, X) is faster and needs no wrapper, see U01_shap_basics.py

Next: U03_feature_selection.py - Wavelength selection methods
""")

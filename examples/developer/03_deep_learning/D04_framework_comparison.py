"""
D04 - Framework Comparison: TensorFlow vs PyTorch vs JAX
=========================================================

Compare deep learning frameworks in nirs4all for performance,
accuracy, and use case suitability.

This tutorial covers:

* Same architecture across frameworks
* Performance benchmarking
* Framework selection guidelines

Prerequisites
-------------
- D01_pytorch_models, D02_jax_models, D03_tensorflow_models

Next Steps
----------
See 04_transfer_learning/D01_transfer_basics for calibration transfer.

Duration: ~5 minutes
Difficulty: ★★★★☆
"""

# Standard library imports
import argparse
import time
from contextlib import suppress

from n4m import roles

# Third-party imports
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all.utils.backend import is_available

# Parse command-line arguments
parser = argparse.ArgumentParser(description='D04 Framework Comparison Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Introduction
# =============================================================================
print("\n" + "=" * 60)
print("D04 - Framework Comparison: TF vs PyTorch vs JAX")
print("=" * 60)

print("""
nirs4all supports three deep learning backends:

  TensorFlow/Keras: Production-ready, extensive ecosystem
  PyTorch:          Research-friendly, dynamic graphs
  JAX/Flax:         High-performance, functional style

Let's compare them on the same task.
""")

# =============================================================================
# Check Framework Availability
# =============================================================================
print("\n" + "-" * 60)
print("Framework Availability Check")
print("-" * 60)

if is_available("torch"):
    import torch
    # CUDA-enabled PyTorch imports Triton lazily when the first optimizer is
    # created.  Load it before TensorFlow initializes its native runtime: some
    # TF/PyTorch/Triton combinations otherwise segfault during that late import.
    with suppress(ImportError):
        import triton  # noqa: F401
    print(f"✓ PyTorch {torch.__version__}")
else:
    print("✗ PyTorch not available")

if is_available("tensorflow"):
    import tensorflow as tf
    print(f"✓ TensorFlow {tf.__version__}")
else:
    print("✗ TensorFlow not available")

if is_available("jax"):
    import jax
    print(f"✓ JAX {jax.__version__}")
else:
    print("✗ JAX not available")

# =============================================================================
# Section 1: nicon Across Frameworks
# =============================================================================
print("\n" + "-" * 60)
print("Example 1: nicon Architecture Across Frameworks")
print("-" * 60)

print("""
nirs4all provides nicon in all three frameworks:

    from nirs4all.operators.models.tensorflow.nicon import nicon  # TensorFlow
    from nirs4all.operators.models.pytorch.nicon import nicon     # PyTorch
    from nirs4all.operators.models.jax.nicon import nicon         # JAX

Same architecture, different implementations.
""")

results = {}
timings = {}

# Baseline: PLS
print("\n📊 Running PLS baseline...")
t0 = time.time()
result_pls = nirs4all.run(
    pipeline=[
        ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
        roles.SNV(),
        MinMaxScaler(),
        {'y_processing': MinMaxScaler()},
        PLSRegression(n_components=10),
    ],
    dataset="sample_data/regression.yaml",
    name="PLS_Baseline",
    verbose=0,
    plots_visible=False
)
timings['pls'] = time.time() - t0
results['pls'] = result_pls.best.score("cv.rmse")
print(f"  PLS: Validation RMSE={results['pls']:.4f}, Time={timings['pls']:.1f}s")

# =============================================================================
# Section 2: TensorFlow nicon
# =============================================================================
print("\n" + "-" * 60)
print("Example 2: TensorFlow nicon")
print("-" * 60)

if is_available("tensorflow"):
    from nirs4all.operators.models.tensorflow.nicon import nicon as nicon_tf

    print("Running TensorFlow nicon...")
    t0 = time.time()
    result_tf = nirs4all.run(
        pipeline=[
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            roles.SNV(),
            MinMaxScaler(),
            {'y_processing': MinMaxScaler()},
            {
                'model': nicon_tf,
                'train_params': {'epochs': 100, 'verbose': 0}
            },
        ],
        dataset="sample_data/regression.yaml",
        name="nicon_TensorFlow",
        verbose=0,
        plots_visible=False
    )
    timings['tensorflow'] = time.time() - t0
    results['tensorflow'] = result_tf.best.score("cv.rmse")
    print(f"  TensorFlow: Validation RMSE={results['tensorflow']:.4f}, Time={timings['tensorflow']:.1f}s")
else:
    print("  TensorFlow not available, skipping")

# =============================================================================
# Section 3: PyTorch nicon
# =============================================================================
print("\n" + "-" * 60)
print("Example 3: PyTorch nicon")
print("-" * 60)

if is_available("torch"):
    from nirs4all.operators.models.pytorch.nicon import nicon as nicon_pt

    print("Running PyTorch nicon...")
    t0 = time.time()
    result_pt = nirs4all.run(
        pipeline=[
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            roles.SNV(),
            MinMaxScaler(),
            {'y_processing': MinMaxScaler()},
            {
                'model': nicon_pt,
                'train_params': {'epochs': 100, 'verbose': 0}
            },
        ],
        dataset="sample_data/regression.yaml",
        name="nicon_PyTorch",
        verbose=0,
        plots_visible=False
    )
    timings['pytorch'] = time.time() - t0
    results['pytorch'] = result_pt.best.score("cv.rmse")
    print(f"  PyTorch: Validation RMSE={results['pytorch']:.4f}, Time={timings['pytorch']:.1f}s")
else:
    print("  PyTorch not available, skipping")

# =============================================================================
# Section 4: JAX nicon
# =============================================================================
print("\n" + "-" * 60)
print("Example 4: JAX nicon")
print("-" * 60)

if is_available("jax"):
    from nirs4all.operators.models.jax.nicon import nicon as nicon_jax

    print("Running JAX nicon...")
    t0 = time.time()
    result_jax = nirs4all.run(
        pipeline=[
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            roles.SNV(),
            MinMaxScaler(),
            {'y_processing': MinMaxScaler()},
            {
                'model': nicon_jax,
                'train_params': {'epochs': 100, 'verbose': 0}
            },
        ],
        dataset="sample_data/regression.yaml",
        name="nicon_JAX",
        verbose=0,
        plots_visible=False
    )
    timings['jax'] = time.time() - t0
    results['jax'] = result_jax.best.score("cv.rmse")
    print(f"  JAX: Validation RMSE={results['jax']:.4f}, Time={timings['jax']:.1f}s")
else:
    print("  JAX not available, skipping")

# =============================================================================
# Section 5: Results Comparison
# =============================================================================
print("\n" + "-" * 60)
print("Example 5: Results Comparison")
print("-" * 60)

print("\n📊 Performance Summary (validation RMSE, the lower the better):")
print("-" * 40)
print(f"{'Framework':<15} {'Score':<10} {'Time (s)':<10}")
print("-" * 40)
for fw in ['pls', 'tensorflow', 'pytorch', 'jax']:
    if fw in results:
        print(f"{fw:<15} {results[fw]:<10.4f} {timings[fw]:<10.1f}")
print("-" * 40)

# Find best
if results:
    best_fw = min(results, key=lambda k: results[k])
    print(f"\n🏆 Best Score: {best_fw} ({results[best_fw]:.4f})")

    fastest_fw = min(timings, key=lambda k: timings[k])
    print(f"⚡ Fastest: {fastest_fw} ({timings[fastest_fw]:.1f}s)")

# =============================================================================
# Section 6: Framework Selection Guidelines
# =============================================================================
print("\n" + "-" * 60)
print("Example 6: Framework Selection Guidelines")
print("-" * 60)

print("""
📋 Framework Selection Guide:

┌────────────────┬─────────────────────────────────────────┐
│ TensorFlow     │ • Production deployment                 │
│                │ • TensorFlow Serving / TF Lite          │
│                │ • Large pre-trained model ecosystem     │
│                │ • Keras high-level API                  │
├────────────────┼─────────────────────────────────────────┤
│ PyTorch        │ • Research and prototyping              │
│                │ • Dynamic computation graphs            │
│                │ • Easier debugging (Python-native)      │
│                │ • Strong academic community             │
├────────────────┼─────────────────────────────────────────┤
│ JAX            │ • Maximum performance (JIT)             │
│                │ • TPU access                            │
│                │ • Functional programming style          │
│                │ • Custom research operators             │
└────────────────┴─────────────────────────────────────────┘
""")

# =============================================================================
# Section 7: Practical Recommendations
# =============================================================================
print("\n" + "-" * 60)
print("Example 7: Practical Recommendations")
print("-" * 60)

print("""
🎯 For NIRS applications:

1. Start with PLS
   - Fast, interpretable, often competitive
   - Use as baseline for all comparisons

2. Small datasets (< 500 samples)
   - PLS or Ridge usually best
   - Deep learning may overfit

3. Medium datasets (500-5000 samples)
   - nicon can outperform PLS
   - Use early stopping and dropout

4. Large datasets (> 5000 samples)
   - Deep learning shines
   - Consider ensemble of architectures

5. Production deployment
   - TensorFlow for serving
   - Export trained models (.h5, SavedModel)

6. Research / experimentation
   - PyTorch for flexibility
   - JAX for performance-critical work
""")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
What we learned:
1. Same nicon architecture across TF/PyTorch/JAX
2. Performance varies by framework and hardware
3. PLS remains strong baseline for NIRS
4. Framework choice depends on use case
5. Deep learning needs larger datasets

Key imports:
  from nirs4all.operators.models.tensorflow.nicon import nicon  # TensorFlow
  from nirs4all.operators.models.pytorch.nicon import nicon     # PyTorch
  from nirs4all.operators.models.jax.nicon import nicon         # JAX

Next: 04_transfer_learning/D01_transfer_basics.py - Calibration transfer
""")

if args.show:
    import matplotlib.pyplot as plt
    plt.show()

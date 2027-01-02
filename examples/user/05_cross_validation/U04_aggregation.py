"""
U04 - Repetition: Handling Repeated Measurements
=================================================

Aggregate predictions when multiple spectra represent one sample.

This tutorial covers:

* Declaring sample repetitions and lot aggregation in DatasetConfigs
* Raw vs repetition-aggregated metrics
* Charts of spectra, samples and lots

Prerequisites
-------------
Complete :ref:`U01_cv_strategies` first.

Next Steps
----------
See :ref:`06_deployment/U01_save_load_predict` for model persistence.

Duration: ~4 minutes
Difficulty: ★★★☆☆
"""

# Standard library imports
import argparse
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt

# Third-party imports
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import MinMaxScaler

# NIRS4All imports
import nirs4all
from nirs4all import open_workspace
from nirs4all.data import DatasetConfigs

# Parse command-line arguments
parser = argparse.ArgumentParser(description='U04 Aggregation Example')
parser.add_argument('--plots', action='store_true', help='Generate plots')
parser.add_argument('--show', action='store_true', help='Display plots interactively')
args = parser.parse_args()

# =============================================================================
# Section 1: Why Aggregation?
# =============================================================================
print("\n" + "=" * 60)
print("U04 - Prediction Aggregation")
print("=" * 60)

print("""
When multiple spectra represent the same physical sample:

  📊 PROBLEM
     - Multiple repetitions per sample (technical replicates)
     - Each spectrum gets a prediction
     - Want ONE prediction per physical sample

  📈 SOLUTION: REPETITION AGGREGATION
     - Average predictions for same sample
     - Reduces measurement noise
     - More reliable final predictions

  📉 BENEFITS
     ✓ Noise reduction (averaging)
     ✓ One prediction per sample (interpretable)
     ✓ Better correlation with true values
     ✓ Both raw and aggregated metrics available
""")

# =============================================================================
# Section 2: Create Synthetic Data with Repetitions
# =============================================================================
print("\n" + "-" * 60)
print("Section 2: Creating Synthetic Data")
print("-" * 60)

def create_synthetic_data(n_samples=30, n_wavelengths=100, n_reps=4, random_state=42):
    """Create NIRS data with repetition and a second custom grouping column."""
    np.random.seed(random_state)
    samples_per_lot = 2

    # Split samples into train and test
    n_train = int(n_samples * 0.8)
    n_test = n_samples - n_train

    # Generate base spectra for unique samples
    X_base = np.random.randn(n_samples, n_wavelengths)
    n_lots = int(np.ceil(n_samples / samples_per_lot))
    lot_targets = np.random.rand(n_lots) * 10 + 5
    y_base = np.array([lot_targets[i // samples_per_lot] for i in range(n_samples)])

    # Split train/test
    X_base_train = X_base[:n_train]
    X_base_test = X_base[n_train:]
    y_base_train = y_base[:n_train]
    y_base_test = y_base[n_train:]

    def expand_with_reps(X_base, y_base, start_idx=0):
        X_all, y_all, sample_ids, lot_ids, rep_ids = [], [], [], [], []
        for i in range(len(X_base)):
            sample_idx = start_idx + i
            lot_idx = sample_idx // samples_per_lot
            for r in range(n_reps):
                # Add realistic measurement noise for each repetition
                noise = np.random.randn(n_wavelengths) * 1.5
                X_all.append(X_base[i] + noise)
                y_all.append(y_base[i])
                sample_ids.append(f"sample_{sample_idx:03d}")
                lot_ids.append(f"lot_{lot_idx:03d}")
                rep_ids.append(r + 1)
        return np.array(X_all), np.array(y_all), sample_ids, lot_ids, rep_ids

    X_train, y_train, train_ids, train_lots, train_reps = expand_with_reps(X_base_train, y_base_train, 0)
    X_test, y_test, test_ids, test_lots, test_reps = expand_with_reps(X_base_test, y_base_test, n_train)

    # Create metadata DataFrames
    train_meta = pd.DataFrame({'sample_id': train_ids, 'lot_id': train_lots, 'repetition': train_reps})
    test_meta = pd.DataFrame({'sample_id': test_ids, 'lot_id': test_lots, 'repetition': test_reps})

    # Save to temp directory
    temp_dir = Path(tempfile.gettempdir()) / "nirs4all_examples" / "u20_aggregation"
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(X_train).to_csv(temp_dir / "Xcal.csv.gz", index=False, header=False, compression='gzip', sep=';')
    pd.DataFrame(y_train).to_csv(temp_dir / "Ycal.csv.gz", index=False, header=False, compression='gzip', sep=';')
    train_meta.to_csv(temp_dir / "Mcal.csv", index=False, sep=';')

    pd.DataFrame(X_test).to_csv(temp_dir / "Xval.csv.gz", index=False, header=False, compression='gzip', sep=';')
    pd.DataFrame(y_test).to_csv(temp_dir / "Yval.csv.gz", index=False, header=False, compression='gzip', sep=';')
    test_meta.to_csv(temp_dir / "Mval.csv", index=False, sep=';')

    return str(temp_dir), n_train, n_test, n_reps

data_path, n_train, n_test, n_reps = create_synthetic_data()
workspace_path = Path(data_path) / "workspace"

print("Created synthetic dataset:")
print(f"   Train: {n_train} samples × {n_reps} reps = {n_train * n_reps} spectra")
print(f"   Test:  {n_test} samples × {n_reps} reps = {n_test * n_reps} spectra")
print("   Metadata columns: sample_id (dataset repetition), lot_id (custom grouping)")

# =============================================================================
# Section 3: Running with Repetition
# =============================================================================
print("\n" + "-" * 60)
print("Section 3: Running with Repetition")
print("-" * 60)

print("""
Declare repetition="sample_id" to keep each sample's spectra together in CV.
Declare aggregate="lot_id" to have the scores of the lots too.
""")

# Dataset config with repetition
dataset_config = DatasetConfigs(
    {
        "train_x": str(Path(data_path) / "Xcal.csv.gz"),
        "train_y": str(Path(data_path) / "Ycal.csv.gz"),
        "train_m": str(Path(data_path) / "Mcal.csv"),
        "test_x": str(Path(data_path) / "Xval.csv.gz"),
        "test_y": str(Path(data_path) / "Yval.csv.gz"),
        "test_m": str(Path(data_path) / "Mval.csv"),
        "train_x_params": {"has_header": False},
        "train_y_params": {"has_header": False},
        "train_m_params": {"has_header": True},
        "test_x_params": {"has_header": False},
        "test_y_params": {"has_header": False},
        "test_m_params": {"has_header": True},
    },
    repetition="sample_id",
    aggregate="lot_id",
)

result = nirs4all.run(
    [
        MinMaxScaler(),
        GroupKFold(n_splits=3),
        {"_or_": [{"model": PLSRegression(n_components=n), "name": f"PLS-{n}"} for n in (3, 5, 10)]},
    ],
    dataset_config,
    name="U04_Aggregation",
    save_charts=False,
    verbose=1,
    workspace_path=workspace_path,
)

# =============================================================================
# Section 4: Raw vs Aggregated Metrics
# =============================================================================
print("\n" + "-" * 60)
print("Section 4: Raw vs Aggregated Metrics")
print("-" * 60)

print("""
Both raw and aggregated metrics are available:
  - Raw: One prediction per spectrum
  - Aggregated: One prediction per sample (averaged)
  - Custom: One prediction per lot_id (2 samples merged)
""")

best = result.best
print(f"\nModel selected by cross-validation: {best.name}")

units = {
    "spectrum": best.score_on(unit="scan"),
    "sample": best.average_scans(by="sample_id"),
    "lot": best.average_scans(by="lot_id"),
}
print("\nHeld-out scores of the final model:")
for unit, model in units.items():
    print(f"   One prediction per {unit:8s}: {len(model.predictions('test')):3d} predictions, RMSE {model.score('test.rmse'):.4f}")

# The prediction of a sample is the mean of the predictions of its spectra
spectra = best.predictions("test")
samples = spectra.average_scans(by="sample_id")
assert len(spectra) == n_test * n_reps
assert len(samples) == n_test
of_each_sample = spectra.predicted.reshape(n_test, n_reps).mean(axis=1)
np.testing.assert_allclose(np.sort(samples.predicted), np.sort(of_each_sample))

# The workspace keeps the predictions with the names of the samples and lots
with open_workspace(workspace_path) as workspace:
    stored = workspace.results().best.predictions("test").average_scans(by="sample_id")
    np.testing.assert_allclose(stored.predicted, samples.predicted)
print("   The workspace gives the same predictions")

# =============================================================================
# Section 5: Visualization with Aggregation
# =============================================================================
print("\n" + "-" * 60)
print("Section 5: Visualization with Aggregation")
print("-" * 60)

print("The charts can show the spectra, the samples or the lots.")

views = {
    "spectra": result.models.score_on(unit="scan"),
    "samples": result.models.average_scans(by="sample_id"),
    "lots": result.models.average_scans(by="lot_id"),
}
for name, models in views.items():
    drawn = models.chart("top_models", n=3)
    print(f"   {name}: {drawn.description['title']}")
    if args.plots:
        drawn.save(workspace_path / f"{name}.svg")
    if args.show:
        drawn.figure()
if args.show:
    plt.show()

# =============================================================================
# Section 6: When to Use Repetition
# =============================================================================
print("\n" + "-" * 60)
print("Section 6: When to Use Repetition")
print("-" * 60)

print("""
Use repetition when:
  ✓ Multiple spectra per physical sample (repetitions)
  ✓ Technical replicates with same target value
  ✓ Need one final prediction per sample

Do NOT use when:
  ✗ Each spectrum is an independent sample
  ✗ Target varies within repetitions
  ✗ Repetitions are from different conditions
""")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
print("""
Repetition Configuration:

  1. DATASET CONFIG:
     dataset_config = DatasetConfigs(
         "path/to/data",
         repetition="sample_id",
         aggregate="lot_id"
     )

  2. SCORES:
     result.models.average_scans(by="sample_id").table()   # One prediction for each sample
     result.models.average_scans(by="lot_id").table()      # Another column

  3. CHARTS:
     result.models.score_on(unit="scan").chart("top_models")           # One point for each spectrum
     result.models.average_scans(by="sample_id").chart("top_models")   # One point for each sample

Result Output:
  - By spectrum: each spectrum counts once
  - By sample: the predictions of the spectra of a sample are averaged first

Benefits of Repetition Aggregation:
  ✓ Noise reduction through averaging
  ✓ One prediction per sample (practical)
  ✓ More robust metrics
  ✓ Better correlation with true values

Next: See 06_deployment/U01_save_load_predict.py - Save and load models
""")

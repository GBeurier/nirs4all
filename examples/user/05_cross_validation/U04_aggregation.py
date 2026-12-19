"""
U04 - Repetition: Handling Repeated Measurements
=================================================

Aggregate predictions when multiple spectra represent one sample.

This tutorial covers:

* Declaring sample repetitions and lot aggregation in DatasetConfigs
* Raw vs repetition-aggregated metrics
* Visualization with aggregation
* Overriding aggregation for specific plots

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
from nirs4all.data import DatasetConfigs
from nirs4all.data.predictions import Predictions
from nirs4all.visualization import PredictionAnalyzer, show_figures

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
Declare aggregate="lot_id" for lot-level reporting. Both labels follow
their observation IDs in memory and after workspace reload.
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

pipeline_steps = [MinMaxScaler(), GroupKFold(n_splits=3)]
runs = [
    nirs4all.run(
        [*pipeline_steps, {"model": PLSRegression(n_components=n), "name": f"PLS-{n}"}],
        dataset_config,
        name=f"U20_Aggregation_PLS_{n}",
        engine="dag-ml",
        save_artifacts=False,
        save_charts=False,
        verbose=1,
        workspace_path=workspace_path,
    )
    for n in (3, 5, 10)
]

predictions = Predictions()
for run in runs:
    predictions.merge_predictions(run.predictions)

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

def require_single_result(results, message):
    assert isinstance(results, list) and len(results) > 0, message
    return results[0]

def get_variant_result(
    predictions_obj,
    *,
    model_name,
    rank_partition,
    display_partition,
    score_scope,
    by_repetition,
    fold_id=None,
):
    return require_single_result(
        predictions_obj.top(
            1,
            rank_metric='rmse',
            rank_partition=rank_partition,
            display_partition=display_partition,
            score_scope=score_scope,
            by_repetition=by_repetition,
            model_name=model_name,
            **({"fold_id": fold_id} if fold_id is not None else {}),
        ),
        f"No result found for model={model_name}, partition={display_partition}",
    )

# Select with CV validation, then report raw and aggregated holdout scores for that model.
selected = min(runs, key=lambda run: run.cv_best_score).best_final
model_name = selected["model_name"]
print(f"\nCV-selected model: {model_name}")

# Raw metrics for the selected variant
raw_val_entry = get_variant_result(
    predictions,
    model_name=model_name,
    rank_partition='val',
    display_partition='val',
    score_scope='folds',
    by_repetition=False,
)
raw_test_entry = get_variant_result(
    predictions,
    model_name=model_name,
    rank_partition='test',
    display_partition='test',
    score_scope='refit',
    by_repetition=False,
)
val_rmse_raw = float(raw_val_entry.get('val_score'))
test_rmse_raw = float(raw_test_entry.get('test_score'))
print("\nRaw metrics (per spectrum):")
print(f"   Val RMSE:  {val_rmse_raw:.4f}")
print(f"   Test RMSE: {test_rmse_raw:.4f}")

# Same model with repetition-aggregated metrics
agg_val_entry = get_variant_result(
    predictions,
    model_name=model_name,
    rank_partition='val',
    display_partition='val',
    score_scope='folds',
    by_repetition=True,
    fold_id=raw_val_entry['fold_id'],
)
agg_test_entry = get_variant_result(
    predictions,
    model_name=model_name,
    rank_partition='test',
    display_partition='test',
    score_scope='refit',
    by_repetition=True,
)
val_rmse_agg = float(agg_val_entry.get('val_score'))
test_rmse_agg = float(agg_test_entry.get('test_score'))
assert agg_test_entry.get('aggregated', False), "Result should be marked as aggregated"
print("\nRepetition-aggregated metrics (per sample):")
print(f"   Val RMSE:  {val_rmse_agg:.4f}")
print(f"   Test RMSE: {test_rmse_agg:.4f}")

lot_val_entry = get_variant_result(
    predictions,
    model_name=model_name,
    rank_partition="val",
    display_partition="val",
    score_scope="folds",
    by_repetition="lot_id",
    fold_id=raw_val_entry["fold_id"],
)
lot_test_entry = get_variant_result(
    predictions,
    model_name=model_name,
    rank_partition="test",
    display_partition="test",
    score_scope="refit",
    by_repetition="lot_id",
)

# Verify the held-out sample and lot counts and the mean of each group.
raw_heldout = require_single_result(
    predictions.filter_predictions(model_name=model_name, fold_id="final", partition="test"),
    "Missing held-out prediction row",
)
raw_values = np.asarray(raw_heldout["y_pred"]).ravel()
assert len(raw_values) == n_test * n_reps
for group, expected_count, aggregate in [
    ("sample_id", n_test, agg_test_entry),
    ("lot_id", n_test // 2, lot_test_entry),
]:
    labels = np.asarray(raw_heldout["metadata"][group])
    expected_means = [raw_values[labels == label].mean() for label in np.unique(labels)]
    values = np.asarray(aggregate["y_pred"]).ravel()
    assert len(values) == expected_count
    np.testing.assert_allclose(np.sort(values), np.sort(expected_means))

val_rmse_lot = float(lot_val_entry.get('val_score'))
test_rmse_lot = float(lot_test_entry.get('test_score'))

print("\nCustom aggregation metrics (per lot_id):")
print(f"   Val RMSE:  {val_rmse_lot:.4f}")
print(f"   Test RMSE: {test_rmse_lot:.4f}")
print(
    f"\nDisplayed predictions count: "
    f"raw={len(raw_test_entry['y_pred'])}, "
    f"sample_id={len(agg_test_entry['y_pred'])}, "
    f"lot_id={len(lot_test_entry['y_pred'])}"
)

print("\nReloading predictions with their sample and lot metadata...")
reloaded_predictions = Predictions.from_workspace(workspace_path)

reload_agg_test_entry = get_variant_result(
    reloaded_predictions,
    model_name=model_name,
    rank_partition='test',
    display_partition='test',
    score_scope='refit',
    by_repetition=True,
)
reload_test_rmse = float(reload_agg_test_entry.get('test_score'))
assert reload_agg_test_entry.get('aggregated', False), "Reloaded result should be marked as aggregated"

print("\nReloaded repetition-aggregated metrics (per sample):")
print(f"   Test RMSE: {reload_test_rmse:.4f}" if not np.isnan(reload_test_rmse) else "   Test RMSE: N/A")
np.testing.assert_allclose(reload_test_rmse, test_rmse_agg)
np.testing.assert_allclose(reload_agg_test_entry["y_pred"], agg_test_entry["y_pred"])
reloaded_lot = get_variant_result(
    reloaded_predictions,
    model_name=model_name,
    rank_partition="test",
    display_partition="test",
    score_scope="refit",
    by_repetition="lot_id",
)
np.testing.assert_allclose(reloaded_lot["y_pred"], lot_test_entry["y_pred"])
print("   Sample and lot aggregation verified after reload")

# =============================================================================
# Section 5: Visualization with Aggregation
# =============================================================================
print("\n" + "-" * 60)
print("Section 5: Visualization with Aggregation")
print("-" * 60)

print("""
PredictionAnalyzer supports the same aggregation workflow from:
  - live run predictions
  - workspace-reloaded predictions

The plots compare spectra, physical samples, and lots.
""")

def as_figure_list(fig_or_figs):
    if isinstance(fig_or_figs, list):
        return fig_or_figs
    if fig_or_figs is None:
        return []
    return [fig_or_figs]

def render_plot_batch(source, label, directory):
    """Render the same grouping options for a live or reloaded prediction table."""
    analyzer = PredictionAnalyzer(source, save=args.plots, output_dir=str(directory))
    figures = [
        *as_figure_list(analyzer.plot_top_k(k=3, rank_metric="rmse", aggregate=False)),
        *as_figure_list(analyzer.plot_top_k(k=3, rank_metric="rmse", aggregate=True)),
        *as_figure_list(analyzer.plot_top_k(k=3, rank_metric="rmse", aggregate="lot_id")),
    ]
    print(f"\n{label}: generated {len(figures)} figure(s)")
    return figures

if args.plots or args.show:
    live_figures = render_plot_batch(predictions, "Live run predictions", workspace_path / "figures" / "live")
    reloaded_figures = render_plot_batch(
        reloaded_predictions, "Workspace-reloaded predictions", workspace_path / "figures" / "reloaded",
    )

    if args.show:
        print("\nShowing live run prediction figures. Close the window(s) to continue.")
        show_figures(live_figures, block=True, close=True)
        print("\nShowing workspace-reloaded prediction figures. Close the window(s) to continue.")
        show_figures(reloaded_figures, block=True, close=True)
    else:
        for fig in [*live_figures, *reloaded_figures]:
            plt.close(fig)
        plt.close('all')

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

  2. ACCESS AFTER RUN:
     predictions = result.predictions
     reloaded = Predictions.from_workspace(workspace_path)

  3. VISUALIZATION:
     analyzer = PredictionAnalyzer(predictions, save=True)
     analyzer_reload = PredictionAnalyzer(reloaded, save=True)

  4. OVERRIDE PER-PLOT:
     analyzer.plot_histogram(aggregate='')  # Disable for this plot
     analyzer.plot_histogram(aggregate='sample_id')  # Force aggregation
     analyzer.plot_heatmap('partition', 'model_name', aggregate='lot_id')  # Custom grouping

  5. TOP MODELS (uses by_repetition):
     predictions.top(5, by_repetition=True)         # Use dataset repetition
     predictions.top(5, by_repetition='lot_id')     # Custom aggregation
     reloaded.top(5, by_repetition=True)            # Same after workspace reload

Result Output:
  - Raw metrics: Evaluated on individual spectra
  - Aggregated metrics (*): Averaged predictions per sample
  - Sample and lot labels remain aligned with observation IDs after reload

Benefits of Repetition Aggregation:
  ✓ Noise reduction through averaging
  ✓ One prediction per sample (practical)
  ✓ More robust metrics
  ✓ Better correlation with true values

Next: See 06_deployment/U01_save_load_predict.py - Save and load models
""")

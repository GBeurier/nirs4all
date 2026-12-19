"""
Generate All In-Pipeline Charts
===============================

Generate the available DAG-ML chart reports for these documentation recipes.
Unavailable charts are reported after all requested sections have been attempted.

Charts generated:
1. Spectra charts (chart_2d, chart_3d)
2. Spectral distribution (spectral_distribution)
3. Fold charts (fold_chart)
4. Target charts (y_chart)
5. Augmentation charts (augment_chart, augment_details_chart)
6. Exclusion charts (exclusion_chart)

Output: All charts are saved to workspace/examples_output/all_charts/
"""

# Standard library imports
import sys
from pathlib import Path

from n4m import roles

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Third-party imports
from n4m.roles import FirstDerivative
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ShuffleSplit, StratifiedKFold

# NIRS4All imports
import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.transforms import StandardNormalVariate

# Configuration
OUTPUT_DIR = Path(__file__).parent.parent / "workspace" / "examples_output" / "all_charts"
REGRESSION_DATA = Path(__file__).parent.parent / "sample_data" / "regression"
CLASSIFICATION_DATA = Path(__file__).parent.parent / "sample_data" / "classification"

def run_charts(pipeline, dataset, name, directory):
    result = nirs4all.run(
        pipeline, dataset, engine="dag-ml", name=name,
        plots_visible=False, save_artifacts=True, save_charts=True,
        workspace_path=OUTPUT_DIR / directory, verbose=1,
    )
    reports = [report for dataset in result.per_dataset.values() for report in dataset["chart_reports"]]
    if not reports:
        raise RuntimeError(f"No DAG chart reports produced for {name}")
    for report in reports:
        print(f"  {report}")
    return result.predictions


def exclusion_chart_inputs(dataset_path, fraction):
    """Prepare the original SNV stage for an exclusion-only report."""
    dataset = DatasetConfigs(str(dataset_path)).get_dataset_at(0)
    train = dataset.x({"partition": "train"}, layout="2d")
    spectra = dataset.x({}, layout="2d")
    # SNV uses each row's own statistics. Keep the existing observation,
    # target, partition, and wavelength metadata alongside the scaled data.
    dataset.replace_features(["raw"], StandardNormalVariate().fit(train).transform(spectra), ["snv"], source=0)
    exclusion = {
        "exclude": roles.XOutlierFilter(method="isolation_forest", contamination=fraction, seed=42),
        "cascade_to_augmented": True,
    }
    return dataset, exclusion


def run_regression_charts():
    """Generate charts for regression task."""
    print("\n" + "=" * 60)
    print("REGRESSION CHARTS")
    print("=" * 60)

    # Pipeline with all chart types for regression
    pipeline = [
        # ============================================
        # SECTION 1: Raw Data Visualization
        # ============================================
        "chart_2d",                          # 2D spectra (raw)
        "chart_3d",                          # 3D spectra (raw)
        "spectral_distribution",             # Spectral envelope (raw)
        "y_chart",                           # Y distribution (before split)

        # ============================================
        # SECTION 2: Preprocessing
        # ============================================
        StandardNormalVariate(),
        FirstDerivative(),

        # ============================================
        # SECTION 3: Augmentation
        # ============================================
        {"sample_augmentation": {
            "transformers": [
                roles.GaussianNoise(sigma=0.005),
                roles.WavelengthShift(),
            ],
            "count": 2,
        }},
        "augment_chart",                     # Overlay of augmented samples
        "augment_details_chart",             # Detailed grid view

        # ============================================
        # SECTION 4: Cross-Validation
        # ============================================
        ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
        "fold_chart",                        # Fold distribution (y-colored)
        "y_chart",                           # Y histogram per fold
        "spectral_distribution",             # Observed spectra per fold

        # ============================================
        # SECTION 5: Model
        # ============================================
        {"model": PLSRegression(n_components=10)},
    ]

    dataset = DatasetConfigs(str(REGRESSION_DATA))
    predictions = run_charts(pipeline, dataset, "AllChartsRegression", "regression")
    # Capture the fixed, row-local prefix separately. The complete augmentation
    # run cannot publish charts at this intermediate stage.
    prefix = [StandardNormalVariate(), FirstDerivative(), "chart_2d", "spectral_distribution", DummyRegressor()]
    run_charts(prefix, dataset, "RegressionBeforeAugmentation", "regression_before_augmentation")
    return predictions


def run_classification_charts():
    """Generate charts for classification task."""
    print("\n" + "=" * 60)
    print("CLASSIFICATION CHARTS")
    print("=" * 60)

    # Pipeline with charts for classification
    pipeline = [
        # Raw data
        "chart_2d",
        "y_chart",
        "spectral_distribution",

        # Preprocessing
        StandardNormalVariate(),
        roles.Detrend(),
        "chart_2d",

        # Cross-validation (stratified for classification)
        StratifiedKFold(n_splits=4, shuffle=True, random_state=42),
        "fold_chart",                        # Discrete colors for classes
        "y_chart",                           # Class distribution per fold

        # Model
        {"model": RandomForestClassifier(n_estimators=50, random_state=42)},
    ]

    return run_charts(pipeline, DatasetConfigs(str(CLASSIFICATION_DATA)), "AllChartsClassification", "classification")


def run_exclusion_charts():
    """Visualize training exclusions separately from fold-local model fitting."""
    for color, fraction in [("status", 0.05), ("y", 0.1)]:
        dataset, exclusion = exclusion_chart_inputs(REGRESSION_DATA, fraction)
        pipeline = [
            exclusion,
            {"exclusion_chart": {"color_by": color, "n_components": 2}},
            # The public DAG run needs a terminal model. The chart uses the
            # training exclusion snapshot and never consumes model predictions.
            DummyRegressor(),
        ]
        run_charts(pipeline, dataset, "ExclusionCharts", "exclusions")


def run_chart_options_demo():
    """Demonstrate chart options (dict syntax)."""
    print("\n" + "=" * 60)
    print("CHART OPTIONS DEMO")
    print("=" * 60)

    pipeline = [
        # Y chart with different layouts
        {"y_chart": {"layout": "standard"}},

        # Preprocessing
        StandardNormalVariate(),

        # 2D chart with exclusion highlighting
        {"chart_2d": {
            "include_excluded": False,
        }},

        # Cross-validation
        ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
        {"y_chart": {"layout": "stacked"}},
        {"y_chart": {"layout": "staggered"}},

        # Model
        {"model": PLSRegression(n_components=8)},
    ]

    return run_charts(pipeline, DatasetConfigs(str(REGRESSION_DATA)), "ChartOptionsDemo", "options_demo")


def main():
    """Run all chart generation examples."""
    print("\n" + "#" * 60)
    print("# NIRS4ALL - Generate All In-Pipeline Charts")
    print("#" * 60)

    # Ensure output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    failed = False
    for generate in (run_regression_charts, run_classification_charts, run_chart_options_demo, run_exclusion_charts):
        try:
            generate()
        except Exception as error:
            print(f"{generate.__name__} failed: {error}", file=sys.stderr)
            failed = True

    print(f"\nDAG chart reports directory: {OUTPUT_DIR}")
    return int(failed)

if __name__ == "__main__":
    raise SystemExit(main())

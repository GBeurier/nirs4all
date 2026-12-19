"""
Generate Documentation Images
=============================

Generate documentation images and preserve the DAG chart reports in the workspace.
Unavailable sections are reported after all requested sections have been attempted.

Generated images:
1. In-Pipeline Charts: chart_2d, chart_3d, spectral_distribution, fold_chart, y_chart, augment_chart, exclusion_chart
2. PredictionAnalyzer: plot_top_k, plot_confusion_matrix, plot_histogram, plot_heatmap, plot_candlestick
3. ShapAnalyzer: plot_spectral_importance, plot_beeswarm_binned, plot_waterfall_binned
4. PipelineDiagram: pipeline structure visualization with branching

Output: docs/source/assets/
"""

import shutil
import sys
from pathlib import Path

from n4m import roles

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Third-party imports
import matplotlib

matplotlib.use('Agg')  # Non-interactive backend for saving
import matplotlib.pyplot as plt
from _internal.generate_all_charts import exclusion_chart_inputs
from n4m.roles import FirstDerivative
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, ShuffleSplit, StratifiedKFold

# NIRS4All imports
import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate
from nirs4all.visualization.pipeline_diagram import PipelineDiagram, capture_dag_trace
from nirs4all.visualization.predictions import PredictionAnalyzer

# Paths
SCRIPT_DIR = Path(__file__).parent
EXAMPLES_DIR = SCRIPT_DIR.parent
REPO_ROOT = EXAMPLES_DIR.parent
ASSETS_DIR = REPO_ROOT / "docs" / "source" / "assets"
SAMPLE_DATA = EXAMPLES_DIR / "sample_data"
WORKSPACE_DIR = EXAMPLES_DIR / "workspace" / "doc_images"

# Use regression_2 which has proper wavelength headers
DATA_WITH_WAVELENGTHS = SAMPLE_DATA / "regression_2"

def save_figure(fig, name: str, dpi: int = 150):
    """Save figure to assets directory."""
    output_path = ASSETS_DIR / f"{name}.png"
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ Saved: {output_path.name}")

def run_pipeline(pipeline, name, workspace, dataset=None, *, save_charts=False):
    """Run the declared pipeline and retain its captured REFIT results."""
    if dataset is None:
        dataset = DatasetConfigs(str(DATA_WITH_WAVELENGTHS))
    return nirs4all.run(
        pipeline, dataset, engine="dag-ml", name=name,
        plots_visible=False, save_artifacts=True, save_charts=save_charts,
        workspace_path=WORKSPACE_DIR / workspace, verbose=0,
    )


def copy_charts(result, names: dict[int, str]) -> None:
    """Copy the PNG for each exact recipe step while retaining its reports."""
    reports = [
        Path(path)
        for dataset in result.per_dataset.values()
        for path in dataset["chart_reports"]
    ]
    for step, name in names.items():
        matches = [report for report in reports if report.stem.startswith(f"step_{step:03d}_")]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one DAG chart report at step {step} for {name}; found {len(matches)}")
        report = matches[0]
        shutil.copyfile(report.with_suffix(".png"), ASSETS_DIR / f"{name}.png")
        print(f"  Copied {name}.png from {report}")


# =============================================================================
# SECTION 1: In-Pipeline Charts - Basic (with proper wavelengths)
# =============================================================================
def generate_basic_charts():
    """Generate basic chart_2d, chart_3d with proper wavelength axes."""
    print("\n" + "=" * 60)
    print("GENERATING BASIC SPECTRA CHARTS (with proper wavelengths)")
    print("=" * 60)

    # Simple pipeline with raw spectra charts
    pipeline = [
        "chart_2d",
        "chart_3d",
        "spectral_distribution",
        "y_chart",
        ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
        "fold_chart",
        {"model": PLSRegression(n_components=10)},
    ]

    result = run_pipeline(pipeline, "BasicCharts", "basic", save_charts=True)
    copy_charts(result, {
        0: "chart_2d",
        1: "chart_3d",
        2: "spectral_distribution",
        3: "y_chart",
        5: "fold_chart",
    })
    return result.predictions

# =============================================================================
# SECTION 2: Multiple Preprocessing Chart (using feature_augmentation)
# =============================================================================
def generate_multiple_preprocessing_chart():
    """Generate chart_2d with multiple preprocessing views using feature_augmentation."""
    print("\n" + "=" * 60)
    print("GENERATING MULTIPLE PREPROCESSING CHART (feature_augmentation)")
    print("=" * 60)

    # The extend recipe applies each transform independently to the raw
    # processing. Prepare those views explicitly for the chart.
    dataset = DatasetConfigs(str(DATA_WITH_WAVELENGTHS)).get_dataset_at(0)
    train = dataset.x({"partition": "train"}, layout="2d")
    spectra = dataset.x({}, layout="2d")
    for transform in (StandardNormalVariate(), FirstDerivative(), SavitzkyGolay()):
        dataset.add_features(transform.fit(train).transform(spectra), [type(transform).__name__], source=0)
    result = run_pipeline(["chart_2d", DummyRegressor()], "MultiPreprocessing", "multi_preproc", dataset, save_charts=True)
    copy_charts(result, {0: "chart_2d_preprocessed"})

# =============================================================================
# SECTION 3: Augmentation Charts (single and multiple)
# =============================================================================
def generate_augmentation_charts():
    """Generate augmentation charts with VISIBLE differences using higher intensity transforms."""
    print("\n" + "=" * 60)
    print("GENERATING AUGMENTATION CHARTS (with visible differences)")
    print("=" * 60)

    # Import additional augmenters for more visible effects

    # Single augmentation with MORE VISIBLE transform (roles.RotateTranslate + higher noise)
    pipeline_single = [
        StandardNormalVariate(),
        {"sample_augmentation": {
            "transformers": [
                roles.RotateTranslate(p_range=5, y_factor=8),  # More visible rotation/translation
            ],
            "count": 3,
        }},
        "augment_chart",
        "augment_details_chart",
        ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ]

    # Multiple augmentations with VISIBLE differences
    pipeline_multi = [
        StandardNormalVariate(),
        {"sample_augmentation": {
            "transformers": [
                roles.RotateTranslate(p_range=5, y_factor=8),       # Visible rotation + translation
                roles.LinearDrift(offset_min=-.1, offset_max=.1, slope_min=-.005, slope_max=.005),  # Visible baseline drift
                roles.GaussianNoise(sigma=0.02),              # More visible noise
            ],
            "count": 2,
        }},
        "augment_chart",
        "augment_details_chart",
        ShuffleSplit(n_splits=3, test_size=0.2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ]

    failures = []
    for pipeline, name, workspace, names in (
        (pipeline_single, "SingleAugment", "augment_single", {2: "augment_chart", 3: "augment_details_chart"}),
        (pipeline_multi, "MultiAugment", "augment_multi", {2: "augment_multi_chart", 3: "augment_multi_details_chart"}),
    ):
        try:
            result = run_pipeline(pipeline, name, workspace, save_charts=True)
            copy_charts(result, names)
        except Exception as error:
            failures.append(f"{name} ({', '.join(names.values())}) failed: {error}")
    if failures:
        raise RuntimeError("\n".join(failures))

# =============================================================================
# SECTION 4: Exclusion Charts (with chart_2d style)
# =============================================================================
def generate_exclusion_charts():
    """Generate exclusion chart showing excluded samples with MORE VISIBLE exclusions."""
    print("\n" + "=" * 60)
    print("GENERATING EXCLUSION CHARTS (with visible exclusions)")
    print("=" * 60)

    # The public DAG run requires a terminal model, which does not drive either chart.
    dataset, exclusion = exclusion_chart_inputs(DATA_WITH_WAVELENGTHS, 0.2)
    pipeline = [
        exclusion,
        "exclusion_chart",
        "chart_2d",
        DummyRegressor(),
    ]

    result = run_pipeline(pipeline, "ExclusionDemo", "exclusion", dataset, save_charts=True)
    copy_charts(result, {1: "exclusion_chart", 2: "chart_2d_with_exclusion"})

# =============================================================================
# SECTION 5: Pipeline Diagram with Branching
# =============================================================================
def generate_pipeline_diagram():
    """Generate pipeline diagram with branching structure."""
    print("\n" + "=" * 60)
    print("GENERATING PIPELINE DIAGRAM (with branching)")
    print("=" * 60)

    # Complex pipeline with branching
    pipeline = [
        StandardNormalVariate(),
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"branch": [
            [FirstDerivative(), PLSRegression(n_components=10)],
            [SavitzkyGolay(), PLSRegression(n_components=15)],
        ]},
        {"merge": "predictions"},
        {"model": RandomForestRegressor(n_estimators=10, random_state=42)},
    ]

    with capture_dag_trace() as trace:
        run_pipeline(pipeline, "BranchingPipeline", "diagram")
    diagram = PipelineDiagram.from_dag_trace(trace)
    title = f"Pipeline with Branching · REFIT ({trace.fold_count} outer folds)"
    save_figure(diagram.render(title=title, figsize=(12, 9)), "pipeline_diagram", dpi=200)

# =============================================================================
# SECTION 6: PredictionAnalyzer Charts
# =============================================================================
def generate_prediction_analyzer_charts():
    """Generate PredictionAnalyzer chart samples."""
    print("\n" + "=" * 60)
    print("GENERATING PREDICTION ANALYZER CHARTS")
    print("=" * 60)

    # Regression pipeline
    pipeline = [
        StandardNormalVariate(),
        FirstDerivative(),
        ShuffleSplit(n_splits=5, test_size=0.2, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ]

    result = run_pipeline(pipeline, "PredAnalyzer", "pred_analyzer")
    predictions = result.predictions
    analyzer = PredictionAnalyzer(predictions)

    save_figure(analyzer.plot_top_k(k=3, rank_metric="rmse", rank_partition="val"), "plot_top_k")
    save_figure(analyzer.plot_histogram(display_metric="rmse", display_partition="test"), "plot_histogram")

    print("  (heatmap.png and candlestick.png already exist in assets)")

    return predictions

def generate_classification_charts():
    """Generate classification-specific charts."""
    print("\n" + "=" * 60)
    print("GENERATING CLASSIFICATION CHARTS")
    print("=" * 60)

    pipeline = [
        StandardNormalVariate(),
        StratifiedKFold(n_splits=4, shuffle=True, random_state=42),
        {"model": RandomForestClassifier(n_estimators=50, random_state=42)},
    ]

    dataset = DatasetConfigs(str(SAMPLE_DATA / "classification"))
    result = run_pipeline(pipeline, "ClassificationCharts", "classification", dataset)
    analyzer = PredictionAnalyzer(result.predictions)
    save_figure(analyzer.plot_confusion_matrix(k=1, rank_partition="val"), "plot_confusion_matrix")

# =============================================================================
# SECTION 7: SHAP Charts
# =============================================================================
def generate_shap_charts():
    """Generate SHAP visualization samples."""
    print("\n" + "=" * 60)
    print("GENERATING SHAP CHARTS")
    print("=" * 60)

    # Train a model for SHAP
    pipeline = [
        StandardNormalVariate(),
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=10)},
    ]

    result = run_pipeline(pipeline, "ShapExample", "shap")

    # Explain the captured REFIT on the original held-out spectra.
    holdout = DatasetConfigs({"test_x": str(DATA_WITH_WAVELENGTHS / "Xtest.csv")})
    explanation = nirs4all.explain(
        result, holdout, n_samples=50, explainer_type="auto",
        visualizations=["spectral", "waterfall", "beeswarm"],
        bin_size=10, bin_stride={"spectral": 5, "waterfall": 10, "beeswarm": 5},
        bin_aggregation="sum", plots_visible=False,
        output_dir=WORKSPACE_DIR / "shap" / "explanation",
    )
    for kind in ("spectral", "waterfall", "beeswarm"):
        shutil.copyfile(explanation.visualizations[kind], ASSETS_DIR / f"shap_{kind}.png")

# =============================================================================
# MAIN
# =============================================================================
def main():
    """Generate all documentation images."""
    print("\n" + "#" * 60)
    print("# NIRS4ALL - Generate Documentation Images")
    print("#" * 60)
    print(f"\nOutput directory: {ASSETS_DIR}")
    print(f"Data source: {DATA_WITH_WAVELENGTHS}")

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    failed = False
    for generate in (
        generate_basic_charts,
        generate_multiple_preprocessing_chart,
        generate_augmentation_charts,
        generate_exclusion_charts,
        generate_pipeline_diagram,
        generate_prediction_analyzer_charts,
        generate_classification_charts,
        generate_shap_charts,
    ):
        try:
            generate()
        except Exception as error:
            print(f"{generate.__name__} failed: {error}", file=sys.stderr)
            failed = True

    print(f"\nDocumentation images directory: {ASSETS_DIR}")
    print(f"DAG chart reports directory: {WORKSPACE_DIR}")
    return int(failed)

if __name__ == "__main__":
    raise SystemExit(main())

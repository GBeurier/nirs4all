"""
Integration tests for dataset-level aggregation by sample ID.

Tests Phase 3 of the aggregation feature: Pipeline Integration.
Verifies that aggregation settings propagate correctly from DatasetConfigs
through the pipeline to the TabReportManager.
"""

import shutil
import tempfile
from collections.abc import Iterator
from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from nirs4all_core import open_workspace
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline import PipelineConfigs
from nirs4all.pipeline.config.context import ExecutionContext
from nirs4all.visualization.predictions import PredictionAnalyzer
from nirs4all.visualization.reports import TabReportManager
from tests.fixtures.data_generators import SyntheticNIRSDataGenerator
from tests.fixtures.data_generators import TestDataManager as DataManager


def _write_repeated_regression_dataset(base_path: Path, seed: int = 42) -> None:
    """Create a repeated-measurement regression dataset with a custom lot grouping."""
    rng = np.random.default_rng(seed)
    n_lots = 8
    samples_per_lot = 2
    n_reps = 3
    n_wavelengths = 60
    n_samples = n_lots * samples_per_lot
    n_train = 12

    lot_targets = rng.uniform(5.0, 15.0, size=n_lots)
    X_base = rng.normal(size=(n_samples, n_wavelengths))

    def build_partition(sample_indices, prefix):
        x_all, y_all, meta_rows = [], [], []
        for sample_idx in sample_indices:
            lot_idx = sample_idx // samples_per_lot
            target = float(lot_targets[lot_idx])
            spectrum = X_base[sample_idx] + target * 0.15
            for rep in range(n_reps):
                x_all.append(spectrum + rng.normal(scale=0.25, size=n_wavelengths))
                y_all.append(target)
                meta_rows.append({
                    "sample_id": f"{prefix}_sample_{sample_idx:03d}",
                    "lot_id": f"lot_{lot_idx:03d}",
                    "repetition": rep + 1,
                })
        return np.asarray(x_all), np.asarray(y_all), pd.DataFrame(meta_rows)

    X_train, y_train, m_train = build_partition(np.arange(0, n_train), "train")
    X_test, y_test, m_test = build_partition(np.arange(n_train, n_samples), "test")

    pd.DataFrame(X_train).to_csv(base_path / "Xcal.csv.gz", index=False, header=False, compression="gzip", sep=";")
    pd.DataFrame(y_train).to_csv(base_path / "Ycal.csv.gz", index=False, header=False, compression="gzip", sep=";")
    m_train.to_csv(base_path / "Mcal.csv", index=False, sep=";")
    pd.DataFrame(X_test).to_csv(base_path / "Xval.csv.gz", index=False, header=False, compression="gzip", sep=";")
    pd.DataFrame(y_test).to_csv(base_path / "Yval.csv.gz", index=False, header=False, compression="gzip", sep=";")
    m_test.to_csv(base_path / "Mval.csv", index=False, sep=";")


def _write_repeated_classification_dataset(base_path: Path, seed: int = 123) -> None:
    """Create a repeated-measurement classification dataset with a custom lot grouping."""
    rng = np.random.default_rng(seed)
    n_classes = 3
    lots_per_class = 3
    samples_per_lot = 2
    n_reps = 3
    n_wavelengths = 60
    n_lots = n_classes * lots_per_class
    n_samples = n_lots * samples_per_lot
    n_train = 12

    class_centers = rng.normal(size=(n_classes, n_wavelengths))
    lot_classes = np.repeat(np.arange(n_classes), lots_per_class)

    def build_partition(sample_indices, prefix):
        x_all, y_all, meta_rows = [], [], []
        for sample_idx in sample_indices:
            lot_idx = sample_idx // samples_per_lot
            class_idx = int(lot_classes[lot_idx])
            spectrum = class_centers[class_idx] + rng.normal(scale=0.15, size=n_wavelengths)
            for rep in range(n_reps):
                x_all.append(spectrum + rng.normal(scale=0.08, size=n_wavelengths))
                y_all.append(class_idx)
                meta_rows.append({
                    "sample_id": f"{prefix}_sample_{sample_idx:03d}",
                    "lot_id": f"lot_{lot_idx:03d}",
                    "repetition": rep + 1,
                })
        return np.asarray(x_all), np.asarray(y_all), pd.DataFrame(meta_rows)

    X_train, y_train, m_train = build_partition(np.arange(0, n_train), "train")
    X_test, y_test, m_test = build_partition(np.arange(n_train, n_samples), "test")

    pd.DataFrame(X_train).to_csv(base_path / "Xcal.csv.gz", index=False, header=False, compression="gzip", sep=";")
    pd.DataFrame(y_train).to_csv(base_path / "Ycal.csv.gz", index=False, header=False, compression="gzip", sep=";")
    m_train.to_csv(base_path / "Mcal.csv", index=False, sep=";")
    pd.DataFrame(X_test).to_csv(base_path / "Xval.csv.gz", index=False, header=False, compression="gzip", sep=";")
    pd.DataFrame(y_test).to_csv(base_path / "Yval.csv.gz", index=False, header=False, compression="gzip", sep=";")
    m_test.to_csv(base_path / "Mval.csv", index=False, sep=";")


def _repeated_dataset_config(data_path: Path, task_type: str | None = None, *, aggregate: str | None = None) -> DatasetConfigs:
    """Build DatasetConfigs for repeated datasets with metadata files."""
    kwargs = {"repetition": "sample_id"}
    if aggregate is not None:
        kwargs["aggregate"] = aggregate
    if task_type is not None:
        kwargs["task_type"] = task_type

    return DatasetConfigs(
        {
            "train_x": str(data_path / "Xcal.csv.gz"),
            "train_y": str(data_path / "Ycal.csv.gz"),
            "train_m": str(data_path / "Mcal.csv"),
            "test_x": str(data_path / "Xval.csv.gz"),
            "test_y": str(data_path / "Yval.csv.gz"),
            "test_m": str(data_path / "Mval.csv"),
            "train_x_params": {"has_header": False},
            "train_y_params": {"has_header": False},
            "train_m_params": {"has_header": True},
            "test_x_params": {"has_header": False},
            "test_y_params": {"has_header": False},
            "test_m_params": {"has_header": True},
        },
        **kwargs,
    )


@pytest.fixture
def repeated_regression(tmp_path: Path) -> Iterator[Path]:
    """Group each partition into repeated sample IDs with disjoint prefixes."""
    manager = DataManager(base_temp_dir=str(tmp_path))
    try:
        manager.create_regression_dataset("regression")
        folder = manager.get_temp_directory() / "regression"
        for partition, prefix in (("cal", "S"), ("val", "V")):
            count = len(pd.read_csv(folder / f"X{partition}.csv.gz", sep=";"))
            ids = [f"{prefix}{i // 4:04d}" for i in range(count)]
            pd.DataFrame({"sample_id": ids}).to_csv(folder / f"M{partition}.csv.gz", index=False, sep=";")
        yield folder
    finally:
        manager.cleanup()


class TestAggregationIntegration:
    """Test aggregation settings propagation through pipeline."""

    def test_aggregate_via_config_dict(self, repeated_regression):
        """Test aggregation via config dictionary."""

        config = {
            "train_x": str(repeated_regression / "Xcal.csv.gz"),
            "train_y": str(repeated_regression / "Ycal.csv.gz"),
            "test_x": str(repeated_regression / "Xval.csv.gz"),
            "test_y": str(repeated_regression / "Yval.csv.gz"),
            "aggregate": "sample_id"
        }

        dataset_config = DatasetConfigs(config)

        # Verify the aggregate setting is stored
        assert dataset_config._aggregates[0] == "sample_id"

        # Get dataset and verify the setting propagates
        dataset = dataset_config.get_dataset_at(0)
        assert dataset.aggregate == "sample_id"

    def test_aggregate_true_for_y_grouping(self, repeated_regression):
        """Test aggregate=True groups by y values."""

        config = {
            "train_x": str(repeated_regression / "Xcal.csv.gz"),
            "train_y": str(repeated_regression / "Ycal.csv.gz"),
            "aggregate": True
        }

        dataset_config = DatasetConfigs(config)
        dataset = dataset_config.get_dataset_at(0)
        assert dataset.aggregate == "y"

    def test_pipeline_with_aggregate_runs_successfully(self, repeated_regression):
        """Test that a pipeline with aggregate setting runs without errors."""

        config = {
            "train_x": str(repeated_regression / "Xcal.csv.gz"),
            "train_y": str(repeated_regression / "Ycal.csv.gz"),
            "train_group": str(repeated_regression / "Mcal.csv.gz"),
            "aggregate": "sample_id"
        }

        dataset_config = DatasetConfigs(config)

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_agg_pipeline")

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            predictions = result.predictions

        assert predictions.aggregate_column == "sample_id"
        (raw,) = predictions.filter_predictions(partition="val", fold_id="0")
        (grouped,) = predictions.filter_predictions(partition="val", fold_id="0_agg")
        labels, truth, points = _group_means(raw)
        assert len(labels) < len(raw["y_pred"])
        np.testing.assert_allclose(np.ravel(grouped["y_true"]), truth, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.ravel(grouped["y_pred"]), points, rtol=0, atol=1e-12)

        # Verify we got predictions
        assert predictions.num_predictions > 0

        # Verify the pipeline completed successfully
        best_pred = predictions.get_best(ascending=True, score_scope="folds")
        assert best_pred['val_score'] is not None and np.isfinite(best_pred['val_score'])
        # test_score is None when no test partition exists in the dataset
        assert best_pred['test_score'] is None or np.isfinite(best_pred['test_score'])

    def test_context_stores_aggregate_column(self, repeated_regression):
        """Test that ExecutionContext stores the aggregate_column property."""

        config = {
            "train_x": str(repeated_regression / "Xcal.csv.gz"),
            "train_y": str(repeated_regression / "Ycal.csv.gz"),
            "train_group": str(repeated_regression / "Mcal.csv.gz"),
            "aggregate": "sample_id"
        }

        dataset_config = DatasetConfigs(config)

        dataset = dataset_config.get_dataset_at(0)

        # Initialize context using the executor's method
        from nirs4all.pipeline.steps.step_runner import StepRunner
        from tests._legacy_executor import PipelineExecutor

        step_runner = StepRunner()
        executor = PipelineExecutor(step_runner=step_runner)
        context = executor.initialize_context(dataset)

        # Verify aggregate_column is set in context
        assert context.aggregate_column == "sample_id"

    def test_context_preserves_aggregate_on_copy(self):
        """Test that ExecutionContext.copy() preserves aggregate_column."""
        context = ExecutionContext(aggregate_column="sample_id")

        copied_context = context.copy()

        assert copied_context.aggregate_column == "sample_id"

    def test_context_aggregate_none_when_not_set(self):
        """Test that aggregate_column defaults to None."""
        context = ExecutionContext()

        assert context.aggregate_column is None

    def test_spectro_dataset_aggregate_property(self):
        """Test SpectroDataset aggregate property setter and getter."""
        dataset = SpectroDataset("test_dataset")

        # Default should be None
        assert dataset.aggregate is None

        # Set via string
        dataset.set_aggregate("sample_id")
        assert dataset.aggregate == "sample_id"

        # Set via True
        dataset.set_aggregate(True)
        assert dataset.aggregate == "y"

        # Set back to None
        dataset.set_aggregate(None)
        assert dataset.aggregate is None

    def test_pipeline_without_aggregate_still_works(self, repeated_regression):
        """Test that pipelines without aggregate setting work normally."""
        dataset_folder = str(repeated_regression)

        # No aggregate parameter
        dataset_config = DatasetConfigs(dataset_folder)

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_no_agg")

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            predictions = result.predictions

        assert predictions.aggregate_column is None
        (raw,) = predictions.filter_predictions(partition="val", fold_id="0")
        points, truth = (np.ravel(raw[key]) for key in ("y_pred", "y_true"))
        assert len(points) == len(set(raw["metadata"]["physical_sample_id"]))
        expected = np.sqrt(np.mean(np.square(points - truth)))
        assert raw["val_score"] == pytest.approx(expected, abs=1e-12)
        assert not predictions.filter_predictions(fold_id="0_agg")

        # Should work normally
        assert predictions.num_predictions > 0

    def test_per_dataset_aggregate_settings(self, tmp_path):
        """Test that different datasets can have different aggregate settings."""
        # Create two simple datasets
        generator = SyntheticNIRSDataGenerator(random_state=42)

        # Dataset 1
        X1, y1 = generator.generate_regression_data(50)
        path1 = tmp_path / "dataset1"
        path1.mkdir()
        pd.DataFrame(X1).to_csv(path1 / "Xcal.csv.gz", index=False, header=False,
                               compression='gzip', sep=';')
        pd.DataFrame(y1).to_csv(path1 / "Ycal.csv.gz", index=False, header=False,
                               compression='gzip', sep=';')

        # Dataset 2
        X2, y2 = generator.generate_regression_data(50)
        path2 = tmp_path / "dataset2"
        path2.mkdir()
        pd.DataFrame(X2).to_csv(path2 / "Xcal.csv.gz", index=False, header=False,
                               compression='gzip', sep=';')
        pd.DataFrame(y2).to_csv(path2 / "Ycal.csv.gz", index=False, header=False,
                               compression='gzip', sep=';')

        # Create configs with per-dataset aggregates
        config1 = {"train_x": str(path1 / "Xcal.csv.gz"), "train_y": str(path1 / "Ycal.csv.gz"), "aggregate": "sample_id"}
        config2 = {"train_x": str(path2 / "Xcal.csv.gz"), "train_y": str(path2 / "Ycal.csv.gz"), "aggregate": "batch_id"}

        dataset_config = DatasetConfigs([config1, config2])

        assert dataset_config._aggregates[0] == "sample_id"
        assert dataset_config._aggregates[1] == "batch_id"

class TestRepetitionAutoAggregation:
    """Test that setting repetition= auto-enables aggregation."""

    def test_repetition_only_enables_runner_last_aggregate(self, repeated_regression):
        """Setting repetition alone declares both the split and report column."""

        config = {
            "train_x": str(repeated_regression / "Xcal.csv.gz"),
            "train_y": str(repeated_regression / "Ycal.csv.gz"),
            "train_group": str(repeated_regression / "Mcal.csv.gz"),
        }

        # Use repetition= only, NOT aggregate=
        dataset_config = DatasetConfigs(config, repetition="sample_id")

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_rep_agg")

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            predictions = result.predictions

        assert predictions.repetition_column == "sample_id"
        assert predictions.aggregate_column == "sample_id"
        (raw,) = predictions.filter_predictions(partition="val", fold_id="0")
        (grouped,) = predictions.filter_predictions(partition="val", fold_id="0_agg")
        _, expected_truth, expected_points = _group_means(raw)
        assert len(expected_truth) < len(raw["y_true"])
        np.testing.assert_allclose(np.ravel(grouped["y_true"]), expected_truth, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.ravel(grouped["y_pred"]), expected_points, rtol=0, atol=1e-12)
        assert predictions.num_predictions > 0

    def test_repetition_config_dict_enables_aggregate(self, repeated_regression):
        """Setting repetition in config dict should also auto-enable aggregate."""

        config = {
            "train_x": str(repeated_regression / "Xcal.csv.gz"),
            "train_y": str(repeated_regression / "Ycal.csv.gz"),
            "train_group": str(repeated_regression / "Mcal.csv.gz"),
            "repetition": "sample_id",
        }

        dataset_config = DatasetConfigs(config)

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_rep_dict_agg")

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            predictions = result.predictions

        assert predictions.repetition_column == "sample_id"
        assert predictions.aggregate_column == "sample_id"
        (raw,) = predictions.filter_predictions(partition="val", fold_id="0")
        (grouped,) = predictions.filter_predictions(partition="val", fold_id="0_agg")
        _, expected_truth, expected_points = _group_means(raw)
        assert len(expected_truth) < len(raw["y_true"])
        np.testing.assert_allclose(np.ravel(grouped["y_true"]), expected_truth, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.ravel(grouped["y_pred"]), expected_points, rtol=0, atol=1e-12)

    def test_repetition_with_explicit_aggregate_override(self, repeated_regression):
        """Explicit aggregate should override the auto-aggregate from repetition."""

        config = {
            "train_x": str(repeated_regression / "Xcal.csv.gz"),
            "train_y": str(repeated_regression / "Ycal.csv.gz"),
            "train_group": str(repeated_regression / "Mcal.csv.gz"),
        }

        dataset_config = DatasetConfigs(
            config,
            repetition="sample_id",
            aggregate=True,  # Override: use y-based aggregation instead
        )

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_rep_explicit_agg")

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            predictions = result.predictions

        # The report override leaves the repetition constraint intact.
        assert predictions.repetition_column == "sample_id"
        assert predictions.aggregate_column == "y"
        (raw,) = predictions.filter_predictions(partition="val", fold_id="0")
        (grouped,) = predictions.top(
            1, fold_id="0", score_scope="folds", rank_metric="rmse",
            display_partition="val", by_repetition="y",
        )
        expected_ids = np.unique(np.ravel(raw["y_true"]))
        points = np.ravel(raw["y_pred"])
        expected_points = [points[np.ravel(raw["y_true"]) == key].mean() for key in expected_ids]
        np.testing.assert_array_equal(np.ravel(grouped["y_true"]), expected_ids)
        np.testing.assert_allclose(np.ravel(grouped["y_pred"]), expected_points, rtol=0, atol=1e-12)


class TestAggregationReporting:
    """Test aggregated reporting in pipeline output."""

    def test_tab_report_includes_aggregated_rows(self, tmp_path):
        """Test that TabReportManager includes aggregated rows when aggregate is set."""
        # Create simple dataset without metadata (aggregate by y)
        generator = SyntheticNIRSDataGenerator(random_state=42)
        X, y = generator.generate_regression_data(60)

        dataset_path = tmp_path / "agg_test"
        dataset_path.mkdir()

        pd.DataFrame(X).to_csv(dataset_path / "Xcal.csv.gz", index=False, header=False,
                              compression='gzip', sep=';')
        pd.DataFrame(y).to_csv(dataset_path / "Ycal.csv.gz", index=False, header=False,
                              compression='gzip', sep=';')

        # Use aggregate=True for y-based aggregation (doesn't need metadata)
        config = {
            "train_x": str(dataset_path / "Xcal.csv.gz"),
            "train_y": str(dataset_path / "Ycal.csv.gz"),
            "aggregate": True
        }
        dataset_config = DatasetConfigs(config)

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.2, random_state=42),
            {"model": PLSRegression(n_components=3)},
        ]

        pipeline_config = PipelineConfigs(pipeline, "test_agg_report")

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", workspace_path=tmp_path / "workspace",
            save_artifacts=False, save_charts=False, verbose=1,
        ) as result:
            predictions = result.predictions
        assert predictions.num_predictions > 0
        with Predictions.from_workspace(tmp_path / "workspace") as reopened:
            assert reopened.aggregate_column == predictions.aggregate_column
            (cold,) = reopened.filter_predictions(partition="val", fold_id="0")
        (validation,) = predictions.filter_predictions(partition="val", fold_id="0")
        assert cold["id"] == validation["id"]
        np.testing.assert_array_equal(cold["y_pred"], validation["y_pred"])
        report, csv = TabReportManager.generate_best_score_tab_report(
            {"val": cold}, aggregate=predictions.aggregate_column,
        )
        assert predictions.aggregate_column == "y"
        assert "Cros Val*" in report
        table = pd.read_csv(StringIO(csv), keep_default_na=False).set_index("Unnamed: 0")
        assert list(table.index) == ["Cros Val", "Cros Val*"]
        truth = np.ravel(cold["y_true"])
        points = np.ravel(cold["y_pred"])
        labels = np.unique(truth)
        expected = np.asarray([points[truth == label].mean() for label in labels])
        rmse = float(np.sqrt(np.mean((labels - expected) ** 2)))
        assert table.loc["Cros Val*", "Aggregated"] == "y"
        assert table.loc["Cros Val*", "Nsample"] == len(labels)
        assert table.loc["Cros Val*", "RMSE"] == pytest.approx(rmse, abs=5e-4)


    def test_aggregated_predictions_have_fewer_samples(self):
        """Test that aggregated predictions have fewer samples than raw predictions."""
        # Create sample predictions
        n_reps = 3
        n_unique = 15
        n_total = n_unique * n_reps

        np.random.seed(42)
        y_true = np.random.rand(n_total) * 10
        y_pred = y_true + np.random.randn(n_total) * 0.5
        group_ids = np.repeat(np.arange(n_unique), n_reps)

        # Aggregate predictions
        result = Predictions.aggregate(y_pred=y_pred, group_ids=group_ids, y_true=y_true)

        # Aggregated should have n_unique samples
        assert len(result['y_pred']) == n_unique
        assert len(result['y_true']) == n_unique


class TestAnalyzerCustomAggregationCharts:
    """Verify analyzer charts use custom aggregation columns end-to-end."""

    @pytest.mark.parametrize("reopen", [False, True])
    def test_regression_plots_render_raw_and_custom_aggregated_variants(self, tmp_path, reopen):
        """Regression chart families should build raw + custom aggregated plots."""
        data_path = tmp_path / "regression_custom_agg"
        data_path.mkdir()
        _write_repeated_regression_dataset(data_path)

        dataset_config = _repeated_dataset_config(data_path, aggregate="lot_id" if reopen else None)
        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=3)},
            {"model": PLSRegression(n_components=5)},
            {"model": RandomForestRegressor(n_estimators=10, random_state=42)},
        ]

        project = tmp_path / "workspace"
        with nirs4all.run(
            PipelineConfigs(pipeline, "test_chart_custom_agg_reg"), dataset_config, engine="dag-ml",
            workspace_path=project, save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            live = result.predictions
        with Predictions.from_workspace(project) as cold:
            assert {row["id"] for row in cold.to_dicts()} == {row["id"] for row in live.to_dicts()}
            if not reopen:
                assert all("lot_id" not in row["metadata"] for row in cold.to_dicts())
            predictions = cold if reopen else live
            analyzer = PredictionAnalyzer(predictions)

        figures = []
        try:
            view = {"display_partition": "test", "score_scope": "refit"}
            raw_top_k = analyzer.plot_top_k(k=2, aggregate=False, **view)
            figures.extend(raw_top_k if isinstance(raw_top_k, list) else [raw_top_k])
            top_k = analyzer.plot_top_k(k=2, aggregate="lot_id", **view)
            histogram = analyzer.plot_histogram(display_metric="rmse", aggregate="lot_id")
            heatmap = analyzer.plot_heatmap("partition", "model_name", rank_metric="rmse", display_metric="rmse", aggregate="lot_id")
            candlestick = analyzer.plot_candlestick("model_name", display_metric="rmse", aggregate="lot_id")

            figures.extend(top_k if isinstance(top_k, list) else [top_k])
            figures.extend(histogram if isinstance(histogram, list) else [histogram])
            figures.extend(heatmap if isinstance(heatmap, list) else [heatmap])
            figures.extend(candlestick if isinstance(candlestick, list) else [candlestick])

            assert not isinstance(top_k, list)
            assert not isinstance(histogram, list)
            assert not isinstance(heatmap, list)
            assert not isinstance(candlestick, list)

            assert "lot_id" in top_k._suptitle.get_text()
            assert "lot_id" in histogram.axes[0].get_title()
            assert "lot_id" in heatmap.axes[0].get_title()
            assert "lot_id" in candlestick.axes[0].get_title()
            assert not isinstance(raw_top_k, list)
            candidates = predictions.filter_predictions(partition="test", fold_id="final")
            physical_lots = pd.read_csv(data_path / "Mval.csv", sep=";")["lot_id"].to_numpy()
            expected = []
            for row in candidates:
                idx = np.asarray(row["sample_indices"]) - 36
                assert sorted(idx) == list(range(12))
                lots = physical_lots[idx]
                keys = np.unique(lots)
                truth, points = (np.ravel(row[field]) for field in ("y_true", "y_pred"))
                raw = np.column_stack((truth, points))
                grouped = np.array([raw[lots == key].mean(axis=0) for key in keys])
                expected.append((row["model_name"], raw, grouped))
            for figure, aggregated in ((raw_top_k, False), (top_k, True)):
                axes = [ax for ax in figure.axes if ax.get_ylabel() == "Predicted Values"]
                assert len(axes) == 2
                for ax in axes:
                    (artist,) = ax.collections
                    observed = np.asarray(artist.get_offsets())
                    name = ax.get_title().splitlines()[0]
                    assert observed.shape == ((2 if aggregated else 12), 2)
                    assert any(
                        name == model and np.allclose(observed, grouped if aggregated else raw, rtol=0, atol=1e-10)
                        for model, raw, grouped in expected
                    )
            assert "not applied" not in top_k._suptitle.get_text()
            for row in candidates:
                idx = np.asarray(row["sample_indices"]) - 36
                np.testing.assert_array_equal(row["metadata"]["lot_id"], physical_lots[idx])
        finally:
            for fig in figures:
                plt.close(fig)

    @pytest.mark.parametrize("reopen", [False, True])
    def test_classification_confusion_matrix_renders_custom_aggregated_variant(self, tmp_path, reopen):
        """Confusion-matrix plots should also honor custom aggregation columns."""
        data_path = tmp_path / "classification_custom_agg"
        data_path.mkdir()
        _write_repeated_classification_dataset(data_path)

        dataset_config = _repeated_dataset_config(data_path, task_type="multiclass_classification", aggregate="lot_id" if reopen else None)
        pipeline = [
            StandardScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": RandomForestClassifier(max_depth=6, random_state=42)},
            {"model": RandomForestClassifier(max_depth=10, random_state=42)},
        ]

        project = tmp_path / "workspace"
        with nirs4all.run(
            PipelineConfigs(pipeline, "test_chart_custom_agg_clf"), dataset_config, engine="dag-ml",
            workspace_path=project, save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            live = result.predictions
        with Predictions.from_workspace(project) as cold:
            assert {row["id"] for row in cold.to_dicts()} == {row["id"] for row in live.to_dicts()}
            if not reopen:
                assert all("lot_id" not in row["metadata"] for row in cold.to_dicts())
            predictions = cold if reopen else live
            analyzer = PredictionAnalyzer(predictions)

        figures = []
        try:
            confusion = analyzer.plot_confusion_matrix(k=2, aggregate="lot_id")
            figures.extend(confusion if isinstance(confusion, list) else [confusion])

            assert not isinstance(confusion, list)
            assert "lot_id" in confusion._suptitle.get_text()
            raw_figure = analyzer.plot_confusion_matrix(k=2, aggregate=False)
            figures.extend(raw_figure if isinstance(raw_figure, list) else [raw_figure])
            assert not isinstance(raw_figure, list)
            physical_lots = pd.read_csv(data_path / "Mval.csv", sep=";")["lot_id"].to_numpy()
            expected = []
            for row in predictions.filter_predictions(partition="test", fold_id="final"):
                idx = np.asarray(row["sample_indices"]) - 36
                assert sorted(idx) == list(range(18))
                lots = physical_lots[idx]
                keys = np.unique(lots)
                truth, points = (np.ravel(row[field]) for field in ("y_true", "y_pred"))
                probabilities = np.asarray(row["y_proba"])
                classes = row["result_metadata"]["dagml_projection"]["classification_axis"]["class_labels"]
                assert np.all(truth == 2) and len(classes) == probabilities.shape[1] == 2
                grouped_truth = np.asarray([truth[lots == key][0] for key in keys])
                grouped_points = np.asarray([classes[probabilities[lots == key].mean(axis=0).argmax()] for key in keys])
                expected.append((confusion_matrix(truth, points), confusion_matrix(grouped_truth, grouped_points)))
            for figure, aggregated in ((raw_figure, False), (confusion, True)):
                matrices = [np.asarray(image.get_array()) for ax in figure.axes if ax.get_ylabel() == "True label" for image in ax.images]
                assert matrices
                for matrix in matrices:
                    assert int(matrix.sum()) == (3 if aggregated else 18)
                    assert any(np.array_equal(matrix, pair[int(aggregated)]) for pair in expected)
        finally:
            for fig in figures:
                plt.close(fig)


def _group_means(raw):
    labels = np.asarray(raw["metadata"]["sample_id"])
    keys = np.unique(labels)
    truth, points = (np.ravel(raw[field]) for field in ("y_true", "y_pred"))
    return keys, np.asarray([truth[labels == key].mean() for key in keys]), np.asarray([points[labels == key].mean() for key in keys])


def _expected_pls_refit(data_path):
    train_x, train_y, test_x = (
        pd.read_csv(data_path / f"{name}.csv.gz", header=None, sep=";").to_numpy(dtype=np.float32)
        for name in ("Xcal", "Ycal", "Xval")
    )
    estimator = make_pipeline(MinMaxScaler(), PLSRegression(n_components=3))
    return np.ravel(estimator.fit(train_x, train_y).predict(test_x))


class TestAggregationEndToEnd:
    """End-to-end tests verifying aggregated scores are correct and survive store reload."""

    @pytest.fixture
    def repetition_data(self, tmp_path):
        """Create synthetic NIRS data with 20 unique samples x 4 repetitions."""
        np.random.seed(42)
        n_unique = 20
        n_reps = 4
        n_wavelengths = 50
        n_train = int(n_unique * 0.75)  # 15 unique train samples
        n_test = n_unique - n_train  # 5 unique test samples

        # Generate base spectra and targets
        X_base = np.random.randn(n_unique, n_wavelengths)
        y_base = np.random.rand(n_unique) * 10 + 5

        def expand(X_base, y_base, prefix, start_idx=0):
            X_all, y_all, sample_ids = [], [], []
            for i in range(len(X_base)):
                for r in range(n_reps):
                    # Add significant noise per repetition so aggregation changes scores
                    noise = np.random.randn(n_wavelengths) * 0.5
                    X_all.append(X_base[i] + noise)
                    y_all.append(y_base[i])
                    sample_ids.append(f"{prefix}{start_idx + i:03d}")
            return np.array(X_all), np.array(y_all), sample_ids

        X_train, y_train, train_ids = expand(X_base[:n_train], y_base[:n_train], "S")
        X_test, y_test, test_ids = expand(X_base[n_train:], y_base[n_train:], "T")

        data_path = tmp_path / "rep_data"
        data_path.mkdir()

        pd.DataFrame(X_train).to_csv(data_path / "Xcal.csv.gz", index=False, header=False, compression='gzip', sep=';')
        pd.DataFrame(y_train).to_csv(data_path / "Ycal.csv.gz", index=False, header=False, compression='gzip', sep=';')
        pd.DataFrame({"sample_id": train_ids}).to_csv(data_path / "Mcal.csv", index=False, sep=';')

        pd.DataFrame(X_test).to_csv(data_path / "Xval.csv.gz", index=False, header=False, compression='gzip', sep=';')
        pd.DataFrame(y_test).to_csv(data_path / "Yval.csv.gz", index=False, header=False, compression='gzip', sep=';')
        pd.DataFrame({"sample_id": test_ids}).to_csv(data_path / "Mval.csv", index=False, sep=';')

        return data_path, n_train, n_test, n_reps

    def _make_dataset_config(self, data_path):
        return DatasetConfigs(
            {
                "train_x": str(data_path / "Xcal.csv.gz"),
                "train_y": str(data_path / "Ycal.csv.gz"),
                "train_m": str(data_path / "Mcal.csv"),
                "test_x": str(data_path / "Xval.csv.gz"),
                "test_y": str(data_path / "Yval.csv.gz"),
                "test_m": str(data_path / "Mval.csv"),
                "train_x_params": {"has_header": False},
                "train_y_params": {"has_header": False},
                "train_m_params": {"has_header": True},
                "test_x_params": {"has_header": False},
                "test_y_params": {"has_header": False},
                "test_m_params": {"has_header": True},
            },
            repetition="sample_id",
        )

    def _make_pipeline_config(self):
        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=3)},
        ]
        return PipelineConfigs(pipeline, "test_e2e_agg")

    def test_aggregated_score_differs_from_raw(self, repetition_data):
        """Aggregated test_score must differ from raw test_score.

        top() by default returns test-partition entries (display_partition='test'),
        so aggregation updates test_score from the aggregated test arrays.
        """
        data_path, _, _, _ = repetition_data

        dataset_config = self._make_dataset_config(data_path)
        pipeline_config = self._make_pipeline_config()

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            predictions = result.predictions

        top_raw = predictions.top(1, rank_metric='rmse', score_scope='refit', by_repetition=False)
        top_agg = predictions.top(1, rank_metric='rmse', score_scope='refit', by_repetition='sample_id')

        assert len(top_raw) > 0, "Raw top() returned empty"
        assert len(top_agg) > 0, "Aggregated top() returned empty"

        # Refit entries carry test-partition arrays, so check test_score
        raw_test = top_raw[0].get('test_score')
        agg_test = top_agg[0].get('test_score')

        assert raw_test is not None and np.isfinite(raw_test), f"Raw test_score invalid: {raw_test}"
        assert agg_test is not None and np.isfinite(agg_test), f"Agg test_score invalid: {agg_test}"
        assert agg_test != raw_test, (
            f"Aggregated test_score ({agg_test}) must differ from raw ({raw_test}). "
            f"Score recomputation after aggregation is broken."
        )
        assert top_agg[0].get('aggregated', False), "Result must be marked as aggregated"

        raw, grouped = top_raw[0], top_agg[0]
        assert grouped["id"] == raw["id"]
        positions = np.asarray(raw["sample_indices"])
        assert len(set(raw["metadata"]["physical_sample_id"])) == len(positions) == 20
        expected = _expected_pls_refit(data_path)[positions - 60]
        np.testing.assert_allclose(np.ravel(raw["y_pred"]), expected, rtol=0, atol=1e-6)
        _, truth, points = _group_means(raw)
        np.testing.assert_allclose(np.ravel(grouped["y_pred"]), points, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.ravel(grouped["y_true"]), truth, rtol=0, atol=1e-12)
        assert raw_test == pytest.approx(np.sqrt(np.mean((np.ravel(raw["y_true"]) - expected) ** 2)), abs=1e-6)
        assert agg_test == pytest.approx(np.sqrt(np.mean((truth - points) ** 2)), abs=1e-12)

        (fold,) = predictions.filter_predictions(partition="val", fold_id="0")
        (grouped_fold,) = predictions.top(
            1, rank_metric="rmse", rank_partition="val", display_partition="val", fold_id="0",
            score_scope="folds", by_repetition="sample_id",
        )
        _, fold_truth, fold_points = _group_means(fold)
        assert grouped_fold["id"] == fold["id"]
        expected_score = np.sqrt(np.mean((fold_truth - fold_points) ** 2))
        assert not np.isclose(expected_score, fold["val_score"], atol=1e-8, rtol=0)
        assert grouped_fold["val_score"] == pytest.approx(expected_score, abs=1e-12)

    def test_aggregated_result_has_fewer_samples(self, repetition_data):
        """Aggregated y_pred must have fewer elements than raw y_pred."""
        data_path, _, _, n_reps = repetition_data

        dataset_config = self._make_dataset_config(data_path)
        pipeline_config = self._make_pipeline_config()

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            predictions = result.predictions

        top_raw = predictions.top(1, rank_metric='rmse', score_scope='refit', by_repetition=False)
        top_agg = predictions.top(1, rank_metric='rmse', score_scope='refit', by_repetition='sample_id')

        raw_y_pred = top_raw[0].get('y_pred')
        agg_y_pred = top_agg[0].get('y_pred')

        assert raw_y_pred is not None, "Raw y_pred is None"
        assert agg_y_pred is not None, "Aggregated y_pred is None"
        assert len(agg_y_pred) < len(raw_y_pred), (
            f"Aggregated y_pred ({len(agg_y_pred)}) should have fewer samples "
            f"than raw ({len(raw_y_pred)})"
        )
        # With n_reps repetitions, aggregated count should be raw / n_reps
        assert len(agg_y_pred) == len(raw_y_pred) // n_reps == 5
        keys, truth, points = _group_means(top_raw[0])
        assert keys.tolist() == ["T000", "T001", "T002", "T003", "T004"]
        np.testing.assert_allclose(np.ravel(agg_y_pred), points, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.ravel(top_agg[0]["y_true"]), truth, rtol=0, atol=1e-12)

    def test_store_reload_preserves_aggregation(self, repetition_data, tmp_path):
        """Aggregation must work after reloading predictions from the store."""
        data_path, _, _, _ = repetition_data

        ws_path = tmp_path / "workspace"
        ws_path.mkdir()

        dataset_config = self._make_dataset_config(data_path)
        pipeline_config = self._make_pipeline_config()

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", workspace_path=ws_path,
            save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            predictions = result.predictions

        # Get aggregated score from in-memory predictions (test-partition entry)
        top_agg_mem = predictions.top(1, rank_metric='rmse', by_repetition='sample_id')
        assert len(top_agg_mem) > 0
        agg_test_mem = top_agg_mem[0].get('test_score')
        assert agg_test_mem is not None and np.isfinite(agg_test_mem)

        assert (ws_path / "catalog.sqlite").is_file()
        assert not (ws_path / "store.sqlite").exists()
        reloaded = Predictions.from_workspace(ws_path)

        top_agg_reload = reloaded.top(1, rank_metric='rmse', by_repetition='sample_id')
        assert len(top_agg_reload) > 0, "Reloaded aggregated top() returned empty"

        agg_test_reload = top_agg_reload[0].get('test_score')
        assert agg_test_reload is not None and np.isfinite(agg_test_reload), (
            f"Reloaded aggregated test_score invalid: {agg_test_reload}"
        )
        assert top_agg_reload[0].get('aggregated', False), "Reloaded result must be marked as aggregated"

        assert abs(agg_test_mem - agg_test_reload) < 1e-6
        np.testing.assert_array_equal(top_agg_mem[0]["y_pred"], top_agg_reload[0]["y_pred"])
        np.testing.assert_array_equal(top_agg_mem[0]["y_true"], top_agg_reload[0]["y_true"])
        assert top_agg_mem[0]["id"] == top_agg_reload[0]["id"]
        with open_workspace(ws_path) as workspace:
            (entry,) = workspace.runs()
            manifest = workspace.experiment(entry["run_id"]).view["manifest"]
            assert "independent_units" not in manifest

    def test_store_reload_preserves_repetition_context_for_aggregate_true(self, repetition_data, tmp_path):
        """PredictionAnalyzer should resolve aggregate=True from repetition context after reload."""
        data_path, _, _, _ = repetition_data

        ws_path = tmp_path / "workspace"
        ws_path.mkdir()

        dataset_config = self._make_dataset_config(data_path)
        pipeline_config = self._make_pipeline_config()

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", workspace_path=ws_path,
            save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            predictions = result.predictions

        live_analyzer = PredictionAnalyzer(predictions)
        live_fig = live_analyzer.plot_top_k(k=2, rank_metric="rmse", aggregate=True)
        live_figures = live_fig if isinstance(live_fig, list) else [live_fig]

        reloaded = Predictions.from_workspace(ws_path)
        assert reloaded.repetition_column == "sample_id"

        reloaded_analyzer = PredictionAnalyzer(reloaded)
        reloaded_fig = reloaded_analyzer.plot_top_k(k=2, rank_metric="rmse", aggregate=True)
        reloaded_figures = reloaded_fig if isinstance(reloaded_fig, list) else [reloaded_fig]

        try:
            assert live_analyzer.default_aggregate is None
            assert reloaded_analyzer.default_aggregate is None
            assert len(live_figures) == 1
            assert len(reloaded_figures) == 1
            assert "aggregated by sample_id" in live_figures[0]._suptitle.get_text()
            assert "aggregated by sample_id" in reloaded_figures[0]._suptitle.get_text()
        finally:
            for fig in [*live_figures, *reloaded_figures]:
                plt.close(fig)

    def test_store_reload_explicit_aggregate_works_without_context(self, repetition_data, tmp_path):
        """Explicit aggregation should work even if dataset context is unavailable."""
        data_path, _, _, _ = repetition_data

        ws_path = tmp_path / "workspace"
        ws_path.mkdir()

        dataset_config = self._make_dataset_config(data_path)
        pipeline_config = self._make_pipeline_config()

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", workspace_path=ws_path,
            save_artifacts=False, save_charts=False, verbose=0,
        ):
            pass

        reloaded = Predictions.from_workspace(ws_path)
        # Simulate a fresh install / portable context where aggregate metadata
        # is not available and the user must pass the aggregate column explicitly.
        reloaded.set_repetition_column(None)
        reloaded.set_aggregate_context(None)

        top_explicit = reloaded.top(1, rank_metric="rmse", by_repetition="sample_id")
        assert len(top_explicit) > 0
        assert top_explicit[0].get("aggregated", False)

        analyzer = PredictionAnalyzer(reloaded)
        figures = analyzer.plot_top_k(k=2, rank_metric="rmse", aggregate="sample_id")
        figure_list = figures if isinstance(figures, list) else [figures]
        try:
            assert len(figure_list) == 1
            assert "aggregated by sample_id" in figure_list[0]._suptitle.get_text()
        finally:
            for fig in figure_list:
                plt.close(fig)

    def test_store_reload_preserves_variant_step_idx_lookup(self, repetition_data, tmp_path):
        """Aggregated twins must retain the chain of same-name model variants."""
        data_path, _, _, _ = repetition_data

        ws_path = tmp_path / "workspace"
        ws_path.mkdir()

        dataset_config = self._make_dataset_config(data_path)
        pipeline_config = PipelineConfigs(
            [
                MinMaxScaler(),
                ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
                {"model": PLSRegression(n_components=3)},
                {"model": PLSRegression(n_components=5)},
                {"model": PLSRegression(n_components=10)},
            ],
            "test_e2e_agg_same_name_variants",
        )

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", workspace_path=ws_path,
            save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            live = result.predictions.to_dicts()
        reloaded = Predictions.from_workspace(ws_path)
        assert {row["id"]: row["step_idx"] for row in reloaded.to_dicts()} == {
            row["id"]: row["step_idx"] for row in live
        }
        final_rows = reloaded.iter_entries("final")
        final_agg_rows = reloaded.iter_entries("final_agg")
        expected_steps = {3, 4, 5}

        assert {row["step_idx"] for row in final_rows} == expected_steps
        assert {row["step_idx"] for row in final_agg_rows} == expected_steps
        assert len(final_rows) == 2 * len(expected_steps)
        assert len(final_agg_rows) == 2 * len(expected_steps)
        assert {
            (row["step_idx"], row["chain_id"])
            for row in final_rows
        } == {
            (row["step_idx"], row["chain_id"])
            for row in final_agg_rows
        }

        x, y, held_out = (
            pd.read_csv(data_path / f"{name}.csv.gz", header=None, sep=";").to_numpy(dtype=np.float32)
            for name in ("Xcal", "Ycal", "Xval")
        )
        finals = {(row["step_idx"], row["partition"]): row for row in final_rows}
        assert len({row["chain_id"] for row in final_rows}) == 3
        for step, components in ((3, 3), (4, 5), (5, 10)):
            raw = finals[step, "test"]
            indices = np.asarray(raw["sample_indices"]) - len(x)
            expected = np.ravel(make_pipeline(MinMaxScaler(), PLSRegression(components)).fit(x, y).predict(held_out))
            np.testing.assert_allclose(np.ravel(raw["y_pred"]), expected[indices], rtol=0, atol=1e-6)
            (twin,) = [row for row in final_agg_rows if (row["step_idx"], row["partition"]) == (step, "test")]
            assert twin["result_metadata"]["aggregate_evidence"]["source_prediction_id"] == raw["id"]
            _, truth, points = _group_means(raw)
            np.testing.assert_allclose(np.ravel(twin["y_true"]), truth, rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.ravel(twin["y_pred"]), points, rtol=0, atol=1e-12)

        matched = reloaded.top(
            1,
            rank_metric="rmse",
            rank_partition="test",
            display_partition="test",
            score_scope="refit",
            by_repetition=True,
            model_name="PLSRegression",
            step_idx=3,
        )

        assert len(matched) == 1
        assert matched[0]["step_idx"] == 3
        assert matched[0].get("aggregated", False)

    def test_one_validation_specimen_keeps_rmse_without_an_r2(self, repetition_data, tmp_path):
        data_path, _, _, n_reps = repetition_data
        pipeline = [ShuffleSplit(n_splits=2, test_size=1, random_state=5), PLSRegression(n_components=3)]
        project = tmp_path / "workspace"
        with nirs4all.run(
            pipeline, self._make_dataset_config(data_path), workspace_path=project, save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            live = result.predictions
        with Predictions.from_workspace(project) as cold:
            for predictions in (live, cold):
                (raw,) = predictions.filter_predictions(partition="val", fold_id="0")
                (view,) = predictions.filter_predictions(partition="val", fold_id="0_agg")
                assert raw["n_samples"] == n_reps and view["n_samples"] == 1
                assert len(set(raw["metadata"]["sample_id"])) == 1
                expected = abs(np.mean(raw["y_pred"]) - np.mean(raw["y_true"]))
                assert view["scores"]["val"]["rmse"] == pytest.approx(expected, abs=1e-12)
                assert "r2" not in view["scores"]["val"]
                assert view["result_metadata"]["aggregate_evidence"]["selection_score"] is False

    @pytest.mark.parametrize("fusion", ["rep_to_pp", "rep_to_sources"])
    def test_fused_reports_keep_specimen_labels_after_reopening(self, tmp_path, repetition_data, fusion):
        from nirs4all.pipeline.dagml.identity import mint_identity

        data_path, n_train, n_test, n_reps = repetition_data
        dataset = self._make_dataset_config(data_path).get_dataset_at(0)
        raw = mint_identity(dataset)
        scan_ids = {raw.to_wire(i) for i in range((n_train + n_test) * n_reps)}
        labels = [f"S{i:03d}" for i in range(n_train)] + [f"T{i:03d}" for i in range(n_test)]
        truth = np.concatenate([
            np.loadtxt(data_path / f"Y{partition}.csv.gz", delimiter=";")[::n_reps] for partition in ("cal", "val")
        ])
        splitter = ShuffleSplit(n_splits=2, test_size=0.1, random_state=42)
        pipeline = [{fusion: "sample_id"}, StandardScaler(), splitter, {"model": PLSRegression(n_components=3)}]
        project = tmp_path / "workspace"
        with nirs4all.run(pipeline, dataset, workspace_path=project, save_artifacts=False, save_charts=False, verbose=0) as result:
            live = result.predictions

        with Predictions.from_workspace(project) as cold:
            for fold, (train, validation) in enumerate(splitter.split(np.arange(n_train))):
                for partition, positions in (("train", train), ("val", validation), ("test", np.arange(n_train, n_train + n_test))):
                    observations = []
                    for predictions in (live, cold):
                        (row,) = predictions.filter_predictions(partition=partition, fold_id=str(fold))
                        ids = np.asarray(row["sample_indices"])
                        np.testing.assert_array_equal(np.sort(ids), np.sort(positions))
                        np.testing.assert_array_equal(row["metadata"]["sample_id"], np.asarray(labels)[ids])
                        np.testing.assert_allclose(np.ravel(row["y_true"]), truth[ids], rtol=1e-7, atol=0)
                        physical = list(row["metadata"]["physical_sample_id"])
                        assert len(set(physical)) == len(positions) and scan_ids.isdisjoint(physical)
                        observations.append(dict(zip(ids, physical, strict=True)))
                    assert observations[0] == observations[1]

    def test_repetition_no_leakage_across_folds(self, repetition_data):
        """All repetitions of the same sample must stay in the same CV fold.

        If sample S001 has 4 repetitions, all 4 must be in train OR val
        for each fold — never split across both.
        """
        data_path, n_train, _, n_reps = repetition_data

        dataset_config = self._make_dataset_config(data_path)
        pipeline_config = self._make_pipeline_config()

        with nirs4all.run(
            pipeline_config, dataset_config, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            predictions = result.predictions

        labels = pd.read_csv(data_path / "Mcal.csv", sep=";")["sample_id"].to_numpy()
        specimens = np.asarray(list(dict.fromkeys(labels)))
        assert len(specimens) == n_train
        folds = ShuffleSplit(n_splits=3, test_size=0.25, random_state=42).split(specimens)
        for index, (train, validation) in enumerate(folds):
            (train_row,) = predictions.filter_predictions(partition="train", fold_id=str(index))
            (val_row,) = predictions.filter_predictions(partition="val", fold_id=str(index))
            train_ids = np.asarray(train_row["metadata"]["sample_id"])
            val_ids = np.asarray(val_row["metadata"]["sample_id"])
            assert set(train_ids) == set(specimens[train])
            assert set(val_ids) == set(specimens[validation])
            assert set(train_ids).isdisjoint(val_ids)
            assert all(np.sum(train_ids == sid) == n_reps for sid in specimens[train])
            assert all(np.sum(val_ids == sid) == n_reps for sid in specimens[validation])
            for row, expected_ids in ((train_row, train_ids), (val_row, val_ids)):
                positions = np.asarray(row["sample_indices"])
                np.testing.assert_array_equal(labels[positions], expected_ids)
                assert len(set(row["metadata"]["physical_sample_id"])) == len(positions)

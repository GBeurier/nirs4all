"""
Integration tests for dataset-level aggregation by sample ID.

Tests Phase 3 of the aggregation feature: Pipeline Integration.
Verifies that aggregation settings propagate correctly from DatasetConfigs
through the pipeline to the stored rows.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

import nirs4all
from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from tests._core_reads import lines
from tests.fixtures.data_generators import SyntheticNIRSDataGenerator
from tests.fixtures.data_generators import TestDataManager as DataManager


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

        dataset = dataset_config.get_dataset_at(0)
        assert dataset.aggregate == "sample_id"

    def test_the_target_does_not_name_the_samples(self, repeated_regression):
        """`aggregate=True` joined the rows with the same target, which can be two samples. It is refused."""

        config = {
            "train_x": str(repeated_regression / "Xcal.csv.gz"),
            "train_y": str(repeated_regression / "Ycal.csv.gz"),
            "aggregate": True
        }

        with pytest.raises(ValueError, match="the target does not name the samples"):
            DatasetConfigs(config)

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

        pipeline_config = pipeline

        result = nirs4all.run(
            pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0,
        )

        (raw,) = lines(result.models.score_on("scan"), partition="cv", fold="fold0")
        grouped = result.best.average_scans().predictions("cv", "fold0")
        labels, truth, points = _group_means(raw, _specimens(repeated_regression, "Mcal.csv.gz"))
        assert len(labels) < len(raw["predicted"])
        np.testing.assert_allclose(grouped.measured, truth, rtol=0, atol=1e-12)
        np.testing.assert_allclose(grouped.predicted, points, rtol=0, atol=1e-12)

        # Verify we got predictions
        assert len(result.models) > 0

        # Verify the pipeline completed successfully
        assert np.isfinite(result.best.score())
        # There is no test score when no test partition exists in the dataset
        assert np.isnan(result.best.score(partition="test"))

    def test_spectro_dataset_aggregate_property(self):
        """Test SpectroDataset aggregate property setter and getter."""
        dataset = SpectroDataset("test_dataset")

        # Default should be None
        assert dataset.aggregate is None

        # Set via string
        dataset.set_aggregate("sample_id")
        assert dataset.aggregate == "sample_id"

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

        pipeline_config = pipeline

        result = nirs4all.run(
            pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0,
        )

        (raw,) = lines(result, partition="cv", fold="fold0")
        points, truth = (np.ravel(raw[key]) for key in ("predicted", "measured"))
        assert len(points) == len(set(raw["sample_ids"]))
        expected = np.sqrt(np.mean(np.square(points - truth)))
        assert raw["score"] == pytest.approx(expected, abs=1e-12)
        assert result.best.score_on("scan").score() == pytest.approx(result.best.score(), rel=1e-12)

        # Should work normally
        assert len(result.models) > 0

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

        assert [dataset_config.get_dataset_at(index).aggregate for index in (0, 1)] == ["sample_id", "batch_id"]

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

        pipeline_config = pipeline

        result = nirs4all.run(
            pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0,
        )

        (raw,) = lines(result.models.score_on("scan"), partition="cv", fold="fold0")
        grouped = result.best.average_scans().predictions("cv", "fold0")
        _, expected_truth, expected_points = _group_means(raw, _specimens(repeated_regression, "Mcal.csv.gz"))
        assert len(expected_truth) < len(raw["measured"])
        np.testing.assert_allclose(grouped.measured, expected_truth, rtol=0, atol=1e-12)
        np.testing.assert_allclose(grouped.predicted, expected_points, rtol=0, atol=1e-12)
        assert len(result.models) > 0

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

        pipeline_config = pipeline

        result = nirs4all.run(
            pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0,
        )

        (raw,) = lines(result.models.score_on("scan"), partition="cv", fold="fold0")
        grouped = result.best.average_scans().predictions("cv", "fold0")
        _, expected_truth, expected_points = _group_means(raw, _specimens(repeated_regression, "Mcal.csv.gz"))
        assert len(expected_truth) < len(raw["measured"])
        np.testing.assert_allclose(grouped.measured, expected_truth, rtol=0, atol=1e-12)
        np.testing.assert_allclose(grouped.predicted, expected_points, rtol=0, atol=1e-12)

    def test_repetition_with_explicit_aggregate_override(self, repeated_regression):
        """The scores can join the scans by another column than the one that keeps them in one fold."""
        metadata = pd.read_csv(repeated_regression / "Mcal.csv.gz", sep=";")
        batches = np.array([f"B{row // 16:03d}" for row in range(len(metadata))])
        metadata.assign(batch=batches).to_csv(repeated_regression / "Mcal.csv.gz", index=False, sep=";")
        config = {
            "train_x": str(repeated_regression / "Xcal.csv.gz"),
            "train_y": str(repeated_regression / "Ycal.csv.gz"),
            "train_group": str(repeated_regression / "Mcal.csv.gz"),
        }

        dataset_config = DatasetConfigs(
            config,
            repetition="sample_id",
            aggregate="batch",
        )

        pipeline = [
            MinMaxScaler(),
            ShuffleSplit(n_splits=2, test_size=0.25, random_state=42),
            {"model": PLSRegression(n_components=5)},
        ]

        pipeline_config = pipeline

        result = nirs4all.run(
            pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0,
        )

        # The report override leaves the repetition constraint intact.
        (raw,) = lines(result.models.score_on("scan"), partition="cv", fold="fold0")
        grouped = result.best.average_scans("batch").predictions("cv", "fold0")
        validated = pd.DataFrame({"batch": batches[raw["positions"]], "true": np.ravel(raw["measured"]), "predicted": np.ravel(raw["predicted"])})
        expected = validated.groupby("batch").mean()
        assert len(expected) < len(set(metadata["sample_id"][raw["positions"]]))
        np.testing.assert_allclose(grouped.measured, expected["true"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(grouped.predicted, expected["predicted"], rtol=0, atol=1e-12)


def _specimens(folder, *files):
    return np.concatenate([pd.read_csv(folder / name, sep=";")["sample_id"].to_numpy() for name in files])


def _group_means(raw, specimens):
    labels = specimens[np.asarray(raw["positions"])]
    keys = np.unique(labels)
    truth, points = (np.ravel(raw[field]) for field in ("measured", "predicted"))
    return keys, np.asarray([truth[labels == key].mean() for key in keys]), np.asarray([points[labels == key].mean() for key in keys])


def _expected_pls_refit(data_path):
    train_x, train_y, test_x = (
        pd.read_csv(data_path / f"{name}.csv.gz", header=None, sep=";").to_numpy(dtype=np.float64)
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
        return pipeline

    def test_aggregated_score_differs_from_raw(self, repetition_data):
        """The test score by sample differs from the one by scan."""
        data_path, _, _, n_reps = repetition_data

        dataset_config = self._make_dataset_config(data_path)
        pipeline_config = self._make_pipeline_config()

        result = nirs4all.run(
            pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0,
        )

        joined = result.best.average_scans("sample_id")
        raw_test, agg_test = result.best.score_on("scan").score("test.rmse"), joined.score("test.rmse")
        assert np.isfinite([raw_test, agg_test]).all() and agg_test != raw_test

        (raw,), grouped = lines(result.models.score_on("scan"), partition="test", fold="refit"), joined.predictions("test")
        positions = np.asarray(raw["positions"])
        assert len(set(raw["sample_ids"])) == len(positions) == 20
        expected = _expected_pls_refit(data_path)[positions - 60]
        np.testing.assert_allclose(np.ravel(raw["predicted"]), expected, rtol=0, atol=1e-6)
        assert len(grouped) == len(raw["predicted"]) // n_reps == 5
        keys, truth, points = _group_means(raw, _specimens(data_path, "Mcal.csv", "Mval.csv"))
        assert keys.tolist() == ["T000", "T001", "T002", "T003", "T004"]
        np.testing.assert_allclose(grouped.predicted, points, rtol=0, atol=1e-12)
        np.testing.assert_allclose(grouped.measured, truth, rtol=0, atol=1e-12)
        assert raw_test == pytest.approx(np.sqrt(np.mean((np.ravel(raw["measured"]) - expected) ** 2)), abs=1e-6)
        assert agg_test == pytest.approx(np.sqrt(np.mean((truth - points) ** 2)), abs=1e-12)

        (fold,) = lines(result, partition="cv", fold="fold0")
        (scans,) = lines(result.models.score_on("scan"), partition="cv", fold="fold0")
        _, fold_truth, fold_points = _group_means(scans, _specimens(data_path, "Mcal.csv", "Mval.csv"))
        expected_score = np.sqrt(np.mean((fold_truth - fold_points) ** 2))
        assert not np.isclose(expected_score, scans["score"], atol=1e-8, rtol=0)
        assert fold["score"] == pytest.approx(expected_score, abs=1e-12)

    def test_repetition_no_leakage_across_folds(self, repetition_data):
        """All repetitions of the same sample must stay in the same CV fold.

        If sample S001 has 4 repetitions, all 4 must be in train OR val
        for each fold — never split across both.
        """
        data_path, n_train, _, n_reps = repetition_data

        dataset_config = self._make_dataset_config(data_path)
        pipeline_config = self._make_pipeline_config()

        result = nirs4all.run(
            pipeline_config, dataset_config, save_artifacts=False, save_charts=False, verbose=0, keep_predictions="all",
        )
        scans = result.models.score_on("scan")

        labels = pd.read_csv(data_path / "Mcal.csv", sep=";")["sample_id"].to_numpy()
        specimens = np.asarray(list(dict.fromkeys(labels)))
        assert len(specimens) == n_train
        folds = ShuffleSplit(n_splits=3, test_size=0.25, random_state=42).split(specimens)
        for index, (train, validation) in enumerate(folds):
            (train_row,) = lines(scans, partition="train", fold=f"fold{index}")
            (val_row,) = lines(scans, partition="cv", fold=f"fold{index}")
            train_ids, val_ids = (labels[np.asarray(row["positions"])] for row in (train_row, val_row))
            assert set(train_ids) == set(specimens[train])
            assert set(val_ids) == set(specimens[validation])
            assert set(train_ids).isdisjoint(val_ids)
            assert all(np.sum(train_ids == sid) == n_reps for sid in specimens[train])
            assert all(np.sum(val_ids == sid) == n_reps for sid in specimens[validation])
            assert all(len(set(row["sample_ids"])) == len(row["positions"]) for row in (train_row, val_row))

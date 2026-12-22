"""Tests for dataset configuration."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nirs4all.data.config import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset


class TestDatasetConfig:
    """Test suite for DatasetConfigs."""

    def test_validation_is_not_a_test_alias(self):
        x = np.arange(60, dtype=np.float32).reshape(15, 4)
        y = np.arange(15, dtype=np.float64) + 2**-31
        config = DatasetConfigs({
            "train_x": x[:8], "train_y": y[:8],
            "X_validation": x[8:11], "val_y": y[8:11],
            "val_group": pd.DataFrame({"batch": ["a", "b", "c"]}),
            "test_x": x[11:], "test_y": y[11:],
        })
        for _ in range(2):  # Repeat from the cache.
            dataset = config.get_dataset_at(0)
            for part, indices in (("train", range(8)), ("val", range(8, 11)), ("test", range(11, 15))):
                selector = {"partition": part}
                assert dataset.index_column("sample", selector) == list(indices)
                np.testing.assert_array_equal(dataset.x(selector, layout="2d"), x[indices])
                np.testing.assert_array_equal(dataset.y(selector).ravel(), y[indices])
            assert dataset.metadata_column("batch", {"partition": "val"}).tolist() == ["a", "b", "c"]

    @pytest.mark.parametrize("missing", ["val_x", "val_y"])
    def test_incomplete_validation_is_refused(self, missing):
        data = {"train_x": np.ones((5, 2)), "train_y": np.arange(5), "val_x": np.ones((3, 2)), "val_y": np.arange(3)}
        del data[missing]
        with pytest.raises(ValueError, match="both val_x and val_y"):
            DatasetConfigs(data).get_dataset_at(0)

    def test_x_test_alias_loads_test_partition(self):
        """X_test alias should map to canonical test_x."""
        X = np.random.rand(4, 6).astype(np.float32)

        dataset_config = DatasetConfigs({"X_test": X})
        dataset = dataset_config.get_dataset_at(0)

        x_test = dataset.x({"partition": "test"})
        assert x_test.shape[0] == 4
        assert dataset.num_samples == 4

    def test_train_m_alias_loads_metadata(self):
        """train_m alias should map to canonical train_group."""
        X = np.random.rand(3, 2).astype(np.float32)
        M = pd.DataFrame({"sample_id": ["s1", "s1", "s2"]})

        dataset_config = DatasetConfigs(
            {"train_x": X, "train_m": M},
            repetition="sample_id",
        )
        dataset = dataset_config.get_dataset_at(0)

        assert "sample_id" in dataset.metadata_columns
        assert dataset.repetition == "sample_id"

class TestDatasetConfigAggregate:
    """Test suite for aggregate parameter in DatasetConfigs."""

    @pytest.fixture
    def sample_data_files(self):
        """Create temporary CSV files for testing."""
        # Create train_x
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as fx:
            fx.write("1000;2000;3000\n")
            fx.write("0.1;0.2;0.3\n")
            fx.write("0.4;0.5;0.6\n")
            fx.write("0.7;0.8;0.9\n")
            x_path = fx.name

        # Create train_y
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as fy:
            fy.write("target\n")
            fy.write("10.5\n")
            fy.write("20.3\n")
            fy.write("15.7\n")
            y_path = fy.name

        # Create train_m (metadata with sample_id)
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as fm:
            fm.write("sample_id;batch\n")
            fm.write("S001;A\n")
            fm.write("S001;A\n")
            fm.write("S002;B\n")
            m_path = fm.name

        yield {'x': x_path, 'y': y_path, 'm': m_path}

        # Cleanup
        Path(x_path).unlink()
        Path(y_path).unlink()
        Path(m_path).unlink()

    def test_aggregate_none_by_default(self, sample_data_files):
        """Test that aggregate is None by default."""
        config = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'global_params': {'delimiter': ';', 'has_header': True}
        }

        dataset_config = DatasetConfigs(config)
        dataset = dataset_config.get_dataset_at(0)

        assert dataset.aggregate is None

    def test_aggregate_via_config_dict(self, sample_data_files):
        """Test setting aggregate via config dict."""
        config = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'aggregate': 'sample_id',
            'global_params': {'delimiter': ';', 'has_header': True}
        }

        dataset_config = DatasetConfigs(config)
        dataset = dataset_config.get_dataset_at(0)

        assert dataset.aggregate == 'sample_id'

    def test_aggregate_via_config_dict_true(self, sample_data_files):
        """Test setting aggregate=True via config dict."""
        config = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'aggregate': True,
            'global_params': {'delimiter': ';', 'has_header': True}
        }

        dataset_config = DatasetConfigs(config)
        dataset = dataset_config.get_dataset_at(0)

        assert dataset.aggregate == 'y'

    def test_aggregate_per_dataset_via_config_dicts(self, sample_data_files):
        """Test per-dataset aggregate settings via config dicts."""
        config1 = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'aggregate': 'sample_id',
            'global_params': {'delimiter': ';', 'has_header': True}
        }
        config2 = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'aggregate': 'batch',
            'global_params': {'delimiter': ';', 'has_header': True}
        }

        dataset_config = DatasetConfigs([config1, config2])

        dataset1 = dataset_config.get_dataset_at(0)
        dataset2 = dataset_config.get_dataset_at(1)

        assert dataset1.aggregate == 'sample_id'
        assert dataset2.aggregate == 'batch'

    def test_aggregate_iter_datasets(self, sample_data_files):
        """Test that aggregate is applied when using iter_datasets()."""
        config = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'aggregate': 'sample_id',
            'global_params': {'delimiter': ';', 'has_header': True}
        }

        dataset_config = DatasetConfigs(config)

        for dataset in dataset_config.iter_datasets():
            assert dataset.aggregate == 'sample_id'

    def test_aggregate_get_datasets(self, sample_data_files):
        """Test that aggregate is applied when using get_datasets()."""
        config = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'aggregate': 'sample_id',
            'global_params': {'delimiter': ';', 'has_header': True}
        }

        dataset_config = DatasetConfigs(config)
        datasets = dataset_config.get_datasets()

        assert len(datasets) == 1
        assert datasets[0].aggregate == 'sample_id'

class TestSpectroDatasetAggregate:
    """Test suite for aggregate property in SpectroDataset."""

    def test_aggregate_default_none(self):
        """Test that aggregate is None by default."""
        dataset = SpectroDataset("test")
        assert dataset.aggregate is None

    def test_set_aggregate_string(self):
        """Test setting aggregate with column name."""
        dataset = SpectroDataset("test")
        dataset.set_aggregate('sample_id')

        assert dataset.aggregate == 'sample_id'

    def test_set_aggregate_true(self):
        """Test setting aggregate with True (y-based)."""
        dataset = SpectroDataset("test")
        dataset.set_aggregate(True)

        assert dataset.aggregate == 'y'

    def test_set_aggregate_none_clears(self):
        """Test that setting aggregate to None clears previous setting."""
        dataset = SpectroDataset("test")
        dataset.set_aggregate('sample_id')
        assert dataset.aggregate == 'sample_id'

        dataset.set_aggregate(None)
        assert dataset.aggregate is None

    def test_set_aggregate_switches_modes(self):
        """Test switching between string and True aggregate modes."""
        dataset = SpectroDataset("test")

        # Start with column-based
        dataset.set_aggregate('sample_id')
        assert dataset.aggregate == 'sample_id'
        assert dataset._aggregate_by_y is False
        assert dataset._aggregate_column == 'sample_id'

        # Switch to y-based
        dataset.set_aggregate(True)
        assert dataset.aggregate == 'y'
        assert dataset._aggregate_by_y is True
        assert dataset._aggregate_column is None

        # Switch back to column-based
        dataset.set_aggregate('batch')
        assert dataset.aggregate == 'batch'
        assert dataset._aggregate_by_y is False
        assert dataset._aggregate_column == 'batch'

class TestDatasetConfigAggregateMethod:
    """Test suite for aggregate_method and aggregate_exclude_outliers parameters."""

    @pytest.fixture
    def sample_data_files(self):
        """Create temporary CSV files for testing."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as fx:
            fx.write("1000;2000;3000\n")
            fx.write("0.1;0.2;0.3\n")
            fx.write("0.4;0.5;0.6\n")
            fx.write("0.7;0.8;0.9\n")
            x_path = fx.name

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as fy:
            fy.write("target\n")
            fy.write("10.5\n")
            fy.write("20.3\n")
            fy.write("15.7\n")
            y_path = fy.name

        yield {'x': x_path, 'y': y_path}

        # Cleanup
        import os
        os.unlink(x_path)
        os.unlink(y_path)

    def test_aggregate_method_default_none(self, sample_data_files):
        """Test that aggregate_method is None by default."""
        config = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'global_params': {'delimiter': ';', 'has_header': True}
        }
        dataset_config = DatasetConfigs(config)
        dataset = dataset_config.get_dataset_at(0)
        assert dataset.aggregate_method is None

    def test_aggregate_method_via_constructor(self, sample_data_files):
        """Test setting aggregate_method via constructor."""
        config = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'aggregate': 'y',
            'global_params': {'delimiter': ';', 'has_header': True}
        }
        dataset_config = DatasetConfigs(config, aggregate_method='median')
        dataset = dataset_config.get_dataset_at(0)
        assert dataset.aggregate_method == 'median'

    def test_aggregate_method_via_config_dict(self, sample_data_files):
        """Test setting aggregate_method via config dict."""
        config = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'aggregate': 'y',
            'aggregate_method': 'vote',
            'global_params': {'delimiter': ';', 'has_header': True}
        }
        dataset_config = DatasetConfigs(config)
        dataset = dataset_config.get_dataset_at(0)
        assert dataset.aggregate_method == 'vote'

    def test_aggregate_exclude_outliers_default_false(self, sample_data_files):
        """Test that aggregate_exclude_outliers is False by default."""
        config = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'global_params': {'delimiter': ';', 'has_header': True}
        }
        dataset_config = DatasetConfigs(config)
        dataset = dataset_config.get_dataset_at(0)
        assert dataset.aggregate_exclude_outliers is False

    def test_aggregate_exclude_outliers_via_constructor(self, sample_data_files):
        """Test setting aggregate_exclude_outliers via constructor."""
        config = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'aggregate': 'y',
            'global_params': {'delimiter': ';', 'has_header': True}
        }
        dataset_config = DatasetConfigs(config, aggregate_exclude_outliers=True)
        dataset = dataset_config.get_dataset_at(0)
        assert dataset.aggregate_exclude_outliers is True

    def test_aggregate_exclude_outliers_via_config_dict(self, sample_data_files):
        """Test setting aggregate_exclude_outliers via config dict."""
        config = {
            'train_x': sample_data_files['x'],
            'train_y': sample_data_files['y'],
            'aggregate': 'y',
            'aggregate_exclude_outliers': True,
            'global_params': {'delimiter': ';', 'has_header': True}
        }
        dataset_config = DatasetConfigs(config)
        dataset = dataset_config.get_dataset_at(0)
        assert dataset.aggregate_exclude_outliers is True

class TestRepetitionAggregateWiring:
    """Test that repetition auto-enables aggregate and vice versa."""

    def test_repetition_auto_enables_aggregate(self):
        """Setting repetition should auto-enable aggregate with same column."""
        X = np.random.rand(4, 6).astype(np.float32)
        M = pd.DataFrame({"sample_id": ["s1", "s1", "s2", "s2"]})

        config = DatasetConfigs(
            {"train_x": X, "train_m": M},
            repetition="sample_id",
        )
        dataset = config.get_dataset_at(0)

        assert dataset.repetition == "sample_id"
        assert dataset.aggregate == "sample_id"

    def test_aggregate_config_dict_auto_enables_repetition(self):
        """Setting aggregate in config dict should auto-enable repetition."""
        X = np.random.rand(4, 6).astype(np.float32)

        config = DatasetConfigs({"train_x": X, "aggregate": "sample_id"})
        # The existing forward link: aggregate -> repetition
        assert config._repetitions[0] == "sample_id"

    def test_repetition_with_explicit_aggregate_uses_explicit(self):
        """Explicit aggregate should override auto-enable from repetition."""
        X = np.random.rand(4, 6).astype(np.float32)
        M = pd.DataFrame({"sample_id": ["s1", "s1", "s2", "s2"], "batch": ["A", "A", "B", "B"]})

        config = DatasetConfigs(
            {"train_x": X, "train_m": M},
            repetition="sample_id",
            aggregate="batch",
        )
        dataset = config.get_dataset_at(0)

        assert dataset.repetition == "sample_id"
        assert dataset.aggregate == "batch"

    def test_repetition_with_aggregate_true(self):
        """Explicit aggregate=True should override auto-enable from repetition."""
        X = np.random.rand(4, 6).astype(np.float32)
        M = pd.DataFrame({"sample_id": ["s1", "s1", "s2", "s2"]})

        config = DatasetConfigs(
            {"train_x": X, "train_m": M},
            repetition="sample_id",
            aggregate=True,
        )
        dataset = config.get_dataset_at(0)

        assert dataset.repetition == "sample_id"
        assert dataset.aggregate == "y"

    def test_no_repetition_no_aggregate_by_default(self):
        """Without repetition or aggregate, both should be None."""
        X = np.random.rand(4, 6).astype(np.float32)

        config = DatasetConfigs({"train_x": X})
        dataset = config.get_dataset_at(0)

        assert dataset.repetition is None
        assert dataset.aggregate is None

    def test_repetition_via_config_dict_auto_enables_aggregate(self):
        """Setting repetition in config dict should auto-enable aggregate."""
        X = np.random.rand(4, 6).astype(np.float32)
        M = pd.DataFrame({"sample_id": ["s1", "s1", "s2", "s2"]})

        config = DatasetConfigs(
            {"train_x": X, "train_m": M, "repetition": "sample_id"},
        )
        dataset = config.get_dataset_at(0)

        assert dataset.repetition == "sample_id"
        assert dataset.aggregate == "sample_id"

    def test_aggregate_constructor_parameter(self):
        """Test aggregate as constructor parameter."""
        X = np.random.rand(4, 6).astype(np.float32)

        config = DatasetConfigs(
            {"train_x": X},
            aggregate="sample_id",
        )
        dataset = config.get_dataset_at(0)

        assert dataset.aggregate == "sample_id"
        # aggregate should also set repetition via existing forward link
        assert dataset.repetition == "sample_id"

    def test_aggregate_constructor_overrides_config_dict(self):
        """Constructor aggregate should override config dict aggregate."""
        X = np.random.rand(4, 6).astype(np.float32)

        config = DatasetConfigs(
            {"train_x": X, "aggregate": "old_col"},
            aggregate="new_col",
        )

        assert config._aggregates[0] == "new_col"

    def test_aggregate_constructor_list(self):
        """Test aggregate as list for multi-dataset configs."""
        X = np.random.rand(4, 6).astype(np.float32)

        config = DatasetConfigs(
            [{"train_x": X}, {"train_x": X}],
            aggregate=["col_a", "col_b"],
        )

        assert config._aggregates[0] == "col_a"
        assert config._aggregates[1] == "col_b"

    def test_aggregate_constructor_list_length_mismatch(self):
        """Aggregate list length must match datasets count."""
        X = np.random.rand(4, 6).astype(np.float32)

        with pytest.raises(ValueError, match="aggregate list length"):
            DatasetConfigs(
                [{"train_x": X}, {"train_x": X}],
                aggregate=["col_a"],
            )


class TestSpectroDatasetAggregateMethod:
    """Test suite for aggregate_method and aggregate_exclude_outliers in SpectroDataset."""

    def test_aggregate_method_default_none(self):
        """Test that aggregate_method is None by default."""
        dataset = SpectroDataset("test")
        assert dataset.aggregate_method is None

    def test_set_aggregate_method_string(self):
        """Test setting aggregate_method with valid values."""
        dataset = SpectroDataset("test")

        dataset.set_aggregate_method('mean')
        assert dataset.aggregate_method == 'mean'

        dataset.set_aggregate_method('median')
        assert dataset.aggregate_method == 'median'

        dataset.set_aggregate_method('vote')
        assert dataset.aggregate_method == 'vote'

    def test_set_aggregate_method_none(self):
        """Test setting aggregate_method to None resets it."""
        dataset = SpectroDataset("test")
        dataset.set_aggregate_method('median')
        assert dataset.aggregate_method == 'median'

        dataset.set_aggregate_method(None)
        assert dataset.aggregate_method is None

    def test_aggregate_exclude_outliers_default_false(self):
        """Test that aggregate_exclude_outliers is False by default."""
        dataset = SpectroDataset("test")
        assert dataset.aggregate_exclude_outliers is False

    def test_set_aggregate_exclude_outliers_true(self):
        """Test setting aggregate_exclude_outliers to True."""
        dataset = SpectroDataset("test")
        dataset.set_aggregate_exclude_outliers(True)
        assert dataset.aggregate_exclude_outliers is True

    def test_set_aggregate_exclude_outliers_false(self):
        """Test setting aggregate_exclude_outliers to False."""
        dataset = SpectroDataset("test")
        dataset.set_aggregate_exclude_outliers(True)
        dataset.set_aggregate_exclude_outliers(False)
        assert dataset.aggregate_exclude_outliers is False

    def test_aggregate_outlier_threshold_default(self):
        """Test that aggregate_outlier_threshold has sensible default."""
        dataset = SpectroDataset("test")
        assert dataset.aggregate_outlier_threshold == 0.95

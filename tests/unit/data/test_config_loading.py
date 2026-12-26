"""Tests for dataset configuration file loading (JSON/YAML support).

Tests the ability to load DatasetConfigs from JSON and YAML files,
as well as error handling for invalid files.
"""

import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

import pytest
import yaml

from nirs4all.data.config import DatasetConfigs


class TestDatasetConfigsWithFiles:
    """Test suite for DatasetConfigs with file-based configs."""

    @pytest.fixture
    def sample_data_files(self, tmp_path):
        """Create temporary CSV files for testing."""
        # Create train_x
        x_file = tmp_path / "Xcal.csv"
        x_file.write_text("1000;2000;3000\n0.1;0.2;0.3\n0.4;0.5;0.6")

        # Create train_y
        y_file = tmp_path / "Ycal.csv"
        y_file.write_text("target\n10.5\n20.3")

        return {"x": str(x_file), "y": str(y_file)}

    @pytest.mark.parametrize("key", [{"fit_influence": {"mode": "equal_sample_influence"}}, {"strict_weight_support": True}], ids=["fit_influence", "strict_weight_support"])
    def test_fit_influence_keys_give_a_warning(self, sample_data_files, key):
        """No run reads these keys: every training row counts once."""
        with pytest.warns(UserWarning, match=f"{next(iter(key))}.*have no effect"):
            DatasetConfigs({"train_x": sample_data_files["x"], "train_y": sample_data_files["y"], **key})

    def test_dataset_configs_from_json_file(self, tmp_path, sample_data_files):
        """Test DatasetConfigs initialization from JSON file."""
        config_data = {
            "train_x": sample_data_files["x"],
            "train_y": sample_data_files["y"],
            "task_type": "regression",
            "global_params": {"delimiter": ";", "has_header": True}
        }

        config_file = tmp_path / "dataset.json"
        with open(config_file, 'w') as f:
            json.dump(config_data, f)

        configs = DatasetConfigs(str(config_file))

        assert len(configs.configs) == 1
        dataset = configs.get_dataset_at(0)
        assert dataset is not None
        assert dataset.name == "dataset"

    def test_dataset_configs_from_yaml_file(self, tmp_path, sample_data_files):
        """Test DatasetConfigs initialization from YAML file."""
        yaml_content = f"""
train_x: {sample_data_files['x']}
train_y: {sample_data_files['y']}
task_type: regression
global_params:
  delimiter: ";"
  has_header: true
"""
        config_file = tmp_path / "wheat_protein.yaml"
        config_file.write_text(yaml_content)

        configs = DatasetConfigs(str(config_file))

        assert len(configs.configs) == 1
        dataset = configs.get_dataset_at(0)
        assert dataset is not None
        assert dataset.name == "wheat_protein"

    def test_dataset_configs_with_custom_name_in_file(self, tmp_path, sample_data_files):
        """Test that 'name' in config file is used."""
        config_data = {
            "name": "my_custom_dataset",
            "train_x": sample_data_files["x"],
            "train_y": sample_data_files["y"],
            "global_params": {"delimiter": ";", "has_header": True}
        }

        config_file = tmp_path / "config.json"
        with open(config_file, 'w') as f:
            json.dump(config_data, f)

        configs = DatasetConfigs(str(config_file))
        dataset = configs.get_dataset_at(0)

        assert dataset.name == "my_custom_dataset"

    def test_dataset_configs_with_task_type_in_file(self, tmp_path, sample_data_files):
        """Test task_type specified in config file."""
        config_data = {
            "train_x": sample_data_files["x"],
            "train_y": sample_data_files["y"],
            "task_type": "regression",
            "global_params": {"delimiter": ";", "has_header": True}
        }

        config_file = tmp_path / "dataset.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(config_data, f)

        # task_type from file should be used
        configs = DatasetConfigs(str(config_file))
        dataset = configs.get_dataset_at(0)

        # The dataset should have the task type from file
        assert configs._task_types[0] == "regression"

    def test_dataset_configs_aggregate_from_file(self, tmp_path, sample_data_files):
        """Test that aggregate is read from config file."""
        config_data = {
            "train_x": sample_data_files["x"],
            "train_y": sample_data_files["y"],
            "task_type": "regression",
            "aggregate": "sample_id",
            "global_params": {"delimiter": ";", "has_header": True}
        }

        config_file = tmp_path / "dataset.json"
        with open(config_file, 'w') as f:
            json.dump(config_data, f)

        configs = DatasetConfigs(str(config_file))

        assert configs._aggregates[0] == "sample_id"

    def test_dataset_configs_multiple_json_files(self, tmp_path, sample_data_files):
        """Test loading multiple JSON config files."""
        config1 = {
            "train_x": sample_data_files["x"],
            "train_y": sample_data_files["y"],
            "global_params": {"delimiter": ";", "has_header": True}
        }
        config2 = {
            "train_x": sample_data_files["x"],
            "train_y": sample_data_files["y"],
            "global_params": {"delimiter": ";", "has_header": True}
        }

        file1 = tmp_path / "dataset1.json"
        file2 = tmp_path / "dataset2.json"
        with open(file1, 'w') as f:
            json.dump(config1, f)
        with open(file2, 'w') as f:
            json.dump(config2, f)

        configs = DatasetConfigs([str(file1), str(file2)])

        assert len(configs.configs) == 2
        assert configs.configs[0][1] == "dataset1"
        assert configs.configs[1][1] == "dataset2"

    def test_dataset_configs_invalid_json_file_error(self, tmp_path):
        """Test that invalid JSON file raises helpful error."""
        config_file = tmp_path / "bad.json"
        config_file.write_text('{\n  "train_x": "path"\n  "missing_comma": true\n}')

        with pytest.raises(ValueError) as exc_info:
            DatasetConfigs(str(config_file))

        error_msg = str(exc_info.value)
        assert "Invalid JSON" in error_msg or "line" in error_msg.lower()

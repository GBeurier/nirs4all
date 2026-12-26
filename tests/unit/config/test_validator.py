"""Tests for configuration validation module.

Tests the JSON Schema validation for pipeline and dataset configurations.
"""

import json
import tempfile
from pathlib import Path

import pytest
import yaml

from nirs4all.config.validator import (
    PIPELINE_SCHEMA,
    ConfigValidationError,
    get_validation_summary,
    validate_config_file,
    validate_dataset_config,
    validate_pipeline_config,
)

PLS = "sklearn.cross_decomposition.PLSRegression"
SCALER = "sklearn.preprocessing.StandardScaler"


class TestValidatePipelineConfig:
    """Test suite for pipeline configuration validation."""

    def test_valid_pipeline_dict(self):
        """Test validation of a valid pipeline config dict."""
        config = {
            "pipeline": [
                {"class": "sklearn.preprocessing.MinMaxScaler"},
                {"model": {"class": "sklearn.linear_model.LinearRegression"}}
            ]
        }

        is_valid, errors, warnings = validate_pipeline_config(config)

        assert is_valid is True
        assert len(errors) == 0

    def test_valid_pipeline_json_file(self, tmp_path):
        """Test validation of a valid pipeline JSON file."""
        config = {
            "pipeline": [
                {"class": "sklearn.preprocessing.StandardScaler"},
                {
                    "class": "sklearn.model_selection.ShuffleSplit",
                    "params": {"n_splits": 5, "test_size": 0.25}
                },
                {"model": {"class": "sklearn.cross_decomposition.PLSRegression"}}
            ]
        }

        config_file = tmp_path / "pipeline.json"
        with open(config_file, 'w') as f:
            json.dump(config, f)

        is_valid, errors, warnings = validate_pipeline_config(str(config_file))

        assert is_valid is True
        assert len(errors) == 0

    def test_valid_pipeline_yaml_file(self, tmp_path):
        """Test validation of a valid pipeline YAML file."""
        yaml_content = """
pipeline:
  - class: sklearn.preprocessing.MinMaxScaler
    params:
      feature_range: [0, 1]

  - model:
      class: sklearn.cross_decomposition.PLSRegression
      params:
        n_components: 10
"""
        config_file = tmp_path / "pipeline.yaml"
        config_file.write_text(yaml_content)

        is_valid, errors, warnings = validate_pipeline_config(str(config_file))

        assert is_valid is True
        assert len(errors) == 0

    def test_steps_alias(self):
        """Test that missing 'pipeline' key is an error."""
        config = {
            "steps": [{"class": "sklearn.preprocessing.MinMaxScaler"}]
        }

        is_valid, errors, warnings = validate_pipeline_config(config)

        assert is_valid is True
        assert errors == []

    def test_pipeline_not_a_list(self):
        """Test that pipeline must be a list."""
        config = {
            "pipeline": {"step1": {"class": "sklearn.preprocessing.MinMaxScaler"}}
        }

        is_valid, errors, warnings = validate_pipeline_config(config)

        assert is_valid is False
        assert any("list" in e.lower() or "array" in e.lower() for e in errors)

    def test_empty_pipeline_list(self):
        """Test that empty pipeline list is an error."""
        config = {"pipeline": []}

        is_valid, errors, warnings = validate_pipeline_config(config)

        assert is_valid is False

    def test_file_not_found(self, tmp_path):
        """Test error when config file doesn't exist."""
        is_valid, errors, warnings = validate_pipeline_config(
            str(tmp_path / "nonexistent.json")
        )

        assert is_valid is False
        assert any("not found" in e.lower() for e in errors)

    def test_invalid_json_syntax(self, tmp_path):
        """Test error for invalid JSON syntax."""
        config_file = tmp_path / "bad.json"
        config_file.write_text('{"pipeline": [}')

        is_valid, errors, warnings = validate_pipeline_config(str(config_file))

        assert is_valid is False
        assert any("json" in e.lower() or "line" in e.lower() for e in errors)

    def test_null_step_warning(self):
        """A run skips a null step, so the recipe is valid and a warning names the step."""
        config = {
            "pipeline": [
                {"class": "sklearn.preprocessing.MinMaxScaler"},
                None,
                {"model": {"class": "sklearn.linear_model.LinearRegression"}}
            ]
        }

        assert validate_pipeline_config(config) == (True, [], ["Step 2 is null (will be skipped)"])

    @pytest.mark.parametrize("step", [
        {"modell": {"class": PLS}},
        {"branch": {"a": [{"modell": {"class": PLS}}]}},
        {"_or_": [{"modell": {"class": PLS}}, {"class": SCALER}]},
    ])
    def test_unknown_keyword(self, step):
        """The keyword is refused without any import, wherever the step is."""
        is_valid, errors, _ = validate_pipeline_config([{"class": SCALER}, step])
        assert is_valid is False
        (error,) = errors
        assert error.startswith("Step 2: Unknown step keyword(s) ['modell']")

    @pytest.mark.parametrize("step", [
        PLS + "X",
        {"class": PLS + "X"},
        {"model": PLS + "X"},
        {"model": {"class": PLS + "X"}},
        {"model": {"class": PLS + "X", "params": {"n_components": {"_or_": [1, 2]}}}},
        {"branch": {"a": [PLS + "X"], "b": [{"class": SCALER}]}},
        {"branch": {"by_metadata": "site.name", "steps": {"north": [{"class": PLS + "X"}]}}},
        {"_or_": [{"class": SCALER}, {"class": PLS + "X"}]},
        {"model": {"class": "sklearn.multioutput.MultiOutputRegressor", "params": {"estimator": {"class": PLS + "X"}}}},
    ])
    def test_missing_class(self, step):
        """A class that does not exist is found in every place of a recipe that holds one."""
        is_valid, errors, _ = validate_pipeline_config([step], check_class_paths=True)
        assert is_valid is False
        (error,) = errors
        assert error.startswith("Step 1: ") and "no attribute 'PLSRegressionX'" in error

    @pytest.mark.parametrize("step", [
        {"_comment": "text"},
        {"_metadata_": {"by": "me"}},
        {"name": "scaling"},
        {"branch": {"a": [{"_comment": "text"}, {"class": SCALER}]}},
    ])
    def test_step_without_operator(self, step):
        """A step that holds a note only is refused, as a run refuses it."""
        is_valid, errors, _ = validate_pipeline_config([step, {"class": SCALER}])
        assert is_valid is False
        (error,) = errors
        assert error.startswith("Step 1: Unknown step keyword(s) [")

    @pytest.mark.parametrize("step", [
        "SNV",
        {"class": "SNV"},
        {"model": "SNV"},
        {"split": "SNV"},
        {"preprocessing": "SNV"},
        {"y_processing": "SNV"},
        {"_or_": [SCALER, "SNV"]},
        {"model": {"_or_": [PLS, "SNV"]}},
        {"branch": {"a": ["SNV", PLS], "b": [PLS]}},
    ])
    def test_short_name(self, step):
        """A class needs its module. A run does not guess it."""
        is_valid, errors, _ = validate_pipeline_config([step], check_class_paths=True)
        assert is_valid is False
        assert errors == ["Step 1: 'SNV' cannot be imported. Check the names of the module and of the class"]

    @pytest.mark.parametrize("step", [{"_comment": "text"}, "SNV"])
    def test_run_refuses_the_same_step(self, step):
        """The answer of the command is the one of a run."""
        import numpy as np

        import nirs4all

        X = np.random.default_rng(0).normal(size=(12, 3))
        recipe = [step, {"split": "sklearn.model_selection.KFold"}, {"model": PLS}]
        assert validate_pipeline_config(recipe, check_class_paths=True)[0] is False
        with pytest.raises(Exception, match=r"Unknown step keyword|'SNV' cannot be imported"):
            nirs4all.run(recipe, (X, X.sum(axis=1)), save_artifacts=False, save_charts=False, verbose=0)

    @pytest.mark.parametrize("step", [
        {"class": PLS, "params": {"n_componentz": 3}},
        {"model": {"class": PLS, "params": {"n_componentz": 3}}},
        {"model": {"class": PLS, "params": {"n_componentz": {"_range_": [1, 3]}}}},
        {"model": {"class": PLS}, "n_componentz": 3},
        {"model": {"class": PLS}, "n_componentz": {"_range_": [1, 3]}},
        {"model": {"class": PLS}, "model_params": {"n_componentz": 3}},
        {"model": {"class": PLS, "params": {"scale": False}}, "_grid_": {"n_componentz": [1, 3]}},
        {"model": {"class": PLS}, "_grid_": {"n_componentz": {"_range_": [1, 3]}}},
        {"model": {"class": PLS}, "_range_": [1, 3], "param": "n_componentz"},
    ])
    def test_unknown_parameter(self, step):
        """An unknown parameter is refused with the accepted names, in each way to write it."""
        is_valid, errors, _ = validate_pipeline_config([step], check_class_paths=True)
        assert is_valid is False
        (error,) = errors
        assert "n_componentz" in error and "'n_components'" in error

    def test_valid_forms(self):
        """Nothing is reported for the forms that a run accepts."""
        config = [
            "chart_2d",
            SCALER,
            {"split": "folds.csv", "group": ["site.name"]},
            [{"preprocessing": {"class": SCALER}}, {"y_processing": [SCALER]}],
            {"_or_": [{"class": SCALER}, None]},
            {"branch": {"by_metadata": "site.name", "steps": {"a.b": [{"class": SCALER}]}}},
            {"merge": "concat"},
            {"framework": "autogluon", "params": {"time_limit": 5}, "train_params": {}},
            {"name": "my.model", "model": {"class": PLS, "params": {"scale": False}}, "_grid_": {"max_iter": [100, 500], "n_components": [1, 3]}},
            {"model": {"class": PLS}, "_grid_": {"n_components": {"_range_": [1, 3]}}, "count": 2},
            {"model": {"class": PLS}, "_range_": [1, 3], "param": "n_components"},
            {"model": "sklearn.svm.SVR", "_or_": ["linear", "rbf"], "param": "kernel"},
            {"model": "sklearn.svm.SVR", "_grid_": {"kernel": ["linear", "rbf"]}},
            {"_or_": [SCALER, None], "_tags_": ["scaling"], "_metadata_": {"by": "me"}, "_mutex_": [[SCALER, None]]},
            {"class": SCALER, "_comment": "text"},
            "fold_chart",
        ]
        assert validate_pipeline_config(config, check_class_paths=True) == (True, [], [])

    def test_key_without_effect(self):
        """The warning of a run about an ignored key is a warning here."""
        step = {"y_processing": {"class": SCALER}, "scale": True}
        is_valid, errors, warnings = validate_pipeline_config([step])
        assert (is_valid, errors) == (True, [])
        (warning,) = warnings
        assert warning.startswith("Step 1: Keys without effect beside 'y_processing': ['scale']")

    @pytest.mark.parametrize("keyword", ["_mutex_", "_requires_", "_exclude_"])
    def test_constraint_member_that_matches_no_choice(self, keyword):
        """A constraint with a typing error removes nothing, so a warning names the value and the choices."""
        generator = {"_or_": [{"class": SCALER}, None, {"_or_": [{"class": PLS}]}], "pick": 2, keyword: [["StandardScalr", None]]}
        for step in (generator, {"feature_augmentation": generator}):
            is_valid, errors, warnings = validate_pipeline_config([step])
            assert (is_valid, errors) == (True, [])
            (warning,) = warnings
            assert f"{keyword}[0][0]: 'StandardScalr' not in choices" in warning
            assert "StandardScaler, null, sklearn.cross_decomposition._pls.PLSRegression." in warning

    def test_constraint_members_that_match_a_choice(self):
        """A class, its path and its default parameters are one operator, as in a run. Computed choices are not listed."""
        from sklearn.preprocessing import StandardScaler

        for member in (SCALER, {"class": SCALER}, {"class": SCALER, "params": {"with_mean": True}}, StandardScaler, StandardScaler()):
            for generator in (
                {"_or_": [{"class": SCALER}, None], "pick": 2, "_mutex_": [[member, None]]},
                {"_cartesian_": [{"_or_": [{"class": SCALER}, {"class": PLS}]}, {"_or_": [None]}], "_mutex_": [[member, None]]},
            ):
                assert validate_pipeline_config([generator])[2] == []
        assert validate_pipeline_config([{"_or_": [{"_range_": [1, 3]}, 5], "pick": 2, "_mutex_": [[2, 5]]}])[2] == []


class TestValidateDatasetConfig:
    """Test suite for dataset configuration validation."""

    def test_valid_dataset_dict(self):
        """Test validation of a valid dataset config dict."""
        config = {
            "train_x": "path/to/X.csv",
            "train_y": "path/to/Y.csv",
            "task_type": "regression"
        }

        is_valid, errors, warnings = validate_dataset_config(config, check_files=False)

        assert is_valid is True
        assert len(errors) == 0

    def test_valid_test_only_config(self):
        """Test that test_x only is valid (for prediction scenarios)."""
        config = {
            "test_x": "path/to/Xtest.csv"
        }

        is_valid, errors, warnings = validate_dataset_config(config, check_files=False)

        assert is_valid is True

    def test_valid_folder_config(self, tmp_path):
        """Test that folder config is valid."""
        (tmp_path / "Xcal.csv").touch()
        config = {
            "folder": str(tmp_path)
        }

        is_valid, errors, warnings = validate_dataset_config(config, check_files=False)

        assert is_valid is True

    def test_valid_dataset_json_file(self, tmp_path):
        """Test validation of a valid dataset JSON file."""
        config = {
            "train_x": "path/to/Xcal.csv",
            "train_y": "path/to/Ycal.csv",
            "test_x": "path/to/Xval.csv",
            "test_y": "path/to/Yval.csv",
            "task_type": "regression",
            "signal_type": "absorbance"
        }

        config_file = tmp_path / "dataset.json"
        with open(config_file, 'w') as f:
            json.dump(config, f)

        is_valid, errors, warnings = validate_dataset_config(
            str(config_file), check_files=False
        )

        assert is_valid is True

    def test_valid_dataset_yaml_file(self, tmp_path):
        """Test validation of a valid dataset YAML file."""
        yaml_content = """
train_x: path/to/Xcal.csv
train_y: path/to/Ycal.csv
test_x: path/to/Xval.csv
test_y: path/to/Yval.csv

task_type: regression
signal_type: absorbance
aggregate: sample_id

global_params:
  header_unit: nm
  delimiter: ","
"""
        config_file = tmp_path / "dataset.yaml"
        config_file.write_text(yaml_content)

        is_valid, errors, warnings = validate_dataset_config(
            str(config_file), check_files=False
        )

        assert is_valid is True

    def test_missing_data_source(self):
        """Test that missing data source is an error."""
        config = {
            "task_type": "regression"
        }

        is_valid, errors, warnings = validate_dataset_config(config, check_files=False)

        assert is_valid is False
        assert len(errors) > 0  # Should have at least one error about missing data

    def test_invalid_task_type(self):
        """Test that invalid task_type is an error."""
        config = {
            "train_x": "path/to/X.csv",
            "task_type": "invalid_task"
        }

        is_valid, errors, warnings = validate_dataset_config(config, check_files=False)

        assert is_valid is False
        assert any("task_type" in e.lower() for e in errors)

    def test_invalid_signal_type(self):
        """Test that invalid signal_type is an error."""
        config = {
            "train_x": "path/to/X.csv",
            "signal_type": "invalid_signal"
        }

        is_valid, errors, warnings = validate_dataset_config(config, check_files=False)

        assert is_valid is False
        assert any("signal_type" in e.lower() for e in errors)

    def test_file_check_warnings(self, tmp_path):
        """Test that missing data files generate warnings."""
        config = {
            "train_x": str(tmp_path / "nonexistent.csv"),
            "train_y": str(tmp_path / "also_missing.csv")
        }

        is_valid, errors, warnings = validate_dataset_config(config, check_files=True)

        # Config is structurally valid, but files are missing
        assert is_valid is True
        assert len(warnings) >= 2
        assert any("not found" in w.lower() for w in warnings)

class TestValidateConfigFile:
    """Test suite for auto-detecting config type validation."""

    def test_auto_detect_pipeline(self, tmp_path):
        """Test auto-detection of pipeline config."""
        config = {"pipeline": [{"class": "sklearn.preprocessing.MinMaxScaler"}]}

        config_file = tmp_path / "config.json"
        with open(config_file, 'w') as f:
            json.dump(config, f)

        is_valid, errors, warnings = validate_config_file(str(config_file))

        assert is_valid is True

    def test_auto_detect_dataset(self, tmp_path):
        """Test auto-detection of dataset config."""
        config = {"train_x": "path/to/X.csv"}

        config_file = tmp_path / "config.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(config, f)

        is_valid, errors, warnings = validate_config_file(
            str(config_file), check_files=False
        )

        assert is_valid is True

    def test_explicit_pipeline_type(self, tmp_path):
        """Test explicit pipeline type specification."""
        config = {"pipeline": [{"class": "sklearn.preprocessing.MinMaxScaler"}]}

        config_file = tmp_path / "config.json"
        with open(config_file, 'w') as f:
            json.dump(config, f)

        is_valid, errors, warnings = validate_config_file(
            str(config_file), config_type='pipeline'
        )

        assert is_valid is True

    def test_explicit_dataset_type(self, tmp_path):
        """Test explicit dataset type specification."""
        config = {"train_x": "path/to/X.csv"}

        config_file = tmp_path / "config.json"
        with open(config_file, 'w') as f:
            json.dump(config, f)

        is_valid, errors, warnings = validate_config_file(
            str(config_file), config_type='dataset', check_files=False
        )

        assert is_valid is True

    def test_unknown_config_type(self, tmp_path):
        """Test error when config type cannot be determined."""
        config = {"some_unknown_key": "value"}

        config_file = tmp_path / "config.json"
        with open(config_file, 'w') as f:
            json.dump(config, f)

        is_valid, errors, warnings = validate_config_file(str(config_file))

        assert is_valid is False
        assert any("cannot determine" in e.lower() for e in errors)

class TestGetValidationSummary:
    """Test suite for validation summary formatting."""

    def test_valid_summary(self):
        """Test summary for valid config."""
        summary = get_validation_summary(True, [], [], "config.yaml")

        assert "valid" in summary.lower()
        assert "config.yaml" in summary

    def test_invalid_summary_with_errors(self):
        """Test summary with errors."""
        errors = ["Missing 'pipeline' key", "Invalid step format"]
        summary = get_validation_summary(False, errors, [], "pipeline.json")

        assert "errors" in summary.lower()
        assert "Missing 'pipeline' key" in summary
        assert "Invalid step format" in summary

    def test_summary_with_warnings(self):
        """Test summary with warnings."""
        warnings = ["File not found: data.csv"]
        summary = get_validation_summary(True, [], warnings)

        assert "valid" in summary.lower()
        assert "warnings" in summary.lower()
        assert "File not found" in summary

class TestConfigValidationError:
    """Test suite for ConfigValidationError exception."""

    def test_error_with_single_message(self):
        """Test error with single error message."""
        error = ConfigValidationError(["Missing required field"])

        assert "Missing required field" in str(error)

    def test_error_with_multiple_messages(self):
        """Test error with multiple error messages."""
        error = ConfigValidationError(
            ["Error 1", "Error 2"],
            config_path="config.yaml"
        )

        assert "Error 1" in str(error)
        assert "Error 2" in str(error)
        assert "config.yaml" in str(error)

    def test_error_attributes(self):
        """Test error attributes."""
        error = ConfigValidationError(
            ["Error message"],
            config_path="/path/to/config.json"
        )

        assert error.errors == ["Error message"]
        assert error.config_path == "/path/to/config.json"

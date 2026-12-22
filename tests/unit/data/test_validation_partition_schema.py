"""Declared positional validation survives typed configuration projection."""

import numpy as np
import pytest
from pydantic import ValidationError

from nirs4all.data.config import DatasetConfigs
from nirs4all.data.schema import ConfigValidator, DatasetConfigSchema, LoadingParams


def test_embedded_validation_targets_are_removed_from_the_feature_matrix():
    x = np.arange(64, dtype=np.float32).reshape(16, 4)
    config = DatasetConfigs({"train_x": x[:12, :3], "train_y": x[:12, 3], "val_x": x[12:], "val_y_filter": [3]}, task_type="regression")
    dataset = config.get_dataset_at(0)
    np.testing.assert_array_equal(dataset.x({"partition": "val"}, layout="2d"), x[12:, :3])
    np.testing.assert_array_equal(dataset.y({"partition": "val"}).ravel(), x[12:, 3])


def test_validation_schema_roundtrips_paths_filters_and_loading_params():
    data = {
        "train_x": "train.csv",
        "val_x": "validation.csv",
        "val_y": "validation-target.csv",
        "val_group": "validation-metadata.csv",
        "val_x_filter": [2, 0],
        "val_y_filter": [1],
        "val_group_filter": [3, 0],
        "global_params": {"delimiter": ",", "header_unit": "text"},
        "val_params": {"delimiter": ";", "header_unit": "nm"},
        "val_x_params": {"delimiter": "\t"},
        "val_y_params": {"na_policy": "ignore"},
        "val_group_params": {"header_unit": "index"},
        "test_params": {"delimiter": "|"},
    }
    config = DatasetConfigSchema.from_dict(data)
    assert DatasetConfigSchema.from_dict(config.to_legacy_format()).to_dict() == config.to_dict()
    for key, value in data.items():
        projected = config.to_dict()[key]
        if isinstance(value, dict):
            assert all(projected[k] == v for k, v in value.items())
        else:
            assert projected == value
    assert isinstance(config.val_x_params, LoadingParams)
    assert config.get_effective_params("val", "x").delimiter == "\t"
    assert config.get_effective_params("val", "x").header_unit == "nm"
    assert config.get_effective_params("val", "y").delimiter == ";"
    assert config.get_effective_params("val", "y").na_policy == "ignore"
    assert config.get_effective_params("val", "group").header_unit == "index"
    assert config.get_effective_params("test", "x").delimiter == "|"


def test_validation_schema_keeps_numpy_inputs_and_typed_source_params():
    x = np.arange(6.0).reshape(3, 2)
    y = np.array([4.25, 2.5, 1.75])
    data = {
        "train_x": x,
        "val_x": [x, x[:, :1]],
        "val_y": y,
        "val_x_params": [{"delimiter": ";"}, {"header_unit": "nm"}],
    }
    config = DatasetConfigSchema.from_dict(data)
    projected = config.to_legacy_format()
    assert projected["val_x"][0] is x
    assert projected["val_y"] is y
    assert all(isinstance(params, LoadingParams) for params in config.val_x_params)
    assert ConfigValidator().validate(projected).is_valid
    with pytest.raises(ValidationError, match="val_group_filter"):
        DatasetConfigSchema.from_dict({**data, "val_group_filter": ["bad-index"]})


def test_validation_config_reports_invalid_file_params_and_missing_paths(tmp_path):
    train = tmp_path / "train.csv"
    train.touch()
    validation = tmp_path / "validation.csv"
    config = {
        "train_x": train,
        "val_x": validation,
        "val_y": tmp_path / "validation-target.csv",
        "val_group": tmp_path / "validation-metadata.csv",
        "val_x_params": [{"header_unit": "invalid"}],
    }
    result = ConfigValidator(check_file_existence=True).validate(config)
    assert {error.field for error in result.errors} == {"val_x_params[0].header_unit"}
    assert {warning.field for warning in result.warnings} == {"val_x", "val_y", "val_group"}

"""Regression witnesses for DT2 parser, schema, and archive findings."""

import json

import numpy as np
import pytest
import yaml

from nirs4all.data.config import DatasetConfigs
from nirs4all.data.reading import describe


def _write(tmp_path, filename, content="1000;1100\n1;2\n3;4\n"):
    path = tmp_path / filename
    path.write_text(content)
    return str(path)


@pytest.mark.parametrize("syntax", ["files", "sources", "variations", "folder"])
@pytest.mark.parametrize("format", ["dict", "json", "yaml"])
def test_parser_preserves_explicit_dataset_settings(tmp_path, syntax, format):
    """DT2-03: normalization must retain grouping and other root settings."""
    path = _write(tmp_path, "Xcal.csv")
    inputs = {
        "files": {"files": [{"path": path, "partition": "train"}]},
        "sources": {"sources": [{"name": "NIR", "train_x": path}]},
        "variations": {"variations": [{"name": "raw", "train_x": path}]},
        "folder": {"folder": str(tmp_path)},
    }
    settings = {"name": "explicit_name", "task_type": "regression", "repetition": "sid", "aggregate": "sid", "aggregate_method": "median", "aggregate_exclude_outliers": False,
                "signal_type": "absorbance", "folds": [{"train": [0], "val": [1]}], "custom_provenance": {"instrument": "device"}}
    config = {**inputs[syntax], **settings}
    if format != "dict":
        config_path = tmp_path / f"dataset.{format}"
        config_path.write_text(json.dumps(config) if format == "json" else yaml.safe_dump(config))
        config = str(config_path)
    with pytest.warns(UserWarning, match="'custom_provenance'.*have no effect"):
        description = describe(config)
    assert description.name == "explicit_name"
    for key, value in description.settings.items():
        assert settings[key] == value
    assert description.spec["folds"]["inline"] == settings["folds"]


@pytest.mark.parametrize("syntax", ["sources", "concat", "select"])
@pytest.mark.parametrize("params_position", [0, 1, 2])
def test_partial_source_params_keep_path_positions(tmp_path, syntax, params_position):
    """DT2-06: absent params need a placeholder even when only one is present."""
    members = [{"name": f"s{i}", "train_x": _write(tmp_path, f"Xcal_{i}.csv"), "test_x": _write(tmp_path, f"Xtest_{i}.csv")} for i in range(3)]
    members[params_position]["params"] = {"header_unit": "nm", "signal_type": "reflectance"}
    config = {"sources": members} if syntax == "sources" else {"variations": members, "variation_mode": syntax}
    if syntax == "select":
        config["variation_select"] = ["s0", "s1", "s2"]
    dataset = DatasetConfigs(config).get_dataset_at(0)
    assert [dataset.header_unit(i) for i in range(3)] == ["nm" if i == params_position else "cm-1" for i in range(3)]


def test_source_file_params_override_source_and_global_params(tmp_path):
    path = _write(tmp_path, "features.csv", "1000,1100\n1,2\n3,4\n")
    config = {"global_params": {"delimiter": ";", "header_unit": "cm-1"}, "sources": [{"name": "NIR", "params": {"header_unit": "nm"},
              "files": [{"path": path, "partition": "train", "params": {"delimiter": ","}}]}]}
    dataset = DatasetConfigs(config).get_dataset_at(0)
    assert dataset.x({}).shape == (2, 2)
    assert dataset.header_unit(0) == "nm"


@pytest.mark.parametrize("mode", [None, "separate", "compare"])
@pytest.mark.parametrize("format", ["dict", "json"])
def test_multiple_separate_variations_are_refused_instead_of_discarded(tmp_path, mode, format):
    """DT2-12: refuse unsupported multi-run expansion explicitly."""
    config = {"variations": [{"name": "raw", "train_x": "raw.csv"}, {"name": "snv", "train_x": "snv.csv"}]}
    if mode is not None:
        config["variation_mode"] = mode
    if format == "json":
        path = tmp_path / "dataset.json"
        path.write_text(json.dumps(config))
        config = str(path)
    with pytest.raises(ValueError, match="makes one dataset of each of the 2 variations"):
        DatasetConfigs(config)


@pytest.mark.parametrize("option,value", [("columns", {"features": [0], "targets": [1]}), ("rows", [0]), ("link_by", "sid"), ("partition", {"column": "split"})])
def test_unimplemented_files_options_are_explicitly_refused(option, value):
    """DT2-14: accepted positional files options cannot be silently ignored."""
    config = {"files": [{"path": "train.csv", option: value}]}
    with pytest.raises(ValueError, match=f"{option}.*(not applied|is not one of)"):
        DatasetConfigs(config)


@pytest.mark.parametrize("syntax", ["files", "sources", "variations"])
@pytest.mark.parametrize("format", ["dict", "json"])
def test_parser_errors_reach_dataset_configs(tmp_path, syntax, format):
    """DT2-17: include the offending entry rather than silently skipping it."""
    config = {syntax: [{}]}
    if format == "json":
        path = tmp_path / "invalid.json"
        path.write_text(json.dumps(config))
        config = str(path)
    with pytest.raises(ValueError, match="path|data source|files|train_x"):
        DatasetConfigs(config)


def test_missing_folder_error_is_actionable(tmp_path):
    with pytest.raises(ValueError, match="does not exist: .*does_not_exist"):
        DatasetConfigs(str(tmp_path / "does_not_exist"))


def test_a_missing_file_is_named_as_a_file(tmp_path):
    path = str(tmp_path / "nope.csv")
    for config in (path, {"train_x": path}):
        with pytest.raises(ValueError, match=r"nope\.csv"):
            DatasetConfigs(config).get_dataset_at(0)


def test_bare_csv_input_loads_as_a_dataset(tmp_path):
    path = _write(tmp_path, "spectra.csv")
    dataset = DatasetConfigs(path).get_dataset_at(0)
    np.testing.assert_array_equal(dataset.x({}), [[1, 2], [3, 4]])


def test_folder_validation_and_test_cohorts_are_not_feature_sources(tmp_path):
    """DT2-18: reject a three-way split until the user selects held-out inputs."""
    for filename in ("Xcal.csv", "Xval.csv", "Xtest.csv"):
        _write(tmp_path, filename)
    with pytest.raises(ValueError, match="validation and test files found"):
        DatasetConfigs(str(tmp_path))
    dataset = DatasetConfigs({"train_x": str(tmp_path / "Xcal.csv"), "test_x": str(tmp_path / "Xtest.csv")}).get_dataset_at(0)
    assert dataset.num_samples == 4


def test_metadata_literal_na_categories_have_explicit_parsing_controls(tmp_path):
    """DT2-10: opt out of default tokens without changing the default contract."""
    x = _write(tmp_path, "Xcal.csv")
    m = _write(tmp_path, "Mcal.csv", "treatment;country\nNone;NA\nnull;DE\n")
    config = {"sources": [{"name": "NIR", "train_x": x}], "metadata": {"path": m, "partition": "train", "params": {"keep_default_na": False, "na_values": []}}}
    dataset = DatasetConfigs(config).get_dataset_at(0)
    assert dataset.metadata_column("treatment").tolist() == ["None", "null"]
    assert dataset.metadata_column("country").tolist() == ["NA", "DE"]

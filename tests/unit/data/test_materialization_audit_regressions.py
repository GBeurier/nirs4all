"""Regression tests for positional dataset materialization contracts."""

import json

import numpy as np
import pandas as pd
import pytest

from nirs4all.data.config import DatasetConfigs
from nirs4all.data.reading import describe


@pytest.mark.parametrize("unit", ["nm", "cm-1", "index", "none", "text"])
@pytest.mark.parametrize("scope", ["root", "global", "partition", "source"])
def test_arrays_honor_units_and_parameter_precedence(unit, scope):
    config = {"train_x": np.arange(6).reshape(3, 2), "global_params": {"header_unit": "text", "signal_type": "reflectance"}}
    key = {"root": None, "global": "global_params", "partition": "train_params", "source": "train_x_params"}[scope]
    if key is None:
        config.pop("global_params")
        config["header_unit"] = unit
    else:
        config[key] = {"header_unit": unit}
    dataset = DatasetConfigs(config).get_dataset_at(0)
    assert dataset.header_unit(0) == unit
    np.testing.assert_array_equal(dataset.x({}), config["train_x"])


def test_mixed_file_and_array_sources_align_joint_na_removal(tmp_path):
    path = tmp_path / "Xcal.csv"
    path.write_text("1000;1100\n0;1\n10;11\n20;21\n30;31\n40;41\n")
    array = np.array([[0, 1], [np.nan, 11], [20, 21], [30, 31], [40, 41]])
    targets = np.array([0, 10, np.nan, 30, 40])
    metadata = pd.DataFrame({"sid": ["a", "b", "c", None, "e"]}, index=[50, 10, 80, 20, 90])
    config = {"train_x": [str(path), array], "train_y": targets, "train_group": metadata, "global_params": {"na_policy": "remove_sample"},
              "train_x_params": [{"header_unit": "nm"}, {"header_unit": "index"}]}
    dataset = DatasetConfigs(config).get_dataset_at(0)
    np.testing.assert_array_equal(dataset.x({}), [[0, 1, 0, 1], [40, 41, 40, 41]])
    np.testing.assert_array_equal(dataset.y({"y": "raw"}).ravel(), [0, 40])
    assert [dataset.header_unit(i) for i in range(2)] == ["nm", "index"]
    assert dataset.metadata_column("sid").tolist() == ["a", "e"]


def test_array_partitions_share_categorical_target_vocabulary():
    config = {"train_x": np.ones((4, 2)), "train_y": np.array(["z", "a", "z", "a"]), "test_x": np.ones((2, 2)), "test_y": np.array(["a", "z"])}
    dataset = DatasetConfigs(config).get_dataset_at(0)
    np.testing.assert_array_equal(dataset.y({"partition": "train"}).ravel(), [1, 0, 1, 0])
    np.testing.assert_array_equal(dataset.y({"partition": "test"}).ravel(), [0, 1])


@pytest.mark.parametrize("role", ["train_y", "train_group"])
def test_in_memory_reference_row_counts_are_validated(role):
    config = {"train_x": np.ones((3, 2)), role: np.ones((2, 1))}
    with pytest.raises(ValueError, match="not row-aligned"):
        DatasetConfigs(config).get_dataset_at(0)


def test_in_memory_dataframe_headers_and_indices_are_positional():
    frame = pd.DataFrame({"1000": [1, 3], "1100": [2, 4]}, index=[99, 42])
    dataset = DatasetConfigs({"train_x": frame, "train_y": np.array([5, 6]), "header_unit": "nm", "task_type": "regression"}).get_dataset_at(0)
    assert dataset.headers(0) == ["1000", "1100"]
    np.testing.assert_array_equal(dataset.y({}).ravel(), [5, 6])


def test_one_dimensional_array_is_one_feature():
    dataset = DatasetConfigs({"train_x": np.arange(3), "header_unit": "index"}).get_dataset_at(0)
    assert dataset.x({}).shape == (3, 1)


@pytest.mark.parametrize("partition", ["train", "test"])
def test_metadata_only_one_partition_keeps_sample_identity(partition):
    config = {"train_x": np.ones((3, 2)), "test_x": np.ones((2, 2)), f"{partition}_group": pd.DataFrame({"sid": ["a", "b", "c"] if partition == "train" else ["d", "e"]})}
    dataset = DatasetConfigs(config).get_dataset_at(0)
    assert dataset.metadata_column("sid", {"partition": partition}).tolist() == (["a", "b", "c"] if partition == "train" else ["d", "e"])
    absent = "test" if partition == "train" else "train"
    assert pd.isna(dataset.metadata_column("sid", {"partition": absent})).all()


@pytest.mark.parametrize("role", ["targets", "metadata"])
@pytest.mark.parametrize("option", ["columns", "link_by"])
def test_shared_reference_selectors_and_joins_are_refused(tmp_path, role, option):
    path = tmp_path / "features.csv"
    path.write_text("1000;1100\n1;2\n3;4\n")
    config = {"sources": [{"name": "NIR", "train_x": str(path)}], role: {"path": str(path), "partition": "train", option: [0] if option == "columns" else "sid"}}
    with pytest.raises(ValueError, match=f"{option}.*not applied"):
        DatasetConfigs(config).get_dataset_at(0)


@pytest.mark.parametrize("syntax", ["sources", "variations"])
def test_source_file_columns_are_not_dropped_before_refusal(syntax, tmp_path):
    path = tmp_path / "features.csv"
    path.write_text("1000;1100\n1;2\n3;4\n")
    config = {syntax: [{"name": "NIR", "files": [{"path": str(path), "partition": "train", "columns": {"features": "0:1"}}]}]}
    with pytest.raises(ValueError, match="columns.*not applied"):
        DatasetConfigs(config).get_dataset_at(0)


def test_duplicate_shared_partition_files_are_refused():
    config = {"train_x": np.ones((3, 2)), "shared_targets": [{"path": "y1.csv", "partition": "train"}, {"path": "y2.csv", "partition": "train"}]}
    with pytest.raises(ValueError, match="shared_targets"):
        DatasetConfigs(config).get_dataset_at(0)


def test_global_encoding_does_not_reach_binary_parquet(tmp_path):
    path = tmp_path / "Xcal.parquet"
    pd.DataFrame({"1000": [1, 3], "1100": [2, 4]}).to_parquet(path)
    dataset = DatasetConfigs({"train_x": str(path), "global_params": {"encoding": "utf-8"}}).get_dataset_at(0)
    np.testing.assert_array_equal(dataset.x({}), [[1, 2], [3, 4]])


@pytest.mark.parametrize("bad", [None, 123, object()])
def test_constructor_never_silently_skips_invalid_entries(bad):
    with pytest.raises(ValueError, match="Invalid dataset configuration"):
        DatasetConfigs([bad])


def test_generated_test_headers_preserve_training_coordinates():
    frame = pd.DataFrame({"1000": [1, 3], "1100": [2, 4]})
    dataset = DatasetConfigs({"train_x": frame, "train_x_params": {"header_unit": "nm"}, "test_x": np.array([[5, 6]])}).get_dataset_at(0)
    assert dataset.headers(0) == ["1000", "1100"]
    assert dataset.header_unit(0) == "nm"
    np.testing.assert_array_equal(dataset.x({"partition": "test"}), [[5, 6]])


@pytest.mark.parametrize("format", ["dict", "json", "yaml"])
def test_settings_of_an_io_specification_are_read(tmp_path, format):
    import yaml

    document = {"sources": [{"id": "nir", "role": "features", "input": "nir.csv", "key": "sid"}], "task_type": "regression", "aggregate": {"by": "sid", "method": "median"}}
    inp = document
    if format != "dict":
        inp = tmp_path / f"io-spec.{format}"
        inp.write_text(json.dumps(document) if format == "json" else yaml.safe_dump(document))
    settings = describe(inp).settings
    assert settings == {"task_type": "regression", "aggregate": "sid", "aggregate_method": "median", "aggregate_exclude_outliers": None, "repetition": None}


@pytest.mark.parametrize("folds", [[{"train": [0, 2], "val": [1]}, {"train": [1, 2], "val": [0]}], "folds.csv"])
def test_config_folds_become_the_folds_of_the_dataset(tmp_path, folds):
    (tmp_path / "folds.csv").write_text("fold_0,fold_1\n0,1\n2,2\n")
    folds = str(tmp_path / folds) if isinstance(folds, str) else folds
    dataset = DatasetConfigs({"train_x": np.ones((3, 2)), "folds": folds}).get_dataset_at(0)
    assert [tuple(map(list, fold)) for fold in dataset.folds] == [([0, 2], [1]), ([1, 2], [0])]


@pytest.mark.parametrize("partition", [{"train": [0, 2], "test": [1, 3]}, {"test_size": 0.25, "random_state": 123}])
@pytest.mark.parametrize("key", ["partition", "partitions"])
def test_a_partition_rule_beside_the_spectra_is_refused(key, partition):
    """The rule is not dropped: a run would train on its test rows."""
    with pytest.raises(ValueError, match="partition"):
        DatasetConfigs({"train_x": np.ones((4, 2)), "train_y": np.arange(4), key: partition}).get_dataset_at(0)

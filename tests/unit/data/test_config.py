"""`DatasetConfigs`: how a dataset is written, the settings that it takes, and what the SDK says about them.

The reading of the files, their roles and the alignment of their rows are rules of `nirs4all_io`, with their tests there.
"""

import json
import warnings
from pathlib import Path

import nirs4all_io as nio
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import DatasetConfigs, SpectroDataset

BANDS = [str(1000 + 5 * band) for band in range(8)]


@pytest.fixture
def files(tmp_path):
    """24 scans: two of each sample, four in each batch."""
    rng = np.random.default_rng(20)
    tables = {
        "train_x": pd.DataFrame(rng.random((24, 8)), columns=BANDS), "train_y": pd.DataFrame({"y": rng.random(24) * 40}),
        "train_m": pd.DataFrame({"sample_id": np.repeat(np.arange(12), 2), "batch": np.repeat(np.arange(6), 4)}),
    }
    for name, table in tables.items():
        table.to_csv(tmp_path / f"{name}.csv", sep=";", index=False)
    return {**{name: str(tmp_path / f"{name}.csv") for name in tables}, "delimiter": ";", "has_header": True}


def specification(files, **settings):
    """The same files as a specification of `nirs4all_io`."""
    roles = {"train_x": "features", "train_y": "targets", "train_m": "metadata"}
    sources = [{"id": key, "role": role, "input": files[key], "partition": "train"} for key, role in roles.items()]
    return {"name": "scans", "task_type": "regression", "sources": sources, **settings}


def settings_of(dataset):
    return dataset.repetition, dataset.aggregate, dataset.aggregate_method, dataset.aggregate_exclude_outliers


# The forms of a configuration


@pytest.mark.parametrize("form", ["mapping", "json", "yaml", "specification", "from_io"])
def test_every_form_gives_the_same_dataset(tmp_path, files, form):
    names = {key: Path(value).name if key.startswith("train") else value for key, value in files.items()}
    (tmp_path / "wheat.json").write_text(json.dumps(names))
    (tmp_path / "wheat.yaml").write_text(yaml.safe_dump(names))
    given = {"mapping": files, "json": str(tmp_path / "wheat.json"), "yaml": tmp_path / "wheat.yaml", "specification": specification(files), "from_io": files}[form]
    dataset = (DatasetConfigs.from_io if form == "from_io" else DatasetConfigs)(given).get_dataset_at(0)
    np.testing.assert_array_equal(dataset.x(), pd.read_csv(files["train_x"], sep=";"))
    np.testing.assert_array_equal(dataset.y(), pd.read_csv(files["train_y"], sep=";"))
    assert dataset.metadata_column("batch").tolist() == np.repeat(np.arange(6), 4).tolist()
    assert dataset.headers(0) == BANDS and dataset.header_unit() is None and dataset.is_regression
    assert dataset.name == {"json": "wheat", "yaml": "wheat", "specification": "scans"}.get(form, dataset.name)


def test_partitions_of_a_folder_and_of_arrays(tmp_path):
    x, y = np.random.default_rng(1).random((12, 3)), np.linspace(0.1, 0.9, 12)
    for part, rows in (("cal", slice(8)), ("val", slice(8, None))):
        pd.DataFrame(x[rows], columns=BANDS[:3]).to_csv(tmp_path / f"X{part}.csv", sep=";", index=False)
        pd.DataFrame({"y": y[rows]}).to_csv(tmp_path / f"Y{part}.csv", sep=";", index=False)
    arrays = {"train_x": x[:8], "train_y": y[:8], "test_x": x[8:], "test_y": y[8:]}
    split = (x, y, np.array(["train"] * 8 + ["test"] * 4))
    for dataset in (DatasetConfigs(str(tmp_path)).get_dataset_at(0), DatasetConfigs(arrays).get_dataset_at(0), DatasetConfigs.from_io(split).get_dataset_at(0)):
        np.testing.assert_allclose(dataset.x({"partition": "test"}), x[8:])
        np.testing.assert_allclose(dataset.y({"partition": "train"}).ravel(), y[:8])


def test_a_list_gives_several_datasets_and_from_io_reads_it_as_one(tmp_path, files):
    memory = SpectroDataset("memory")
    memory.add_samples(np.ones((2, 3)))
    configs = DatasetConfigs([files, memory])
    assert [dataset.num_samples for dataset in configs.iter_datasets()] == [24, 2] == [dataset.num_samples for dataset in configs.get_datasets()]
    assert configs.get_dataset_at(1) is not memory  # The caller can change what it gets.
    with pytest.raises(IndexError, match="index 2 out of range"):
        configs.get_dataset_at(2)
    for name, new in (("train_x", "Xcal"), ("train_y", "Ycal")):
        Path(files[name]).rename(tmp_path / f"{new}.csv")
    assert DatasetConfigs.from_io([str(tmp_path / "Xcal.csv"), str(tmp_path / "Ycal.csv")]).get_dataset_at(0).y().shape == (24, 1)


def test_a_file_is_read_once(files, monkeypatch):
    from nirs4all.data import config

    calls, read = [], config.read
    monkeypatch.setattr(config, "read", lambda *args: calls.append(args) or read(*args))
    configs = DatasetConfigs(files)
    configs.get_dataset_at(0).set_tag("mine", [0], 1)
    assert configs.get_dataset_at(0).tags == [] and len(calls) == 1
    configs = DatasetConfigs([files, files])
    configs.max_cache_bytes = 0
    assert len(configs.get_datasets()) == 2 and not configs.cache


@pytest.mark.parametrize("config, message", [
    (42, "Invalid dataset configuration type: int"), ({"task_type": "regression"}, "names no data"), ("does_not_exist", "does not exist"),
    ({"train_x": "x.csv", "train_y": "y.csv", "val_x": "v.csv"}, "requires both val_x and val_y"), ({"train_x": "x.csv", "relations": {"a": "b"}}, "`relations` relates sources with different rows"),
    ({"schema_version": 2, "sources": [{"id": "nir", "input": "X.csv", "role": "features", "partition": "train"}]}, "schema_version 2 is not supported"),
    ({"train_x": "x.csv", "aggregate": {"by": "lot", "exclude_outliers": True, "outlier_threshold": 0.5}}, "outlier_threshold: 0.5 is not supported"),
])
def test_a_wrong_configuration_is_refused_by_name(config, message):
    with pytest.raises(ValueError, match=message):
        DatasetConfigs(config).get_dataset_at(0)


def test_text_among_the_spectra_is_refused_unless_a_policy_reads_it(files):
    table = pd.read_csv(files["train_x"], sep=";")
    table.insert(0, "Sample", [f"S{row}" for row in range(24)])
    table.to_csv(files["train_x"], sep=";", index=False)
    with pytest.raises(ValueError, match="text among the spectra: column 'Sample', row 1: 'S0'.*'train_group'"):
        DatasetConfigs(files).get_dataset_at(0)
    assert DatasetConfigs({**files, "na_policy": "remove_feature"}).get_dataset_at(0).headers(0) == BANDS


def test_the_policy_abort_refuses_a_text_among_the_targets(files):
    table = pd.read_csv(files["train_y"], sep=";").astype(object)
    table.loc[3, "y"] = "<LOD"
    table.to_csv(files["train_y"], sep=";", index=False)
    with pytest.warns(UserWarning, match="<LOD"):
        assert np.isnan(DatasetConfigs(files, task_type="regression").get_dataset_at(0).y()[3, 0])
    with pytest.raises(ValueError, match="<LOD"):
        DatasetConfigs({**files, "train_y_params": {"na_policy": "abort"}}, task_type="regression").get_dataset_at(0)


# Settings


@pytest.mark.parametrize("written, given, expected", [
    ({}, {}, (None, None, None, False)),
    ({"repetition": "sample_id"}, {}, ("sample_id", "sample_id", None, False)),
    ({"aggregate": "sample_id"}, {}, ("sample_id", "sample_id", None, False)),
    ({"aggregate": True}, {}, (None, "y", None, False)),
    ({"repetition": "sample_id"}, {"aggregate": "batch"}, ("sample_id", "batch", None, False)),
    ({"aggregate": "batch"}, {"repetition": "sample_id"}, ("sample_id", "batch", None, False)),
    ({"aggregate": "sample_id", "aggregate_exclude_outliers": True}, {}, ("sample_id", "sample_id", None, True)),
    ({"aggregate": "sample_id", "aggregate_exclude_outliers": True}, {"aggregate_exclude_outliers": False}, ("sample_id", "sample_id", None, False)),
    ({"aggregate_method": "mean"}, {"repetition": "batch", "aggregate_method": "median"}, ("batch", "batch", "median", False)),
    ({"aggregate": {"by": "sample_id", "method": "median", "exclude_outliers": True}}, {}, ("sample_id", "sample_id", "median", True)),
    ({"aggregate": {"method": "vote"}}, {}, (None, "y", "vote", False)),
    ({"repeat_by": "sample_id"}, {}, ("sample_id", "sample_id", None, False)),
    ({"aggregate_by": "batch"}, {}, ("batch", "batch", None, False)),
])
def test_an_argument_replaces_the_setting_of_the_configuration(files, written, given, expected):
    for build in (DatasetConfigs, DatasetConfigs.from_io):
        assert settings_of(build({**files, **written}, **given).get_dataset_at(0)) == expected


def test_a_list_of_settings_has_one_for_each_dataset(files):
    configs = DatasetConfigs([files, files], repetition=["sample_id", None], task_type=["auto", "multiclass"], signal_type=[None, "absorbance"])
    first, second = configs.get_datasets()
    assert (first.repetition, second.repetition) == ("sample_id", None) and configs.repetitions == ["sample_id", None]
    assert first.is_regression and second.is_classification and second.signal_type() == "absorbance"
    for name, values in (("aggregate", ["sample_id"]), ("task_type", ["regression"] * 3)):
        with pytest.raises(ValueError, match=rf"{name} list length \({len(values)}\) must match number of datasets \(2\)"):
            DatasetConfigs([files, files], **{name: values})


def test_datasets_of_one_name_keep_their_own_settings(files):
    pair = DatasetConfigs([{**files, "name": "wheat", "repetition": "sample_id"}, {**files, "name": "wheat", "task_type": "multiclass"}])
    first, second = pair.get_datasets()
    assert (first.name, second.name) == ("wheat", "wheat") and (first.repetition, second.repetition) == ("sample_id", None) and second.is_classification


def test_the_declared_samples_stay_together_beside_another_aggregation(files):
    pd.read_csv(files["train_m"], sep=";").assign(scan=np.arange(24)).to_csv(files["train_m"], sep=";", index=False)
    spec = specification(files, sample_index={"by": "id", "key": "sample_id", "observation_id": "scan"}, aggregate={"by": "batch"})
    dataset = DatasetConfigs.from_io(spec).get_dataset_at(0)
    assert (dataset.repetition, dataset.aggregate) == ("sample_id", "batch")


# What the SDK says


@pytest.mark.parametrize("key", ["fit_influence", "strict_weight_support", "custom_provenance"])
def test_a_key_without_effect_is_named(files, key):
    with pytest.warns(UserWarning, match=f"'{key}'.*have no effect"):
        DatasetConfigs({**files, key: True})


def test_several_sources_with_repetitions_say_how_they_are_paired(files):
    pair = {**files, "train_x": [files["train_x"]] * 2}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DatasetConfigs(pair).get_dataset_at(0)
    with pytest.warns(UserWarning, match="all 2 sources.*paired by position"):
        DatasetConfigs(pair, repetition="sample_id").get_dataset_at(0)


@pytest.mark.parametrize("key", ["group_by", "groupby"])
def test_group_by_combines_predictions_and_no_spectra(tmp_path, key):
    """It is another name of `aggregate`, and a warning says it: in a split step the same word names the groups of the folds."""
    config = {"train_x": np.arange(12.0).reshape(6, 2) ** 2, "train_y": np.array([0.0, 2.0, 10.0, 12.0, 20.0, 22.0]), "train_group": pd.DataFrame({"batch": list("aabbcc")})}
    with pytest.warns(UserWarning, match=f"The dataset key '{key}' is read as 'aggregate'.*'split': <splitter>, 'group_by': 'batch'"):
        dataset = DatasetConfigs({**config, "task_type": "regression", key: "batch"})
    result = nirs4all.run([KFold(3), DummyRegressor()], dataset, workspace_path=tmp_path, verbose=0, refit=False, save_artifacts=False, save_charts=False)
    rows = {str(row["fold_id"]): row["val_score"] for row in result.predictions.filter_predictions(partition="val")}
    # Each fold holds one batch, with the means 1, 11 and 21. The other batches predict 16, 11 and 6.
    assert sorted(rows[f"fold{fold}_agg"] for fold in range(3)) == pytest.approx([0.0, 15.0, 15.0], abs=1e-9)
    # For each spectrum, the errors are 16 and 14, 1 and 1, 14 and 16: no spectrum was averaged.
    assert sorted(rows[f"fold{fold}"] for fold in range(3)) == pytest.approx([1.0, 226**0.5, 226**0.5])


@pytest.mark.parametrize("extra", [{"group_by": ["batch", "sample_id"]}, {"aggregate": "sample_id", "group_by": "batch"}])
def test_a_group_by_that_is_not_read_says_so(files, extra):
    with pytest.warns(UserWarning, match="'group_by' is not used"):
        DatasetConfigs({**files, **extra})


# Runs


def test_a_run_scores_each_sample_and_refuses_an_aggregate_that_is_no_column(tmp_path, files):
    def scores(dataset, name):
        result = nirs4all.run([KFold(3), Ridge()], dataset, workspace_path=tmp_path / name, verbose=0, save_artifacts=False)
        rows = result.predictions.filter_predictions(partition="val")
        return {row["fold_id"]: (row["n_samples"], row["val_score"]) for row in rows if str(row["fold_id"]).endswith("_agg")}

    each = scores(DatasetConfigs({**files, "aggregate": "sample_id"}), "mapping")
    assert each["fold0_agg"][0] == 4  # 8 scans
    assert scores(DatasetConfigs.from_io(specification(files, aggregate={"by": "sample_id"})), "io") == each
    with pytest.raises(ValueError, match="no metadata column `smaple_id`. Its columns: sample_id, batch"):
        scores(DatasetConfigs({**files, "aggregate": "smaple_id"}), "wrong")


def test_a_plan_keeps_the_scans_of_a_named_sample_in_one_fold(tmp_path):
    names = [f"S{row // 3:02d}" for row in range(36)]
    table = pd.DataFrame(np.random.default_rng(0).normal(size=(36, 8)), columns=BANDS)
    table.insert(0, "protein", table.sum(axis=1))
    table.insert(0, "sample_id", names)
    table.to_csv(tmp_path / "scans.csv", index=False)
    configs = DatasetConfigs.from_io(nio.infer(str(tmp_path / "scans.csv")))
    assert configs.get_dataset_at(0).repetition == "sample_id"
    result = nirs4all.run([KFold(4, shuffle=True, random_state=1), Ridge()], configs, workspace_path=tmp_path / "ws", verbose=0, save_artifacts=False)
    folds = [row["sample_indices"] for row in result.predictions.filter_predictions(partition="val") if row["fold_id"] in {"fold0", "fold1", "fold2", "fold3"}]
    assert sorted(row for rows in folds for row in rows) == list(range(36))
    assert sum(len({names[row] for row in rows}) for rows in folds) == 12


def test_a_run_reads_later_batches_without_targets_and_refuses_rows_that_do_not_fit(tmp_path):
    x = np.random.default_rng(0).normal(size=(30, 4))
    dataset = SpectroDataset("rows")
    dataset.add_samples(x[:20])
    dataset.add_targets(x[:20, 0])
    for start in (20, 25):
        dataset.add_samples(x[start:start + 5], {"partition": "predict"})
    assert nirs4all.run([KFold(3), Ridge()], dataset, workspace_path=tmp_path, verbose=0).num_predictions
    dataset.add_metadata(pd.DataFrame({"plant": range(19)}))
    with pytest.raises(ValueError, match=r"metadata have 19 rows for 20 \+ 10 samples"):
        nirs4all.run([KFold(3), Ridge()], dataset, workspace_path=tmp_path, verbose=0)

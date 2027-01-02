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
from tests._core_reads import lines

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
    np.testing.assert_array_equal(dataset.x(), np.loadtxt(files["train_x"], delimiter=";", skiprows=1, ndmin=2))
    np.testing.assert_array_equal(dataset.y(), np.loadtxt(files["train_y"], delimiter=";", skiprows=1, ndmin=2))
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
        assert dataset.metadata().empty and dataset.metadata_columns == []


@pytest.mark.parametrize("name, rows, first", [("regression", (131, 60), (15.56, 27.53)), ("multi", (131, 60), (15.56, 27.53)), ("binary", (138, 91), (0, 0))])
def test_the_examples_without_a_header_keep_their_first_sample(name, rows, first):
    folder = Path(__file__).resolve().parents[3] / "examples" / "sample_data"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dataset = DatasetConfigs(str(folder / f"{name}.yaml")).get_dataset_at(0)
    targets = [dataset.y({"partition": part}).ravel() for part in ("train", "test")]
    assert tuple(map(len, targets)) == rows and tuple(target[0] for target in targets) == first
    with pytest.warns(UserWarning) as said:  # Without the declaration, the first sample names the bands.
        DatasetConfigs(str(folder / name)).get_dataset_at(0)
    assert ["sample is lost" in str(warning.message) for warning in said] == [True]
    assert Path(said[0].filename).name == "config.py"


def test_the_metadata_of_the_validation_stay_on_its_rows(tmp_path):
    config = {}
    for part, rows in (("train", 3), ("val", 2), ("test", 2)):
        pd.DataFrame(np.arange(rows * 2.0).reshape(rows, 2), columns=BANDS[:2]).to_csv(tmp_path / f"{part}.csv", sep=";", index=False)
        config |= {f"{part}_x": str(tmp_path / f"{part}.csv"), f"{part}_y": np.arange(rows) + 0.5}
    pd.DataFrame({"batch": ["b1", "b2"]}).to_csv(tmp_path / "val_group.csv", sep=";", index=False)
    config["val_group"] = str(tmp_path / "val_group.csv")
    for made in (DatasetConfigs(config), DatasetConfigs.from_io(config)):
        dataset = made.get_dataset_at(0)
        assert dataset.metadata_column("batch", {"partition": "val"}).tolist() == ["b1", "b2"]
        assert [dataset.metadata_column("batch", {"partition": part}).tolist() for part in ("train", "test")] == [[None] * 3, [None] * 2]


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

    calls, read = [], nio.load_rows
    monkeypatch.setattr(config.nio, "load_rows", lambda **given: calls.append(given) or read(**given))
    configs = DatasetConfigs(files)
    configs.get_dataset_at(0).set_tag("mine", [0], 1)
    assert configs.get_dataset_at(0).tags == [] and len(calls) == 1
    configs = DatasetConfigs([files, files])
    configs.max_cache_bytes = 0
    assert len(configs.get_datasets()) == 2 and not configs.cache


def test_a_wrong_configuration_is_refused_before_a_run(files):
    for config, message in ((42, "Invalid dataset configuration type: int"), ("does_not_exist", "there is no file `does_not_exist`"), ({"task_type": "regression"}, "names no data")):
        with pytest.raises(ValueError, match=message):
            DatasetConfigs(config)
    with pytest.raises(ValueError, match=r"`configs` has no entry 'other' with this configuration. .*DatasetConfigs\(config\)"):
        DatasetConfigs(files).get_dataset(files, "other")


# Settings


def test_an_argument_replaces_the_setting_of_the_configuration_and_of_a_dataset(files):
    written = {"repetition": "batch", "aggregate_method": "mean", "aggregate_exclude_outliers": True}
    memory = DatasetConfigs({**files, **written}).get_dataset_at(0)
    assert settings_of(memory) == ("batch", "batch", "mean", True)
    assert settings_of(DatasetConfigs({**files, "aggregate": "sample_id"}).get_dataset_at(0)) == ("sample_id", "sample_id", None, False)
    given = {"repetition": "sample_id", "aggregate": "sample_id", "aggregate_method": "median", "aggregate_exclude_outliers": False}
    for config in (DatasetConfigs({**files, **written}, **given), DatasetConfigs.from_io({**files, **written}, **given), DatasetConfigs(memory, **given)):
        assert settings_of(config.get_dataset_at(0)) == ("sample_id", "sample_id", "median", False) and config.repetitions == ["sample_id"]
    for dataset in (memory, {**files, **written}):
        assert settings_of(DatasetConfigs(dataset, aggregate=False).get_dataset_at(0))[:2] == ("batch", False)
        with pytest.raises(ValueError, match="the target does not name the samples"):
            DatasetConfigs(dataset, aggregate=True).get_dataset_at(0)
    for config in (DatasetConfigs({**files, "task_type": "classification"}), DatasetConfigs(files, task_type="classification")):
        assert config.get_dataset_at(0).is_classification
    for dataset in (memory, {**files, **written}):
        assert DatasetConfigs(dataset, task_type="multiclass", signal_type="absorbance").get_dataset_at(0).is_classification


def test_a_setting_beside_a_dataset_in_memory_keeps_its_other_ones(files):
    memory = DatasetConfigs(files).get_dataset_at(0)
    for value in (True, 1, ["batch"]):
        with pytest.raises(ValueError, match="`aggregate`"):
            memory.set_aggregate(value)
    memory.set_aggregate("batch")
    for dataset in (memory, {**files, "aggregate": "batch"}):
        assert settings_of(DatasetConfigs(dataset, repetition="sample_id").get_dataset_at(0)) == ("sample_id", "batch", None, False)
        # The column `sample_id` names each sample twice, so it is the repetition of the two datasets.
        assert settings_of(DatasetConfigs(dataset, aggregate_method="median").get_dataset_at(0)) == ("sample_id", "batch", "median", False)


def test_a_list_of_settings_has_one_for_each_dataset(files):
    configs = DatasetConfigs([files, files], repetition=["batch", None], task_type=["auto", "multiclass"], signal_type=[None, "absorbance"])
    first, second = configs.get_datasets()
    assert (first.repetition, second.repetition) == ("batch", "sample_id") and configs.repetitions == ["batch", None]
    assert first.is_regression and second.is_classification and second.signal_type() == "absorbance"
    for name, values in (("aggregate", ["sample_id"]), ("task_type", ["regression"] * 3)):
        with pytest.raises(ValueError, match=rf"{name} list length \({len(values)}\) must match number of datasets \(2\)"):
            DatasetConfigs([files, files], **{name: values})


def test_datasets_of_one_name_keep_their_own_settings(files):
    pair = DatasetConfigs([{**files, "name": "wheat", "repetition": "batch"}, {**files, "name": "wheat", "task_type": "multiclass"}])
    first, second = pair.get_datasets()
    assert (first.name, second.name) == ("wheat", "wheat") and (first.repetition, second.repetition) == ("batch", "sample_id") and second.is_classification
    first, second = (pair.get_dataset(*entry) for entry in pair.configs)
    assert (first.repetition, second.repetition) == ("batch", "sample_id") and second.is_classification and not first.is_classification


# What the SDK says


def test_a_warning_of_the_reading_is_said_when_the_dataset_is_described(files):
    with pytest.warns(UserWarning, match="'colour' have no effect"):
        DatasetConfigs({**files, "colour": "red"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DatasetConfigs(files).get_dataset_at(0)


def test_group_by_combines_predictions_and_no_spectra(tmp_path):
    """It is another name of `aggregate`, and a warning says it: in a split step the same word names the groups of the folds."""
    config = {"train_x": np.arange(12.0).reshape(6, 2) ** 2, "train_y": np.array([0.0, 2.0, 10.0, 12.0, 20.0, 22.0]), "train_group": pd.DataFrame({"batch": list("aabbcc")})}
    with pytest.warns(UserWarning, match="'group_by' is read as 'aggregate'"):
        dataset = DatasetConfigs({**config, "task_type": "regression", "group_by": "batch"})
    result = nirs4all.run([KFold(3), DummyRegressor()], dataset, workspace_path=tmp_path, verbose=0, refit=False, save_artifacts=False, save_charts=False)
    validation = lines(result.models.score_on(unit="scan"), partition="cv")
    assert [len(row["predicted"]) for row in validation if row["fold"] in ("fold0", "fold1", "fold2")] == [2, 2, 2]
    rows = {row["fold"]: row["score"] for row in validation}
    batches = {row["fold"]: row["score"] for row in lines(result, partition="cv")}
    # Each fold holds one batch, with the means 1, 11 and 21. The other batches predict 16, 11 and 6.
    assert sorted(batches[f"fold{fold}"] for fold in range(3)) == pytest.approx([0.0, 15.0, 15.0], abs=1e-9)
    # For each spectrum, the errors are 16 and 14, 1 and 1, 14 and 16: no spectrum was averaged.
    assert sorted(rows[f"fold{fold}"] for fold in range(3)) == pytest.approx([1.0, 226**0.5, 226**0.5])


# Runs


def test_a_run_scores_each_sample_and_refuses_an_aggregate_that_is_no_column(tmp_path, files):
    def scores(dataset, name):
        result = nirs4all.run([KFold(3), Ridge()], dataset, workspace_path=tmp_path / name, verbose=0, save_artifacts=False)
        return {row["fold"]: (len(row["predicted"]), row["score"]) for row in lines(result.models.average_scans(), partition="cv")}

    each = scores(DatasetConfigs({**files, "aggregate": "sample_id"}), "mapping")
    assert each["fold0"][0] == 4  # 8 scans
    assert scores(DatasetConfigs.from_io(specification(files, aggregate={"by": "sample_id"})), "io") == each
    with pytest.raises(ValueError, match="the dataset has no `smaple_id`. Its metadata columns: sample_id, batch"):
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
    folds = [row["positions"] for row in lines(result.models.score_on(unit="scan"), partition="cv") if row["fold"] in {"fold0", "fold1", "fold2", "fold3"}]
    assert sorted(row for rows in folds for row in rows) == list(range(36))
    assert sum(len({names[row] for row in rows}) for rows in folds) == 12


def test_a_run_reads_later_batches_without_targets_and_refuses_rows_that_do_not_fit(tmp_path):
    x = np.random.default_rng(0).normal(size=(30, 4))
    dataset = SpectroDataset("rows")
    dataset.add_samples(x[:20])
    dataset.add_targets(x[:20, 0])
    for start in (20, 25):
        dataset.add_samples(x[start:start + 5], {"partition": "predict"})
    assert len(nirs4all.run([KFold(3), Ridge()], dataset, workspace_path=tmp_path, verbose=0).models)
    dataset.add_metadata(pd.DataFrame({"plant": range(19)}))
    with pytest.raises(ValueError, match=r"metadata have 19 rows for 20 \+ 10 samples"):
        nirs4all.run([KFold(3), Ridge()], dataset, workspace_path=tmp_path, verbose=0)

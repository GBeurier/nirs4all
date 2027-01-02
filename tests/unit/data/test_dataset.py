"""The view of a dataset: rows, selectors, targets, metadata, copies, and what the rows share."""

import datetime
import json

import numpy as np
import pandas as pd
import pytest
from nirs4all_io.frame import read_frame
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data import SignalType, SpectroDataset, detect_signal_type, normalize_signal_type
from nirs4all.data.dataset import view
from nirs4all.data.inputs import array_rows
from tests._core_reads import lines, record_of


@pytest.fixture
def dataset() -> SpectroDataset:
    """Four rows to train and two to test, with a target, two metadata columns and bands in nm."""
    data = SpectroDataset("wheat")
    data.add_samples(np.arange(12.0).reshape(4, 3), {"partition": "train"}, wavelengths=["1000", "1010", "1020"], unit="nm")
    data.add_samples(np.arange(12.0, 18.0).reshape(2, 3), {"partition": "test"})
    data.add_targets([1.5, 2.5, 3.5, 4.5, 5.5, 6.5])
    data.add_metadata(pd.DataFrame({"site": ["A", "A", "B", "B", "A", "C"], "scan": [1, 2, 1, 2, 1, None]}))
    return data


# Rows


def test_the_rows_keep_the_order_of_the_user(dataset):
    assert (dataset.num_samples, dataset.n_sources, dataset.num_features) == (6, 1, 3)
    assert dataset.index_column("sample") == [0, 1, 2, 3, 4, 5]
    assert dataset.index_column("partition") == ["train"] * 4 + ["test"] * 2
    np.testing.assert_array_equal(dataset.x({"partition": "test"}), [[12, 13, 14], [15, 16, 17]])
    np.testing.assert_array_equal(dataset.x_rows([5, 0])[:, 0], [15, 0])
    data = SpectroDataset()
    data.add_samples(np.arange(4.0)[:, None], {"partition": ["train", "test", "train", "test"], "sample": ["d", "b", "c", "a"]})
    assert data.x({"partition": "test"}).ravel().tolist() == [1, 3]
    assert data.index_column("sample", {"partition": "train"}) == ["d", "c"]


def test_spectra_are_numbers_of_64_bits(dataset):
    data = SpectroDataset()
    data.add_samples(np.float32([[0.1, 0.2]]))
    assert data.x().dtype == np.float64 and data.x()[0, 0] == np.float32(0.1)
    dataset.x()[0, 0] = 99  # The view gives a copy.
    assert dataset.x()[0, 0] == 0


def test_sources_have_their_own_width_and_bands():
    data = SpectroDataset()
    data.add_samples([np.ones((2, 3)), np.zeros((2, 2))], wavelengths=[["1000", "1010", "1020"], ["fat", "ash"]], unit=["nm", None])
    data.add_samples([np.full((1, 3), 5), np.full((1, 2), 6)], {"partition": "test"})
    assert (data.features_sources(), data.num_features) == (2, [3, 2])
    assert data.x().shape == (3, 5)
    assert [block.shape for block in data.x({"partition": "test"}, concat_source=False)] == [(1, 3), (1, 2)]
    assert (data.header_unit(0), data.header_unit(1), data.headers(1)) == ("nm", None, ["fat", "ash"])


@pytest.mark.parametrize("read, message", [
    (lambda d: d.x(layout="3d"), "layout '3d' is not supported"),
    (lambda d: d.headers(1), "no source 1"), (lambda d: d.metadata(columns=["farm"]), "Columns not found"), (lambda d: d.metadata_column("farm"), "'farm' not found"),
    (lambda d: SpectroDataset().x(), "No features available"),
])
def test_what_is_not_there_is_refused_by_its_name(dataset, read, message):
    with pytest.raises((ValueError, IndexError), match=message):
        read(dataset)


def test_sources_with_other_numbers_of_rows_change_nothing(dataset):
    uneven = [np.ones((6, 3)), np.ones((5, 2))]
    empty, two = SpectroDataset(), SpectroDataset()
    two.add_samples([np.zeros((2, 3)), np.ones((2, 2))])
    for data, rows, sources in ((empty, 0, 0), (two, 2, 2)):
        with pytest.raises(ValueError, match=r"same sample count, got \[6, 5\]"):
            data.add_samples(uneven)
        assert (data.num_samples, data.n_sources) == (rows, sources)
    np.testing.assert_array_equal(two.x(), [[0, 0, 0, 1, 1]] * 2)


@pytest.mark.parametrize("data, options, message", [
    (np.ones(3), {}, "not arrays of shape"),
    (np.ones((1, 2, 3)), {}, "not arrays of shape"), (np.ones((1, 3)) + 1j, {}, "real numbers, and not complex ones"),
])
def test_refused_rows_leave_the_dataset_as_it_was(dataset, data, options, message):
    with pytest.raises(ValueError, match=message):
        dataset.add_samples(data, **options)
    assert dataset.num_samples == 6 and dataset.x().shape == (6, 3) and dataset.headers(0) == ["1000", "1010", "1020"]


@pytest.mark.parametrize("filled", [False, True])
def test_a_wrong_second_source_adds_no_row_to_the_first(filled):
    data, first = SpectroDataset("pair"), [np.ones((2, 3)), np.zeros((2, 2))]
    headers = [["1", "2", "3"], ["fat", "ash"]]
    if filled:
        data.add_samples(first, feature_names=headers)
    new = [np.full((1, 3), 5.0), np.full((1, 2), 6.0)]
    for wrong, names in (([new[0], np.full((2, 2), 6.0)], headers), (new, [headers[0], ["fat"]])):
        with pytest.raises(ValueError):
            data.add_samples(wrong, feature_names=names)
    assert data.num_samples == (2 if filled else 0)
    data.add_samples(new, feature_names=headers)
    expected = [np.vstack([old, rows]) if filled else rows for old, rows in zip(first, new, strict=True)]
    for source, matrix in enumerate(data.x(concat_source=False)):
        np.testing.assert_array_equal(matrix, expected[source])
        assert data.headers(source) == headers[source]


# Bands and signal


def test_each_source_keeps_its_bands_and_their_unit():
    data = SpectroDataset()
    data.add_samples([np.ones((2, 3)), np.ones((2, 2))], wavelengths=[["1000.5", "2000.3", "3000.7"], ["780", "1000"]], unit=["cm-1", "nm"])
    for number in range(2):
        data.augment_samples([np.full((2, 3), number), np.full((2, 2), number)], f"noise_{number}", {"partition": "train"})
    assert data.num_samples == 6 and data.headers(1) == ["780", "1000"] and [data.header_unit(source) for source in (0, 1)] == ["cm-1", "nm"]
    assert data.bands(src=0).tolist() == [1000.5, 2000.3, 3000.7]
    np.testing.assert_allclose(data.bands("cm-1", 1), [12820.512820512822, 10000])
    np.testing.assert_allclose(data.bands("nm", 0), [9995.002498750625, 4999.250112483127, 3332.555736994701])


def test_the_signal_of_a_source_is_found_in_its_own_spectra():
    spectra = np.random.default_rng(0).uniform(0.2, 0.9, (30, 50))
    data = SpectroDataset()
    data.add_samples([spectra, spectra * 100])
    found = [data.detect_signal_type(source, force_redetect=True) for source in (0, 1)]
    assert found == [detect_signal_type(spectra), detect_signal_type(spectra * 100)] and found[0][0] != found[1][0]


def test_the_signal_is_declared_or_found():
    spectra = np.random.default_rng(0).uniform(0.2, 0.9, (30, 50))
    data = SpectroDataset()
    data.add_samples(spectra)
    assert data.signal_types == [detect_signal_type(spectra)[0]]
    data.set_signal_type("%R")
    assert data.signal_type() == SignalType.REFLECTANCE_PERCENT
    assert data.detect_signal_type()[1:] == (1.0, "User-specified")
    assert detect_signal_type(spectra * 100)[0] in (SignalType.REFLECTANCE_PERCENT, SignalType.TRANSMITTANCE_PERCENT)
    assert detect_signal_type(np.empty((0, 3))) == (SignalType.UNKNOWN, 0.0, "Empty data")
    assert [normalize_signal_type(name) for name in ("A", "log(1/R)", "kubelka-munk")] == [SignalType.ABSORBANCE, SignalType.LOG_1_R, SignalType.KUBELKA_MUNK]
    assert [normalize_signal_type(signal) for signal in SignalType] == list(SignalType)
    with pytest.raises(ValueError, match="signal_type: 'volts' is not valid; expected one of 'auto', 'absorbance'"):
        data.set_signal_type("volts")


# Targets


@pytest.mark.parametrize("task", [None, "regression"])
def test_targets_of_two_calls_keep_every_digit(task):
    data = SpectroDataset()
    data.add_samples(np.zeros((4, 1)))
    if task:
        data.set_task_type(task)
    data.add_targets(np.float32([0.1, 0.3]))
    data.add_targets(np.array([1, 1 + 1e-10]))
    assert data.is_regression and data.y().dtype == np.float64
    assert data.y().ravel().tolist() == [float(np.float32(0.1)), float(np.float32(0.3)), 1, 1 + 1e-10]
    data.y({"y": "raw"})[0, 0] = 99  # The view gives a copy.
    assert data.y({"y": "raw"})[0, 0] == np.float32(0.1)


def test_the_texts_that_numpy_writes_for_a_missing_value_are_no_class():
    data = SpectroDataset()
    data.add_samples(np.zeros((5, 1)))
    data.add_targets(np.array(["pear", "nan", "apple", "NaN", "Nan"]))
    np.testing.assert_array_equal(data.y().ravel(), [2, np.nan, 1, np.nan, 0])
    assert data.num_classes == 3


def test_a_missing_target_is_nan_and_a_partition_can_have_none(dataset):
    dataset.add_samples(np.ones((2, 3)), {"partition": "predict"})
    assert dataset.y({"partition": "predict"}).shape == (0, 1) and len(dataset.y()) == 6
    dataset.check_row_counts()
    data = SpectroDataset()
    data.add_samples(np.zeros((3, 1)))
    data.add_targets([1.5, None, np.nan])
    assert np.isnan(data.y().ravel()).tolist() == [False, True, True]
    with pytest.raises(ValueError, match="3 columns, and the first ones have 1"):
        data.add_targets(np.zeros((1, 3)))
    assert len(data.y()) == 3


def test_several_targets_are_columns():
    data = SpectroDataset()
    data.add_samples(np.zeros((2, 1)))
    data.add_targets(np.array([[1.5, 10], [2.5, 20]]))
    assert data.y().tolist() == [[1.5, 10], [2.5, 20]]
    assert record_of(data)["dataset"]["y"]["values"] == [[1.5, 10], [2.5, 20]]


# Metadata and tags


def test_metadata_is_a_pandas_table_with_the_cells_of_the_user(dataset):
    table = dataset.metadata({"partition": "test"})
    assert isinstance(table, pd.DataFrame) and table["site"].tolist() == ["A", "C"]
    assert dataset.metadata(columns=["scan"]).columns.tolist() == ["scan"] and dataset.metadata_columns == ["site", "scan"]
    dataset.add_metadata_column("height", [1.5, 2, 3, 4, 5, 6])
    assert dataset.metadata_columns == ["site", "scan", "height"] and dataset.metadata_column("height").tolist() == [1.5, 2, 3, 4, 5, 6]
    dates = pd.date_range("2026-01-01", periods=6)
    dataset.add_metadata_column("date", dates)
    assert len(dataset.metadata({"date": lambda date: date.day == 2})) == 1
    dataset.update_metadata("date", [dates[1]], {"date": dates[0]})
    assert dataset.metadata()["date"].iloc[0] == dates[1]
    dataset.add_metadata(None)
    assert len(dataset.metadata()) == 6
    dataset.update_metadata("site", ["X", "Y"], {"partition": "test"})
    assert dataset.metadata_column("site").tolist() == ["A", "A", "B", "B", "X", "Y"]
    for add, message in (
        (lambda: dataset.add_metadata_column("site", [0] * 6), "already exists"), (lambda: dataset.add_metadata_column("w", [0]), "1 != metadata rows 6"),
        (lambda: dataset.update_metadata("site", ["X"]), "Length mismatch"), (lambda: dataset.add_metadata([1, 2]), "Unsupported data type"),
        (lambda: dataset.add_metadata(np.ones((1, 2)), headers=["a", "a"]), "two columns 'a'"),
    ):
        with pytest.raises(ValueError, match=message):
            add()


def test_metadata_of_several_calls_and_kinds():
    data = SpectroDataset()
    data.add_samples(np.zeros((4, 1)))
    data.add_metadata(pd.DataFrame({"lot": [1, "b"], "day": [datetime.date(2024, 1, 31), None], "deep": [2**53 + 1, 2]}, index=[7, 9]))
    data.add_metadata(pd.DataFrame({"lot": [3, 4], "site": ["A", "B"]}))
    assert data.metadata()["lot"].tolist() == ["1", "b", "3", "4"]
    assert data.metadata()["site"].tolist() == [None, None, "A", "B"]
    assert data.metadata()["deep"].tolist() == [str(2**53 + 1), "2", None, None]  # A double would lose the last digit.
    assert record_of(data)["dataset"]["metadata"]["day"] == ["2024-01-31", None, None, None]
    data = SpectroDataset()
    data.add_samples(np.zeros((2, 1)))
    data.add_metadata(np.array([["a", "b"], ["c", "d"]]))
    assert data.metadata_columns == ["meta_0", "meta_1"]


def test_metadata_can_come_before_the_spectra():
    data = SpectroDataset()
    data.add_metadata(np.array([["a"], ["b"]]), headers=["group"])
    assert data.metadata_columns == ["group"]
    data.add_samples(np.zeros((2, 1)))
    assert data.metadata_column("group").tolist() == ["a", "b"]


def test_metadata_goes_to_the_samples_that_have_none():
    data = SpectroDataset()
    names = [f"s{row}" for row in range(30)]
    for batch in range(3):
        data.add_samples(np.full((10, 1), batch), {"partition": "train"})
    for rows in (slice(0, 10), slice(10, 30)):  # The rows of two batches can come together.
        data.add_targets(np.arange(30.0)[rows])
        data.add_metadata(pd.DataFrame({"name": names[rows]}))
    data.check_row_counts()
    assert data.y()[:, 0].tolist() == list(range(30)) and data.metadata_column("name").tolist() == names
    data.add_samples(np.zeros((5, 1)), {"partition": "test"})  # A partition without metadata has one missing cell for each sample.
    assert data.metadata_column("name", {"partition": "train"}).tolist() == names
    assert data.metadata({"partition": "test"})["name"].tolist() == [None] * 5
    data.add_samples(np.zeros((5, 1)), {"partition": "predict"})
    with pytest.warns(UserWarning, match="The 5 rows of metadata belong to the partition 'test', which had samples without metadata, and not to 'predict'"):
        data.add_metadata(pd.DataFrame({"name": list("abcde")}))


def test_a_dataset_without_metadata():
    data = SpectroDataset()
    data.add_samples(np.zeros((2, 1)))
    data.add_metadata(None)
    assert data.metadata().empty and data.metadata_columns == []
    for ask in (lambda: data.metadata_column("a"), lambda: data.metadata_numeric("a"), lambda: data.update_metadata("a", [1, 2]), lambda: data.add_metadata_column("a", [1, 2])):
        with pytest.raises(ValueError, match="No metadata available"):
            ask()


# Copies


def test_copies_follow_their_rows(dataset):
    new = dataset.augment_samples(np.full((3, 3), -1.0), "noise", {"site": "A", "partition": "train"}, count=[1, 2])
    assert new == [6, 7, 8] and dataset.copied_rows.tolist() == [0, 1, 1] and dataset.num_samples == 9
    assert dataset.index_column("origin") == [0, 1, 2, 3, 4, 5, 0, 1, 1]
    assert dataset.index_column("augmentation", {"sample": [7]}) == ["noise"]
    assert dataset.x({"partition": "train"}).shape == (7, 3) and dataset.x({"partition": "train"}, include_augmented=False).shape == (4, 3)
    assert dataset.y({"site": "A"}).ravel().tolist() == [1.5, 2.5, 5.5, 1.5, 2.5, 2.5]
    assert dataset.metadata_column("site", {"partition": "train"}).tolist() == ["A", "A", "B", "B", "A", "A", "A"]
    assert dataset.x_rows([7]).tolist() == [[-1, -1, -1]]


def test_copies_have_one_processing(dataset):
    with pytest.raises(ValueError, match="one processing"):
        dataset.augment_samples(np.ones((6, 3)), "noise", processings=['raw', 'snv'])


# What the rows share


def test_the_record_has_what_the_view_shows(dataset):
    dataset.update_metadata("site", ["C", "D"], {"partition": "test"})
    dataset.set_independent_unit_ids("site")
    record = record_of(dataset)["dataset"]
    assert record["partitions"]["values"] == ["train"] * 4 + ["test"] * 2
    assert record["sources"][0]["array"]["values"] == dataset.x().tolist() and record["y"]["values"] == dataset.y().ravel().tolist()
    assert record["sources"][0]["axis_units"] == {"feature": "nm"} and record["metadata"]["site"] == ["A", "A", "B", "B", "C", "D"]
    assert record["independent_unit_ids"] == ["A", "A", "B", "B", "C", "D"]
    with pytest.raises(ValueError, match="Unknown metadata column 'farm' for the independent units"):
        dataset.set_independent_unit_ids("farm")


def test_a_subclass_gives_its_own_targets_to_a_run():
    class InPercent(SpectroDataset):
        def y(self, selector=None, include_augmented=True):
            return 100 * super().y(selector, include_augmented)

    x, y = np.random.default_rng(1).normal(size=(20, 3)), np.arange(20) / 20
    data = InPercent("wheat")
    data.add_samples(x, {"partition": "train"})
    data.add_targets(y)
    result = nirs4all.run([KFold(2), Ridge()], data, save_artifacts=False)
    row, = lines(result, partition="cv", fold="folds")
    np.testing.assert_allclose(np.ravel(row["measured"]), 100 * y[row["positions"]])
    train, held = next(KFold(2).split(x))
    first, = lines(result, partition="cv", fold="fold0")
    np.testing.assert_allclose(np.ravel(first["predicted"]), Ridge().fit(x[train], 100 * y[train]).predict(x[held])[np.argsort(np.argsort(first["positions"]))])


def test_the_summary_names_the_parts(dataset):
    text = str(dataset)
    for part in ("wheat", "regression", "train: 4, test: 2", "3 columns in nm", "site, scan"):
        assert part in text


def test_the_summary_describes_spectra_and_targets_with_missing_cells():
    spectra = np.random.default_rng(0).uniform(-0.1, 2, (30, 50))
    spectra[3, 4] = spectra[7, 0] = np.nan
    assert detect_signal_type(spectra)[0] == SignalType.ABSORBANCE
    data = nirs4all.dataset(spectra, np.r_[np.nan, np.arange(1.5, 30.0)], target_names=["protein"])
    assert data.signal_type() == SignalType.ABSORBANCE
    text = str(data)
    assert f"from {np.nanmin(spectra):.5g} to {np.nanmax(spectra):.5g}, mean {np.nanmean(spectra):.5g}, standard deviation {np.nanstd(spectra):.5g}, missing cells: 2" in text
    assert "Target protein: from 1.5 to 29.5, mean 15.5, standard deviation 8.3666, missing cells: 1" in text
    assert "Target y: 3 classes, missing cells: 0" in str(nirs4all.dataset(spectra, ["a", "b", "c"] * 10))
    spectra[0, 0] = np.inf
    assert detect_signal_type(spectra)[0] == SignalType.ABSORBANCE


def test_preprocessed_spectra_are_recognised():
    spectra = np.random.default_rng(0).uniform(0.2, 0.9, (30, 50))
    centred = (spectra - spectra.mean(axis=1, keepdims=True)) / spectra.std(axis=1, keepdims=True)
    signal, confidence, reason = detect_signal_type(centred)
    assert (signal, confidence) == (SignalType.PREPROCESSED, 0.9) and "preprocessed" in reason
    assert nirs4all.dataset(centred).signal_type() == SignalType.PREPROCESSED


def test_rows_index_a_numpy_matrix(dataset):
    rows = dataset.rows({"site": lambda name: name == "A"})
    assert isinstance(rows, pd.DataFrame)
    np.testing.assert_array_equal(dataset.x()[rows["position"]], dataset.x({"site": "A"}))
    assert rows["position"].tolist() == [0, 1, 4]
    dataset.set_tag("flag", np.arange(6), np.array([True, False] * 3))
    assert dataset.get_tag("flag").dtype == bool
    np.testing.assert_array_equal(dataset.x({"flag": True}), dataset.x()[::2])
    dataset.remove_tag("flag")
    assert dataset.tags == []
    with pytest.raises(ValueError, match="Unknown tag 'flag'"):
        dataset.remove_tag("flag")
    encoded, _ = dataset.metadata_numeric("site", method="onehot")
    assert encoded.shape == (6, 3) and encoded.dtype == np.float64


def test_a_run_reads_the_matrix_of_the_dataset_and_makes_it_once(dataset):
    made = dataset.declared()
    (numbers,) = made.lent.arrays
    np.testing.assert_array_equal(numbers.reshape(6, 3), dataset.x())
    assert np.shares_memory(numbers, dataset._x[0])
    nirs4all.run([KFold(2), Ridge()], dataset, verbose=0, save_artifacts=False, save_charts=False)
    assert dataset.declared() is made and dataset.declared().lent is made.lent
    dataset.update_metadata("site", ["Z"], {"sample": [0]})
    assert dataset.declared() is not made
    assert record_of(dataset)["dataset"]["metadata"]["site"][0] == "Z"


def test_the_written_form_of_a_dataset_trains_the_same_models(dataset):
    options = {"verbose": 0, "save_artifacts": False, "save_charts": False}
    written = json.loads(json.dumps(record_of(dataset)))
    assert written["schema"] == "nirs4all.dataset.v4"
    one, two = (nirs4all.run([KFold(2), Ridge()], data, **options).best for data in (dataset, written))
    assert one.score("cv.rmse") == two.score("cv.rmse") and one.score("test.rmse") == two.score("test.rmse")


def test_folds_of_several_cross_validations_keep_their_number(dataset):
    """A row is held out once in each of them."""
    pairs = [([2, 3], [0, 1]), ([0, 1], [2, 3]), ([1, 3], [0, 2]), ([0, 2], [1, 3])]
    dataset.set_folds({"fold_id": f"f{at}", "train_sample_ids": train, "validation_sample_ids": held, "metadata": {"repetition": at // 2}} for at, (train, held) in enumerate(pairs))
    assert dataset.folds == pairs
    assert dataset.dataset_summary()["fold_repetitions"] == [0, 0, 1, 1]
    lent = dataset.declared().lent
    folds = read_frame(lent.header, lent.arrays).record["folds"]
    assert [fold["fold_id"] for fold in folds] == ["f0", "f1", "f2", "f3"]
    assert [fold.get("metadata") for fold in folds] == [None, None, {"repetition": 1}, {"repetition": 1}]


def test_extra_target_is_refused_before_raw_selection():
    data = SpectroDataset()
    data.add_samples(np.ones((12, 1)))
    data.add_targets(np.arange(13))
    with pytest.raises(ValueError, match="13 rows for 12"):
        data.declared()
    with pytest.raises(ValueError, match="13 rows for 12"):
        data.y()


def test_explicit_names_survive_loading_and_editing_metadata():
    rows = array_rows(np.ones((2, 1)), [1, 2], sample_ids=["one", "two"], metadata={"sample_id": ["a", "b"]})
    data = view(*rows)
    data.update_metadata("sample_id", ["leaf", "leaf"])
    assert data.declared().sample_ids == ("one", "two")


def test_added_rows_and_copies_follow_the_first_bands():
    data = SpectroDataset()
    data.add_samples([[1, 11]], wavelengths=[1000, 1010], unit="nm")
    data.add_samples([[12, 2]], wavelengths=[1010, 1000], unit="nm")
    data.augment_samples(pd.DataFrame([[13, 3]], columns=[1010, 1000]), "noise", {"sample": 0})
    np.testing.assert_array_equal(data.x(), [[1, 11], [2, 12], [3, 13]])


def test_named_sources_follow_the_first_order():
    data = SpectroDataset()
    data.add_samples({"A": [[1]], "B": [[11]]})
    data.add_samples({"B": [[12]], "A": [[2]]})
    np.testing.assert_array_equal(data.x(), [[1, 11], [2, 12]])
    assert [data.source_name(i) for i in range(2)] == ["A", "B"]
    data.source_ids = ["left", "right"]
    data.add_samples({"right": [[13]], "left": [[3]]})
    np.testing.assert_array_equal(data.x()[-1], [3, 13])


def test_frame_columns_keep_their_names_and_the_index_is_not_an_id() -> None:
    frame = pd.DataFrame([[1, 11], [2, 12]], columns=[1200, 1300], index=["b", "a"])
    data = nirs4all.dataset(X=frame)
    for given in (frame, (frame, [1, 2]), {"X": frame}, data):
        record = record_of(given)["dataset"]
        assert record["sample_ids"] == ["s0", "s1"]
        # Numbers without a unit are names, as in a file.
        assert record["sources"][0]["feature_names"] == ["1200", "1300"]
        assert record["sources"][0]["axis_coordinates"] == {}
    data.add_samples(frame.iloc[:, ::-1])
    np.testing.assert_array_equal(data.x(), np.vstack([frame, frame]))
    assert nirs4all.dataset(X=frame.rename(columns={1200: "fat", 1300: "ash"})).headers(0) == ["fat", "ash"]


def test_frame_refuses_text_even_when_it_looks_numeric() -> None:
    frame = pd.DataFrame({"fat": [0.2, 0.3], "lot": ["1", "2"]})
    for given in (frame, (frame, [1, 2]), {"X": frame}):
        with pytest.raises(ValueError, match="lot"):
            record_of(given)
    with pytest.raises(ValueError, match="lot"):
        nirs4all.dataset(X=frame)
    with pytest.raises(ValueError, match="lot"):
        SpectroDataset().add_samples(frame)


def test_frame_mapping_keeps_its_array_name_and_metadata() -> None:
    frame = pd.DataFrame([[1, 11], [2, 12]], columns=["fat", "ash"])
    record = record_of({"X": frame, "sample_ids": [1, 2], "groups": ["a", "b"]})["dataset"]
    assert record["name"] == "array_dataset"
    assert record["metadata"] == {"sample_ids": [1, 2], "groups": ["a", "b"]}


def test_signal_threshold_and_forced_redetection():
    spectra = np.random.default_rng(0).uniform(0.2, 0.9, (30, 50))
    signal, confidence, reason = detect_signal_type(spectra, confidence_threshold=0.4)
    assert signal == SignalType.REFLECTANCE and 0.4 < confidence < 0.5 and reason
    assert detect_signal_type(spectra)[:2] == (SignalType.UNKNOWN, confidence)
    data = SpectroDataset()
    data.add_samples(spectra)
    data.add_samples(spectra * 100, {"partition": "test"})
    data.set_signal_type("%R")
    assert data.signal_type(redetect=True) == SignalType.UNKNOWN
    assert data.signal_type() == SignalType.REFLECTANCE_PERCENT

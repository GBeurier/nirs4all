"""The view of a dataset: rows, selectors, targets, metadata, copies, and what the rows share."""

import datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.api.core_run import record_of
from nirs4all.data import SignalType, SpectroDataset, detect_signal_type, normalize_signal_type


@pytest.fixture
def dataset() -> SpectroDataset:
    """Four rows to train and two to test, with a target, two metadata columns and bands in nm."""
    data = SpectroDataset("wheat")
    data.add_samples(np.arange(12.0).reshape(4, 3), {"partition": "train"}, headers=["1000", "1010", "1020"], header_unit="nm")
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
    data.add_samples([np.ones((2, 3)), np.zeros((2, 2))], headers=[["1000", "1010", "1020"], ["fat", "ash"]], header_unit=["nm", None])
    data.add_samples([np.full((1, 3), 5), np.full((1, 2), 6)], {"partition": "test"})
    assert (data.features_sources(), data.num_features) == (2, [3, 2])
    assert data.x().shape == (3, 5)
    assert [block.shape for block in data.x({"partition": "test"}, concat_source=False)] == [(1, 3), (1, 2)]
    assert (data.header_unit(0), data.header_unit(1), data.headers(1)) == ("nm", None, ["fat", "ash"])


@pytest.mark.parametrize("wanted, rows", [
    ({"site": "A"}, [0, 1, 4]), ({"site": ["B", "C"]}, [2, 3, 5]), ({"site": "A", "partition": "train"}, [0, 1]), ({"sample": [4, 1]}, [1, 4]),
    ({"partition": "all"}, [0, 1, 2, 3, 4, 5]), ({"partition": ["test"]}, [4, 5]), ({"scan": None}, [5]), ({"site": "Z"}, []), (None, [0, 1, 2, 3, 4, 5]),
])
def test_a_selector_names_the_rows(dataset, wanted, rows):
    assert dataset.index_column("sample", wanted) == rows
    np.testing.assert_array_equal(dataset.x(wanted), dataset.x()[rows])
    np.testing.assert_array_equal(dataset.y(wanted), dataset.y()[rows])
    assert dataset.metadata_column("site", wanted).tolist() == dataset.metadata()["site"].iloc[rows].tolist()


@pytest.mark.parametrize("wanted, rows", [
    ("> 0.5", [3, 4]), (">=0.5", [2, 3, 4]), ("< 0", [0]), ("!= 0.5", [0, 1, 3, 4]), ("0.3..0.7", [1, 2, 3]), ("-1..0.3", [0, 1]), ("0.7..", [3, 4]), ("..-0.5", [0]),
    (lambda score: score in (-0.5, 0.9), [0, 4]), ([0.5, 0.9], [2, 4]),
])
def test_a_condition_selects_rows_by_their_numbers(dataset, wanted, rows):
    dataset.set_tag("score", [0, 1, 2, 3, 4], [-0.5, 0.3, 0.5, 0.7, 0.9])  # The last row has none.
    dataset.add_metadata_column("size", [-0.5, 0.3, 0.5, 0.7, 0.9, None])
    for column in ("score", "size"):
        assert dataset.index_column("sample", {column: wanted}) == rows
        assert dataset.index_column("sample", {column: wanted, "partition": "test"}) == [row for row in rows if row > 3]
    dataset.add_metadata_column("lot", ["0..1", "> 0.5", "a", "b", "c", "d"])
    assert dataset.index_column("sample", {"lot": "0..1"}) == [0] and dataset.index_column("sample", {"lot": "> 0.5"}) == [1]


@pytest.mark.parametrize("read, message", [
    (lambda d: d.x({"farm": 1}), "Unknown selector 'farm'"), (lambda d: d.x({"sample": [9]}), "no sample 9"), (lambda d: d.x(layout="3d"), "layout '3d' is not supported"),
    (lambda d: d.y({"y": "scaled"}), "Unknown targets 'scaled'"), (lambda d: d.index_column("site2"), "Unknown index column 'site2'"),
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


def test_a_new_dataset_is_empty():
    data = SpectroDataset()
    assert (data.name, data.num_samples, data.n_sources, data.task_type, data.folds) == ("Unknown_dataset", 0, 0, None, [])


@pytest.mark.parametrize("data, options, message", [
    (np.ones((1, 4)), {}, "Feature dimension mismatch"), ([np.ones((1, 3)), np.ones((1, 2))], {}, "Expected 1 sources, got 2"), (np.ones(3), {}, "not arrays of shape"),
    (np.ones((1, 3)), {"indexes": {"sample": [0]}}, "stands on several rows"), (np.ones((2, 3)), {"indexes": {"partition": ["train"]}}, "one partition and one sample id each"),
    (np.ones((1, 3)), {"indexes": {"group": [1]}}, "and not 'group'"), (np.ones((1, 3)), {"headers": ["1", "2"]}, "3 columns and 2 feature headers"),
    (np.ones((1, 3)), {"headers": ["1020", "1010", "1000"]}, "have other headers"), (np.ones((1, 3)), {"header_unit": "inch"}, "header_unit: 'inch' is not valid"),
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
        data.add_samples(first, headers=headers)
    new = [np.full((1, 3), 5.0), np.full((1, 2), 6.0)]
    for wrong, names in (([new[0], np.full((2, 2), 6.0)], headers), (new, [headers[0], ["fat"]])):
        with pytest.raises(ValueError):
            data.add_samples(wrong, headers=names)
    assert data.num_samples == (2 if filled else 0)
    data.add_samples(new, headers=headers)
    expected = [np.vstack([old, rows]) if filled else rows for old, rows in zip(first, new, strict=True)]
    for source, matrix in enumerate(data.x(concat_source=False)):
        np.testing.assert_array_equal(matrix, expected[source])
        assert data.headers(source) == headers[source]


# Bands and signal


def test_bands_need_a_declared_unit(dataset):
    np.testing.assert_allclose(dataset.wavelengths_nm(), [1000, 1010, 1020])
    np.testing.assert_allclose(dataset.wavelengths_cm1(), 1e7 / np.array([1000, 1010, 1020]))
    data = SpectroDataset("oat")
    data.add_samples(np.ones((1, 2)), headers=[4000, 3990])
    assert data.header_unit() is None and data.float_headers().tolist() == [4000, 3990]
    with pytest.raises(ValueError, match="'oat'.*header_unit"):
        data.wavelengths_nm()
    named = SpectroDataset()
    named.add_samples(np.ones((1, 2)), headers=["fat", "ash"])
    with pytest.raises(ValueError, match="not numbers"):
        named.float_headers()
    bare = SpectroDataset()
    bare.add_samples(np.ones((1, 2)))
    assert bare.headers(0) is None
    with pytest.raises(ValueError, match="have no headers"):
        bare.wavelengths_nm()


def test_each_source_keeps_its_bands_and_their_unit():
    data = SpectroDataset()
    data.add_samples([np.ones((2, 3)), np.ones((2, 2))], headers=[["1000.5", "2000.3", "3000.7"], ["780", "1000"]], header_unit=["cm-1", "nm"])
    for number in range(2):
        data.augment_samples([np.full((2, 3), number), np.full((2, 2), number)], ["raw"], f"noise_{number}", {"partition": "train"})
    assert data.num_samples == 6 and data.headers(1) == ["780", "1000"] and [data.header_unit(source) for source in (0, 1)] == ["cm-1", "nm"]
    assert data.float_headers(0).tolist() == [1000.5, 2000.3, 3000.7]
    np.testing.assert_allclose(data.wavelengths_cm1(1), [12820.512820512822, 10000])
    np.testing.assert_allclose(data.wavelengths_nm(0), [9995.002498750625, 4999.250112483127, 3332.555736994701])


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


def test_classes_are_numbers_and_the_names_stay():
    data = SpectroDataset()
    data.add_samples(np.zeros((3, 1)))
    data.add_targets(["oat", "barley", "oat"])
    data.add_samples(np.zeros((2, 1)), {"partition": "test"})
    data.add_targets(["barley", "wheat"])
    assert data.y().ravel().tolist() == [1, 0, 1, 0, 2]  # The classes of the training come first.
    assert data.y({"y": "raw", "partition": "test"}).ravel().tolist() == ["barley", "wheat"]
    assert data.is_classification and not data.is_regression and data.num_classes == 3


@pytest.mark.parametrize("values, task", [([0.1, 0.25, 0.7, 0.9], "regression"), ([0, 1, 0, 1], "binary_classification"), ([1, 2, 3, 1], "multiclass_classification")])
def test_the_targets_decide_the_task_unless_the_user_declares_it(values, task):
    data = SpectroDataset()
    data.add_samples(np.zeros((4, 1)))
    data.add_targets(values)
    assert data.task_type.value == task and not data.task_type_declared
    data.set_task_type("regression")
    assert data.is_regression and data.y().ravel().tolist() == values
    with pytest.raises(ValueError, match="Unknown task_type 'ranking'"):
        data.set_task_type("ranking")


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


def test_refused_targets_leave_nothing():
    data = SpectroDataset()
    data.add_samples(np.zeros((2, 1)))
    data.set_task_type("regression")
    with pytest.raises(ValueError, match="must contain numeric values"):
        data.add_targets(["cat", "dog"])
    assert data.y().size == 0
    data.add_targets([1.5, 2.5])
    assert data.y().ravel().tolist() == [1.5, 2.5]


@pytest.mark.parametrize("labels, task", [([1, 0, 1], "binary_classification"), ([1, 0, 2], "multiclass_classification")])
def test_a_classification_counts_its_classes(labels, task):
    data = SpectroDataset()
    data.add_samples(np.zeros((3, 1)))
    data.add_targets(labels)
    data.set_task_type("clf")
    assert data.task_type.value == task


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


def test_a_text_among_measured_targets_is_missing_or_refused():
    data = SpectroDataset()
    data.add_samples(np.zeros((3, 1)))
    data.set_task_type("regression")
    with pytest.warns(UserWarning, match="<LOD"):
        data.add_targets(["1.5", "<LOD", "2.5"])
    assert np.isnan(data.y()[1, 0]) and data.y({"y": "raw"})[1, 0] == "<LOD"
    with pytest.raises(ValueError, match="<LOD"):
        data.refuse_missing_targets()


def test_several_targets_are_columns():
    data = SpectroDataset()
    data.add_samples(np.zeros((2, 1)))
    data.add_targets(np.array([[1.5, 10], [2.5, 20]]))
    assert data.y().tolist() == [[1.5, 10], [2.5, 20]]
    assert record_of(data)["dataset"]["y"]["values"] == [[1.5, 10], [2.5, 20]]


@pytest.mark.parametrize("rows", [5, 7])
def test_targets_that_belong_to_no_sample_are_refused(rows):
    data = SpectroDataset()
    data.add_samples(np.zeros((6, 1)))
    data.add_targets(np.linspace(0.1, 0.9, rows))
    with pytest.raises(ValueError, match=f"targets have {rows} rows for 6 samples"):
        data.check_row_counts()


def test_targets_added_after_two_partitions_warn_about_their_rows():
    data = SpectroDataset()
    data.add_samples(np.zeros((2, 1)))
    data.add_targets([1.5])
    data.add_samples(np.zeros((2, 1)), {"partition": "test"})
    with pytest.warns(UserWarning, match="belong to the partition 'train'"):
        data.add_targets([2.5])


# Metadata and tags


def test_metadata_is_a_pandas_table_with_the_cells_of_the_user(dataset):
    table = dataset.metadata({"partition": "test"})
    assert isinstance(table, pd.DataFrame) and table["site"].tolist() == ["A", "C"]
    assert dataset.metadata(columns=["scan"]).columns.tolist() == ["scan"] and dataset.metadata_columns == ["site", "scan"]
    dataset.add_metadata_column("height", [1.5, 2, 3, 4, 5, 6])
    assert dataset.metadata_columns == ["site", "scan", "height"] and dataset.metadata_column("height").tolist() == [1.5, 2, 3, 4, 5, 6]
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
    assert data.metadata()["deep"].tolist()[:2] == [2**53 + 1, 2]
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


def test_metadata_as_numbers(dataset):
    values, how = dataset.metadata_numeric("site")
    assert values.tolist() == [0, 0, 1, 1, 0, 2] and how == {"method": "label", "classes": ["A", "B", "C"]}
    values, how = dataset.metadata_numeric("site", {"partition": "test"}, method="onehot")
    assert values.tolist() == [[1, 0, 0], [0, 0, 1]] and how["classes"] == ["A", "B", "C"]
    values, how = dataset.metadata_numeric("scan", {"partition": "train"})
    assert values.tolist() == [1, 2, 1, 2] and how["method"] == "numeric"
    with pytest.raises(ValueError, match="Unknown method"):
        dataset.metadata_numeric("site", method="hash")


def test_tags_mark_rows_and_select_them(dataset):
    dataset.set_tag("outlier", [0, 5], True)
    dataset.set_tag("grade", [1, 2], ["a", "b"])
    assert dataset.tags == ["outlier", "grade"]
    assert dataset.get_tag("outlier").tolist() == [True, None, None, None, None, True]
    assert dataset.index_column("sample", {"outlier": True, "partition": "test"}) == [5]
    dataset.set_tag("seen", range(6), [True, False, True, False, False, True])
    assert dataset.get_tag("seen", {"partition": "train"}).tolist() == [True, False, True, False] and dataset.get_tag("seen", {"partition": "test"}).tolist() == [False, True]
    dataset.set_tag("seen", [], True)
    assert dataset.get_tag("seen").tolist() == [True, False, True, False, False, True]
    dataset.add_samples(np.ones((1, 3)))
    assert dataset.get_tag("grade").tolist() == [None, "a", "b", None, None, None, None]
    for mark, message in ((lambda: dataset.set_tag("site", [0], 1), "already has a column"), (lambda: dataset.set_tag("sample", [0], 1), "already has a column"), (lambda: dataset.set_tag("grade", [0, 1], ["a"]), "2 rows and 1 values"), (lambda: dataset.get_tag("no"), "Unknown tag")):
        with pytest.raises(ValueError, match=message):
            mark()


# Copies


def test_copies_follow_their_rows(dataset):
    new = dataset.augment_samples(np.full((3, 3), -1.0), ["raw"], "noise", {"site": "A", "partition": "train"}, count=[1, 2])
    assert new == [6, 7, 8] and dataset.copied_rows.tolist() == [0, 1, 1] and dataset.num_samples == 9
    assert dataset.index_column("origin") == [0, 1, 2, 3, 4, 5, 0, 1, 1]
    assert dataset.index_column("augmentation", {"sample": [7]}) == ["noise"]
    assert dataset.x({"partition": "train"}).shape == (7, 3) and dataset.x({"partition": "train"}, include_augmented=False).shape == (4, 3)
    assert dataset.y({"site": "A"}).ravel().tolist() == [1.5, 2.5, 5.5, 1.5, 2.5, 2.5]
    assert dataset.metadata_column("site", {"partition": "train"}).tolist() == ["A", "A", "B", "B", "A", "A", "A"]
    assert dataset.x_rows([7]).tolist() == [[-1, -1, -1]]
    copies, record = record_of(dataset)["copy_of"], record_of(dataset)["dataset"]
    assert len(record["sample_ids"]) == 9 and record["y"]["values"][6:] == [1.5, 2.5, 2.5]
    assert copies == [None] * 6 + [record["sample_ids"][row] for row in (0, 1, 1)]
    with pytest.raises(ValueError, match="before `augment_samples`"):
        dataset.add_samples(np.ones((1, 3)))


@pytest.mark.parametrize("data, options, message", [
    (np.ones((5, 3)), {}, r"have the shapes \[\(6, 3\)\]"), (np.ones((6, 2)), {}, "have the shapes"), (np.ones((6, 3)), {"processings": ["raw", "snv"]}, "one processing"),
    (np.ones((6, 3)), {"count": [1, 1]}, "one number for each of the 6"),
])
def test_copies_of_another_shape_are_refused(dataset, data, options, message):
    with pytest.raises(ValueError, match=message):
        dataset.augment_samples(data, options.get("processings", ["raw"]), "noise", count=options.get("count", 1))
    assert dataset.num_samples == 6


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
    row, = result.filter(partition="val", fold_id="avg")
    np.testing.assert_allclose(np.ravel(row["y_true"]), 100 * y[row["sample_indices"]])
    train, held = next(KFold(2).split(x))
    first, = result.filter(partition="val", fold_id="fold0")
    np.testing.assert_allclose(np.ravel(first["y_pred"]), Ridge().fit(x[train], 100 * y[train]).predict(x[held])[np.argsort(np.argsort(first["sample_indices"]))])


def test_repetitions_and_identities(dataset):
    assert dataset.repetition is None and dataset.repetition_groups == {}
    dataset.set_repetition("site")
    assert dataset.repetition_groups == {"A": [0, 1, 4], "B": [2, 3], "C": [5]}
    assert dataset.repetition_stats == {"n_groups": 3, "min": 1, "max": 3, "mean": 2.0, "std": pytest.approx(0.8165, abs=1e-4), "is_variable": True}
    dataset.set_repetition(None)
    dataset.set_identity_columns(sample_id="site", group_id="scan")
    assert dataset.identity_columns == {"sample_id": "site", "group_id": "scan"}
    assert (dataset.repetition, dataset.groups_column) == ("site", "scan")
    dataset.set_repetition(False)  # It refuses the column of `aggregate`, not a declared sample.
    assert dataset.repetition == "site"
    with pytest.raises(ValueError, match="Unknown metadata column 'farm' for identity role group_id"):
        dataset.set_identity_columns(group_id="farm")


def test_how_predictions_are_joined(dataset):
    assert dataset.settings["aggregate"] is None  # IO warns about a declaration without a column.
    assert (dataset.aggregate, dataset.aggregate_method, dataset.aggregate_exclude_outliers) == (None, None, False)
    dataset.set_aggregate("site")
    assert dataset.repetition == "site"
    dataset.set_aggregate_method("median")
    dataset.set_aggregate_exclude_outliers(True)
    assert (dataset.aggregate, dataset.aggregate_method, dataset.aggregate_exclude_outliers) == ("site", "median", True)
    dataset.set_aggregate_method(None)
    assert dataset.aggregate_method is None
    dataset.set_aggregate(None)
    assert dataset.aggregate is None
    with pytest.raises(ValueError, match="Invalid aggregation method: sum"):
        dataset.set_aggregate_method("sum")
    with pytest.raises(ValueError, match="threshold 0.5 is not supported"):
        dataset.set_aggregate_exclude_outliers(True, threshold=0.5)


def test_the_summary_names_the_parts(dataset):
    text = str(dataset)
    for part in ("wheat", "regression", "train: 4, test: 2", "3 columns in nm", "site, scan"):
        assert part in text

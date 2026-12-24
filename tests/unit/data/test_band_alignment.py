"""The training data decides the bands. Other files are projected on them by name or by position, or refused.

Every cell of band ``i`` is near ``i``, so the values show which bands were read. Rows marked
"1.10.0 right" were read correctly by nirs4all 1.10.0 and must never be refused.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import nirs4all.data.bands as bands_module
from nirs4all.data import DatasetConfigs
from nirs4all.data.bands import align_new_data, dataset_bands

pytestmark = pytest.mark.filterwarnings("ignore:remove_feature policy removed", "ignore:The first row holds only numbers")

NM = ["1000", "1100", "1200", "1300", "1400"]
EXACT = ["1000.37", "1100.42", "1200.46", "1300.51", "1400.55"]
CLOSE = ["1000.000", "1000.005", "1000.010", "1000.015", "1000.020"]
FINE = ["3999.64", "3997.71", "3995.78", "3993.85", "3991.93"]
LACKS, OTHER, COUNT = "lacks bands of the training data", "holds other bands than the training data", "train has 5, test has 4"
KEPT, WITHOUT_3, WARN = [0, 1, 2, 3, 4], [0, 1, 2, 4], True


def _file(path, names, gap=None, order=KEPT, rows=6):
    """Write bands in the given order, named in band order. ``gap`` is the band with missing cells."""
    order = list(order)
    frame = pd.DataFrame(np.array(order) + np.random.default_rng(len(order)).uniform(-0.1, 0.1, (rows, len(order))), columns=[(names or NM)[band] for band in order])
    if gap is not None:
        frame.iloc[[1, 3], order.index(gap)] = np.nan
    frame.to_csv(path, sep=";", index=False, header=names is not None)
    return str(path)


def _load(config):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dataset = DatasetConfigs({**config, "global_params": {"na_policy": "remove_feature"}}).get_dataset_at(0)
    return dataset, [str(item.message) for item in caught if "matched by position" in str(item.message)]


def _params(part, names, unit):
    return {f"{part}_x_params": {**({"has_header": False} if names is None else {}), **({"header_unit": unit} if unit else {})}}


def _read(dataset, partition):
    values = dataset.x({"partition": partition}, layout="2d", concat_source=False)
    return [np.rint(block.mean(axis=0)).astype(int).tolist() for block in (values if isinstance(values, list) else [values])]


# (training: names, gap, order), (test: names, gap, order), units, the bands read or the refusal, whether there is a warning
CASES = {
    "another gap": ((NM, 3), (NM, 1), None, LACKS),
    "another gap, no header": ((None, 3), (None, 1), None, LACKS),
    "another gap, no header in the test file": ((NM, 3), (None, 1), None, LACKS),
    "another gap, close bands (D5)": ((CLOSE, 3), (CLOSE, 1), None, LACKS),
    "gap in the test file only": ((NM,), (NM, 1), None, LACKS),
    "gap in the training file only": ((NM, 3), (NM,), None, WITHOUT_3),
    "gap in the training file only, no header": ((None, 3), (None,), None, WITHOUT_3),
    "gap in the training file only, reversed": ((NM, 3), (NM, None, KEPT[::-1]), None, WITHOUT_3),
    "test file never held the removed band": ((NM, 3), (NM, None, WITHOUT_3), None, WITHOUT_3),
    "test file lacks a training band": ((NM,), (NM, None, WITHOUT_3), None, COUNT),
    "reversed": ((NM,), (NM, None, KEPT[::-1]), None, KEPT),
    "shuffled, 1000.0": ((NM,), ([f"{name}.0" for name in NM], None, [2, 0, 4, 1, 3]), None, KEPT),
    "text names, shuffled": ((list("abcde"),), (list("abcde"), None, [2, 0, 4, 1, 3]), None, KEPT),
    "each side holds a band of its own": ((NM, None, [0, 1, 2, 4]), (NM, None, [0, 2, 3, 4]), None, OTHER),
    "one other band": ((NM,), (["1000", "1100", "1250", "1300", "1400"],), None, OTHER),
    "half a step apart": ((NM,), (["1050", "1150", "1250", "1350", "1450"],), None, OTHER),
    "rounded and reversed": ((EXACT,), (NM, None, KEPT[::-1]), None, OTHER),
    # 1.10.0 right
    "same gap": ((NM, 3), (NM, 3), None, WITHOUT_3),
    "same gap, no header": ((None, 3), (None, 3), None, WITHOUT_3),
    "same gap, one unit declared (D2)": ((NM, 3), (NM, 3), ("nm", None), WITHOUT_3),
    "same gap, other unit declared (D2)": ((NM, 3), (NM, 3), (None, "nm"), WITHOUT_3),
    "same gap, text unit of IO": ((NM, 3), (NM, 3), ("nm", "text"), WITHOUT_3),
    "same gap, one decimal (D3)": ((EXACT, 3), (["1000.4", "1100.4", "1200.5", "1300.5", "1400.6"], 3), None, WITHOUT_3, WARN),
    "same gap, integers (D3)": ((EXACT, 3), (NM, 3), None, WITHOUT_3, WARN),
    "same gap, X1000 (D3)": ((NM, 3), ([f"X{name}" for name in NM], 3), None, WITHOUT_3, WARN),
    "same gap, 1000 nm (D3)": ((NM, 3), ([f"{name} nm" for name in NM], 3), None, WITHOUT_3, WARN),
    "same gap, nm and cm-1 (D3)": ((NM, 3), (["10000", "9091", "8333", "7692", "7143"], 3), ("nm", "cm-1"), WITHOUT_3, WARN),
    "unnamed gap, band never held (D4)": ((None, 3), (NM, None, WITHOUT_3), None, WITHOUT_3, WARN),
    "rounded fine axis": ((FINE,), (["4000", "3998", "3996", "3994", "3992"],), None, KEPT, WARN),
    "decimals cut off": ((FINE,), (["3999", "3997", "3995", "3993", "3991"],), None, KEPT, WARN),
    "counted from 1": ((NM, 3), (["1", "2", "3", "4", "5"], 3), None, WITHOUT_3, WARN),
    "counted from 0 and from 1": ((["V0", "V1", "V2", "V3", "V4"],), (["V1", "V2", "V3", "V4", "V5"],), None, KEPT, WARN),
    "no names in the header row": ((NM,), ([""] * 5,), None, KEPT, WARN),
    "no header in the test file": ((NM,), (None,), None, KEPT),
}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES)
def test_a_test_file_is_read_by_the_training_bands(tmp_path, case):
    train, test, units, expected, *warns = case
    config = {"train_x": _file(tmp_path / "a.csv", *train), "test_x": _file(tmp_path / "b.csv", *test)}
    for part, names, unit in zip(("train", "test"), (train[0], test[0]), units or (None, None), strict=True):
        config.update(_params(part, names, unit))
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            _load(config)
        return
    dataset, messages = _load(config)
    assert _read(dataset, "train") == _read(dataset, "test") == [expected]
    assert len(messages) == bool(warns)


def test_each_source_and_the_validation_data_are_read_by_the_training_bands(tmp_path):
    second = ["2000", "2100", "2200", "2300", "2400"]
    training = [_file(tmp_path / "a.csv", NM), _file(tmp_path / "b.csv", second, 3)]
    config = {"train_x": training, "test_x": [_file(tmp_path / "c.csv", NM, None, KEPT[::-1]), _file(tmp_path / "d.csv", second)]}
    assert _read(_load(config)[0], "test") == [KEPT, WITHOUT_3]
    with pytest.raises(ValueError, match=f"test data of source 1 {LACKS}.*: 2100"):
        _load({**config, "test_x": [training[0], _file(tmp_path / "e.csv", second, 1)]})
    targets = {f"{part}_y": np.arange(6.0) for part in ("train", "val")}
    with pytest.raises(ValueError, match=f"val data of source 0 {LACKS}.*: 1100"):
        _load({"train_x": _file(tmp_path / "f.csv", NM, 3), "val_x": _file(tmp_path / "g.csv", NM, 1), **targets})


def test_a_rising_sample_read_as_the_header_row_asks_for_the_declaration(tmp_path):
    """Both first rows rise like an axis (D3). 1.10.0 took them for band names and lost both samples without a message."""
    paths, values = {}, {}
    for seed, part in enumerate(("train", "test")):
        values[part] = np.random.default_rng(seed).uniform(0, 0.09, (6, 5)) + np.arange(5) / 10
        pd.DataFrame(values[part]).to_csv(tmp_path / f"{part}.csv", sep=";", index=False, header=False)
        paths[f"{part}_x"] = str(tmp_path / f"{part}.csv")
    with pytest.raises(ValueError, match="declare has_header: false"):
        DatasetConfigs(paths).get_dataset_at(0)
    dataset = DatasetConfigs({**paths, "global_params": {"has_header": False}}).get_dataset_at(0)
    for part in ("train", "test"):
        np.testing.assert_allclose(dataset.x({"partition": part}, layout="2d"), values[part])


def test_a_reversed_file_of_counts_near_the_axis_values_is_ordered(tmp_path):
    """The names of the bands lie within the range of the values, and still name the bands."""
    values = pd.DataFrame(np.random.default_rng(0).uniform(900, 1500, (6, 5)).round(), columns=NM)
    for part, frame in (("train", values), ("test", values[NM[::-1]])):
        frame.to_csv(tmp_path / f"{part}.csv", sep=";", index=False)
    dataset, _ = _load({f"{part}_x": str(tmp_path / f"{part}.csv") for part in ("train", "test")})
    np.testing.assert_array_equal(dataset.x({"partition": "test"}, layout="2d"), values)


def test_new_data_is_ordered_in_a_copy(tmp_path):
    training = dataset_bands(_load({"train_x": _file(tmp_path / "a.csv", NM, 3)})[0])
    new = _load({"test_x": _file(tmp_path / "b.csv", NM, None, KEPT[::-1])})[0]
    digest = new.content_hash()
    moved = align_new_data(training, new)
    assert _read(moved, "test") == [WITHOUT_3] and moved.headers(0) == [NM[band] for band in WITHOUT_3]
    assert dataset_bands(moved) == training and moved.content_hash() != digest
    assert _read(new, "test") == [KEPT[::-1]] and new.content_hash() == digest
    assert align_new_data(training, moved) is moved and bands_module._MATRIX_BANDS.get() is None


def test_other_bands_are_refused_when_the_values_lie_in_the_range_of_the_axis(tmp_path):
    """Raman counts: intensities from 200 to 1500 on the axis 1000 to 1098."""
    rng = np.random.default_rng(3)
    axis = np.arange(1000, 1100, 2)
    config = {}
    for partition, names in (("train", axis), ("test", axis + 1)):
        frame = pd.DataFrame(rng.uniform(200, 1500, (12, axis.size)), columns=[str(name) for name in names])
        frame.to_csv(tmp_path / f"{partition}.csv", sep=";", index=False)
        config[f"{partition}_x"] = str(tmp_path / f"{partition}.csv")
        pd.DataFrame({"y": frame.iloc[:, 0]}).to_csv(tmp_path / f"{partition}_y.csv", sep=";", index=False)
        config[f"{partition}_y"] = str(tmp_path / f"{partition}_y.csv")
    with pytest.raises(ValueError, match="other bands than the training data"):
        DatasetConfigs(config).get_dataset_at(0)

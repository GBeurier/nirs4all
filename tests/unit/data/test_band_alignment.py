"""Partitions that hold other bands, or the same bands in another order."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from nirs4all.data import DatasetConfigs
from nirs4all.data.bands import align_new_data, dataset_bands

BANDS = [1000, 1100, 1200, 1300, 1400]


def _spectra(rows, *gaps, bands=BANDS):
    """Values that name their band: band 1100 of row 3 is -1100.03, which no loader takes for a name."""
    values = -np.asarray(bands, dtype=float) - np.arange(rows)[:, None] / 100
    frame = pd.DataFrame(values, columns=[str(band) for band in bands])
    for band in gaps:
        frame.loc[1, str(band)] = np.nan
    return frame


def _config(tmp_path, **partitions):
    """Write each partition, a frame or a list of source frames, to CSV files."""
    config = {"global_params": {"na_policy": "remove_feature"}}
    for partition, frames in partitions.items():
        sources = frames if isinstance(frames, list) else [frames]
        paths = []
        for source, frame in enumerate(sources):
            paths.append(str(tmp_path / f"{partition}_{source}.csv"))
            frame.to_csv(paths[-1], sep=";", index=False)
        config[f"{partition}_x"] = paths if isinstance(frames, list) else paths[0]
        target = tmp_path / f"{partition}_y.csv"
        pd.DataFrame({"y": np.arange(len(sources[0]), dtype=float)}).to_csv(target, sep=";", index=False)
        config[f"{partition}_y"] = str(target)
    return config


def _load(config):
    return DatasetConfigs(config).get_dataset_at(0)


def _bands_read(dataset, partition):
    """The bands that the columns of a partition really hold, from the values."""
    blocks = dataset.x({"partition": partition}, layout="2d", concat_source=False)
    return [np.floor(np.abs(np.asarray(block)[0]) + 1e-3).astype(int).tolist() for block in (blocks if isinstance(blocks, list) else [blocks])]


def _band_warnings(caught):
    return [str(item.message) for item in caught if "matched by position" in str(item.message)]


def test_different_gaps_are_refused_and_named(tmp_path):
    """Both files keep four columns, but the second one is 1100 in one file and 1200 in the other."""
    configs = DatasetConfigs(_config(tmp_path, train=_spectra(4, 1300), test=_spectra(3, 1100)))
    for _ in range(2):  # A refused load is not kept in the cache.
        with pytest.raises(ValueError, match=r"different bands in the train and test data of source 0.*train: 1300; test: 1100.*Column 2 is 1100 .* and 1200"):
            configs.get_dataset_at(0)


def test_validation_partition_is_checked(tmp_path):
    config = _config(tmp_path, train=_spectra(4, 1300), val=_spectra(3, 1000), test=_spectra(3, 1300))
    with pytest.raises(ValueError, match="different bands in the train and val data"):
        _load(config)


def test_each_source_is_checked(tmp_path):
    config = _config(tmp_path, train=[_spectra(4), _spectra(4, 1300)], test=[_spectra(3), _spectra(3, 1100)])
    with pytest.raises(ValueError, match="data of source 1.*train: 1300; test: 1100"):
        _load(config)


def test_the_same_gap_in_every_file_keeps_the_same_bands(tmp_path):
    config = _config(tmp_path, train=[_spectra(4), _spectra(4, 1300)], test=[_spectra(3), _spectra(3, 1300)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dataset = _load(config)
    kept = [1000, 1100, 1200, 1400]
    assert _bands_read(dataset, "train") == _bands_read(dataset, "test") == [BANDS, kept]
    assert dataset.headers(1) == [str(band) for band in kept]
    assert not _band_warnings(caught)


@pytest.mark.parametrize(("train", "test", "counts"), [((1300,), (), "train has 4, test has 5"), ((), (1100,), "train has 5, test has 4")])
def test_a_gap_in_one_file_only_stays_refused(tmp_path, train, test, counts):
    with pytest.raises(ValueError, match=f"Feature dimension mismatch for source 0: {counts}"):
        _load(_config(tmp_path, train=_spectra(4, *train), test=_spectra(3, *test)))


def test_a_test_file_without_the_removed_band_is_accepted(tmp_path):
    """The remaining bands decide, not the way a file lost the others."""
    kept = [1000, 1100, 1200, 1400]
    dataset = _load(_config(tmp_path, train=_spectra(4, 1300), test=_spectra(3, bands=kept)))
    assert _bands_read(dataset, "train") == _bands_read(dataset, "test") == [kept]
    with pytest.raises(ValueError, match="train: 1300; test: none"):
        _load(_config(tmp_path, train=_spectra(4, 1300), test=_spectra(3, bands=[1000, 1200, 1300, 1400])))


def test_an_array_without_band_names_is_matched_by_position_with_a_warning(tmp_path):
    config = _config(tmp_path, train=_spectra(4, 1300))
    config.update(test_x=_spectra(3, bands=[1000, 1100, 1200, 1400]).to_numpy(), test_y=np.arange(3.0))
    with pytest.warns(UserWarning, match="cannot check the bands.*train: 1300; test: none"):
        assert _bands_read(_load(config), "test") == [[1000, 1100, 1200, 1400]]


def _header_warnings(config):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        configs = DatasetConfigs(config)
        dataset = configs.get_dataset_at(0)
        configs.get_dataset_at(0)  # The second dataset comes from the cache.
    return dataset, _band_warnings(caught)


def test_different_headers_are_refused_and_named(tmp_path):
    config = _config(tmp_path, train=_spectra(4), test=_spectra(3, bands=[1000, 1100, 1250, 1350, 1400]))
    expected = r"different bands in the train and test data of source 0\. Column 3 is 1200 in the train data and 1250 in the test data\. .*train: 1200, 1300; test: 1250, 1350\."
    with pytest.raises(ValueError, match=expected):
        _load(config)


def test_only_the_first_different_headers_are_shown(tmp_path):
    config = _config(tmp_path, train=_spectra(4, bands=range(1000, 1010)), test=_spectra(3, bands=range(1020, 1030)))
    with pytest.raises(ValueError, match="train: 1000, 1001, 1002, 1003, 1004 and 5 more; test: 1020, 1021, 1022, 1023, 1024 and 5 more"):
        _load(config)


def test_the_refusal_names_the_source_and_text_headers(tmp_path):
    other = _spectra(3).rename(columns={"1100": "moisture"})
    with pytest.raises(ValueError, match="data of source 1.*Column 2 is 1100 in the train data and moisture in the test data"):
        _load(_config(tmp_path, train=[_spectra(4), _spectra(4)], test=[_spectra(3), other]))


def test_the_same_removed_position_under_other_headers_is_refused(tmp_path):
    test = _spectra(3, 1300).rename(columns={"1200": "1210"})
    with pytest.raises(ValueError, match="Column 3 is 1200 in the train data and 1210 in the test data"):
        _load(_config(tmp_path, train=_spectra(4, 1300), test=test))


def test_a_band_named_twice_leaves_the_order_open(tmp_path):
    """nirs4all-io refuses this layout too: the names do not tell which column is which."""
    config = {part: _spectra(3).set_axis(names, axis=1) for part, names in (("train", ["1", "2.0", "2.00", "4", "5"]), ("test", ["5", "2", "2.000", "4", "1"]))}
    with pytest.raises(ValueError, match="A band name that stands twice"):
        _load(_config(tmp_path, **config))


@pytest.mark.parametrize("order", [[4, 3, 2, 1, 0], [2, 0, 4, 1, 3]])
@pytest.mark.parametrize("training", [BANDS, BANDS[::-1]])
def test_the_same_bands_in_another_order_are_put_in_the_training_order(tmp_path, training, order):
    """Descending axes, as spectrometers in cm-1 write them, and any other order. The values name their band."""
    moved = [training[position] for position in order]
    configs = DatasetConfigs(_config(tmp_path, train=_spectra(4, bands=training), val=_spectra(2, bands=training), test=_spectra(3, bands=moved)))
    for _ in range(2):  # The second dataset comes from the cache.
        dataset = configs.get_dataset_at(0)
        assert _bands_read(dataset, "train") == _bands_read(dataset, "val") == _bands_read(dataset, "test") == [training]
        np.testing.assert_array_equal(dataset.x({"partition": "test"}, layout="2d"), _spectra(3, bands=training).to_numpy(np.float32))
        assert dataset.headers(0) == [str(band) for band in training]


def test_each_source_has_its_own_order(tmp_path):
    second = [2000, 2100, 2200]
    train = [_spectra(4), _spectra(4, bands=second), _spectra(4)]
    test = [_spectra(3, bands=BANDS[::-1]), _spectra(3, bands=second), _spectra(3, bands=[1100, 1000, 1200, 1400, 1300])]
    dataset = _load(_config(tmp_path, train=train, test=test))
    assert _bands_read(dataset, "test") == _bands_read(dataset, "train") == [BANDS, second, BANDS]


def test_files_in_nm_and_cm_1_are_ordered_by_band(tmp_path):
    """Both files rise, so the first band of one file is the last one of the other."""
    test = _spectra(3, bands=BANDS[::-1]).set_axis([f"{1e7 / band:.2f}" for band in BANDS[::-1]], axis=1)
    config = _config(tmp_path, train=_spectra(4), test=test)
    config.update(train_x_params={"header_unit": "nm"}, test_x_params={"header_unit": "cm-1"})
    dataset = _load(config)
    assert _bands_read(dataset, "test") == [BANDS]
    assert (dataset.headers(0), dataset.header_unit(0)) == ([str(band) for band in BANDS], "nm")
    del config["test_x_params"]
    with pytest.raises(ValueError, match="different bands"):
        _load(config)


def test_removed_bands_and_another_order(tmp_path):
    dataset = _load(_config(tmp_path, train=_spectra(4, 1300), test=_spectra(3, 1300, bands=BANDS[::-1])))
    assert _bands_read(dataset, "test") == [[1000, 1100, 1200, 1400]]
    with pytest.raises(ValueError, match="train: 1300; test: 1100"):
        _load(_config(tmp_path, train=_spectra(4, 1300), test=_spectra(3, 1100, bands=BANDS[::-1])))


@pytest.mark.parametrize(("names", "moved"), [
    (["X1000", "X1100", "X1200", "X1300", "X1400"], True),
    (["1000 nm", "1100 nm", "1200 nm", "1300 nm", "1400 nm"], True),
    (["1000.4", "1100.0", "1200.1", "1299.9", "1400.3"], True),
])
def test_names_written_differently_keep_or_take_the_order(tmp_path, names, moved):
    test = _spectra(3).set_axis(names, axis=1)
    for frame in (test, test[names[::-1]]):
        assert _bands_read(_load(_config(tmp_path, train=_spectra(4), test=frame)), "test") == [BANDS]


@pytest.mark.parametrize("written", [round, int])
def test_names_without_their_decimals_keep_the_position(tmp_path, written):
    """One file has the exact bands, 1 nm or 2 nm apart, and the other one whole numbers."""
    bands = [1000.4, 1002.4, 1004.4, 1006.45, 1008.45]
    frame = _spectra(3, bands=bands).set_axis([str(written(band)) for band in bands], axis=1)
    assert _bands_read(_load(_config(tmp_path, train=_spectra(4, bands=bands), test=frame)), "test") == [[1000, 1002, 1004, 1006, 1008]]


@pytest.mark.parametrize("names", [["V1", "V2", "V3", "V4", "V5"], ["1", "2", "3", "4", "5"], ["Unnamed: 0", "Unnamed: 1", "Unnamed: 2", "Unnamed: 3", "Unnamed: 4"]])
def test_columns_that_are_only_counted_are_matched_by_position(tmp_path, names):
    dataset, messages = _header_warnings(_config(tmp_path, train=_spectra(4), test=_spectra(3).set_axis(names, axis=1)))
    assert _bands_read(dataset, "test") == [BANDS]
    assert len(messages) == 1 and f"1000 / {names[0]}" in messages[0]
    counted = _spectra(3).set_axis(names, axis=1)
    assert _bands_read(_load(_config(tmp_path, train=counted, test=counted[names[::-1]])), "test") == [BANDS]


@pytest.mark.parametrize("names", [["V1", "V2", "V3", "V4", "V5"], ["", "", "", "", ""]])
def test_counted_columns_with_another_gap_are_refused(tmp_path, names):
    """Without band names the removed positions decide."""
    for gap, refused in ((1300, False), (1100, True)):
        config = _config(tmp_path, train=_spectra(4, 1300), test=_spectra(3, gap).set_axis(names, axis=1))
        if refused:
            with pytest.raises(ValueError, match="different bands"):
                _load(config)
        else:
            assert _bands_read(_load(config), "test") == [[1000, 1100, 1200, 1400]]


def test_an_empty_header_cell_is_matched_by_position(tmp_path):
    config = _config(tmp_path, train=_spectra(4), test=_spectra(3).rename(columns={"1300": ""}))
    dataset, messages = _header_warnings(config)
    assert _bands_read(dataset, "test") == [BANDS]
    assert "1 of 5 columns: 1300 / Unnamed: 3." in messages[0]


def test_columns_counted_again_after_a_gap_are_refused(tmp_path):
    counted = ["V1", "V2", "V3", "V4", "V5"]
    train = _spectra(4, 1200).set_axis(counted, axis=1)
    with pytest.raises(ValueError, match="Column 3 is V4 in the train data and V3 in the test data"):
        _load(_config(tmp_path, train=train, test=_spectra(3, bands=[1000, 1100, 1300, 1400]).set_axis(counted[:4], axis=1)))


def test_a_first_sample_that_rises_like_an_axis_names_no_band(tmp_path):
    """Files without a header row: their first sample is read as names, and each value lies near its own column."""
    rows = np.linspace(0.2, 1.4, 6) + np.random.default_rng(3).uniform(-0.05, 0.05, (20, 6))
    paths = {}
    for part, block in (("train", rows[:12]), ("test", rows[12:])):
        paths[f"{part}_x"] = str(tmp_path / f"{part}.csv")
        np.savetxt(paths[f"{part}_x"], block, delimiter=";", fmt="%.6f")
    dataset, messages = _header_warnings(paths)
    np.testing.assert_allclose(dataset.x({"partition": "test"}, layout="2d"), rows[13:], atol=1e-6)
    assert not messages


def test_the_loader_and_nirs4all_io_give_the_same_spectra(tmp_path):
    pytest.importorskip("nirs4all_io")
    config = {key: value for key, value in _config(tmp_path, train=_spectra(4), test=_spectra(3, bands=BANDS[::-1])).items() if key != "global_params"}
    loaded, assembled = _load(config), DatasetConfigs.from_io(config).get_dataset_at(0)
    assert _bands_read(loaded, "test") == _bands_read(assembled, "test") == [BANDS]
    with pytest.raises(ValueError, match="different bands"):
        _load(_config(tmp_path, train=_spectra(4), test=_spectra(3, bands=[1000, 1100, 1250, 1300, 1400])))
    with pytest.raises(ValueError, match="layout differs"):
        DatasetConfigs.from_io(config).get_dataset_at(0)


def test_new_data_is_ordered_in_a_copy(tmp_path):
    """The columns of the sources stand side by side for a model of the joined matrix."""
    second = [2000, 2100, 2200]
    training = dataset_bands(_load(_config(tmp_path, train=pd.concat([_spectra(3), _spectra(3, bands=second)], axis=1))))
    new = _load(_config(tmp_path, train=[_spectra(3, bands=second), _spectra(3)]))
    before, digest = _bands_read(new, "train"), new.content_hash()
    moved = align_new_data(training, new)
    assert _bands_read(moved, "train") == [BANDS[:3], [1300, 1400, *second]]
    assert moved.headers(0) + moved.headers(1) == [str(band) for band in (*BANDS, *second)]
    assert moved.content_hash() != digest
    assert _bands_read(new, "train") == before and new.content_hash() == digest
    assert align_new_data(training, moved) is moved


def test_a_reversed_test_file_scores_like_an_ordered_one(tmp_path):
    """The case of the 1.11 verification: a test RMSE of 60.48 in nirs4all 1.10.0."""
    spectra = np.random.default_rng(1).uniform(-0.02, 0.02, (32, 5)) + np.array(BANDS) / 1000
    target = spectra @ [100.0, 400.0, -250.0, 0.0, 150.0]
    frame = pd.DataFrame(spectra, columns=[str(band) for band in BANDS])
    config = _config(tmp_path, train=frame[:24], test=frame[24:][frame.columns[::-1]])
    dataset = _load(config)
    model = LinearRegression().fit(spectra[:24], target[:24])
    np.testing.assert_allclose(model.predict(dataset.x({"partition": "test"}, layout="2d")), target[24:], atol=1e-3)


@pytest.mark.parametrize("written", ["{}.0", "{}.004", " {}", "{}.0000"])
def test_the_same_headers_written_differently_do_not_warn(tmp_path, written):
    test = _spectra(3).rename(columns=written.format)
    assert not _header_warnings(_config(tmp_path, train=_spectra(4), test=test))[1]


@pytest.mark.parametrize("decimals", [2, 1, 0])
def test_rounded_headers_do_not_warn(tmp_path, decimals):
    bands = np.linspace(3999.64, 11995.49, 5)
    test = _spectra(3, bands=bands).set_axis([f"{band:.{decimals}f}" for band in bands], axis=1)
    assert not _header_warnings(_config(tmp_path, train=_spectra(4, bands=bands), test=test))[1]


def test_close_bands_are_compared_by_their_distance(tmp_path):
    bands = [1000.0, 1000.005, 1000.01, 1000.015, 1000.02]
    with pytest.raises(ValueError, match=r"train: 1000.015; test: 1000.005.*Column 2 is 1000.005 .* and 1000.01 "):
        _load(_config(tmp_path, train=_spectra(4, 1000.015, bands=bands), test=_spectra(3, 1000.005, bands=bands)))
    spectra = _spectra(3, bands=bands)
    dataset = _load(_config(tmp_path, train=_spectra(4, bands=bands), test=spectra[spectra.columns[::-1]]))
    np.testing.assert_array_equal(dataset.x({"partition": "test"}, layout="2d"), spectra.to_numpy(np.float32))


def test_generated_and_missing_headers_do_not_warn(tmp_path):
    config = _config(tmp_path, train=_spectra(4))
    config.update(test_x=_spectra(3).to_numpy(), test_y=np.arange(3.0))
    assert not _header_warnings(config)[1]


def test_a_dataset_pickled_by_an_earlier_version_has_no_removed_bands(tmp_path):
    dataset = _load(_config(tmp_path, train=_spectra(4, 1300)))
    assert pickle.loads(pickle.dumps(dataset))._removed_bands[0]["removed"] == [[3, "1300"]]
    state = dict(dataset.__dict__)
    del state["_removed_bands"]
    earlier = type(dataset).__new__(type(dataset))
    earlier.__setstate__(state)
    assert earlier._removed_bands is None

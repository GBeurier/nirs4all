"""Partitions whose spectra lost bands to ``na_policy='remove_feature'``, or whose headers differ."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from nirs4all.data import DatasetConfigs

BANDS = [1000, 1100, 1200, 1300, 1400]


def _spectra(rows, *gaps, bands=BANDS):
    """Values that name their band: band 1100 of row 3 is 1100.03."""
    values = np.asarray(bands, dtype=float) + np.arange(rows)[:, None] / 100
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
    return [np.floor(np.asarray(block)[0]).astype(int).tolist() for block in (blocks if isinstance(blocks, list) else [blocks])]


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


def test_different_headers_warn_once_and_keep_the_values(tmp_path):
    test = _spectra(3, bands=[1000, 1100, 1250, 1350, 1400])
    dataset, messages = _header_warnings(_config(tmp_path, train=_spectra(4), test=test))
    assert len(messages) == 1
    assert "Source 0, train / test, 2 of 5 columns: 1200 / 1250, 1300 / 1350." in messages[0]
    np.testing.assert_array_equal(dataset.x({"partition": "test"}, layout="2d"), test.to_numpy(np.float32))
    assert dataset.headers(0) == [str(band) for band in BANDS]


def test_only_the_first_different_headers_are_shown(tmp_path):
    bands = list(range(1000, 1010))
    _, messages = _header_warnings(_config(tmp_path, train=_spectra(4, bands=bands), test=_spectra(3, bands=bands[::-1])))
    assert "10 of 10 columns: 1000 / 1009, 1001 / 1008, 1002 / 1007, 1003 / 1006, 1004 / 1005 and 5 more." in messages[0]


def test_the_warning_names_the_source_and_text_headers(tmp_path):
    other = _spectra(3).rename(columns={"1100": "moisture"})
    _, messages = _header_warnings(_config(tmp_path, train=[_spectra(4), _spectra(4)], test=[_spectra(3), other]))
    assert len(messages) == 1
    assert "Source 1, train / test, 1 of 5 columns: 1100 / moisture." in messages[0]


def test_the_same_removed_position_under_other_headers_warns(tmp_path):
    test = _spectra(3, 1300).rename(columns={"1200": "1210"})
    dataset, messages = _header_warnings(_config(tmp_path, train=_spectra(4, 1300), test=test))
    assert _bands_read(dataset, "test") == [[1000, 1100, 1200, 1400]]
    assert "1 of 4 columns: 1200 / 1210." in messages[0]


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
    _, messages = _header_warnings(_config(tmp_path, train=_spectra(4, bands=bands), test=_spectra(3, bands=bands[::-1])))
    assert "4 of 5 columns" in messages[0]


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

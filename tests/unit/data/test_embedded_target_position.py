"""A target chosen by position in the spectra file, when a missing-value policy changes the columns."""

import numpy as np
import pandas as pd
import pytest

from nirs4all.data import DatasetConfigs

# The third row of band 1100, of band 1400 or of the target is left empty by the tests.
TABLE = """1000,1100,1200,protein,1300,1400,fat
1.000,1.100,1.200,459.68,1.300,1.400,45.9
1.001,1.101,1.201,431.25,1.301,1.401,43.1
1.002,1.102,1.202,478.50,1.302,1.402,47.8
1.003,1.103,1.203,402.75,1.303,1.403,40.2
"""
PROTEIN = [459.68, 431.25, 478.50, 402.75]
PROTEIN_GAP = [459.68, 431.25, np.nan, 402.75]
FAT = [45.9, 43.1, 47.8, 40.2]
ROW_0 = {"1000": 1.0, "1100": 1.1, "1200": 1.2, "1300": 1.3, "1400": 1.4, "protein": 459.68, "fat": 45.9}


def _text(*gaps):
    text = TABLE
    for cell in gaps:
        text = text.replace(cell, "")
    return text


def _config(tmp_path, text, y_filter, policy="remove_feature", name="table.csv", **params):
    path = tmp_path / name
    path.write_text(text)
    return {"train_x": str(path), "train_y_filter": y_filter, "global_params": {"na_policy": policy, "delimiter": ",", **params}}


def _load(config):
    return DatasetConfigs(config, task_type="regression").get_dataset_at(0)


def _check(dataset, targets, bands, partition="train"):
    """The targets are those of the file, and each kept column holds its own band."""
    view = {"partition": partition}
    y = np.asarray(dataset.y(view), dtype=float)
    np.testing.assert_allclose(y, np.asarray(targets, dtype=float).reshape(len(y), -1), rtol=1e-6)
    assert dataset.headers(0) == bands
    np.testing.assert_allclose(dataset.x(view, layout="2d")[0], [ROW_0[band] for band in bands], rtol=1e-6)


GAP_1100, GAP_1400, GAP_PROTEIN = "1.102", "1.402", "478.50"


@pytest.mark.parametrize(
    ("gaps", "y_filter", "targets", "bands"),
    [
        # Counted from the start: a gap before the target moved it.
        ((GAP_1100,), [3], PROTEIN, ["1000", "1200", "1300", "1400", "fat"]),
        (("1.002", GAP_1100), [3], PROTEIN, ["1200", "1300", "1400", "fat"]),
        # Counted from the end: a gap after the target moved it.
        ((GAP_1400,), [-4], PROTEIN, ["1000", "1100", "1200", "1300", "fat"]),
        # The last column was refused as out of range.
        ((GAP_1100,), [6], FAT, ["1000", "1200", "protein", "1300", "1400"]),
        # Two targets, in the declared order.
        ((GAP_1100,), [6, 3], np.column_stack([FAT, PROTEIN]), ["1000", "1200", "1300", "1400"]),
        # A target with a missing value was dropped, and the next band took its place.
        ((GAP_PROTEIN,), [3], PROTEIN_GAP, ["1000", "1100", "1200", "1300", "1400", "fat"]),
        ((GAP_1100, GAP_PROTEIN), [3], PROTEIN_GAP, ["1000", "1200", "1300", "1400", "fat"]),
    ],
)
def test_removed_bands_do_not_move_the_target(tmp_path, gaps, y_filter, targets, bands):
    _check(_load(_config(tmp_path, _text(*gaps), y_filter)), targets, bands)


@pytest.mark.parametrize(
    ("gaps", "y_filter", "bands"),
    [
        ((), [3], ["1000", "1100", "1200", "1300", "1400", "fat"]),
        ((GAP_1400,), [3], ["1000", "1100", "1200", "1300", "fat"]),
        ((GAP_1100,), [-4], ["1000", "1200", "1300", "1400", "fat"]),
    ],
)
def test_forms_that_were_right_stay(tmp_path, gaps, y_filter, bands):
    _check(_load(_config(tmp_path, _text(*gaps), y_filter)), PROTEIN, bands)


def test_a_target_chosen_by_name_stays(tmp_path):
    config = _config(tmp_path, _text(GAP_1100), None)
    del config["train_y_filter"]
    _check(_load({**config, "target_column": "protein"}), PROTEIN, ["1000", "1200", "1300", "1400", "fat"])


@pytest.mark.parametrize("gap", ["", "11"])
def test_a_separate_target_file_stays(tmp_path, gap):
    config = _config(tmp_path, _text(GAP_1100), [1])
    config["train_y"] = str(tmp_path / "targets.csv")
    (tmp_path / "targets.csv").write_text(f"moisture,protein\n10,459.68\n{gap},431.25\n12,478.50\n13,402.75\n")
    dataset = _load(config)
    np.testing.assert_allclose(np.asarray(dataset.y({"partition": "train"})).ravel(), PROTEIN)
    assert dataset.headers(0) == ["1000", "1200", "protein", "1300", "1400", "fat"]


@pytest.mark.parametrize("kind", ["array", "frame", "npy", "parquet"])
def test_other_inputs_keep_the_target(tmp_path, kind):
    frame = pd.DataFrame(np.genfromtxt(_text(GAP_1100).splitlines()[1:], delimiter=","), columns=TABLE.splitlines()[0].split(","))
    path = tmp_path / f"table.{kind}"
    if kind == "npy":
        np.save(path, frame.to_numpy())
    elif kind == "parquet":
        frame.to_parquet(path)
    source = {"array": frame.to_numpy(), "frame": frame}.get(kind, str(path))
    dataset = _load({"train_x": source, "train_y_filter": [3], "global_params": {"na_policy": "remove_feature"}})
    np.testing.assert_allclose(np.asarray(dataset.y({"partition": "train"})).ravel(), PROTEIN)
    np.testing.assert_allclose(dataset.x({"partition": "train"}, layout="2d")[0], [1.0, 1.2, 1.3, 1.4, 45.9], rtol=1e-6)


@pytest.mark.parametrize("partition", ["val", "test"])
def test_every_partition_keeps_its_target_and_the_band_check(tmp_path, partition):
    config = _config(tmp_path, _text(GAP_1100), [3])
    same = _config(tmp_path, _text(GAP_1100), [3], name="same.csv")["train_x"]
    dataset = _load({**config, f"{partition}_x": same, f"{partition}_y_filter": [3]})
    _check(dataset, PROTEIN, ["1000", "1200", "1300", "1400", "fat"], partition)
    other = _config(tmp_path, _text(GAP_1400), [3], name="other.csv")["train_x"]
    with pytest.raises(ValueError, match=f"train: 1100; {partition}: 1400.*Column 2 is 1200 in the train data and 1100"):
        _load({**config, f"{partition}_x": other, f"{partition}_y_filter": [3]})


@pytest.mark.parametrize("header", [True, False])
def test_the_recorded_bands_leave_out_the_target(tmp_path, header):
    text = _text(GAP_1400) if header else _text(GAP_1400).split("\n", 1)[1]
    dataset = _load(_config(tmp_path, text, [3], has_header=header))
    (bands,) = dataset._removed_bands
    names = ["1000", "1100", "1200", "1300", "fat"] if header else ["0", "1", "2", "4", "6"]
    assert bands["names"] == names
    assert bands["named"] is header
    assert bands["width"] == 6
    assert bands["removed"] == [[4, "1400" if header else "5"]]


@pytest.mark.parametrize(("method", "filled"), [("value", 0.0), ("forward_fill", 1.202), ("backward_fill", 1.302)])
def test_replace_never_fills_a_target(tmp_path, method, filled):
    """``filled`` is the number that the missing target became before."""
    dataset = _load(_config(tmp_path, _text(GAP_PROTEIN), [3], "replace", na_fill_config={"method": method}))
    targets = np.asarray(dataset.y({"partition": "train"})).ravel()
    np.testing.assert_allclose(targets, PROTEIN_GAP)
    assert targets[2] != filled


@pytest.mark.parametrize(("method", "gap", "column", "expected"), [("forward_fill", "1.302", 3, 1.202), ("backward_fill", "1.202", 2, 1.302), ("value", "1.302", 3, 0.0)])
def test_replace_never_fills_a_band_with_the_target(tmp_path, method, gap, column, expected):
    dataset = _load(_config(tmp_path, _text(gap), [3], "replace", na_fill_config={"method": method}))
    np.testing.assert_allclose(np.asarray(dataset.y({"partition": "train"})).ravel(), PROTEIN)
    assert dataset.x({"partition": "train"}, layout="2d")[2, column] == pytest.approx(expected, rel=1e-6)


def test_the_other_policies_stay(tmp_path):
    bands = ["1000", "1100", "1200", "1300", "1400", "fat"]
    _check(_load(_config(tmp_path, _text(GAP_1100), [3], "ignore")), PROTEIN, bands)
    for gap in (GAP_1100, GAP_PROTEIN):
        _check(_load(_config(tmp_path, _text(gap), [3], "remove_sample")), [459.68, 431.25, 402.75], bands)
        with pytest.raises(ValueError, match="na_policy is 'abort'"):
            _load(_config(tmp_path, _text(gap), [3], "abort"))

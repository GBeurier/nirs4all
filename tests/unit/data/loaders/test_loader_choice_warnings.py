"""The loader says what it chose when the configuration does not say it. The values that it reads stay the same."""

from __future__ import annotations

import ast
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nirs4all.data import DatasetConfigs

SAMPLE_DATA = Path(__file__).resolve().parents[4] / "examples" / "sample_data"
AXIS = [str(1000 + 10 * index) for index in range(6)]
SPECTRA = np.random.default_rng(0).normal(size=(30, 6)) + 5
TARGETS = SPECTRA[:, 0] * 2 + 1


def load(config, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Python can close a file that an earlier test left open at any moment. That is not a message of the loader.
        warnings.simplefilter("ignore", ResourceWarning)
        dataset = DatasetConfigs(config, **options).get_dataset_at(0)
    return dataset, [str(item.message) for item in caught]


def write(path: Path, values, names, **extra) -> str:
    frame = pd.DataFrame(values, columns=names)
    for name, column in reversed(extra.items()):
        frame.insert(0, name, column)
    frame.to_csv(path, sep=";", index=False)
    return str(path)


@pytest.mark.parametrize("target_name", ["sample_id", "code"])
def test_a_sample_column_in_both_files_is_named(tmp_path, target_name):
    ids = np.arange(1001, 1031)
    order = np.random.default_rng(1).permutation(30)
    config = {
        "train_x": write(tmp_path / "x.csv", SPECTRA, AXIS, sample_id=ids),
        "train_y": write(tmp_path / "y.csv", TARGETS[order], ["protein"], **{target_name: ids[order]}),
    }
    dataset, messages = load(config)
    assert dataset.x({}).shape == (30, 7)
    np.testing.assert_allclose(dataset.y({})[:, 1], TARGETS[order], rtol=1e-6)
    message, = messages
    assert "'sample_id'" in message and "paired by position" in message
    assert f"differ on {(ids != ids[order]).sum()} of 30 rows" in message


def test_the_same_file_for_x_and_y_is_named(tmp_path):
    path = write(tmp_path / "all.csv", np.c_[SPECTRA, TARGETS], [*AXIS, "protein"])
    dataset, messages = load({"train_x": path, "train_y": path})
    assert dataset.x({}).shape == (30, 7) and dataset.y({}).shape == (30, 7)
    assert len(messages) == 1 and "'protein'" in messages[0]


def test_separate_files_without_a_shared_column_give_no_warning(tmp_path):
    config = {"train_x": write(tmp_path / "x.csv", SPECTRA, AXIS), "train_y": write(tmp_path / "y.csv", TARGETS, ["protein"])}
    assert load(config)[1] == []
    assert load({"train_x": SPECTRA, "train_y": TARGETS})[1] == []


@pytest.mark.parametrize("folder", ["regression", "binary", "multi"])
def test_a_file_without_header_is_named(folder):
    _, messages = load(str(SAMPLE_DATA / folder))
    assert len(messages) == 1 and "has_header" in messages[0]  # One message for all files.
    assert load({"folder": str(SAMPLE_DATA / folder), "global_params": {"has_header": False}})[1] == []


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize("targets", [np.round(TARGETS - TARGETS.min(), 2), np.arange(30) % 2], ids=["measured", "classes"])
def test_the_column_numbers_that_pandas_writes_are_no_lost_sample(tmp_path, targets, suffix):
    def save(values, name, **options):
        path = tmp_path / f"{name}{suffix}"
        frame = pd.DataFrame(values)
        frame.to_csv(path, sep=";", index=False, **options) if suffix == ".csv" else frame.to_excel(path, index=False, **options)
        return str(path)

    dataset, messages = load({"train_x": save(SPECTRA, "x"), "train_y": save(targets, "y")})
    assert messages == []
    np.testing.assert_allclose(dataset.y({"partition": "train"}).ravel(), targets)
    # Without names in both files, the first class 0 is a lost sample.
    if targets[0] == 0:
        _, messages = load({"train_x": save(SPECTRA, "x", header=False), "train_y": save(targets, "y", header=False)})
        assert len(messages) == 1 and "sample is lost" in messages[0]
        assert messages[0].startswith(f"{tmp_path / f'x{suffix}'}, {tmp_path / f'y{suffix}'}: ")


def test_the_message_for_all_files_comes_from_the_package():
    with pytest.warns(UserWarning, match="sample is lost") as caught:
        DatasetConfigs(str(SAMPLE_DATA / "regression")).get_dataset_at(0)
    assert [Path(item.filename).name for item in caught if "sample is lost" in str(item.message)] == ["config.py"]  # Not contextlib.py.


@pytest.mark.parametrize(("name", "rows", "targets"), [("regression", [131, 60], [15.56, 26.97]), ("multi", [131, 60], [15.56, 26.97]), ("binary", [138, 91], [0, 0])])
def test_the_dataset_files_of_the_examples_keep_the_first_sample(monkeypatch, name, rows, targets):
    monkeypatch.chdir(SAMPLE_DATA.parent)
    dataset, messages = load(f"sample_data/{name}.yaml")
    assert messages == []
    assert dataset.header_unit(0) == "index"
    assert [len(dataset.y({"partition": part})) for part in ("train", "test")] == rows
    np.testing.assert_allclose(dataset.y({"partition": "train"})[:2].ravel(), targets)


@pytest.mark.parametrize("folder", ["classification", "regression_2", "regression_3"])
def test_an_axis_in_the_header_gives_no_warning(folder):
    assert not [message for message in load(str(SAMPLE_DATA / folder))[1] if "has_header" in message]


def test_two_joined_axes_in_the_header_give_no_warning(tmp_path):
    config = {"train_x": write(tmp_path / "x.csv", SPECTRA, ["400", "700", "1000", "900", "1700", "2500"]), "train_y": write(tmp_path / "y.csv", TARGETS, ["protein"])}
    assert load(config)[1] == []


def specimens(tmp_path, second, **ids):
    first = [1, 1, 2, 2, 3, 3, 4, 4]
    names = {"id": first} if ids else {}
    others = {"id": second} if ids else {}
    pd.DataFrame({"id": first}).to_csv(tmp_path / "m.csv", sep=";", index=False)
    return {
        "train_x": [write(tmp_path / "a.csv", SPECTRA[:8], AXIS, **names), write(tmp_path / "b.csv", SPECTRA[8:16], AXIS, **others)],
        "train_y": write(tmp_path / "y.csv", TARGETS[:8], ["protein"]),
        "train_m": str(tmp_path / "m.csv"),
    }


def test_sources_whose_sample_column_differs_are_named(tmp_path):
    _, messages = load(specimens(tmp_path, [1, 1, 1, 2, 3, 3, 4, 4], ids=True))
    message, = messages
    assert "'id'" in message and "differ on 1 of 8 rows" in message
    assert load(specimens(tmp_path, [1, 1, 2, 2, 3, 3, 4, 4], ids=True))[1] == []


def test_a_declared_repetition_with_several_sources_says_how_they_are_paired(tmp_path):
    config = specimens(tmp_path, None)
    assert load(config)[1] == []
    for option in ("repetition", "aggregate"):
        message, = load(config, **{option: "id"})[1]
        assert "all 2 sources" in message and "paired by position" in message


def test_the_table_that_was_chosen_is_named(tmp_path):
    pytest.importorskip("openpyxl")
    from scipy.io import savemat

    blank = np.zeros_like(SPECTRA)
    np.savez(tmp_path / "a.npz", blank=blank, X=SPECTRA)
    savemat(tmp_path / "a.mat", {"blank": blank, "reflectance": SPECTRA})
    with pd.ExcelWriter(tmp_path / "a.xlsx") as book:
        pd.DataFrame(blank, columns=AXIS).to_excel(book, sheet_name="notes", index=False)
        pd.DataFrame(SPECTRA, columns=AXIS).to_excel(book, sheet_name="Spectra", index=False)
    for name, option, right in (("a.npz", "key", "X"), ("a.mat", "variable", "reflectance"), ("a.xlsx", "sheet_name", "Spectra")):
        config = {"train_x": str(tmp_path / name), "train_y": TARGETS}
        dataset, messages = load(config)
        assert not dataset.x({}).any()
        assert len(messages) == 1 and "Multiple" in messages[0] and option in messages[0]
        dataset, messages = load({**config, "train_x_params": {option: right}})
        np.testing.assert_allclose(dataset.x({}), SPECTRA, rtol=1e-6)
        assert messages == []


def test_an_array_with_three_dimensions_is_named(tmp_path):
    np.save(tmp_path / "a.npy", SPECTRA.reshape(30, 2, 3))
    dataset, messages = load({"train_x": str(tmp_path / "a.npy"), "train_y": TARGETS})
    assert dataset.x({}).shape == (30, 6)
    assert len(messages) == 1 and "3 dimensions" in messages[0]


@pytest.mark.parametrize(("sep", "decimal"), [(",", "."), (";", ","), ("\t", ".")])
def test_the_refusal_of_another_csv_format_gives_the_parameters_that_read_it(tmp_path, sep, decimal):
    path = tmp_path / "x.csv"
    pd.DataFrame(SPECTRA, columns=AXIS).to_csv(path, sep=sep, decimal=decimal, index=False)
    with pytest.raises(ValueError, match="NA values detected") as refusal:
        DatasetConfigs({"train_x": str(path)}).get_dataset_at(0)
    declared = ast.literal_eval(str(refusal.value).split("Declare them in global_params: ")[1].rstrip("."))
    dataset, _ = load({"train_x": str(path), "global_params": declared})
    np.testing.assert_allclose(dataset.x({}), SPECTRA, rtol=1e-6)


def test_the_refusal_of_a_text_column_shows_its_cell_and_an_empty_cell_gets_no_hint(tmp_path):
    labelled = write(tmp_path / "x.csv", SPECTRA, AXIS, Sample=[f"S{row}" for row in range(30)])
    with pytest.raises(ValueError, match=r"First NA in column 'Sample' \(row: 0\)\. This cell reads 'S0', which is not a number.*metadata file"):
        DatasetConfigs({"train_x": labelled}).get_dataset_at(0)
    values = SPECTRA.copy()
    values[3, 2] = np.nan
    with pytest.raises(ValueError, match=r"First NA in column '1020' \(row: 3\)\.$"):
        DatasetConfigs({"train_x": write(tmp_path / "gap.csv", values, AXIS)}).get_dataset_at(0)


def test_a_title_above_the_band_names_is_refused(tmp_path):
    config = {"train_x": write(tmp_path / "x.csv", SPECTRA, AXIS), "train_y": write(tmp_path / "y.csv", TARGETS, ["protein"])}
    for path in config.values():
        Path(path).write_text("export\n" + Path(path).read_text())
    with pytest.raises(ValueError, match="first line has 1 column.* lines below have 6: it looks like a title.*Declare skiprows: 1"):
        load(config)
    dataset, _ = load({**config, "global_params": {"skiprows": 1}})
    np.testing.assert_allclose(dataset.x({}), SPECTRA, rtol=1e-6)
    np.testing.assert_allclose(np.ravel(dataset.y({})), TARGETS, rtol=1e-6)


@pytest.mark.parametrize(("names", "before", "after", "params"), [
    (AXIS, "", ";", {}),
    (AXIS, "s1;", "", {}),
    (AXIS, "s1;a;", "", {}),
    (["id", "site", *AXIS], "s1;a;", "", {"index_col": [0, 1]}),
    (["a", "b", "c", "d", "e", "f", "g", *AXIS], "a;b;c;d;e;f;g;", "", {"index_col": list(range(7))}),
], ids=["delimiter at the end", "unnamed row names", "two unnamed row names", "index_col", "long index_col"])
def test_other_first_lines_are_not_a_title(tmp_path, names, before, after, params):
    path = tmp_path / "x.csv"
    path.write_text("\n".join([";".join(names), *(before + ";".join(map(repr, map(float, row))) + after for row in SPECTRA)]))
    dataset, _ = load({"train_x": str(path), "train_x_params": {"delimiter": ";", "na_policy": "ignore", **params}})
    assert dataset.x({}).shape == SPECTRA.shape
    if after == "":
        np.testing.assert_allclose(dataset.x({}), SPECTRA, rtol=1e-6)

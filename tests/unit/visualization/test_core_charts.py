"""The charts of Core on the rows and datasets of Python, and their matplotlib renderer."""

import numpy as np
import polars as pl
import pytest
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.data.core_record import core_dataset
from nirs4all.visualization import chart


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _classify(tmp_path, classes, *models):
    rng = np.random.default_rng(0)
    codes = np.arange(45) % 3
    x = rng.normal(scale=.8, size=(45, 3)) + np.eye(3)[codes]
    pipeline = [StratifiedKFold(3), *({"model": model} for model in models)]
    result = nirs4all.run(pipeline, (x, np.asarray(classes)[codes], {"train": 30}), workspace_path=tmp_path, save_charts=False, verbose=0)
    expected = [confusion_matrix(codes[30:], model.fit(x[:30], codes[:30]).predict(x[30:])) for model in models]
    return result, expected


@pytest.mark.parametrize("classes", [[0, 1, 2], [1, 3, 5], ["clay", "loam", "sand"]])
def test_confusion_matrix_shows_the_classes_of_the_user_and_every_model(tmp_path, classes):
    result, expected = _classify(tmp_path, classes, LogisticRegression(), LogisticRegression(class_weight={0: 20., 1: 1., 2: 1.}))
    panels = chart("confusion_matrix", result).description["panels"]
    drawn = [np.reshape(panel["series"][0]["color"]["values"], (3, 3)).tolist() for panel in panels]
    assert not np.array_equal(*expected)
    assert sorted(drawn) == sorted(matrix.tolist() for matrix in expected)
    assert all(panel[side]["categories"] == [str(name) for name in classes] for panel in panels for side in ("x", "y"))
    titles = {panel["title"] for panel in panels}
    assert len(titles) == 2 and all(title.startswith("LogisticRegression [") for title in titles)


def _dataset():
    dataset = SpectroDataset("corn")
    x = np.arange(32.).reshape(8, 4)
    headers = ["1000", "1100", "1200", "1300"]
    dataset.add_samples(x[:6], {"partition": "train"}, headers=headers, header_unit="nm")
    dataset.add_samples(x[6:], {"partition": "test"}, headers=headers, header_unit="nm")
    dataset.add_targets(np.array([5., 1., 2., 4., 0., 3., 7., 6.]) + .5)
    dataset.add_metadata(pl.DataFrame({"site": ["a", "b"] * 4}))
    return dataset, x


def test_spectra_keep_their_wavelengths_and_leave_out_excluded_rows():
    dataset, x = _dataset()
    dataset._indexer.mark_excluded([1], reason="outlier")
    panel, = chart("spectra", dataset=dataset).description["panels"]
    assert (panel["x"]["label"], panel["x"]["unit"]) == ("Wavelength", "nm")
    lines, = panel["series"]
    assert lines["x"] == [1000., 1100., 1200., 1300.]
    # From the smallest target to the largest one.
    assert lines["names"] == ["4", "2", "5", "3", "0", "7", "6"]
    np.testing.assert_array_equal(lines["y"], x[[4, 2, 5, 3, 0, 7, 6]])
    assert len(core_dataset(dataset, include_excluded=True)["dataset"]["sample_ids"]) == 8


@pytest.mark.parametrize("unit,headers,label", [
    ("cm-1", ["4000", "3990", "3980"], ("Wavenumber", "cm-1")), ("nm", ["700", "750", "800"], ("Wavelength", "nm")),
    ("none", ["f0", "f1", "f2"], ("Features", None)), ("text", ["fat", "ash", "salt"], ("Features", None)), ("index", ["0", "1", "2"], ("Features", None)),
])
def test_the_axis_of_the_spectra_is_named_after_its_unit(unit, headers, label):
    dataset = SpectroDataset("units")
    dataset.add_samples(np.eye(3), {"partition": "train"}, headers=headers, header_unit=unit)
    dataset.add_targets(np.array([1.5, 2.5, 3.5]))
    axis = chart("spectra", dataset=dataset).description["panels"][0]["x"]
    assert (axis["label"], axis["unit"]) == label
    assert axis["reversed"] == (unit == "cm-1")


def test_folds_and_targets_follow_sample_ids_when_rows_are_excluded():
    dataset, _ = _dataset()
    dataset._indexer.mark_excluded([1, 3], reason="holes")
    dataset.set_folds([([0, 2], [4, 5]), ([4, 5], [0, 2])])
    bars, = chart("folds", dataset=dataset).description["panels"]
    assert bars["x"]["categories"] == ["T0 (2)", "V0 (2)", "T1 (2)", "V1 (2)", "Test (2)"]
    assert bars["series"][0]["color"]["values"] == [2.5, 5.5]
    assert bars["series"][1]["color"]["values"] == [.5, 3.5]
    first = chart("targets", dataset=dataset).description["panels"][0]
    shown = [[value for value, height in zip(first["x"]["categories"], series["height"], strict=True) if height] for series in first["series"]]
    assert shown == [["2.5", "5.5"], ["0.5", "3.5"]]


def test_a_missing_target_has_no_line():
    dataset = SpectroDataset("gap")
    dataset.add_samples(np.eye(3), {"partition": "train"})
    dataset.add_targets(np.array([1.5, np.nan, 2.5]))
    lines, = chart("spectra", dataset=dataset).description["panels"][0]["series"]
    assert lines["names"] == ["0", "2"]


def test_matplotlib_draws_the_numbers_of_core(tmp_path):
    dataset, _ = _dataset()
    drawn = chart("spectra", dataset=dataset)
    lines, = drawn.description["panels"][0]["series"]
    axes = drawn.figure().axes[0]
    assert axes.get_xlabel() == "Wavelength (nm)"
    np.testing.assert_array_equal([line.get_ydata() for line in axes.lines], lines["y"])
    depth = drawn.figure(projection="3d").axes[0]
    assert [float(line.get_data_3d()[1][0]) for line in depth.lines] == lines["color"]["values"]

    result, _ = _classify(tmp_path, [0, 1, 2], LogisticRegression())
    matrix = chart("confusion_matrix", result)
    axes = matrix.figure().axes[0]
    assert [text.get_text() for text in axes.texts] == [text for row in matrix.description["panels"][0]["series"][0]["texts"] for text in row]
    scores = chart("score_distribution", result, scope="cv")
    bars = scores.description["panels"][0]["series"][0]
    np.testing.assert_allclose([bar.get_height() for bar in scores.figure().axes[0].patches], bars["height"])


def test_a_chart_is_saved_as_svg_or_png(tmp_path):
    drawn = chart("spectra", dataset=_dataset()[0])
    assert drawn.save(tmp_path / "new" / "spectra.svg").read_text().startswith("<svg")
    assert drawn.save(tmp_path / "spectra.png").read_bytes() == drawn.png()
    with pytest.raises(ValueError, match=r"savefig"):
        drawn.save(tmp_path / "spectra.pdf")

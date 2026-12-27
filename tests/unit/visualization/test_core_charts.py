"""The charts of Core on the rows and datasets of Python, and their matplotlib renderer."""

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, StratifiedKFold

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.visualization import chart
from nirs4all.workspace import open_workspace


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _classify(tmp_path, classes):
    """A run on three classes, and the confusion matrix of its test rows with scikit-learn."""
    codes = np.arange(45) % 3
    x = np.random.default_rng(0).normal(scale=.8, size=(45, 3)) + np.eye(3)[codes]
    y = np.asarray(classes)[codes]
    dataset = {"train_x": x[:30], "train_y": y[:30], "test_x": x[30:], "test_y": y[30:], "task_type": "multiclass_classification"}
    result = nirs4all.run([StratifiedKFold(3), LogisticRegression()], dataset, workspace_path=tmp_path, save_charts=False, verbose=0)
    return result, confusion_matrix(codes[30:], LogisticRegression().fit(x[:30], codes[:30]).predict(x[30:]))


@pytest.mark.parametrize("classes", [[0, 1, 2], [1, 3, 5], ["clay", "loam", "sand"]])
def test_confusion_matrix_shows_the_classes_of_the_user(tmp_path, classes):
    result, expected = _classify(tmp_path, classes)
    panel, = chart("confusion_matrix", result).description["panels"]
    np.testing.assert_array_equal(np.reshape(panel["series"][0]["color"]["values"], (3, 3)), expected)
    assert all(panel[side]["categories"] == [str(name) for name in classes] for side in ("x", "y"))


def _repeated(name, values):
    """Ten lots of three scans, with the last three lots as test rows."""
    lots = np.repeat([f"lot{number}" for number in range(10)], 3)
    x = np.random.default_rng(4).normal(size=(30, 3)) + np.repeat(np.eye(3)[np.arange(10) % 3], 3, axis=0)
    dataset = SpectroDataset(name)
    dataset.add_samples(x[:21], {"partition": "train"})
    dataset.add_samples(x[21:], {"partition": "test"})
    dataset.add_targets(values(x, np.repeat(np.arange(10), 3)))
    dataset.add_metadata(pd.DataFrame({"lot": lots}))
    return dataset, x


def _live_and_reopened(steps, dataset, workspace):
    result = nirs4all.run(steps, dataset, workspace_path=workspace, save_charts=False, verbose=0, random_state=1)
    with open_workspace(workspace) as stored:
        return result, stored.experiment(stored.runs()[0]["run_id"])


def test_a_chart_shows_the_scans_or_the_means_of_the_lots(tmp_path):
    dataset, x = _repeated("lots", lambda x, lot: x[:, 0] + lot)
    y = np.ravel(dataset.y())
    predicted = Ridge().fit(x[:21], y[:21]).predict(x[21:])
    scans, means = np.array([y[21:], predicted]), np.array([y[21:], predicted]).reshape(2, 3, 3).mean(axis=2)
    for result in _live_and_reopened([KFold(3), Ridge()], dataset, tmp_path / "project"):
        for options, expected in (({}, scans), ({"by_repetition": "lot"}, means)):
            drawn = chart("observed_predicted", result, scope="refit", **options).description
            points, = (series for series in drawn["panels"][0]["series"] if series["color"] == {"category": "test"})
            np.testing.assert_allclose(np.sort([points["x"], points["y"]]), np.sort(expected), rtol=1e-8)
            assert ("lot" in drawn["title"].split("joined")[-1]) == bool(options)


def test_the_scans_of_a_lot_have_a_mean_probability_or_a_vote(tmp_path):
    dataset, x = _repeated("kinds", lambda x, lot: lot % 3)
    kinds = np.repeat(np.arange(10), 3) % 3
    model = LogisticRegression().fit(x[:21], kinds[:21])
    mean = model.predict_proba(x[21:]).reshape(3, 3, 3).mean(axis=1).argmax(axis=1)
    vote = np.array([np.bincount(scans).argmax() for scans in model.predict(x[21:]).reshape(3, 3)])
    assert mean.tolist() != vote.tolist()
    for result in _live_and_reopened([StratifiedKFold(3), LogisticRegression()], dataset, tmp_path / "project"):
        for method, expected in ((None, mean), ("mean", mean), ("vote", vote)):
            panel = chart("confusion_matrix", result, by_repetition="lot", repetition_method=method).description["panels"][0]
            np.testing.assert_array_equal(np.reshape(panel["series"][0]["color"]["values"], (3, 3)), confusion_matrix(kinds[21::3], expected, labels=[0, 1, 2]))


def _dataset():
    dataset = SpectroDataset("corn")
    x = np.arange(32.).reshape(8, 4)
    headers = ["1000", "1100", "1200", "1300"]
    dataset.add_samples(x[:6], {"partition": "train"}, headers=headers, header_unit="nm")
    dataset.add_samples(x[6:], {"partition": "test"}, headers=headers, header_unit="nm")
    dataset.add_targets(np.array([5., 1., 2., 4., 0., 3., 7., 6.]) + .5)
    dataset.add_metadata(pd.DataFrame({"site": ["a", "b"] * 4}))
    return dataset, x


def test_spectra_keep_their_wavelengths():
    dataset, x = _dataset()
    panel, = chart("spectra", dataset=dataset).description["panels"]
    assert (panel["x"]["label"], panel["x"]["unit"]) == ("Wavelength", "nm")
    lines, = panel["series"]
    assert lines["x"] == [1000., 1100., 1200., 1300.]
    # From the smallest target to the largest one.
    assert lines["names"] == ["s4", "s1", "s2", "s5", "s3", "s0", "s7", "s6"]
    np.testing.assert_array_equal(lines["y"], x[[4, 1, 2, 5, 3, 0, 7, 6]])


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


def test_folds_and_targets_follow_sample_ids():
    dataset, _ = _dataset()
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
    assert lines["names"] == ["s0", "s2"]


def test_matplotlib_draws_the_numbers_of_core(tmp_path):
    dataset, _ = _dataset()
    drawn = chart("spectra", dataset=dataset)
    lines, = drawn.description["panels"][0]["series"]
    axes = drawn.figure().axes[0]
    assert (axes.get_xlabel(), axes.get_ylabel()) == ("Wavelength (nm)", "Intensity")
    np.testing.assert_array_equal([line.get_ydata() for line in axes.lines], lines["y"])
    depth = drawn.figure(projection="3d").axes[0]
    assert [float(line.get_data_3d()[1][0]) for line in depth.lines] == lines["color"]["values"]
    assert (depth.get_xlabel(), depth.get_ylabel(), depth.get_zlabel()) == ("Wavelength (nm)", drawn.description["panels"][0]["color_scale"]["label"], "Intensity")

    result, _ = _classify(tmp_path, [0, 1, 2])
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

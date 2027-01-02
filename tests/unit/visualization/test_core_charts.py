"""The charts of Core on the rows and datasets of Python, and their matplotlib renderer."""

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from n4m import roles
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, cross_val_predict

import nirs4all
from nirs4all import chart, open_workspace
from nirs4all.api import core_run
from nirs4all.data import SpectroDataset
from tests._core_reads import lines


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
    panel, = result.best.chart("confusion_matrix").description["panels"]
    np.testing.assert_array_equal(np.reshape(panel["series"][0]["color"]["values"], (3, 3)), expected)
    assert all(panel[side]["categories"] == [str(name) for name in classes] for side in ("x", "y"))


def test_confusion_matrix_without_test_rows_counts_every_validation_row(tmp_path):
    codes = np.arange(36) % 3
    x = np.random.default_rng(0).normal(scale=.8, size=(36, 3)) + np.eye(3)[codes]
    result = nirs4all.run([StratifiedKFold(3), LogisticRegression()], (x, codes), workspace_path=tmp_path, save_charts=False, verbose=0)
    panel, = result.best.chart("confusion_matrix").description["panels"]
    expected = confusion_matrix(codes, cross_val_predict(LogisticRegression(), x, codes, cv=StratifiedKFold(3)))
    np.testing.assert_array_equal(np.reshape(panel["series"][0]["color"]["values"], (3, 3)), expected)
    fold = result.best.predictions("cv", "fold0").chart("confusion_matrix").description["panels"][0]
    assert sum(fold["series"][0]["color"]["values"]) == 12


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
        return result, stored.results()


def test_a_chart_shows_the_scans_or_the_means_of_the_lots(tmp_path):
    dataset, x = _repeated("lots", lambda x, lot: x[:, 0] + lot)
    y = np.ravel(dataset.y())
    predicted = Ridge().fit(x[:21], y[:21]).predict(x[21:])
    scans, means = np.array([y[21:], predicted]), np.array([y[21:], predicted]).reshape(2, 3, 3).mean(axis=2)
    for result in _live_and_reopened([KFold(3), Ridge()], dataset, tmp_path / "project"):
        for model, expected in ((result.best, scans), (result.best.average_scans("lot"), means)):
            drawn = model.chart("measured_predicted", partition="test").description
            points, = (series for series in drawn["panels"][0]["series"] if series["color"] == {"category": "test"})
            np.testing.assert_allclose(np.sort([points["x"], points["y"]]), np.sort(expected), rtol=1e-8)


def test_the_scans_of_a_lot_have_a_mean_probability_or_a_vote(tmp_path):
    dataset, x = _repeated("kinds", lambda x, lot: lot % 3)
    kinds = np.repeat(np.arange(10), 3) % 3
    model = LogisticRegression().fit(x[:21], kinds[:21])
    mean = model.predict_proba(x[21:]).reshape(3, 3, 3).mean(axis=1).argmax(axis=1)
    vote = np.array([np.bincount(scans).argmax() for scans in model.predict(x[21:]).reshape(3, 3)])
    assert mean.tolist() != vote.tolist()
    for result in _live_and_reopened([StratifiedKFold(3), LogisticRegression()], dataset, tmp_path / "project"):
        for method, expected in ((None, mean), ("mean", mean), ("vote", vote)):
            panel = result.best.average_scans("lot", method).chart("confusion_matrix").description["panels"][0]
            np.testing.assert_array_equal(np.reshape(panel["series"][0]["color"]["values"], (3, 3)), confusion_matrix(kinds[21::3], expected, labels=[0, 1, 2]))


def _dataset():
    dataset = SpectroDataset("corn")
    x = np.arange(32.).reshape(8, 4)
    headers = ["1000", "1100", "1200", "1300"]
    dataset.add_samples(x[:6], {"partition": "train"}, wavelengths=headers, unit="nm")
    dataset.add_samples(x[6:], {"partition": "test"}, wavelengths=headers, unit="nm")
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
    ("cm-1", ["4000.25", "3990.5", "3980.125"], ("Wavenumber", "cm-1")), ("nm", ["700.1", "750.55", "800"], ("Wavelength", "nm")),
    ("text", ["10", "20", "30"], ("Features", None)),
    ("none", ["f0", "f1", "f2"], ("Features", None)), ("text", ["fat", "ash", "salt"], ("Features", None)), ("index", ["0", "1", "2"], ("Features", None)),
])
def test_the_axis_of_the_spectra_is_named_after_its_unit(unit, headers, label):
    dataset = SpectroDataset("units")
    dataset.add_samples(np.eye(3), {"partition": "train"}, wavelengths=headers, unit=unit)
    dataset.add_targets(np.array([1.5, 2.5, 3.5]))
    panel, = chart("spectra", dataset=dataset).description["panels"]
    axis, series = panel["x"], panel["series"][0]
    assert series["x"] == ([float(header) for header in headers] if label[1] else [0., 1., 2.])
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


def test_the_rows_that_a_run_left_out_are_drawn_on_their_dataset():
    x, y = np.random.default_rng(0).normal(size=(12, 3)), np.array([*range(1, 12), 100.0])
    data = nirs4all.dataset(x, y)
    result = nirs4all.run([{"exclude": roles.YOutlierFilter()}, KFold(3), Ridge()], data, save_artifacts=False, save_charts=False, verbose=0)
    panel = chart("exclusion_chart", dataset=data, results=result).description["panels"][0]
    assert panel["title"].startswith("1 of 12 rows removed")
    assert panel["series"][1]["names"] == ["s11"]
    with pytest.raises(ValueError, match="needs the result of a run"):
        chart("exclusion_chart", dataset=data)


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
    matrix = result.best.chart("confusion_matrix")
    axes = matrix.figure().axes[0]
    assert [text.get_text() for text in axes.texts] == [text for row in matrix.description["panels"][0]["series"][0]["texts"] for text in row]
    scores = result.models.chart("score_distribution", folds=True)
    bars = scores.description["panels"][0]["series"][0]
    np.testing.assert_allclose([bar.get_height() for bar in scores.figure().axes[0].patches], bars["height"])


def test_a_chart_is_saved_as_svg_or_png(tmp_path):
    drawn = chart("spectra", dataset=_dataset()[0])
    assert drawn.save(tmp_path / "new" / "spectra.svg").read_text().startswith("<svg")
    assert drawn.save(tmp_path / "spectra.png").read_bytes() == drawn.png()
    with pytest.raises(ValueError, match=r"savefig"):
        drawn.save(tmp_path / "spectra.pdf")


def _scans_with_an_outlier():
    """Twelve specimens of five scans. The first scan of each test specimen is far from its others."""
    leaf = np.repeat([f"leaf{number:02d}" for number in range(12)], 5)
    rng = np.random.default_rng(8)
    y = np.repeat(rng.normal(size=12), 5)
    x = y[:, None] * [1., .5, -.3] + rng.normal(scale=.1, size=(60, 3))
    x[45::5] += [6., 3., -2.]
    return x, y, leaf


@pytest.fixture(scope="module")
def specimens(tmp_path_factory):
    x, y, leaf = _scans_with_an_outlier()
    dataset = SpectroDataset("leaves")
    dataset.add_samples(x[:45], {"partition": "train"})
    dataset.add_samples(x[45:], {"partition": "test"})
    dataset.add_targets(y)
    dataset.add_metadata(pd.DataFrame({"leaf": leaf}))
    dataset.set_repetition("leaf")
    dataset.set_aggregate_method("median")
    pipelines = [[GroupKFold(3), {"model": Ridge(alpha), "name": name}] for name, alpha in (("near", 1.), ("far", 60.))]
    with nirs4all.run(pipelines, dataset, workspace_path=tmp_path_factory.mktemp("leaves"), save_charts=False, verbose=0) as result:
        yield result


def _specimen_rmse(join, alpha=1.):
    """The RMSE of the test specimens by the final model, then the means over the folds for validation and test, with scikit-learn."""
    x, y, leaf = _scans_with_an_outlier()

    def rmse(train, shown):
        predicted = Ridge(alpha).fit(x[train], y[train]).predict(x[shown]).reshape(-1, 5)
        return np.sqrt(np.mean((join(predicted) - y[shown].reshape(-1, 5).mean(axis=1)) ** 2))

    test, folds = np.arange(45, 60), list(GroupKFold(3).split(x[:45], groups=leaf[:45]))
    return rmse(np.arange(45), test), np.mean([rmse(*fold) for fold in folds]), np.mean([rmse(train, test) for train, _ in folds])


def _median(scans):
    return np.median(scans, axis=1)


@pytest.mark.parametrize("options,join", [
    ({}, _median),
    ({"method": "mean"}, lambda scans: scans.mean(axis=1)),
    ({"method": "mean", "exclude_outliers": True}, lambda scans: scans[:, 1:].mean(axis=1)),
    ({"method": "mean", "exclude_outliers": False}, lambda scans: scans.mean(axis=1)),
])
@pytest.mark.parametrize("column", ["leaf", None])
def test_a_chart_joins_the_scans_as_the_dataset_or_the_call_says(specimens, column, options, join):
    x, y, _ = _scans_with_an_outlier()
    near, = specimens.models.filter(name="near").average_scans(column, **options)
    drawn = near.chart("measured_predicted", partition="test", score="test.rmse").description["panels"][0]
    points, = (series for series in drawn["series"] if series["color"] == {"category": "test"})
    expected = join(Ridge(1.).fit(x[:45], y[:45]).predict(x[45:]).reshape(3, 5))
    np.testing.assert_allclose(points["y"], expected, rtol=1e-6)
    assert f"test.rmse {_specimen_rmse(join)[0]:.4f}" in drawn["title"]


@pytest.mark.parametrize("options,join", [({}, _median), ({"by": "leaf", "method": "mean"}, lambda scans: scans.mean(axis=1))])
def test_a_comparison_joins_the_same_scans_as_a_chart(specimens, options, join):
    near, = specimens.models.filter(name="near")
    pair = specimens.models.average_scans(**options).compare(near.id, "test.rmse", test="t")
    assert pair["score_reference"].tolist() == pytest.approx([_specimen_rmse(join)[0]])
    assert pair["score_model"].tolist() == pytest.approx([_specimen_rmse(join, 60.)[0]])


def test_a_chart_has_a_point_for_each_sample_or_for_each_scan_when_it_is_asked(specimens):
    x, y, _ = _scans_with_an_outlier()
    near, = specimens.models.filter(name="near")
    scans = Ridge(1.).fit(x[:45], y[:45]).predict(x[45:])
    for model, expected in ((near, _median(scans.reshape(3, 5))), (near.score_on("scan"), scans)):
        points, *_ = model.chart("measured_predicted", partition="test").description["panels"][0]["series"]
        np.testing.assert_allclose(points["y"], expected, rtol=1e-6)


def test_a_heatmap_of_specimens_is_the_same_with_its_axes_exchanged(specimens):
    def cells(x, y):
        panel, = specimens.models.average_scans("leaf").chart("score_heatmap", score="cv_mean.rmse", x=x, y=y).description["panels"]
        columns, rows = panel["x"]["categories"], panel["y"]["categories"]
        values = np.reshape(panel["series"][0]["color"]["values"], (len(rows), len(columns)))
        return {(row, column): values[i, j] for i, row in enumerate(rows) for j, column in enumerate(columns)}

    upright, turned = cells("partition", "name"), cells("name", "partition")
    assert upright == {(model, part): value for (part, model), value in turned.items()}
    for model, alpha in (("near", 1.), ("far", 60.)):
        _, validation, test = _specimen_rmse(_median, alpha)
        assert upright[model, "cv"] == pytest.approx(validation, rel=1e-6)
        assert upright[model, "test"] == pytest.approx(test, rel=1e-6)


def test_the_lines_of_a_diagram_end_at_the_edges_of_its_boxes(specimens):
    figure = specimens.best.chart("pipeline_diagram").figure()
    axes, = figure.axes
    boxes = [(box.get_x(), box.get_x() + box.get_width(), box.get_y(), box.get_y() + box.get_height()) for box in axes.patches]
    assert len(boxes) == 2 and len(axes.lines) == 1  # The data and the model, with several lines of text each.
    assert all("\n" in text.get_text() for text in axes.texts)
    for line in axes.lines:
        (x1, x2), (y1, y2) = line.get_data()
        assert any(left < x1 < right and y1 == pytest.approx(bottom) for left, right, _, bottom in boxes)
        assert any(left < x2 < right and y2 == pytest.approx(top) for left, right, top, _ in boxes)


def test_a_chart_of_several_recipes_and_datasets_shows_them_all(tmp_path):
    x, y, _ = _scans_with_an_outlier()
    sets = [{"train_x": x[:45], "train_y": y[:45] + shift, "test_x": x[45:], "test_y": y[45:] + shift, "name": name} for name, shift in (("low", 0.), ("high", 9.))]
    pipelines = [[KFold(3), {"model": Ridge(alpha), "name": name}] for name, alpha in (("near", 1.), ("far", 60.))]
    result = nirs4all.run(pipelines, sets, workspace_path=tmp_path, save_charts=False, verbose=0)
    expected = {}
    for name, shift in (("low", 0.), ("high", 9.)):
        for model, alpha in (("near", 1.), ("far", 60.)):
            predicted = Ridge(alpha).fit(x[:45], y[:45] + shift).predict(x[45:])
            expected[name, model] = np.sqrt(np.mean((predicted - y[45:] - shift) ** 2))
    panel, = result.models.chart("score_heatmap", x="name", y="dataset", score="test.rmse").description["panels"]
    values = np.reshape(panel["series"][0]["color"]["values"], (2, 2))
    found = {(row, column): values[i, j] for i, row in enumerate(panel["y"]["categories"]) for j, column in enumerate(panel["x"]["categories"])}
    assert found == pytest.approx(expected)
    titles = [panel["title"] for panel in result.models.filter(dataset="high").chart("top_models", n=5).description["panels"] if "|" in panel["title"]]
    assert list(dict.fromkeys(title.split(" ")[0] for title in titles)) == ["near", "far"]  # Two panels for each model.


def test_a_chart_renderer_receives_the_lines_only_when_drawing(tmp_path, monkeypatch):
    dataset, _ = _dataset()
    seen = []

    def draw(description):
        lines = description["panels"][0]["series"][0]["y"]
        seen.append(len(lines))
        figure = plt.Figure()
        figure.subplots().set_title(f"{len(lines)} spectra")
        return figure

    picture = chart("spectra", dataset=dataset, renderer=draw)
    assert not seen
    assert "8 spectra" in picture.svg()
    assert picture.png().startswith(b"\x89PNG")
    assert picture.save(tmp_path / "spectra.pdf").read_bytes().startswith(b"%PDF")
    steps = [{"chart_2d": {"renderer": draw}}, KFold(2), Ridge()]
    draw_step, described = core_run._draw, []

    def noted(number, step, *place):
        described.append(step["description"])
        draw_step(number, step, *place)

    monkeypatch.setattr(core_run, "_draw", noted)
    nirs4all.run(steps, dataset, workspace_path=tmp_path, verbose=0)
    assert seen == [8] * 4
    assert next(tmp_path.glob("charts/*/01_chart_2d.png")).read_bytes().startswith(b"\x89PNG")
    assert described[0]["renderer"].startswith("python:")


def test_a_failed_renderer_leaves_the_run(tmp_path):
    dataset, _ = _dataset()

    def broken(description):
        raise ValueError("no colour")

    with pytest.warns(UserWarning, match="broken.*no colour"):
        result = nirs4all.run([{"chart_2d": {"renderer": broken}}, KFold(2), Ridge()], dataset, workspace_path=tmp_path, verbose=0)
    assert result.best.refitted


def test_a_notebook_shows_the_html_of_the_renderer(tmp_path):
    def draw(chart):
        label = chart["panels"][0]["x"]["label"]
        return {"format": "html", "content": f"<p>{label}</p>"}

    picture = chart("spectra", dataset=_dataset()[0], renderer=draw)
    assert picture._repr_mimebundle_() == {"text/html": "<p>Wavelength</p>"}
    assert picture.save(tmp_path / "plot.html").read_text() == "<p>Wavelength</p>"


def fold_name(text):
    """A splitter numbers its folds, and a run calls them `fold0`, `fold1`…"""
    return f"fold{text}" if text.isdigit() else text


def _same_folds(preview, run):
    named = {row["fold"]: sorted(row["sample_ids"]) for row in lines(run, partition="cv") if row["fold"] != "folds"}
    assert {fold_name(fold["fold_id"]): sorted(fold["validation_sample_ids"]) for fold in preview["folds"]} == named


def test_fold_chart_previews_a_python_recipe():
    data, _ = _repeated("lots", lambda x, lot: x[:, 0] + lot)
    recipe = [KFold(3, shuffle=True, random_state=9), Ridge()]
    preview = chart("folds", dataset=data, pipeline=recipe).description
    run = nirs4all.run(recipe, data, save_artifacts=False, verbose=0)
    _same_folds(preview, run)
    assert preview["panels"][0]["x"]["categories"][-1] == "Test (9)"


def test_fold_chart_uses_the_run_seed_for_a_stratified_split():
    data = np.random.default_rng(42).normal(size=(30, 7)), np.arange(30) % 3
    recipe = [StratifiedKFold(3, shuffle=True), LogisticRegression()]
    preview = chart("folds", dataset=data, pipeline=recipe, random_state=8).description
    run = nirs4all.run(recipe, data, random_state=8, save_artifacts=False, verbose=0)
    _same_folds(preview, run)


def test_a_fold_preview_needs_a_dataset_and_no_run():
    data, _ = _dataset()
    recipe = [KFold(3), Ridge()]
    with pytest.raises(ValueError, match="dataset"):
        chart("folds", pipeline=recipe)
    with pytest.raises(ValueError, match="pipeline"):
        chart("folds", dataset=data, random_state=2)
    with pytest.raises(ValueError, match="folds"):
        chart("spectra", dataset=data, pipeline=recipe)


def test_transformation_blocks_include_held_out_rows():
    data, x = _dataset()
    result = nirs4all.run([{"class": "n4m:preprocessing.scaling.standard_scale"}], data, save_artifacts=False, verbose=0)
    block = result.transformed[-1]
    source, = block.sources
    assert (source["coordinates"], source["unit"]) == ([1000, 1100, 1200, 1300], "nm")
    assert len(block.sample_ids) == 6 and len(block.held_out.sample_ids) == 2
    values = np.concatenate([block.values, block.held_out.values])
    np.testing.assert_allclose(values, (x - x[:6].mean(axis=0)) / x[:6].std(axis=0))


@pytest.mark.parametrize("form", ["tuple", "dictionary", "features", "file"])
def test_a_chart_takes_the_datasets_of_run(form, tmp_path):
    x = np.random.default_rng(0).normal(size=(12, 5))
    y = np.arange(12.0)
    pd.DataFrame(x).to_csv(tmp_path / "x.csv", index=False, sep=";")
    pd.DataFrame({"y": y}).to_csv(tmp_path / "y.csv", index=False, sep=";")
    given = {
        "tuple": (x, y), "dictionary": {"X": x, "y": y}, "features": x,
        "file": {"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv")},
    }[form]
    panel, = chart("spectra", dataset=given).description["panels"]
    lines = np.concatenate([series["y"] for series in panel["series"]])
    np.testing.assert_allclose(lines, x)

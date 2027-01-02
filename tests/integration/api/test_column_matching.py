"""The values of both columns change enough to expose a swap."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier

import nirs4all as n
from nirs4all.api.core_tuning import Tuning
from tests._core_reads import interval, record_of

ROWS = np.arange(12, dtype=float)
X = np.c_[ROWS, 30 * (ROWS % 3)]
Y = np.c_[ROWS + .25, ROWS + 100.25]
QUIET = {"verbose": 0, "random_state": 4, "save_artifacts": False, "save_charts": False}


def table(form, x, y, bands, targets, folder):
    if form == "list":
        return x.tolist(), y.tolist()
    if form == "numpy":
        return x, y
    if form == "integer":
        bands, targets = pd.Index(list(map(int, bands))), pd.Index(list(map(int, targets)))
    a, b = pd.DataFrame(x, columns=bands), pd.DataFrame(y, columns=targets)
    if form == "mapping":
        return {"X": a, "y": b}
    if form == "dataset":
        return n.dataset(a, b)
    if form in ("csv", "bare", "xlsx", "parquet"):
        config = {}
        for role, frame in zip(("train_x", "train_y"), (a, b), strict=True):
            path = folder / (role + "." + ("csv" if form == "bare" else form))
            if form == "parquet":
                frame.to_parquet(path, index=False)
            elif form == "xlsx":
                frame.to_excel(path, index=False)
            else:
                frame.to_csv(path, sep=";", index=False, header=form != "bare")
            config[role] = str(path)
        config["global_params"] = {"has_header": form != "bare"}
        return n.dataset(config)
    return a, b


# Columns as read in each table and the places to read from the new table.
CASES = [
    ("csv", "bare", ["b", "a"], ["d", "c"], None, None, [0, 1]),
    ("dataset", "default", ["b", "a"], ["d", "c"], None, None, [0, 1]),
    ("integer", "list", ["2", "1"], ["2", "1"], None, None, [0, 1]),
    ("bare", "csv", None, None, ["1", "0"], ["y1", "y0"], [1, 0]),
    ("numpy", "integer", None, None, ["1", "0"], ["1", "0"], [1, 0]),
    ("default", "mapping", None, None, ["2", "1"], ["2", "1"], [0, 1]),
    ("list", "dataset", None, None, ["b", "a"], ["b", "a"], [0, 1]),
    ("mapping", "frame", ["a", "b"], ["low", "high"], ["a", "b"], ["low", "high"], [0, 1]),
    ("frame", "dataset", ["1", "0"], ["y1", "y0"], ["0", "1"], ["y0", "y1"], [1, 0]),
    ("xlsx", "parquet", ["1", "2"], ["a", "b"], ["2", "1"], ["b", "a"], [1, 0]),
    ("parquet", "xlsx", ["a", "b"], ["low", "high"], ["b", "a"], ["high", "low"], [1, 0]),
    ("frame", "numpy", ["0", "1"], ["y0", "y1"], None, None, [0, 1]),
]


@pytest.mark.parametrize("old,new,bands,targets,more,labels,order", CASES)
def test_matching(tmp_path, old, new, bands, targets, more, labels, order):
    if "parquet" in (old, new):
        pytest.importorskip("pyarrow")
        pytest.importorskip("openpyxl")
    train = table(old, X, Y, bands, targets, tmp_path)
    x, y = X + [1, 3], Y + 2
    held = table(new, x[:, order], y[:, order], more, labels, tmp_path)
    expected = Ridge().fit(X, Y).predict(x)
    error = root_mean_squared_error(y, expected)
    run = n.run([KFold(2), Ridge()], train, test_data=held, **QUIET)
    assert run.best.score("test.rmse") == pytest.approx(error)
    np.testing.assert_allclose(n.predict(run, held).predicted, expected)
    if (old, new) == ("list", "dataset"):
        archive = run.export(tmp_path / "unnamed.n4a")
        np.testing.assert_allclose(n.predict(archive, held).predicted, expected)
        np.testing.assert_allclose(n.predict(n.retrain(archive, held, mode="transfer"), x).predicted, Ridge().fit(x, y).predict(x)[:, order])
    if (old, new) not in [("csv", "bare"), ("numpy", "integer"), ("frame", "dataset")]:
        return
    archive = run.export(tmp_path / "model.n4a")
    record = record_of(held)
    np.testing.assert_allclose(n.predict(archive, record).predicted, expected)
    settings = {"metric": "rmse", "sampler": "grid", "space": {"model.alpha": [1.]}, "score_data": {"dataset": held, "selector": {}}}
    assert n.run([Ridge()], train, tuning=settings, **QUIET).best.search["score"] == pytest.approx(error)
    for model, data in [(run, held), (archive, record)]:
        radius = n.calibrate(model, data, coverages=.5)["calibrators"][0]["[]"]["radii"][0]["value"]
        assert radius == pytest.approx(np.sort(abs(y[:, 0] - expected[:, 0]))[6])
        assert n.robustness(model, data)["reference"]["metrics"][0]["metrics"]["rmse"] == pytest.approx(error)
    for mode in ["full", "transfer"]:
        again = n.retrain(run, held, mode=mode)
        np.testing.assert_allclose(n.predict(again, held).predicted, Ridge().fit(x, y).predict(x)[:, order])
    data = n.dataset(*train) if isinstance(train, tuple) else n.dataset(train)
    data.add_samples(pd.DataFrame(x[:, order], columns=more))
    data.add_targets(pd.DataFrame(y[:, order], columns=labels))
    np.testing.assert_array_equal(data.x()[-len(x):], x)
    np.testing.assert_array_equal(data.y()[-len(y):], y)


@pytest.mark.parametrize("new", ["bare", "default", "list", "numpy"])
def test_columns_counted_in_another_order(tmp_path, new):
    """Only a default frame shows its column numbers. Other inputs arrive in training order."""
    x, y = X + [1, 3], Y + 2
    expected = Ridge().fit(X, Y).predict(x)
    for bands in (True, False):
        tx = pd.DataFrame(X)[[1, 0]] if bands else X
        ty = Y if bands else pd.DataFrame(Y[:, ::-1], columns=["y1", "y0"])
        order = slice(None) if new == "default" else slice(None, None, -1)
        held = table(new, x[:, order] if bands else x, y if bands else y[:, order], None, None, tmp_path)
        run = n.run([KFold(2), Ridge()], (tx, ty), test_data=held, **QUIET)
        assert run.best.score("test.rmse") == pytest.approx(root_mean_squared_error(y, expected))
        np.testing.assert_allclose(n.predict(run, held).predicted, expected if bands else expected[:, ::-1])
        if bands and new == "default":
            np.testing.assert_allclose(n.predict(run, pd.DataFrame(x)).predicted, expected)
        radius = n.calibrate(run, held, coverages=.5)["calibrators"][0]["[]"]["radii"][0]["value"]
        assert radius == pytest.approx(np.sort(abs(y[:, 0] - expected[:, 0]))[6])


def test_counted_tables_in_config():
    x, y = X + [1, 3], Y + 2
    data = {"train_x": X, "train_y": pd.DataFrame(Y)[[1, 0]], "test_x": x, "test_y": pd.DataFrame(y)}
    run = n.run([KFold(2), Ridge()], data, **QUIET)
    expected = Ridge().fit(X, Y).predict(x)
    assert run.best.score("test.rmse") == pytest.approx(root_mean_squared_error(y, expected))


@pytest.mark.parametrize("labels", [["1", "2"], ["0", "other"], ["other", "names"], ["0"]])
def test_missing_target(labels):
    train = n.dataset(X, Y, target_names=["0", "1"])
    held = pd.DataFrame(Y[:, :len(labels)], columns=labels)
    with pytest.raises(ValueError, match="target.*0.*1"):
        train.add_targets(held)


def test_a_retraining_takes_the_columns_of_the_new_data(tmp_path):
    """Nothing learned is used again by a full retraining. A transfer keeps steps, and so their bands."""
    def frame(labels): return pd.DataFrame(np.random.default_rng(len(labels)).normal(size=(12, len(labels))), columns=labels)
    x, other = frame(["1100", "1110"]), frame(["2000", "2010", "2020"])
    y = pd.Series(x.sum(axis=1), name="protein")
    run = n.run([KFold(2), Ridge()], (x, y), **QUIET)
    archive = run.export(tmp_path / "protein.n4a")
    for name, new in [("moisture", y * 2), ("protein", y * 3)]:
        new.name = name
        for source in (run, archive):
            for mode, bands in [("full", x), ("full", other), ("transfer", x)]:
                again = n.retrain(source, (bands, new), mode=mode)
                np.testing.assert_allclose(n.predict(again, bands).predicted, Ridge().fit(bands, new).predict(bands))
                assert n.calibrate(again, (bands, new), coverages=.5)["calibrators"]
                with pytest.raises(ValueError, match=name):
                    n.calibrate(again, (bands, new.rename("starch")), coverages=.5)
    with pytest.raises(ValueError, match="1100"):
        n.retrain(run, (other, y), mode="transfer")


def test_one_target_in_records_and_archives(tmp_path):
    train = X, pd.Series(Y[:, 0], name="protein")
    held = X, pd.Series(Y[:, 1], name="moisture")
    run = n.run([KFold(2), Ridge()], train, **QUIET)
    for model in [run, run.export(tmp_path / "protein.n4a")]:
        for operation in (n.calibrate, n.robustness):
            for data in [n.dataset(*held), record_of(held)]:
                with pytest.raises(ValueError, match="protein.*moisture"):
                    operation(model, data)
    with pytest.raises(ValueError, match="protein.*moisture"):
        n.run([KFold(2), Ridge()], train, test_data=held, **QUIET)


def test_training_declares_classes():
    classes = ROWS % 2
    train = n.dataset(X, classes, task_type="classification")
    run = n.run([KFold(2), KNeighborsClassifier(1)], train, test_data=(X + .01, classes), **QUIET)
    assert run.best.score("test.accuracy") == 1


def test_tuning_requires_numbers():
    x = pd.DataFrame(X.astype(str))
    for given in [(x, ROWS), (x, ROWS, ROWS), {"X": x, "y": ROWS}]:
        with pytest.raises(ValueError, match="X needs numbers"):
            Tuning({"score_data": given}).rows_beside()


@pytest.mark.parametrize("names,labels,order", [
    (["b", "a"], ["a", "b"], [1, 0]),
    (None, ["1", "0"], [1, 0]),
    (["b", "a"], None, [0, 1]),
])
def test_explain_and_predict_with_ids(names, labels, order):
    run = n.run([KFold(2), Ridge()], (pd.DataFrame(X, columns=names), ROWS), **QUIET)
    x = X + [1, 3]
    new = pd.DataFrame(x[:, order], columns=labels), ROWS
    ids = [f"leaf{i}" for i in range(len(x))]
    expected = Ridge().fit(X, ROWS).predict(x)
    pred = n.predict(run, new, sample_ids=ids)
    assert list(pred.sample_ids) == ids
    np.testing.assert_allclose(pred.predicted, expected)
    why = n.explain(run, new, sample_ids=ids, method="exact", sample_indices=[1, 5], plots_visible=False, verbose=0)
    np.testing.assert_allclose(np.ravel(why.base_value) + why.values.sum(axis=1), expected[[1, 5]])


@pytest.mark.parametrize("own,names,wanted", [
    (["low", "high"], ["high", "low"], [[10, np.nan], [np.nan, 188]]),
    (None, ["y1", "y0"], [[10, np.nan], [np.nan, 188]]),
    (["high", "low"], None, [[np.nan, 10], [188, np.nan]]),
])
def test_measured_values_go_to_their_target(own, names, wanted):
    """A table without names has its columns in the order of the targets."""
    values = pd.DataFrame([[np.nan, 10], [188, np.nan]], columns=names)
    prediction = n.predictions(np.zeros(values.shape), ["a", "b"], targets=own)
    np.testing.assert_equal(prediction.with_measured(values).measured, wanted)


@pytest.mark.parametrize("dtype", ["int32", "float32", "float64"])
@pytest.mark.parametrize("first", ["csv", "npy"])
def test_concat_samples(tmp_path, dtype, first):
    x = X.astype(dtype)
    path = tmp_path / "bands.csv"
    pd.DataFrame(x, columns=["1", "0"]).to_csv(path, sep=";", index=False)
    np.save(tmp_path / "bands.npy", x)
    inputs = [str(path), str(tmp_path / "bands.npy")]
    if first == "npy":
        inputs.reverse()
    spec = {"sources": [{"id": "x", "role": "features", "input": inputs, "merge": "concat_samples"}],
            "params": {"has_header": True, "delimiter": ";"}}
    with pytest.warns(UserWarning, match=r"bands\.npy.*by position.*bands\.csv") as notices:
        data = n.dataset(spec)
    assert len(notices) == 1
    assert record_of(data)["dataset"]["sources"][0]["feature_names"] == ["1", "0"]
    np.testing.assert_array_equal(data.x(), np.vstack([x, x]))


def test_extra_named_columns():
    train = n.dataset(X, Y, feature_names=["a", "b"], target_names=["a", "b"])
    for add, values in [(train.add_samples, X), (train.add_targets, Y)]:
        add(pd.DataFrame(np.c_[values[:, 1], ROWS + 500, values[:, 0]], columns=["b", "other", "a"]))
    np.testing.assert_array_equal(train.x(), np.vstack([X, X]))
    np.testing.assert_array_equal(train.y(), np.vstack([Y, Y]))


@pytest.mark.filterwarnings("ignore:cannot check the bands")
@pytest.mark.filterwarnings("ignore:.*column.*left out")
@pytest.mark.parametrize("old_names,new_names,both,new_only", [
    (["1", "0"], ["0", "1"], [1, 0], [0, 1]),
    (["1", "0"], ["1", "0"], [0, 1], [1, 0]),
    (["1", "2"], ["2", "1"], [1, 0], [0, 1]),
    (["1", "0"], ["1", "2"], None, [0, 1]),
    (["a", "b"], ["other", "names"], None, [0, 1]),
    (["1", "0"], ["1"], None, None),
    (["1", "0"], ["0", "2", "1"], [2, 0], None),
])
def test_reader_pairs(tmp_path, old_names, new_names, both, new_only):
    """Cross every reader with every other reader using the same two independent orders."""
    from itertools import product

    forms = ["csv", "bare", "numpy", "list", "frame", "integer", "default", "mapping", "dataset"]
    if importlib.util.find_spec("pyarrow"):
        forms.append("parquet")
    if importlib.util.find_spec("openpyxl"):
        forms.append("xlsx")

    def readers(x, y, labels):
        for form in forms:
            if form == "integer" and not labels[0].isdigit():
                continue
            names = None if form in ("bare", "numpy", "list", "default") else labels
            record = record_of(table(form, x, y, names, names, tmp_path))
            data = record["dataset"]
            assert data["sources"][0]["feature_names"] == names, form
            defaults = {1: ["y"], 2: ["y0", "y1"], 3: ["y0", "y1", "y2"]}
            assert data["target_names"] == (names or defaults[len(labels)]), form
            assert bool(data.get("unnamed_targets")) == (names is None), form
            assert bool(data["sources"][0].get("counted")) == (form == "default"), form
            assert bool(data.get("counted_targets")) == (form == "default"), form
            yield record, names, form

    width = len(new_names)
    incoming = readers(np.c_[X, ROWS + 500][:, :width], np.c_[Y, ROWS + 300][:, :width], new_names)
    for (old, wanted, _), (new, given, form) in product(readers(X, Y, old_names), incoming):
        order = both if wanted else new_only
        if not given:
            order = [1, 0] if form == "default" and wanted == ["1", "0"] else [0, 1]
            if width != 2:
                order = None
        if order is None:
            with pytest.raises(ValueError):
                n.training_columns(old, new)
        else:
            np.testing.assert_array_equal(n.training_columns(old, new)[0], order)
        # The measured values go to the targets of the same names.
        if width != 2:
            continue
        values = new["dataset"]["y"]["values"]
        if given or form == "default":
            values = pd.DataFrame(values, columns=given)
        prediction = n.predictions(np.zeros((len(values), width)), targets=wanted)
        if order is None and set(wanted) & set(given):  # A target without measured values keeps its place.
            columns = [np.asarray(values)[:, given.index(name)] if name in given else np.full(len(values), np.nan) for name in wanted]
            np.testing.assert_array_equal(prediction.with_measured(values).measured, np.column_stack(columns))
            continue
        if order is None:
            with pytest.raises(ValueError, match="no measured value is one of"):
                prediction.with_measured(values)
            continue
        np.testing.assert_array_equal(prediction.with_measured(values).measured, np.asarray(values)[:, order])


def test_transfer_with_counted_bands(tmp_path):
    from sklearn.preprocessing import StandardScaler

    x = np.c_[ROWS, ROWS**2] + .3
    y = ROWS + .25
    new = x + [.5, 0]
    run = n.run([KFold(2), StandardScaler(), Ridge()], (x, y), **QUIET)
    archive = run.export(tmp_path / "trained.n4a")
    labelled = {"X": pd.DataFrame(x, columns=["a", "b"])}
    for source in (run, archive):
        model = n.retrain(source, (new, y + .5), mode="transfer")
        saved = model.export(tmp_path / "transfer.n4a")
        expected = n.predict(saved, x).predicted
        assert expected[0] == pytest.approx(1.249493)
        with pytest.warns(UserWarning, match="by position"):
            np.testing.assert_allclose(n.predict(saved, labelled).predicted, expected)
        # A transfer cannot give names to the bands of an unnamed training.
        reversed_rows = pd.DataFrame(new[:, ::-1], columns=["b", "a"])
        with pytest.warns(UserWarning, match="by position") as notices:
            model = n.retrain(source, (reversed_rows, y + .5), mode="transfer")
        assert len(notices) == 1
        scale = StandardScaler().fit(x)
        expected = Ridge().fit(scale.transform(new[:, ::-1]), y + .5).predict(scale.transform(x))
        with pytest.warns(UserWarning, match="by position"):
            np.testing.assert_allclose(n.predict(model, labelled).predicted, expected)


def test_append_close_bands():
    for copies in (False, True):
        data = n.dataset(X, Y, wavelengths=[1000, 1020])
        more = pd.DataFrame(X, columns=["1001", "1021"])
        with pytest.warns(UserWarning, match="by position"):
            if copies:
                data.augment_samples(more, "replicate")
            else:
                data.add_samples(more)


def test_calibrated_predictions_keep_the_training_names(tmp_path):
    truth = pd.DataFrame(Y, columns=["ash", "oil"])
    calibration = n.calibrate_predictions(truth + [1, 10], truth, list(map(str, range(len(Y)))), coverages=.75, training_ids=[])
    for i, targets in enumerate((truth[["oil", "ash"]], Y)):
        run = n.run([KFold(2), Ridge()], (X, targets), **QUIET)
        if not isinstance(targets, pd.DataFrame):
            held = n.dataset(X, truth, sample_ids=[f"new-{j}" for j in range(len(X))])
            with pytest.warns(UserWarning, match="columns are read by position"):
                fitted = n.calibrate(run, held, coverages=.75)
            assert fitted["target_names"] == list(truth)
        for source in (run, run.export(tmp_path / f"model-{i}.n4a")):
            prediction = n.predict(source, X[:2], sample_ids=["a", "b"])
            if isinstance(targets, pd.DataFrame):
                found = n.predict_calibrated(calibration, prediction)
                radii = [10, 1]
            else:
                with pytest.warns(UserWarning, match="columns are read by position") as notices:
                    found = n.predict_calibrated(calibration, prediction)
                assert len(notices) == 1
                radii = [1, 10]
            np.testing.assert_allclose(interval(found, .75).upper, prediction.predicted + radii)


def test_robustness_reads_the_names_of_predictions():
    truth = pd.DataFrame(Y, columns=["ash", "oil"])
    ids = list(map(str, range(len(Y))))
    data = n.dataset(X, truth, sample_ids=ids)
    points = {"sample_ids": ids, "values": truth[["oil", "ash"]]}
    report = n.robustness_report(data, {"points": points}, [], training_ids=[])
    assert [row["metrics"]["rmse"] for row in report["reference"]["metrics"]] == [0, 0]


def test_robustness_takes_a_calibration_on_rows_without_names():
    run = n.run([KFold(2), Ridge()], (X, Y[:, 0]), **QUIET)
    calibration = n.calibrate(run, (X + .1, Y[:, 0]), coverages=.75)
    assert "dataset" in calibration
    report = n.robustness(run, (X + .2, Y[:, 0]), [], calibration=calibration)
    assert report["reference"]["conformal"]


def test_measurements_without_names_follow_predictions_with_numbers():
    truth = pd.DataFrame(Y)
    ids = list(map(str, range(len(Y))))
    calibration = n.calibrate_predictions(truth[[1, 0]] + [.1, .2], truth[[1, 0]], [f"c{i}" for i in ids], coverages=.75, training_ids=[])
    for predicted, measured in ((truth, Y), (truth, truth[[1, 0]]), (truth[[1, 0]], truth[[1, 0]])):
        scores = n.apply_calibration(calibration, predicted, ids, y_true=measured)
        assert [row["unit_coverage"] for row in scores["results"]] == [1, 1]


def test_a_model_of_one_named_source_reads_a_matrix_with_and_without_names() -> None:
    """The only source of new rows is the one of the training, whatever its name."""
    folder = Path(__file__).parents[3] / "core/conformance/functions"
    train, new = (json.loads((folder / name).read_text()) for name in ("train.json", "new.json"))
    X, names = np.array(new["dataset"]["sources"][0]["array"]["values"]), new["dataset"]["sample_ids"]
    trained = n.run([Ridge()], train, save_artifacts=False, save_charts=False, verbose=0)
    for model in (trained.best, trained.best.retrain(train, mode="transfer")):
        np.testing.assert_allclose(model.predict(X, sample_ids=names).predicted, model.predict(X).predicted)

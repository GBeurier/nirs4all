"""The values of both columns change enough to expose a swap."""

import importlib.util

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier

import nirs4all as n
from nirs4all.api.core_run import record_of
from nirs4all.api.core_tuning import Tuning

I = np.arange(12, dtype=float)
X = np.c_[I, 30 * (I % 3)]
Y = np.c_[I + .25, I + 100.25]
QUIET = dict(verbose=0, random_state=4, save_artifacts=False, save_charts=False)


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
    assert run.best["scores"]["test"]["rmse"] == pytest.approx(error)
    np.testing.assert_allclose(n.predict(run, held).y_pred, expected)
    if (old, new) == ("list", "dataset"):
        archive = run.export(tmp_path / "unnamed.n4a")
        np.testing.assert_allclose(n.predict(archive, held).y_pred, expected)
        np.testing.assert_allclose(n.predict(n.retrain(archive, held, mode="transfer"), x).y_pred, Ridge().fit(x, y).predict(x)[:, order])
    if (old, new) not in [("csv", "bare"), ("numpy", "integer"), ("frame", "dataset")]:
        return
    archive = run.export(tmp_path / "model.n4a")
    record = record_of(held)
    np.testing.assert_allclose(n.predict(archive, record).y_pred, expected)
    settings = dict(metric="rmse", sampler="grid", space={"model.alpha": [1.]}, score_data={"dataset": held, "selector": {}})
    assert n.run([Ridge()], train, tuning=settings, **QUIET).tuning_best_value == pytest.approx(error)
    for model, data in [(run, held), (archive, record)]:
        radius = n.calibrate(model, data, coverages=.5)["calibrators"][0]["[]"]["radii"][0]["value"]
        assert radius == pytest.approx(np.sort(abs(y[:, 0] - expected[:, 0]))[6])
        assert n.robustness(model, data)["reference"]["metrics"][0]["metrics"]["rmse"] == pytest.approx(error)
    for mode in ["full", "transfer"]:
        again = n.retrain(run, held, mode=mode)
        np.testing.assert_allclose(n.predict(again, held).y_pred, Ridge().fit(x, y).predict(x)[:, order])
    data = n.dataset(*train) if isinstance(train, tuple) else n.dataset(train)
    data.add_samples(pd.DataFrame(x[:, order], columns=more))
    data.add_targets(pd.DataFrame(y[:, order], columns=labels))
    np.testing.assert_array_equal(data.x()[-len(x):], x)
    np.testing.assert_array_equal(data.y()[-len(y):], y)


@pytest.mark.parametrize("new", ["bare", "default", "list", "numpy"])
def test_columns_counted_in_another_order(tmp_path, new):
    """`df[[1, 0]]` for the training and `df` for the test: the new columns have only their numbers, or nothing."""
    bands, targets = pd.DataFrame(X[:, ::-1], columns=[1, 0]), pd.DataFrame(Y[:, ::-1], columns=["y1", "y0"])
    held = table(new, X, Y, None, None, tmp_path)
    for train, names in [((bands, Y), "1, 0"), ((X, targets), "y1, y0")]:
        with pytest.raises(ValueError, match=f"first columns are named {names}"):
            n.run([KFold(2), Ridge()], train, test_data=held, **QUIET)
        run = n.run([KFold(2), Ridge()], train, **QUIET)
        with pytest.raises(ValueError, match=f"first columns are named {names}"):
            n.calibrate(run, held, coverages=.5)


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
                np.testing.assert_allclose(n.predict(again, bands).y_pred, Ridge().fit(bands, new).predict(bands))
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
    classes = I % 2
    train = n.dataset(X, classes, task_type="classification")
    run = n.run([KFold(2), KNeighborsClassifier(1)], train, test_data=(X + .01, classes), **QUIET)
    assert run.best["scores"]["test"]["accuracy"] == 1


def test_tuning_requires_numbers():
    x = pd.DataFrame(X.astype(str))
    for given in [(x, I), (x, I, I), dict(X=x, y=I)]:
        with pytest.raises(ValueError, match="X needs numbers"):
            Tuning({"score_data": given}).rows_beside()


@pytest.mark.parametrize("names,labels,order", [
    (["b", "a"], ["a", "b"], [1, 0]),
    (None, ["1", "0"], [1, 0]),
    (["b", "a"], None, [0, 1]),
])
def test_explain_and_predict_with_ids(names, labels, order):
    run = n.run([KFold(2), Ridge()], (pd.DataFrame(X, columns=names), I), **QUIET)
    x = X + [1, 3]
    new = pd.DataFrame(x[:, order], columns=labels), I
    ids = [f"leaf{i}" for i in range(len(x))]
    expected = Ridge().fit(X, I).predict(x)
    pred = n.predict(run, new, sample_ids=ids)
    assert list(pred.sample_ids) == ids
    np.testing.assert_allclose(pred.y_pred, expected)
    why = n.explain(run, new, sample_ids=ids, method="exact", sample_indices=[1, 5], plots_visible=False, verbose=0)
    np.testing.assert_allclose(np.ravel(why.base_value) + why.values.sum(axis=1), expected[[1, 5]])


@pytest.mark.parametrize("cuts,names,masks", [
    ({"low": [11], "high": [189]}, ["high", "low"], ["low", "high"]),
    ([[11], [189]], ["y1", "y0"], ["y0", "y1"]),
    ({"high": [189], "low": [11]}, None, ["low", "high"]),
])
def test_scoring_cuts_and_masks(cuts, names, masks):
    from nirs4all_core import scoring_targets

    values = pd.DataFrame([[190, 10], [188, 12]], columns=names)
    valid = pd.DataFrame([[True, False], [False, True]], columns=masks)
    result = scoring_targets(values, cuts, valid)
    np.testing.assert_equal(result["values"], [[np.nan, 0], [0, np.nan]])
    np.testing.assert_array_equal(result["validity_mask"], [[False, True], [True, False]])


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
        add(pd.DataFrame(np.c_[values[:, 1], I + 500, values[:, 0]], columns=["b", "other", "a"]))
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

    from nirs4all_core import scoring_targets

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
            yield record, names

    width = len(new_names)
    incoming = readers(np.c_[X, I + 500][:, :width], np.c_[Y, I + 300][:, :width], new_names)
    for (old, wanted), (new, given) in product(readers(X, Y, old_names), incoming):
        order = both if wanted else new_only
        if not given:
            # Columns without names have no order when the first ones are counted in another one.
            order = [0, 1] if width == 2 and wanted != ["1", "0"] else None
        if order is None:
            with pytest.raises(ValueError):
                n.training_columns(old, new)
        else:
            np.testing.assert_array_equal(n.training_columns(old, new)[0], order)
        # Scoring also accepts a named subset, and keeps the measured order.
        if width != 2:
            continue
        points = [[50], [150]]
        cuts = dict(zip(wanted, points, strict=True)) if wanted else points
        values = pd.DataFrame(new["dataset"]["y"]["values"], columns=given)
        if order is None:
            with pytest.raises(ValueError, match="target|first columns"):
                scoring_targets(values, cuts)
            continue
        measured = scoring_targets(values, cuts)["values"]
        expected = Y >= np.array([50, 150])[order]
        np.testing.assert_array_equal(measured, expected)


def test_transfer_with_counted_bands(tmp_path):
    from sklearn.preprocessing import StandardScaler

    x = np.c_[I, I**2] + .3
    y = I + .25
    new = x + [.5, 0]
    run = n.run([KFold(2), StandardScaler(), Ridge()], (x, y), **QUIET)
    archive = run.export(tmp_path / "trained.n4a")
    labelled = {"X": pd.DataFrame(x, columns=["a", "b"])}
    for source in (run, archive):
        model = n.retrain(source, (new, y + .5), mode="transfer")
        saved = model.export(tmp_path / "transfer.n4a")
        expected = n.predict(saved, x).y_pred
        assert expected[0] == pytest.approx(1.249493)
        with pytest.warns(UserWarning, match="by position"):
            np.testing.assert_allclose(n.predict(saved, labelled).y_pred, expected)
        # A transfer cannot give names to the bands of an unnamed training.
        reversed_rows = pd.DataFrame(new[:, ::-1], columns=["b", "a"])
        with pytest.warns(UserWarning, match="by position") as notices:
            model = n.retrain(source, (reversed_rows, y + .5), mode="transfer")
        assert len(notices) == 1
        scale = StandardScaler().fit(x)
        expected = Ridge().fit(scale.transform(new[:, ::-1]), y + .5).predict(scale.transform(x))
        with pytest.warns(UserWarning, match="by position"):
            np.testing.assert_allclose(n.predict(model, labelled).y_pred, expected)


@pytest.mark.parametrize("names,order", [(["1", "0"], [1, 0]), (["01", "00"], [0, 1])])
@pytest.mark.parametrize("unit", [None, "index"])
def test_partition_files(tmp_path, names, order, unit):
    config = {}
    for key, values, labels in [("train_x", X, None), ("test_x", X[:, order], names),
                                ("train_y", Y, None), ("test_y", Y[:, ::-1], ["y1", "y0"])]:
        path = tmp_path / (key + ".csv")
        pd.DataFrame(values, columns=labels).to_csv(path, sep=";", index=False, header=bool(labels))
        config[key] = str(path)
        config[key + "_params"] = {"has_header": bool(labels)}
        if unit and key.endswith("_x"):
            config[key + "_params"]["header_unit"] = unit
    data = n.dataset(config)
    np.testing.assert_array_equal(data.x(), np.vstack([X, X]))
    np.testing.assert_array_equal(data.y(), np.vstack([Y, Y]))


@pytest.mark.parametrize("merge,labels", [
    ("concat_samples", ["b", "a"]),
    ("concat_samples", ["1100", "1200"]),
    ("concat_features", ["1", "column_1"]),
    ("concat_features", ["1100", "column_1"]),
])
def test_mixed_files(tmp_path, merge, labels):
    sources = []
    for name, role, values in [("x", "features", X), ("y", "targets", Y)]:
        bare, named = tmp_path / (name + ".npy"), tmp_path / (name + ".csv")
        if merge == "concat_samples":
            np.save(bare, values[:4])
            last = tmp_path / (name + "-last.csv")
            pd.DataFrame(values[4:8], columns=labels).to_csv(named, sep=";", index=False)
            pd.DataFrame(values[8:, ::-1], columns=labels[::-1]).to_csv(last, sep=";", index=False)
            inputs = [bare, named, last]
        else:
            np.save(bare, values[:, 1:])
            pd.DataFrame(values[:, :1], columns=labels[:1]).to_csv(named, sep=";", index=False)
            inputs = [named, bare]
        sources.append(dict(id=name, role=role, input=list(map(str, inputs)), merge=merge, params=dict(has_header=True, delimiter=";")))
    sources[1]["join"] = {"to": "x", "how": "1:1"}
    data = n.dataset({"sources": sources})
    record = record_of(data)["dataset"]
    assert record["sources"][0]["feature_names"] == record["target_names"] == labels
    if labels == ["1100", "1200"]:
        np.testing.assert_array_equal(data.bands(), [1100, 1200])
        sources[0]["params"]["header_unit"] = "nm"
        declared = record_of(n.dataset({"sources": sources}))["dataset"]["sources"][0]
        assert declared["axis_coordinates"]["feature"] == [1100, 1200]
    np.testing.assert_array_equal(data.x(), X)
    np.testing.assert_array_equal(data.y(), Y)


def test_append_close_bands():
    for copies in (False, True):
        data = n.dataset(X, Y, wavelengths=[1000, 1020])
        more = pd.DataFrame(X, columns=["1001", "1021"])
        with pytest.warns(UserWarning, match="by position"):
            if copies:
                data.augment_samples(more, "replicate")
            else:
                data.add_samples(more)

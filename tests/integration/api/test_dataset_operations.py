"""The spelling of a dataset must not change the rows that reach an operation."""

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict

import nirs4all as n
from nirs4all.api.core_tuning import Tuning
from nirs4all.data import DatasetConfigs, SpectroDataset
from nirs4all.data.inputs import read_dataset
from tests._core_reads import numbers, record_of

pytestmark = pytest.mark.filterwarnings("error:.*(no effect|not used)")
ROWS = np.arange(12)
X = np.c_[ROWS, ROWS**2 % 17]
Y = ROWS * 2 + ROWS % 3
G = ROWS // 2
OPTIONS = {"random_state": 7, "save_artifacts": False, "save_charts": False, "verbose": 0}


def forms(folder, x, y, groups):
    frame = pd.DataFrame(x, columns=["a", "b"], index=ROWS + 40)
    target = pd.Series(y, name="amount")
    target.index = ROWS[::-1]
    meta = {"leaf": groups, "weight": ROWS % 3 + 1, "ripe": ROWS % 2 == 0}
    yield "tuple", (x, y)
    yield "groups", (x, y, {"groups": groups})
    yield "mapping", {"X": x, "y": y, "metadata": meta, "groups": groups}
    yield "arrays", {"train_x": x, "train_y": y}
    yield "frame", {"train_x": frame, "train_y": target, "train_group": pd.DataFrame(meta)}
    yield "series", (frame, target)
    yield "dataset", n.dataset(x, y, metadata=meta, sample_ids=12 - ROWS)
    edited = SpectroDataset("edited")
    edited.add_samples(x)
    edited.add_targets(y)
    edited.add_metadata(meta)
    yield "edits", edited
    yield "configs", DatasetConfigs({"train_x": x, "train_y": y})
    yield "sources", ([x[:, :1], x[:, 1:]], y)
    paths = {}
    for key, table in {"train_x": frame, "train_y": target.to_frame(), "train_group": pd.DataFrame(meta)}.items():
        paths[key] = str(folder / f"{key}.csv")
        table.to_csv(paths[key], index=False, sep=";")
    yield "csv", paths
    for ext, dump in [("yaml", yaml.safe_dump), ("json", json.dumps)]:
        path = folder / f"data.{ext}"
        path.write_text(dump(paths))
        yield ext, path
    if importlib.util.find_spec("pyarrow"):
        path = folder / "X.parquet"
        frame.astype(float).to_parquet(path, index=False)
        yield "parquet", dict(paths, train_x=str(path))


def close(got, expected, message):
    np.testing.assert_allclose(got, expected, atol=1e-9, rtol=0, err_msg=message)


def score_data(name, data):
    return data if name in ("tuple", "mapping", "series", "sources") else {"dataset": data, "selector": {}}


MISSING = ["mask", "nan", "none", "pd.NA", "nullable", "categorical"]


def missing(a, kind):
    if kind == "mask":
        return np.ma.array(a, mask=ROWS == 11)
    values = [*a[:-1], {"nan": np.nan, "pd.NA": pd.NA}.get(kind)]
    if kind in ("nullable", "categorical"):
        return pd.Series(values, dtype="Int64" if kind == "nullable" else "category")
    return np.array(values, object)


@pytest.mark.parametrize("dtype", ["float32", ">f8", "int32", "bool", "object", "str", "fortran", "reversed", *MISSING, "mixed"])
def test_operations(tmp_path, dtype):
    """Compare every form at both entrances to Core. Fit once per form with several cell types together."""
    x, y, groups = [a.astype(bool) if dtype == "bool" else a for a in (X, Y, G)]
    if dtype in MISSING:
        cells = X, missing(Y, dtype), missing(G, dtype)
    elif dtype == "mixed":
        x, y = X + [1, 0], Y + 2
        cells = np.asfortranarray(x, dtype=">f8"), y.astype("float32"), G[::-1].copy()[::-1]
        expected = Ridge().fit(X, Y).predict(x)
        error = root_mean_squared_error(y, expected)
        cv = root_mean_squared_error(Y, cross_val_predict(Ridge(), X, Y, groups=G, cv=GroupKFold(2)))
        retrained = root_mean_squared_error(y, cross_val_predict(Ridge(), x, y, cv=KFold(2)))
        plain = n.run([KFold(2), Ridge()], (X, Y), **OPTIONS)
    else:
        cast = {"fortran": np.asfortranarray, "reversed": lambda a: a[::-1].copy()[::-1]}.get(dtype, lambda a: a.astype(dtype))
        cells = cast(x), cast(y), cast(groups)
    for name, data in forms(tmp_path, *cells):
        if dtype == "str" and name in ("mapping", "arrays", "frame", "configs"):
            with pytest.raises(ValueError, match="Unsupported numeric source dtype"):
                record_of(data)
            continue
        if dtype == "str" and name in ("tuple", "sources"):
            with pytest.raises(ValueError, match="Unsupported numeric source dtype"):
                Tuning({"score_data": score_data(name, data)}).rows_beside()
            continue
        if name == "series" and dtype in ("object", "str"):
            with pytest.raises(ValueError, match="X needs numbers in column"):
                record_of(data)
            with pytest.raises(ValueError, match="X needs numbers in column"):
                Tuning({"score_data": data}).rows_beside()
            continue
        score = Tuning({"score_data": score_data(name, data)}).rows_beside()["score_data"]
        records = [score.to_dict()["dataset"], record_of(data)["dataset"]]
        for record in records:
            close(np.hstack([source["array"]["values"] for source in record["sources"]]), x, name)
            if dtype in MISSING:
                assert [value is not None for value in np.ravel(record["y"]["values"])] == [True] * 11 + [False], name
                close(np.asarray(record["y"]["values"], float).ravel()[:11], y[:11], name)
                if "leaf" in record.get("metadata", {}):
                    assert record["metadata"]["leaf"][-1] is None, name
                continue
            close(np.asarray(record["y"]["values"], float).ravel(), y, name)
            if name in ("groups", "mapping"):
                # The names of whole numbers have no decimals, in every language.
                assert record["groups"]["values"] == [str(v).lower() if isinstance(v, np.bool_) else f"{float(v):g}" for v in cells[2]], name
            if name in ("mapping", "frame", "dataset", "edits", "csv", "yaml", "json", "parquet"):
                close(np.asarray(record["metadata"]["leaf"], float), groups, name)
                close(record["metadata"]["weight"], ROWS % 3 + 1, name)
        if dtype != "mixed":
            continue
        train = ([X[:, :1], X[:, 1:]] if name == "sources" else X, Y, {"groups": G + 10})
        run = n.run([GroupKFold(2), Ridge()], train, test_data=data, **OPTIONS)
        close(run.best.score(), cv, name)
        close(run.best.score("test.rmse"), error, name)
        score = score_data(name, data)
        tuning = {"metric": "rmse", "sampler": "grid", "space": {"model.alpha": [1.]}, "score_data": score}
        close(n.run([Ridge()], train, tuning=tuning, **OPTIONS).best.search["score"], error, name)
        view = read_dataset(data)
        names = view.rows()["sample"].tolist()
        pred = n.predict(run, data)
        by_name = dict(zip(pred.sample_ids, pred.predicted, strict=True))
        close([by_name[k] for k in record_of(data)["dataset"]["sample_ids"]], expected, name)
        grouped = name in ("groups", "mapping")
        model = run if grouped else plain
        if name == "sources":
            model = n.run([KFold(2), Ridge()], train[:2], **OPTIONS)
        close(n.retrain(model, data).best.score(), cv if grouped else retrained, name)
        radius = n.calibrate(run, data, coverages=.5)["calibrators"][0]["[]"]["radii"][0]["value"]
        close(radius, np.sort(abs(y - expected))[6], name)
        metrics = n.robustness(run, data)["reference"]["metrics"][0]
        close(metrics["metrics"]["rmse"], error, name)
        why = n.explain(run, data, method="exact", sample_indices=[1, 5], plots_visible=False, verbose=0)
        close(np.ravel(why.base_value) + why.values.sum(axis=1), expected[[1, 5]], name)
        close(view.x_rows([names[1]]), x[[1]], name)
        if view.metadata().empty:
            view.add_metadata({"leaf": G})
        elif "leaf" not in view.metadata().columns:
            view.add_metadata_column("leaf", G)
        close(view.x({"leaf": 1}), x[2:4], name)
        copy = x[:1] + 30
        ids = view.augment_samples(np.hsplit(copy, 2) if name == "sources" else copy, "copy", {"sample": [names[0]]})
        close(view.x({"sample": ids}), copy, name)
        close(view.x({"leaf": 0}), np.vstack((x[:2], copy)), name)


@pytest.mark.parametrize("kind", MISSING)
def test_missing_cells(kind):
    x = missing(X[:, 0], kind)
    meta = {"weight": missing(ROWS + 1, kind), "leaf": missing(G, kind)}
    assert record_of(n.dataset(X, Y, metadata=meta))["dataset"]["metadata"]["weight"][-1] is None
    assert record_of({"X": X, "y": Y, "sample_ids": missing(ROWS + 50, kind)})["dataset"]["sample_ids"][-1] == "s11"
    for data in [{"X": X, "y": Y, "groups": meta["leaf"]}, n.dataset(X, Y, groups=meta["leaf"])]:
        assert record_of(data)["dataset"]["groups"]["values"][-1] == "train rows without groups"
    for data in [{"X": X, "y": Y, "metadata": meta, "independent_unit_ids": "leaf"}, n.dataset(X, Y, metadata=meta, independent_unit_ids="leaf")]:
        assert record_of(data)["dataset"]["independent_unit_ids"][-1].endswith(" without leaf")
    if isinstance(x, pd.Series):
        x = x.to_frame()
    else:
        x = x[:, None]
    for data in [(x, Y), {"X": x, "y": Y}]:
        if kind == "categorical":
            with pytest.raises(ValueError, match="X needs numbers in column"):
                record_of(data)
        else:
            assert record_of(data)["dataset"]["sources"][0]["array"]["values"][-1] == [None]


def test_named_tables():
    train = n.dataset(X, np.c_[Y, Y + 100], feature_names=["a", "b"], target_names=["first", "second"])
    x = pd.DataFrame(X + [1, 0], columns=["a", "b"], index=ROWS + 30).iloc[:, ::-1]
    y = pd.DataFrame({"second": Y + 102, "first": Y + 2})
    error = root_mean_squared_error(Y + 2, Ridge().fit(X, Y).predict(X + [1, 0]))
    for data in [(x, y), {"X": x, "y": y}, {"train_x": x, "train_y": y}, n.dataset(x, y)]:
        run = n.run([KFold(2), Ridge()], train, test_data=data, **OPTIONS)
        close(run.best.score("test.rmse"), error, "test_data")
        score = data if isinstance(data, tuple) or isinstance(data, dict) and "X" in data else {"dataset": data, "selector": {}}
        tuning = {"metric": "rmse", "sampler": "grid", "space": {"model.alpha": [1.]}, "score_data": score}
        close(n.run([Ridge()], train, tuning=tuning, **OPTIONS).best.search["score"], error, "score_data")


@pytest.mark.parametrize("kind", ["csv", "declared", "tuple", "integer", "mapping", "frame", "default"])
@pytest.mark.parametrize("reverse", [False, True])
def test_digit_headers(tmp_path, kind, reverse):
    def tables(tag, x, y, swap):
        labels = [0, 1] if kind in ("tuple", "frame") else ["0", "1"]
        bands = pd.DataFrame(x, columns=labels)
        targets = pd.DataFrame(np.c_[y, y + 100], columns=labels)
        if swap:
            bands, targets = bands.iloc[:, ::-1], targets.iloc[:, ::-1]
        if kind == "integer":
            return x, pd.DataFrame(targets.to_numpy(), columns=pd.Index([int(key) for key in targets]))
        if kind == "default":
            return pd.DataFrame(bands.to_numpy()), pd.DataFrame(targets.to_numpy())
        if kind == "tuple":
            return bands, targets
        if kind == "mapping":
            return {"X": bands, "y": targets}
        if kind == "frame":
            return {"train_x": bands, "train_y": targets}
        config = {}
        for key, frame in [("train_x", bands), ("train_y", targets)]:
            config[key] = str(tmp_path / f"{tag}_{key}.csv")
            frame.to_csv(config[key], index=False, sep=";")
            if kind == "declared":
                config[key + "_params"] = {"has_header": True}
        return config

    train = tables("train", X, Y, False)
    held = tables("held", X + [1, 0], Y + 2, reverse)
    run = n.run([KFold(2), Ridge()], train, test_data=held, **OPTIONS)
    query = X + [1, 0]
    truth = np.c_[Y + 2, Y + 102]
    if kind == "default" and reverse:
        query, truth = query[:, ::-1], truth[:, ::-1]
    expected = Ridge().fit(X, np.c_[Y, Y + 100]).predict(query)
    close(run.best.score("test.rmse"), root_mean_squared_error(truth, expected), kind)
    record = record_of(train)["dataset"]
    assert record["target_names"] == (["y0", "y1"] if kind == "default" else ["0", "1"])
    assert bool(record.get("unnamed_targets")) == (kind == "default")


@pytest.mark.parametrize("operation", ["calibrate", "robustness", "tuning"])
def test_mapping_with_independent_units(operation):
    run = n.run([KFold(2), Ridge()], (X, Y), **OPTIONS)
    rows = {"X": X + [1, 0], "y": Y + ROWS, "metadata": {"leaf": G}, "independent_unit_ids": "leaf"}

    def read(data):
        if operation == "calibrate":
            return n.calibrate(run, data, coverages=.5)["calibrators"][0]["[]"]["radii"]
        if operation == "robustness":
            return n.robustness(run, data)["reference"]["metrics"]
        score = score_data("mapping" if isinstance(data, dict) else "dataset", data)
        return Tuning({"score_data": score}).rows_beside()["score_data"].to_dict()["dataset"]["independent_unit_ids"]

    assert read(rows) == read(n.dataset(**rows))


@pytest.mark.parametrize("form", ["array", "frame", "mapping", "csv", "reversed"])
def test_counted_columns_are_no_wavelengths(tmp_path, form):
    """A step that reads wavelengths refuses columns that nobody gave a unit, in each form."""
    x = pd.DataFrame(np.c_[X, X[:, :1] ** 2])
    if form == "reversed":
        x = x.iloc[:, ::-1]
    if form == "csv":
        x.to_csv(tmp_path / "x.csv", index=False, sep=";")
        pd.DataFrame({"y": Y}).to_csv(tmp_path / "y.csv", index=False, sep=";")
        data = {"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv")}
    else:
        data = {"X": x, "y": Y} if form == "mapping" else (x.to_numpy() if form == "array" else x, Y)
    resampler = {"class": "n4m:preprocessing.resampling.resampler", "params": {"target_wavelengths": [0.5, 1.5]}}
    with pytest.raises(ValueError, match="give `header_unit`"):
        n.run([resampler, KFold(2), Ridge()], data, **OPTIONS)


def test_default_columns_beside_named_targets():
    train = pd.DataFrame({"first": Y, "second": Y + 100})
    held = pd.DataFrame(np.c_[Y + 2, Y + 102])
    data = SpectroDataset("targets")
    data.add_samples(np.vstack([X, X + [1, 0]]))
    data.add_targets(train)
    data.add_targets(held)
    close(data.y({"y": "raw"}), np.vstack([train, held]), "default target columns")


def test_scoring_targets_by_name(tmp_path):
    i = np.arange(36)
    low = 10 + 2 * (i % 2) + i * .001
    x = np.c_[low, i * .001]
    y = pd.DataFrame({"low": low, "high": 200 - low})
    cut = {"y_processing": {"class": "n4m:preprocessing.resampling.kbins_discretizer", "params": {"n_bins": 2, "strategy": "uniform"}}}
    model = {"model": {"class": "n4m:models.classification.pls_logistic", "params": {"n_components": 1, "fit_inputs": {"labels": {"target": "low"}}}}}
    run = n.run([cut, KFold(3), model], n.dataset(x[:24], y.iloc[:24], task_type="regression"), **OPTIONS)
    for source in [run, run.export(tmp_path / "cuts.n4a")]:
        pred = n.predict(source, x[24:])
        for names in [["high", "low"], ["low", "high"], ["low"]]:
            close(numbers(pred.with_measured(y[names].iloc[24:]).measured), numbers(pred.predicted), str(names))


def test_masks_in_a_run():
    g = np.ma.array(G, mask=(ROWS == 1) | (ROWS == 11))
    known = np.where(g.mask, "train rows without groups", G.astype(str))
    cv = root_mean_squared_error(Y, cross_val_predict(Ridge(), X, Y, groups=known, cv=GroupKFold(2)))
    for data in [{"X": X, "y": Y, "groups": g}, (X, Y, {"groups": g}), {"X": X, "y": Y, "metadata": {"leaf": g}, "groups": "leaf"}]:
        close(n.run([GroupKFold(2), Ridge()], data, **OPTIONS).best.score(), cv, "groups")
    y = np.ma.array(np.where(ROWS == 11, 100.25, .25), mask=ROWS == 11)
    model = DummyRegressor(strategy="constant", constant=0.)
    close(n.run([KFold(2), model], (X, y), **OPTIONS).best.score(), .25, "y")
    with pytest.raises(ValueError, match="Input X contains NaN"):
        n.run([KFold(2), Ridge()], (np.ma.masked_equal(X, 11), Y), **OPTIONS)
    with pytest.raises(ValueError, match="weight.*not a number"):
        n.run([KFold(2), {"model": Ridge(), "fit_inputs": {"sample_weight": "weight"}}], {"X": X, "y": Y, "metadata": {"weight": y}}, **OPTIONS)


def test_masks_in_io():
    config = DatasetConfigs.from_io((np.ma.masked_equal(X, 11), np.ma.masked_equal(Y, 24)))
    record = record_of(config)["dataset"]
    assert record["sources"][0]["array"]["values"][-1] == [None, 2]
    assert np.ravel(record["y"]["values"])[-1] is None
    ids = np.ma.array(ROWS + 2**53, mask=ROWS == 11)
    record = record_of({"X": X, "y": Y, "metadata": {"leaf": ids}, "groups": ids, "sample_ids": ids})["dataset"]
    names = [None if name is None else str(name) for name in ids.tolist()]  # A decimal number has no place for these.
    assert record["metadata"]["leaf"] == names
    assert record["groups"]["values"][:11] == ids.data[:11].astype(str).tolist()
    assert record["metadata"]["sample_ids"] == names


def test_keys_of_an_array():
    with pytest.raises(TypeError, match="A dataset tuple"):
        record_of((X, Y, pd.DataFrame({"leaf": G})))
    for key, value in [("feature_names", ["a", "b"]), ("wavelengths", [1200, 1300]), ("unit", "nm")]:
        with pytest.raises(ValueError, match=key):
            record_of(dict(X=X, y=Y, **{key: value}))

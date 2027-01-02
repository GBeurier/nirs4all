"""Calibration of the model of a recipe run. The radii are computed again with NumPy, from
the predictions of a model that scikit-learn fits alone."""
from __future__ import annotations

import os
import warnings

import numpy as np
import pytest
from nirs4all_core import _conformal, _native_pipeline, _robustness, _sklearn_host
from nirs4all_io import Dataset, load_rows

pytest.importorskip("nirs4all_core._native")
pytest.importorskip("sklearn")
from sklearn.linear_model import LogisticRegression, Ridge

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

NATIVE = {"class": "n4m:models.regularized.ridge", "params": {"alpha": 1.0, "scale_x": False}}
WEIGHTS = np.array([1.0, -2.0, 0.5])


def record(prefix, x, y, partition="train", **metadata):
    ids = [f"{prefix}{i}" for i in range(len(x))]
    axis = {"representation_id": "signal_1d", "axes": ["sample", "wavelength"],
            "feature_names": None, "axis_units": {}, "axis_coordinates": {}}
    y = np.asarray(y)
    classes = y.dtype.kind != "f"
    raw = {"name": "rows", "sample_ids": ids,
           "sources": [{"name": "nir", "sample_ids": ids, **axis,
                        "array": {"dtype": "float64", "shape": list(x.shape), "values": x.tolist()}}],
           "y": {"dtype": str(y.dtype), "shape": [len(ids)], "values": y.tolist()}, "groups": None,
           "task_type": "classification" if classes else "regression",
           "partitions": {"dtype": "<U5", "shape": [len(ids)], "values": [partition] * len(ids)}}
    if metadata:
        raw["metadata"] = {name: np.asarray(cells).tolist() for name, cells in metadata.items()}
    return {"schema": "nirs4all.dataset.v4", "schema_version": 4, "origin_ids": ids, "fold_ids": [None] * len(ids), "dataset": raw}


def rows(rng, samples, scans=1):
    """Each sample has one error for all its scans, and each scan its own."""
    x = np.repeat(rng.normal(size=(samples, 3)), scans, axis=0)
    y = x @ WEIGHTS + np.repeat(rng.normal(size=samples), scans)
    return x + 0.05 * rng.normal(size=x.shape), y


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    leaves = np.repeat([f"leaf{i}" for i in range(40)], 3)
    return {"train": rows(rng, 30), "calibration": rows(rng, 40, 3), "new": rows(rng, 20, 3), "leaf": leaves,
            "site": np.where(np.arange(120) < 60, "north", "south")}


def radius(scores, coverage):
    rank = int(np.ceil((len(scores) + 1) * coverage))
    return np.sort(scores)[rank - 1]


@pytest.mark.parametrize("step, host", [(NATIVE, None), (Ridge(alpha=1.0), _sklearn_host.SklearnHost())])
def test_a_model_is_calibrated_by_leaf_in_each_site(data, step, host):
    result = _native_pipeline.run_pipeline(record("t", *data["train"]), [{"model": step}], host=host)
    x, y = data["calibration"]
    calibration_rows = record("c", x, y, leaf=data["leaf"], site=data["site"])
    with pytest.warns(UserWarning, match="nobody could check"):
        calibration = _conformal.calibrate_pipeline(result, calibration_rows, coverages=0.8, unit="leaf", group_by="site")
    errors = np.abs(y - Ridge(alpha=1.0).fit(*data["train"]).predict(x)).reshape(40, 3).max(axis=1)
    radii = {site: radius(part, 0.8) for site, part in (("north", errors[:20]), ("south", errors[20:]))}
    for site, expected in radii.items():
        found = calibration["calibrators"][0][f'["{site}"]']["radii"][0]["value"]
        np.testing.assert_allclose(found, expected, rtol=0, atol=1e-9)

    x, y = data["new"]
    new = record("n", x, y, leaf=[f"new{i}" for i in range(20) for _ in range(3)], site=["south"] * 60)
    level = _conformal._on_dataset(result, new, None, host, None, None, calibration=calibration)["results"][0]
    error = np.abs(y - Ridge(alpha=1.0).fit(*data["train"]).predict(x)).reshape(20, 3).max(axis=1)
    assert level["n_covered_units"] == int((error <= radii["south"]).sum())
    assert level["n_units"] == 20


@pytest.mark.parametrize("prefix, numbered, contents, overlap", [
    ("t", False, ["model", "samples"], "none"), ("s", False, ["model", "samples"], "none"), ("s", True, ["model", "samples"], "not checked"),
    ("t", False, "model", "not checked"),  # The default file names no sample of the training.
])
def test_a_file_whose_training_rows_had_no_name_cannot_tell_new_rows(data, tmp_path, prefix, numbered, contents, overlap):
    """The mark says that nobody named the rows, not the look of `s12`. The first training rows calibrate here under other names."""
    x, y = data["train"]
    result = _native_pipeline.run_pipeline({**record(prefix, x, y), "numbered_rows": numbered}, [{"model": NATIVE}])
    path = result.export(tmp_path / "model.n4a", contents)
    points = Ridge(alpha=1.0).fit(x, y).predict(x)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calibration = _conformal.calibrate_predictions(y, points, [f"new{i}" for i in range(30)], model=path, archive=tmp_path / "calibrated.n4a")
    assert calibration["training_overlap"] == overlap and len(caught) == (overlap != "none")


def test_the_run_knows_the_samples_that_made_its_model(data):
    x, y = data["train"]
    result = _native_pipeline.run_pipeline(record("t", x, y), [{"model": NATIVE}])
    with pytest.warns(UserWarning, match="30 of 30 calibration samples were used to train or select"):
        calibration = _conformal.calibrate_pipeline(result, record("t", x, y))
    assert calibration["guarantee"] == "invalidated"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x, y = data["calibration"]
        assert _conformal.calibrate_pipeline(result, record("c", x[::3], y[::3]))["guarantee"] == "active"


def declared(names, x, y, **fields):
    """The dataset of a user who names the column of the samples."""
    return Dataset.of_rows(*load_rows({"X": x, "y": y, "sample_ids": names, "repetition": "leaf", **fields}))


def test_the_scans_that_a_dataset_declares_are_one_unit(data):
    known = record("t", *data["train"])
    x, y = data["calibration"]
    rows = record("c", x, y, leaf=data["leaf"])
    rows["origin_ids"] = data["leaf"].tolist()
    names = rows["dataset"]["sample_ids"]
    model = _native_pipeline.run_pipeline(known, [{"model": NATIVE}])
    with pytest.warns(UserWarning, match="nobody could check"):
        expected = _conformal.calibrate_pipeline(model, rows, coverages=0.8, unit="leaf")
    with pytest.warns(UserWarning, match="nobody could check"):
        assert _conformal.calibrate_pipeline(model, declared(names, x, y, metadata={"leaf": data["leaf"]}), coverages=0.8) == expected
    # A dataset that declares no column names no unit.
    assert _conformal.calibrate_pipeline(model, rows, coverages=0.8)["options"].get("unit") is None
    # The units of the dataset come first: plots of two leaves.
    plots = declared(names, x, y, metadata={"leaf": data["leaf"], "plot": [f"plot{row // 6}" for row in range(120)]}, independent_unit_ids="plot")
    with pytest.warns(UserWarning, match="nobody could check"):
        made = _conformal.calibrate_pipeline(model, plots, coverages=0.8)
    assert made["options"]["unit"] == "independent_unit_ids"
    errors = np.abs(y - Ridge(alpha=1.0).fit(*data["train"]).predict(x)).reshape(20, 6).max(axis=1)
    np.testing.assert_allclose(made["calibrators"][0]["[]"]["radii"][0]["value"], radius(errors, 0.8), rtol=0, atol=1e-9)

    # A dataset with the training rows says which units have trained the model: one new scan of a known leaf.
    x, y = np.concatenate([data["train"][0], x]), np.concatenate([data["train"][1], y])
    names = known["dataset"]["sample_ids"] + names
    for leaf, overlap in (("leaf0", "none"), ("old0", "1 of 40")):
        leaves = [*(f"old{row}" for row in range(30)), *[leaf] * 3, *data["leaf"][3:]]
        whole = declared(names, x, y, metadata={"leaf": leaves})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            made = _conformal.calibrate_pipeline(model, whole, coverages=0.8, selector={"sample": names[30:]})
        assert overlap in made["training_overlap"], made["training_overlap"]


def test_one_partition_calibrates(data):
    (x, y), (more, truth) = data["train"], data["calibration"]
    whole = record("t", np.vstack([x, more[::3]]), np.concatenate([y, truth[::3]]))
    whole["dataset"]["partitions"]["values"] = ["train"] * 30 + ["test"] * 40
    result = _native_pipeline.run_pipeline(whole, [{"model": NATIVE}])
    calibration = _conformal.calibrate_pipeline(result, whole, selector={"partition": "test"})
    assert (calibration["guarantee"], len(calibration["sample_ids"])) == ("active", 40)
    errors = np.abs(truth[::3] - Ridge(alpha=1.0).fit(x, y).predict(more[::3]))
    found = calibration["calibrators"][0]["[]"]["radii"][0]["value"]
    np.testing.assert_allclose(found, radius(errors, 0.9), rtol=0, atol=1e-9)

    ids = whole["dataset"]["sample_ids"]
    whole["dataset"]["metadata"] = {"site": ["north"] * 30 + ["south"] * 40}
    for part, kept in [
        ({"site": "south"}, ids[30:]),
        ({"partition": ["test", "val"]}, ids[30:]),
        ({"sample": ids[30:50]}, ids[30:50]),
        ({"partition": "test", "sample": ids[20:50]}, ids[30:50]),
    ]:
        made = _conformal.calibrate_pipeline(result, whole, selector=part, coverages=0.8)
        assert (made["guarantee"], made["sample_ids"]) == ("active", kept)
        report = _robustness.pipeline_robustness(result, whole, [], selector=part)
        assert report["reference"]["metrics"][0]["n_samples"] == len(kept)
    for part, message in [({"partition": "val"}, "no row in the partition val. Its partitions are: test, train"),
                          ({"region": "north"}, "Unknown selector .*region")]:
        with pytest.raises(Exception, match=message):
            _robustness.pipeline_robustness(result, whole, [], selector=part)
    # Two scans of a sample `t60`, and the row `t60` of another one: the name is the one of the row.
    whole["origin_ids"] = [{"t30": "t60", "t31": "t60", "t60": "leaf"}.get(name, name) for name in ids]
    report = _robustness.pipeline_robustness(result, whole, [], selector={"sample": ["t60", "t61"]})
    assert report["reference"]["metrics"][0]["n_samples"] == 2


@pytest.mark.parametrize("step, host", [(NATIVE, None), (Ridge(alpha=1.0), _sklearn_host.SklearnHost())])
def test_a_file_holds_the_model_and_its_calibration(data, tmp_path, step, host):
    result = _native_pipeline.run_pipeline(record("t", *data["train"]), [{"model": step}], host=host)
    model = result.export(tmp_path / "model.n4a", ["model", "samples"])
    x, y = data["calibration"]
    one = record("c", x[::3], y[::3])
    calibration = _conformal.calibrate_pipeline(model, one, archive=tmp_path / "calibrated.n4a", host=host)
    assert calibration["training_overlap"] == "none"
    x, y = data["new"]
    new = record("n", x[::3], y[::3])
    # The file keeps the radii, and no name of a calibration sample.
    with pytest.warns(UserWarning, match="does not name its calibration samples, so nobody could check"):
        stored = _conformal._on_dataset(tmp_path / "calibrated.n4a", new, None, host, None, None)
    told = stored.pop("warnings")
    direct = _conformal._on_dataset(result, new, None, host, None, None, calibration=_conformal.calibrate_pipeline(result, one))
    assert (len(told), direct.pop("warnings")) == (1, [])
    assert stored == direct
    # Without a new file, the calibration names no model.
    made = _conformal.calibrate_pipeline(model, one, host=host)
    assert list(calibration["models"]) == ["model"] and made["models"] == {}
    assert made | {name: calibration[name] for name in ("models", "fingerprint")} == calibration
    # By default a file holds no name of the laboratory: the numbers are the same, and nobody could check the samples.
    alone = result.export(tmp_path / "alone.n4a")
    with pytest.warns(UserWarning, match="nobody could check"):
        made = _conformal.calibrate_pipeline(alone, one, host=host)
    assert (made["training_overlap"], made["calibrators"]) == ("not checked", calibration["calibrators"])


@pytest.mark.parametrize("names", [("a", "b"), (2, 5)])
def test_a_classifier_gives_sets(names):
    rng = np.random.default_rng(3)
    x = {part: rng.normal(size=(count, 3)) for part, count in (("t", 60), ("c", 50), ("n", 30))}
    y = {part: np.where(values @ WEIGHTS + rng.normal(size=len(values)) > 0, *names[::-1]).tolist() for part, values in x.items()}
    result = _native_pipeline.run_pipeline(record("t", x["t"], y["t"]), [{"model": LogisticRegression()}], host=_sklearn_host.SklearnHost())
    calibration = _conformal.calibrate_pipeline(result, record("c", x["c"], y["c"]), coverages=0.8)
    alone = LogisticRegression().fit(x["t"], y["t"])

    def mass(values):
        shares = alone.predict_proba(values)
        return np.array([[row[row > one].sum() for one in row] for row in shares])

    observed = (np.array(y["c"]) == names[1]).astype(int)
    assert calibration["options"]["classes"] == list(names)
    limit = radius(mass(x["c"])[np.arange(50), observed], 0.8)
    level = _conformal._on_dataset(result, record("n", x["n"], y["n"]), None, None, None, None, calibration=calibration)["results"][0]
    np.testing.assert_array_equal(level["sets"], mass(x["n"]) <= limit)


def test_refusals_say_what_to_change(data):
    result = _native_pipeline.run_pipeline(record("t", *data["train"]), [{"model": NATIVE}])
    x, y = data["calibration"]
    with pytest.raises(Exception, match="no metadata column plot; it has: leaf"):
        _conformal.calibrate_pipeline(result, record("c", x, y, leaf=data["leaf"]), unit="plot")
    with pytest.raises(Exception, match="no row in the partition test"):
        _conformal.calibrate_pipeline(result, record("c", x, y), selector={"partition": "test"})
    without = record("c", x, y)
    without["dataset"]["y"] = None
    with pytest.raises(Exception, match="needs the measured truth"):
        _conformal.calibrate_pipeline(result, without)

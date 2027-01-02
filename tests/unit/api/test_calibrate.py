"""`nirs4all.calibrate` reads labelled rows, predicts them, and gives the predictions to Core.

Core tests the quantiles, the units, the groups, several targets, the classes, and the coverage by simulation
(`bindings/rust/nirs4all/tests/conformal_rows.rs`, `bindings/python/tests/test_conformal_pipeline.py`).
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import nirs4all
from nirs4all.api.calibrate import PROFILE
from nirs4all.data.config import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.inputs import read_dataset
from tests._core_reads import interval, numbers, record_of

NEW = [f"new{at}" for at in range(20)]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    X = np.cumsum(rng.normal(size=(80, 12)), axis=1)
    return X, X[:, 2] - 0.5 * X[:, 9] + 0.2 * rng.normal(size=80)


def radius(errors, coverage):
    """The order statistic of rank ceil((n + 1) * coverage)."""
    return np.sort(np.abs(errors))[int(np.ceil((len(errors) + 1) * coverage - 1e-9)) - 1]


def limits(prediction, coverage):
    return tuple(interval(prediction, coverage))


def spectro(X, y, partitions, **columns):
    dataset, start = SpectroDataset("rows"), 0
    for partition, count in partitions.items():
        dataset.add_samples(X[start:start + count], {"partition": partition})
        start += count
    dataset.add_targets(y[:start])
    if columns:
        dataset.add_metadata(np.column_stack([np.asarray(values, dtype=object) for values in columns.values()]), headers=list(columns))
    return dataset


def test_an_estimator_gives_the_intervals_and_their_coverage(data):
    X, y = data
    model = Ridge().fit(X[:30], y[:30])
    calibration = nirs4all.calibrate(model, (X[30:60], y[30:60], [f"held{at}" for at in range(30)]), coverages=[0.9, 0.8], training_ids=["other"])
    assert (calibration["guarantee"], calibration["training_overlap"]) == ("active", "none")
    points = model.predict(X[60:])
    prediction = nirs4all.predict_calibrated(calibration, nirs4all.predictions(points, NEW))
    assert list(prediction.sample_ids) == NEW and sorted(set(prediction.intervals["coverage"])) == [0.8, 0.9]
    metrics = {result["coverage"]: result for result in nirs4all.conformal_metrics(prediction, y[60:])}
    for coverage in (0.8, 0.9):
        half = radius(y[30:60] - model.predict(X[30:60]), coverage)
        np.testing.assert_allclose(limits(prediction, coverage), (points - half, points + half))
        assert metrics[coverage]["unit_coverage"] == np.mean(np.abs(points - y[60:]) <= half)
        assert metrics[coverage]["row_metrics"]["mean_width"] == pytest.approx(2 * half)
    np.testing.assert_allclose(prediction.table()["upper.0.9"], limits(prediction, 0.9)[1])


def test_a_model_with_two_targets(data):
    X, y = data
    targets = np.column_stack([y, 2 * y + X[:, 0]])
    model = PLSRegression(3).fit(X[:30], targets[:30])
    errors, points = np.abs(targets[30:60] - model.predict(X[30:60])), model.predict(X[60:])
    alone = nirs4all.predict_calibrated(nirs4all.calibrate(model, (X[30:60], targets[30:60]), training_ids=()), nirs4all.predictions(points, NEW))
    half = np.array([radius(errors[:, target], 0.9) for target in (0, 1)])
    np.testing.assert_allclose(limits(alone, 0.9), (points - half, points + half))
    together = nirs4all.calibrate(model, (X[30:60], targets[30:60]), multi_target_policy="joint_max", training_ids=())
    half = radius(errors.max(axis=1), 0.9)
    np.testing.assert_allclose(limits(nirs4all.predict_calibrated(together, nirs4all.predictions(points, NEW)), 0.9), (points - half, points + half))


def test_a_run_and_its_file_on_a_dataset_with_repeated_scans(data, tmp_path):
    X, y = data
    berries = [f"berry{at // 2}" for at in range(60)]
    dataset = spectro(X, y, {"train": 30, "test": 30}, berry=berries)
    dataset.set_repetition("berry")
    with nirs4all.run([KFold(3), Ridge()], dataset, verbose=0, workspace_path=tmp_path / "ws") as result:
        path = result.export(tmp_path / "model.n4a", contents="results")
        alone = result.export(tmp_path / "alone.n4a")
        errors = np.abs(np.ravel(numbers(nirs4all.predict(result, X[30:60]).predicted)) - y[30:60])
        selector = {"partition": "test"}
        from_run = nirs4all.calibrate(result, dataset, selector=selector, coverages=0.8)
        from_file = nirs4all.calibrate(path, dataset, selector=selector, coverages=0.8, archive=tmp_path / "calibrated.n4a")
        # Without the results, the file names none of the rows that trained its model.
        with pytest.warns(UserWarning, match="nobody could check"):
            assert nirs4all.calibrate(alone, dataset, selector=selector, coverages=0.8)["training_overlap"] == "not checked"
        units = [f"new berry{at}" for at in range(20)]
        new = nirs4all.predict(tmp_path / "calibrated.n4a", {"X": X[60:], "sample_ids": NEW, "metadata": {"berry": units}})
        points = np.ravel(numbers(new.predicted))
    # One score for each berry, the larger error of its two scans.
    half = radius(errors.reshape(-1, 2).max(axis=1), 0.8)
    assert from_run["options"]["unit"] == "berry" and len(from_run["calibrators"][0]["[]"]["scores"]) == 15
    assert (from_run["training_overlap"], from_file["training_overlap"]) == ("none", "none")
    for calibration in (from_run, from_file, tmp_path / "calibrated.n4a"):
        prediction = nirs4all.predict_calibrated(calibration, new)
        np.testing.assert_allclose(limits(prediction, 0.8), (points - half, points + half), rtol=1e-6)
        assert nirs4all.conformal_metrics(prediction, y[60:])[0]["n_units"] == 20


def test_a_berry_is_covered_when_each_of_its_scans_is(data):
    X, y = data
    berries = [f"berry{at // 2}" for at in range(80)]
    dataset = spectro(X, y, {"train": 30, "test": 50}, berry=berries)
    dataset.set_repetition("berry")
    result = nirs4all.run([KFold(3), Ridge()], dataset, verbose=0, save_artifacts=False)
    points = Ridge().fit(X[:30], y[:30]).predict(X)
    calibration = nirs4all.calibrate(result, {"X": X[30:50], "y": y[30:50], "sample_ids": berries[30:50], "metadata": {"berry": berries[30:50]}}, coverages=0.5)
    half = radius(np.abs(points - y)[30:50].reshape(-1, 2).max(axis=1), 0.5)
    new = nirs4all.predict(result, {"X": X[50:], "sample_ids": berries[50:], "metadata": {"berry": berries[50:]}})
    [metrics] = nirs4all.conformal_metrics(nirs4all.predict_calibrated(calibration, new), y[50:])
    inside = (np.abs(points - y)[50:] <= half).reshape(-1, 2)
    assert 0 < inside.all(axis=1).sum() < inside.any(axis=1).sum()
    assert (metrics["n_units"], metrics["n_covered_units"]) == (15, inside.all(axis=1).sum())
    assert (metrics["row_metrics"]["n_samples"], metrics["row_metrics"]["n_covered"]) == (30, inside.sum())


def test_groups_have_their_own_intervals(data):
    X, y = data
    model = Ridge().fit(X[:30], y[:30])
    site = np.where(np.arange(30) < 12, "north", "south")
    calibration = nirs4all.calibrate(model, {"X": X[30:60], "y": y[30:60], "metadata": {"site": site}}, coverages=0.8, group_by="site", training_ids=())
    points, errors = model.predict(X[60:62]), y[30:60] - model.predict(X[30:60])
    prediction = nirs4all.predict_calibrated(calibration, nirs4all.predictions(points, NEW[:2], metadata={"site": ["south", "north"]}))
    half = np.array([radius(errors[site == name], 0.8) for name in ("south", "north")])
    np.testing.assert_allclose(limits(prediction, 0.8), (points - half, points + half))
    # The groups that gave the intervals count: with an error of 0 and an infinite one, one row is covered.
    [result] = nirs4all.conformal_metrics(prediction, points + [0, 1e9])
    assert {name: group["unit_coverage"] for name, group in result["groups"].items()} == {'["south"]': 1.0, '["north"]': 0.0}
    with pytest.raises(ValueError, match="west"):
        nirs4all.predict_calibrated(calibration, nirs4all.predictions(points, NEW[:2], metadata={"site": ["south", "west"]}))


class ByPlace(ClassifierMixin, BaseEstimator):
    """A classifier whose labels need the plot and the site of each row, and its probabilities the site and the name."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X, groups=None, metadata=None):
        assert list(groups) == [f"plot{row['row']}" for row in metadata]
        return np.array([int(row["site"] == "south") for row in metadata])

    def predict_proba(self, X, metadata=None, sample_ids=None):
        assert sample_ids == [f"new{row['row']}" for row in metadata]
        south = np.array([float(row["site"] == "south") for row in metadata])
        return np.column_stack([1 - south, south])


@pytest.mark.parametrize("model", [ByPlace(), make_pipeline(FunctionTransformer(), ByPlace())], ids=["model", "pipeline"])
def test_the_labels_and_the_probabilities_read_the_same_rows(data, model):
    site = ["south", "north"] * 10
    rows = {"X": data[0][:20], "y": [1, 0] * 10, "sample_ids": NEW, "groups": [f"plot{at}" for at in range(20)], "metadata": {"site": site, "row": list(range(20))}}
    model.fit(rows["X"], rows["y"])
    made = nirs4all.calibrate(model, rows, training_ids=[])
    assert made["options"]["classes"] == [0, 1]
    assert made["calibrators"][0]["[]"]["scores"] == [0] * 20
    assert nirs4all.robustness(model, rows)["reference"]["metrics"][0]["metrics"]["accuracy"] == 1


def test_a_result_of_core_is_calibrated_by_core(data):
    X, y = data
    training = {"X": X[:30], "y": y[:30], "sample_ids": [f"t{at}" for at in range(30)]}
    result = nirs4all.run([Ridge()], training, save_artifacts=False, verbose=0)
    for unnamed, selector in (((X[30:60], y[30:60]), None), (spectro(X, y, {"test": 90}), {"partition": "test"})):
        with pytest.warns(UserWarning, match="nobody could check"):
            assert nirs4all.calibrate(result, unnamed, selector=selector, coverages=0.8)["training_overlap"] == "not checked"
    calibration = nirs4all.calibrate(result, (X[30:60], y[30:60], [f"cal{at}" for at in range(30)]), coverages=0.8)
    model = Ridge().fit(X[:30], y[:30])
    prediction = nirs4all.predict_calibrated(calibration, nirs4all.predictions(model.predict(X[60:]), NEW))
    half = radius(y[30:60] - model.predict(X[30:60]), 0.8)
    np.testing.assert_allclose(limits(prediction, 0.8)[1], model.predict(X[60:]) + half)
    assert calibration["training_overlap"] == "none"
    with pytest.warns(UserWarning, match="calibration samples .*(trained|train)"):
        assert nirs4all.calibrate(result, training, coverages=0.8)["guarantee"] == "invalidated"


def test_a_training_unit_in_the_calibration_rows_invalidates_the_guarantee(data, tmp_path):
    X, y = data
    plots = [f"plot{at % 40}" for at in range(60)]
    dataset = spectro(X, y, {"train": 30, "test": 30}, plot=plots)
    with nirs4all.run([KFold(3), Ridge()], dataset, verbose=0, workspace_path=tmp_path) as result:
        with pytest.warns(UserWarning, match="20 of 30 calibration samples"):
            calibration = nirs4all.calibrate(result, dataset, selector={"partition": "test"}, coverages=0.8, unit="plot")
    assert calibration["guarantee"] == "invalidated"


def test_the_rows_of_a_run_without_names_are_found_in_its_dataset_alone(data, tmp_path):
    X, y = data
    rows = lambda X, y: (X[:20], y[:20])  # noqa: E731
    with nirs4all.run([KFold(3), Ridge()], (X[:30], y[:30]), verbose=0, workspace_path=tmp_path) as result:
        with pytest.warns(UserWarning, match="nobody could check whether the calibration samples trained this model"):
            calibration = nirs4all.calibrate(result, rows(X[:30], y[:30]), coverages=0.8)
        assert calibration["training_overlap"] == "not checked"
        assert nirs4all.robustness(result, rows(X[:30], y[:30]))["reference"]["trained_samples"] is None
        with pytest.warns(UserWarning, match="30 of 30 calibration samples were used to train"):
            assert nirs4all.calibrate(result, (X[:30], y[:30]), coverages=0.8)["guarantee"] == "invalidated"
        with pytest.raises(ValueError, match="give exactly one dataset"):
            nirs4all.calibrate(result, DatasetConfigs([{"train_x": X, "train_y": y}] * 2))
        new = nirs4all.predict(result, X[60:])
    # The number of a new row is not the one of a calibration row.
    prediction = nirs4all.predict_calibrated(calibration, new)
    assert len(limits(prediction, 0.8)[0]) == 20


def test_a_prediction_of_the_calibration_rows_is_refused_with_and_without_names(data):
    X, y = data
    result = nirs4all.run([KFold(3), Ridge()], {"X": X[:30], "y": y[:30], "sample_ids": [f"train{at}" for at in range(30)]}, verbose=0, save_artifacts=False)
    rows = lambda part, **names: record_of({"X": X[part], "y": y[part], **names})  # noqa: E731
    held, other = slice(30, 50), slice(50, 70)
    numbers = {"sample_ids": [f"s{at}" for at in range(20)]}
    for given in ({}, numbers):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            calibration = nirs4all.calibrate(result, rows(held, **given), coverages=0.8)
        same = nirs4all.predict(result, rows(held, **given))
        with pytest.raises(ValueError, match="20 samples or units were used to calibrate"):
            nirs4all.predict_calibrated(calibration, same)
        # A number that nobody gave is no declared name.
        prediction = nirs4all.predict_calibrated(calibration, nirs4all.predict(result, rows(other)))
        half = radius(y[held] - same.predicted, 0.8)
        np.testing.assert_allclose(interval(prediction, 0.8).upper, prediction.predicted + half)
        assert nirs4all.conformal_metrics(prediction, y[other])[0]["unit_coverage"] == np.mean(np.abs(prediction.predicted - y[other]) <= half)


def test_a_transferred_model_knows_the_calibration_rows_that_nobody_named(data):
    X, y = data
    result = nirs4all.run([KFold(3), StandardScaler(), Ridge()], (X[:30], y[:30]), verbose=0, save_artifacts=False)
    moved = nirs4all.retrain(result, (X[:30], y[:30] + 1), mode="transfer", new_model=Ridge())
    held, other = spectro(X[30:50], y[30:50], {"test": 20}), spectro(X[50:70], y[50:70], {"test": 20})
    with pytest.warns(UserWarning, match="nobody could check"):
        calibration = nirs4all.calibrate(moved, held, coverages=0.8)
    with pytest.raises(ValueError, match="20 samples or units were used to calibrate"):
        nirs4all.predict_calibrated(calibration, nirs4all.predict(moved, held))
    assert len(nirs4all.predict_calibrated(calibration, nirs4all.predict(moved, other)).intervals) == 20


def test_a_transferred_file_recognizes_calibration_arrays_in_a_dataset(data, tmp_path):
    X, y = data
    training, held = (X[:30], y[:30]), (X[30:50], y[30:50])
    result = nirs4all.run([KFold(3), Ridge()], training, verbose=0, save_artifacts=False)
    path = nirs4all.retrain(result, training, mode="transfer").export(tmp_path / "transfer.n4a")
    with pytest.warns(UserWarning, match="nobody could check"):
        calibration = nirs4all.calibrate(path, held, coverages=0.8)
    with pytest.raises(ValueError, match="20 samples or units were used to calibrate"):
        nirs4all.predict_calibrated(calibration, nirs4all.predict(path, read_dataset(held)))


class _Counting(Ridge):
    """A Ridge that keeps the number of rows of each prediction."""

    asked: list[int] = []

    def predict(self, X):
        self.asked.append(len(X))
        return super().predict(X)


def test_an_estimator_calibrates_only_the_selected_arrays(data):
    X, y = data
    model = _Counting().fit(X[:30], y[:30])
    metadata = {"part": ["other", "cal"] * 10}
    rows = {"X": X[30:50], "y": y[30:50], "sample_ids": NEW, "metadata": metadata}
    for given in (rows, (X[30:50], y[30:50], NEW, metadata)):
        _Counting.asked.clear()
        calibration = nirs4all.calibrate(model, given, selector={"part": "cal"}, coverages=0.8, training_ids=["other"])
        assert _Counting.asked == [10]
        assert calibration["sample_ids"] == NEW[1::2]
    with pytest.raises(ValueError, match="no row in the partition"):
        nirs4all.calibrate(model, (X, y), selector={"partition": "test"})
    split = (X, y, {"train": 60, "test": slice(60, None)})
    calibration = nirs4all.calibrate(model, split, selector={"partition": "test"}, training_ids=())
    assert calibration["sample_ids"][0] == "s60"
    # A user can give another sample the name of this row number.
    nirs4all.predict_calibrated(calibration, nirs4all.predictions([1.0], ["s60"]))


def test_selected_scans_keep_the_names_given_to_an_estimator(data):
    X, y = data
    names = [f"leaf{at // 2}" for at in range(20)]
    rows = (X[30:50].tolist(), y[30:50].tolist(), names, {"part": ["cal"] * 10 + ["other"] * 10})
    model = Ridge().fit(X[:30], y[:30])
    with pytest.warns(UserWarning, match="1 of 5 calibration samples"):
        calibration = nirs4all.calibrate(model, rows, selector={"part": "cal"}, coverages=0.8, training_ids=["leaf2"])
    assert calibration["sample_ids"] == names[:10:2]
    report = nirs4all.robustness(model, rows, selector={"part": "cal"}, training_ids=["leaf2"])
    assert report["reference"]["trained_samples"] == 1


def test_a_transferred_model_predicts_the_selected_rows_alone_and_knows_their_places(data):
    X, y = data
    result = nirs4all.run([KFold(3), Ridge()], (X[:30], y[:30]), verbose=0, save_artifacts=False)
    moved = nirs4all.retrain(result, (X[:30], y[:30] + 1), mode="transfer", new_model=_Counting())
    held = spectro(X[30:60], y[30:60], {"train": 10, "test": 20})
    _Counting.asked.clear()
    with pytest.warns(UserWarning, match="nobody could check"):
        calibration = nirs4all.calibrate(moved, held, selector={"partition": "test"}, coverages=0.8)
    assert _Counting.asked == [20]
    assert calibration["sample_ids"][0] == "s10"
    # The numbers of the selected rows are those of the whole dataset.
    with pytest.raises(ValueError, match="20 samples or units were used to calibrate: s10, s11"):
        nirs4all.predict_calibrated(calibration, nirs4all.predict(moved, held))


def test_names_given_to_the_prediction_are_names(data):
    X, y = data
    result = nirs4all.run([KFold(3), Ridge()], {"X": X[:30], "y": y[:30], "sample_ids": [f"train{at}" for at in range(30)]}, verbose=0, save_artifacts=False)
    names = [f"predict:{at + 1}" for at in range(20)]
    calibration = nirs4all.calibrate(result, {"X": X[30:50], "y": y[30:50], "sample_ids": names}, coverages=0.8)
    with pytest.raises(ValueError, match="20 samples or units were used to calibrate"):
        nirs4all.predict_calibrated(calibration, nirs4all.predict(result, X[30:50], sample_ids=names))
    assert list(nirs4all.predict_calibrated(calibration, nirs4all.predict(result, X[30:50], sample_ids=NEW)).sample_ids) == NEW


def test_a_calibrated_prediction_in_a_workspace(data, tmp_path):
    X, y = data
    model = Ridge().fit(X[:30], y[:30])
    calibration = nirs4all.calibrate(model, (X[30:60], y[30:60]), coverages=[0.99, 0.8], small_sample_policy="unbounded", training_ids=())
    key = nirs4all.save_workspace_calibrated_result(tmp_path / "a", calibration, name="oven", conformal_id="oven-1")
    assert nirs4all.load_workspace_calibrated_result(tmp_path / "a", key) == calibration
    prediction = nirs4all.predict_calibrated(calibration, nirs4all.predictions(model.predict(X[60:]), NEW))
    assert np.isinf(limits(prediction, 0.99)).all()
    stored = nirs4all.predict_calibrated(nirs4all.load_workspace_calibrated_result(tmp_path / "a", key), nirs4all.predictions(model.predict(X[60:]), NEW))
    np.testing.assert_array_equal(limits(stored, 0.8), limits(prediction, 0.8))
    assert set(stored.intervals["guarantee"]) == {"active"}
    assert nirs4all.conformal_metrics(stored, y[60:])[0]["n_units"] == 20
    with pytest.raises(RuntimeError, match="invalid_record_id"):
        nirs4all.save_workspace_calibrated_result(tmp_path / "a", calibration, conformal_id="")

    # Without an ID, the key is a new one. The record keeps the name and the metadata.
    metadata = {"site": "north", "rules": {"limits": [1, 2.5, None]}}
    other = nirs4all.save_workspace_calibrated_result(tmp_path / "a", calibration, name="dryer", metadata=metadata)
    assert other and other != key
    assert nirs4all.load_workspace_calibrated_result(tmp_path / "a", other) == calibration
    with nirs4all.open_workspace(tmp_path / "a") as workspace:
        stored = json.loads(workspace.record(PROFILE, other)["payload_json"])
    assert (stored["name"], stored["metadata"]) == ("dryer", metadata)


def test_a_column_and_a_vector_of_targets_have_the_same_coverage():
    """Half width 1 from three errors: a value inside, one below and one above."""
    calibration = nirs4all.calibrate_predictions([1.0, 1.0, 2.0], np.zeros(3), list("abc"), coverages=0.5)
    points, truth = np.array([10.0, 20.0, 30.0]), np.array([10.5, 18.0, 32.0])
    for predicted in (points, points[:, None]):
        prediction = nirs4all.predict_calibrated(calibration, nirs4all.predictions(predicted, list("xyz")))
        np.testing.assert_array_equal(limits(prediction, 0.5), ([9, 19, 29], [11, 21, 31]))
        for observed in (truth, truth[:, None], dict(zip("zyx", truth[::-1], strict=True))):
            [metrics] = nirs4all.conformal_metrics(prediction, observed)
            assert (metrics["n_units"], metrics["unit_coverage"]) == (3, pytest.approx(1 / 3))
    with pytest.raises(ValueError, match="no measured value is one of"):
        nirs4all.conformal_metrics(prediction, np.c_[truth, truth])
    with pytest.raises(ValueError, match="2 measured values for 3 predicted rows"):
        nirs4all.conformal_metrics(prediction, truth[:2])


def test_two_names_for_one_row_are_refused(data):
    """With the other name, a row that trained the model would pass as a new one."""
    X, y = data
    model = Ridge().fit(X[:30], y[:30])
    rows = {"X": X[:4], "y": y[:4], "sample_ids": list("wxyz"), "metadata": {"sample_id": list("abcd")}}
    with pytest.raises(ValueError, match="sample_ids and the metadata column sample_id give other names"):
        nirs4all.calibrate(model, rows, coverages=0.5, training_ids=list("abcd"))
    with pytest.warns(UserWarning, match="4 of 4 calibration samples"):
        nirs4all.calibrate(model, rows | {"sample_ids": list("abcd")}, coverages=0.5, training_ids=list("abcd"))

    calibration = nirs4all.calibrate(model, (X[30:60], y[30:60], [f"c{at}" for at in range(30)]), training_ids=())
    with pytest.raises(ValueError, match="2 samples or units were used to calibrate: c1, c2"):
        nirs4all.predict_calibrated(calibration, nirs4all.predictions([1.0, 2.0], ["c1", "c2"]))
    with pytest.raises(ValueError, match='" c1 " has spaces around it'):
        nirs4all.predict_calibrated(calibration, nirs4all.predictions([1.0], [" c1 "]))


def test_an_estimator_that_names_its_rows_keeps_their_order(data):
    X, y = data
    model = Ridge().fit(X[:30], y[:30])

    class Labelled:
        order = 1

        def predict(self, X, sample_ids):
            return nirs4all.predictions(model.predict(X)[::self.order], sample_ids=sample_ids[::self.order])

    rows, estimator = (X[30:60], y[30:60], [f"c{at}" for at in range(30)]), Labelled()
    assert nirs4all.calibrate(estimator, rows, training_ids=()) == nirs4all.calibrate(model, rows, training_ids=())
    estimator.order = -1
    with pytest.raises(ValueError, match="other sample_ids than the rows, or another order"):
        nirs4all.calibrate(estimator, rows, training_ids=())
    with pytest.raises(ValueError, match="not 5 values"):
        nirs4all.calibrate(model, (*rows, {}, "extra"), training_ids=())


def test_a_stack_that_cannot_bring_the_names_is_refused_for_given_names_only(data):
    X, y = data

    class Named(Ridge):
        def predict(self, X, sample_ids=None):
            assert sample_ids is None
            return super().predict(X)

    stack, plain = (StackingRegressor([("a", model)], Ridge(), cv=2).fit(X[:30], y[:30]) for model in (Named(), Ridge()))
    rows = (X[30:60], y[30:60])
    for given in (rows, spectro(*rows, {"test": 30})):
        assert nirs4all.calibrate(stack, given, training_ids=()) == nirs4all.calibrate(plain, given, training_ids=())
    with pytest.raises(ValueError, match="`Named` reads `sample_ids` in its `predict`, and `StackingRegressor` does not"):
        nirs4all.calibrate(stack, (*rows, [f"c{at}" for at in range(30)]), training_ids=())


def test_the_metadata_of_the_user_does_not_change_the_guarantee(data):
    X, y = data
    model = Ridge().fit(X[:30], y[:30])
    calibration = nirs4all.calibrate(model, (X[30:60], y[30:60]), training_ids=())
    mine = {"calibration": ["mine"] * 20, "guarantee": ["mine"] * 20, "oven": [3] * 20}
    given = nirs4all.predictions(model.predict(X[60:]), sample_ids=NEW, metadata=mine)
    prediction = nirs4all.predict_calibrated(calibration, given)
    assert set(prediction.metadata["oven"]) == {3} and set(prediction.metadata["guarantee"]) == {"mine"}
    assert set(prediction.intervals["guarantee"]) == {"active"} and set(prediction.intervals["coverage"]) == {0.9}
    assert len(given.intervals) == 0
    alone = nirs4all.predict_calibrated(calibration, nirs4all.predictions(model.predict(X[60:]), NEW))
    np.testing.assert_array_equal(limits(prediction, 0.9), limits(alone, 0.9))
    assert nirs4all.conformal_metrics(prediction, y[60:])[0]["coverage"] == 0.9


def test_refusals_name_what_to_give(data):
    X, y = data
    model = Ridge().fit(X[:30], y[:30])
    calibration = nirs4all.calibrate(model, {"X": X[30:60], "y": y[30:60], "sample_ids": [f"cal{at}" for at in range(30)]}, training_ids=())
    with pytest.raises(ValueError, match="1 samples or units were used to calibrate: cal3"):
        nirs4all.predict_calibrated(calibration, nirs4all.predictions([1.0], ["cal3"]))
    with pytest.raises(TypeError, match="Give the values of another program with"):
        nirs4all.predict_calibrated(calibration, [1.0])
    prediction = nirs4all.predict_calibrated(calibration, nirs4all.predictions([1.0, 2.0], ["b", "a"]))
    with pytest.raises(ValueError, match="no measured value has the name of a predicted sample"):
        nirs4all.conformal_metrics(prediction, {"c": 1.0, "d": 2.0})
    with pytest.raises(ValueError, match="this prediction has no calibration"):
        nirs4all.conformal_metrics(nirs4all.predictions(np.zeros(2)), [1.0, 2.0])
    with pytest.raises(ValueError, match="no metadata column plot; it has: site"):
        nirs4all.calibrate(model, {"X": X, "y": y, "metadata": {"site": y}}, unit="plot")
    with pytest.raises(ValueError, match="no row in the partition val. Its partitions are: test, train"):
        nirs4all.calibrate(model, spectro(X, y, {"train": 40, "test": 40}), selector={"partition": "val"})
    classifier = RidgeClassifier().fit(X, y > 0)
    with pytest.raises(ValueError, match="no class probabilities"):
        nirs4all.calibrate(classifier, (X, y > 0))
    for points in (np.array([True, False]), np.array(["1.2", "3"])):
        with pytest.raises(ValueError, match="need predictions that are numbers"):
            nirs4all.predict_calibrated(calibration, nirs4all.predictions(points, ["a", "b"]))


def test_only_selected_rows_reach_the_run_its_row_session_and_file(data, tmp_path):
    X, y = data
    held = spectro(X[30:60], y[30:60], {"train": 10, "test": 20})
    with nirs4all.session([KFold(3), _Counting()], verbose=0, save_artifacts=False) as session:
        result = session.run((X[:30], y[:30]))
        path = result.export(tmp_path / "model.n4a")
        for model in (result, result.best, session, path):
            _Counting.asked.clear()
            with pytest.warns(UserWarning, match="nobody could check"):
                nirs4all.calibrate(model, held, selector={"partition": "test"}, coverages=0.8)
            nirs4all.robustness(model, held, selector={"partition": "test"}, scenarios=[{"kind": "spectral_offset", "severity": 1}])
            assert _Counting.asked == [20, 20, 20]


def test_probabilities_of_a_fitted_classifier(data):
    X, y = data
    model = LogisticRegression().fit(X[:30], y[:30] > 0)
    held = X[30:50], y[30:50] > 0, NEW
    made = nirs4all.calibrate(model, held, training_ids=[])
    numbered = nirs4all.calibrate(model, held[:2], training_ids=["s0"])
    assert (made["training_overlap"], numbered["training_overlap"]) == ("none", "not checked")  # Rows without a name.
    assert nirs4all.robustness(model, held, training_ids=["s0"])["reference"]["trained_samples"] == 0
    probabilities = model.predict_proba(held[0])
    truth = probabilities[np.arange(20), held[1].astype(int)]
    expected = np.where(probabilities > truth[:, None], probabilities, 0).sum(axis=1)
    np.testing.assert_allclose(sorted(made["calibrators"][0]["[]"]["scores"]), sorted(expected))

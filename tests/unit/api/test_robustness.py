"""`nirs4all.robustness` reads labelled rows, predicts them, and gives the predictions to Core.

Core tests the changes, the metrics, the calibration and the three modes
(`bindings/python/tests/test_pipeline_robustness.py`).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, RidgeClassifier
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.api.core_run import record_of
from nirs4all.data.dataset import SpectroDataset
from nirs4all import open_workspace


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(3)
    X = np.cumsum(rng.normal(size=(60, 12)), axis=1)
    y = X[:, 2] - 0.5 * X[:, 9] + 0.2 * rng.normal(size=60)
    return X, y


def rmse(truth, points):
    return np.sqrt(np.mean((np.ravel(points) - truth) ** 2))


def score(case, name="rmse", target=0):
    return case["metrics"][target]["metrics"][name]


OFFSET = {"kind": "spectral_offset", "severity": 0.5}


def test_an_estimator_on_changed_rows_with_slices_and_intervals(data):
    X, y = data
    model = Ridge().fit(X[:30], y[:30])
    site = np.where(np.arange(15) < 6, "north", "south")
    report = nirs4all.robustness(
        model, {"X": X[45:], "y": y[45:], "metadata": {"site": site}}, scenarios=[OFFSET], slice_by="site", mode="matched_recalibration",
        calibration={"data": (X[30:45], y[30:45]), "coverages": 0.8}, training_ids=["other"])
    for case, change in ((report["reference"], 0.0), (report["scenarios"][0], 0.5)):
        points = model.predict(X[45:] + change)
        assert score(case) == pytest.approx(rmse(y[45:], points))
        assert [score(part) for part in case["slices"]] == [pytest.approx(rmse(y[45:][site == name], points[site == name])) for name in ("north", "south")]
        limit = np.sort(np.abs(y[30:45] - model.predict(X[30:45] + change)))[12]
        [level] = case["conformal"]["results"]
        assert level["n_covered_units"] == np.sum(np.abs(points - y[45:]) <= limit)
        assert case["conformal"]["guarantee"] == "active"
    table = nirs4all.robustness_rows(report)
    assert table["scenario"].tolist() == ["unchanged"] * 3 + ["spectral_offset:0.5"] * 3
    assert table["site"].tolist()[1:3] == ["north", "south"]
    assert table["rmse"][0] == score(report["reference"])


def test_an_estimator_scores_only_the_selected_arrays(data):
    X, y = data
    model = Ridge().fit(X[:30], y[:30])
    rows = {"X": X[30:], "y": y[30:], "metadata": {"site": ["north", "south"] * 15}}
    report = nirs4all.robustness(model, rows, selector={"site": "south"})
    assert score(report["reference"]) == pytest.approx(rmse(y[31::2], model.predict(X[31::2])))


def test_scenarios_share_the_seed_unless_they_set_their_own(data):
    X, y = data
    model = Ridge().fit(X[:30], y[:30])
    noise = {"kind": "spectral_noise", "severity": 0.1}
    rows = (X[30:], y[30:])
    drawn = nirs4all.robustness(model, rows, [noise], random_state=7)
    same = nirs4all.robustness(model, rows, [dict(noise, random_state=7)], random_state=8)
    assert drawn["scenarios"] == same["scenarios"]
    assert drawn["scenarios"][0]["scenario"]["random_state"] == 7


def test_a_model_with_two_targets(data):
    X, y = data
    targets = np.column_stack([y, 2 * y + X[:, 0]])
    model = PLSRegression(3).fit(X[:40], targets[:40])
    report = nirs4all.robustness(model, (X[40:], targets[40:]), scenarios=[OFFSET])
    for target in (0, 1):
        assert score(report["scenarios"][0], target=target) == pytest.approx(rmse(targets[40:, target], model.predict(X[40:] + 0.5)[:, target]))


def test_a_classifier_has_the_metrics_of_its_classes(data):
    X, y = data
    names = np.where(y > np.median(y), "ripe", "green")
    model = LogisticRegression(max_iter=1000).fit(X[:40], names[:40])
    report = nirs4all.robustness(model, (X[40:], names[40:]), scenarios=[OFFSET])
    assert score(report["scenarios"][0], "accuracy") == pytest.approx(np.mean(model.predict(X[40:] + 0.5) == names[40:]))


def test_calibration_and_robustness_exclude_training_copies():
    y = np.arange(10, dtype=float)
    x = y[:, None]
    model = LinearRegression().fit(x - 10, y - 10)
    data = SpectroDataset("leaves")
    data.add_samples(x)
    data.add_targets(y)
    data.augment_samples(x[8:] + 100, "raw", "shift", {"sample": [8, 9]})
    with pytest.warns(UserWarning, match="2 copies"):
        calibration = nirs4all.calibrate(model, data, coverages=0.8, training_ids=[])
    assert calibration["calibrators"][0]["[]"]["radii"][0]["value"] == pytest.approx(0)
    with pytest.warns(UserWarning, match="2 copies"):
        report = nirs4all.robustness(model, data, scenarios=[OFFSET], selector={"partition": "train"})
    assert report["reference"]["n_samples"] == report["scenarios"][0]["n_samples"] == 10
    assert score(report["reference"]) == pytest.approx(0)
    assert score(report["scenarios"][0]) == pytest.approx(0.5)


def test_negative_class_of_a_classifier_without_probabilities(tmp_path):
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([2, 2, 10, 10])
    with nirs4all.run([RidgeClassifier()], (x, y), verbose=0, workspace_path=tmp_path / "ws") as run:
        for model in (RidgeClassifier().fit(x, y), run):
            report = nirs4all.robustness(model, (x[:2], y[:2]))
            assert score(report["reference"], "specificity_binary") == 1


def test_a_run_result_and_its_file_on_a_dataset(data, tmp_path):
    X, y = data
    dataset = SpectroDataset("rows")
    headers = [str(1000 + 10 * at) for at in range(12)]
    for partition, rows in (("train", slice(0, 40)), ("test", slice(40, 60))):
        dataset.add_samples(X[rows], {"partition": partition}, headers=headers, header_unit="nm")
        dataset.add_targets(y[rows])
    with nirs4all.run([KFold(3), Ridge()], dataset, verbose=0, workspace_path=tmp_path / "ws") as result:
        path = result.export(tmp_path / "model.n4a")
        expected = np.ravel(nirs4all.predict(result, X[40:] + 0.5).y_pred)
        from_run = nirs4all.robustness(result, dataset, selector={"partition": "test"}, scenarios=[OFFSET])
        from_file = nirs4all.robustness(path, dataset, selector={"partition": "test"}, scenarios=[OFFSET])
        seen = nirs4all.robustness(result, dataset, selector={"partition": "train"})
        for report in (from_run, from_file):
            assert score(report["scenarios"][0]) == pytest.approx(rmse(y[40:], expected), rel=1e-5)
        assert from_run["reference"]["trained_samples"] == 0
        assert seen["reference"]["trained_samples"] == 40
        # Core chooses the rows of a partition, of a dataset and of its record.
        for rows in (dataset, record_of(dataset)):
            again = nirs4all.robustness(result, rows, selector={"partition": "test"})["reference"]
            assert again["metrics"][0]["n_samples"] == 20
            assert score(again) == score(from_run["reference"])
            assert nirs4all.calibrate(result, rows, selector={"partition": "test"}, coverages=0.8)["guarantee"] == "active"
            with pytest.raises(ValueError, match="no row in the partition val. Its partitions are: test, train"):
                nirs4all.robustness(result, rows, selector={"partition": "val"})
        with pytest.raises(ValueError, match="Unknown selector .*site"):
            nirs4all.robustness(result, record_of(dataset), selector={"site": "north"})


def test_the_name_of_a_row_selects_this_row_alone(data):
    """The sample of two training scans has the name of a test row."""
    X, y = data
    dataset = SpectroDataset("trees")
    dataset.add_samples(X, {"sample": [f"leaf{at}" for at in range(60)], "partition": ["train"] * 40 + ["test"] * 20})
    dataset.add_targets(y)
    dataset.add_metadata(np.array(["leaf40"] * 2 + [f"tree{at // 2}" for at in range(2, 60)]), headers=["tree"])
    dataset.set_repetition("tree")
    dataset.set_tag("late", list(dataset.index_column("sample")), [at >= 40 for at in range(60)])
    with nirs4all.run([KFold(3), Ridge()], dataset, verbose=0, random_state=0, save_artifacts=False) as result:
        for selector in ({"partition": "test"}, {"late": True}):
            reference = nirs4all.robustness(result, dataset, selector=selector)["reference"]
            assert reference["metrics"][0]["n_samples"] == 20
            assert score(reference) == pytest.approx(rmse(y[40:], nirs4all.predict(result, X[40:]).y_pred))


def test_a_result_of_core_is_fitted_again(data):
    import nirs4all_core as core

    X, y = data
    training, new = {"X": X[:40], "y": y[:40], "sample_ids": [f"t{at}" for at in range(40)]}, (X[40:], y[40:], [f"new{at}" for at in range(len(X) - 40)])
    result = core.run_pipeline(record_of(training), [{"model": Ridge()}], host=core.SklearnHost())
    scale = {"kind": "spectral_scale", "severity": 0.3}
    report = nirs4all.robustness(result, new, scenarios=[scale], mode="structural_refit", training=training)
    assert nirs4all.robustness(result, new[:2])["reference"]["trained_samples"] is None
    unnamed = nirs4all.robustness(result, new[:2], scenarios=[scale], mode="structural_refit", training=training)
    assert unnamed["scenarios"][0]["trained_samples"] is None
    again = Ridge().fit(1.3 * X[:40], y[:40])
    assert score(report["reference"]) == pytest.approx(rmse(y[40:], Ridge().fit(X[:40], y[:40]).predict(X[40:])))
    assert score(report["scenarios"][0]) == pytest.approx(rmse(y[40:], again.predict(1.3 * X[40:])))


def test_refusals_name_what_to_give(data):
    X, y = data
    model = Ridge().fit(X, y)
    with pytest.raises(ValueError, match="give the result of nirs4all_core.run_pipeline"):
        nirs4all.robustness(model, (X, y), mode="structural_refit", training=(X, y))
    with pytest.raises(ValueError, match="calibration needs `data`"):
        nirs4all.robustness(model, (X, y), calibration={"coverages": 0.8})
    with pytest.raises(ValueError, match="need their measured targets"):
        nirs4all.robustness(model, {"X": X})
    with pytest.raises(ValueError, match="accept X, y, sample_ids, groups and metadata, not weights"):
        nirs4all.robustness(model, {"X": X, "y": y, "weights": y})
    with pytest.raises(RuntimeError, match="unknown scenario kind prediction_bias"):
        nirs4all.robustness(model, (X, y), scenarios=[{"kind": "prediction_bias", "severity": 1.0}])


@pytest.mark.parametrize(("answer", "message"), [
    (lambda y, names: nirs4all.PredictResult(y[::-1], sample_ids=names[::-1]), "another order than the rows"),
    (lambda y, names: nirs4all.PredictResult(y[:1]), "1 predictions for 2 rows"),
    (lambda y, names: nirs4all.PredictResult(np.repeat(y, 2)), "4 predictions for 2 rows"),
])
def test_predictions_that_do_not_follow_the_rows_are_refused(answer, message):
    rows = {"X": np.array([[1.0], [2.0]]), "y": np.array([1.5, 2.5]), "sample_ids": ["berry-B", "berry-A"]}

    class Model:
        def predict(self, X, sample_ids):
            return answer(X[:, 0], sample_ids)

    with pytest.raises(ValueError, match=message):
        nirs4all.robustness(Model(), rows, scenarios=[OFFSET])


class ReadsTheNames(RegressorMixin, BaseEstimator):
    """Its prediction is the number in the name of the sample."""

    def fit(self, X, y):
        self.fitted_ = True
        return self

    def predict(self, X, sample_ids=None):
        return np.array([float(name.strip("p")) if name.startswith("p") else -1.0 for name in sample_ids or ["unnamed"] * len(X)])


def test_a_transferred_model_reads_the_names_of_the_changed_rows(data):
    X, y = data
    result = nirs4all.run([KFold(3), {"model": ReadsTheNames()}], data, save_artifacts=False, save_charts=False, verbose=0)
    model = nirs4all.retrain(result, data, mode="transfer")
    rows = {"X": X[:3], "y": np.array([10.0, 20.0, 30.0]), "sample_ids": ["p10", "p20", "p30"]}
    report = nirs4all.robustness(model, rows, scenarios=[OFFSET])
    assert nirs4all.robustness_rows(report)["rmse"].tolist() == [0.0, 0.0]


def test_a_retrain_without_its_final_model_is_refused(data):
    result = nirs4all.run([KFold(3), {"model": Ridge()}], data, save_artifacts=False, save_charts=False, verbose=0)
    with pytest.raises(ValueError, match="does not take the option `refit`"):
        nirs4all.retrain(result, data, refit=False)


def test_a_report_in_a_workspace(data, tmp_path, tmp_path_factory):
    X, y = data
    report = nirs4all.robustness(Ridge().fit(X[:30], y[:30]), (X[30:], y[30:]), scenarios=[OFFSET])
    key = nirs4all.save_workspace_robustness_report(tmp_path, report, name="offsets", robustness_id="first")
    assert key == "first"
    assert nirs4all.load_workspace_robustness_report(tmp_path, "first") == report
    with open_workspace(tmp_path) as workspace:
        [record] = workspace.records("nirs4all.python.robustness-result.v1")
    assert (record["record_id"], json.loads(record["payload_json"])["name"]) == ("first", "offsets")
    with pytest.raises(KeyError, match="has no record 'other'"):
        nirs4all.load_workspace_robustness_report(tmp_path, "other")

    # A calibration can have the same ID. A copy of the workspace has both.
    calibration = nirs4all.calibrate(Ridge().fit(X[:30], y[:30]), (X[30:], y[30:]), coverages=[0.8], training_ids=())
    assert nirs4all.save_workspace_calibrated_result(tmp_path, calibration, conformal_id="first") == "first"
    with open_workspace(tmp_path) as workspace:
        copy = workspace.backup(tmp_path_factory.mktemp("backup") / "copy")
    assert nirs4all.load_workspace_robustness_report(copy, "first") == report
    assert nirs4all.load_workspace_calibrated_result(copy, "first") == calibration

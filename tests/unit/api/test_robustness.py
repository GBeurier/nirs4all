"""`nirs4all.robustness` reads labelled rows, predicts them, and gives the predictions to Core.

Core tests the changes, the metrics, the calibration and the three modes
(`bindings/python/tests/test_pipeline_robustness.py`).
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.api.result import PredictResult
from nirs4all.data.dataset import SpectroDataset
from nirs4all.workspace._results import list_result_rows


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
        with pytest.raises(ValueError, match="No sample matches the selector .*partitions of this dataset are: test, train"):
            nirs4all.robustness(result, dataset, selector={"partition": "val"})


def test_a_result_of_core_is_fitted_again(data):
    import nirs4all_core as core

    from nirs4all.api._model_rows import labelled_rows

    X, y = data
    training, new = {"X": X[:40], "y": y[:40], "sample_ids": [f"t{at}" for at in range(40)]}, (X[40:], y[40:], [f"new{at}" for at in range(len(X) - 40)])
    result = core.run_pipeline(labelled_rows(training).record(), [{"model": Ridge()}], host=core.SklearnHost())
    scale = {"kind": "spectral_scale", "severity": 0.3}
    report = nirs4all.robustness(result, new, scenarios=[scale], mode="structural_refit", training=training)
    assert nirs4all.robustness(result, new[:2])["reference"]["trained_samples"] is None
    with pytest.raises(ValueError, match="structural_refit compares the samples of its rows: name them"):
        nirs4all.robustness(result, new[:2], mode="structural_refit", training=training)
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
    with pytest.raises(ValueError, match="accept X, y, sample_ids and metadata, not groups"):
        nirs4all.robustness(model, {"X": X, "y": y, "groups": y})
    with pytest.raises(RuntimeError, match="unknown scenario kind prediction_bias"):
        nirs4all.robustness(model, (X, y), scenarios=[{"kind": "prediction_bias", "severity": 1.0}])


def test_a_replay_that_changes_the_order_of_the_samples_is_refused(monkeypatch, tmp_path):
    labels = ["berry-B", "berry-A"]

    def permuted(**kwargs):
        assert kwargs["data"]["sample_ids"] == labels
        return PredictResult(y_pred=np.array([2.5, 1.5]), metadata={"sample_ids": labels[::-1]})

    monkeypatch.setattr(importlib.import_module("nirs4all.api.predict"), "predict", permuted)
    with pytest.raises(ValueError, match="sample_ids must match"):
        nirs4all.robustness(tmp_path / "model.n4a", {"X": [[1.0], [2.0]], "y": [1.0, 2.0], "sample_ids": labels})


def test_a_report_in_a_workspace(data, tmp_path):
    X, y = data
    report = nirs4all.robustness(Ridge().fit(X[:30], y[:30]), (X[30:], y[30:]), scenarios=[OFFSET])
    key = nirs4all.save_workspace_robustness_report(tmp_path, report, name="offsets", robustness_id="first")
    assert key == "first"
    assert nirs4all.load_workspace_robustness_report(tmp_path, "first") == report
    [row] = list_result_rows(tmp_path, "robustness", limit=-1, offset=0)
    assert (row["name"], row["mode"], row["scenario_count"]) == ("offsets", "clean_frozen", 1)
    assert nirs4all.load_workspace_robustness_report(tmp_path, row["result_fingerprint"]) == report
    with pytest.raises(KeyError, match="robustness report not found"):
        nirs4all.load_workspace_robustness_report(tmp_path, "other")
    with pytest.raises(ValueError, match="canonical"):
        nirs4all.save_workspace_robustness_report(tmp_path, report, robustness_id=" first")

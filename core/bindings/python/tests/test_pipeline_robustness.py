"""Robustness of the model of a recipe run. The changes, the fits, the metrics and the radii
are computed again with NumPy and scikit-learn."""
from __future__ import annotations

import os

from nirs4all_core import _conformal, _native_pipeline, _robustness, _sklearn_host
import numpy as np
import pytest

pytest.importorskip("nirs4all_core._native")
pytest.importorskip("sklearn")
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from test_conformal_pipeline import NATIVE, WEIGHTS, radius, record

pytestmark = pytest.mark.skipif(not os.environ.get("N4M_LIBRARY_PATH"), reason="needs the Methods library")

KINDS = {"spectral_offset": lambda x, s: x + s,
         "spectral_scale": lambda x, s: x * (1 + s),
         "spectral_slope": lambda x, s: x + np.linspace(-s / 2, s / 2, x.shape[1]),
         "spectral_shift": lambda x, s: np.array([np.interp(np.arange(x.shape[1]) - s, np.arange(x.shape[1]), row) for row in x])}


@pytest.fixture(scope="module")
def cohorts():
    rng = np.random.default_rng(11)

    def rows(count):
        x = rng.normal(size=(count, 3))
        return x, x @ WEIGHTS + 0.3 * rng.normal(size=count)
    return {"train": rows(40), "calibration": rows(30), "new": rows(24)}


def model(x, y):
    return Ridge(alpha=1.0).fit(x, y)


def check(metrics, truth, points):
    error = points - truth
    [target] = metrics
    expected = {"rmse": np.sqrt(np.mean(error**2)), "mae": np.mean(np.abs(error)), "bias": np.mean(error),
                "max_error": np.max(np.abs(error)), "r2": 1 - np.sum(error**2) / np.sum((truth - truth.mean())**2)}
    for name, value in expected.items():
        np.testing.assert_allclose(target["metrics"][name], value, rtol=1e-9, atol=1e-9, err_msg=name)


@pytest.mark.parametrize("step, host", [(NATIVE, None), (Ridge(alpha=1.0), _sklearn_host.SklearnHost())])
@pytest.mark.parametrize("mode", ["clean_frozen", "matched_recalibration", "structural_refit"])
def test_each_mode_against_numpy_and_sklearn(cohorts, step, host, mode):
    (x, y), (cal_x, cal_y), (new_x, new_y) = cohorts["train"], cohorts["calibration"], cohorts["new"]
    site = np.where(np.arange(24) < 10, "north", "south")
    result = _native_pipeline.run_pipeline(record("t", x, y), [{"model": step}], host=host)
    training = {"training": record("t", x, y)} if mode == "structural_refit" else {}
    report = _robustness.pipeline_robustness(
        result, record("n", new_x, new_y, site=site), [{"kind": kind, "severity": 0.4} for kind in KINDS],
        mode=mode, slice_by="site", calibration={"dataset": record("c", cal_x, cal_y), "coverages": 0.8}, **training)
    clean = model(x, y)
    limit = radius(np.abs(cal_y - clean.predict(cal_x)), 0.8)
    check(report["reference"]["metrics"], new_y, clean.predict(new_x))
    assert report["reference"]["conformal"]["guarantee"] == "active"
    assert report["reference"]["trained_samples"] == 0
    for case, (kind, change) in zip(report["scenarios"], KINDS.items()):
        fitted = model(change(x, 0.4), y) if mode == "structural_refit" else clean
        points = fitted.predict(change(new_x, 0.4))
        if mode != "clean_frozen":
            limit = radius(np.abs(cal_y - fitted.predict(change(cal_x, 0.4))), 0.8)
        assert case["scenario"]["id"] == f"{kind}:0.4"
        check(case["metrics"], new_y, points)
        assert case["sample_ids"] == [f"n{i}" for i in range(len(points))]
        np.testing.assert_allclose(case["point_predictions"], points[:, None], atol=1e-9)
        [band] = case["intervals"]
        np.testing.assert_allclose([row[0]["lower"] for row in band["cells"]], points - limit, atol=1e-9)
        [level] = case["conformal"]["results"]
        covered = np.abs(new_y - points) <= limit
        assert level["n_covered_units"] == covered.sum()
        np.testing.assert_allclose(level["row_metrics"]["mean_width"], 2 * limit, rtol=1e-9)
        assert case["conformal"]["guarantee"] == ("invalidated" if mode == "clean_frozen" else "active")
        assert [part["slice"] for part in case["slices"]] == [{"site": "north"}, {"site": "south"}]
        for part, name in zip(case["slices"], ("north", "south")):
            check(part["metrics"], new_y[site == name], points[site == name])
            assert part["conformal"]["results"][0]["n_covered_units"] == covered[site == name].sum()


def test_noise_is_relative_seeded_and_new_for_each_row():
    x = np.repeat(np.linspace(0, 1, 200)[None], 100, axis=0)
    data = record("n", x, np.zeros(100))

    def noise(seed, *more):
        changed = _robustness.change_spectra([data, *more], {"kind": "spectral_noise", "severity": 0.1, "random_state": seed})
        return [np.array(each["dataset"]["sources"][0]["array"]["values"]) - x for each in changed]
    [first], [again], [other], (both, second) = noise(1), noise(1), noise(2), noise(1, data)
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(first, both)
    np.testing.assert_allclose([first.std(), second.std()], 0.1 * x[0].std(), rtol=0.03)
    for one, two in ((first, other), (first, second), (first[:50], first[50:])):
        assert abs(np.corrcoef(one.ravel(), two.ravel())[0, 1]) < 0.05


@pytest.mark.parametrize("scenario, message", [
    ({"kind": "spectral_scale", "severity": -1.0}, "must be more than 0"),
    ({"kind": "spectral_scale", "severity": -1.5}, "must be more than 0"),
    ({"kind": "spectral_noise", "severity": -0.1}, "sigma"),
    ({"kind": "spectral_noise", "severity": 0.1, "random_state": -1}, "expected u32"),
    ({"kind": "spectral_noise", "severity": True}, "expected f64"),
    ({"kind": "spectral_noise", "severity": "0.1"}, "expected f64"),
    ({"kind": "spectral_noise"}, "finite severity")])
def test_a_scenario_that_is_no_change_of_spectra_is_refused(scenario, message):
    with pytest.raises(RuntimeError, match=message):
        _robustness.change_spectra([record("n", np.ones((2, 5)), np.zeros(2))], scenario)


@pytest.mark.parametrize("mode", ["clean_frozen", "matched_recalibration"])
def test_predictions_of_an_outside_model_have_the_same_report(cohorts, mode):
    (x, y), cal, new = cohorts["train"], cohorts["calibration"], cohorts["new"]
    scenarios = [{"kind": "spectral_noise", "severity": 0.2, "random_state": 3}, {"kind": "spectral_shift", "severity": 0.5}]
    calibration = {"dataset": record("c", *cal), "coverages": [0.5, 0.8]}
    result = _native_pipeline.run_pipeline(record("t", x, y), [{"model": Ridge(alpha=1.0)}], host=_sklearn_host.SklearnHost())
    expected = _robustness.pipeline_robustness(result, record("n", *new), scenarios, mode=mode, calibration=calibration)

    def points(data):
        values = model(x, y).predict(np.array(data["dataset"]["sources"][0]["array"]["values"]))
        return {"sample_ids": data["dataset"]["sample_ids"], "values": values[:, None]}

    def case(scenario=None):
        datasets = [record("n", *new), record("c", *cal)]
        rows, labelled = _robustness.change_spectra(datasets, scenario) if scenario else datasets
        return {"scenario": scenario, "points": points(rows), "calibration": points(labelled)}
    found = _robustness.robustness_report(record("n", *new), case(), [case(scenario) for scenario in scenarios],
                                   mode=mode, calibration=calibration, training_ids=[f"t{i}" for i in range(40)])
    for one, two in zip([expected["reference"], *expected["scenarios"]], [found["reference"], *found["scenarios"]]):
        np.testing.assert_allclose(one["metrics"][0]["metrics"]["rmse"], two["metrics"][0]["metrics"]["rmse"], rtol=1e-9)
        for left, right in zip(one["conformal"]["results"], two["conformal"]["results"]):
            assert left["n_covered_units"] == right["n_covered_units"]
            np.testing.assert_allclose(left["row_metrics"]["mean_width"], right["row_metrics"]["mean_width"], rtol=1e-9)
    # Nobody knows which samples trained the model: the report says it, and does not count zero.
    unknown = _robustness.robustness_report(record("n", *new), case(), [], calibration=calibration)["reference"]
    assert unknown["trained_samples"] is None and unknown["conformal"]["training_overlap"] == "not checked"


def test_row_numbers_of_an_outside_model_belong_to_their_dataset(cohorts):
    x, y = cohorts["new"]
    held = record("s", x, y) | {"numbered_rows": True}
    other = record("s", x, y + 1) | {"numbered_rows": True}
    points = {"sample_ids": held["dataset"]["sample_ids"], "values": y[:, None]}
    case = {"points": points, "calibration": points}
    calibration = {"dataset": held, "coverages": 0.8}
    with pytest.raises(ValueError, match="24 samples or units were used to calibrate"):
        _robustness.robustness_report(held, case, [], calibration=calibration)
    report = _robustness.robustness_report(other, case, [], calibration=calibration)
    assert report["reference"]["conformal"]["guarantee"] == "active"


@pytest.mark.parametrize("classifier", [LogisticRegression(), RidgeClassifier()])
def test_a_classifier_has_the_metrics_of_its_classes(cohorts, classifier):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    (x, y), (new_x, new_y) = cohorts["train"], cohorts["new"]
    y, new_y = (np.where(values > 0, "ripe", "green") for values in (y, new_y))
    result = _native_pipeline.run_pipeline(record("t", x, y), [{"model": classifier}], host=_sklearn_host.SklearnHost())
    report = _robustness.pipeline_robustness(result, record("n", new_x, new_y), [{"kind": "spectral_offset", "severity": 1.0}])
    fitted = type(classifier)().fit(x, y)
    for case, points in ((report["reference"], new_x), (report["scenarios"][0], new_x + 1.0)):
        found = case["metrics"][0]["metrics"]
        assert found["accuracy"] == pytest.approx(accuracy_score(new_y, fitted.predict(points)))
        assert found["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(new_y, fitted.predict(points)))
    if isinstance(classifier, RidgeClassifier):
        with pytest.raises(RuntimeError, match="gives no class probabilities"):
            _conformal.calibrate_pipeline(result, record("n", new_x, new_y))


def test_what_a_mode_needs_is_named(cohorts):
    x, y = cohorts["train"]
    result = _native_pipeline.run_pipeline(record("t", x, y), [{"model": NATIVE}])
    data, shift = record("n", *cohorts["new"]), [{"kind": "spectral_shift", "severity": 1.0}]
    for options, message in (
            ({"mode": "matched_recalibration"}, "matched_recalibration needs `calibration`"),
            ({"mode": "structural_refit"}, "`training` is the dataset that structural_refit fits again"),
            ({"slice_by": "site"}, "no metadata column site")):
        with pytest.raises(RuntimeError, match=message):
            _robustness.pipeline_robustness(result, data, shift, **options)
    with pytest.raises(RuntimeError, match="two scenarios are named spectral_shift:1"):
        _robustness.pipeline_robustness(result, data, shift * 2)
    seen = _robustness.pipeline_robustness(result, record("t", x, y), shift)
    assert seen["reference"]["trained_samples"] == 40


def test_class_metrics_skip_only_the_missing_pair(cohorts):
    x, y = cohorts["new"]
    labels = np.where(y > 0, "01", "02")
    data = record("n", x, labels) | {"schema": "nirs4all.dataset.v2", "schema_version": 2}
    mask = np.arange(len(y)) != 3
    data["dataset"]["target_mask"] = {"dtype": "bool", "shape": [len(y)], "values": mask.tolist()}
    data["dataset"]["y"]["values"][3] = ""
    points = {"sample_ids": data["dataset"]["sample_ids"], "values": np.column_stack((y > 0, y <= 0)).astype(float), "classes": ["01", "02"]}
    report = _robustness.robustness_report(data, {"points": points}, [])
    [result] = report["reference"]["metrics"]
    assert result["n_samples"] == len(y) - 1
    assert result["metrics"]["accuracy"] == 1


def test_a_scenario_can_change_the_predictions_alone(cohorts):
    (x, y), new = cohorts["train"], cohorts["new"]
    result = _native_pipeline.run_pipeline(record("t", x, y), [{"model": Ridge(alpha=1.0)}], host=_sklearn_host.SklearnHost())
    data = record("n", *new)
    scenarios = [{"kind": "prediction_bias", "severity": 0.5}, {"kind": "prediction_noise", "severity": 0.1, "random_state": 4}]
    report = _robustness.pipeline_robustness(result, data, scenarios)

    def predicted(case):
        return np.ravel(case["point_predictions"])
    clean, biased, noisy = map(predicted, [report["reference"], *report["scenarios"]])
    np.testing.assert_allclose(biased, clean + 0.5, atol=1e-9)
    assert 0.02 < np.std(noisy - clean) / np.std(clean) < 0.3
    with pytest.raises(RuntimeError, match="clean_frozen"):
        _robustness.pipeline_robustness(result, data, scenarios[:1], mode="matched_recalibration", calibration={"dataset": data, "coverages": [0.5]})

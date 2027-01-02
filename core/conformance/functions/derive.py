"""Write the data of the function tests of every language, and the answers of the Python binding.

    python derive.py            # writes the files beside this one

R, Octave and JavaScript call the same functions on the same files and compare: `cases.json`
has the recipes, the options and the answers. scikit-learn and NumPy compute the predictions,
the radius and the errors again here, so a wrong answer of Core is not written.
"""
from __future__ import annotations

import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
from nirs4all_core import _conformal, _native_pipeline, _robustness, _training_columns
from nirs4all_core._generator import generate_variants
from nirs4all_core._models import load_model
from nirs4all_core._sdk import Sdk
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import nirs4all

HERE = Path(__file__).parent
RIDGE = "n4m:models.regularized.ridge"
SCALE = {"class": "n4m:preprocessing.scaling.standard_scale"}


def ridge(alpha: float) -> dict:
    return {"model": {"class": RIDGE, "params": {"alpha": alpha, "scale_x": False}}}


RECIPES = {
    "search": {"schema": "dag-ml.pipeline-dsl.v1", "refit": {"top_k": 2},
               "dsl": {"id": "ridges", "pipeline": [SCALE, {"_or_": [ridge(0.1), ridge(5.0)]}]}},
    "failing": {"schema": "dag-ml.pipeline-dsl.v1",
                "dsl": {"id": "large", "pipeline": [{"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 40}}}]}},
}
SCENARIOS = [{"kind": "spectral_offset", "severity": 0.3}, {"kind": "spectral_noise", "severity": 0.1, "random_state": 4}]


def record(prefix: str, x, y, partition: str, folds=None, nanometers=(1100, 1200, 1300, 1400)) -> dict:
    # Names that are not in the order of the alphabet: a sorted answer is a wrong one.
    ids = [f"{prefix}{(7 * row) % len(x):02d}" for row in range(len(x))]
    dataset = {
        "name": prefix, "sample_ids": ids,
        "sources": [{"name": "nir", "sample_ids": ids, "representation_id": "signal_1d", "axes": ["sample", "wavelength"],
                     "feature_names": None, "axis_units": {"wavelength": "nm"},
                     "axis_coordinates": {"wavelength": list(nanometers)},
                     "array": {"dtype": "float64", "shape": list(x.shape), "values": x.tolist()}}],
        "y": {"dtype": "float64", "shape": [len(ids), 1], "values": [[value] for value in y.tolist()]},
        "target_names": ["protein"], "groups": None, "task_type": "regression",
        "metadata": {"site": ["north" if row % 2 else "south" for row in range(len(ids))]},
        "partitions": {"dtype": "<U7", "shape": [len(ids)], "values": [partition] * len(ids)},
    }
    folds = [f"fold{row % 3}" for row in range(len(ids))] if folds else [None] * len(ids)
    return {"schema": "nirs4all.dataset.v4", "schema_version": 4, "origin_ids": ids, "fold_ids": folds, "dataset": dataset}


def rmse(case: dict) -> float:
    return case["metrics"][0]["metrics"]["rmse"]


def main() -> None:
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(20261226)
    weights = np.array([1.0, -2.0, 0.5, 0.25])

    def rows(count):
        x = rng.normal(size=(count, 4)) / 3
        return x, x @ weights + 0.2 * rng.normal(size=count)

    train, calibration, new = rows(24), rows(20), rows(5)
    data = {
        "train": record("t", *train, "train", folds=True), "calibration": record("c", *calibration, "train"),
        "new": record("n", *new, "test"),
        # The bands of `new` in another order, with one more.
        "wide": record("n", np.column_stack([new[0][:, 3], new[1], new[0][:, :3]]), new[1], "test",
                       nanometers=(1400, 1500, 1100, 1200, 1300)),
    }
    for name, content in data.items():
        (HERE / f"{name}.json").write_text(json.dumps(content) + "\n")

    sdk = Sdk()
    result, call = _native_pipeline.run_pipelines([{"dataset": data["train"]}], [RECIPES["search"], RECIPES["failing"]], sdk=sdk)
    models = result.models.sort()
    best, second = models
    made = models.provenance()
    variants = dict(zip(made["model"], made["variant"], strict=True))
    ids = data["new"]["dataset"]["sample_ids"]
    def values(model, x=new[0]) -> list:
        return (model.predict(x, sample_ids=ids) if x is new[0] else model.predict(x)).predicted.tolist()

    predict = {"best": values(best), "second": values(second)}
    scaler = StandardScaler().fit(train[0])
    for name, model in (("best", best), ("second", second)):
        fitted = Ridge(alpha=model.params["alpha"]).fit(scaler.transform(train[0]), train[1])
        np.testing.assert_allclose(predict[name], fitted.predict(scaler.transform(new[0])), rtol=1e-9)
    fitted = Ridge(alpha=best.params["alpha"]).fit(scaler.transform(train[0]), train[1])

    options = {"coverages": 0.8, "group_by": "site"}
    calibrated = _conformal.calibrate_pipeline(best, data["calibration"], **options)
    radii = {name: part["radii"][0]["value"] for name, part in calibrated["calibrators"][0].items()}
    errors = np.abs(calibration[1] - fitted.predict(scaler.transform(calibration[0])))
    for name, first in (('["south"]', 0), ('["north"]', 1)):
        np.testing.assert_allclose(radii[name], np.sort(errors[first::2])[int(np.ceil(11 * 0.8)) - 1], rtol=1e-9)
    intervals = nirs4all.predict_calibrated(calibrated, best.predict(data["new"])).intervals
    intervals = {"cells": [[{"lower": lower, "upper": upper}] for lower, upper in zip(intervals["lower"], intervals["upper"], strict=True)]}

    audit = {"mode": "clean_frozen", "slice_by": "site"}
    report = _robustness.pipeline_robustness(best, data["new"], SCENARIOS, **audit)
    moved = fitted.predict(scaler.transform(new[0] + 0.3)) - new[1]
    np.testing.assert_allclose(rmse(report["scenarios"][0]), np.sqrt(np.mean(moved**2)), rtol=1e-9)
    changed = _robustness.change_spectra([data["new"], data["calibration"]], SCENARIOS[1])
    outside = {"scenario": None, "points": {"sample_ids": ids, "values": [[value] for value in predict["second"]]}}
    alone = _robustness.robustness_report(data["new"], outside, [outside | {"scenario": SCENARIOS[0]}])

    moved_model = best.retrain(data["calibration"], mode="transfer")
    other_model = best.retrain(data["calibration"], mode="transfer", new_model=ridge(2.0))
    for model, alpha in ((moved_model, best.params["alpha"]), (other_model, 2.0)):
        again = Ridge(alpha=alpha).fit(scaler.transform(calibration[0]), calibration[1])
        np.testing.assert_allclose(values(model), again.predict(scaler.transform(new[0])), rtol=1e-9)
    with tempfile.TemporaryDirectory() as folder:
        stored = best.export(Path(folder) / "best.n4a")
        explained = load_model(stored, sdk).explain(new[0], method="linear")
    explained = [[cell[0] for cell in row] for row in explained["attributions"]]
    moves = fitted.coef_ / scaler.scale_ * (new[0] - new[0].mean(axis=0))
    np.testing.assert_allclose(explained, moves, atol=1e-9)

    recipe = [SCALE, {"_or_": [ridge(0.1), ridge(5.0)]}, {"_range_": [1, 5, 2], "param": "alpha", **ridge(1.0)}]
    expected = {
        "top": [{"model_name": model.name, "variant_id": variants[model.id], "rank_score": model.score("cv.rmse"),
                 "params": {**model.params, "method_id": RIDGE.removeprefix("n4m:")}} for model in (best, second)],
        "best": result.best.name, "best_variant": variants[result.best.id],
        "failed": [{"error": message} for message in result.failures["message"]],
        "warnings": [*result.warnings, *call.warnings], "notices": result.notices, "seed": result.random_state,
        "predict": predict, "explain": explained,
        "calibrate": {"options": options, "radii": radii},
        "intervals": intervals,
        "robustness": {"options": audit, "reference": rmse(report["reference"]), "scenarios": [rmse(case) for case in report["scenarios"]],
                       "slice": rmse(report["scenarios"][0]["slices"][0])},
        "changed": [item.to_dict()["dataset"]["sources"][0]["array"]["values"] for item in changed],
        "report": {"reference": rmse(alone["reference"]), "trained_samples": alone["reference"]["trained_samples"]},
        "transfer": values(moved_model),
        "transfer_new_model": values(other_model, data["new"]),
        "retrain_fit": values(moved_model.retrain(data["train"]).best),
        "trained_on": {name: nirs4all.trained_on(best, data[name]) for name in ("train", "calibration")},
        "columns_from_zero": [columns.tolist() for columns in _training_columns.training_columns(data["wide"], best)],
        "expanded": generate_variants(recipe[:2]),
    }
    cases = {"written_by": "derive.py", "recipes": RECIPES, "scenarios": SCENARIOS, "new_model": ridge(2.0),
             "expand": recipe[:2], "outside": outside, "expected": expected}
    (HERE / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")


if __name__ == "__main__":
    main()

"""Write the data of the function tests of every language, and the answers of the Python binding.

    python derive.py            # writes the files beside this one

R, Octave and JavaScript call the same functions on the same files and compare: `cases.json`
has the recipes, the options and the answers. scikit-learn and NumPy compute the predictions,
the radius and the errors again here, so a wrong answer of Core is not written.
"""
from __future__ import annotations

import json
import os
import tempfile
import warnings
from pathlib import Path

import nirs4all
from nirs4all_core import _conformal, _fitted_model, _native_pipeline, _robustness, _run_result, _training_columns
import numpy as np
from nirs4all_core._generator import generate_variants
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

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
        "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": prefix, "sample_ids": ids,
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
    return {"schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids, "fold_ids": folds, "dataset": dataset}


def values(answer: dict) -> list:
    return [row[0] for row in answer["outputs"][0]["predictions"][0]["values"]]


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

    runs = _native_pipeline.run_pipelines([{"dataset": data["train"]}], [RECIPES["search"], RECIPES["failing"]])
    result = _run_result.RunResult(runs)
    top = result.top(None)
    best, second = (result.model_of(row) for row in top)
    ids = data["new"]["dataset"]["sample_ids"]
    predict = {name: values(model.predict(new[0], sample_ids=ids)) for name, model in (("best", best), ("second", second))}
    scaler = StandardScaler().fit(train[0])
    for name, row in (("best", top[0]), ("second", top[1])):
        fitted = Ridge(alpha=row["params"]["alpha"]).fit(scaler.transform(train[0]), train[1])
        np.testing.assert_allclose(predict[name], fitted.predict(scaler.transform(new[0])), rtol=1e-9)
    fitted = Ridge(alpha=top[0]["params"]["alpha"]).fit(scaler.transform(train[0]), train[1])

    options = {"coverages": 0.8, "group_by": "site"}
    calibrated = _conformal.calibrate_pipeline(best, data["calibration"], **options)
    radii = {name: part["radii"][0]["value"] for name, part in calibrated["calibrators"][0].items()}
    errors = np.abs(calibration[1] - fitted.predict(scaler.transform(calibration[0])))
    for name, first in (('["south"]', 0), ('["north"]', 1)):
        np.testing.assert_allclose(radii[name], np.sort(errors[first::2])[int(np.ceil(11 * 0.8)) - 1], rtol=1e-9)
    intervals = nirs4all.command("calibrate", {"methods_library": os.environ["N4M_LIBRARY_PATH"], "run_id": "run:predict"},
                                 {"model": best.to_dict(), "dataset": data["new"], "calibration": calibrated})["results"][0]

    audit = {"mode": "clean_frozen", "slice_by": "site"}
    report = _robustness.pipeline_robustness(best, data["new"], SCENARIOS, **audit)
    moved = fitted.predict(scaler.transform(new[0] + 0.3)) - new[1]
    np.testing.assert_allclose(rmse(report["scenarios"][0]), np.sqrt(np.mean(moved**2)), rtol=1e-9)
    changed = _robustness.change_spectra([data["new"], data["calibration"]], SCENARIOS[1])
    outside = {"scenario": None, "points": {"sample_ids": ids, "values": [[value] for value in predict["second"]]}}
    alone = _robustness.robustness_report(data["new"], outside, [outside | {"scenario": SCENARIOS[0]}])

    moved_model = _fitted_model.retrain_model(best, data["calibration"], mode="transfer")
    other_model = _fitted_model.retrain_model(best, data["calibration"], mode="transfer", new_model=ridge(2.0))
    for model, alpha in ((moved_model, top[0]["params"]["alpha"]), (other_model, 2.0)):
        again = Ridge(alpha=alpha).fit(scaler.transform(calibration[0]), calibration[1])
        np.testing.assert_allclose(values(model.predict(new[0], sample_ids=ids)), again.predict(scaler.transform(new[0])), rtol=1e-9)
    with tempfile.TemporaryDirectory() as folder:
        stored = best.export(Path(folder) / "best.n4a")
        explained = _fitted_model.load_model(stored).explain(new[0], sample_ids=ids, method="linear")
    explained = [[cell[0] for cell in row] for row in explained["attributions"]]
    moves = fitted.coef_ / scaler.scale_ * (new[0] - new[0].mean(axis=0))
    np.testing.assert_allclose(explained, moves, atol=1e-9)

    recipe = [SCALE, {"_or_": [ridge(0.1), ridge(5.0)]}, {"_range_": [1, 5, 2], "param": "alpha", **ridge(1.0)}]
    expected = {
        "top": [{name: row[name] for name in ("model_name", "variant_id", "rank_score", "params", "best_params")} for row in top],
        "best": result.best["model_name"], "best_variant": result.best["variant_id"],
        "failed": [{name: item[name] for name in ("pipeline", "dataset", "error")} for item in result.failed_recipes],
        "warnings": result.warnings, "notices": result.notices, "seed": result.random_state["seed"],
        "predict": predict, "explain": explained,
        "calibrate": {"options": options, "radii": radii},
        "intervals": intervals,
        "robustness": {"options": audit, "reference": rmse(report["reference"]), "scenarios": [rmse(case) for case in report["scenarios"]],
                       "slice": rmse(report["scenarios"][0]["slices"][0])},
        "changed": [item["dataset"]["sources"][0]["array"]["values"] for item in changed],
        "report": {"reference": rmse(alone["reference"]), "trained_samples": alone["reference"]["trained_samples"]},
        "transfer": values(moved_model.predict(new[0], sample_ids=ids)),
        "transfer_new_model": values(other_model.predict(dataset=data["new"])),
        "retrain_fit": values(moved_model.retrain(data["train"]).predict(new[0], sample_ids=ids)),
        "trained_on": {"train": best.trained_on(data["train"]), "calibration": best.trained_on(data["calibration"])},
        "columns_from_zero": [columns.tolist() for columns in _training_columns.training_columns(data["wide"], best)],
        "expanded": generate_variants(recipe[:2]),
    }
    cases = {"written_by": "derive.py", "recipes": RECIPES, "scenarios": SCENARIOS, "new_model": ridge(2.0),
             "expand": recipe[:2], "outside": outside, "expected": expected}
    (HERE / "cases.json").write_text(json.dumps(cases, indent=1) + "\n")


if __name__ == "__main__":
    main()

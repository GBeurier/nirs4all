"""Derive data and anchors for the scenarios converted from the Core workflow examples.

Offline tool, never part of an SDK test run. For each converted example of
`nirs4all-core/tests/parity/workflows/`, it writes the owner-format dataset
the scenario declares and the anchor the verifier compares against. Expected
values come from a direct composition of Methods (n4m) roles on the declared
rows, or from an independent computation (closed form, or SciPy and
scikit-learn) where the composition would share the component under test. Each
anchor records, in its provenance, the agreement with the example's original
oracle (sklearn, SciPy, NumPy or the frozen values of the driver), so a
regression shared by n4m and the DAG cannot hide behind the composition.

    python derive_workflow_scenarios.py [<scenarios-dir>]

NIRS4ALL_SDK locates the nirs4all checkout, whose sample data it reads
(default: the repository root).
"""

from __future__ import annotations

import copy
import json
import math
import sys
from importlib.metadata import version
from pathlib import Path

import n4m.roles as roles
import numpy as np

PACK = Path(__file__).resolve().parents[1]


def owners() -> dict:
    return {"nirs4all-methods": version("nirs4all-methods")}


def provenance(method: str, origin: str, **checks) -> dict:
    return {
        "method": method,
        "tool": "tools/derive_workflow_scenarios.py",
        "owners": owners(),
        "origin": origin,
        "cross_checks": checks,
    }


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    print(path)


def write_data(path: Path, value) -> None:
    path.write_text(json.dumps(value, allow_nan=False) + "\n")
    print(path)


def max_abs(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


# ---------------------------------------------------------------- portable data


def record(x, y, ids, *, reverse_source=False, name="portable-split") -> dict:
    """IO dataset record with declared IDs (the R public path for declared identities)."""
    ids = list(ids)
    source_ids, values = (ids[::-1], x[::-1]) if reverse_source else (ids, x)
    return {
        "schema": "nirs4all.dataset.v1",
        "schema_version": 1,
        "origin_ids": ids,
        "fold_ids": [None] * len(ids),
        "dataset": {
            "schema": "nirs4all.multimodal-dataset",
            "schema_version": 1,
            "name": name,
            "sample_ids": ids,
            "sources": [
                {
                    "name": "spectra",
                    "sample_ids": source_ids,
                    "representation_id": "tabular_numeric",
                    "axes": ["sample", "feature"],
                    "feature_names": None,
                    "axis_units": {},
                    "axis_coordinates": {},
                    "array": {"dtype": "float64", "shape": list(x.shape), "values": values.tolist()},
                }
            ],
            "y": {"dtype": "float64", "shape": [len(ids)], "values": y.tolist()},
            "groups": None,
            "partitions": {"dtype": "<U5", "shape": [len(ids)], "values": ["train"] * len(ids)},
            "target_names": ["y"],
            "task_type": "regression",
        },
    }


def pls(n, scale):
    return roles.PLSRegression(n_components=n, scale_x=scale, scale_y=scale)


# ------------------------------------------------------------------ native data


def native_case(record):
    data = record["dataset"]
    ids = data["sample_ids"]
    x = np.asarray(data["sources"][0]["array"]["values"], dtype=float)
    y = np.asarray(data["y"]["values"], dtype=float).reshape(len(ids), -1)[:, 0]
    train = [i for i, part in enumerate(data["partitions"]["values"]) if part == "train"]
    return ids, x, y, train, record["fold_ids"]


def weighted_pls(root: Path, core: Path) -> None:
    """Identity-keyed weights: closed-form weighted cross-moment PLS1 (independent)."""
    case = json.loads((core / "tests/parity/fixtures/weighted_pls.json").read_bytes())
    record, operands = case["dataset"], case["operands"]
    write_data(root / "data/weighted_pls_10x2.json", record)
    write_data(root / "data/weighted_pls_10x2.query.json", case["query"])
    ids, x, y, _, folds = native_case(record)
    origins = dict(zip(ids, record["origin_ids"], strict=True))
    folds = np.asarray(folds, dtype=object)
    is_train = np.asarray(record["dataset"]["partitions"]["values"]) == "train"

    def predict(fit, query, w):
        xf, yf, wf = x[fit], y[fit], w[fit]
        xc, yc = np.average(xf, axis=0, weights=wf), np.average(yf, weights=wf)
        z, t = xf - xc, yf - yc
        direction = z.T @ (wf * t)
        scores = z @ direction
        return yc + ((query - xc) @ direction) * (np.dot(wf * scores, t) / np.dot(wf * scores, scores))

    variants = {
        "identity": copy.deepcopy(operands),
        "zero_role": copy.deepcopy(operands),
        "origin_fallback": copy.deepcopy(operands),
        "missing": copy.deepcopy(operands),
        "negative": copy.deepcopy(operands),
    }
    variants["zero_role"]["metadata"]["reliability"]["q7"] = 0
    for sample in ("q1", "q3"):
        del variants["origin_fallback"]["metadata"]["reliability"][sample]
    del variants["missing"]["metadata"]["reliability"]["q6"]
    variants["negative"]["metadata"]["reliability"]["q6"] = -1
    query = np.asarray(case["query"]["x"], dtype=float)
    baseline = None
    for name, value in variants.items():
        write_data(root / f"data/weighted_pls_10x2.operands.{name}.json", value)
        if name in ("missing", "negative"):
            continue
        lookup = value["metadata"]["reliability"]
        # A physical row without its own weight falls back to its origin's weight.
        w = np.array([lookup.get(s, lookup.get(origins[s], math.nan)) for s in ids], dtype=float)
        oof = {}
        for fold in sorted(set(folds[is_train])):
            valid = is_train & (folds == fold)
            oof.update(zip(np.asarray(ids)[valid], map(float, predict(is_train & ~valid, x[valid], w)), strict=True))
        final = dict(zip(ids, map(float, predict(is_train, x, w)), strict=True))
        cold = predict(is_train, query, w)
        if baseline is None:
            baseline = cold
            unweighted = predict(is_train, query, np.ones_like(w))
            checks = {"unweighted_cold_shift": max_abs(cold, unweighted)}
        else:
            checks = {"baseline_cold_shift": max_abs(cold, baseline)}
        prov = provenance(
            "independent-closed-form",
            "nirs4all-core/tests/parity/workflows/weighted_pls.py::oracle",
            reason="a one-component centered unscaled PLS lies along the weighted cross moment; "
            "an n4m WeightedPLS composition would share the component under test",
            **checks,
        )
        anchor = {
            "provenance": prov,
            "oof": oof,
            "final": final,
            "replay": {"sample_ids": case["query"]["sample_ids"], "values": cold.tolist()},
        }
        write(root / f"anchors/native.weighted_pls.{name}.json", anchor)


def tuning(root: Path, core: Path) -> None:
    """PLS search at seed 91. Rank by the mean fold R² and report pooled OOF R²."""
    from n4m.model_selection import Direction, Optimizer, SearchSpace
    from scipy.signal import savgol_filter
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.metrics import r2_score
    from sklearn.model_selection import PredefinedSplit

    record = json.loads((core / "bindings/matlab/tests/fixtures/workflow_dense.json").read_bytes())
    write_data(root / "data/workflow_dense_12x7.json", record)
    heldout = copy.deepcopy(record)
    heldout["dataset"]["partitions"]["values"][-1] = "test"
    write_data(root / "data/workflow_dense_12x7.heldout.json", heldout)
    # The same rows under unsorted names. Sorting them gives the same two folds.
    renamed = copy.deepcopy(record)
    data = renamed["dataset"]
    ids = [f"s{(5 * i + 7) % 12}" for i in range(12)]
    renamed["origin_ids"] = data["sample_ids"] = data["sources"][0]["sample_ids"] = ids
    write_data(root / "data/workflow_dense_12x7.renamed.json", renamed)
    raw = np.asarray(data["sources"][0]["array"]["values"], dtype=float)
    y = np.asarray(data["y"]["values"], dtype=float).ravel()
    probe = raw[[7, 2]].copy()
    probe[:, 2] += [0.23, -0.41]
    query = {"sample_ids": ["new-z", "new-a"], "x": probe.tolist()}
    write_data(root / "data/workflow_dense_12x7.query.json", query)

    def features(m):
        snv = (m - m.mean(axis=1, keepdims=True)) / m.std(axis=1, keepdims=True)
        return savgol_filter(snv, 5, 2, axis=1, mode="interp")

    steps = ["n4m:preprocessing.scatter.snv", "n4m:preprocessing.derivatives.savitzky_golay", "n4m:models.pls.pls_regression"]
    for case, source in (("pls_r2", renamed), ("heldout", heldout)):
        table = source["dataset"]
        train = np.array(table["partitions"]["values"]) == "train"
        names = np.array(table["sample_ids"])[train]
        x, target = features(raw[train]), y[train]
        folds = PredefinedSplit(np.arange(len(target)) % 2)
        trials, predictions = [], []
        with SearchSpace() as space:
            space.add_int("model.n_components", 1, 3)
            space.add_categorical("model.scale_x", [False, True])
            # The sampler draws the structure last, even with a single recipe.
            space.add_categorical("structure", ["pls"])
            with Optimizer(space, seed=91, direction=Direction.MAXIMIZE) as optimizer:
                for _ in range(4):
                    trial = optimizer.ask()
                    n = trial.get_int("model.n_components")
                    scale = json.loads(trial.get_category("model.scale_x")[1])
                    pooled = np.empty(len(target))
                    scores = []
                    for fit, valid in folds.split():
                        model = PLSRegression(n_components=n, scale=scale).fit(x[fit], target[fit])
                        pooled[valid] = model.predict(x[valid]).ravel()
                        scores.append(r2_score(target[valid], pooled[valid]))
                    score = float(np.mean(scores))
                    optimizer.tell(trial.id, score)
                    trials.append({"steps": steps, "params": {"n_components": n, "scale_x": scale},
                                   "status": "scored", "score": score})
                    predictions.append(pooled)
        best = int(np.argmax([trial["score"] for trial in trials]))
        winner = trials[best]["params"]
        model = PLSRegression(n_components=winner["n_components"], scale=winner["scale_x"]).fit(x, target)
        write(root / f"anchors/native.tune.{case}.json", {
            "provenance": {"tool": "tools/derive_workflow_scenarios.py", "method": "Methods random proposals and scikit-learn PLSRegression with PredefinedSplit",
                           "owners": {**owners(), "scikit-learn": version("scikit-learn"), "scipy": version("scipy")}},
            "trials": trials, "best_trial": best,
            "selection": {"ranked_scores": [r2_score(target, predictions[best])]},
            "oof": dict(zip(names, map(float, predictions[best]), strict=True)),
            "replay": {"sample_ids": query["sample_ids"], "values": model.predict(features(probe)).ravel().tolist()},
        })


def conformal(root: Path, core: Path) -> None:
    """Split conformal: calibration labels built from independent points and known residuals.

    The base workflow (SNV, Savitzky-Golay, PLS with two-fold component
    selection) is fitted on the 12-spectrum dense fixture with NumPy, SciPy and
    scikit-learn. These points are stored. The
    verifier derives quantiles, bands and metrics from the known residuals in
    the data, independently of the conformal implementation.
    """
    import scipy
    import sklearn
    from scipy.signal import savgol_filter
    from sklearn.cross_decomposition import PLSRegression

    record = json.loads((core / "bindings/matlab/tests/fixtures/workflow_dense.json").read_bytes())
    cal_errors = np.array([4, -1, 11, -9, 8, 3, 5, -12, -6, 10, 7, -2]) / 8
    test_errors = np.array([1, 29, -7, -23, 3, -13, 19, -31, -17, 5, 15, -9]) / 16

    def cohort(prefix, offset):
        out = copy.deepcopy(record)
        data = out["dataset"]
        source = data["sources"][0]
        ids = [prefix + value for value in data["sample_ids"]]
        out["origin_ids"] = data["sample_ids"] = source["sample_ids"] = ids
        x = np.asarray(source["array"]["values"])
        x[:, 2] += offset * np.arange(1, len(ids) + 1)
        source["array"]["values"] = x.tolist()
        return out

    def spectra(cohort_record):
        return np.asarray(cohort_record["dataset"]["sources"][0]["array"]["values"], dtype=float)

    def features(x):
        snv = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
        return savgol_filter(snv, 5, 2, mode="interp", axis=1)

    def fit(x, y, count):
        return PLSRegression(count, tol=1e-14, max_iter=2000).fit(x, y)

    train_x = features(spectra(record))
    train_y = np.asarray(record["dataset"]["y"]["values"], dtype=float).ravel()
    # Two folds dealt in dataset order.
    fold = np.arange(len(train_y)) % 2
    oof_rmse = {}
    for count in (1, 2):
        pooled = np.empty(len(train_y))
        for k in (0, 1):
            held = fold == k
            pooled[held] = fit(train_x[~held], train_y[~held], count).predict(train_x[held]).ravel()
        oof_rmse[count] = float(np.sqrt(np.mean((pooled - train_y) ** 2)))
    selected = min(oof_rmse, key=oof_rmse.get)
    model = fit(train_x, train_y, selected)

    calibration, test = cohort("cal.", 0.13), cohort("test.", -0.07)
    cal_points, test_points = (model.predict(features(spectra(c))).ravel() for c in (calibration, test))

    calibration["dataset"]["y"]["values"] = (cal_points + cal_errors).tolist()
    write_data(root / "data/conformal_calibration_12x7.json", calibration)
    ids = test["dataset"]["sample_ids"]
    x = np.asarray(test["dataset"]["sources"][0]["array"]["values"])
    truth = test_points + test_errors
    for case, order in (("ordered", np.arange(len(ids))), ("permuted", np.roll(np.arange(len(ids)), 5))):
        ordered_ids = [ids[i] for i in order]
        write_data(
            root / f"data/conformal_query_{case}.json",
            {"sample_ids": ordered_ids, "x": x[order].tolist(), "y": truth[order].tolist()},
        )
        # The same rows as a prediction-only IO record (Node takes a record).
        predict = copy.deepcopy(test)
        data = predict["dataset"]
        predict["origin_ids"] = data["sample_ids"] = data["sources"][0]["sample_ids"] = ordered_ids
        data["sources"][0]["array"]["values"] = x[order].tolist()
        data["y"] = None
        data["partitions"] = {"dtype": "<U7", "shape": [len(ids)], "values": ["predict"] * len(ids)}
        predict["fold_ids"] = [None] * len(ids)
        write_data(root / f"data/conformal_query_{case}.record.json", predict)
    prov = {
        "method": "independent-composition",
        "tool": "tools/derive_workflow_scenarios.py",
        "owners": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
        "origin": "nirs4all-core/tests/parity/workflows/conformal.py (cohorts, CAL_ERRORS, TEST_ERRORS)",
        "reason": "the points pin the base workflow model only; calibration labels are points + known "
        "residuals, so the verifier derives quantiles, bands and metrics from the data",
        "selected_components": selected,
        "oof_rmse": {str(count): value for count, value in oof_rmse.items()},
    }
    anchor = {
        "provenance": prov,
        "calibration_points": dict(zip(calibration["dataset"]["sample_ids"], map(float, cal_points), strict=True)),
        "points": dict(zip(ids, map(float, test_points), strict=True)),
    }
    write(root / "anchors/native.conformal.json", anchor)


def main() -> None:
    core = PACK.parent
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    weighted_pls(root, core)
    tuning(root, core)
    conformal(root, core)


if __name__ == "__main__":
    main()

"""Derive scenario anchors by composing Methods (n4m) calls directly.

This is an offline anchor tool, not part of any SDK test run. It recomputes each
scenario's expected values without the DAG: it applies the declared folds or
split, fits each owner operator on the exact training rows, and predicts the
held-out rows. Methods has qualified these operators against independent
references, so the composition checks the DAG wiring (fold membership, refit
pool, ordering, merge order). The stored output is the regression anchor
against which every SDK is compared. `provenance.cross_checks` holds the largest
difference from the same scenario computed with NumPy, SciPy and scikit-learn
only; the tool stops when one reaches `BOUND`. Rerun it after an intentional
owner change, and review the diff before committing the new values.

    python derive_anchors.py [<scenarios-dir>]
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

import n4m.roles as roles
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PACK = Path(__file__).resolve().parents[1]
BOUND = 1e-12


def provenance(method: str, checks: dict) -> dict:
    return {
        "method": method,
        "tool": "tools/derive_anchors.py",
        "owners": {"nirs4all-methods": version("nirs4all-methods")},
        "cross_checks": checks,
    }


# ------------------------------------------------------------ independent reference


def cross_checks(**pairs) -> dict:
    """Largest difference of each (value, reference) pair, refused from `BOUND` on."""
    checks = {"reference": "NumPy, SciPy and sklearn"}
    for name, (value, reference) in pairs.items():
        checks[f"max_abs_{name}"] = float(np.max(np.abs(np.asarray(value) - np.asarray(reference))))
        assert checks[f"max_abs_{name}"] < BOUND, (name, checks)
    return checks


def reference_ridge(alpha):
    """Centred, population-scaled columns and an unpenalised intercept."""
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="svd"))


# ------------------------------------------------------------ anchors


def native_dense(data_dir: Path):
    record = json.loads((data_dir / "native_dense_14x3.json").read_text())
    query = json.loads((data_dir / "native_dense_14x3.query.json").read_text())
    data = record["dataset"]
    ids = data["sample_ids"]
    x = np.asarray(data["sources"][0]["array"]["values"], dtype=float)
    y = np.asarray(data["y"]["values"], dtype=float).reshape(len(ids), -1)[:, 0]
    partitions = data["partitions"]["values"]
    folds = record["fold_ids"]
    train = [i for i, part in enumerate(partitions) if part == "train"]
    labels = sorted({folds[i] for i in train})
    return ids, x, y, train, folds, labels, query


def ridge_candidates(data_dir: Path) -> dict:
    ids, x, y, train, folds, labels, query = native_dense(data_dir)

    def fit_predict(fit_rows, rows, alpha, reference=False):
        if reference:
            return reference_ridge(alpha).fit(x[fit_rows], y[fit_rows]).predict(rows)
        scale = roles.StandardScale().fit(x[fit_rows])
        model = roles.Ridge(alpha=alpha).fit(scale.transform(x[fit_rows]), y[fit_rows])
        return np.asarray(model.predict(scale.transform(rows))).ravel()

    candidates, reference_oof = [], []
    for alpha in (0.25, 4.0, 16.0):
        oof, expected = {}, {}
        for label in labels:
            fit_rows = [i for i in train if folds[i] != label]
            held = [i for i in train if folds[i] == label]
            for i, value in zip(held, fit_predict(fit_rows, x[held], alpha), strict=True):
                oof[ids[i]] = float(value)
            expected.update(zip(held, fit_predict(fit_rows, x[held], alpha, True), strict=True))
        reference_oof.append([expected[i] for i in train])
        rmse = float(np.sqrt(np.mean([(oof[ids[i]] - y[i]) ** 2 for i in train])))
        candidates.append({"patch": {"alpha": alpha}, "rmse": rmse, "oof": oof})
    ranked = sorted(candidates, key=lambda c: c["rmse"])
    best = ranked[0]
    rows = np.asarray(query["x"], dtype=float)
    replay = fit_predict(train, rows, best["patch"]["alpha"])
    checks = cross_checks(
        oof=([[c["oof"][ids[i]] for i in train] for c in candidates], reference_oof),
        scores=([c["rmse"] for c in candidates], [np.sqrt(np.mean((o - y[train]) ** 2)) for o in reference_oof]),
        replay=(replay, fit_predict(train, rows, best["patch"]["alpha"], True)),
    )
    return {
        "provenance": provenance("owner-composition", checks),
        "selection": {
            "ranked_scores": [c["rmse"] for c in ranked],
            "selected_patch": best["patch"],
        },
        "oof": best["oof"],
        "replay": {"sample_ids": query["sample_ids"], "values": replay.tolist()},
    }


def ridge_no_refit(data_dir: Path) -> dict:
    """The same folds, scores and choice. The recipe has no final model, and it writes each
    pipeline in full, so no parameter replaces another."""
    anchor = ridge_candidates(data_dir)
    del anchor["replay"], anchor["provenance"]["cross_checks"]["max_abs_replay"]
    anchor["selection"]["selected_patch"] = {}
    return anchor


DERIVATIONS = {
    "native.ridge.candidates": ridge_candidates,
    "native.ridge.no_refit": ridge_no_refit,
}


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    for scenario_id, derive in DERIVATIONS.items():
        anchor = derive(root / "data")
        path = root / "anchors" / f"{scenario_id}.json"
        path.write_text(json.dumps(anchor, indent=1) + "\n")
        print(path)


if __name__ == "__main__":
    main()

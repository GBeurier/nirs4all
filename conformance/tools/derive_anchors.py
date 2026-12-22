"""Derive scenario anchors by composing Methods (n4m) calls directly.

This is an offline anchor tool, not part of any SDK test run. It recomputes each
scenario's expected values without the DAG: it applies the declared folds or
split, fits each owner operator on the exact training rows, and predicts the
held-out rows. Methods has qualified these operators against independent
references, so the composition checks the DAG wiring (fold membership, refit
pool, ordering, merge order). The stored output is the regression anchor
against which every SDK is compared. Rerun it after an intentional owner
change, and review the diff before committing the new values.

    python derive_anchors.py [<scenarios-dir>]
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

import n4m.roles as roles
import numpy as np

PACK = Path(__file__).resolve().parents[1]


def provenance(method: str) -> dict:
    return {
        "method": method,
        "tool": "tools/derive_anchors.py",
        "owners": {"nirs4all-methods": version("nirs4all-methods")},
    }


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

    def fit_predict(fit_rows, rows, alpha):
        scale = roles.StandardScale().fit(x[fit_rows])
        model = roles.Ridge(alpha=alpha).fit(scale.transform(x[fit_rows]), y[fit_rows])
        return np.asarray(model.predict(scale.transform(rows))).ravel()

    candidates = []
    for alpha in (0.25, 4.0, 16.0):
        oof = {}
        for label in labels:
            fit_rows = [i for i in train if folds[i] != label]
            held = [i for i in train if folds[i] == label]
            for i, value in zip(held, fit_predict(fit_rows, x[held], alpha), strict=True):
                oof[ids[i]] = float(value)
        rmse = float(np.sqrt(np.mean([(oof[ids[i]] - y[i]) ** 2 for i in train])))
        candidates.append({"patch": {"alpha": alpha}, "rmse": rmse, "oof": oof})
    ranked = sorted(candidates, key=lambda c: c["rmse"])
    best = ranked[0]
    replay = fit_predict(train, np.asarray(query["x"], dtype=float), best["patch"]["alpha"])
    return {
        "provenance": provenance("owner-composition"),
        "selection": {
            "ranked_scores": [c["rmse"] for c in ranked],
            "selected_patch": best["patch"],
        },
        "oof": best["oof"],
        "replay": {"sample_ids": query["sample_ids"], "values": replay.tolist()},
    }


def moment_stack(data_dir: Path) -> dict:
    # MomentStack is a composed Methods role. Its inner folds are owner
    # internals, so the anchor keeps the catalogue's stored cold predictions.
    fixture = PACK.parent / "tests/parity/fixtures/native_stack.json"
    stored = json.loads(fixture.read_text())
    return {
        "provenance": {
            "method": "stored-catalogue-anchor",
            "source": "nirs4all-core/tests/parity/fixtures/native_stack.json#cold_predictions",
        },
        "replay": {
            "sample_ids": stored["query"]["sample_ids"],
            "values": stored["cold_predictions"],
        },
    }


def portable_dense(data_dir: Path):
    data = json.loads((data_dir / "portable_dense_40x28.json").read_text())
    x = np.asarray(data["X"], dtype=float).reshape(data["rows"], data["cols"])
    y = np.asarray(data["y"], dtype=float)
    ((train, held),) = list(roles.KennardStone(test_size=0.3).split(x))
    return x, y, [int(i) for i in train], [int(i) for i in held]


def snv_savgol(x):
    snv = roles.SNV().fit(x).transform(x)
    savgol = roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=0, mode="interp")
    return np.asarray(savgol.fit(snv).transform(snv))


def pls_range(data_dir: Path) -> dict:
    x, y, train, held = portable_dense(data_dir)
    features = snv_savgol(x)
    variants = []
    for count in (2, 4, 6, 8, 10):
        model = roles.PLSRegression(n_components=count).fit(features[train], y[train])
        predicted = np.asarray(model.predict(features[held])).ravel()
        rmse = float(np.sqrt(np.mean((predicted - y[held]) ** 2)))
        variants.append({"n_components": count, "rmse": rmse, "predictions": predicted.tolist()})
    winner = min(range(len(variants)), key=lambda i: variants[i]["rmse"])
    return {
        "provenance": provenance("owner-composition"),
        "split": {"train": train, "validation": held},
        "variants": variants,
        "selected_index": winner,
    }


def branch_features(data_dir: Path) -> dict:
    x, y, train, held = portable_dense(data_dir)
    snv = np.asarray(roles.SNV().fit(x).transform(x))
    savgol = np.asarray(
        roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=0, mode="interp").fit(x).transform(x)
    )
    merged = np.hstack([snv, savgol])
    model = roles.PLSRegression(n_components=4).fit(merged[train], y[train])
    predicted = np.asarray(model.predict(merged[held])).ravel()
    rmse = float(np.sqrt(np.mean((predicted - y[held]) ** 2)))
    return {
        "provenance": provenance("owner-composition"),
        "split": {"train": train, "validation": held},
        "variants": [{"n_components": 4, "rmse": rmse, "predictions": predicted.tolist()}],
        "selected_index": 0,
    }


DERIVATIONS = {
    "native.ridge.candidates": ridge_candidates,
    "native.stack.moment_ridge": moment_stack,
    "portable.pls.range_sweep": pls_range,
    "portable.branch.merge_features": branch_features,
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

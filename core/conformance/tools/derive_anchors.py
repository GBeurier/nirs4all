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
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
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


def reference_split(x, test_size=0.3):
    """Kennard and Stone (1969): the two farthest rows, then the max-min row."""
    distance = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    train = [int(i) for i in np.unravel_index(distance.argmax(), distance.shape)]
    while len(train) < len(x) - int(np.ceil(len(x) * test_size)):
        rest = [i for i in range(len(x)) if i not in train]
        train.append(rest[int(distance[np.ix_(rest, train)].min(1).argmax())])
    return train, [i for i in range(len(x)) if i not in train]


def reference_snv(x):
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)


def reference_savgol(x):
    return savgol_filter(x, 11, 2, mode="interp", axis=1)


def portable_checks(x, y, train, held, features, variants) -> dict:
    """Split and PLS holdout predictions of every variant against the reference."""
    assert (train, held) == reference_split(x), "Kennard-Stone rows"
    predicted = [
        PLSRegression(v["n_components"]).fit(features[train], y[train]).predict(features[held]).ravel()
        for v in variants
    ]
    return cross_checks(
        predictions=([v["predictions"] for v in variants], predicted),
        rmse=([v["rmse"] for v in variants], [np.sqrt(np.mean((p - y[held]) ** 2)) for p in predicted]),
    )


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


def moment_stack(data_dir: Path) -> dict:
    """Keep the catalogue's stored cold predictions, after computing the nested stack.

    The inner folds deal the training rows, sorted by ID, in turn (DAG-ML K-fold).
    The meta-model is a Ridge on scaled base predictions, as Methods does by default."""
    fixture = PACK.parent / "tests/parity/fixtures/native_stack.json"
    stored = json.loads(fixture.read_text())
    ids, x, y, train, _, _, query = native_dense(data_dir)
    assert stored["query"]["sample_ids"] == query["sample_ids"]
    rows = sorted(train, key=lambda i: ids[i])
    alphas, inner = (0.25, 16.0), np.arange(len(rows)) % 2
    x, y = x[rows], y[rows]
    meta = np.empty((len(rows), len(alphas)))
    for fold in (0, 1):
        fit, held = inner != fold, inner == fold
        for j, alpha in enumerate(alphas):
            meta[held, j] = reference_ridge(alpha).fit(x[fit], y[fit]).predict(x[held])
    refitted = [reference_ridge(alpha).fit(x, y).predict(np.asarray(query["x"], dtype=float)) for alpha in alphas]
    replay = reference_ridge(0.75).fit(meta, y).predict(np.column_stack(refitted))
    return {
        "provenance": {
            "method": "stored-catalogue-anchor",
            "source": "nirs4all-core/tests/parity/fixtures/native_stack.json#cold_predictions",
            "tool": "tools/derive_anchors.py",
            "cross_checks": cross_checks(replay=(stored["cold_predictions"], replay)),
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
    checks = portable_checks(x, y, train, held, reference_savgol(reference_snv(x)), variants)
    return {
        "provenance": provenance("owner-composition", checks),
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
    variants = [{"n_components": 4, "rmse": rmse, "predictions": predicted.tolist()}]
    checks = portable_checks(x, y, train, held, np.hstack([reference_snv(x), reference_savgol(x)]), variants)
    return {
        "provenance": provenance("owner-composition", checks),
        "split": {"train": train, "validation": held},
        "variants": variants,
        "selected_index": 0,
    }


DERIVATIONS = {
    "native.ridge.candidates": ridge_candidates,
    "native.ridge.no_refit": ridge_no_refit,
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

"""Data, fold sets and anchors of the repeated cross-validation scenarios.

    python derive_repeated_cv.py [<scenarios-dir>]

A fold set is a DAG-ML `FoldSet` with `partition_mode: resampled`: a sample can
be validated several times, once or never. The anchors are direct Methods fits
(`n4m.roles`), one per fold, checked against scikit-learn. `rmse` is the mean
over the repetitions of the RMSE of all the predictions of each one. Folds that
do not hold out every row once are one repetition. `average_rmse` is the RMSE of
the mean prediction of each sample.
"""

from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from derive_registry_scenarios import cv_rmse
from n4m import roles
from sklearn.cross_decomposition import PLSRegression

PACK = Path(__file__).resolve().parents[1]
COMPONENTS = 2
ROWS = 12
FOLDS = {
    # Two repeats of three folds: every row is validated twice.
    "two_repeats": [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [0, 4, 8, 11], [1, 3, 5, 9], [2, 6, 7, 10]],
    # Rows 3, 9 and 11 are trained on but never validated; the others 1, 2 or 3 times.
    "unequal_visits": [[0, 1, 2, 4], [5, 6, 7], [0, 5, 8], [1, 2, 6, 10], [0, 6, 8]],
    # Row 11 is in the declared population but in no fold.
    "row_outside_folds": [[0, 1, 2, 3], [4, 5, 6, 7], [0, 5, 8, 9], [1, 2, 6, 10]],
}
OUTSIDE = {"row_outside_folds": [11]}
# The rows of the partition `val` of the scenario `native.validation_rows.holdout`.
VALIDATION = [1, 6, 8]


def rmse(errors) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    record = json.loads((root / "data/native_dense_14x3.json").read_text())["dataset"]
    query = json.loads((root / "data/native_dense_14x3.query.json").read_text())
    ids = record["sample_ids"][:ROWS]
    x = np.asarray(record["sources"][0]["array"]["values"], dtype=float)[:ROWS]
    y = np.asarray(record["y"]["values"], dtype=float).ravel()[:ROWS]
    asked = np.asarray(query["x"], dtype=float)
    (root / "data/repeated_cv_12x3.json").write_text(
        json.dumps({"sample_ids": ids, "x": x.tolist(), "y": y.tolist()}) + "\n"
    )
    worst = 0.0

    def fit_predict(rows, features):
        nonlocal worst
        native = roles.PLSRegression(n_components=COMPONENTS, scale_x=True, scale_y=True).fit(x[rows], y[rows])
        values = np.asarray(native.predict(features)).ravel()
        reference = PLSRegression(COMPONENTS, tol=1e-14, max_iter=9999).fit(x[rows], y[rows]).predict(features)
        worst = max(worst, float(np.abs(values - reference.ravel()).max()))
        return values

    for name, held in FOLDS.items():
        folds, visits, records = [], {}, {}
        named = [i for i in range(ROWS) if i not in OUTSIDE.get(name, [])]
        for index, validation in enumerate(held):
            train = [i for i in named if i not in validation]
            folds.append({
                "fold_id": f"fold{index}",
                "train_sample_ids": [ids[i] for i in train],
                "validation_sample_ids": [ids[i] for i in validation],
                **({"metadata": {"repetition": 1}} if name == "two_repeats" and index >= 3 else {}),
            })
            values = fit_predict(train, x[validation])
            records[f"fold{index}"] = {ids[i]: float(v) for i, v in zip(validation, values, strict=True)}
            for i, value in zip(validation, values, strict=True):
                visits.setdefault(i, []).append(float(value))
        fold_set = {"id": name, "sample_ids": ids, "partition_mode": "resampled", "folds": folds}
        (root / f"data/repeated_cv.{name}.folds.json").write_text(json.dumps(fold_set, indent=1) + "\n")
        averages = {i: float(np.mean(visits[i])) for i in sorted(visits)}
        anchor = {
            "provenance": {
                "kind": "owner-composition",
                "source": "tools/derive_repeated_cv.py: one n4m.roles.PLSRegression fit per fold and one on the rows that a fold names",
                "nirs4all_methods": version("nirs4all-methods"),
                "scikit_learn": version("scikit-learn"),
            },
            "folds": records,
            "average": {ids[i]: value for i, value in averages.items()},
            "rmse": cv_rmse(held, [list(records[fold].values()) for fold in records], y, named),
            "average_rmse": rmse([averages[i] - y[i] for i in averages]),
            # Other ways to aggregate, stored to show that the scenario tells them apart.
            "other_scores": {
                "pooled_visits": rmse([v - y[i] for i in visits for v in visits[i]]),
                "mean_of_folds": float(np.mean([
                    rmse([records[f"fold{k}"][ids[i]] - y[i] for i in held[k]]) for k in range(len(held))
                ])),
            },
            "replay": dict(zip(query["sample_ids"], map(float, fit_predict(named, asked)), strict=True)),
        }
        anchor["provenance"]["scikit_learn_max_abs"] = worst
        if name in OUTSIDE:
            # A wrong final model, stored to show that the scenario tells it apart.
            anchor["other_replays"] = {"every_row": dict(zip(query["sample_ids"], map(float, fit_predict(range(ROWS), asked)), strict=True))}
        (root / f"anchors/repeated_cv.{name}.json").write_text(json.dumps(anchor, indent=1) + "\n")
        print(name, anchor["rmse"], anchor["other_scores"], "sklearn", worst)

    # The dataset keeps rows for the validation: one fit without them gives every number.
    held = json.loads((root / "data/native_dense_14x3.json").read_text())
    for row in VALIDATION:
        held["dataset"]["partitions"]["values"][row] = "val"
        held["fold_ids"][row] = None
    (root / "data/native_dense_14x3.validation.json").write_text(json.dumps(held) + "\n")
    worst = 0.0
    kept = [i for i in range(ROWS) if i not in VALIDATION]
    average = dict(zip([ids[i] for i in VALIDATION], map(float, fit_predict(kept, x[VALIDATION])), strict=True))
    named = lambda values: dict(zip(query["sample_ids"], map(float, values), strict=True))  # noqa: E731
    anchor = {
        "provenance": {
            "kind": "owner-composition",
            "source": "tools/derive_repeated_cv.py: one n4m.roles.PLSRegression fit on the rows of the partition `train`",
            "nirs4all_methods": version("nirs4all-methods"),
            "scikit_learn": version("scikit-learn"),
        },
        "average": average,
        "rmse": rmse([average[ids[i]] - y[i] for i in VALIDATION]),
        "replay": named(fit_predict(kept, asked)),
        # A wrong final model, stored to show that the scenario tells it apart.
        "other_replays": {"every_row": named(fit_predict(range(ROWS), asked))},
    }
    anchor["provenance"]["scikit_learn_max_abs"] = worst
    (root / "anchors/native.validation_rows.holdout.json").write_text(json.dumps(anchor, indent=1) + "\n")
    print("validation rows", anchor["rmse"], "sklearn", worst)

    # A fold that trains on one of its own validation rows.
    leaking = json.loads((root / "data/repeated_cv.two_repeats.folds.json").read_text())
    leaking["id"] = "overlap"
    leaking["folds"][0]["train_sample_ids"].insert(0, leaking["folds"][0]["validation_sample_ids"][0])
    (root / "data/repeated_cv.overlap.folds.json").write_text(json.dumps(leaking, indent=1) + "\n")


if __name__ == "__main__":
    main()

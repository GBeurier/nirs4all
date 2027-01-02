"""Data and anchors of the scenarios with copies of training rows and with missing values in a dataset.

    python derive_rows_scenarios.py [<scenarios-dir>]

The expected values use NumPy and scikit-learn only. No nirs4all, DAG-ML or
Methods code runs here. Each anchor also stores what a wrong implementation would
give, to show that the scenario tells the difference.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from derive_registry_scenarios import query_of, record, spectra, write
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PACK = Path(__file__).resolve().parents[1]
FILL = 0.25
MARGIN = 1e-4


def anchor(path, ids, y, folds, train, fit, fits, wrong, query):
    """`fit(rows)` gives the model of these training rows, and `fits` the rows that each model predicts."""

    def oof(fit):
        return {i: float(fit(train[folds[train] != folds[i]]).predict(fits[i : i + 1])[0]) for i in train}

    def rmse(values):
        return float(np.sqrt(np.mean([(values[i] - y[i]) ** 2 for i in train])))

    values = oof(fit)
    score, others = rmse(values), {name: rmse(oof(other)) for name, other in wrong.items()}
    assert all(abs(score - other) > MARGIN for other in others.values()), (path.name, score, others)
    write(path, {
        "provenance": {
            "kind": "independent-reference",
            "source": "tools/derive_rows_scenarios.py: StandardScaler and Ridge of scikit-learn",
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        },
        "selection": {"ranked_scores": [score], "selected_patch": {}},
        "oof": {ids[i]: value for i, value in values.items()},
        "other_scores": others,
        "replay": {"sample_ids": query["sample_ids"], "values": fit(train).predict(np.array(query["filled"])).tolist()},
    }, 1)


def model(x, y):
    return make_pipeline(StandardScaler(), Ridge(1.0)).fit(x, y)


def unlabelled(data: Path, anchors: Path) -> None:
    """A training row without a target: no model learns from it, and it has no score."""
    given = json.loads((data / "native_dense_14x3.null_label.json").read_text())
    rows, own = given["dataset"], given["dataset"]["sources"][0]["array"]["values"]
    x, y = np.array(own, dtype=float), np.array(rows["y"]["values"], dtype=float)
    train = np.array(rows["partitions"]["values"]) == "train"
    lost, known = (np.flatnonzero(train & (np.isnan(y) == empty)) for empty in (True, False))
    folds = np.array(given["fold_ids"], dtype=object)
    query = json.loads((data / "native_dense_14x3.query.json").read_text())

    def filled(value):
        def fit(rows):
            rows = np.concatenate([rows, lost[np.isin(folds[lost], folds[rows])]])
            return model(x[rows], np.where(np.isnan(y), value, y)[rows])
        return fit

    anchor(anchors / "native.rows.null_label.json", rows["sample_ids"], y, folds, known, lambda fit: model(x[fit], y[fit]), x, {
        "zero": filled(0.0), "mean": filled(float(y[known].mean())),
    }, {**query, "filled": query["x"]})


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    data, anchors = out / "data", out / "anchors"
    x, y, ids, folds, parts = spectra(json.loads((data / "portable_dense_40x28.json").read_text()))
    labels, train = np.array(folds, dtype=object), np.flatnonzero(np.array(parts) == "train")
    rng = np.random.default_rng(2612)

    # Eight copies of seven training rows: one row has two. They stand between the other rows.
    copied = train[[1, 4, 9, 9, 16, 22, 27, 33]]
    noisy = np.round(x[copied] + rng.normal(size=(8, x.shape[1])) * x.std(0) * 0.4, 6)
    place = np.argsort(np.concatenate([np.arange(40), copied + 3.5]), kind="stable")
    names = [*ids, *(f"noisy-{number}" for number in range(8))]
    every = np.concatenate([np.arange(40), copied])[place]
    rows = record(np.concatenate([x, noisy])[place], y[every], [names[i] for i in place],
                  [folds[i] for i in every], [parts[i] for i in every], name="copies-48x28")
    rows["origin_ids"] = [ids[i] for i in every]
    rows["copy_of"] = [None if i < 40 else ids[copied[i - 40]] for i in place]
    write(data / "native_spectra_48x28.copies.json", rows)
    query = json.loads((data / "native_spectra_40x28.query.json").read_text())

    def with_copies(fit):
        own = np.isin(copied, fit)
        return model(np.concatenate([x[fit], noisy[own]]), np.concatenate([y[fit], y[copied[own]]]))

    anchor(anchors / "native.rows.copies.json", ids, y, labels, train, with_copies, x, {
        "the_copies_do_not_train": lambda fit: model(x[fit], y[fit]),
        "the_copies_train_every_fold": lambda fit: model(np.concatenate([x[fit], noisy]), np.concatenate([y[fit], y[copied]])),
    }, {**query, "filled": query["x"]})

    # A missing value is null, in training, validation and Test rows, and in the rows of the query.
    holes = rng.random(x.shape) < 0.04
    filled, mean = np.where(holes, FILL, x), np.where(holes, x[train].mean(0), x)
    gaps = record(x, y, ids, folds, parts, name="gaps-40x28")
    gaps["dataset"]["sources"][0]["array"]["values"] = np.where(holes, None, x).tolist()
    write(data / "native_spectra_40x28.gaps.json", gaps)
    query = query_of(x, ids, [30, 5, 2], x[3].tolist())
    asked = np.array(query["x"])
    empty = holes[[30, 5, 2, 3]]
    query["x"] = np.where(empty, None, asked).tolist()
    assert empty.any()
    write(data / "native_spectra_40x28.gaps.query.json", query)
    anchor(anchors / "native.rows.missing_replaced.json", ids, y, labels, train, lambda fit: model(filled[fit], y[fit]), filled, {
        "zero": lambda fit: model(np.where(holes, 0.0, x)[fit], y[fit]),
        "mean": lambda fit: model(mean[fit], y[fit]),
    }, {**query, "filled": np.where(empty, FILL, asked).tolist()})
    wrong = copy.deepcopy(rows)
    test = ids[int(np.flatnonzero(np.array(parts) == "test")[0])]
    at = next(i for i, name in enumerate(rows["copy_of"]) if name)
    wrong["copy_of"][at] = wrong["origin_ids"][at] = test
    wrong["fold_ids"][at] = None
    wrong["dataset"]["y"]["values"][at] = float(y[ids.index(test)])
    write(data / "native_spectra_48x28.copy_of_test.json", wrong)
    unlabelled(data, anchors)
    print(int(holes.sum()), "cells in", int(holes.any(axis=1)[train].sum()), "training rows;", test)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Write the files that the `dataset.*` scenarios read, from data that another scenario has.

`dataset.arrays` holds the rows of `data/native_dense_14x3.json`: the training rows in a NumPy file,
the test rows in a MATLAB file. NumPy and SciPy write them, so the values that a host reads are
known without its reader, and the anchor is the one of `native.ridge.candidates`.

`dataset.aggregate_files` and `host.dataset.aggregate_arrays` hold the scans of some leaves, with `aggregate:
leaf` alone. The folds are those of scikit-learn on the leaves, in the order of their first scans, and the models
are its ridges. No nirs4all or DAG-ML code runs here.

    python conformance/tools/derive_dataset_scenarios.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sklearn
from scipy.io import savemat
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

DATA = Path(__file__).resolve().parents[1] / "scenarios" / "data"
ANCHORS = DATA.parent / "anchors"


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=1) + "\n")


def arrays() -> None:
    record = json.loads((DATA / "native_dense_14x3.json").read_text())
    data, folder = record["dataset"], DATA / "arrays"
    folder.mkdir(exist_ok=True)
    source = data["sources"][0]["array"]
    x, y = np.array(source["values"], dtype=float), np.array(data["y"]["values"])
    parts, names = np.array(data["partitions"]["values"]), np.array(data["sample_ids"])
    config = {"name": data["name"], "task_type": data["task_type"]}
    for part, file, option in (("train", "train.npz", "key"), ("test", "test.mat", "variable")):
        rows = parts == part
        # The columns of a matrix follow each other in the file, and y has one dimension in NumPy.
        if file.endswith(".npz"):
            np.savez_compressed(folder / file, X=np.asfortranarray(x[rows]), y=y[rows])
        else:
            savemat(folder / file, {"X": x[rows], "y": y[rows].reshape(-1, 1)}, do_compression=True)
            content = bytearray((folder / file).read_bytes())
            content[:116] = b"MATLAB 5.0 MAT-file, written by SciPy".ljust(116)  # SciPy writes the date.
            (folder / file).write_bytes(content)
        (folder / f"{part}_ids.csv").write_text("\n".join(["sample_id", *names[rows]]) + "\n")
        config |= {f"{part}_x": file, f"{part}_x_params": {option: "X"}, f"{part}_y": file, f"{part}_y_params": {option: "y"}, f"{part}_group": f"{part}_ids.csv"}
    write_json(folder / "dataset.json", config)
    fold_of = dict(zip(record["origin_ids"], record["fold_ids"], strict=True))
    train = [name for name, fold in fold_of.items() if fold]
    folds = [
        {"fold_id": fold, "train_sample_ids": [name for name in train if fold_of[name] != fold], "validation_sample_ids": [name for name in train if fold_of[name] == fold]}
        for fold in sorted({fold for fold in fold_of.values() if fold})
    ]
    write_json(folder / "folds.json", {"folds": folds})


def leaves() -> None:
    """Eighteen scans of six leaves, mixed. The scans of a leaf are close, so a fold that shares one scores better."""
    draw = np.random.default_rng(8)
    order = ["oak", "elm", "ash", "oak", "yew", "fir", "elm", "box", "ash", "yew", "oak", "box", "fir", "fir", "elm", "yew", "box", "ash"]
    kinds = list(dict.fromkeys(order))
    own = np.array([kinds.index(leaf) for leaf in order])
    x = np.round(draw.normal(size=(6, 5))[own] + 0.05 * draw.normal(size=(18, 5)), 3)
    y = np.round(draw.normal(size=6), 3)[own]
    new = np.round(draw.normal(size=(3, 5)), 3)
    names, bands = [f"scan-{(row * 7 + 3) % 18:02}" for row in range(18)], ["1100", "1200", "1300", "1400", "1500"]

    def made(held: list[np.ndarray]) -> tuple[list[np.ndarray], float]:
        values = [Ridge(0.5).fit(np.delete(x, rows, 0), np.delete(y, rows)).predict(x[rows]) for rows in held]
        return values, float(np.sqrt(np.mean((np.concatenate(values) - y[np.concatenate(held)]) ** 2)))

    held = [np.flatnonzero(np.isin(own, kept)) for _, kept in KFold(3).split(kinds)]
    values, score = made(held)
    cut = made([rows for _, rows in KFold(3).split(x)])[1]
    # `aggregate` gives one prediction for each leaf: the mean of those of its scans.
    of_leaf = {leaf: (found[own[rows] == leaf].mean(), y[own == leaf][0]) for rows, found in zip(held, values, strict=True) for leaf in np.unique(own[rows])}
    by_leaf = float(np.sqrt(np.mean([(mean - measured) ** 2 for mean, measured in of_leaf.values()])))
    assert abs(score - cut) > 0.1, (score, cut)
    final = Ridge(0.5).fit(x, y).predict(new).tolist()
    average = {names[row]: value for rows, found in zip(held, values, strict=True) for row, value in zip(rows, found.tolist(), strict=True)}
    provenance = {
        "method": "independent-reference", "tool": "tools/derive_dataset_scenarios.py", "origin": "KFold and Ridge of scikit-learn",
        "owners": {"numpy": np.__version__, "scikit-learn": sklearn.__version__}, "reason": "values of scikit-learn alone",
    }
    other = {"folds_that_cut_the_leaves": cut}
    query = {"sample_ids": ["new-1", "new-2", "new-3"], "x": new.tolist()}

    # The arrays, and the folds and the values as the route `host` compares them.
    write_json(DATA / "leaves.arrays.json", {"x": x.tolist(), "y": y.tolist(), "sample_ids": names, "metadata": {"leaf": order}, "aggregate": "leaf"})
    write_json(DATA / "leaves.query.json", query)
    write_json(DATA / "leaves.folds.json", {"folds": [
        {"fold_id": f"fold{place}", "train_sample_ids": [name for row, name in enumerate(names) if row not in rows], "validation_sample_ids": [names[row] for row in rows]}
        for place, rows in enumerate(held)
    ]})
    write_json(ANCHORS / "host.dataset.aggregate_arrays.json", {
        "provenance": provenance, "average": average, "rmse": score, "rmse_by_sample": by_leaf, "other_scores": other, "replay": dict(zip(query["sample_ids"], final, strict=True)),
        "folds": {f"fold{place}": {names[row]: value for row, value in zip(rows, found.tolist(), strict=True)} for place, (rows, found) in enumerate(zip(held, values, strict=True))},
    })

    # The same rows in files, the record that they give, and the values as the route `native` compares them.
    folder = DATA / "leaves"
    folder.mkdir(exist_ok=True)
    (folder / "x.csv").write_text("\n".join([";".join(bands), *(";".join(map(repr, row)) for row in x.tolist())]) + "\n")
    (folder / "y.csv").write_text("\n".join(["moisture", *map(repr, y.tolist())]) + "\n")
    (folder / "scans.csv").write_text("\n".join(["sample_id;leaf", *(f"{name};{leaf}" for name, leaf in zip(names, order, strict=True))]) + "\n")
    write_json(folder / "dataset.json", {"name": "leaves", "train_x": "x.csv", "train_y": "y.csv", "train_group": "scans.csv", "aggregate": "leaf"})
    present = {"dtype": "bool", "shape": [18], "values": [True] * 18}
    write_json(DATA / "leaves.record.json", {
        "schema": "nirs4all.dataset.v4", "schema_version": 4, "origin_ids": order, "fold_ids": [None] * 18,
        "dataset": {
            "source_alignment": "strict", "name": "leaves", "groups": None, "task_type": None,
            "y": {"dtype": "float64", "shape": [18], "values": y.tolist()}, "target_names": ["moisture"], "target_mask": present, "sample_ids": names,
            "sources": [{
                "name": "spectra", "axes": ["sample", "feature"], "axis_units": {}, "axis_coordinates": {}, "feature_names": bands,
                "representation_id": "tabular_numeric", "sample_ids": names, "presence_mask": present,
                "array": {"dtype": "float64", "shape": [18, 5], "values": x.tolist()},
            }],
            "partitions": {"dtype": "<U5", "shape": [18], "values": ["train"] * 18}, "metadata": {"sample_id": names, "leaf": order},
        },
    })
    write_json(ANCHORS / "dataset.aggregate_files.json", {
        "provenance": provenance, "selection": {"ranked_scores": [by_leaf], "value": score, "selected_patch": {}}, "oof": average, "other_scores": other,
        "replay": {"sample_ids": query["sample_ids"], "values": final}, "folds": [sorted(names[row] for row in rows) for rows in held],
    })


if __name__ == "__main__":
    arrays()
    leaves()

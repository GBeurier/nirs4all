#!/usr/bin/env python3
"""Write the files that the `dataset.*` scenarios read, from data that another scenario has.

`dataset.arrays` holds the rows of `data/native_dense_14x3.json`: the training rows in a NumPy file,
the test rows in a MATLAB file. NumPy and SciPy write them, so the values that a host reads are
known without its reader, and the anchor is the one of `native.ridge.candidates`.

    python conformance/tools/derive_dataset_scenarios.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import savemat

DATA = Path(__file__).resolve().parents[1] / "scenarios" / "data"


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


if __name__ == "__main__":
    arrays()

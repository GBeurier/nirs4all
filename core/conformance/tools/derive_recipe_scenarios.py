"""Expected values of `native.transforms.alone` and `native.refit.criteria`, with NumPy and scikit-learn.

Usage: python tools/derive_recipe_scenarios.py scenarios
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from derive_anchors import native_dense, reference_ridge

ALPHAS = (32.0, 0.5, 0.4)


def transforms_alone(root: Path) -> None:
    """SNV, then the scaling of the training rows. The dataset has no target."""
    record = json.loads((root / "data/native_dense_14x3.json").read_text())
    data = record["dataset"]
    data["y"] = None
    data["target_names"] = []
    record["fold_ids"] = [None] * len(data["sample_ids"])
    (root / "data/native_dense_14x3.no_targets.json").write_text(json.dumps(record) + "\n")
    x = np.asarray(data["sources"][0]["array"]["values"], dtype=float)
    rows = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    train = np.asarray(data["partitions"]["values"]) == "train"
    rows = (rows - rows[train].mean(0)) / rows[train].std(0)
    names = np.asarray(data["sample_ids"])
    anchor = {name: {"sample_ids": names[mask].tolist(), "values": rows[mask].tolist()} for name, mask in (("training", train), ("held_out", ~train))}
    (root / "anchors/native.transforms.alone.json").write_text(json.dumps(anchor, indent=1) + "\n")


def refit_criteria(root: Path) -> None:
    """The places of the best variant on the pooled predictions, and on the mean absolute error of the folds."""
    _, x, y, train, folds, labels, _ = native_dense(root / "data")
    pooled, means = [], []
    for alpha in ALPHAS:
        errors = []
        for label in labels:
            fit, held = ([i for i in train if (folds[i] == label) is own] for own in (False, True))
            errors.append(reference_ridge(alpha).fit(x[fit], y[fit]).predict(x[held]) - y[held])
        pooled.append(float(np.sqrt(np.mean(np.concatenate(errors) ** 2))))
        means.append(float(np.mean([np.abs(error).mean() for error in errors])))
    print("native.refit.criteria: refits", [int(np.argmin(pooled)), int(np.argmin(means))], "rmsecv", pooled, "mean of mae", means)


if __name__ == "__main__":
    transforms_alone(Path(sys.argv[1]))
    refit_criteria(Path(sys.argv[1]))

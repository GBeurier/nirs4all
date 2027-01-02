"""Anchors of the scenarios with steps before a splitter.

    python derive_splitter_scenarios.py [<scenarios-dir>]

The expected values use NumPy and scikit-learn only. The splitter reads the spectra after the
steps before it, fitted on all the training rows. The steps of the model learn from the rows of
each fit alone. `other_scores` holds the scores of wrong orders.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import sklearn
from derive_registry_scenarios import kennard_stone, write
from sklearn.cross_decomposition import PLSRegression

PACK = Path(__file__).resolve().parents[1]


def snv(rows, _):
    return (rows - rows.mean(1, keepdims=True)) / rows.std(1, keepdims=True)


def scale(rows, fit):
    return (rows - fit.mean(0)) / fit.std(0)


def through(steps, rows, fit):
    for step in steps:
        rows, fit = step(rows, fit), step(fit, fit)
    return rows


def spxy(x, y, count):
    distance = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    gap = np.abs(y[:, None] - y[None])
    distance = distance / distance.max() + gap / gap.max()
    chosen = list(np.unravel_index(np.argmax(distance), distance.shape))
    while len(chosen) < count:
        rest = [i for i in range(len(x)) if i not in chosen]
        chosen.append(rest[int(np.argmax(distance[np.ix_(rest, chosen)].min(1)))])
    return sorted(int(i) for i in chosen)


CASES = {
    "native.splitter.kennard_stone_after_snv": ([snv], lambda x, y, n: kennard_stone(x, n), [scale]),
    "native.splitter.spxy_after_scaler": ([scale], spxy, [snv]),
}


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    data = json.loads((root / "data/native_spectra_no_folds.json").read_text())["dataset"]
    query = json.loads((root / "data/native_spectra_40x28.query.json").read_text())
    train = [i for i, part in enumerate(data["partitions"]["values"]) if part == "train"]
    ids = [data["sample_ids"][i] for i in train]
    x, y = np.array(data["sources"][0]["array"]["values"])[train], np.ravel(data["y"]["values"])[train]
    rows, fitted = list(range(len(y))), len(y) - math.ceil(0.3 * len(y))
    new = np.array(query["x"])
    for name, (before, split, after) in CASES.items():
        def predict(wanted, fit, steps):
            model = PLSRegression(3, scale=False).fit(through(steps, x[fit], x[fit]), y[fit])
            return np.ravel(model.predict(through(steps, wanted, x[fit])))

        def score(read, steps):
            fit = sorted(int(i) for i in split(read, y, fitted))
            held = [i for i in rows if i not in fit]
            oof = predict(x[held], fit, steps)
            return held, oof, float(np.sqrt(np.mean((oof - y[held]) ** 2)))

        seen = through(before, x, x)
        held, oof, best = score(seen, before + after)
        wrong = {
            "the splitter reads the raw spectra": score(x, before + after)[2],
            "the splitter reads every step": score(through(before + after, x, x), before + after)[2],
            "a step learns from the held rows": float(np.sqrt(np.mean((
                predict_all(through(before + after, x, x), y, held) - y[held]) ** 2))),
        }
        assert all(abs(other - best) > 1e-6 for other in wrong.values()), (best, wrong)
        write(root / f"anchors/{name}.json", {
            "provenance": {"kind": "independent-reference", "source": "tools/derive_splitter_scenarios.py",
                           "numpy": np.__version__, "scikit_learn": sklearn.__version__},
            "selection": {"ranked_scores": [best]},
            "oof": {ids[i]: float(value) for i, value in zip(held, oof, strict=True)},
            "folds": [[ids[i] for i in held]],
            "other_scores": wrong,
            "replay": {"sample_ids": query["sample_ids"],
                       "values": predict(new, rows, before + after).tolist()},
        }, 1)


def predict_all(features, y, held):
    fit = [i for i in range(len(y)) if i not in held]
    return np.ravel(PLSRegression(3, scale=False).fit(features[fit], y[fit]).predict(features[held]))


if __name__ == "__main__":
    main()

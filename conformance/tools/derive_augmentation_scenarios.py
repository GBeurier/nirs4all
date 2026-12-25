"""Data and anchors of the scenarios with `sample_augmentation`.

    python derive_augmentation_scenarios.py [<scenarios-dir>]

The expected values use hashlib, NumPy and scikit-learn only. No nirs4all, DAG-ML or
Methods code runs here. The rule that names the original, the augmenter and the seed of
each copy is written below. Each anchor also stores the scores that a wrong
implementation would give, to show that the scenario tells the difference.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from derive_registry_scenarios import class_scores, kennard_stone, pls_lda, spectra, write
from sklearn.cross_decomposition import PLSRegression

PACK = Path(__file__).resolve().parents[1]
MARGIN = 1e-6


def derive(root, path, label):
    """The first eight bytes of SHA-256 over the root, the path and the label."""
    digest = hashlib.sha256(struct.pack("<Q", root))
    for part in path:
        digest.update(b"\0" + str(part).encode())
    digest.update(b"\xff" + label.encode())
    return struct.unpack("<Q", digest.digest()[:8])[0]


def snv(rows):
    return (rows - rows.mean(1, keepdims=True)) / rows.std(1, keepdims=True)


def draw(name, amount, rows, seed):
    """`rows` in one call: the draws follow their order."""
    normal = np.random.default_rng(seed).normal
    if name == "gaussian":
        return rows + amount * rows.std(1, keepdims=True) * normal(size=rows.shape)
    return rows * (1 + amount * normal(size=(len(rows), 1)))


GAUSS, GAIN = ("gaussian", 0.05, None), ("gain", 0.05, None)


class Step:
    """`sample_augmentation`. Each augmenter is a name, an amount and its own seed or None.
    `balance` gives each group as many rows as the largest has."""

    def __init__(self, augmenters, count=1, *, all_in_turn=False, seed=91, balance=False, wrong=None):
        self.augmenters, self.count, self.all_in_turn = augmenters, count, all_in_turn
        self.seed, self.balance, self.wrong = seed, balance, wrong

    def counts(self, place, ids, labels):
        if not self.balance:
            return dict.fromkeys(ids, self.count)
        sizes, counts = Counter(labels), {}
        for value, size in sizes.items():
            members = [i for i, label in zip(ids, labels, strict=True) if label == value]
            each, rest = divmod(max(sizes.values()) - size, size)
            order = sorted(members, key=lambda i: (derive(self.seed, ["sample_augmentation", place, "extra"], i), i))
            counts.update({i: each + (i in order[:rest]) for i in members})
        return counts

    def copies(self, place, ids, rows, labels):
        """(original, row) of each copy, in the order of the originals."""
        if self.wrong == "same step":
            place = 0
        counts, made = self.counts(place, ids, labels), []
        for i, row in zip(ids, rows, strict=True):
            for number in range(counts[i]):
                label = f"{i}\0{0 if self.wrong == 'same copy' else number}"
                chosen = number if self.all_in_turn else derive(self.seed, ["sample_augmentation", place, "select"], label)
                chosen %= len(self.augmenters)
                name, amount, own = self.augmenters[chosen]
                at = 0 if self.wrong == "same augmenter" else chosen
                seed = derive(self.seed if own is None else own, ["sample_augmentation", place, at], label) >> 11
                made.append((i, draw(name, amount, row[None], seed)[0]))
        return made


class Batch:
    """The registry form: one copy of each original, with one draw for all of them."""

    def __init__(self, augmenter, seed):
        self.augmenter, self.seed = augmenter, seed

    def copies(self, _, ids, rows, __):
        return list(zip(ids, draw(*self.augmenter, rows, self.seed), strict=True))


class Case:
    def __init__(self, record, query, held=None, refit=None, groups=None):
        raw = record["dataset"]
        self.ids, self.x = raw["sample_ids"], np.array(raw["sources"][0]["array"]["values"])
        self.y, self.query = np.array(raw["y"]["values"]), query
        train = [i for i, part in enumerate(raw["partitions"]["values"]) if part == "train"]
        folds = record["fold_ids"]
        self.held = held or [[i for i in train if folds[i] == name] for name in sorted({folds[i] for i in train})]
        self.train, self.refit = train, refit or train
        self.group = dict(zip(self.ids, self.y.tolist() if groups is None else groups, strict=True))

    def rows(self, steps, fit, copy_the_copies=False):
        """Values, targets and originals that the model reads."""
        ids, x, y = [self.ids[i] for i in fit], self.x[fit], list(self.y[fit])
        target, made, place = dict(zip(ids, y, strict=True)), [], 0
        for step in steps:
            if step is snv:
                x = snv(x)
                continue
            count = len(x) if copy_the_copies else len(ids)
            origins = ids + [i for step in made for i in step]
            copies = step.copies(place, origins[:count], x[:count], [self.group[i] for i in origins[:count]])
            made.append([i for i, _ in copies])
            x, y = np.vstack([x, *[row for _, row in copies]]), y + [target[i] for i in made[-1]]
            place += 1
        return x, np.array(y), made

    def run(self, steps, model, **wrong):
        def predict(fit, new):
            x, y, made = self.rows(steps, fit, **wrong)
            return model(x, y, snv(new) if snv in steps else new), [dict(sorted(Counter(origins).items())) for origins in made]

        oof, generated = {}, {}
        for valid in self.held:
            values, made = predict([i for i in self.train if i not in valid], self.x[valid])
            oof.update({self.ids[i]: float(v) for i, v in zip(valid, values, strict=True)})
            generated[min(self.ids[i] for i in valid)] = made
        replay, generated["refit"] = predict(self.refit, np.array(self.query["x"]))
        rows = [i for valid in self.held for i in valid]
        truth, values = self.y[rows], np.array([oof[self.ids[i]] for i in rows])
        score = class_scores(truth, values)["balanced_accuracy"] if model is lda else np.sqrt(np.mean((values - truth) ** 2))
        return float(score), oof, replay.tolist(), generated


def pls(components):
    # NIPALS until it converges, as Methods does.
    return lambda x, y, new: PLSRegression(components, tol=1e-20, max_iter=20000).fit(x, y).predict(new).ravel()


def lda(x, y, new):
    return pls_lda(x, y, new)[0]


def anchor(path, case, steps, wrong, model=pls(4), *, holdout=False):
    score, oof, replay, generated = case.run(steps, model)
    wrong = {name: case.run(other, model, **options)[0] for name, (other, options) in wrong.items()}
    assert all(abs(score - other) > MARGIN for other in wrong.values()), (path.name, score, wrong)
    write(path, {
        "provenance": {
            "kind": "independent-reference",
            "source": "tools/derive_augmentation_scenarios.py: copies by hashlib and NumPy, model of scikit-learn",
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        },
        "selection": {"ranked_scores": [score], "selected_patch": {}},
        "oof": oof,
        # For each fit, named by its first held-out row, and for each step: the copies of each original.
        "generated": generated,
        **({"folds": [sorted(case.ids[i] for i in valid) for valid in case.held]} if holdout else {}),
        "other_scores": wrong,
        "replay": {"sample_ids": case.query["sample_ids"], "values": replay},
    }, 1)
    print("   ", path.stem, score, wrong)
    return score


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    data, anchors = out / "data", out / "anchors"

    def load(name):
        return json.loads((data / f"{name}.json").read_text())

    base, query = load("native_spectra_40x28"), load("native_spectra_40x28.query")
    case = Case(base, query)
    none = ([snv], {})

    def name(end):
        return anchors / f"native.augmentation.{end}.json"

    one = Step([GAUSS], seed=42)
    anchor(name("one"), case, [snv, one], {"no copy": none, "one draw for all rows": ([snv, Batch(GAUSS[:2], 42)], {})})
    turn = Step([GAUSS, GAIN], 3, all_in_turn=True, seed=42)
    turns = {
        "no copy": none,
        "random augmenter": ([snv, Step([GAUSS, GAIN], 3, seed=42)], {}),
        "equal copies": ([snv, Step([GAUSS, GAIN], 3, all_in_turn=True, seed=42, wrong="same copy")], {}),
    }
    in_turn = anchor(name("all_in_turn"), case, [snv, turn], turns)
    own = [("gaussian", 0.05, 7), ("gain", 0.05, 7)]
    anchor(name("random_own_seeds"), case, [snv, Step(own, 2, seed=42)], {
        "own seeds not read": ([snv, Step([GAUSS, GAIN], 2, seed=42)], {}),
        "one draw for two augmenters": ([snv, Step(own, 2, seed=42, wrong="same augmenter")], {}),
        "in turn": ([snv, Step(own, 2, all_in_turn=True, seed=42)], {}),
    })
    noise = Step([GAUSS])
    anchor(name("two_steps"), case, [noise, snv, noise], {
        "one step": ([noise, snv], {}),
        "one draw for two steps": ([noise, snv, Step([GAUSS], wrong="same step")], {}),
        "copies of copies": ([noise, snv, noise], {"copy_the_copies": True}),
    })

    # The same rows in another order. The present draw of the registry form gives another score.
    order = np.random.default_rng(1).permutation(40).tolist()
    moved = copy.deepcopy(base)
    raw = moved["dataset"]
    for holder, key in ((moved, "origin_ids"), (moved, "fold_ids"), (raw, "sample_ids"), (raw["sources"][0], "sample_ids"),
                        (raw["sources"][0]["array"], "values"), (raw["y"], "values"), (raw["partitions"], "values")):
        holder[key] = [holder[key][i] for i in order]
    write(data / "native_spectra_40x28.row_order.json", moved)
    batch = [Case(rows, query).run([snv, Batch(GAUSS[:2], 42)], pls(4))[0] for rows in (base, moved)]
    assert abs(batch[0] - batch[1]) > MARGIN
    assert abs(anchor(name("row_order"), Case(moved, query), [snv, turn], turns) - in_turn) < 1e-12

    first, second = Batch(("gaussian", 0.01), 1), Batch(("gain", 0.01), 2)
    anchor(anchors / "native.registry.two_appending_augmenters.json", case, [snv, first, second], {
        "one augmenter": ([snv, first], {}), "copies of copies": ([snv, first, second], {"copy_the_copies": True}),
    }, pls(2))

    # Kennard-Stone of the training rows, then two copies before the SNV.
    x, y, ids, _, parts = spectra(load("portable_dense_40x28"))
    train = [i for i in range(40) if parts[i] == "train"]
    chosen = [train[k] for k in kennard_stone(x[train], len(train) - math.ceil(0.3 * len(train)))]
    split = Case(load("native_spectra_no_folds"), query, [[i for i in train if i not in chosen]], chosen)
    twice = Step([GAUSS], 2, seed=42)
    anchor(anchors / "native.augmentation.splitter.json", split, [twice, snv], {"no copy": none, "after the SNV": ([snv, twice], {})}, holdout=True)

    # The classes and the sites have three sizes in each fit.
    balanced, mixed = Step([GAUSS], seed=42, balance=True), Step([GAUSS, GAIN], seed=42, balance=True)
    anchor(name("balance_classes"), Case(load("native_spectra_classes"), query), [balanced], {"no copy": ([], {})}, lda)
    sites = load("native_sites_40x28")
    column = sites["dataset"]["metadata"]["site"]
    anchor(name("balance_metadata"), Case(sites, query, groups=column), [snv, mixed], {"no copy": none, "one copy each": ([snv, Step([GAUSS, GAIN], seed=42)], {})})


if __name__ == "__main__":
    main()

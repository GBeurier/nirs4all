"""Data and anchors of the scenarios whose sources measured a sample another number of times.

    python derive_scans_scenarios.py [<scenarios-dir>]

The expected values use NumPy and scikit-learn only. No nirs4all, DAG-ML or
Methods code runs here. Each anchor also stores what a wrong implementation would
give, to show that the scenario tells the difference.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from derive_metadata_scenarios import rmse, snv
from derive_registry_scenarios import record, source, spectra, weighted_pls, write
from sklearn.linear_model import Ridge

PACK = Path(__file__).resolve().parents[1]
# A mistake moves the RMSE by 1e-4 or more, and the tolerance is 1e-10.
MARGIN = 1e-4
#: The bands of each source in the table of the shared spectra, and its scans of a sample.
SOURCES = {"mir": (slice(0, 10), 2), "raman": (slice(10, 18), 3)}


def scan(x, sample, number, name):
    """One scan of a sample: another gain, and a wave of its own."""
    bands = np.arange(x.shape[1])
    shift = 1.7 * number + (0.4 if name == "raman" else 0.0)
    return x[sample] * (1 + 0.02 * number) + 0.08 * np.sin(0.7 * sample + 1.3 * bands + shift)


def measured(x, samples, lost):
    """For each source, its scans in a mixed order: the sample and the values of each one."""
    tables = {}
    for name, (columns, count) in SOURCES.items():
        rows = [(i, scan(x[:, columns], i, r, name)) for i in samples for r in range(count) if (name, i, r) not in lost]
        tables[name] = [rows[k] for k in sorted(range(len(rows)), key=lambda k: (k * 37 + 11) % 101)]
    return tables


def with_scans(rows, tables, ids, join):
    """The record `rows` of the samples, with the scans of each source and the way to join them."""
    rows["dataset"]["sources"] = [
        source(name, np.array([values for _, values in table]), [ids[i] for i, _ in table]) for name, table in tables.items()
    ]
    rows["dataset"]["repetitions"] = {"join": join}
    return rows


def of(tables, name, sample):
    """The scans of a sample, in the order of their rows."""
    return [values for i, values in tables[name] if i == sample]


def mean(tables, samples):
    rows = [np.hstack([snv(None, np.mean(of(tables, name, i), axis=0)[None])[0] for name in tables]) for i in samples]
    return np.array(rows), np.array(samples), [str(i) for i in samples]


def combinations(tables, samples):
    rows, owners, names = [], [], []
    for i in samples:
        for choice in itertools.product(*(enumerate(of(tables, name, i)) for name in tables)):
            rows.append(np.hstack([snv(None, values[None])[0] for _, values in choice]))
            owners.append(i)
            names.append("+".join(f"{name}_{k + 1}" for name, (k, _) in zip(tables, choice, strict=True)))
    return np.array(rows), np.array(owners), names


def ridge(y):
    return lambda rows, owners, asked: Ridge(0.5).fit(rows, y[owners]).predict(asked)


def pls(y, weigh):
    """Four components. The rows of a sample weigh as one row, or each row weighs one."""
    def predict(rows, owners, asked):
        count = np.array([np.sum(owners == i) for i in owners])
        return weighted_pls(rows, y[owners], asked, 1 / count if weigh else np.ones(len(rows)), 4, reference=True)
    return predict


def outcome(table, new, y, folds, train, fit):
    """Out-of-fold predictions of the rows, their error by sample, and the predictions of the new rows."""
    rows, owners, _ = table
    oof = np.full(len(rows), np.nan)
    for label in sorted({folds[i] for i in train}):
        learn = np.array([i in train and folds[i] != label for i in owners])
        held = np.array([i in train and folds[i] == label for i in owners])
        assert not set(owners[learn]) & set(owners[held])
        oof[held] = fit(rows[learn], owners[learn], rows[held])
    learn = np.isin(owners, train)
    error = rmse([oof[owners == i].mean() - y[i] for i in train])
    return oof, error, fit(rows[learn], owners[learn], new[0])


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    data, anchors = out / "data", out / "anchors"
    x, y, ids, folds, parts = spectra(json.loads((data / "portable_dense_40x28.json").read_text()))
    every, train = list(range(40)), [i for i in range(40) if parts[i] == "train"]
    # Six samples lack one or two scans of the raman source, so a sample has two, four or six pairs.
    lost = {("raman", 3, 2), ("raman", 8, 0), ("raman", 8, 1), ("raman", 21, 1), ("raman", 30, 2), ("raman", 30, 0), ("raman", 33, 1), ("raman", 17, 2)}
    asked = [28, 5, 39]
    new_ids = [f"new-{i:02}" for i in range(40)]
    tables = measured(x, every, lost)
    new = measured(x, asked, {("raman", 5, 1)})
    fold = np.array(folds, dtype=object)

    for name, made in (("mean", mean), ("combinations", combinations)):
        rows = with_scans(record(x, y, ids, folds, parts, name="scans-2x3"), tables, ids, name)
        write(data / f"native_scans_2x3.{name}.json", rows)
        query = record(x[asked], np.zeros(3), [new_ids[i] for i in asked], [None] * 3, ["predict"] * 3, name="new-scans")
        query["dataset"] |= {"y": None, "partitions": {"dtype": "<U7", "shape": [3], "values": ["predict"] * 3}}
        write(data / f"native_scans_2x3.{name}.query_record.json", with_scans(query, new, new_ids, name))

        table, fresh = made(tables, every), made(new, asked)
        named = lambda table, ids: [ids[i] if name == "mean" else f"{ids[i]}:{pair}" for i, pair in zip(table[1], table[2], strict=True)]
        own, owners = named(table, ids), table[1]
        cells = lambda values: [values[i] for i in owners]
        joined = {"sample_ids": own, "partitions": {"values": cells(parts)}, "y": {"values": cells(y.tolist())}}
        joined |= {} if name == "mean" else {"independent_unit_ids": cells(ids)}
        write(data / f"native_scans_2x3.{name}.samples.json", {"dataset": joined, "fold_ids": cells(folds)})

        model = ridge(y) if name == "mean" else pls(y, weigh=True)
        oof, error, replay = outcome(table, fresh, y, fold, train, model)
        first = lambda tables, samples: mean({n: [(i, of(tables, n, i)[0]) for i in samples] for n in tables}, samples)
        others = {"first_scan": outcome(first(tables, every), first(new, asked), y, fold, train, model)[1]}
        if name == "mean":
            others["every_pair"] = outcome(combinations(tables, every), combinations(new, asked), y, fold, train, model)[1]
        else:
            others["every_row_counts_one"] = outcome(table, fresh, y, fold, train, pls(y, weigh=False))[1]
            others["mean_scan"] = outcome(mean(tables, every), mean(new, asked), y, fold, train, model)[1]
        print("   ", error, others)
        assert all(abs(error - other) > MARGIN for other in others.values())
        write(anchors / f"native.scans.{name}.json", {
            "provenance": {
                "kind": "independent-reference",
                "source": "tools/derive_scans_scenarios.py: the join, SNV and the weighted PLS in NumPy, Ridge of scikit-learn",
                "numpy": np.__version__, "scikit_learn": sklearn.__version__,
            },
            "selection": {"ranked_scores": [error], "selected_patch": {}},
            "oof": {own[k]: float(oof[k]) for k in range(len(own)) if owners[k] in train},
            "other_scores": others,
            "replay": {"sample_ids": named(fresh, new_ids), "values": replay.tolist()},
        }, 1)


if __name__ == "__main__":
    main()

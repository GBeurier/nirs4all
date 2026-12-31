"""Data and anchors of the scenarios with several sources and with repeated scans.

    python derive_source_scenarios.py [<scenarios-dir>]

The expected values use NumPy and scikit-learn only. No nirs4all, DAG-ML or
Methods code runs here. Each block of columns is prepared alone, with the steps
written below, and the model reads the blocks side by side. Each anchor also
stores what a wrong implementation would give, to show that the scenario tells
the difference.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from derive_metadata_scenarios import msc, pls, rmse, scale, snv
from derive_registry_scenarios import record, source, spectra, write
from sklearn.linear_model import Ridge

PACK = Path(__file__).resolve().parents[1]
# The scans of a sample are close: a mistake moves the RMSE by 3e-4 or more, and the tolerance is 1e-10.
MARGIN = 2e-4
PROVENANCE = {
    "kind": "independent-reference",
    "source": "tools/derive_source_scenarios.py: steps of each block in NumPy, model of scikit-learn",
    "numpy": np.__version__, "scikit_learn": sklearn.__version__,
}


def predict(blocks, chains, y, rows, new):
    """`chains` has the steps of each block. Every step learns from `rows` of its block."""
    train, asked = [], []
    for block, chain, others in zip(blocks, chains, new, strict=True):
        fit = block[rows]
        for step in chain:
            fit, others = step(fit, fit), step(fit, others)
        train.append(fit)
        asked.append(others)
    return pls(np.hstack(train), y[rows], np.hstack(asked))


def predict_present(blocks, chains, y, rows, new):
    """As `predict`, when a row of NaN is a sample that the block lacks. The steps learn from the
    other rows. The model reads 0 for this row, and after each block 1 for the rows that it has."""
    has = lambda table: ~np.isnan(table[:, 0])

    def whole(table, made):
        out = np.zeros((len(table), made.shape[1] + 1))
        out[has(table), :-1], out[has(table), -1] = made, 1.0
        return out

    train, asked = [], []
    for block, chain, others in zip(blocks, chains, new, strict=True):
        fit, query = block[rows][has(block[rows])], others[has(others)]
        for step in chain:
            fit, query = step(fit, fit), step(fit, query)
        train.append(whole(block[rows], fit))
        asked.append(whole(others, query))
    return pls(np.hstack(train), y[rows], np.hstack(asked))


class Case:
    """Declared folds, refit and replay."""

    predict = staticmethod(predict)

    def __init__(self, ids, y, folds, parts, new_ids):
        self.ids, self.y, self.folds = np.array(ids), np.array(y, dtype=float), np.array(folds, dtype=object)
        self.train, self.new_ids = np.flatnonzero(np.array(parts) == "train"), new_ids

    def run(self, blocks, chains, new):
        oof = {}
        for label in sorted(set(self.folds[self.train])):
            rows, held = (self.train[(self.folds[self.train] == label) == side] for side in (False, True))
            values = self.predict(blocks, chains, self.y, rows, [block[held] for block in blocks])
            oof.update(zip(held, values, strict=True))
        values = np.array([oof[i] for i in self.train])
        return {
            "rmse": rmse(values - self.y[self.train]),
            "oof": dict(zip(self.ids[self.train].tolist(), values.tolist(), strict=True)),
            "replay": self.predict(blocks, chains, self.y, self.train, new).tolist(),
        }

    def anchor(self, path, form, wrong):
        result = self.run(*form)
        wrong = {name: self.run(*other)["rmse"] for name, other in wrong.items()}
        assert all(abs(result["rmse"] - other) > MARGIN for other in wrong.values()), (path.name, result["rmse"], wrong)
        write(path, {
            "provenance": PROVENANCE,
            "selection": {"ranked_scores": [result["rmse"]], "selected_patch": {}},
            "oof": result["oof"],
            "other_scores": wrong,
            "replay": {"sample_ids": self.new_ids, "values": result["replay"]},
        }, 1)
        print("   ", result["rmse"], wrong)


def stack_present(case, blocks, chains, new):
    """One PLS on each block, which learns from the rows that the block has, then a ridge on their
    predictions. A row that the block lacks has the prediction 0 beside a column that says it."""
    has = lambda table: ~np.isnan(table[:, 0])

    def table(rows, asked):
        columns = []
        for block, chain, query in zip(blocks, chains, asked, strict=True):
            kept, there = rows[has(block[rows])], has(query)
            made = np.zeros(len(query))
            made[there] = predict([block], [chain], case.y, kept, [query[there]])
            columns += [made, there]
        return np.column_stack(columns).astype(float)

    def of(rows, asked, folds):
        learned = np.zeros((len(case.y), 2 * len(blocks)))
        for fit, out in folds:
            learned[out] = table(fit, [block[out] for block in blocks])
        return Ridge(0.5).fit(learned[rows], case.y[rows]).predict(table(rows, asked))

    def halves(rows):
        rows = np.array(sorted(rows, key=lambda row: case.ids[row]))
        return [(rows[1 - k :: 2], rows[k::2]) for k in (0, 1)]

    held, oof = case.folds[case.train], np.zeros(len(case.y))
    declared = [(case.train[held != label], case.train[held == label]) for label in sorted(set(held))]
    for fit, out in declared:
        oof[out] = of(fit, [block[out] for block in blocks], halves(fit))
    return oof[case.train], of(case.train, new, declared)


def sources(data: Path, anchors: Path) -> None:
    """The three sources of `dense_three_sources.json`, each with its rows in its own order."""
    record, query = (json.loads((data / f"dense_three_sources{end}.json").read_text()) for end in ("", ".query_record"))
    raw = record["dataset"]

    def matrix(part, ids):
        place = {name: i for i, name in enumerate(part["sample_ids"])}
        return np.array(part["array"]["values"], dtype=float)[[place[name] for name in ids]]

    new_ids = query["dataset"]["sample_ids"]
    case = Case(raw["sample_ids"], raw["y"]["values"], record["fold_ids"], raw["partitions"]["values"], new_ids)
    blocks = [matrix(part, raw["sample_ids"]) for part in raw["sources"]]
    new = [matrix(part, new_ids) for part in query["dataset"]["sources"]]
    # New rows give the sources by name: the file has them in another order.
    query["dataset"]["sources"].reverse()
    write(data / "dense_three_sources.reversed.query_record.json", query)

    # A model that is trained again reads the same training rows, and other test rows.
    other = copy.deepcopy(record)
    parts = dict(zip(raw["sample_ids"], raw["partitions"]["values"], strict=True))
    for part in other["dataset"]["sources"]:
        values = part["array"]["values"]
        part["array"]["values"] = [
            row if parts[name] == "train" else [1.5 * v for v in row] for name, row in zip(part["sample_ids"], values, strict=True)
        ]
    write(data / "dense_three_sources.other_test.json", other)

    whole, new_whole = [np.hstack(blocks)], [np.hstack(new)]
    each = (blocks, [[snv]] * 3, new)
    joined = (whole, [[snv]], new_whole)
    plain = (blocks, [[]] * 3, new)
    first = (blocks[:1], [[snv]], new[:1])
    case.anchor(anchors / "native.sources.by_source.json", each, {"joined_first": joined, "no_step": plain, "first_source": first})
    case.anchor(anchors / "native.sources.model_only.json", plain, {"first_source": (blocks[:1], [[]], new[:1])})
    case.anchor(anchors / "native.sources.merge_first.json", joined, {"each_source_alone": each})
    named = [[], [scale, snv], [msc]]
    turned = [blocks[1], blocks[0], blocks[2]], named, [new[1], new[0], new[2]]
    case.anchor(anchors / "native.sources.named.json", (blocks, named, new), {"first_two_exchanged": turned, "no_step": plain})
    before = [[snv], [snv, msc], [snv]]
    case.anchor(anchors / "native.sources.step_before.json", (blocks, before, new), {"without_the_step_before": (blocks, [[], [msc], []], new), "without_the_branch": each})


    # The second source lacks a third of the samples, and the third one a few others.
    ids, lost = raw["sample_ids"], {1: range(1, 40, 3), 2: (4, 17, 30)}
    asked = {1: (0,), 2: (1,)}
    for part, rows, names in ((record, lost, ids), (query, asked, new_ids)):
        dataset = part["dataset"]
        part |= {"schema": "nirs4all.dataset.v2", "schema_version": 2}
        dataset["source_alignment"] = "left"
        named = {entry["name"]: entry for entry in dataset["sources"]}
        for k, gone in rows.items():
            entry = named[raw["sources"][k]["name"]]
            absent = {names[i] for i in gone}
            keep = [i for i, name in enumerate(entry["sample_ids"]) if name not in absent]
            entry["sample_ids"] = [entry["sample_ids"][i] for i in keep]
            entry["array"]["values"] = [entry["array"]["values"][i] for i in keep]
            entry["array"]["shape"][0] = len(keep)
    write(data / "dense_three_sources.missing_rows.json", record)
    write(data / "dense_three_sources.missing_rows.query_record.json", query)

    def without(tables, rows, value):
        tables = [table.copy() for table in tables]
        for k, gone in rows.items():
            tables[k][list(gone)] = value
        return tables

    chains = [[snv, scale], [scale], [msc]]
    partial = (without(blocks, lost, np.nan), chains, without(new, asked, np.nan))
    means = [np.nanmean(table, axis=0) for table in partial[0]]
    filled = [[np.where(np.isnan(table), mean, table) for table, mean in zip(part, means, strict=True)] for part in partial[::2]]
    case.predict = predict_present
    wrong = {"every_row_present": (blocks, chains, new), "mean_row": (filled[0], chains, filled[1])}
    case.anchor(anchors / "native.sources.missing_rows.json", partial, wrong)
    del case.predict

    oof, replay = stack_present(case, *partial)
    score = rmse(oof - case.y[case.train])
    wrong = {"every_row_present": rmse(stack_present(case, blocks, chains, new)[0] - case.y[case.train])}
    assert abs(score - wrong["every_row_present"]) > MARGIN
    write(anchors / "native.merge.predictions.missing_rows.json", {
        "provenance": PROVENANCE,
        "selection": {"ranked_scores": [score], "selected_patch": {}},
        "oof": dict(zip(case.ids[case.train].tolist(), oof.tolist(), strict=True)),
        "other_scores": wrong,
        "replay": {"sample_ids": new_ids, "values": replay.tolist()},
    }, 1)
    print("   ", score, wrong)


def bands(data: Path, anchors: Path) -> None:
    """One source of ten wavelengths. The new rows have them from the longest to the shortest, with one more."""
    x, y, ids, folds, parts = spectra(json.loads((data / "portable_dense_40x28.json").read_text()))
    x, nm = x[:, :10], [1000 + 100 * band for band in range(10)]

    def named(raw, wavelengths):
        raw["dataset"]["sources"][0] |= {"axis_units": {"feature": "nm"}, "axis_coordinates": {"feature": wavelengths}}
        return raw

    write(data / "native_bands_40x10.json", named(record(x, y, ids, folds, parts, name="bands-40x10"), nm))
    rows = [5, 39, 17, 28]
    # The band 1450 is between 1500 and 1400, with values that no other band has.
    given, turned = x[rows], [*nm[:4:-1], 1450, *nm[4::-1]]
    read = np.insert(given[:, ::-1], 5, [9.0, -4.0, 7.0, 2.0], axis=1)
    new_ids = [f"new-{row:02}" for row in rows]
    query = named(record(read, np.zeros(4), new_ids, [None] * 4, ["predict"] * 4, name="new-bands"), turned)
    query["dataset"] |= {"y": None, "partitions": {"dtype": "<U7", "shape": [4], "values": ["predict"] * 4}}
    write(data / "native_bands_40x10.query_record.json", query)
    case = Case(ids, y, folds, parts, new_ids)
    right, steps = np.array(case.run([x], [[scale]], [given])["replay"]), [[scale]]
    by_position = {"first_ten_columns": read[:, :10], "last_ten_columns": read[:, 1:], "without_the_new_band": given[:, ::-1]}
    apart = {name: float(np.abs(np.array(case.run([x], steps, [rows])["replay"]) - right).max()) for name, rows in by_position.items()}
    print("    largest error of a reading by position:", apart)
    assert min(apart.values()) > 0.1
    case.anchor(anchors / "native.sources.other_bands.json", ([x], steps, [given]), {"no_step_and_two_bands_less": ([x[:, 2:]], [[]], [given[:, 2:]])})


def series(data: Path, anchors: Path) -> None:
    """Spectra, and a growth curve of two to six observations for each sample."""
    record, query = (json.loads((data / f"dense_three_sources{end}.json").read_text()) for end in ("", ".query_record"))
    raw, asked = record["dataset"], query["dataset"]

    def curves(count, first):
        """The observations of the samples in dataset order: one list of [height, colour] for each."""
        made = []
        for i in range(first, first + count):
            level = float(i * 7 % 11) / 5
            made.append([[round(level + 0.3 * t + 0.1 * (i * t % 3), 6), round(np.cos(0.9 * i + t), 6)] for t in range(2 + i * 5 % 5)])
        return made

    def with_series(part, first):
        dataset = part["dataset"]
        part |= {"schema": "nirs4all.dataset.v2", "schema_version": 2}
        ids, made = dataset["sample_ids"], curves(len(dataset["sample_ids"]), first)
        # The file has the series in another order than the samples.
        order = list(range(len(ids)))[::-1]
        packed = [row for i in order for row in made[i]]
        lengths = [len(made[i]) for i in order]
        numbers = lambda shape, values: {"dtype": "float64", "shape": shape, "values": values}
        dataset["sources"] = [next(entry for entry in dataset["sources"] if entry["name"] == raw_name), {
            "source_kind": "ragged_series", "name": "growth", "sample_ids": [ids[i] for i in order],
            "representation_id": "series_mv", "axes": ["sample", "time", "variable"],
            "array": numbers([len(packed), 2], packed),
            "offsets": {"dtype": "int64", "shape": [len(ids) + 1], "values": [0, *np.cumsum(lengths).tolist()]},
            "time_coordinates": numbers([len(packed)], [float(t) for length in lengths for t in range(length)]),
            "channel_names": ["height", "colour"], "time_unit": "d",
            "presence_mask": {"dtype": "bool", "shape": [len(ids)], "values": [True] * len(ids)},
        }]
        return made

    raw_name = raw["sources"][0]["name"]

    def table(part):
        entry = part["dataset"]["sources"][0]
        place = {name: i for i, name in enumerate(entry["sample_ids"])}
        return np.array(entry["array"]["values"], dtype=float)[[place[name] for name in part["dataset"]["sample_ids"]]]

    made, new = with_series(record, 0), with_series(query, 100)
    write(data / "dense_and_series.json", record)
    write(data / "dense_and_series.query_record.json", query)
    # For each channel: mean, standard deviation, lowest and highest value. Then the number of observations.
    statistics = lambda rows: [f(np.array(rows)[:, k]) for k in (0, 1) for f in (np.mean, np.std, np.min, np.max)]
    summary = lambda curves: np.array([[*statistics(rows), len(rows)] for rows in curves], dtype=float)
    first = lambda curves: np.array([rows[0] for rows in curves], dtype=float)
    case = Case(raw["sample_ids"], raw["y"]["values"], record["fold_ids"], raw["partitions"]["values"], asked["sample_ids"])
    x, other = table(record), table(query)
    form = lambda read: ([x, read(made)], [[snv], []], [other, read(new)])
    turned = ([x, summary(made)[::-1]], [[snv], []], [other, summary(new)[::-1]])
    wrong = {"spectra_alone": ([x], [[snv]], [other]), "first_observation": form(first), "series_of_other_samples": turned}
    case.anchor(anchors / "native.sources.series.json", form(summary), wrong)


def scan(x, r):
    """The scan `r` of each sample: another gain, and a wave of its own."""
    i, j = np.arange(len(x))[:, None], np.arange(x.shape[1])[None, :]
    return x * (1 + 0.01 * r) + 0.02 * np.sin(0.7 * i + 1.3 * j + 2.1 * r)


def scans(x, y, ids, folds, parts, rows, *, name, y_of=lambda i, r: 0.0):
    """One dataset row for each (sample, scan) of `rows`. The column `specimen` names the sample."""
    tables = {r: scan(x, r) for _, r in rows}
    names = [f"scan-{(k * 37 + 11) % 997:03}" for k in range(len(rows))]
    values = np.array([tables[r][i] for i, r in rows])
    y = None if y is None else np.array([y[i] + y_of(i, r) for i, r in rows])
    return {
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": names, "fold_ids": [folds[i] for i, _ in rows],
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": name,
            "sample_ids": names, "sources": [source("spectra", values, names)],
            "y": None if y is None else {"dtype": "float64", "shape": [len(rows)], "values": y.tolist()},
            "groups": None,
            "partitions": {"dtype": "<U7", "shape": [len(rows)], "values": [parts[i] for i, _ in rows]},
            "target_names": ["y"], "task_type": "regression",
            "metadata": {"specimen": [ids[i] for i, _ in rows]},
        },
    }


def repetitions(data: Path, anchors: Path) -> None:
    """Three scans of 10 wavelengths for each of 40 samples."""
    x, y, ids, folds, parts = spectra(json.loads((data / "portable_dense_40x28.json").read_text()))
    x = x[:, :10]
    record = lambda rows, **options: scans(x, y, ids, folds, parts, rows, **options)
    even = [(i, r) for r in range(3) for i in range(40)]
    write(data / "native_scans_40x3.json", record(even, name="scans-40x3"))
    # The new samples: four test samples, whose scans come mixed. The scans of a sample keep their order.
    test = np.flatnonzero(np.array(parts) == "test")
    picks = [int(test[k]) for k in (2, 0, 3, 1)]
    mixed = [(picks[(k * 3 + k // 4) % 4], k // 4) for k in range(12)]
    assert sorted(mixed) == sorted((i, r) for i in picks for r in range(3))
    asked = list(dict.fromkeys(i for i, _ in mixed))

    def query(rows, name):
        new = scans(x, None, ids, [None] * 40, ["predict"] * 40, rows, name="new-scans")
        write(data / name, new)

    query(mixed, "native_scans_40x3.query_record.json")
    case = Case(ids, y, folds, parts, [ids[i] for i in asked])

    def samples(name, left_out=()):
        """The rows that the training must have, for the verifier."""
        keep = [i for i in range(40) if i not in left_out]
        cells = lambda values: {"values": [values[i] for i in keep]}
        ds = {"sample_ids": cells(ids)["values"], "partitions": cells(parts), "y": cells([float(v) for v in y])}
        write(data / name, {"dataset": ds, "fold_ids": [folds[i] for i in keep]})

    samples("native_scans_40x3.samples.json")
    tables = [scan(x, r) for r in range(3)]
    new = [table[asked] for table in tables]
    whole, new_whole = [np.hstack(tables)], [np.hstack(new)]
    plain, each = (tables, [[]] * 3, new), (tables, [[snv]] * 3, new)
    one = (tables[:1], [[]], new[:1])
    mean = ([np.mean(tables, axis=0)], [[]], [np.mean(new, axis=0)])
    case.anchor(anchors / "native.repetitions.to_sources.json", plain, {"first_scan": one, "mean_scan": mean})
    joined = (whole, [[snv]], new_whole)
    case.anchor(anchors / "native.repetitions.step.json", each, {"joined_first": joined, "no_step": plain})

    # Two training samples have two scans, and one has four.
    row = {name: i for i, name in enumerate(ids)}
    short, long = {row["nir-36"], row["nir-20"]}, row["nir-33"]
    uneven = [(i, r) for i, r in even if not (i in short and r == 2)] + [(long, 3)]
    write(data / "native_scans_40x3.uneven.json", record(uneven, name="scans-uneven"))
    case.anchor(anchors / "native.repetitions.truncate.json", (tables[:2], [[]] * 2, new[:2]), {"all_scans": plain})
    kept = copy.copy(case)
    samples("native_scans_40x3.even_samples.json", {*short, long})
    kept.train = np.array([i for i in case.train if i not in {*short, long}])
    kept.anchor(anchors / "native.repetitions.drop.json", plain, {"two_scans": (tables[:2], [[]] * 2, new[:2])})
    broken = record(even, name="scans-folds")
    first = [k for k, (i, _) in enumerate(even) if i == row["nir-36"]]
    broken["fold_ids"][first[1]] = next(f for f in "abc" if f != folds[row["nir-36"]])
    write(data / "native_scans_40x3.split_sample.json", broken)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    sources(out / "data", out / "anchors")
    series(out / "data", out / "anchors")
    bands(out / "data", out / "anchors")
    repetitions(out / "data", out / "anchors")


if __name__ == "__main__":
    main()

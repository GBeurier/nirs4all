"""Anchors of the scenarios whose recipe names its folds by a word, as `split: kfold`.

    python derive_fold_scenarios.py [<scenarios-dir>]

The splitters of scikit-learn make the folds, on the training rows in the order of the dataset, or on
its groups in the order of their first rows. The models are those of scikit-learn, or PLS-LDA in
NumPy, and no nirs4all or DAG-ML code runs here. Each anchor also stores the score of other folds, to
show that the scenario tells them apart.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from derive_registry_scenarios import class_scores, native_anchor, parse, pls_lda, transform, write
from sklearn.model_selection import KFold, RepeatedKFold, StratifiedKFold

PACK = Path(__file__).resolve().parents[1]
MARGIN = 1e-4
SEED = 7


def held_rows(splitter, blocks, labels=None):
    """The rows of `blocks`, lists of rows, that each fold of `splitter` holds out."""
    return [sorted(i for k in held for i in blocks[k]) for _, held in splitter.split(np.zeros(len(blocks)), labels)]


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    data, anchors = out / "data", out / "anchors"

    def read(name):
        return json.loads((data / name).read_text())

    query = read("native_spectra_40x28.query.json")
    rec = read("native_spectra_40x28.json")
    rec["fold_ids"] = [None] * 40
    write(data / "native_spectra_40x28.no_folds.json", rec)
    grouped = read("native_spectra_grouped_no_folds.json")
    train = parse(rec)[3]
    groups = grouped["dataset"]["groups"]["values"]
    whole = [[i for i in train if groups[i] == name] for name in dict.fromkeys(groups[i] for i in train)]
    rows = [[i] for i in train]

    def anchor(name, rec, folds, other):
        def made(held):
            steps, model = [("snv", {})], ("pls", {"n_components": 4})
            return native_anchor(rec, query, steps, model, [{}], "the folds of scikit-learn", held=held, alone=True, scikit_learn=sklearn.__version__)

        found = made(folds)
        score = found["selection"]["ranked_scores"][0]
        found["other_scores"] = {label: made(held)["selection"]["ranked_scores"][0] for label, held in other.items()}
        assert all(abs(score - value) > MARGIN for value in found["other_scores"].values()), (name, score, found["other_scores"])
        found["provenance"]["tool"] = "tools/derive_fold_scenarios.py"
        write(anchors / f"{name}.json", found, 1)

    in_order = held_rows(KFold(4), rows)
    anchor("native.folds.kfold", rec, in_order, {
        "by_sample_name": held_rows(KFold(4), sorted(rows, key=lambda row: rec["dataset"]["sample_ids"][row[0]])),
        "shuffled": held_rows(KFold(4, shuffle=True, random_state=0), rows),
    })
    drawn = held_rows(RepeatedKFold(n_splits=3, n_repeats=2, random_state=SEED), whole)
    anchor("native.folds.shuffled_groups", grouped, drawn, {
        "groups_cut": held_rows(RepeatedKFold(n_splits=3, n_repeats=2, random_state=SEED), rows),
        "one_repeat": drawn[:3],
        "other_seed": held_rows(RepeatedKFold(n_splits=3, n_repeats=2, random_state=0), whole),
    })
    stratified(data, anchors, read("native_spectra_text_classes.accents.json"), query, rows)


def stratified(data, anchors, rec, query, rows):
    """Four cereals of different sizes, learned by PLS-LDA after SNV."""
    ids, train = rec["dataset"]["sample_ids"], [row[0] for row in rows]
    rec["fold_ids"] = [None] * 40
    write(data / "native_spectra_text_classes.no_folds.json", rec)
    x = transform("snv", {}, None, np.asarray(rec["dataset"]["sources"][0]["array"]["values"], dtype=float), True)
    qx = transform("snv", {}, None, np.asarray(query["x"], dtype=float), True)
    names = sorted({rec["dataset"]["y"]["values"][i] for i in train})
    codes = np.array([names.index(name) if name in names else -1 for name in rec["dataset"]["y"]["values"]])

    def fitted(folds):
        oof = {}
        for held in folds:
            pool = [i for i in train if i not in held]
            oof.update(zip(held, pls_lda(x[pool], codes[pool], x[held])[0].tolist(), strict=True))
        return oof, class_scores(codes[train], [oof[i] for i in train])["balanced_accuracy"]

    folds = held_rows(StratifiedKFold(3), rows, codes[train])
    assert max(abs(sum(codes[i] == code for i in held) - sum(codes[train] == code) / 3) for held in folds for code in range(len(names))) < 1
    oof, score = fitted(folds)
    others = {"kfold": fitted(held_rows(KFold(3), rows))[1]}
    assert all(abs(score - other) > MARGIN for other in others.values()), (score, others)
    write(anchors / "native.folds.stratified.json", {
        "provenance": {
            "kind": "independent-reference", "source": "tools/derive_fold_scenarios.py: StratifiedKFold, PLSSVD and NumPy",
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        },
        "names": names, "selection": {"ranked_scores": [score]}, "other_scores": others,
        "oof": {ids[i]: value for i, value in oof.items()},
        "folds": [[ids[i] for i in held] for held in folds],
        "replay": {"sample_ids": query["sample_ids"], "values": pls_lda(x[train], codes[train], qx)[0].tolist()},
    }, 1)


if __name__ == "__main__":
    main()

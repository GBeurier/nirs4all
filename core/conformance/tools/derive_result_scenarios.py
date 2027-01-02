"""Data and expected answers of the scenarios `results.*`, with NumPy and scikit-learn.

    python tools/derive_result_scenarios.py scenarios

Each answer is what one public call on results returns. The models are fitted again here, and the
scores follow their definition. Nothing comes from nirs4all.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from derive_registry_scenarios import declared, native_anchor, parse, record, repetitions, write
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score

IDS = ["k07", "k02", "k11", "k05", "k13", "k01", "k09", "k04", "k15", "k03", "k10", "k08", "k06", "k14", "k12", "k00"]
TEST = [2, 6, 9, 14]
TRAIN = [row for row in range(16) if row not in TEST]


def rmse(error) -> float:
    return float(np.sqrt(np.mean(np.square(error))))


class Fitted:
    """A ridge fitted in each fold and on all the training rows."""

    def __init__(self, x, y, train, held, alpha):
        self.y, self.train, self.held = y, train, held
        fit = lambda rows: Ridge(alpha=alpha, solver="svd").fit(x[rows], y[rows])  # noqa: E731
        self.folds = [np.asarray(fit([i for i in train if i not in valid]).predict(x[valid])) for valid in held]
        self.final = fit(train)
        self.every = np.asarray(self.final.predict(x))

    def errors(self):
        return [values - self.y[valid] for values, valid in zip(self.folds, self.held, strict=True)]

    def cv(self):
        """The mean over the repetitions of the RMSE of all the errors of each one, for each target."""
        errors = self.errors()
        rounds = [np.concatenate([errors[place] for place in part]) for part in repetitions(self.held, self.train)]
        return np.mean([np.sqrt(np.mean(error**2, axis=0)) for error in rounds], axis=0)

    def cv_mean(self):
        return np.mean([np.sqrt(np.mean(error**2, axis=0)) for error in self.errors()], axis=0)

    def average(self):
        """The mean prediction of each row over the folds that hold it out."""
        rows = {row: [] for row in self.train}
        for valid, values in zip(self.held, self.folds, strict=True):
            for row, value in zip(valid, values, strict=True):
                rows[row].append(value)
        return np.array([np.mean(rows[row], axis=0) for row in self.train])

    def on(self, rows):
        return np.sqrt(np.mean((self.every[rows] - self.y[rows]) ** 2, axis=0))


def save(anchors, name, answers, **how):
    """Write the answers that a scenario `results.<name>` expects."""
    provenance = {"tool": "tools/derive_result_scenarios.py", "method": "scikit-learn 'Ridge' on the declared folds, scores by definition", **how}
    write(anchors / f"results.{name}.json", {"provenance": provenance, "answers": answers}, 1)


def dataset():
    """Sixteen samples with two bands. Two test samples have the same measured value."""
    rng = np.random.default_rng(11)
    x = np.round(rng.normal(size=(16, 2)) * 3, 2)
    y = np.round(2 * x[:, 0] - x[:, 1] + rng.normal(size=16), 1)
    y[14] = y[2]
    folds = [None if row in TEST else "abc"[TRAIN.index(row) % 3] for row in range(16)]
    parts = ["test" if row in TEST else "train" for row in range(16)]
    return x, y, folds, parts


def columns(models, **scores):
    return {name: [float(score(model)) for model in models] for name, score in scores.items()}


def two_models(data, anchors):
    x, y, folds, parts = dataset()
    rec = record(x, y, IDS, folds, parts, name="sixteen")
    # Two plots of two test samples each.
    plots = ["p0"] * 16
    for row, plot in zip(TEST, ("north", "south", "north", "south"), strict=True):
        plots[row] = plot
    rec["dataset"]["metadata"] = {"plot": plots}
    write(data / "results_16x2.json", rec)
    held = declared(rec, IDS, TRAIN)
    alphas = (0.5, 60.0)
    models = [Fitted(x, y, TRAIN, held, alpha) for alpha in alphas]
    scores = {
        "cv.rmse": lambda model: model.cv(), "cv_mean.rmse": lambda model: model.cv_mean(),
    }
    order = np.argsort([model.cv() for model in models])
    ranked = [models[place] for place in order]
    best = ranked[0]
    query = {"sample_ids": ["new2", "new1"], "x": [[1.5, -0.5], [-2.0, 1.0]]}
    write(data / "results_16x2.query.json", query)
    new = best.final.predict(np.asarray(query["x"]))
    save(anchors, "two_models", {
        "ranked": {"params.alpha": [alphas[place] for place in order], "rank": [1, 2], "chosen": [True, False], **columns(ranked, **scores),
                   # The run refits the best model alone: the other one has no score on these rows.
                   "test.rmse": [float(best.on(TEST)), None], "train.rmse": [float(best.on(TRAIN)), None]},
        "best_test": float(best.on(TEST)),
        "first": {"params.alpha": [alphas[order[0]]]},
        "strong": {"params.alpha": [60.0], "cv.rmse": [float(models[1].cv())]},
        "test_rows": {"sample_ids": [IDS[row] for row in TEST], "measured": y[TEST].tolist(), "predicted": best.every[TEST].tolist()},
        "two_rows_rmse": float(best.on([6, 9])),
        # The same measured value twice: there is no variance to explain.
        "equal_rows_r2": None,
        "new_rows": {"sample_ids": query["sample_ids"], "predicted": new.tolist()},
        "measured_later": {"sample_ids": query["sample_ids"], "measured": [4.0, -5.0]},
        "measured_later_rmse": rmse(new - [4.0, -5.0]),
        # The errors of the mean prediction of each plot.
        "by_plot": {"test.rmse": [rmse([np.mean(best.every[rows] - y[rows]) for rows in ([2, 9], [6, 14])])]},
    })
    test = {"sample_ids": [IDS[row] for row in TEST], "measured": y[TEST].tolist(), "predicted": best.every[TEST].tolist()}
    save(anchors, "contents", {
        "default_score": float(best.on(TEST)),
        "default_rows": {"refused": "does not hold"},
        "default_new": {"table": {"sample_ids": query["sample_ids"], "predicted": new.tolist()}},
        "whole_rows": {"table": test},
        "whole_cv": float(best.cv()),
        "unknown_part": {"refused": "`contents` has no preset `everything`"},
    })

    # The predictions of two other programs on the test rows, with chosen errors. The
    # scenario gives them as the measured value plus the error, in another order.
    lab = {2: 0.5, 6: -0.5, 9: 1.0, 14: -1.0}
    old = {6: 1.0, 9: -1.0, 14: 1.0}
    answers = {
        "lab_rows": {"table": {"sample_ids": [IDS[row] for row in TEST], "measured": y[TEST].tolist(), "predicted": [float(y[row] + lab[row]) for row in TEST]}},
        "lab_scores": {"name": ["lab"], "test.rmse": [0.625**0.5], "test.mae": [0.75], "test.bias": [0.0], "test.max_error": [1.0]},
        "ranked": {"test.rmse": sorted([float(model.on(TEST)) for model in models] + [0.625**0.5])},
        # One model has no prediction of the first test row: all are ranked on the three others.
        "common": {"rank": [1, 2, 3, 4], "test.rmse": sorted([float(model.on(list(old))) for model in models] + [0.75**0.5, 1.0])},
        "compared": {
            "score_model": [float(models[order[1]].on(TEST)), 0.625**0.5, 1.0],
            "score_reference": [float(best.on(TEST))] * 2 + [float(best.on(list(old)))],
            "n": [4, 4, 3],
        },
        "published": {"name": ["paper"], "test.rmse": [0.31]},
        "unknown_sample": {"refused": "samples that the run does not know (k99)"},
    }
    compared = answers["compared"]
    compared["difference"] = [a - b for a, b in zip(compared["score_model"], compared["score_reference"], strict=True)]
    save(anchors, "another_program", answers)


def repeated_folds(root, anchors):
    """Two penalties on folds that hold out each row twice."""
    rec = json.loads((root / "data/native_dense_14x3.no_folds.json").read_text())
    ids, x, y, train = parse(rec)
    folds = json.loads((root / "data/native_dense_14x3.repeated_visits.folds.json").read_text())["folds"]
    held = [[ids.index(name) for name in fold["validation_sample_ids"]] for fold in folds]
    models = [Fitted(x, y, train, held, alpha) for alpha in (0.25, 4.0)]
    models.sort(key=lambda model: model.cv())
    save(anchors, "repeated_folds", {
        "ranked": columns(models, **{
            "cv.rmse": lambda model: model.cv(), "cv_mean.rmse": lambda model: model.cv_mean(),
            "cv_average.rmse": lambda model: rmse(model.average() - y[train]),
        }),
        "folds": {"fold": [fold["fold_id"] for fold in folds], "n_train": [len(train) - len(valid) for valid in held]},
        "average": {"table": {"sample_ids": [ids[row] for row in train], "predicted": models[0].average().tolist()}},
    })


def two_targets(data, anchors):
    """The second target has large errors, so the plain mean of the RMSE ranks the other model first."""
    x, y, folds, parts = dataset()
    rng = np.random.default_rng(5)
    both = np.column_stack([y, np.round(300 + 0.6 * x[:, 1] * 40 + 60 * rng.normal(size=16), 0)])
    rec = record(x, both, IDS, folds, parts, names=("fat", "salt"), name="two-targets")
    write(data / "results_two_targets.json", rec)
    held = declared(rec, IDS, TRAIN)
    alphas = (0.5, 60.0)
    models = [Fitted(x, both, TRAIN, held, alpha) for alpha in alphas]
    scales = both[TRAIN].std(0)
    scaled = [float(np.mean(model.cv() / scales)) for model in models]
    plain = [float(np.mean(model.cv())) for model in models]
    assert np.argmin(scaled) != np.argmin(plain), (scaled, plain)
    order = np.argsort(scaled)
    save(anchors, "two_targets", {
        "ranked": {"params.alpha": [alphas[place] for place in order], "cv.rmse_scaled": [scaled[place] for place in order], "cv.rmse": [plain[place] for place in order]},
        "fat": {"cv.rmse": [float(models[place].cv()[0]) for place in order]},
        "salt": {"cv.rmse": [float(models[place].cv()[1]) for place in order]},
        "test_rows": {"table": {
            "sample_ids": [IDS[row] for row in TEST],
            **{f"measured.{name}": both[TEST, at].tolist() for at, name in enumerate(("fat", "salt"))},
            **{f"predicted.{name}": models[order[0]].every[TEST, at].tolist() for at, name in enumerate(("fat", "salt"))},
        }},
    })


def text_classes(root, anchors):
    """The scores of named classes, from the predicted classes of `native.classification.text_classes`."""
    rec = json.loads((root / "data/native_spectra_text_classes.json").read_text())["dataset"]
    anchor = json.loads((root / "anchors/native.classification.text_classes.json").read_text())
    names, predicted = anchor["names"], anchor["oof"]
    rows = [row for row, part in enumerate(rec["partitions"]["values"]) if part == "train"]
    ids, truth = [rec["sample_ids"][row] for row in rows], [rec["y"]["values"][row] for row in rows]
    found = [names[int(predicted[name])] for name in ids]
    save(anchors, "text_classes", {
        "scores": {"cv.accuracy": [accuracy_score(truth, found)], "cv.balanced_accuracy": [balanced_accuracy_score(truth, found)]},
        "rows": {"table": {"sample_ids": ids, "measured": truth, "predicted": found}, "classes": names},
        # Three of these five samples have their class.
        "other_program": 0.6,
    }, method="scikit-learn metrics on the classes of the anchor of native.classification.text_classes")


def scans(anchors):
    """Three samples with four, three and one scans. The last scan of `a` is far from the others."""
    rows = {"a": ([10.0, 10.2, 9.8, 16.0], 10.5), "b": ([20.0, 22.0, 21.0], 20.0), "c": ([30.0], 31.0)}

    def joined(values, method, level):
        values = np.array(values)
        middle = np.median(values)
        spread = np.median(np.abs(values - middle))
        # Modified z-score of Iglewicz and Hoaglin, with 3.5 at the level 0.95.
        if level and len(values) > 2 and spread > 0:
            values = values[np.abs(0.6745 * (values - middle) / spread) <= 3.5]
        return float(method(values)), len(values)

    def answer(method, level):
        found = {name: joined(values, method, level) for name, (values, _) in rows.items()}
        table = {
            "sample_ids": list(rows), "measured": [truth for _, truth in rows.values()], "predicted": [value for value, _ in found.values()],
            "n_scans": [len(values) for values, _ in rows.values()], "n_excluded": [len(rows[name][0]) - kept for name, (_, kept) in found.items()],
        }
        return table, rmse(np.subtract(table["predicted"], table["measured"]))

    answers = {}
    for name, method, level in (("mean", np.mean, False), ("median", np.median, False), ("without_outliers", np.mean, True)):
        answers[name], answers[f"{name}_rmse"] = answer(method, level)
    del answers["mean"]["n_excluded"], answers["median"]["n_excluded"]
    save(anchors, "scans", answers, method="NumPy means and medians, modified z-score by its formula")


def stack(root, anchors):
    """The two base models of `native.stack.choice`, scored as models of their own."""
    rec = json.loads((root / "data/native_spectra_40x28.json").read_text())
    query = json.loads((root / "data/native_spectra_40x28.query.json").read_text())
    bases = [native_anchor(rec, query, [(step, {})], ("pls", {"n_components": count}), [{}], "", alone=True) for step, count in (("snv", 3), ("msc", 2))]
    scores = json.loads((root / "anchors/native.stack.choice.json").read_text())["selection"]["ranked_scores"]
    save(anchors, "stack", {
        "models": {"role": ["candidate"] * 2, "cv.rmse": scores},
        "inputs": {"role": ["input"] * 2, "params.n_components": [3, 2], "cv.rmse": [base["selection"]["ranked_scores"][0] for base in bases]},
    }, method="the final models of native.stack.choice, and each base alone on the same folds")


def main() -> None:
    root = Path(sys.argv[1])
    data, anchors = root / "data", root / "anchors"
    two_models(data, anchors)
    repeated_folds(root, anchors)
    two_targets(data, anchors)
    text_classes(root, anchors)
    scans(anchors)
    stack(root, anchors)


if __name__ == "__main__":
    main()

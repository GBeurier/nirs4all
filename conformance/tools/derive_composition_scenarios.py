"""Data and anchors of the composition scenarios: residual, models of scikit-learn, transfer, search over
topologies, generators of the DAG-ML DSL, a search inside each fold and a source that
is absent.

    python derive_composition_scenarios.py [<scenarios-dir>]

The expected values use NumPy and scikit-learn only. No nirs4all, DAG-ML or
Methods code runs here. Each anchor also stores what a wrong implementation
would give, to show that the scenario tells the difference.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

PACK = Path(__file__).resolve().parents[1]


def rmse(errors) -> float:
    return float(np.sqrt(np.mean(np.square(errors))))


def provenance(text: str, **more) -> dict:
    return {
        "kind": "independent-reference",
        "source": f"tools/derive_composition_scenarios.py: {text}",
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        **more,
    }


def by_id(ids, values) -> dict:
    return dict(zip(ids, map(float, np.ravel(values)), strict=True))


def write(path: Path, value, indent=None) -> None:
    path.write_text(json.dumps(value, indent=indent) + "\n")


# ---------------------------------------------------------------- shared small data

# Quarters: the values are the same in single and double precision.
ROWS = 12
# The first two columns are correlated, so one PLS component leaves a linear residual.
_ROW = np.arange(ROWS)
_U, _V, _W = (_ROW * 5 % ROWS - 6) / 2, (_ROW * _ROW * 7 % 11 - 5) / 4, _ROW % 7 / 4
X = np.column_stack([_U + _V, _U - _V, _W])
Y = _U + 3 * _V + _ROW % 3 / 4
TEST_X = np.array([[0.25, 2.0, 1.5], [1.75, 0.5, 0.25]])
TEST_Y = np.array([30.0, -30.0])  # Far from every training value: a fit that reads them shows.
QUERY = np.array([[1.5, 0.5, 2.75], [0.5, 1.5, 0.0], [-0.75, 2.5, 1.25]])
# The text order of the names is not the order of the rows (r0, r1, r10, r11, r2, ...).
IDS = [f"r{i}" for i in range(ROWS)]
QUERY_IDS = ["q2", "q0", "q1"]


def fold_set(name: str, held: list[list[int]]) -> dict:
    return {"id": name, "sample_ids": IDS, "partition_mode": "partition", "folds": [
        {
            "fold_id": f"fold{k}",
            "train_sample_ids": [IDS[i] for i in range(ROWS) if i not in rows],
            "validation_sample_ids": [IDS[i] for i in rows],
        }
        for k, rows in enumerate(held)
    ]}


def cross_validated(held, predict, x=X) -> dict:
    """Folds, average and score of a model `predict(training rows, new spectra)`."""
    records, oof = {}, np.empty(ROWS)
    for k, rows in enumerate(held):
        oof[rows] = predict([i for i in range(ROWS) if i not in rows], x[rows])
        records[f"fold{k}"] = by_id([IDS[i] for i in rows], oof[rows])
    return {"folds": records, "average": by_id(IDS, oof), "rmse": rmse(oof - Y)}


# ---------------------------------------------------------------- residual


class Residual:
    """Base model, then a learner fitted on `y - base`, where each base value comes
    from the half of the training rows that did not fit it. The halves alternate
    over the row names sorted as text."""

    def __init__(self, gate, in_sample=False, numeric_order=False):
        self.gate, self.in_sample, self.numeric_order = gate, in_sample, numeric_order

    def fit(self, model, rows, target):
        return make_pipeline(StandardScaler(), model).fit(X[rows], target)

    def halves(self, rows):
        rows = sorted(rows, key=None if self.numeric_order else lambda i: IDS[i])
        return np.array(rows), np.arange(len(rows)) % 2

    def base(self, rows, new):
        return self.fit(PLSRegression(1), rows, Y[rows]).predict(new).ravel()

    def residuals(self, rows):
        rows, half = self.halves(rows)
        if self.in_sample:
            return rows, Y[rows] - self.base(rows, X[rows])
        oof = np.empty(len(rows))
        for k in (0, 1):
            oof[half == k] = self.base(rows[half != k], X[rows[half == k]])
        return rows, Y[rows] - oof

    def learner(self, rows, new):
        rows, target = self.residuals(rows)
        return self.fit(Ridge(1.0), rows, target).predict(new).ravel()

    def gate_value(self, rows) -> float:
        if self.gate != "auto":
            return 1.0
        rows, target = self.residuals(rows)
        half = np.arange(len(rows)) % 2
        correction = np.empty(len(rows))
        for k in (0, 1):
            correction[half == k] = self.learner(rows[half != k], X[rows[half == k]])
        if rmse(target - correction) >= target.std():
            return 0.0
        return float(np.clip(target @ correction / (correction @ correction), 0, 1))

    def predict(self, rows, new):
        return self.base(rows, new) + self.gate_value(rows) * self.learner(rows, new)


def dense_record(held) -> dict:
    """The twelve rows, their fold labels and the two Test rows as a dataset of the native route."""
    ids, x = [*IDS, "t0", "t1"], np.vstack([X, TEST_X])
    return {
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids,
        "fold_ids": [*(f"fold{next(k for k, rows in enumerate(held) if i in rows)}" for i in range(ROWS)), None, None],
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "composition-12x3", "sample_ids": ids,
            "sources": [{
                "name": "spectra", "sample_ids": ids, "representation_id": "tabular_numeric", "axes": ["sample", "feature"],
                "feature_names": None, "axis_units": {}, "axis_coordinates": {},
                "array": {"dtype": "float64", "shape": list(x.shape), "values": x.tolist()},
            }],
            "y": {"dtype": "float64", "shape": [len(ids)], "values": [*Y, *TEST_Y]},
            "groups": None,
            "partitions": {"dtype": "<U5", "shape": [len(ids)], "values": ["train"] * ROWS + ["test"] * 2},
            "target_names": ["y"], "task_type": "regression",
        },
    }


def residual(data: Path, anchors: Path) -> None:
    held = [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]]
    write(data / "composition.folds.json", fold_set("three-folds", held), 1)
    write(data / "composition_12x3.json", {
        "sample_ids": [*IDS, "t0", "t1"], "x": np.vstack([X, TEST_X]).tolist(), "y": [*Y, *TEST_Y], "train_rows": ROWS,
    })
    write(data / "composition.query.json", {"sample_ids": QUERY_IDS, "x": QUERY.tolist()})
    write(data / "native_composition_12x3.json", dense_record(held))
    everything = list(range(ROWS))
    for route, (name, gate) in itertools.product(("host", "native"), (("oof", False), ("auto_gate", "auto"))):
        model = Residual(gate)
        run = cross_validated(held, model.predict)
        wrong = {
            "residuals_of_the_fitted_rows": cross_validated(held, Residual(gate, in_sample=True).predict)["rmse"],
            "halves_in_row_order": cross_validated(held, Residual(gate, numeric_order=True).predict)["rmse"],
            "base_only": cross_validated(held, model.base)["rmse"],
        }
        assert all(abs(run["rmse"] - other) > 1e-3 for other in wrong.values()), (name, run["rmse"], wrong)
        write(anchors / f"{route}.residual.{name}.json", {
            "provenance": provenance("scikit-learn PLSRegression and Ridge, inner halves applied by the tool"),
            **run,
            "gates": {**{f"fold{k}": model.gate_value([i for i in everything if i not in rows]) for k, rows in enumerate(held)}, "refit": model.gate_value(everything)},
            "other_scores": wrong,
            "replay": by_id(QUERY_IDS, model.predict(everything, QUERY)),
        }, 1)
        print("residual", route, name, run["rmse"], wrong, model.gate_value(everything))


# ---------------------------------------------------------------- models of scikit-learn in Core


def host_models(data: Path, anchors: Path) -> None:
    """Recipes whose operators are of scikit-learn, or of scikit-learn after one of Methods."""
    held, everything = [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]], list(range(ROWS))

    def fitted(*steps):
        return lambda rows, new: make_pipeline(*map(clone, steps)).fit(X[rows], Y[rows]).predict(new).ravel()

    def branches(rows, new):
        def features(x):
            steps = StandardScaler().fit(X[rows]), MinMaxScaler().fit(X[rows])
            return np.hstack([step.transform(x) for step in steps])

        return Ridge(1.0).fit(features(X[rows]), Y[rows]).predict(features(new))

    bases = fitted(StandardScaler(), PLSRegression(1)), fitted(MinMaxScaler(), Ridge(0.5))

    def stack(rows, new, seen=False):
        """In a fold, the final model learns from two halves that alternate over the row names sorted as
        text. The refit has the predictions of the outer folds, which hold out every row once."""
        rows = sorted(rows, key=lambda i: IDS[i])
        parts = [rows[::2], rows[1::2]] if len(rows) < ROWS else held
        columns = np.empty((ROWS, len(bases)))
        for part in parts:
            fit = rows if seen else [i for i in rows if i not in part]
            columns[part] = np.column_stack([base(fit, X[part]) for base in bases])
        final = Ridge(0.1).fit(columns[rows], Y[rows])
        return final.predict(np.column_stack([base(rows, new) for base in bases]))

    models = {
        "scaler_pls": (fitted(StandardScaler(), PLSRegression(1)), {}),
        "after_methods": (fitted(StandardScaler(), Ridge(1.0)), {}),
        "branches": (branches, {"first_branch_only": fitted(StandardScaler(), Ridge(1.0))}),
        "stack": (stack, {"final_model_on_fitted_rows": lambda rows, new: stack(rows, new, seen=True)}),
    }
    for name, (predict, wrong) in models.items():
        run = cross_validated(held, predict)
        others = {key: cross_validated(held, other)["rmse"] for key, other in wrong.items()}
        assert all(abs(run["rmse"] - other) > 1e-3 for other in others.values()), (name, run["rmse"], others)
        write(anchors / f"host.sklearn.{name}.json", {
            "provenance": provenance("scikit-learn models, folds applied by the tool"),
            **run,
            "other_scores": others,
            "replay": by_id(QUERY_IDS, predict(everything, QUERY)),
        }, 1)
        print("scikit-learn", name, run["rmse"], others)

    # Three classes whose numbers are not 0, 1, 2. A Gaussian model has no iteration.
    labels = np.array([2, 5, 9])[np.digitize(X[:, 0], [-1.0, 1.0])]
    record = dense_record(held)
    record["dataset"] |= {"task_type": "classification", "y": {"dtype": "int64", "shape": [ROWS + 2], "values": [*labels.tolist(), 9, 2]}}
    write(data / "native_composition_12x3.classes.json", record)

    def classify(rows, new):
        model = make_pipeline(StandardScaler(), GaussianNB()).fit(X[rows], labels[rows])
        assert model.classes_.tolist() == [2, 5, 9]
        return model.predict(new), model.predict_proba(new)

    oof, probabilities = np.empty(ROWS), np.empty((ROWS, 3))
    for rows in held:
        oof[rows], probabilities[rows] = classify([i for i in everything if i not in rows], X[rows])
    predicted, chances = classify(everything, QUERY)
    score = float(balanced_accuracy_score(labels, oof))
    write(anchors / "host.sklearn.classifier.json", {
        "provenance": provenance("scikit-learn GaussianNB and balanced_accuracy_score, folds applied by the tool"),
        "selection": {"ranked_scores": [score]},
        "oof": by_id(IDS, oof),
        "probabilities": dict(zip(IDS, probabilities.tolist(), strict=True)),
        "replay": {"sample_ids": QUERY_IDS, "values": predicted.tolist(), "probabilities": dict(zip(QUERY_IDS, chances.tolist(), strict=True))},
    }, 1)
    print("scikit-learn classifier", score, np.bincount(labels)[[2, 5, 9]])


# ---------------------------------------------------------------- transfer


def transfer(data: Path, anchors: Path) -> None:
    held = [[0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8, 11]]
    new_x = 2 * X[[7, 2, 11, 4, 0, 9, 5, 1]] + 3
    new_y = Y[[7, 2, 11, 4, 0, 9, 5, 1]] / 2 + 7
    write(data / "composition_transfer_8x3.json", {"sample_ids": [f"n{i}" for i in range(8)], "x": new_x.tolist(), "y": new_y.tolist()})
    write(data / "composition_transfer_8x2.json", {"sample_ids": [f"n{i}" for i in range(8)], "x": new_x[:, :2].tolist(), "y": new_y.tolist()})
    write(data / "composition_plain_12x3.json", {"sample_ids": IDS, "x": X.tolist(), "y": Y.tolist()})
    old = StandardScaler().fit(X)
    run = cross_validated(held, lambda rows, new: make_pipeline(StandardScaler(), Ridge(1.0)).fit(X[rows], Y[rows]).predict(new))
    for name, alpha in (("frozen", 1.0), ("new_model", 9.0)):
        final = Ridge(alpha).fit(old.transform(new_x), new_y).predict(old.transform(QUERY))
        wrong = {
            "scaler_fitted_again": make_pipeline(StandardScaler(), Ridge(alpha)).fit(new_x, new_y).predict(QUERY),
            "first_model_kept": make_pipeline(StandardScaler(), Ridge(1.0)).fit(X, Y).predict(QUERY),
        }
        assert all(np.abs(final - other).max() > 1e-2 for other in wrong.values()), (name, final, wrong)
        write(anchors / f"host.transfer.{name}.json", {
            "provenance": provenance("scikit-learn; the scaler of the first data, Ridge fitted on the new data"),
            **run,
            "other_replays": {key: by_id(QUERY_IDS, value) for key, value in wrong.items()},
            "replay": by_id(QUERY_IDS, final),
        }, 1)
        print("transfer", name, final, wrong)
    # A full retrain keeps nothing of the transfer before it.
    write(anchors / "host.transfer.then_full.json", {
        "provenance": provenance("scikit-learn; a scaler and a Ridge fitted on the new data"),
        **run,
        "other_replays": {
            "transfer_alone": by_id(QUERY_IDS, Ridge(1.0).fit(old.transform(new_x), new_y).predict(old.transform(QUERY))),
            "first_model_kept": by_id(QUERY_IDS, make_pipeline(StandardScaler(), Ridge(1.0)).fit(X, Y).predict(QUERY)),
        },
        "replay": by_id(QUERY_IDS, make_pipeline(StandardScaler(), Ridge(1.0)).fit(new_x, new_y).predict(QUERY)),
    }, 1)


# ---------------------------------------------------------------- search over topologies


def topology_search(data: Path, anchors: Path) -> None:
    # Columns on different scales: only a pipeline with the scaler finds the signal.
    scale = np.array([0.125, 0.125, 8.0])
    x, query = X * scale, QUERY * scale
    write(data / "composition_batches.query.json", {"sample_ids": QUERY_IDS, "x": query.tolist()})
    batches = [f"b{i // 3}" for i in range(ROWS)]
    held = [rows.tolist() for _, rows in GroupKFold(2).split(x, groups=batches)]
    write(data / "composition_batches_12x3.json", {"sample_ids": IDS, "x": x.tolist(), "y": Y.tolist(), "metadata": {"batch": batches}})
    write(data / "composition_batches.folds.json", fold_set("batches", held), 1)
    choices = [
        (scaled, name, value)
        for scaled in (False, True)
        for name, values in (("alpha", (0.125, 8.0)), ("n_components", (1, 2)))
        for value in values
    ]

    def predictor(choice):
        scaled, name, value = choice
        model = Ridge(value) if name == "alpha" else PLSRegression(value, scale=False)
        steps = [StandardScaler(), model] if scaled else [model]
        return lambda rows, new: make_pipeline(*steps).fit(x[rows], Y[rows]).predict(new).ravel()

    runs = [cross_validated(held, predictor(choice), x) for choice in choices]

    # The search ranks on the mean of the fold scores; the reported score pools the rows.
    def mean_of_folds(run):
        return float(np.mean([rmse([v - Y[IDS.index(i)] for i, v in fold.items()]) for fold in run["folds"].values()]))

    ranks = [mean_of_folds(run) for run in runs]
    best = int(np.argmin(ranks))
    assert best == int(np.argmin([run["rmse"] for run in runs])), "both scores must agree on the winner"
    assert np.partition(ranks, 1)[1] - ranks[best] > 1e-3, "no tie"
    write(anchors / "host.tune.topology.json", {
        "provenance": provenance("scikit-learn, every combination of the space"),
        **runs[best],
        "winner": dict(zip(("scaled", "parameter", "value"), choices[best], strict=True)),
        "mean_fold_rmse": [{"scaled": s, n: v, "score": rank} for (s, n, v), rank in zip(choices, ranks, strict=True)],
        "replay": by_id(QUERY_IDS, predictor(choices[best])(list(range(ROWS)), query)),
    }, 1)
    print("topology search", choices[best], sorted(ranks))


# The proposals of the Methods optimiser, from runs of the Python SDK 1.11 with the settings of
# each scenario: the structure (0: ridge, 1: PLS, 2: scaler and ridge, 3: scaler and PLS) and the
# value of its one parameter, then the pruned trials, and the score that Python gives to the winner:
# the mean of the folds and the pooled rows. The scores and the predictions are computed here, in
# double precision. Python reads single-precision spectra, so it agrees to 1e-6 only.
PROPOSALS = {
    "native.tune.topology": ([
        (1, 1), (0, 0.125), (0, 0.125), (0, 8.0), (3, 2), (1, 2), (2, 0.125), (3, 1), (1, 1), (3, 1), (1, 1),
        (2, 8.0), (0, 8.0), (1, 2), (2, 0.125), (3, 2), (3, 2), (1, 2), (2, 8.0), (1, 2), (2, 0.125),
        (0, 0.125), (1, 2), (1, 1),
    ], [], (0.3975127371822504, 0.42279982325042653)),
    "native.tune.topology_default_seed": ([
        (0, 8.0), (1, 1), (0, 0.125), (3, 1), (2, 8.0), (3, 1), (3, 2), (1, 2), (1, 2), (3, 2), (0, 8.0),
        (1, 2), (1, 1), (0, 0.125), (3, 1), (1, 1), (3, 1), (0, 8.0), (0, 8.0), (2, 8.0), (0, 8.0), (1, 1),
        (0, 0.125), (3, 2),
    ], [], (2.2705810986994037, 2.282840639970349)),
    "native.tune.topology_pruned": ([
        (1, 1), (0, 0.04695572807841643), (0, 0.01241938939150163), (0, 1.339111736424922), (3, 2), (1, 2),
        (2, 0.03129039481766088), (3, 1), (1, 1), (3, 1), (0, 0.9906098314145054), (2, 0.5664854760653474),
        (0, 0.351263096165505), (2, 1.8848529164997931), (2, 0.06376508858155266), (2, 0.08028269527883716),
        (2, 0.033108847949917), (2, 0.022792942161694633), (2, 0.04352178477865353), (3, 1),
    ], [10, 12, 19], (0.38003265843914236, 0.39834980024675093)),
    # A grid needs no optimiser: each structure in turn, with the values of its parameter.
    "native.tune.grid": ([
        (structure, value) for structure in range(4) for value in ((1, 2) if structure % 2 else (0.125, 8.0))
    ], [], (0.3975127371822504, 0.42279982325042653)),
}


def native_topology_search(data: Path, anchors: Path) -> None:
    raw, query = (json.loads((data / f"composition_batches{name}.json").read_text()) for name in ("_12x3", ".query"))
    x, new, batches = np.asarray(raw["x"]), np.asarray(query["x"]), raw["metadata"]["batch"]
    held = [rows.tolist() for _, rows in GroupKFold(2).split(x, groups=batches)]
    folds = {IDS[i]: f"fold{k}" for k, rows in enumerate(held) for i in rows}
    record = json.loads((data / "native_dense_14x3.json").read_text())
    record["origin_ids"], record["fold_ids"] = IDS, [folds[i] for i in IDS]
    dataset = record["dataset"]
    dataset["sample_ids"] = dataset["sources"][0]["sample_ids"] = IDS
    dataset["sources"][0]["array"] = {"dtype": "float64", "shape": list(x.shape), "values": x.tolist()}
    dataset["y"] = {"dtype": "float64", "shape": [ROWS], "values": Y.tolist()}
    dataset["groups"] = {"dtype": "<U2", "shape": [ROWS], "values": batches}
    dataset["partitions"] = {"dtype": "<U5", "shape": [ROWS], "values": ["train"] * ROWS}
    write(data / "composition_batches_12x3.record.json", record)
    write(data / "composition_batches_12x3.record_no_folds.json", {**record, "fold_ids": [None] * ROWS})

    def predictor(structure, value):
        model = PLSRegression(value, scale=False) if structure % 2 else Ridge(value)
        steps = [StandardScaler(), model] if structure > 1 else [model]
        return lambda rows, new: make_pipeline(*steps).fit(x[rows], Y[rows]).predict(new).ravel()

    for name, (proposals, pruned, python) in PROPOSALS.items():
        runs = [cross_validated(held, predictor(*proposal), x) for proposal in proposals]
        ranks = [np.mean([rmse([v - Y[IDS.index(i)] for i, v in fold.items()]) for fold in run["folds"].values()]) for run in runs]
        best = min((i for i in range(len(runs)) if i not in pruned), key=lambda i: ranks[i])
        assert np.allclose((ranks[best], runs[best]["rmse"]), python, rtol=0, atol=1e-6), name
        trials = [
            {
                "steps": ["n4m:preprocessing.scaling.standard_scale"] * (structure > 1)
                + ["n4m:models.pls.pls_regression" if structure % 2 else "n4m:models.regularized.ridge"],
                "params": {"n_components" if structure % 2 else "alpha": value},
                **({"status": "pruned"} if i in pruned else {"status": "scored", "score": float(ranks[i])}),
            }
            for i, (structure, value) in enumerate(proposals)
        ]
        write(anchors / f"{name}.json", {
            "provenance": provenance(
                "scikit-learn, every proposal on the two folds",
                shares_component="the proposals and the pruned trials come from the Methods optimiser, through the Python SDK",
            ) if name != "native.tune.grid" else provenance("scikit-learn, every combination on the two folds"),
            "trials": trials,
            "best_trial": best,
            **({"folds": [[IDS[i] for i in rows] for rows in held]} if name == "native.tune.topology" else {}),
            "selection": {"ranked_scores": [runs[best]["rmse"]]},
            "oof": runs[best]["average"],
            "replay": {"sample_ids": QUERY_IDS, "values": predictor(*proposals[best])(list(range(ROWS)), new).tolist()},
        }, 1)
        print(name, best, proposals[best], ranks[best], runs[best]["rmse"])


# ---------------------------------------------------------------- generators, all hosts


class Rowwise:
    """A transform that learns nothing."""

    def fit(self, _):
        return self


class Snv(Rowwise):
    def transform(self, x):
        return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)


class Detrend(Rowwise):
    def transform(self, x):
        at = np.arange(x.shape[1])
        return np.array([row - np.polyval(np.polyfit(at, row, 1), at) for row in x])


class FirstDerivative(Rowwise):
    def transform(self, x):
        return np.gradient(x, axis=1, edge_order=2)


class Msc(Rowwise):
    def fit(self, x):
        self.mean = x.mean(0)
        return self

    def transform(self, x):
        slope, offset = np.polyfit(self.mean, x.T, 1)
        return (x - offset[:, None]) / slope[:, None]


class Branches:
    """Columns of several chains, side by side."""

    def __init__(self, *chains):
        self.chains = chains

    def fit(self, x):
        self.fitted = [fit_chain(chain, x) for chain in self.chains]
        return self

    def transform(self, x):
        return np.hstack([apply_chain(chain, x) for chain in self.fitted])


def fit_chain(chain, x):
    fitted = []
    for make in chain:
        fitted.append(make().fit(x))
        x = fitted[-1].transform(x)
    return fitted


def apply_chain(fitted, x):
    for step in fitted:
        x = step.transform(x)
    return x


def training_rows(record):
    ds = record["dataset"]
    train = [i for i, part in enumerate(ds["partitions"]["values"]) if part == "train"]
    x = np.asarray(ds["sources"][0]["array"]["values"], dtype=float)[train]
    y = np.asarray(ds["y"]["values"], dtype=float)[train]
    return [ds["sample_ids"][i] for i in train], x, y, np.array([record["fold_ids"][i] for i in train])


def generators(root: Path, anchors: Path) -> None:
    record = json.loads((root / "data/native_dense_14x3.json").read_text())
    query = json.loads((root / "data/native_dense_14x3.query.json").read_text())
    ids, x, y, folds = training_rows(record)

    def predict(chain, rows, new):
        fitted = fit_chain(chain, x[rows])
        return Ridge(1.0).fit(apply_chain(fitted, x[rows]), y[rows]).predict(apply_chain(fitted, new))

    def anchor(name, chains, winner, text, **more):
        runs = []
        for chain in chains:
            oof = np.empty(len(y))
            for fold in sorted(set(folds)):
                oof[folds == fold] = predict(chain, folds != fold, x[folds == fold])
            runs.append((rmse(oof - y), oof))
        best = min(range(len(runs)), key=lambda i: runs[i][0])
        assert best == winner, (name, [run[0] for run in runs])
        write(anchors / f"{name}.json", {
            "provenance": provenance(text, **more),
            "selection": {"ranked_scores": sorted(run[0] for run in runs)},
            "oof": by_id(ids, runs[best][1]),
            "replay": {"sample_ids": query["sample_ids"], "values": predict(chains[best], slice(None), np.asarray(query["x"], dtype=float)).tolist()},
        }, 1)
        print(name, [run[0] for run in runs])
        return [run[0] for run in runs]

    # Pairs of four steps. Each constraint removes a pair that would win without it.
    steps = {"standard_scale": StandardScaler, "snv": Snv, "detrend": Detrend, "first_derivative": FirstDerivative}
    pairs = list(itertools.combinations(steps, 2))
    scores = {}
    for pair in pairs:
        oof = np.empty(len(y))
        for fold in sorted(set(folds)):
            oof[folds == fold] = predict([steps[s] for s in pair], folds != fold, x[folds == fold])
        scores[pair] = rmse(oof - y)
    removed = {
        "_exclude_": [("standard_scale", "first_derivative")],
        "_mutex_": [("detrend", "first_derivative")],
        "_requires_": [("standard_scale", "snv"), ("snv", "first_derivative")],
    }
    kept = [pair for pair in pairs if not any(pair in group for group in removed.values())]
    assert kept == [("standard_scale", "detrend"), ("snv", "detrend")]
    for group in removed.values():
        assert min(scores[pair] for pair in group) < min(scores[pair] for pair in kept) - 1e-3
    anchor("native.generator.constraints", [[steps[s] for s in pair] for pair in kept], 0,
           "NumPy preprocessing and scikit-learn Ridge on the pairs that the constraints keep",
           scores_of_every_pair={" + ".join(pair): score for pair, score in scores.items()})

    class Both(Branches):
        def __init__(self):
            super().__init__([StandardScaler], [FirstDerivative])

    anchor("native.generator.topology", [[Snv], [Both]], 1, "NumPy preprocessing and scikit-learn Ridge on each topology")
    # `feature_augmentation` keeps the entering columns before the views; `concat_transform` does not.
    text = "NumPy preprocessing, columns of the views side by side, scikit-learn Ridge"
    anchor("native.views.feature_augmentation", [[lambda: Branches([], [Snv], [StandardScaler, Detrend])]], 0, text)
    pairs = [[lambda pair=pair: Branches([], *([step] for step in pair))] for pair in itertools.combinations([Snv, Detrend, StandardScaler], 2)]
    anchor("native.views.feature_augmentation_choice", pairs, 0, text)
    # A second `feature_augmentation`, then SNV on each view alone. The three actions give these views.
    raw, scaled, flat = [], [StandardScaler], [Detrend]
    sloped = [[*view, FirstDerivative] for view in (raw, scaled, flat)]
    actions = [
        [[*view, Snv] for view in (raw, scaled, flat, *sloped)],
        [[*view, Snv] for view in (raw, scaled, flat, sloped[0])],
        [raw, scaled, flat, *([*view, Snv] for view in sloped)],
    ]
    anchor("native.views.steps_on_each_view", [[lambda views=views: Branches(*views)] for views in actions], 2, text)
    anchor("native.views.concat_transform", [[StandardScaler, lambda: Branches([Snv, Detrend], [FirstDerivative])]], 0, text)
    # `scale_x: true` of the Methods Ridge is a scaler before the model.
    anchor("native.generator.or_preprocessing", [[Snv, StandardScaler], [StandardScaler, StandardScaler]], 1, "NumPy SNV, scikit-learn StandardScaler and Ridge on each choice")


def kennard_stone(x, n_train):
    """Classic Kennard-Stone: the two farthest rows, then the row farthest from the chosen ones."""
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    chosen = [int(i) for i in np.unravel_index(d.argmax(), d.shape)]
    while len(chosen) < n_train:
        rest = [i for i in range(len(x)) if i not in chosen]
        chosen.append(rest[int(np.argmax([d[i, chosen].min() for i in rest]))])
    return sorted(chosen)


def pls(n_components, scale=True):
    # One response: NIPALS converges in one step, so `tol` does not matter.
    return lambda: PLSRegression(n_components, scale=scale)


def expanded_recipes(root: Path, anchors: Path) -> None:
    """One generator keyword per scenario, on the 40 shared spectra. The tool writes the
    pipelines that the keyword must give, in their order, without a DSL reader."""
    declared = json.loads((root / "data/native_spectra_40x28.json").read_text())
    query = json.loads((root / "data/native_spectra_40x28.query.json").read_text())
    ids, x, y, folds = training_rows(declared)
    everything = np.arange(len(y))
    by_label = [(everything[folds != f], everything[folds == f]) for f in sorted(set(folds))]
    kept = np.array(kennard_stone(x, len(y) - math.ceil(0.3 * len(y))))
    held_out = [(kept, np.setdiff1d(everything, kept))]

    def predict(chain, model, rows, new):
        fitted = fit_chain(chain, x[rows])
        return model().fit(apply_chain(fitted, x[rows]), y[rows]).predict(apply_chain(fitted, new)).ravel()

    def anchor(name, pipelines, split=held_out):
        """`pipelines`: label, preprocessing steps and model, in the order of the expansion."""
        runs = []
        for label, chain, model in pipelines:
            oof = {int(i): v for fit, valid in split for i, v in zip(valid, predict(chain, model, fit, x[valid]), strict=True)}
            runs.append((rmse([v - y[i] for i, v in oof.items()]), label, oof))
        scores = [run[0] for run in runs]
        assert min(np.diff(sorted(scores))) > 1e-6, (name, "no tie", scores)
        best = int(np.argmin(scores))
        assert best > 0, (name, "a run that keeps the first pipeline must fail", scores)
        _, chain, model = pipelines[best]
        refit = kept if split is held_out else everything
        out = {
            "provenance": provenance("NumPy preprocessing, scikit-learn model, pipelines written by the tool"),
            "selection": {"ranked_scores": sorted(scores)},
            "pipelines": [{"steps": label, "rmse": score} for score, label, _ in runs],
            "selected_pipeline": best,
            "oof": {ids[i]: float(v) for i, v in sorted(runs[best][2].items())},
            "replay": {"sample_ids": query["sample_ids"], "values": predict(chain, model, refit, np.asarray(query["x"], dtype=float)).tolist()},
        }
        if split is held_out:
            out["folds"] = [sorted(ids[i] for i in held_out[0][1])]
        write(anchors / f"{name}.json", out, 1)
        print(name, runs[best][1], scores)

    steps = {"snv": Snv, "msc": Msc, "detrend": Detrend, "first_derivative": FirstDerivative}

    def chains(names, n_components=4):
        return [(" + ".join(chain), [steps[s] for s in chain], pls(n_components)) for chain in names]

    anchor("native.generator.or_three_steps", chains([("msc",), ("snv",), ("detrend",)]), by_label)
    anchor("native.generator.chain", chains([("msc",), ("detrend",), ("snv",)]), by_label)
    anchor("native.generator.cartesian", chains(itertools.product(("snv", "msc"), ("detrend", "first_derivative"))), by_label)
    anchor("native.generator.or_arrange", chains(itertools.permutations(("snv", "msc", "detrend"), 2)), by_label)
    pairs = [pair for pair in itertools.combinations(steps, 2) if pair != ("snv", "msc")]
    anchor("native.generator.or_pick", chains(pairs), by_label)

    def models(choices):
        return [("snv, " + label, [Snv], model) for label, model in choices]

    anchor("native.generator.grid", models(
        (f"pls n_components={n} scale_x={scale}", pls(n, scale)) for n, scale in itertools.product((2, 4), (True, False))
    ))
    anchor("native.generator.zip", models((f"pls n_components={n} scale_x={scale}", pls(n, scale)) for n, scale in ((2, True), (4, False))))
    anchor("native.generator.range_dict", models((f"pls n_components={n}", pls(n)) for n in (2, 4, 6)))
    anchor("native.generator.or_models", models([("pls n_components=2", pls(2)), ("ridge alpha=0.1", lambda: Ridge(0.1))]))

    def ridges(alphas):
        return models((f"ridge alpha={alpha}", lambda alpha=alpha: Ridge(alpha)) for alpha in alphas)

    anchor("native.generator.log_range", ridges((1e-4, 1e-3, 1e-2, 1e-1, 1.0)))
    # Draws of Python's `random.Random(123)`, uniform in the logarithm, with 12 significant digits.
    draw = random.Random(123)
    anchor("native.generator.sample_seeded", ridges(float(f"{math.exp(draw.uniform(math.log(1e-4), 0.0)):.12g}") for _ in range(5)))


# ---------------------------------------------------------------- a search inside each fold


def spxy_group_folds(x, y, groups, count):
    """SPXY (Galvao et al. 2005, doi:10.1016/j.talanta.2005.03.025) dealt into `count` folds of
    whole groups, from the rule on the page of `splitters.spxy_g_fold` in the Methods documentation:
    a group is the mean of its rows; a distance is that of the spectra plus that of the target, each
    over its largest value; the groups with the largest mean distance start the folds, in ascending
    order; then each fold in turn takes the group that is the farthest from its own groups."""
    names = list(dict.fromkeys(groups))
    distance = 0
    for values in (x, y[:, None]):
        means = np.array([values[groups == name].mean(0) for name in names])
        apart = np.sqrt(((means[:, None] - means[None]) ** 2).sum(-1))
        distance = distance + apart / apart.max()
    folds = [[int(i)] for i in np.argsort(distance.mean(1), kind="stable")[-count:]]
    rest = [i for i in range(len(names)) if [i] not in folds]
    for fold in itertools.cycle(folds):
        if not rest:
            return [np.flatnonzero(np.isin(groups, [names[i] for i in fold])) for fold in folds]
        fold.append(max(rest, key=lambda i: distance[i, fold].min()))
        rest.remove(fold[-1])


def fold_searches(root: Path, anchors: Path) -> None:
    """`finetune_params`: 1 to 7 PLS components, tried again on inner folds of each outer fold,
    then on the outer folds for the final model. Every value is tried, so no draw matters."""
    query = json.loads((root / "data/native_spectra_40x28.query.json").read_text())

    def anchor(name, data, chains, split, text, **wrong_splits):
        """`split(rows)`: the validation rows of the folds that the recipe makes on these rows."""
        ids, x, y, _ = training_rows(json.loads((root / "data" / data).read_text()))
        everything = np.arange(len(y))

        def predict(chain, n, rows, new):
            fitted = fit_chain(chain, x[rows])
            return pls(n)().fit(apply_chain(fitted, x[rows]), y[rows]).predict(apply_chain(fitted, new)).ravel()

        def search(chain, rows, split):
            """The mean of the fold scores of each value, and the best value."""
            scores = {
                n: float(np.mean([rmse(predict(chain, n, np.setdiff1d(rows, held), x[held]) - y[held]) for held in split(rows)]))
                for n in range(1, 8)
            }
            assert np.diff(sorted(scores.values()))[0] > 1e-4, (name, "no tie", scores)
            return min(scores, key=scores.get), scores

        def nested(chain, split_scope):
            oof, searches = np.empty(len(y)), []
            for held in split(everything):
                rows = np.setdiff1d(everything, held)
                searches.append((held, *search(chain, rows, split_scope)))
                oof[held] = predict(chain, searches[-1][1], rows, x[held])
            return rmse(oof - y), oof, [*searches, (None, *search(chain, everything, split))]

        def common(chain):
            """One search for all the folds, on the folds that also give the score."""
            n, _ = search(chain, everything, split)
            return rmse(np.concatenate([predict(chain, n, np.setdiff1d(everything, held), x[held]) - y[held] for held in split(everything)]))

        runs = [nested(chain, split) for chain in chains]
        best = min(range(len(chains)), key=lambda i: runs[i][0])
        assert best == len(chains) - 1, (name, "a run that keeps the first pipeline must fail")
        score, oof, searches = runs[best]
        wrong = {"one_search_on_the_outer_folds": min(map(common, chains))}
        wrong.update((key, min(nested(chain, other)[0] for chain in chains)) for key, other in wrong_splits.items())
        assert all(abs(score - other) > 1e-4 for other in wrong.values()), (name, score, wrong)
        write(anchors / f"{name}.json", {
            "provenance": provenance(text),
            "selection": {"ranked_scores": sorted(run[0] for run in runs)},
            "other_scores": wrong,
            "folds": [sorted(ids[i] for i in held) for held in split(everything)],
            # `held_out`: the validation rows of the outer fold. Absent for the final model.
            "fold_searches": [
                {
                    **({} if held is None else {"held_out": sorted(ids[i] for i in held)}),
                    "params": {"n_components": n},
                    "score": scores[n],
                    "trials": [{"params": {"n_components": k}, "score": v} for k, v in scores.items()],
                }
                for held, n, scores in searches
            ],
            "oof": by_id(ids, oof),
            "replay": {"sample_ids": query["sample_ids"], "values": predict(chains[best], searches[-1][1], everything, np.asarray(query["x"], dtype=float)).tolist()},
        }, 1)
        print(name, [run[0] for run in runs], [n for _, n, _ in searches], wrong)

    declared = "native_spectra_40x28.json"
    *_, labels = training_rows(json.loads((root / "data" / declared).read_text()))

    def by_label(rows):
        # On the rows of an outer fold: the other declared folds.
        return [rows[labels[rows] == label] for label in sorted(set(labels[rows]))]

    text = "NumPy preprocessing and scikit-learn PLSRegression, every value on every inner fold"
    anchor("native.finetune.declared_folds", declared, [[Snv]], by_label, text)
    anchor("native.finetune.preprocessing_choice", declared, [[Snv], [FirstDerivative]], by_label, text)

    grouped = "native_spectra_grouped_no_folds.json"
    record = json.loads((root / "data" / grouped).read_text())
    ids, x, y, _ = training_rows(record)
    group_of = dict(zip(record["dataset"]["sample_ids"], record["dataset"]["groups"]["values"], strict=True))
    groups = np.array([group_of[i] for i in ids])

    def whole_groups(rows):
        folds = [rows[held] for held in spxy_group_folds(x[rows], y[rows], groups[rows], 3)]
        assert all(set(groups[held]).isdisjoint(groups[np.setdiff1d(rows, held)]) for held in folds)
        return folds

    def rows_alone(rows):
        return [rows[held] for held in spxy_group_folds(x[rows], y[rows], rows, 3)]

    anchor("native.finetune.spxy_group_fold", grouped, [[Snv]], whole_groups, f"{text}; SPXY folds of whole groups written in NumPy from the published rule", inner_folds_that_split_groups=rows_alone)


# ---------------------------------------------------------------- absent source


def summary(values, start: float, stop: float) -> list[float]:
    """One channel: mean, population standard deviation, minimum, maximum, length, duration, presence."""
    values = np.asarray(values, dtype=float)
    return [values.mean(), values.std(), values.min(), values.max(), len(values), stop - start, 1.0] if len(values) else [0.0] * 7


def multimodal_record(ids, x, series, y=None, folds=None, partitions=None) -> dict:
    offsets = np.cumsum([0, *map(len, series)]).tolist()
    n = len(ids)
    return {
        "schema": "nirs4all.dataset.v2", "schema_version": 2,
        "origin_ids": [f"o-{i}" for i in ids], "fold_ids": folds or [None] * n,
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "absent-source", "sample_ids": ids,
            "sources": [
                {"name": "spectra", "sample_ids": ids, "representation_id": "signal_1d", "axes": ["sample", "wavelength"],
                 "feature_names": None, "axis_units": {}, "axis_coordinates": {},
                 "array": {"dtype": "float64", "shape": [n, len(x[0])], "values": np.asarray(x, dtype=float).tolist()}},
                {"name": "kinetics", "source_kind": "ragged_series", "sample_ids": ids, "representation_id": "series_mv",
                 "axes": ["sample", "time", "variable"],
                 "array": {"dtype": "float64", "shape": [offsets[-1], 1], "values": [[float(v)] for row in series for v in row]},
                 "offsets": {"dtype": "int64", "shape": [n + 1], "values": offsets},
                 "time_coordinates": {"dtype": "float64", "shape": [offsets[-1]], "values": [k / 2 for row in series for k in range(len(row))]},
                 "channel_names": ["a"], "time_unit": "s",
                 "presence_mask": {"dtype": "bool", "shape": [n], "values": [bool(row) for row in series]}},
            ],
            "y": None if y is None else {"dtype": "float64", "shape": [n, 1], "values": [[float(v)] for v in y]},
            "groups": None,
            "partitions": {"dtype": "<U7", "shape": [n], "values": partitions or ["predict"] * n},
            "target_names": ["response"],
        },
    }


def absent_source(data: Path, anchors: Path) -> None:
    ids = [f"m{i}" for i in (7, 2, 9, 0, 5, 3, 8, 1, 6, 4)]
    x = X[:10, :2]
    # The four rows of fold "b" and the first Test row have no kinetics. When fold "a"
    # is held out, the source is absent from every row that the model may learn from.
    series = [[1, 2], [], [0.5, 1.5, 4], [2], [], [3, 1], [], [], [], [2, 2.5]]
    folds = ["a", "b", "a", "a", "b", "a", "b", "b", None, None]
    y = [2.5, -1.0, 4.0, 3.5, 0.5, 6.0, 1.25, -2.0, 90.0, -90.0]
    record = multimodal_record(ids, x, series, y, folds, ["train"] * 8 + ["test"] * 2)
    write(data / "absent_source_10.json", record)
    unseen = [[1.25, 0.5], [-0.5, 2.0], [0.75, 1.0]]
    query_ids, query_series = ["u1", "u0", "u2"], [[2, 3, 1], [], [0.5]]
    write(data / "absent_source_10.query_record.json", multimodal_record(query_ids, unseen, query_series))
    gap = copy.deepcopy(record)
    gap["dataset"]["sources"][0]["presence_mask"] = {"dtype": "bool", "shape": [10], "values": [i != 1 for i in range(10)]}
    write(data / "absent_source_10.dense_gap.json", gap)

    def encode(spectra, rows):
        return np.array([[*s, *summary(row, 0, (len(row) - 1) / 2)] for s, row in zip(spectra, rows, strict=True)], dtype=float)

    z, target, held = encode(x, series)[:8], np.array(y[:8]), np.array(folds[:8])
    new = encode(unseen, query_series)

    def predict(rows, columns, alpha, spectra):
        return make_pipeline(StandardScaler(), Ridge(alpha)).fit(z[rows][:, columns], target[rows]).predict(spectra[:, columns])

    runs, full = [], list(range(z.shape[1]))
    for alpha in (0.5, 8.0):
        oof = np.empty(8)
        for fold in "ab":
            oof[held == fold] = predict(held != fold, full, alpha, z[held == fold])
        # Without kinetics in the training rows, the model is a model of the spectra alone.
        assert np.allclose(oof[held == "a"], predict(held != "a", [0, 1], alpha, z[held == "a"]), atol=1e-12)
        runs.append((rmse(oof - target), alpha, oof))
    score, alpha, oof = min(runs, key=lambda run: run[0])
    replay = predict(slice(None), full, alpha, new)
    dropped = Ridge(alpha).fit(StandardScaler().fit(z[held == "a"]).transform(z[held == "a"]), target[held == "a"])
    write(anchors / "native.multimodal.absent_source.json", {
        "provenance": provenance("NumPy summaries of the series, scikit-learn StandardScaler and Ridge"),
        "other_replays": {"rows_without_the_source_dropped": dropped.predict(StandardScaler().fit(z[held == "a"]).transform(new)).tolist()},
        "targets": {"response": {
            "selection": {"ranked_scores": sorted(run[0] for run in runs), "selected_patch": {"alpha": alpha}},
            "oof": by_id(ids[:8], oof),
            "replay": {"sample_ids": query_ids, "values": replay.tolist()},
        }},
    }, 1)
    print("absent source", [(run[1], run[0]) for run in runs], replay)


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    data, anchors = root / "data", root / "anchors"
    residual(data, anchors)
    host_models(data, anchors)
    transfer(data, anchors)
    topology_search(data, anchors)
    native_topology_search(data, anchors)
    generators(root, anchors)
    expanded_recipes(root, anchors)
    fold_searches(root, anchors)
    absent_source(data, anchors)


if __name__ == "__main__":
    main()

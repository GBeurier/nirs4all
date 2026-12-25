"""Anchors of the scenarios with `merge: predictions`.

    python derive_stack_scenarios.py [<scenarios-dir>]

The expected values use NumPy and scikit-learn only. No nirs4all, DAG-ML or
Methods code runs here. The inner folds of each fit are written below. The final
model is also compared with StackingClassifier or StackingRegressor of
scikit-learn on the declared folds. Each anchor stores the score of a stack that
learns from rows which its branches trained on, to show that the scenario tells
the difference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import sklearn
from derive_registry_scenarios import write
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import StackingClassifier, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline

PACK = Path(__file__).resolve().parents[1]
MARGIN = 1e-3


class Snv(TransformerMixin, BaseEstimator):
    def fit(self, x, y=None):
        return self

    def transform(self, x):
        return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)


class Msc(TransformerMixin, BaseEstimator):
    def fit(self, x, y=None):
        self.mean_ = x.mean(0)
        return self

    def transform(self, x):
        slope, offset = np.polyfit(self.mean_, x.T, 1)
        return (x - offset[:, None]) / slope[:, None]


class Simpls(TransformerMixin, BaseEstimator):
    """Scores of de Jong's SIMPLS on the centred indicators of the classes."""

    def __init__(self, n_components=1):
        self.n_components = n_components

    def fit(self, x, y):
        self.mean_ = x.mean(0)
        x, z = x - self.mean_, (y[:, None] == np.unique(y)).astype(float)
        cross, weights, basis = x.T @ (z - z.mean(0)), [], []
        for _ in range(self.n_components):
            w = np.linalg.svd(cross, full_matrices=False)[0][:, 0]
            w = w / np.linalg.norm(x @ w)
            p = x.T @ (x @ w)
            for v in basis:
                p = p - v * (v @ p)
            basis.append(p / np.linalg.norm(p))
            cross = cross - np.outer(basis[-1], basis[-1] @ cross)
            weights.append(w)
        self.weights_ = np.column_stack(weights)
        return self

    def transform(self, x):
        return (x - self.mean_) @ self.weights_


class Logistic(ClassifierMixin, BaseEstimator):
    """Newton steps of the multinomial model. The first class is the baseline, and the slopes have a ridge of 1e-4."""

    def fit(self, t, y):
        self.classes_, codes = np.unique(y, return_inverse=True)
        a, others = np.hstack([np.ones((len(t), 1)), t]), len(self.classes_) - 1
        ridge = np.tile(np.r_[0.0, np.full(t.shape[1], 1e-4)], others)
        self.slopes_ = np.zeros((others, a.shape[1]))
        for _ in range(500):
            p = self.predict_proba(t)[:, 1:]
            gradient = ((p - np.eye(others + 1)[codes][:, 1:]).T @ a).ravel() + ridge * self.slopes_.ravel()
            if np.abs(gradient).max() < 1e-12:
                return self
            weights = p[:, :, None] * (np.eye(others) - p[:, None, :])
            hessian = np.einsum("nij,nk,nl->ikjl", weights, a, a).reshape(len(ridge), -1) + np.diag(ridge)
            step = np.linalg.solve(hessian, gradient)
            self.slopes_ = self.slopes_ - (step / max(1.0, np.abs(step).max() / 5)).reshape(self.slopes_.shape)
        raise AssertionError("the logistic model did not converge")

    def predict_proba(self, t):
        eta = np.hstack([np.zeros((len(t), 1)), self.slopes_[:, :1].T + t @ self.slopes_[:, 1:].T])
        eta = np.exp(eta - eta.max(1, keepdims=True))
        return eta / eta.sum(1, keepdims=True)

    def predict(self, t):
        return self.classes_[self.predict_proba(t).argmax(1)]


class Qda(ClassifierMixin, BaseEstimator):
    """One Gaussian for each class. Methods and rchemo divide the covariance by n - 1, scikit-learn by n (`ddof=0`)."""

    def __init__(self, ddof=1):
        self.ddof = ddof

    def fit(self, t, y):
        self.classes_ = np.unique(y)
        rows = [t[y == name] for name in self.classes_]
        self.models_ = [(len(own) / len(t), own.mean(0), np.atleast_2d(np.cov(own.T, ddof=self.ddof))) for own in rows]
        return self

    def predict_proba(self, t):
        scores = [np.log(share) - np.linalg.slogdet(cov)[1] / 2 - np.einsum("ij,ij->i", (t - mean) @ np.linalg.inv(cov), t - mean) / 2
                  for share, mean, cov in self.models_]
        scores = np.exp(np.transpose(scores) - np.max(scores, axis=0)[:, None])
        return scores / scores.sum(1, keepdims=True)

    def predict(self, t):
        return self.classes_[self.predict_proba(t).argmax(1)]


def logistic(n):
    return make_pipeline(Simpls(n), Logistic())


def qda(n):
    return make_pipeline(Simpls(n), Qda())


def pls(n):
    # NIPALS until it converges, as Methods does.
    return PLSRegression(n, tol=1e-20, max_iter=20000)


class Stack:
    """The final model learns from what the branches say of rows that they did not see."""

    def __init__(self, branches, final):
        self.branches, self.final = branches, final


class Case:
    def __init__(self, data):
        raw = data["dataset"]
        self.ids, self.y = np.array(raw["sample_ids"]), np.array(raw["y"]["values"])
        self.x, self.folds = np.array(raw["sources"][0]["array"]["values"]), np.array(data["fold_ids"], dtype=object)
        self.train = np.flatnonzero(np.array(raw["partitions"]["values"]) == "train")
        self.text = self.y.dtype.kind == "U"

    def declared(self):
        for label in sorted(set(self.folds[self.train])):
            held = self.folds[self.train] == label
            yield self.train[~held], self.train[held]

    def halves(self, rows):
        """The rows sorted by name go to the two folds in turn, class by class."""
        rows = np.array(sorted(rows, key=lambda row: self.ids[row]))
        if self.text:
            names = list(dict.fromkeys(self.y[np.array(sorted(self.train, key=lambda row: self.ids[row]))]))
            rows = np.array(sorted(rows, key=lambda row: names.index(self.y[row])))
        return [(rows[1 - k :: 2], rows[k::2]) for k in (0, 1)]

    def output(self, model, rows, new, inner, folds=None):
        """What one branch, or the whole recipe, gives for `new`: probabilities or numbers."""
        if not isinstance(model, Stack):
            fitted = clone(model).fit(self.x[rows], self.y[rows])
            return fitted.predict_proba(new) if self.text else fitted.predict(new).reshape(len(new), 1)

        def table(rows, new, folds=None):
            found = [self.output(branch, rows, new, inner, folds) for branch in model.branches]
            # One column for two classes, that of the second one.
            return np.hstack([chances[:, 1:] if self.text and chances.shape[1] == 2 else chances for chances in found])

        held = {}
        for fit, out in folds or inner(rows):
            held.update(zip(out, table(fit, self.x[out]), strict=True))
        final = clone(model.final).fit(np.array([held[row] for row in rows]), self.y[rows])
        new = table(rows, new, folds)
        return final.predict_proba(new) if self.text else final.predict(new).reshape(len(new), 1)

    def scikit_learn(self, stack, new):
        """A refit of one level on the declared folds."""
        place = {row: i for i, row in enumerate(self.train)}
        folds = [([place[r] for r in fit], [place[r] for r in out]) for fit, out in self.declared()]
        kind, options = (StackingClassifier, {"stack_method": "predict_proba"}) if self.text else (StackingRegressor, {})
        named = [(f"branch{i}", branch) for i, branch in enumerate(stack.branches)]
        fitted = kind(named, stack.final, cv=folds, **options).fit(self.x[self.train], self.y[self.train])
        return fitted.predict_proba(new) if self.text else fitted.predict(new).reshape(len(new), 1)

    def run(self, stack, new, inner=None):
        inner, folds = inner or self.halves, list(self.declared())
        held = {}
        for rows, out in folds:
            held.update(zip(out, self.output(stack, rows, self.x[out], inner), strict=True))
        held = np.array([held[row] for row in self.train])
        return held, self.output(stack, self.train, new, inner, folds)

    def score(self, held):
        truth = self.y[self.train]
        if self.text:
            return float(balanced_accuracy_score(truth, np.unique(truth)[held.argmax(1)]))
        return float(np.sqrt(np.mean(np.square(held[:, 0] - truth))))


def anchor(path, data, query, stack, inside=None):
    """`inside` is the stack of one level that is compared with scikit-learn, by default `stack`."""
    case, new = Case(data), np.array(query["x"])
    held, replay = case.run(stack, new)
    leak = case.score(case.run(stack, new, lambda rows: [(rows, rows)])[0])
    score = case.score(held)
    assert abs(score - leak) > MARGIN, (path.name, score, leak)
    single = inside or stack
    gap = float(np.abs(case.scikit_learn(single, new) - case.run(single, new)[1]).max())
    assert gap < 1e-9, (path.name, gap)
    names = case.ids[case.train].tolist()

    def values(output):
        return (output.argmax(1).astype(float) if case.text else output[:, 0]).tolist()

    write(path, {
        "provenance": {
            "kind": "independent-reference",
            "source": "tools/derive_stack_scenarios.py: scikit-learn models, inner folds and SIMPLS in NumPy",
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        },
        **({"names": np.unique(case.y[case.train]).tolist()} if case.text else {}),
        "selection": {"ranked_scores": [score]},
        "oof": dict(zip(names, values(held), strict=True)),
        **({"probabilities": dict(zip(names, held.tolist(), strict=True))} if case.text else {}),
        "other_scores": {"learns_from_rows_that_the_branches_trained_on": leak},
        "replay": {
            "sample_ids": query["sample_ids"], "values": values(replay),
            **({"probabilities": dict(zip(query["sample_ids"], replay.tolist(), strict=True))} if case.text else {}),
        },
    }, 1)
    print("   ", score, leak, "scikit-learn", gap)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"

    def read(name):
        return json.loads((out / "data" / name).read_text())

    query = read("native_spectra_40x28.query.json")
    data = read("native_spectra_text_classes.json")
    case = Case(data)
    x, y = case.x[case.train], case.y[case.train]
    t = Simpls(2).fit(x, y).transform(x)
    gap = np.abs(Qda(ddof=0).fit(t, y).predict_proba(t) - QuadraticDiscriminantAnalysis().fit(t, y).predict_proba(t)).max()
    assert gap < 1e-10, gap
    classes = Stack([make_pipeline(Snv(), qda(1)), make_pipeline(Msc(), logistic(2))], logistic(2))
    anchor(out / "anchors" / "native.merge.predictions.classes.json", data, query, classes)
    inside = Stack([make_pipeline(Snv(), pls(1)), make_pipeline(Msc(), pls(2))], Ridge(0.5))
    nested = Stack([inside, make_pipeline(Msc(), pls(2))], Ridge(0.5))
    anchor(out / "anchors" / "native.merge.predictions.nested.json", read("native_spectra_40x28.json"), query, nested, inside)


if __name__ == "__main__":
    main()

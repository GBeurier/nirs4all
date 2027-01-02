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
from sklearn.preprocessing import StandardScaler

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
    """The final model learns from what the branches say of rows that they did not see.

    `features` are steps whose output the final model also reads, before the predictions. With
    `best`, it reads the branch model with the smallest error on the inner folds, then the rest.
    `new` is what the refitted stack reads for new rows: the branch models of the folds
    (`mean`, `weighted_mean` by the inverse of their errors, or `best_fold`), or the refitted ones."""

    def __init__(self, branches, final, features=(), best=0, new=None):
        self.branches, self.final, self.features, self.best, self.new = branches, final, features, best, new


class Residual:
    """A base model and a learner of what it misses, which both read the predictions of the branches.

    Its folds for the final fit are the inner ones, also for the predictions that both models read."""

    def __init__(self, branches, base, learner, gate=None):
        self.table, self.base, self.learner, self.gate = Stack(branches, None), base, learner, gate


class Mean:
    """The mean of what several models give: numbers, or the probabilities of the classes."""

    def __init__(self, models):
        self.models = models


class BySite:
    """One model for each site, fitted on the rows of the site alone."""

    def __init__(self, model, sites, new_sites):
        self.model, self.sites, self.new_sites = model, sites, new_sites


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
        if isinstance(model, Mean):
            return np.mean([self.output(part, rows, new, inner, folds) for part in model.models], axis=0)
        if isinstance(model, BySite):
            held = {tuple(row): site for row, site in zip(self.x, model.sites, strict=True)}
            asked = model.new_sites if len(new) == len(model.new_sites) else np.array([held[tuple(row)] for row in new])
            out = np.empty((len(new), len(np.unique(self.y[self.train]))))
            for site in np.unique(asked):
                own = rows[model.sites[rows] == site]
                assert len(np.unique(self.y[own])) == out.shape[1], "each site has every class"
                out[asked == site] = self.output(model.model, own, new[asked == site], inner)
            return out
        if isinstance(model, Residual):
            base, learner = self.residual(model, rows, new, inner)
            return base + (1.0 if model.gate is None else self.weight(model, rows, inner)) * learner
        if not isinstance(model, Stack):
            fitted = clone(model).fit(self.x[rows], self.y[rows])
            return fitted.predict_proba(new) if self.text else fitted.predict(new).reshape(len(new), 1)
        held, new = self.tables(model, rows, new, inner, folds)
        final = clone(model.final).fit(held, self.y[rows])
        return final.predict_proba(new) if self.text else final.predict(new).reshape(len(new), 1)

    def missed(self, model, rows, inner):
        """What the base misses for the rows that it did not see."""
        left = {}
        for fit, out in inner(rows):
            held, new = self.tables(model.table, fit, self.x[out], inner)
            left.update(zip(out, self.y[out] - clone(model.base).fit(held, self.y[fit]).predict(new).ravel(), strict=True))
        return np.array([left[row] for row in rows])

    def residual(self, model, rows, new, inner):
        held, new = self.tables(model.table, rows, new, inner)
        fits = ((model.base, self.y[rows]), (model.learner, self.missed(model, rows, inner)))
        return [clone(part).fit(held, goal).predict(new).reshape(len(new), 1) for part, goal in fits]

    def weight(self, model, rows, inner):
        """The least-squares weight of the learner on rows that it did not see, or zero."""
        learned = {}
        for fit, out in inner(rows):
            learned.update(zip(out, self.residual(model, fit, self.x[out], inner)[1].ravel(), strict=True))
        learned, missed = np.array([learned[row] for row in rows]), self.missed(model, rows, inner)
        learnability = 1 - np.sqrt(np.mean(np.square(missed - learned))) / missed.std()
        return float(np.clip(missed @ learned / (learned @ learned), 0, 1)) if learnability > model.gate else 0.0

    def tables(self, model, rows, new, inner, folds=None):
        """The table that the final model learns from, and the one that it predicts."""
        def table(rows, new, folds=None):
            found = [self.output(branch, rows, new, inner, folds) for branch in model.branches]
            # One column for two classes, that of the second one.
            return np.hstack([chances[:, 1:] if self.text and chances.shape[1] == 2 else chances for chances in found])

        held = {}
        for fit, out in folds or inner(rows):
            held.update(zip(out, table(fit, self.x[out]), strict=True))
        held = np.array([held[row] for row in rows])
        predicted = self.by_fold(model, new, inner, folds) if folds and model.new else table(rows, new, folds)
        if model.best:
            errors = np.square(held[:, : model.best] - self.y[rows, None]).sum(0)
            keep = [int(errors.argmin()), *range(model.best, held.shape[1])]
            held, predicted = held[:, keep], predicted[:, keep]
        steps = [clone(step).fit(self.x[rows]) for step in model.features]
        held = np.hstack([*(step.transform(self.x[rows]) for step in steps), held])
        return held, np.hstack([*(step.transform(new) for step in steps), predicted])

    def by_fold(self, stack, new, inner, folds):
        """What the branch models of the folds say of `new`, one column for each branch."""
        columns = []
        for branch in stack.branches:
            said = [self.output(branch, fit, np.vstack([new, self.x[out]]), inner)[:, 0] for fit, out in folds]
            errors = np.array([np.sqrt(np.mean((one[len(new):] - self.y[out]) ** 2)) for one, (_, out) in zip(said, folds, strict=True)])
            weights = {"mean": np.ones(len(folds)), "weighted_mean": 1 / errors, "best_fold": errors == errors.min()}[stack.new]
            columns.append(np.average([one[: len(new)] for one in said], axis=0, weights=weights))
        return np.column_stack(columns)

    def scikit_learn(self, stack, new):
        """A refit of one level on the declared folds."""
        place = {row: i for i, row in enumerate(self.train)}
        folds = [([place[r] for r in fit], [place[r] for r in out]) for fit, out in self.declared()]
        kind, options = (StackingClassifier, {"stack_method": "predict_proba"}) if self.text else (StackingRegressor, {})
        named = [(f"branch{i}", branch) for i, branch in enumerate(stack.branches)]
        fitted = kind(named, stack.final, cv=folds, passthrough=bool(stack.features), **options).fit(self.x[self.train], self.y[self.train])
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


class AsIs(TransformerMixin, BaseEstimator):
    def fit(self, x, y=None):
        return self

    def transform(self, x):
        return x


def write_anchor(path, case, query, ranked, held, replay, wrong):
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
        "selection": {"ranked_scores": ranked},
        "oof": dict(zip(names, values(held), strict=True)),
        **({"probabilities": dict(zip(names, held.tolist(), strict=True))} if case.text else {}),
        **({"other_scores": wrong} if wrong else {}),
        "replay": {
            "sample_ids": query["sample_ids"], "values": values(replay),
            **({"probabilities": dict(zip(query["sample_ids"], replay.tolist(), strict=True))} if case.text else {}),
        },
    }, 1)


def anchor(path, data, query, stack, inside=None, others=None):
    """`inside` is the stack of one level that is compared with scikit-learn, by default `stack`.
    `others` are recipes that must give another score."""
    case, new = Case(data), np.array(query["x"])
    held, replay = case.run(stack, new)
    leak = case.score(case.run(stack, new, lambda rows: [(rows, rows)])[0])
    score = case.score(held)
    assert abs(score - leak) > MARGIN, (path.name, score, leak)
    single = inside or stack
    gap = float(np.abs(case.scikit_learn(single, new) - case.run(single, new)[1]).max())
    assert gap < 1e-9, (path.name, gap)
    wrong = {key: case.score(case.run(other, new)[0]) for key, other in (others or {}).items()}
    assert all(abs(score - other) > MARGIN for other in wrong.values()), (path.name, score, wrong)
    write_anchor(path, case, query, [score], held, replay, {"learns_from_rows_that_the_branches_trained_on": leak, **wrong})
    print("   ", path.name, score, leak, wrong, "scikit-learn", gap)


def plain_anchor(path, data, query, models, others=None):
    """Recipes that end in models without a stack, ranked by their score. The best one is refitted."""
    case, new = Case(data), np.array(query["x"])
    runs = [case.run(model, new) for model in models]
    scores = [case.score(held) for held, _ in runs]
    order = np.argsort(scores, kind="stable")[:: -1 if case.text else 1]
    ranked = [scores[at] for at in order]
    assert len(ranked) < 2 or abs(ranked[0] - ranked[1]) > MARGIN, (path.name, ranked)
    held, replay = runs[order[0]]
    wrong = {key: case.score(case.run(model, new)[0]) for key, model in (others or {}).items()}
    assert all(abs(ranked[0] - other) > MARGIN for other in wrong.values()), (path.name, ranked, wrong)
    write_anchor(path, case, query, ranked, held, replay, wrong)
    print("   ", path.name, ranked, wrong)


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

    spectra = read("native_spectra_40x28.json")
    one, two, four = (make_pipeline(Msc(), pls(n)) for n in (1, 2, 4))
    first = Stack([one, two], Ridge(0.5))
    anchor(out / "anchors" / "native.stack.two_levels.json", spectra, query, Stack([one, two, four, first], Ridge(0.1)), first,
           others={"without_the_first_stack": Stack([one, two, four], Ridge(0.1))})
    three = [make_pipeline(Snv(), pls(1)), make_pipeline(Snv(), pls(3)), make_pipeline(Msc(), pls(2))]
    ends = [three[1], three[2]]
    plain_anchor(out / "anchors" / "native.stack.choice.json", spectra, query, [Stack(ends, Ridge(alpha)) for alpha in (0.1, 1000.0)])
    # One model after the branch: each list has its own, and the stack reads both.
    shared = [make_pipeline(Snv(), pls(2)), make_pipeline(Msc(), pls(2))]
    anchor(out / "anchors" / "native.stack.shared_model.json", spectra, query, Stack(shared, Ridge(0.5)),
           others={"first_branch": shared[0], "second_branch": shared[1]})
    one_level = Stack(ends, Ridge(0.5), [AsIs()])
    anchor(out / "anchors" / "native.merge.all.json", spectra, query, Stack(ends, Ridge(0.5), [Snv(), Msc()]), one_level,
           {"predictions_only": Stack(ends, Ridge(0.5)), "features_before_the_branch": one_level})
    # A branch that holds only a model gives the columns that enter it.
    ends_alone = [Ridge(0.1), make_pipeline(Snv(), pls(2)), Ridge(5.0)]
    once = Stack(ends_alone, Ridge(0.5), [AsIs()])
    anchor(out / "anchors" / "native.merge.all.models_only.json", spectra, query, Stack(ends_alone, Ridge(0.5), [AsIs(), Snv(), AsIs()]), once,
           {"predictions_only": Stack(ends_alone, Ridge(0.5)), "the_columns_that_enter_the_branch_once": Stack(ends_alone, Ridge(0.5), [AsIs(), Snv()])})
    anchor(out / "anchors" / "native.merge.predictions.selectors.json", spectra, query, Stack(three, Ridge(0.5), best=2),
           Stack(three, Ridge(0.5)), {"every_model": Stack(three, Ridge(0.5)), "first_model": Stack(three[::2], Ridge(0.5))})
    after = make_pipeline(StandardScaler(), Ridge(5.0))
    steps = Stack(ends, after)
    anchor(out / "anchors" / "native.stack.steps_after_merge.json", spectra, query, steps,
           others={"without_the_steps": Stack(ends, Ridge(5.0))})
    anchor(out / "anchors" / "native.stack.steps_after_merge.nested.json", spectra, query, Stack([steps, two], Ridge(0.5)), steps)
    # The automatic gate halves a fold three times, which leaves two rows to a branch model.
    ridges = [make_pipeline(Snv(), Ridge(0.1)), make_pipeline(Msc(), Ridge(5.0))]
    for name, gate in (("", None), (".auto_gate", 0.0)):
        parts = Residual(ridges, Ridge(20.0), pls(1), gate)
        plain_anchor(out / "anchors" / f"native.stack.residual_after_merge{name}.json", spectra, query, [parts], {"base_alone": Stack(ridges, Ridge(20.0))})
        case = Case(spectra)
        print("    gate", 1.0 if gate is None else case.weight(parts, case.train, case.halves))
    # The same models: only the values of the new rows change.
    for new, branches, features in [("mean", ends, [Snv(), Msc()]), ("weighted_mean", three, []), ("best_fold", [inside, three[2]], [])]:
        stacks = [Stack(branches, Ridge(0.5), features, new=rule) for rule in (new, None)]
        case, asked = Case(spectra), np.array(query["x"])
        (held, replay), (same, refitted) = (case.run(stack, asked) for stack in stacks)
        assert np.array_equal(held, same) and np.abs(replay - refitted).max() > MARGIN, new
        write_anchor(out / "anchors" / f"native.stack.new_rows.{new}.json", case, query, [case.score(held)], held, replay, {})
        print("    new rows", new, replay[:, 0], "refitted", refitted[:, 0])
    small, middle, large = (make_pipeline(Snv(), pls(n)) for n in (1, 2, 3))
    plain_anchor(out / "anchors" / "native.models.several_finals.json", spectra, query, [middle, Stack([small, large], Ridge(0.5))])
    votes = [make_pipeline(Snv(), logistic(1)), make_pipeline(Msc(), logistic(2))]
    plain_anchor(out / "anchors" / "native.merge.proba_mean.json", data, query, [Mean(votes)], {"first_branch": votes[0], "second_branch": votes[1]})
    sites, asked = read("native_sites_40x28.json"), read("native_sites_40x28.query.json")
    numbers, site = np.array(sites["dataset"]["y"]["values"]), np.array(sites["dataset"]["metadata"]["site"])
    middle = {name: np.median(numbers[site == name]) for name in np.unique(site)}
    classes = ["low" if number < middle[name] else "high" for number, name in zip(numbers, site, strict=True)]
    sites["dataset"] |= {"task_type": "classification", "y": {"dtype": "<U4", "shape": [len(classes)], "values": classes}}
    write(out / "data" / "native_sites_40x28.classes.json", sites)
    plain_anchor(out / "anchors" / "native.models.by_metadata.classes.json", sites, asked,
                 [BySite(logistic(1), site, np.array(asked["metadata"]["site"]))], {"one_model_for_all_rows": logistic(1)})


if __name__ == "__main__":
    main()

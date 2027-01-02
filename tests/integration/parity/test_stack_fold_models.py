"""New rows of a stack that reads the models of the folds, against the same stack in scikit-learn."""

import json
import zipfile
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor

import nirs4all
from nirs4all.operators.models import MetaModel, StackingConfig
from nirs4all.operators.models.selection import TopKByMetricSelector
from tests._core_reads import lines, numbers

RNG = np.random.default_rng(3)
X, NEW = RNG.normal(size=(60, 6)), RNG.normal(size=(8, 6))
Y = X @ np.array([1.0, -2.0, 0.5, 0.0, 0.0, 1.0]) + np.sin(3 * X[:, 0]) + RNG.normal(scale=0.1, size=60)


def rmse(truth: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.ravel(truth) - np.ravel(predicted)) ** 2)))


def reads(rule: str | None) -> dict[str, Any]:
    return {} if rule is None else {"stacking_config": StackingConfig(test_aggregation=rule)}


def bases() -> list[Any]:
    return [Ridge(5.0), ExtraTreesRegressor(20, random_state=0)]


class Stack:
    """Stacks on stacks, fitted by scikit-learn. A level is a learner and its rule for new rows; level 0 has the base models."""

    def __init__(self, y: np.ndarray, base: Callable[[], list[Any]], levels: list[tuple[Callable[[], Any], str | None]], score: Callable[..., float], highest: bool) -> None:
        self.y, self.base, self.levels, self.score, self.highest = y, base, levels, score, highest

    def said(self, model: Any, query: np.ndarray) -> np.ndarray:
        """The columns that the next level reads: the probabilities of a classifier, else the predictions."""
        return model.predict_proba(query) if hasattr(model, "predict_proba") else model.predict(query).reshape(len(query), -1)

    def scored(self, rows: np.ndarray, said: np.ndarray) -> float:
        return self.score(self.y[rows], said.argmax(axis=1) if said.shape[1] > 1 else said)

    def weights(self, scores: list[float], rule: str) -> np.ndarray:
        found = np.array(scores)
        if rule == "mean" or np.ptp(found) == 0:
            return np.ones(len(found))
        if rule == "best_fold":
            return np.arange(len(found)) == (found.argmax() if self.highest else found.argmin())
        return found - min(found.min(), 0) if self.highest else 1 / found

    def predict(self, level: int, rows: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]] | None, query: np.ndarray) -> list[np.ndarray]:
        """The predictions for `query` of each model of `level`, which learns `rows` and stacks on `folds`.

        The stack of a fold has no `folds`: it makes two of its rows, and reads the models that learned all of them.
        """
        if level == 0:
            return [self.said(model.fit(X[rows], self.y[rows]), query) for model in self.base()]
        learner, rule = self.levels[level - 1]
        own, rule, folds = folds, rule if folds else None, folds or halves(rows)
        held = [self.predict(level - 1, train, None, X[out]) for train, out in folds]
        order = np.concatenate([out for _, out in folds])
        learned = learner().fit(np.hstack([np.vstack(parts) for parts in zip(*held, strict=True)]), self.y[order])
        if rule is None:
            seen = self.predict(level - 1, rows, own, query)
        else:
            new = [self.predict(level - 1, train, None, query) for train, _ in folds]
            seen = []
            for model in range(len(held[0])):
                scores = [self.scored(out, held[fold][model]) for fold, (_, out) in enumerate(folds)]
                seen.append(np.average([said[model] for said in new], axis=0, weights=self.weights(scores, rule)))
        return [self.said(learned, np.hstack(seen))]


def halves(rows: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """The two folds that a stack makes inside a fold of two: each second row, in the order of the names."""
    ordered = np.array(sorted(rows, key=lambda row: str(int(row))))
    return [(ordered[1 - half::2], ordered[half::2]) for half in (0, 1)]


@pytest.mark.parametrize("rule", ["mean", "weighted_mean", "best_fold"])
def test_new_rows_read_the_fold_models(tmp_path, rule):
    split = KFold(3)
    meta = MetaModel(Ridge(0.1), stacking_config=StackingConfig(test_aggregation=rule))
    with nirs4all.run([split, *bases(), {"model": meta}], (X, Y), workspace_path=tmp_path / "workspace") as result:
        path = result.export(tmp_path / "stack.n4a")
    with zipfile.ZipFile(path) as file:
        states = json.loads(file.read("dagml/model.json"))["execution_bundle"]["refit_artifacts"]
    folds = [state.get("fold_id") for state in states]
    # The two base models of each fold, or the best fold of each one, then the final models.
    assert (len(folds) - folds.count(None), folds.count(None)) == (2 if rule == "best_fold" else 6, 3)

    stack = Stack(Y, bases, [(lambda: Ridge(0.1), rule)], rmse, highest=False)
    expected, = stack.predict(1, np.arange(60), list(split.split(X)), NEW)
    np.testing.assert_allclose(numbers(nirs4all.predict(path, NEW).predicted), expected.ravel(), atol=1e-9)


@pytest.mark.parametrize("rule", ["weighted_mean", "best_fold"])
def test_the_folds_are_ranked_by_the_metric_of_the_run(tmp_path, rule):
    """A fold with targets that vary little has a small error and a poor R², which is below zero here."""
    y = Y * np.repeat([4.0, 1.0, 0.1], 20) + np.repeat([0.0, 0.0, 3.0], 20)
    split, levels = KFold(3), [(lambda: Ridge(0.1), rule)]
    with nirs4all.run([split, *bases(), {"model": MetaModel(Ridge(0.1), **reads(rule))}], (X, y), selection={"metric": "r2"}) as result:
        path = result.export(tmp_path / "stack.n4a")
    said = {name: Stack(y, bases, levels, score, highest).predict(1, np.arange(60), list(split.split(X)), NEW)[0].ravel() for name, score, highest in (("r2", r2_score, True), ("rmse", rmse, False))}
    assert np.abs(said["r2"] - said["rmse"]).max() > 0.01
    np.testing.assert_allclose(numbers(nirs4all.predict(path, NEW).predicted), said["r2"], atol=1e-9)


@pytest.mark.parametrize("rules", [("best_fold", None), ("weighted_mean", "best_fold"), ("best_fold", "weighted_mean")])
def test_a_third_model_reads_the_complete_stacks_of_the_folds(tmp_path, rules):
    """The rule of a stack is for the rows after the run. The stack of a fold reads the models of its own rows."""
    split = KFold(2)

    def models() -> list[Any]:
        return [Ridge(5.0), KNeighborsRegressor(3)]  # Models that do not depend on the order of the rows.

    learners = [(lambda: Ridge(0.1), rules[0]), (lambda: Ridge(2.0), rules[1])]
    steps = [
        split, *models(),
        {"name": "first", "model": MetaModel(Ridge(0.1), source_models=["Ridge", "KNeighborsRegressor"], **reads(rules[0]))},
        {"name": "second", "model": MetaModel(Ridge(2.0), source_models=["first"], **reads(rules[1]))},
    ]
    data = (np.vstack([X, NEW]), np.append(Y, np.zeros(8)), {"train": np.arange(60), "test": np.arange(60, 68)})
    stack, folds = Stack(Y, models, learners, rmse, highest=False), list(split.split(X))
    with nirs4all.run(steps, data) as result:
        rows = [row for row in lines(result) if row["name"] == "second"]
        final, = [row for row in rows if row["fold"] == "refit" and row["partition"] == "test"]
        for number, (train, out) in enumerate(folds):
            fold, = [row for row in rows if row["fold"] == f"fold{number}" and row["partition"] == "cv"]
            expected, = stack.predict(2, train, None, X[out])
            np.testing.assert_allclose(np.ravel(fold["predicted"]), expected.ravel()[np.argsort(np.argsort(fold["positions"]))], atol=1e-9)
        path = final["model"].export(tmp_path / "stack.n4a")
    expected, = stack.predict(2, np.arange(60), folds, NEW)
    np.testing.assert_allclose(np.ravel(final["predicted"]), expected.ravel(), atol=1e-9)
    np.testing.assert_allclose(numbers(nirs4all.predict(path, NEW).predicted), expected.ravel(), atol=1e-9)


@pytest.mark.parametrize("rule", ["weighted_mean", "best_fold"])
def test_a_stack_of_classifiers_reads_the_probabilities_of_the_folds(tmp_path, rule):
    y = np.digitize(X[:, 0] + 0.8 * X[:, 1] * X[:, 2], [-0.5, 0.5])
    split = StratifiedKFold(3)

    def models() -> list[Any]:
        return [GaussianNB(), LogisticRegression(C=0.3)]

    with nirs4all.run([split, *models(), {"model": MetaModel(LogisticRegression(), use_proba=True, **reads(rule))}], (X, y)) as result:
        path = result.export(tmp_path / "stack.n4a")
    stack = Stack(y, models, [(LogisticRegression, rule)], balanced_accuracy_score, highest=True)
    expected, = stack.predict(1, np.arange(60), list(split.split(X, y)), NEW)
    answer = nirs4all.predict(path, NEW)
    np.testing.assert_allclose(answer.probabilities, expected, atol=2e-3)
    np.testing.assert_array_equal(numbers(answer.predicted), expected.argmax(axis=1))


@pytest.mark.parametrize("choice", ["top_two", "each_class", "best_of_a_branch"])
def test_a_saved_stack_keeps_the_choice_of_each_fold(tmp_path, choice):
    """The folds inside each fold choose other models than the folds of the run, and the file answers as the run."""
    selector = TopKByMetricSelector(k=2) if choice == "top_two" else TopKByMetricSelector(k=1, per_class=True)
    models = [Ridge(1.0), KNeighborsRegressor(5), {"name": "heavy", "model": Ridge(30.0)}, {"name": "near", "model": KNeighborsRegressor(2)}]
    first: list[Any] = [*models, {"name": "first", "model": MetaModel(Ridge(0.1), selector=selector)}]
    if choice == "best_of_a_branch":
        first = [{"branch": [models[:2], models[2:]]}, {"merge": {"predictions": [{"branch": 0, "select": "best"}, {"branch": 1, "select": "best"}]}}, {"name": "first", "model": Ridge(0.1)}]
    last = {"model": MetaModel(Ridge(0.2), source_models=["first"], **reads("weighted_mean"))}
    for seed in range(3):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(64, 5))
        y = 1.2 * x[:, 0] + 1.5 * np.sin(2 * x[:, 1]) + rng.normal(0, 0.6, 64)
        with nirs4all.run([KFold(3), *first, last], (x, y, {"train": np.arange(48), "test": np.arange(48, 64)})) as result:
            path = result.export(tmp_path / f"{seed}.n4a")
            final = result.best
        assert final.refitted and final.name.startswith("MetaModel")
        order = np.asarray(final.predictions("test").positions) - 48
        np.testing.assert_allclose(numbers(nirs4all.predict(path, x[48:]).predicted)[order], numbers(final.predictions("test").predicted), atol=1e-9)

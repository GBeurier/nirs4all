"""A stack that the user exports or opens again, against the same fits in scikit-learn."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

import nirs4all
from nirs4all import open_workspace
from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.residual import ResidualModel
from tests._core_reads import lines, numbers

RNG = np.random.default_rng(21)
X, NEW = RNG.normal(size=(60, 7)), RNG.normal(size=(9, 7))
Y = 3 * X[:, 0] - 2 * X[:, 1] + X[:, 2] * X[:, 3] + 0.3 * RNG.normal(size=60)
SPLIT = KFold(3)


def held_out(model: Any, y: np.ndarray, split: Any = SPLIT, method: str = "predict") -> np.ndarray:
    """What the models of the folds say of the rows that they did not learn."""
    said = [(out, getattr(model.fit(X[train], y[train]), method)(X[out])) for train, out in split.split(X, y)]
    found = np.empty((len(X), *said[0][1].shape[1:]))
    for out, values in said:
        found[out] = values
    return found


STARTED: list[tuple[float, bool]] = []


class Watched(Ridge):
    """Notes its parameter, and whether it was fitted, at the start of each fit."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        STARTED.append((self.alpha, hasattr(self, "coef_")))
        return super().fit(X, y, sample_weight)


def rmse(truth: np.ndarray, said: np.ndarray) -> float:
    return float(np.sqrt(np.mean((truth - said) ** 2)))


def test_two_stacks_of_one_run_have_their_own_files(tmp_path: Path) -> None:
    stacks = {"good": ("pls", PLSRegression(3)), "poor": ("ridge", Ridge(500.0))}
    recipe = [SPLIT, *({"name": name, "model": model} for name, model in stacks.values()),
              *({"name": name, "model": MetaModel(Ridge(0.5), source_models=[source])} for name, (source, _) in stacks.items())]
    expected, scores = {}, {}
    for name, (_, model) in stacks.items():
        seen = held_out(model, Y).reshape(60, -1)
        expected[name] = Ridge(0.5).fit(seen, Y).predict(model.fit(X, Y).predict(NEW).reshape(9, -1))
    with nirs4all.run(recipe, (X, Y)) as result:
        assert result.best.name == "good"  # The first of the two stacks.
        for name in stacks:
            row, = lines(result, name=name, fold="folds", partition="cv")
            scores[name] = row["score"]
            np.testing.assert_allclose(np.ravel(numbers(nirs4all.predict(row["model"].export(tmp_path / f"{name}.n4a"), NEW).predicted)), expected[name], atol=1e-9)
        np.testing.assert_allclose(np.ravel(numbers(nirs4all.predict(result.export(tmp_path / "best.n4a"), NEW).predicted)), expected["good"], atol=1e-9)
    assert scores["good"] < scores["poor"]


def test_each_branch_gives_its_mean_probability_of_each_class(tmp_path: Path) -> None:
    y = np.digitize(X[:, 0] + 0.7 * X[:, 1] ** 2, [0.0, 1.0])
    split = StratifiedKFold(3)
    branches = [[LogisticRegression(C=0.1), KNeighborsClassifier(5)], [LogisticRegression(C=3.0), KNeighborsClassifier(9)]]
    merge = {"merge": {"predictions": [{"branch": number, "aggregate": "proba_mean"} for number in (0, 1)]}}
    with nirs4all.run([split, {"branch": branches}, merge, {"model": LogisticRegression(C=0.5)}], (X, y)) as result:
        path = result.export(tmp_path / "stack.n4a")
    seen = np.hstack([np.mean([held_out(model, y, split, "predict_proba") for model in branch], axis=0) for branch in branches])
    new = np.hstack([np.mean([model.fit(X, y).predict_proba(NEW) for model in branch], axis=0) for branch in branches])
    assert new.shape == (9, 6)
    learner = LogisticRegression(C=0.5).fit(seen, y)
    answer = nirs4all.predict(path, NEW)
    np.testing.assert_allclose(answer.probabilities, learner.predict_proba(new), atol=1e-4)
    # Another order of the classes or of the branches changes the answer more.
    assert min(np.abs(learner.predict_proba(new[:, order]) - learner.predict_proba(new)).max() for order in ([3, 4, 5, 0, 1, 2], [1, 0, 2, 4, 3, 5])) > 1e-2


def test_models_without_a_positive_r2_count_equally(tmp_path: Path) -> None:
    """Both models are worse than the mean of the targets, and not equally bad."""
    y, models = np.random.default_rng(2).normal(size=60), [KNeighborsRegressor(1), DecisionTreeRegressor(random_state=0)]
    assert all(r2_score(y[out], model.fit(X[train], y[train]).predict(X[out])) < -0.05 for model in models for train, out in SPLIT.split(X))
    predicted = {}
    for rule in ("weighted_mean", "mean"):
        entry = {"branch": 0, "aggregate": rule, "metric": "r2"} if rule == "weighted_mean" else {"branch": 0, "aggregate": rule}
        with nirs4all.run([SPLIT, {"branch": [models]}, {"merge": {"predictions": [entry]}}, {"model": Ridge(0.1)}], (X, y)) as result:
            predicted[rule] = np.ravel(numbers(nirs4all.predict(result.export(tmp_path / f"{rule}.n4a"), NEW).predicted))
    seen = np.mean([held_out(model, y) for model in models], axis=0).reshape(-1, 1)
    new = np.mean([model.fit(X, y).predict(NEW) for model in models], axis=0).reshape(-1, 1)
    for said in predicted.values():
        np.testing.assert_allclose(said, Ridge(0.1).fit(seen, y).predict(new), atol=1e-9)


def test_an_opened_stack_has_each_prediction_beside_its_sample(tmp_path: Path) -> None:
    """The names are in no order, and the selector learns from the targets of the training rows of each fit."""
    names = [f"s{number}" for number in np.random.default_rng(4).permutation(900)[:60]]
    split = KFold(2)
    recipe = [split, SelectKBest(f_regression, k=2), {"name": "base", "model": Ridge(1.0)}, {"name": "stack", "model": MetaModel(Ridge(0.1), source_models=["base"])}]
    with nirs4all.run(recipe, {"X": X, "y": Y, "sample_ids": names}, workspace_path=tmp_path):
        pass
    base = make_pipeline(SelectKBest(f_regression, k=2), Ridge(1.0))
    with open_workspace(tmp_path) as workspace:
        rows = [row for row in lines(workspace.results(), partition="cv") if row["name"] == "stack"]
    for number, (train, out) in enumerate(split.split(X)):
        ordered = np.array(sorted(train, key=lambda row: names[row]))
        seen = np.empty((len(train), 1))
        for half in (0, 1):
            inside = np.arange(len(train)) % 2 == half
            seen[inside, 0] = base.fit(X[ordered[~inside]], Y[ordered[~inside]]).predict(X[ordered[inside]])
        stack = Ridge(0.1).fit(seen, Y[ordered])
        said = dict(zip((names[row] for row in out), stack.predict(base.fit(X[train], Y[train]).predict(X[out]).reshape(-1, 1)), strict=True))
        fold, = [row for row in rows if row["fold"] == f"fold{number}"]
        assert sorted(fold["sample_ids"]) == sorted(said)
        np.testing.assert_allclose(np.ravel(fold["predicted"]), [said[name] for name in fold["sample_ids"]], atol=1e-9)
        np.testing.assert_allclose(np.ravel(fold["measured"]), [Y[names.index(name)] for name in fold["sample_ids"]])


def test_an_opened_run_of_two_targets_has_the_error_of_each(tmp_path: Path) -> None:
    targets = np.column_stack([Y, 50 - 4 * X[:, 4] + X[:, 5] ** 2])
    data = {"X": X, "y": targets, "target_names": ["protein", "moisture"], "sample_ids": [f"r{99 - row}" for row in range(60)]}
    with nirs4all.run([SPLIT, ResidualModel(base=PLSRegression(2), learner=KNeighborsRegressor(3), gate=False, name="whole")], data, workspace_path=tmp_path):
        pass
    with open_workspace(tmp_path) as workspace:
        rows = list(lines(workspace.results(), partition="cv", name="whole"))
    assert {row["fold"] for row in rows} == {"fold0", "fold1", "fold2", "folds"}
    for row in rows:
        order = [99 - int(name[1:]) for name in row["sample_ids"]]
        truth, said = np.asarray(row["measured"]), np.asarray(row["predicted"])
        np.testing.assert_allclose(truth, targets[order])
        errors = [rmse(truth[:, column], said[:, column]) for column in (0, 1)]
        assert row["rows"].score("rmse") == pytest.approx(np.mean(errors))
        # The score that chooses divides the error of each target by its spread in the run.
        assert row["score"] == pytest.approx(np.mean(errors / targets.std(axis=0)))
        assert max(errors) < 4  # A swap of the columns, or the correction alone, gives 50.


def test_a_saved_recipe_learns_another_cohort(tmp_path: Path) -> None:
    recipe = [StandardScaler(with_std=False), SPLIT, PLSRegression(3, scale=False)]
    with nirs4all.run(recipe, (X[:30], Y[:30]), workspace_path=tmp_path) as result:
        run_id = result.best.run
    with open_workspace(tmp_path) as workspace:
        workspace.save_recipe("mine", None, from_run=run_id)
        saved = workspace.recipe("mine")["recipe"]
    x, y = 5 * X[36:], Y[36:]
    with nirs4all.run(saved, (x, y)) as result:
        for number, (train, out) in enumerate(SPLIT.split(x)):
            fold, = lines(result, fold=f"fold{number}", partition="cv")
            told = PLSRegression(3, scale=False).fit(x[train], y[train]).predict(x[out]).ravel()
            np.testing.assert_allclose(np.ravel(fold["predicted"])[np.argsort(fold["positions"])], told, atol=1e-9)


def test_a_fitted_estimator_starts_each_trial_of_its_stack_unfitted() -> None:
    STARTED.clear()
    mine = Watched(alpha=3.0).fit(X[:, :1], Y)
    coefficients = mine.coef_.copy()
    STARTED.clear()
    search = {"sampler": "grid", "model_params": {"alpha": [0.1, 10.0]}}
    nirs4all.run([KFold(2), Ridge(), {"model": MetaModel(mine), "finetune_params": search}], (X, Y))
    assert {alpha for alpha, _ in STARTED} == {0.1, 10.0} and not any(fitted for _, fitted in STARTED)
    np.testing.assert_array_equal(mine.coef_, coefficients)
    assert mine.alpha == 3.0

"""How a stack ranks classifiers when the merge names no metric."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import lines

pytestmark = pytest.mark.sklearn

TRAIN, TOTAL = 90, 150
# The RMSE of the class numbers ranks the constant model first in the first two cases.
CASES = pytest.mark.parametrize("seed, names, shares", [
    (26, [0, 1], [0.75, 0.25]),
    (29, [0, 1, 2], [0.2, 0.6, 0.2]),
    (29, [1, 0, 2], [0.2, 0.6, 0.2]),
], ids=["two-classes", "three-classes", "renumbered"])


def _splitter() -> StratifiedKFold:
    return StratifiedKFold(3, shuffle=True, random_state=1)


def _bases() -> list[Any]:
    return [DummyClassifier(strategy="most_frequent"), KNeighborsClassifier(3), LogisticRegression(class_weight="balanced")]


def _cohort(seed: int, names: list[int], shares: list[float]) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    codes = rng.choice(len(names), TOTAL, p=shares)
    return (np.eye(len(names), 6)[codes] * 1.1 + rng.normal(size=(TOTAL, 6))).astype(np.float32), np.array(names)[codes]


def _final_row(x: np.ndarray, y: np.ndarray, first: dict[str, Any], second: dict[str, Any], last: Any, path: Path) -> dict[str, Any]:
    dataset = SpectroDataset("classes")
    for rows, partition in ((slice(0, TRAIN), "train"), (slice(TRAIN, None), "test")):
        dataset.add_samples(x[rows], {"partition": partition})
        dataset.add_targets(y[rows])
    pipeline = [
        _splitter(),
        {"branch": [[{"model": model} for model in _bases()], [GaussianNB()]]},
        {"merge": {"predictions": [{"branch": 0, **first}, {"branch": 1, **second}]}},
        {"model": last},
    ]
    with nirs4all.run(pipeline, dataset, random_state=0, workspace_path=path, save_charts=False, verbose=0) as result:
        return lines(result, partition="test", fold="refit")[-1]


def _fold_scores(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean balanced accuracy of the validation folds, for each base model."""
    predictions = [cross_val_predict(model, x[:TRAIN], y[:TRAIN], cv=_splitter()) for model in _bases()]
    folds = [rows for _, rows in _splitter().split(x[:TRAIN], y[:TRAIN])]
    return np.array([np.mean([balanced_accuracy_score(y[rows], values[rows]) for rows in folds]) for values in predictions])


@CASES
@pytest.mark.parametrize("select, count", [("best", 1), ({"top_k": 2}, 2)], ids=["best", "top-2"])
@pytest.mark.parametrize("metric", [{}, {"metric": "balanced_accuracy"}], ids=["default", "named"])
def test_the_best_classifiers_have_the_best_balanced_accuracy(
    seed: int, names: list[int], shares: list[float], select: Any, count: int, metric: dict[str, str], tmp_path: Path,
) -> None:
    x, y = _cohort(seed, names, shares)
    chosen = np.argsort(-_fold_scores(x, y))[:count]  # The columns are in the order of the ranks.
    models = [*(_bases()[index] for index in chosen), GaussianNB()]
    reference = StackingClassifier([(str(index), model) for index, model in enumerate(models)], cv=_splitter(), stack_method="predict_proba",
                                   final_estimator=DecisionTreeClassifier(random_state=0)).fit(x[:TRAIN], y[:TRAIN])
    row = _final_row(x, y, {"select": select, **metric}, {}, DecisionTreeClassifier(random_state=0), tmp_path)
    np.testing.assert_array_equal(np.ravel(row["predicted"]), reference.predict(x[TRAIN:]))


@pytest.mark.parametrize("aggregate", ["separate", "proba_mean"])
def test_the_choice_is_the_same_when_the_stack_reads_probabilities(aggregate: str, tmp_path: Path) -> None:
    x, y = _cohort(29, [0, 1, 2], [0.2, 0.6, 0.2])
    model = _bases()[int(np.argmax(_fold_scores(x, y)))]
    reference = StackingClassifier([("chosen", model), ("bayes", GaussianNB())], cv=_splitter(), stack_method="predict_proba",
                                   final_estimator=LogisticRegression()).fit(x[:TRAIN], y[:TRAIN])
    row = _final_row(x, y, {"select": "best", "aggregate": aggregate, "proba": True}, {"proba": True}, LogisticRegression(), tmp_path)
    expected = reference.predict_proba(x[TRAIN:])
    np.testing.assert_allclose(np.asarray(row["probabilities"]).reshape(expected.shape), expected, atol=1e-4)


def test_a_weighted_mean_of_probabilities_counts_the_models_equally(tmp_path: Path) -> None:
    """Class probabilities have no validation score. SDK 1.10.0 gave this result without a message."""
    x, y = _cohort(29, [0, 1, 2], [0.2, 0.6, 0.2])
    models = [*_bases(), GaussianNB()]
    folds = [cross_val_predict(model, x[:TRAIN], y[:TRAIN], cv=_splitter(), method="predict_proba") for model in models]
    final = [model.fit(x[:TRAIN], y[:TRAIN]).predict_proba(x[TRAIN:]) for model in models]
    train, test = (np.hstack([np.mean(values[:3], axis=0), values[3]]) for values in (folds, final))
    expected = LogisticRegression().fit(train, y[:TRAIN]).predict_proba(test)
    with pytest.warns(UserWarning, match="counts the models equally"):
        row = _final_row(x, y, {"aggregate": "weighted_mean", "proba": True}, {"proba": True}, LogisticRegression(), tmp_path)
    np.testing.assert_allclose(np.asarray(row["probabilities"]).reshape(expected.shape), expected, atol=1e-4)

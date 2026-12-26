"""Every model of a branch gives a column to the final model, computed again with scikit-learn.

A model reads the spectra as they are at its place in the branch, and never the
predictions of a model written before it.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

import nirs4all
from nirs4all.operators.models import MetaModel

N_TRAIN, N_ROWS = 54, 72
CV = KFold(3, shuffle=True, random_state=42)
TRAIN, TEST = np.arange(N_TRAIN), np.arange(N_TRAIN, N_ROWS)
Folds = list[tuple[np.ndarray, np.ndarray]]
Join = Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]

A, B, C = Ridge(alpha=2.0), PLSRegression(n_components=2), Ridge(alpha=1.0)
TREE = DecisionTreeRegressor(max_depth=4, random_state=1)
MERGE = {"merge": "predictions"}


def _pca() -> PCA:
    return PCA(n_components=3)


@pytest.fixture(scope="module")
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(N_ROWS, 6))
    return X, 2 * X[:, 0] - X[:, 1] + 1.5 * X[:, 2] * X[:, 3] + 0.3 * rng.normal(size=N_ROWS)


def _inner_folds(rows: np.ndarray) -> Folds:
    """Two alternating halves of the training rows, ordered by their text identity."""
    order = np.asarray(sorted(rows, key=lambda row: f"s{row}"))
    halves = np.sort(order[::2]), np.sort(order[1::2])
    return [(halves[1], halves[0]), (halves[0], halves[1])]


def _best_then_last(oof: np.ndarray, y: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The better of the two first columns, by the RMSE on the inner folds, then the last column."""
    keep = [int(np.argmin(((oof[:, :2] - y[:, None]) ** 2).mean(axis=0))), 2]
    return oof[:, keep], query[:, keep]


def _mean_then_last(oof: np.ndarray, y: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.column_stack([part[:, :2].mean(axis=1), part[:, 2]]) for part in (oof, query))  # type: ignore[return-value]


def _stack(X: np.ndarray, y: np.ndarray, bases: list[Any], final: Any, fit: np.ndarray, query: np.ndarray, folds: Folds,
           join: Join | None = None, method: str = "predict") -> np.ndarray:
    def columns(train: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return np.column_stack([getattr(clone(base).fit(X[train], y[train]), method)(X[rows]) for base in bases])

    query_columns = columns(fit, query)
    oof = np.full((N_ROWS, query_columns.shape[1]), np.nan)
    for train, held_out in folds:
        oof[held_out] = columns(train, held_out)
    learned = oof[fit]
    if join is not None:
        learned, query_columns = join(learned, y[fit], query_columns)
    return np.ravel(clone(final).fit(learned, y[fit]).predict(query_columns))


def _rows(result: Any, **scope: str) -> tuple[np.ndarray, np.ndarray]:
    row = result.predictions.filter_predictions(**scope, load_arrays=True)[-1]
    return np.asarray(row["sample_indices"]), np.ravel(row["y_pred"])


_OTHER = [_pca(), {"model": C}]
_LAST = make_pipeline(_pca(), C)
_BETWEEN = [{"model": A}, _pca(), {"model": B}]
_TWELVE = [Ridge(alpha=1.0 + i) for i in range(11)]
CASES: dict[str, tuple[list[Any], list[Any], Any, Join | None]] = {
    "transform_between": ([{"branch": [_BETWEEN, _OTHER]}, MERGE], [A, make_pipeline(_pca(), B), _LAST], TREE, None),
    "no_transform": ([{"branch": [[{"model": A}, {"model": B}], _OTHER]}, MERGE], [A, B, _LAST], TREE, None),
    "three_models": (
        [{"branch": [[{"model": A}, StandardScaler(), {"model": B}, _pca(), {"model": C}], _OTHER]}, MERGE],
        [A, make_pipeline(StandardScaler(), B), make_pipeline(StandardScaler(), _pca(), C), _LAST], TREE, None),
    "transform_after_the_only_model": ([{"branch": [[{"model": A}, _pca()], _OTHER]}, MERGE], [A, _LAST], TREE, None),
    "one_branch": ([{"branch": [_BETWEEN]}, MERGE], [A, make_pipeline(_pca(), B)], TREE, None),
    "transform_before_the_branch": (
        [StandardScaler(), {"branch": [_BETWEEN, _OTHER]}, MERGE],
        [make_pipeline(StandardScaler(), A), make_pipeline(StandardScaler(), _pca(), B), make_pipeline(StandardScaler(), _LAST)], TREE, None),
    "target_step_between": (
        [{"branch": [[{"model": A}, {"y_processing": StandardScaler()}, {"model": Ridge(alpha=9.0)}], _OTHER]}, MERGE],
        [A, TransformedTargetRegressor(Ridge(alpha=9.0), transformer=StandardScaler()), _LAST], Ridge(alpha=0.1), None),
    "named_branches": ([{"branch": {"one": _BETWEEN, "two": _OTHER}}, MERGE], [A, make_pipeline(_pca(), B), _LAST], TREE, None),
    "more_than_ten_steps": (
        [{"branch": [[*({"model": model} for model in _TWELVE), _pca(), {"model": B}], _OTHER]}, MERGE], [*_TWELVE, make_pipeline(_pca(), B), _LAST], TREE, None),
    "positions": ([{"branch": [_BETWEEN, _OTHER]}, {"merge": {"predictions": [1, 0]}}], [_LAST, A, make_pipeline(_pca(), B)], TREE, None),
    "best_of_a_branch": (
        [{"branch": [_BETWEEN, _OTHER]}, {"merge": {"predictions": [{"branch": 0, "select": "best"}, {"branch": 1}]}}],
        [A, make_pipeline(_pca(), B), _LAST], TREE, _best_then_last),
    "mean_of_a_branch": (
        [{"branch": [_BETWEEN, _OTHER]}, {"merge": {"predictions": [{"branch": 0, "aggregate": "mean"}, {"branch": 1}]}}],
        [A, make_pipeline(_pca(), B), _LAST], Ridge(alpha=0.1), _mean_then_last),
}


@pytest.mark.parametrize("wrapped", [False, True], ids=["estimator", "MetaModel"])
@pytest.mark.parametrize("case", list(CASES))
def test_every_model_is_a_source_of_the_final_model(tmp_path: Path, data: Any, case: str, wrapped: bool) -> None:
    X, y = data
    steps, bases, final, join = CASES[case]
    step = {"model": MetaModel(final) if wrapped else final}
    with nirs4all.run([CV, *steps, step], (X, y, {"train": N_TRAIN}), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        folds, pooled = list(CV.split(TRAIN)), np.empty(N_TRAIN)
        for index, (train, _) in enumerate(folds):
            rows, predicted = _rows(result, partition="val", fold_id=str(index))
            pooled[rows] = _stack(X, y, bases, final, train, rows, _inner_folds(train), join)
            np.testing.assert_allclose(predicted, pooled[rows], rtol=0, atol=1e-5)
        rows, predicted = _rows(result, partition="test", fold_id="final")
        expected = _stack(X, y, bases, final, TRAIN, TEST, folds, join)
        np.testing.assert_allclose(predicted, expected[rows - N_TRAIN], rtol=0, atol=1e-5)
        # Named branches also show their models, so the best score can be the score of a branch.
        final_model = result.predictions.filter_predictions(partition="val", fold_id="avg")[-1]
        assert final_model["val_score"] == pytest.approx(np.sqrt(np.mean((pooled - y[:N_TRAIN]) ** 2)), abs=1e-5)
        source = {"source": result.predictions.filter_predictions(partition="test", fold_id="final")[-1]} if case == "named_branches" else {}
        archive = result.export(tmp_path / "stack.n4a", **source)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, X[TEST]).y_pred), expected, rtol=0, atol=1e-5)


def test_every_model_is_in_the_mean(tmp_path: Path, data: Any) -> None:
    X, y = data
    bases = [A, make_pipeline(_pca(), B), _LAST]

    def mean(train: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return np.mean([np.ravel(clone(base).fit(X[train], y[train]).predict(X[rows])) for base in bases], axis=0)

    pooled = np.empty(N_TRAIN)
    for train, rows in CV.split(TRAIN):
        pooled[rows] = mean(train, rows)
    steps = [CV, {"branch": [_BETWEEN, _OTHER]}, {"merge": "mean"}]
    with nirs4all.run(steps, (X, y, {"train": N_TRAIN}), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((pooled - y[:N_TRAIN]) ** 2)), abs=1e-5)
        assert result.best_score == pytest.approx(np.sqrt(np.mean((mean(TRAIN, TEST) - y[TEST]) ** 2)), abs=1e-5)
        archive = result.export(tmp_path / "mean.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, X[TEST]).y_pred), mean(TRAIN, TEST), rtol=0, atol=1e-5)


class _Recorded(LogisticRegression):
    """Keep the rows of each fit: the inner folds are drawn by DAG-ML."""

    fitted: list[np.ndarray] = []

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).fitted.append(np.asarray(X))
        return super().fit(X, y, sample_weight)


@pytest.mark.parametrize("probabilities", [False, True])
def test_every_classifier_is_a_source_of_the_final_model(tmp_path: Path, data: Any, probabilities: bool) -> None:
    X, values = data
    y = np.digitize(values, np.quantile(values, [0.33, 0.66]))
    first, second, final = LogisticRegression(C=0.1), LogisticRegression(C=1.0), LogisticRegression(C=10.0)
    merge = {"merge": {"predictions": [{"branch": index, "proba": True} for index in range(2)]}} if probabilities else MERGE
    steps = [{"branch": [[{"model": _Recorded(C=0.1)}, _pca(), {"model": second}], [_pca(), {"model": final}]]}, merge, {"model": final}]
    bases = [first, make_pipeline(_pca(), second), make_pipeline(_pca(), final)]
    _Recorded.fitted.clear()
    with nirs4all.run([CV, *steps], (X, y, {"train": N_TRAIN}), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        fits = [np.flatnonzero((np.abs(X[:, None] - matrix[None]) < 1e-5).all(axis=2).any(axis=1)) for matrix in _Recorded.fitted]
        folds = list(CV.split(TRAIN))
        method = "predict_proba"  # Also when the merge does not say it.
        for index, (train, _) in enumerate(folds):
            inner = [(rows, np.setdiff1d(train, rows)) for rows in fits if len(rows) < len(train) and np.isin(rows, train).all()]
            assert len(inner) == 2
            assert sorted(np.concatenate([held_out for _, held_out in inner])) == sorted(train)
            rows, predicted = _rows(result, partition="val", fold_id=str(index))
            np.testing.assert_array_equal(predicted, _stack(X, y, bases, final, train, rows, inner, method=method))
        rows, predicted = _rows(result, partition="test", fold_id="final")
        np.testing.assert_array_equal(predicted, _stack(X, y, bases, final, TRAIN, rows, folds, method=method))

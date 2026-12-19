"""Learned preprocessing must never observe its model fold's validation data."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.models import MetaModel
from nirs4all.pipeline.dagml import run_paths


class RecordingTransform(TransformerMixin, BaseEstimator):
    fits: ClassVar[list[tuple[tuple[float, ...], tuple[float, ...]]]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> RecordingTransform:
        self.fits.append((tuple(X[:, 0]), tuple(np.asarray(y).ravel())))
        self.mean_ = X.mean(axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X - self.mean_)


class FoldData:
    name = "fold-scope"

    def __init__(self) -> None:
        self.X = np.column_stack((np.arange(7.0), np.arange(7.0) ** 2))
        self.targets = (np.arange(7.0) + 10).reshape(-1, 1)

    def x_rows(self, samples: list[int], layout: str = "2d") -> np.ndarray:
        return self.X[samples]

    def y(self, selector: dict[str, Any], include_augmented: bool = False) -> np.ndarray:
        return self.targets[sorted(selector["sample"])]

    def index_column(self, column: str, selector: dict[str, Any]) -> list[int]:
        if "sample" in selector:
            return sorted(selector["sample"])
        if not selector:
            return list(range(7))
        return list(range(6)) if selector["partition"] == "train" else [6]

    def metadata_column(self, column: str, selector: dict[str, Any]) -> np.ndarray:
        return np.asarray(["a", "b", "a", "b", "a", "b", "a"])


@pytest.fixture
def fold_scope(monkeypatch: pytest.MonkeyPatch) -> tuple[FoldData, list[tuple[list[int], list[int]]]]:
    data = FoldData()
    folds = [(train.tolist(), val.tolist()) for train, val in KFold(3).split(data.X[:6])]
    RecordingTransform.fits.clear()
    monkeypatch.setattr(run_paths, "_build_folds", lambda *_args: folds)
    return data, folds


def _run_preprocessed_matrix(data: FoldData, folds: list[tuple[list[int], list[int]]]):
    return run_paths._run_model_on_precomputed_matrix(
        data.X[:6], data.X[6:], data.targets[:6], data.targets[6:], list(range(6)), [6], folds,
        Ridge(), data, "rmse", "regression", "scope", branch_id=None, branch_name="",
        include_refit=True, preprocessing=[RecordingTransform(), StandardScaler()],
    )


def test_matrix_preprocessing_fits_fold_train_only_and_refit_once(fold_scope: Any) -> None:
    data, folds = fold_scope
    result = _run_preprocessed_matrix(data, folds)
    assert RecordingTransform.fits[:3] == [
        (tuple(data.X[train, 0]), tuple(data.targets[train].ravel())) for train, _ in folds
    ]
    assert RecordingTransform.fits[3:] == [(tuple(data.X[:6, 0]), tuple(data.targets[:6].ravel()))]
    result.close()


def test_validation_changes_do_not_change_first_fold_preprocessing_fit(fold_scope: Any) -> None:
    data, folds = fold_scope
    first = _run_preprocessed_matrix(data, folds)
    initial_fit = RecordingTransform.fits[0]
    first.close()
    data.X[folds[0][1], :] += 1000
    data.targets[folds[0][1]] += 2000
    RecordingTransform.fits.clear()
    second = _run_preprocessed_matrix(data, folds)
    assert RecordingTransform.fits[0] == initial_fit
    second.close()


def test_separation_preprocessing_is_fitted_again_for_each_fold(fold_scope: Any) -> None:
    data, folds = fold_scope
    branch = {"branch": {"by_metadata": "group", "steps": [RecordingTransform()]}}
    pipeline = [KFold(3), branch, {"merge": "concat"}, {"model": Ridge()}]
    result = run_paths._run_separation_preproc_concat(
        pipeline, branch, [RecordingTransform()], [{"model": Ridge()}], data, "rmse", "regression",
    )
    expected = [
        (tuple(data.X[train, 0]), tuple(data.targets[train].ravel()))
        for train, _ in folds for _branch in range(2)
    ]
    assert RecordingTransform.fits[:6] == expected
    assert RecordingTransform.fits[6:] == [(tuple(data.X[:6, 0]), tuple(data.targets[:6].ravel()))] * 2
    result.close()


@pytest.mark.parametrize("with_meta", [False, True])
def test_branch_transform_fits_only_declared_training_populations(monkeypatch, tmp_path, with_meta: bool) -> None:
    """Observe outer, nested and REFIT fits through the actual public controller."""
    X = np.column_stack((np.arange(16.0), np.arange(16.0) ** 2))
    fits: list[frozenset[int]] = []
    fit = StandardScaler.fit

    def record_fit(estimator, X, *args, **kwargs):
        fits.append(frozenset(map(int, X[:, 0])))
        return fit(estimator, X, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", record_fit)
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    branches = {"scaled": [StandardScaler(), {"model": Ridge()}], "raw": [{"model": Ridge()}]}
    merge = [
        {"model": MetaModel(Ridge())},
        {"merge": {"predictions": [{"branch": i, "select": "best", "metric": "rmse"} for i in range(2)], "output_as": "features"}},
    ] if with_meta else [{"merge": "all"}]
    pipeline = [KFold(3), {"branch": branches}, *merge, {"model": Ridge()}]
    result = nirs4all.run(pipeline, (X, X[:, 0] + 10, {"train": 12}), workspace_path=tmp_path, verbose=0)
    assert isinstance(result, nirs4all.RunResult)
    try:
        assert result._dagml_score_set
        train = frozenset(range(12))
        outer = [frozenset(rows) for rows, _ in KFold(3).split(X[:12])]
        assert train in fits
        for scope in outer:
            assert scope in fits
            assert any(fit_ids < scope for fit_ids in fits)
        assert all(ids == train or any(ids <= scope for scope in outer) for ids in fits)
    finally:
        result.close()

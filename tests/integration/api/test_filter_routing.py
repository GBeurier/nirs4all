"""Fold-local filter and tag routing, including target-free archive replay."""

import copy
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dag_ml import DagMlRuntimeError
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all import RunResult
from nirs4all.operators.filters.base import SampleFilter
from tests._core_reads import predict_stored, score_set


class _UsesResponse(SampleFilter):
    def get_mask(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        if y is None:
            raise ValueError("This predicate needs responses")
        return y > 0


def _pipeline(predicate: SampleFilter, by_tag: bool, values: dict[str, bool] | None = None) -> list[Any]:
    # A true tag denotes a rejected row, the inverse of a true keep mask.
    passing = [StandardScaler(), roles.SNV()]
    failing = [MinMaxScaler()]
    if values is not None:
        by_flag = {flag: name for name, flag in values.items()}
        branch = {"by_tag": "flag", "values": values, "steps": {by_flag[False]: passing, by_flag[True]: failing}}
    elif by_tag:
        branch = {"by_tag": "flag", "steps": {False: passing, True: failing}}
    else:
        branch = {"by_filter": predicate, "names": ["high", "low"], "steps": {"high": passing, "low": failing}}
    tags = [{"tag": predicate}] if by_tag else []
    return [*tags, KFold(3), {"branch": branch}, {"merge": "concat"}, {"model": Ridge()}]


@pytest.mark.parametrize("by_tag", [False, True])
def test_distinct_chains_cannot_route_using_held_out_targets(tmp_path: Path, by_tag: bool) -> None:
    X = np.random.default_rng(42).normal(size=(30, 5))
    with pytest.raises(DagMlRuntimeError, match="without targets"):
        nirs4all.run(_pipeline(_UsesResponse(tag_name="flag"), by_tag), (X, X[:, 0], {"train": 24}), workspace_path=tmp_path, verbose=0)


def test_an_x_outlier_filter_excludes_rows_before_an_augmentation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The run fits a copy: a fitted X outlier filter has no stored form, and the recipe of the user must stay storable."""
    X = np.random.default_rng(42).normal(size=(40, 5)).astype("f")
    X[3] += 50
    fit, largest = Ridge.fit, []

    def track(model: Ridge, features: np.ndarray, targets: np.ndarray, **options: Any) -> Ridge:
        largest.append(np.max(features))
        return fit(model, features, targets, **options)

    monkeypatch.setattr(Ridge, "fit", track)
    predicate = roles.XOutlierFilter(method="mahalanobis", threshold=3.0)
    pipeline = [KFold(3), {"exclude": predicate}, {"sample_augmentation": {"transformers": [MinMaxScaler()], "count": 1}}, Ridge()]
    with nirs4all.run(pipeline, (X, X[:, 0], {"train": 30}), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        assert np.isfinite(result.best_score)
    assert len(largest) == 4 and max(largest) < 40
    copy.deepcopy(predicate)


class _Below(SampleFilter):
    def __init__(self, limit: float) -> None:
        super().__init__()
        self.limit = limit

    def get_mask(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return np.asarray(X[:, 0] < self.limit)


def test_a_branch_without_training_rows_learns_from_all_of_them(tmp_path: Path) -> None:
    """The only flagged training row is a validation row of one fold: in that fold, its branch has nothing to learn from."""
    X = np.random.default_rng(42).normal(size=(30, 5))
    X[3, 0] = 50.0
    options: dict[str, Any] = {"workspace_path": tmp_path, "save_charts": False, "verbose": 0}

    def recipe(failing: Any) -> list[Any]:
        steps = {"clean": [StandardScaler()], "outlier": [failing]}
        return [KFold(3), {"branch": {"by_filter": _Below(10.0), "names": ["clean", "outlier"], "steps": steps}}, {"merge": "concat"}, {"model": Ridge()}]

    y = X @ np.arange(1, 6)

    def reference(train: np.ndarray, query: np.ndarray) -> np.ndarray:
        clean = X[train, 0] < 10
        scalers = StandardScaler().fit(X[train][clean]), MinMaxScaler().fit(X[train] if clean.all() else X[train][~clean])

        def features(rows: np.ndarray) -> np.ndarray:
            return np.asarray(np.where(rows[:, :1] < 10, scalers[0].transform(rows), scalers[1].transform(rows)))

        return np.asarray(Ridge().fit(features(X[train]), y[train]).predict(features(X[query])))

    folds = [(train, validation, reference(train, validation)) for train, validation in KFold(3).split(X[:24])]
    assert sum(not (X[train, 0] > 10).any() for train, _, _ in folds) == 1
    expected = np.sqrt(np.mean(np.concatenate([predicted - y[validation] for _, validation, predicted in folds]) ** 2))
    with pytest.warns(UserWarning, match="branch 'outlier' learn from .* all training rows"):
        result = nirs4all.run(recipe(MinMaxScaler()), (X, y, {"train": 24}), **options)
    with result:
        assert result.cv_best_score == pytest.approx(expected, rel=1e-5)
        prediction = nirs4all.predict(result.export(tmp_path / "model.n4a"), X[24:])
        np.testing.assert_allclose(prediction.y_pred.ravel(), reference(np.arange(24), np.arange(24, 30)), rtol=1e-4)
    # A step that learns nothing gives no warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The steps of branch")
        nirs4all.run(recipe(roles.SNV()), (X, y, {"train": 24}), **options).close()

"""Fold-local filter and tag routing, including target-free archive replay."""

import copy
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.operators.filters.base import SampleFilter
from tests._core_reads import lines, predict_stored


class _UsesResponse(SampleFilter):
    def get_mask(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        if y is None:
            raise ValueError("This predicate needs responses")
        return y > 0


class _AboveMean(SampleFilter):
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "_AboveMean":
        self.cutoff_ = X[:, 0].mean()
        return self

    def get_mask(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        assert y is None
        return np.asarray(X[:, 0] > self.cutoff_)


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
    tags = [{"tag": predicate if isinstance(predicate, SampleFilter) else {"flag": predicate}}] if by_tag else []
    return [*tags, KFold(3), {"branch": branch}, {"merge": "concat"}, {"model": Ridge()}]


@pytest.mark.parametrize("by_tag", [False, True])
def test_distinct_chains_cannot_route_using_held_out_targets(tmp_path: Path, by_tag: bool) -> None:
    X = np.random.default_rng(42).normal(size=(30, 5))
    with pytest.raises(ValueError, match="_UsesResponse` failed.*needs responses"):
        nirs4all.run(_pipeline(_UsesResponse(tag_name="flag"), by_tag), (X, X[:, 0], {"train": 24}), workspace_path=tmp_path, verbose=0)


def test_a_filter_that_leaves_no_row_is_named() -> None:
    x = np.random.default_rng(5).normal(size=(30, 4))
    y = np.repeat([0.0, 1.0], 15)  # Every target is one standard deviation from the mean.
    steps = [{"exclude": roles.XOutlierFilter()}, {"exclude": roles.YOutlierFilter(method="zscore", threshold=0.5)}, Ridge()]
    with pytest.raises(ValueError, match="`filters.y_outlier` of `exclude` removed every training row"):
        nirs4all.run(steps, (x, y), save_artifacts=False, save_charts=False, verbose=0)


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
        assert np.isfinite(result.best.score(partition="test"))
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
    with pytest.warns(UserWarning, match="branch `outlier` learn from .* all training rows"):
        result = nirs4all.run(recipe(MinMaxScaler()), (X, y, {"train": 24}), **options)
    with result:
        assert result.best.score() == pytest.approx(expected, rel=1e-5)
        prediction = nirs4all.predict(result.export(tmp_path / "model.n4a"), X[24:])
        np.testing.assert_allclose(prediction.predicted.ravel(), reference(np.arange(24), np.arange(24, 30)), rtol=1e-4)
    # A step that learns nothing gives no warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The steps of branch")
        nirs4all.run(recipe(roles.SNV()), (X, y, {"train": 24}), **options).close()


@pytest.mark.parametrize(("by_tag", "values"), [(False, None), (True, None), (True, {"flagged": True, "ordinary": False})])
@pytest.mark.parametrize("native", [False, True])
def test_target_free_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by_tag: bool, values: dict[str, bool] | None, native: bool) -> None:
    """Each scaler learns from the training rows of its branch, in every fold."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 5)).astype("f")
    y = (X @ np.arange(1, 6) + rng.normal(size=30)).astype("f")
    fresh = rng.normal(size=(11, 5)).astype("f")[::-1].copy()
    predicate = roles.SpectralQualityFilter(max_value=1.5) if native else _AboveMean(tag_name="flag")

    def oracle(train: np.ndarray, query: np.ndarray) -> np.ndarray:
        def passes(rows: np.ndarray) -> np.ndarray:
            return np.asarray(rows.max(axis=1) <= 1.5 if native else rows[:, 0] > X[train, 0].mean())

        first, second = X[train][passes(X[train])], X[train][~passes(X[train])]
        assert len(first) and len(second)
        scaled = StandardScaler().fit(first)
        snv = roles.SNV().fit(scaled.transform(first))
        bounded = MinMaxScaler().fit(second)

        def features(rows: np.ndarray) -> np.ndarray:
            mask = passes(rows)
            return np.asarray(np.where(mask[:, None], snv.transform(scaled.transform(rows)), bounded.transform(rows)))

        return np.asarray(Ridge().fit(features(X[train]), y[train]).predict(features(query)))

    archive = tmp_path / "routed.n4a"
    with nirs4all.run(_pipeline(predicate, by_tag, values), (X, y, {"train": 24}), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = {(row["fold"], row["partition"]): row for row in lines(result)}
        for i, (train, validation) in enumerate(KFold(3).split(X[:24])):
            row = rows[f"fold{i}", "cv"]
            ids = row["positions"]
            assert sorted(ids) == sorted(validation)
            np.testing.assert_allclose(np.ravel(row["predicted"]), oracle(train, X[ids]), rtol=0, atol=1e-5)
        test = rows["refit", "test"]
        ids = test["positions"]
        assert sorted(ids) == list(range(24, 30))
        np.testing.assert_allclose(np.ravel(test["predicted"]), oracle(np.arange(24), X[ids]), rtol=0, atol=1e-5)
        result.export(archive)
        run_id = result.best.run

    expected = oracle(np.arange(24), fresh)

    def forbid_fit(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Archive prediction attempted to fit a predicate, transform or model")

    for operator in (type(predicate), StandardScaler, MinMaxScaler, Ridge):
        monkeypatch.setattr(operator, "fit", forbid_fit)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, fresh).predicted), expected, rtol=0, atol=1e-5)
    ids = [f"routed.{index}" for index in range(len(fresh) - 1, -1, -1)]
    replay = predict_stored(tmp_path, run_id, {"X": fresh, "sample_ids": ids})
    assert list(replay.sample_ids) == ids
    np.testing.assert_allclose(np.ravel(replay.predicted), expected, rtol=0, atol=1e-5)

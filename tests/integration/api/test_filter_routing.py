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
from nirs4all.api.result import RunResult
from nirs4all.operators.filters.base import SampleFilter
from nirs4all.operators.filters.native import NativeRoleFilter
from nirs4all.pipeline.dagml.filter_routing import FilterRouter, make_filter_router
from nirs4all.pipeline.dagml.rt import UnsupportedShapeError


class _AboveMean(SampleFilter):
    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "_AboveMean":
        self.cutoff_ = X[:, 0].mean()
        return self

    def get_mask(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        assert y is None
        return np.asarray(X[:, 0] > self.cutoff_)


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


@pytest.mark.parametrize(("by_tag", "values"), [(False, None), (True, None), (True, {"flagged": True, "ordinary": False})])
@pytest.mark.parametrize("native", [False, True])
def test_target_free_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by_tag: bool, values: dict[str, bool] | None, native: bool) -> None:
    """Each scaler learns from the training rows of its branch, in every fold."""
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 5)).astype("f")
    y = (X @ np.arange(1, 6) + rng.normal(size=30)).astype("f")
    fresh = rng.normal(size=(11, 5)).astype("f")[::-1].copy()
    predicate = NativeRoleFilter(roles.SpectralQualityFilter(max_value=1.5), tag_name="flag") if native else _AboveMean(tag_name="flag")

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
    result = nirs4all.run(_pipeline(predicate, by_tag, values), (X, y, {"train": 24}), workspace_path=tmp_path, save_charts=False, verbose=0)
    assert isinstance(result, RunResult)
    with result:
        assert result._dagml_score_set
        assert len(result._dagml_refit_artifacts) == 1
        rows = {(row["fold_id"], row["partition"]): row for row in result.predictions.to_dicts()}
        for i, (train, validation) in enumerate(KFold(3).split(X[:24])):
            row = rows[str(i), "val"]
            ids = row["sample_indices"]
            assert sorted(ids) == sorted(validation)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), oracle(train, X[ids]), rtol=0, atol=1e-5)
        test = rows["final", "test"]
        ids = test["sample_indices"]
        assert sorted(ids) == list(range(24, 30))
        np.testing.assert_allclose(np.ravel(test["y_pred"]), oracle(np.arange(24), X[ids]), rtol=0, atol=1e-5)
        result.export(archive)
        chain = result.best["chain_id"]

    expected = oracle(np.arange(24), fresh)

    def forbid_fit(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Archive prediction attempted to fit a predicate, transform or model")

    for operator in (type(predicate), StandardScaler, MinMaxScaler, Ridge):
        monkeypatch.setattr(operator, "fit", forbid_fit)
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, fresh).y_pred), expected, rtol=0, atol=1e-5)
    ids = [f"routed.{index}" for index in range(len(fresh) - 1, -1, -1)]
    with pytest.raises(ValueError, match="trust_host_state=True"):
        nirs4all.predict(data=fresh, chain_id=chain, workspace_path=tmp_path)
    replay = nirs4all.predict(
        data=fresh, sample_ids=ids, chain_id=chain, workspace_path=tmp_path, trust_host_state=True,
    )
    assert replay.sample_ids == ids
    np.testing.assert_allclose(np.ravel(replay.y_pred), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("by_tag", [False, True])
def test_distinct_chains_cannot_route_using_held_out_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by_tag: bool) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    X = np.random.default_rng(42).normal(size=(30, 5))
    with pytest.raises(DagMlRuntimeError, match="without targets"):
        nirs4all.run(_pipeline(_UsesResponse(tag_name="flag"), by_tag), (X, X[:, 0], {"train": 24}), workspace_path=tmp_path, verbose=0)


@pytest.mark.parametrize("by_tag", [False, True])
@pytest.mark.parametrize("role", [roles.XOutlierFilter, roles.YOutlierFilter])
def test_a_filter_that_cannot_route_new_rows_is_refused_before_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by_tag: bool, role: Any) -> None:
    monkeypatch.setattr(Ridge, "fit", lambda *_args, **_options: pytest.fail("A model was trained"))
    X = np.random.default_rng(42).normal(size=(30, 5))
    with pytest.raises(UnsupportedShapeError, match=f"{role.__name__} cannot choose the branch of new rows.*Use HighLeverageFilter"):
        nirs4all.run(_pipeline(NativeRoleFilter(role(), tag_name="flag"), by_tag), (X, X[:, 0], {"train": 24}), workspace_path=tmp_path, verbose=0)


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
        prediction = nirs4all.predict(result.export(tmp_path / "model.n4a"), X[24:], verbose=0)
        np.testing.assert_allclose(prediction.y_pred.ravel(), reference(np.arange(24), np.arange(24, 30)), rtol=1e-4)
    # A step that learns nothing gives no warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The steps of branch")
        nirs4all.run(recipe(roles.SNV()), (X, y, {"train": 24}), **options).close()


def test_a_router_of_an_archive_of_sdk_1_10_still_predicts() -> None:
    X = np.random.default_rng(42).normal(size=(12, 3))
    router = make_filter_router(_Below(0.0), [StandardScaler()], [MinMaxScaler()], ("clean", "outlier")).fit(X)
    expected = router.transform(X)
    state = {key: value for key, value in vars(router).items() if key != "names"}
    restored = FilterRouter.__new__(FilterRouter)
    restored.__setstate__(state)
    np.testing.assert_array_equal(restored.transform(X), expected)

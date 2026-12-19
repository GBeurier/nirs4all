"""Operator sweeps must score each fold once and refit only the OOF winner."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.api.result import RunResult
from nirs4all.data.dataset import SpectroDataset


def _repetitions(X: np.ndarray, y: np.ndarray) -> SpectroDataset:
    """Split each measured vector into two ordered observations of the same sample."""
    data = SpectroDataset("repetitions")
    data.add_samples(X.reshape(-1, X.shape[1] // 2), {"partition": "train"})
    data.add_targets(np.repeat(y, 2))
    ids = np.repeat([f"p{i:02d}" for i in range(len(X))], 2)
    data.add_metadata(ids[:, None], headers=["sample_id"])
    data.set_task_type("regression")
    return data


@pytest.mark.parametrize("profile", ["zip", "models", "rep_to_pp", "rep_to_sources"])
@pytest.mark.parametrize("refit", [True, False])
def test_sweep_fit_scopes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, profile: str, refit: bool) -> None:
    """An extra CV of the winner or a hidden full fit of a loser changes the fit multiset."""
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    rng = np.random.default_rng(42)
    X = rng.normal(size=(36, 14)).astype(np.float32)
    y = (X @ np.arange(1, 15) + rng.normal(size=len(X))).astype(np.float32)
    train = np.arange(30)
    folds = list(KFold(3).split(train))
    alphas = [100.0, 0.1, 10.0]
    candidates: list[Any] = [Ridge(alpha) for alpha in alphas]
    generator: dict[str, Any] = {"_zip_": {"alpha": alphas}, "model": Ridge}
    if profile == "models":
        candidates = [PLSRegression(5), Ridge()]
        generator = {"model": {"_or_": candidates}}
    data: Any = (X, y, {"train": len(train)})
    pipeline: list[Any] = [KFold(3), generator]
    if profile.startswith("rep_to_"):
        data = _repetitions(X[train], y[train])
        pipeline.insert(0, {profile: "sample_id"})

    def key(model: Any, targets: np.ndarray) -> tuple[Any, ...]:
        # Every training response is unique, including after collapsing the repetitions.
        return type(model).__name__, getattr(model, "alpha", None), tuple(sorted(np.ravel(targets)))

    assert len(set(y[train])) == len(train)
    expected: Counter[tuple[Any, ...]] = Counter()
    oof = np.empty((len(candidates), len(train)))
    for i, candidate in enumerate(candidates):
        for fit, valid in folds:
            expected[key(candidate, y[fit])] += 1
            oof[i, valid] = clone(candidate).fit(X[fit], y[fit]).predict(X[valid]).ravel()
    rmse = np.sqrt(np.mean((oof - y[train]) ** 2, axis=1))
    winner = int(np.argmin(rmse))
    fitted = clone(candidates[winner]).fit(X[train], y[train])
    if profile == "models":
        # Both resubstitution and the external holdout favor PLS. Only OOF favors Ridge.
        pls = clone(candidates[0]).fit(X[train], y[train])
        assert winner == 1
        assert np.linalg.norm(pls.predict(X[train]).ravel() - y[train]) < np.linalg.norm(fitted.predict(X[train]) - y[train])
        y[30:] = pls.predict(X[30:]).ravel()
    if refit:
        expected[key(fitted, y[train])] += 1
    observed: Counter[tuple[Any, ...]] = Counter()
    original = {cls: cls.fit for cls in (PLSRegression, Ridge)}

    def count_fit(model: Any, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> Any:
        observed[key(model, y)] += 1
        return original[type(model)](model, X, y, **kwargs)

    for cls in original:
        monkeypatch.setattr(cls, "fit", count_fit)
    result = nirs4all.run(pipeline, data, refit=refit, workspace_path=tmp_path, save_charts=False, verbose=0)
    assert isinstance(result, RunResult)
    with result:
        assert observed == expected
        assert result.cv_best_score == pytest.approx(rmse[winner], abs=1e-5)
        rows = result.predictions.to_dicts()
        scores = [row for row in rows if row["partition"] == "val" and row["fold_id"] == "avg"]
        assert len(scores) == len(candidates)
        for row, i in zip(sorted(scores, key=lambda row: row["val_score"]), np.argsort(rmse), strict=True):
            ids = row["sample_indices"]
            assert sorted(ids) == list(train)
            assert row["val_score"] == pytest.approx(rmse[i], abs=1e-5)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), oof[i, ids], rtol=0, atol=1e-5)
        assert len(result._dagml_refit_artifacts or []) == int(refit)
        assert sum(row["partition"] == "train" and row["fold_id"] == "final" for row in rows) == int(refit)
        if refit:
            archive = result.export(tmp_path / "winner.n4a")
            fresh = X[30:][::-1].copy()
            replay = nirs4all.predict(archive, fresh)
            np.testing.assert_allclose(np.ravel(replay.y_pred), fitted.predict(fresh), rtol=0, atol=1e-5)
            assert observed == expected


def test_selected_refit_respects_partial_split_universe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rows outside the materialized FoldSet cannot reappear in the final training data."""
    from sklearn.model_selection import ShuffleSplit

    X = np.random.default_rng(42).normal(size=(30, 7)).astype(np.float32)
    y = np.arange(len(X), dtype=np.float32)
    splitter = ShuffleSplit(1, train_size=14, test_size=6, random_state=17)
    train, val = next(splitter.split(X))
    universe = np.union1d(train, val)
    pipeline = [splitter, {"model": Ridge, "_zip_": {"alpha": [0.1, 100.0]}}]
    fits = []
    original = Ridge.fit

    def track(model: Ridge, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> Any:
        fits.append(np.ravel(y).copy())
        return original(model, X, y, **kwargs)

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    monkeypatch.setattr(Ridge, "fit", track)
    result = nirs4all.run(pipeline, (X, y), workspace_path=tmp_path, save_charts=False, verbose=0)
    assert isinstance(result, RunResult)
    with result:
        assert len(fits) == 3
        np.testing.assert_array_equal(fits[-1], universe)
        final, = [r for r in result.predictions.to_dicts() if r["partition"] == "train" and r["fold_id"] == "final"]
        assert sorted(final["sample_indices"]) == list(universe)


def test_selected_refit_retains_only_its_own_search_history(tmp_path: Path) -> None:
    """The exported candidate retains the same outer-fold scopes as its fresh final search."""
    from sklearn.model_selection import ShuffleSplit
    from sklearn.preprocessing import StandardScaler

    from nirs4all.pipeline.dagml.general_archive import load_general_archive

    rng = np.random.default_rng(234)
    X = rng.normal(size=(40, 6)).astype(np.float32)
    y = (X @ np.arange(1.0, 7.0) + rng.normal(scale=0.25, size=40)).astype(np.float32)
    controls = {"approach": "single", "eval_mode": "best", "sampler": "grid", "verbose": 0,
                "seed": 42, "n_trials": 2, "model_params": {"n_components": [1, 2]}}
    pipeline = [StandardScaler(), ShuffleSplit(2, test_size=0.25, random_state=42),
                {"model": PLSRegression, "_zip_": {"scale": [True, False]}, "finetune_params": controls}]
    result = nirs4all.run(pipeline, (X, y), workspace_path=tmp_path, save_charts=False, verbose=0)
    assert isinstance(result, RunResult)
    with result:
        assert result._dagml_refit_artifacts
        history = result._dagml_refit_artifacts[0]["estimator"]._nirs4all_host_hpo_history
        archive = result.export(tmp_path / "winner.n4a")
        saved = load_general_archive(archive)["manifest"]["host_hpo"]["searches"]
        for searches in (history, saved):
            scopes = [search["scope"] for search in searches]
            assert [(s["phase"], s["fold_id"]) for s in scopes] == [("FIT_CV", "fold0"), ("FIT_CV", "fold1"), ("REFIT", None)]
            assert [len(s["training_sample_ids"]) for s in scopes] == [30, 30, 40]
            assert len({s["recipe_fingerprint"] for s in scopes}) == 1

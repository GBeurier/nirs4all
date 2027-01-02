"""Repeated observations stay grouped through candidate selection and the optional refit."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import nirs4all
from nirs4all import Results
from nirs4all.data import SpectroDataset
from tests._core_reads import lines


@pytest.mark.parametrize("refit", [True, False])
def test_grouped_selection_uses_oof_and_refits_only_the_winner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refit: bool) -> None:
    """Track actual fit populations by observation, including both visits of each specimen."""
    rng = np.random.default_rng(2)
    specimens = np.r_[np.tile(np.arange(12), 2), np.tile(np.arange(12, 15), 2)]
    groups = np.array([f"p{i:02}" for i in specimens])
    train, test = np.arange(24), np.arange(24, 30)
    X = rng.normal(size=(30, 7)).astype(np.float32)
    y = rng.normal(size=15).astype(np.float32)[specimens]
    data = SpectroDataset("repetition-selection")
    data.add_samples(X, {"partition": ["train"] * len(train) + ["test"] * len(test)})
    data.add_targets(y)
    data.add_metadata(groups[:, None], headers=["specimen"])
    data.set_repetition("specimen")
    data.set_task_type("regression")

    alphas = {"light": 0.1, "strong": 100.0}
    pipeline = [GroupKFold(3), {"_or_": [{"name": name, "model": Ridge(alpha)} for name, alpha in alphas.items()]}]
    folds = list(GroupKFold(3).split(X[train], y[train], groups[train]))
    expected = []
    oof = {}
    full = {}
    for name, alpha in alphas.items():
        oof[name] = np.empty(len(train))
        for fit, valid in folds:
            expected.append((alpha, tuple(fit)))
            oof[name][valid] = Ridge(alpha).fit(X[fit], y[fit]).predict(X[valid])
        full[name] = Ridge(alpha).fit(X[train], y[train]).predict(X)
    # Calibration and external test both prefer the first candidate. Only OOF prefers the second.
    rmse = {name: np.sqrt(np.mean((pred - y[train]) ** 2)) for name, pred in oof.items()}
    assert rmse["strong"] < rmse["light"]
    for ids in (train, test):
        assert np.linalg.norm(full["light"][ids] - y[ids]) < np.linalg.norm(full["strong"][ids] - y[ids])

    row_id = {value: i for i, value in enumerate(X[:, 0])}
    assert len(row_id) == len(X)
    observed = []
    original = Ridge.fit

    def track(model: Ridge, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> Any:
        observed.append((model.alpha, tuple(sorted(row_id[value] for value in X[:, 0]))))
        return original(model, X, y, **kwargs)

    monkeypatch.setattr(Ridge, "fit", track)
    result = nirs4all.run(pipeline, data, refit=refit, workspace_path=tmp_path, save_charts=False, verbose=0, keep_predictions="all")
    assert isinstance(result, Results)
    with result:
        assert Counter(observed[:len(expected)]) == Counter(expected)
        assert observed[len(expected):] == ([(alphas["strong"], tuple(train))] if refit else [])
        assert result.best.score_on("scan").score() == pytest.approx(rmse["strong"], abs=1e-6)
        rows = lines(result.models.score_on("scan"))
        variants = {}
        for name in alphas:
            cv = [row for row in rows if row["name"] == name and row["fold"] != "refit"]
            variants[name], = {row["variant"] for row in cv}
            for fold, (fit, valid) in enumerate(folds):
                for part, indices in (("train", fit), ("cv", valid)):
                    row, = [r for r in cv if r["fold"] == f"fold{fold}" and r["partition"] == part]
                    assert sorted(row["positions"]) == list(indices)
            avg, = [row for row in cv if row["fold"] == "folds" and row["partition"] == "cv"]
            ids = avg["positions"]
            assert sorted(ids) == list(train)
            np.testing.assert_allclose(np.ravel(avg["predicted"]), oof[name][ids], rtol=0, atol=1e-6)
            assert avg["score"] == pytest.approx(rmse[name], abs=1e-6)
        assert variants["light"] != variants["strong"]
        final = [row for row in rows if row["fold"] == "refit"]
        assert sorted(row["partition"] for row in final) == (["test", "train"] if refit else [])
        for row in final:
            assert row["name"] == "strong"
            assert row["variant"] == variants["strong"]
            ids = row["positions"]
            assert sorted(ids) == list(train if row["partition"] == "train" else test)
            np.testing.assert_allclose(np.ravel(row["predicted"]), full["strong"][ids], rtol=0, atol=1e-6)

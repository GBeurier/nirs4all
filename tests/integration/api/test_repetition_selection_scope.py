"""Repeated observations stay grouped through candidate selection and the optional refit."""

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import Normalizer, StandardScaler

import nirs4all
from nirs4all.api.result import RunResult
from nirs4all.data import SpectroDataset
from nirs4all.pipeline.config.pipeline_config import PipelineConfigs


@pytest.mark.parametrize("refit", [True, False])
def test_grouped_selection_uses_oof_and_refits_only_the_winner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refit: bool) -> None:
    """Track actual fit populations by observation, including both visits of each specimen."""
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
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
    configs = dict(zip(alphas, PipelineConfigs(pipeline).names, strict=True))
    assert len(set(configs.values())) == 2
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
    result = nirs4all.run(pipeline, data, refit=refit, workspace_path=tmp_path, save_charts=False, verbose=0)
    assert isinstance(result, RunResult)
    with result:
        assert Counter(observed[:len(expected)]) == Counter(expected)
        assert observed[len(expected):] == ([(alphas["strong"], tuple(train))] if refit else [])
        decision = result._dagml_selection_decision
        assert decision is not None and decision["evaluation_scope"] == "oof"
        assert decision["selected_candidate_id"] == "1"
        assert [item["candidate_id"] for item in decision["ranked_candidates"]] == ["1", "0"]
        assert result.cv_best_score == pytest.approx(rmse["strong"], abs=1e-6)
        rows = result.predictions.to_dicts()
        variants = {}
        for name in alphas:
            cv = [row for row in rows if row["model_name"] == name and row["fold_id"] != "final"]
            assert {row["config_name"] for row in cv} == {configs[name]}
            variants[name], = {row["result_metadata"]["dagml_projection"]["variant_id"] for row in cv}
            for fold, (fit, valid) in enumerate(folds):
                for part, indices in (("train", fit), ("val", valid)):
                    row, = [r for r in cv if r["fold_id"] == str(fold) and r["partition"] == part]
                    assert sorted(row["sample_indices"]) == list(indices)
            avg, = [row for row in cv if row["fold_id"] == "avg" and row["partition"] == "val"]
            ids = avg["sample_indices"]
            assert sorted(ids) == list(train)
            np.testing.assert_array_equal(avg["metadata"]["specimen"], groups[ids])
            np.testing.assert_allclose(np.ravel(avg["y_pred"]), oof[name][ids], rtol=0, atol=1e-6)
            assert avg["val_score"] == pytest.approx(rmse[name], abs=1e-6)
        assert variants["light"] != variants["strong"]
        final = [row for row in rows if row["fold_id"] == "final"]
        assert sorted(row["partition"] for row in final) == (["test", "train"] if refit else [])
        for row in final:
            assert row["model_name"] == "strong"
            assert row["config_name"] == configs["strong"] + "_refit"
            assert row["result_metadata"]["dagml_projection"]["variant_id"] == variants["strong"]
            ids = row["sample_indices"]
            assert sorted(ids) == list(train if row["partition"] == "train" else test)
            np.testing.assert_allclose(np.ravel(row["y_pred"]), full["strong"][ids], rtol=0, atol=1e-6)


def test_several_final_models_of_a_choice_of_views_keep_the_best_one_with_a_warning() -> None:
    rng = np.random.default_rng(0)
    data = SpectroDataset("scans")
    data.add_samples(rng.normal(size=(24, 6)) + 3, {"partition": "train"})
    data.add_targets(np.repeat(rng.normal(size=12), 2))
    data.add_metadata(np.array([[f"s{i // 2}"] for i in range(24)]), headers=["specimen"])
    data.set_repetition("specimen")
    views = {"feature_augmentation": {"_or_": [StandardScaler(), Normalizer()]}, "action": "add"}
    with pytest.warns(UserWarning, match="refit top_k=2: with repetitions, this recipe keeps the best final model only"):
        result = nirs4all.run([GroupKFold(3), views, Ridge()], data, refit={"top_k": 2, "ranking": "rmsecv"}, save_artifacts=False, save_charts=False, verbose=0)
    assert len(result.models) == 1

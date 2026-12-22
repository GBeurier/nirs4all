"""Learned preprocessing must never observe its model fold's validation data."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.models import MetaModel


@pytest.mark.parametrize("separate", [False, True], ids=["linear", "metadata"])
def test_fold_and_refit_populations_survive_validation_perturbation(monkeypatch, tmp_path, separate: bool) -> None:
    """Observe the actual controller fits, including both branches and the full-train refit."""
    X = np.column_stack((np.arange(8.0), np.arange(8.0) ** 2))
    y = X[:, 0].copy() + 10
    train = np.arange(6)
    folds = list(KFold(3).split(X[train]))
    fits: list[tuple[tuple[float, float], ...]] = []
    fit = StandardScaler.fit

    def observe(scaler, X, y, **kwargs):
        fits.append(tuple(sorted(zip(X[:, 0], np.ravel(y), strict=True))))
        return fit(scaler, X, y, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", observe)
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    for run in ("original", "perturbed"):
        if run == "perturbed":
            validation = folds[0][1]
            X[validation] += 1000
            y[validation] += 2000
        data = SpectroDataset("fold-scope")
        data.add_samples(X, {"partition": ["train"] * 6 + ["test"] * 2})
        data.add_targets(y)
        data.add_metadata(np.asarray([["a"], ["b"]] * 4), headers=["group"])
        data.set_task_type("regression")
        body = [StandardScaler(), StandardScaler(with_mean=False)]
        steps = [{"branch": {"by_metadata": "group", "steps": body}}, {"merge": "concat"}] if separate else body
        fits.clear()
        result = nirs4all.run([KFold(3), *steps, {"model": Ridge()}], data, workspace_path=tmp_path / run, verbose=0)
        assert isinstance(result, nirs4all.RunResult)
        with result:
            assert result._dagml_score_set
        expected = []
        scopes = [*(a for a, _ in folds), train]
        if separate:  # each group learns its own rows: a, b, a, b...
            scopes = [ids[ids % 2 == group] for ids in scopes for group in (0, 1)]
        for ids in scopes:
            raw = X[ids, 0].astype(np.float32)
            expected.append(tuple(sorted(zip(raw, y[ids], strict=True))))
            scaled = ((raw - raw.mean(dtype=float)) / raw.std(dtype=float)).astype(np.float32)
            expected.append(tuple(sorted(zip(scaled, y[ids], strict=True))))
        # Ignore execution order. Compare target-feature pairs within each fit population.
        assert len(fits) == len(expected)
        assert Counter(tuple(target for _, target in rows) for rows in fits) == Counter(
            tuple(target for _, target in rows) for rows in expected
        )
        for observed, reference in zip(sorted(fits), sorted(expected), strict=True):
            np.testing.assert_allclose(observed, reference, rtol=2e-6, atol=2e-6)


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
        if not with_meta:
            from nirs4all_core import open_workspace

            held, = result.runs[-1].predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
            np.testing.assert_array_equal(held["sample_indices"], [12, 13, 14, 15])
            with open_workspace(tmp_path) as workspace:
                run, = workspace.runs()
                assert run["model_retained"] is True
                assert workspace.experiment(run["run_id"]).view["score_set"] == result._dagml_score_set
                rows = workspace.query_predictions(run["run_id"])
                for index, (_, validation) in enumerate(KFold(3).split(X[:12])):
                    matching = [r for r in rows if r["partition"] == "val" and r["fold_id"] == str(index)]
                    assert len(matching) == 3
                    for row in matching:
                        np.testing.assert_array_equal(row["sample_indices"], validation)
    finally:
        result.close()
    if not with_meta:
        def unexpected_fit(*args, **kwargs):
            pytest.fail("A retained mixed join must not refit on replay")

        monkeypatch.setattr(Ridge, "fit", unexpected_fit)
        monkeypatch.setattr(StandardScaler, "fit", unexpected_fit)
        replay = nirs4all.predict(chain_id=run["run_id"], workspace_path=tmp_path, data=X[12:][::-1], trust_host_state=True)
        np.testing.assert_allclose(np.ravel(replay.y_pred), np.ravel(held["y_pred"])[::-1], atol=1e-5, rtol=1e-6)

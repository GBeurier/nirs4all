"""Public archive replay of a weighted stacking reduction fitted by DAG-ML."""

import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

import nirs4all
from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.meta import StackingConfig
from nirs4all.operators.models.selection import TopKByMetricSelector
from tests._core_reads import score_set

from ..pipeline._cold_replay import run_cold_replay


def test_cold_weighted_stacking_uses_refit_members_and_weights(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("N4A_NATIVE_RESULTS", raising=False)
    x, y = make_regression(n_samples=48, n_features=6, noise=0.1, random_state=42)
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    splits = KFold(3, shuffle=True, random_state=42)
    alphas = (1, 100, 10000, 10)
    pipeline = [
        splits,
        {"branch": [[{"model": Ridge(alpha=alpha)} for alpha in alphas[:3]], [{"model": Ridge(alpha=alphas[3])}]]},
        {"merge": {"predictions": [
            {"branch": 0, "select": {"top_k": 2}, "aggregate": "weighted_mean", "metric": "rmse"},
            {"branch": 1},
        ]}},
        {"model": Ridge(alpha=0.1)},
    ]

    # Calculate outer OOFs, candidate ranking, inverse-error weights and full
    # refits independently. No SDK reports or fitted objects enter this oracle.
    train_x, train_y = x.astype(float), y.astype(float)
    oof = np.empty((len(x), len(alphas)))
    fold_rmse = np.empty((splits.n_splits, len(alphas)))
    for fold, (train, validation) in enumerate(splits.split(x)):
        for column, alpha in enumerate(alphas):
            oof[validation, column] = Ridge(alpha=alpha).fit(train_x[train], train_y[train]).predict(train_x[validation])
        fold_rmse[fold] = np.sqrt(np.mean((oof[validation] - train_y[validation, None]) ** 2, axis=0))
    rmse = fold_rmse.mean(axis=0)
    members = np.argsort(rmse[:3])[:2]
    assert members.tolist() == [0, 1]
    weights = 1 / (rmse[members] + 1e-10)
    assert weights[0] > 4 * weights[1]
    meta = Ridge(alpha=0.1).fit(np.column_stack([oof[:, 3], np.average(oof[:, members], axis=1, weights=weights)]), train_y)

    rng = np.random.default_rng(2026)
    replay_x = rng.normal(size=(16, x.shape[1])).astype(np.float32)[rng.permutation(16)]
    base = np.column_stack([Ridge(alpha=alpha).fit(train_x, train_y).predict(replay_x.astype(float)) for alpha in alphas])
    expected = meta.predict(np.column_stack([base[:, 3], np.average(base[:, members], axis=1, weights=weights)]))

    with nirs4all.run(
        pipeline, (x, y), refit=True,
        save_artifacts=False, save_charts=False, workspace_path=tmp_path / "training", verbose=0,
    ) as result:
        archive = result.export(tmp_path / "stacking.n4a")

    np.savez(tmp_path / "replay.npz", features=replay_x, expected=expected)
    completed = run_cold_replay(
        """
import sys
import numpy as np
from sklearn.linear_model import Ridge

def no_fit(*args, **kwargs):
    raise AssertionError("Cold stacking replay tried to fit")

Ridge.fit = no_fit
with np.load(sys.argv[2]) as data:
    replay = nirs4all.predict(sys.argv[1], data["features"])
    np.testing.assert_allclose(np.ravel(replay.y_pred), data["expected"], rtol=2e-6, atol=1e-4)
""",
        [str(archive), str(tmp_path / "replay.npz")],
        tmp_path,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

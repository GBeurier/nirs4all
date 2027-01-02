"""A scaled target and a stack: the stored model predicts the same values after the workspace moved."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all import open_workspace

SPLIT = KFold(3, shuffle=True, random_state=42)
SCALED = [SPLIT, StandardScaler(), {"y_processing": StandardScaler()}, Ridge(alpha=1.0)]
STACK = [
    SPLIT,
    {"branch": [[{"model": Ridge(alpha=a)} for a in (0.01, 4.0, 50.0)], [{"model": Ridge(alpha=1.0)}]]},
    {"merge": {"predictions": [
        {"branch": 0, "select": {"top_k": 2}, "aggregate": "weighted_mean", "metric": "rmse"},
        {"branch": 1},
    ]}},
    {"model": Ridge(alpha=0.1)},
]


@pytest.mark.parametrize("pipeline", [SCALED, STACK], ids=["scaled-target", "weighted-branch-merge"])
def test_the_model_of_a_moved_workspace_predicts_as_the_run(tmp_path: Path, pipeline: list) -> None:
    rng = np.random.default_rng(16)
    x = rng.normal(size=(64, 5))
    y = 10 + 1.2 * x[:, 0] + 1.5 * np.sin(2 * x[:, 1]) + rng.normal(0, 0.6, size=len(x))
    # Other test targets change the test score only.
    shifted = np.concatenate([y[:48], y[48:] + np.linspace(20, 200, 16)])
    finals = []
    for name, targets in (("measured", y), ("shifted", shifted)):
        with nirs4all.run(pipeline, (x, targets, {"train": 48}), workspace_path=tmp_path / name, save_charts=False, verbose=0) as result:
            final = result.best
            np.testing.assert_array_equal(np.sort(final.predictions("test").positions), np.arange(48, 64))
            np.testing.assert_allclose(np.ravel(final.predictions("test").measured), targets[final.predictions("test").positions])
            error = np.ravel(final.predictions("test").measured) - np.ravel(final.predictions("test").predicted)
            assert result.best.score(partition="test") == pytest.approx(np.sqrt(np.mean(error ** 2)))
            finals.append((final.predictions("test").predicted, result.best.score()))
    np.testing.assert_array_equal(finals[0][0], finals[1][0])
    assert finals[0][1] == finals[1][1]

    (tmp_path / "shifted").rename(tmp_path / "moved")
    with open_workspace(tmp_path / "moved") as workspace:
        workspace.results().export(tmp_path / "stored.n4a")
    order = final.predictions("test").positions[::-1]
    replay = nirs4all.predict(tmp_path / "stored.n4a", x[order])
    np.testing.assert_allclose(np.ravel(replay.predicted), np.ravel(final.predictions("test").predicted)[::-1], rtol=1e-9)
    if pipeline is SCALED:
        model = TransformedTargetRegressor(make_pipeline(StandardScaler(), Ridge(alpha=1.0)), transformer=StandardScaler())
        np.testing.assert_allclose(np.ravel(replay.predicted), model.fit(x[:48], y[:48]).predict(x[order]), rtol=1e-6)

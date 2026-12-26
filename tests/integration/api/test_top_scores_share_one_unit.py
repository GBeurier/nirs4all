"""``top(by_repetition=...)`` gives every score of a row per sample. The expected values are computed with NumPy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict

import nirs4all
from nirs4all.data import DatasetConfigs

pytestmark = pytest.mark.sklearn

SAMPLES = np.repeat([f"s{index:02d}" for index in range(40)], 3)
TRAIN = 90


def _values() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    latent = np.repeat(rng.normal(size=(40, 6)), 3, axis=0)
    return latent + 0.6 * rng.normal(size=latent.shape), latent @ rng.normal(size=6)


def _scores_per_sample(truth: np.ndarray, predicted: np.ndarray, samples: np.ndarray) -> dict[str, float]:
    means = np.array([(truth[samples == name].mean(), predicted[samples == name].mean()) for name in np.unique(samples)])
    mse = float(np.mean((means[:, 0] - means[:, 1]) ** 2))
    return {"rmse": mse**0.5, "mse": mse, "mae": float(np.mean(abs(means[:, 0] - means[:, 1]))), "r2": 1 - mse / float(means[:, 0].var())}


def _error_per_sample(truth: np.ndarray, predicted: np.ndarray, samples: np.ndarray) -> float:
    return _scores_per_sample(truth, predicted, samples)["rmse"]


@pytest.fixture
def result(tmp_path: Path) -> Any:
    X, y = _values()
    tables = [pd.DataFrame({"sample": part}) for part in (SAMPLES[:TRAIN], SAMPLES[TRAIN:])]
    data = {"train_x": X[:TRAIN], "train_y": y[:TRAIN], "test_x": X[TRAIN:], "test_y": y[TRAIN:], "train_m": tables[0], "test_m": tables[1]}
    with nirs4all.run([GroupKFold(3), Ridge()], DatasetConfigs(data, repetition="sample"), workspace_path=tmp_path, save_charts=False, verbose=0) as run:
        yield run


def test_the_scores_of_a_fold_are_all_per_sample(result: Any) -> None:
    X, y = _values()
    folds = list(GroupKFold(3).split(X[:TRAIN], y[:TRAIN], SAMPLES[:TRAIN]))
    rows = [row for row in result.top(10, by_repetition="sample", score_scope="folds") if row["fold_id"] in ("fold0_agg", "fold1_agg", "fold2_agg")]
    assert sorted(row["fold_id"] for row in rows) == ["fold0_agg", "fold1_agg", "fold2_agg"]
    for row in rows:
        train, validation = folds[int(row["fold_id"][4])]
        model = Ridge().fit(X[train], y[train])
        for partition, read in (("train", train), ("val", validation), ("test", np.arange(TRAIN, len(y)))):
            expected = _scores_per_sample(y[read], model.predict(X[read]), SAMPLES[read])
            assert row[f"{partition}_score"] == pytest.approx(expected["rmse"], rel=1e-4)
            given = {name: value for name, value in row["scores"][partition].items() if name in expected}
            assert {"rmse", "mae", "r2"} <= given.keys()
            assert given == pytest.approx({name: expected[name] for name in given}, rel=1e-3)


def test_the_final_model_shows_the_cross_validation_per_sample(result: Any) -> None:
    """Its validation score is that of the pooled folds, with the unit of its test score."""
    X, y = _values()
    row, = result.top(1, by_repetition="sample", score_scope="refit", rank_partition="test")
    predicted = Ridge().fit(X[:TRAIN], y[:TRAIN]).predict(X[TRAIN:])
    assert row["test_score"] == pytest.approx(_error_per_sample(y[TRAIN:], predicted, SAMPLES[TRAIN:]), rel=1e-4)
    held_out = cross_val_predict(Ridge(), X[:TRAIN], y[:TRAIN], cv=GroupKFold(3), groups=SAMPLES[:TRAIN])
    assert row["val_score"] == pytest.approx(_error_per_sample(y[:TRAIN], held_out, SAMPLES[:TRAIN]), rel=1e-4)
    plain, = result.top(1, score_scope="refit", rank_partition="test")
    assert plain["val_score"] is not None
    assert plain["test_score"] == pytest.approx(float(np.sqrt(np.mean((y[TRAIN:] - predicted) ** 2))), rel=1e-4)


def test_without_repetitions_the_final_model_keeps_its_validation_score(tmp_path: Path) -> None:
    X, y = _values()
    with nirs4all.run([KFold(3), Ridge()], (X, y, {"train": TRAIN}), workspace_path=tmp_path, save_charts=False, verbose=0) as run:
        row, = run.top(1, score_scope="refit", rank_partition="test")
    held_out = cross_val_predict(Ridge(), X[:TRAIN], y[:TRAIN], cv=KFold(3))
    assert row["val_score"] == row["scores"]["val"]["rmse"] == pytest.approx(float(np.sqrt(np.mean((held_out - y[:TRAIN]) ** 2))), rel=1e-4)
    assert row["test_score"] == pytest.approx(float(np.sqrt(np.mean((Ridge().fit(X[:TRAIN], y[:TRAIN]).predict(X[TRAIN:]) - y[TRAIN:]) ** 2))), rel=1e-4)

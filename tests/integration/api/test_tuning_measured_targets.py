"""``run(tuning=...)`` on datasets reads the measured targets, not label numbers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from tests._core_reads import lines, numbers, searches

RNG = np.random.default_rng(3)
X = RNG.normal(size=(60, 6)).astype(np.float32)
PROTEIN = np.round(30 + 5 * X[:, 0] + 2 * X[:, 1] + RNG.normal(0, 0.5, 60), 2)
WHOLE = np.round(PROTEIN).astype(int)
ROWS = {"train": slice(0, 30), "val": slice(30, 45), "test": slice(45, 60)}


def _tune(targets: np.ndarray, model: Any, path: str, grid: list[float], metric: str, direction: str, workspace: Path) -> Any:
    def cohort(*parts: str) -> SpectroDataset:
        dataset = SpectroDataset("cohort")
        for part in parts:
            dataset.add_samples(X[ROWS[part]], {"partition": part})
            dataset.add_targets(targets[ROWS[part]])
        return dataset

    return nirs4all.run(
        [StandardScaler(), {"model": model}], cohort("train", "test"), workspace_path=workspace, verbose=0,
        tuning={"engine": "optuna", "sampler": "grid", "n_trials": len(grid), "space": {path: grid}, "metric": metric, "direction": direction,
                "score_data": {"dataset": cohort(*ROWS), "selector": {"partition": "val"}}},
    )


@pytest.mark.parametrize(("given", "measured"), [(PROTEIN, PROTEIN), (WHOLE, WHOLE), (PROTEIN.astype(str), PROTEIN)],
                         ids=["decimals", "whole numbers", "decimals as text"])
def test_regression_is_tuned_on_the_measured_values(given: np.ndarray, measured: np.ndarray, tmp_path: Path) -> None:
    grid = [0.1, 1.0, 10.0]
    models = {alpha: make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X[ROWS["train"]], measured[ROWS["train"]]) for alpha in grid}

    def rmse(alpha: float, partition: str) -> float:
        rows = ROWS[partition]
        return float(np.sqrt(np.mean((models[alpha].predict(X[rows]) - measured[rows]) ** 2)))

    best = min(grid, key=lambda alpha: rmse(alpha, "val"))
    result = _tune(given, Ridge(), "model.alpha", grid, "rmse", "minimize", tmp_path)

    assert result.best.search["params"] == {"model.alpha": best}
    for trial in searches(result)[0]["trials"]:
        assert trial["score"] == pytest.approx(rmse(trial["params"]["model.alpha"], "val"), rel=1e-5)
    assert result.best.score(partition="test") == pytest.approx(rmse(best, "test"), rel=1e-5)
    np.testing.assert_allclose(np.ravel(lines(result, partition="test", fold="refit")[0]["measured"]), measured[ROWS["test"]], rtol=1e-6)


@pytest.mark.parametrize("mapping", [False, True], ids=["pairs", "mappings"])
@pytest.mark.parametrize("dtype", [str, object])
def test_arrays_with_numbers_as_text_are_tuned_on_the_numbers(mapping: bool, dtype: type, tmp_path: Path) -> None:
    grid = [0.1, 1.0, 10.0]
    text = PROTEIN.astype(str).astype(dtype)
    train, held, test = ROWS.values()
    expected = {}
    for alpha in grid:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X[train], PROTEIN[train])
        expected[alpha] = [float(np.sqrt(np.mean((model.predict(X[rows]) - PROTEIN[rows]) ** 2))) for rows in (held, test)]
    best = min(grid, key=lambda alpha: expected[alpha][0])
    pair = [{"X": X[rows], "y": text[rows]} if mapping else (X[rows], text[rows]) for rows in (train, held)]
    result = nirs4all.run(
        [StandardScaler(), Ridge()], pair[0], workspace_path=tmp_path, verbose=0,
        tuning={"engine": "optuna", "sampler": "grid", "n_trials": 3, "space": {"model.alpha": grid}, "metric": "rmse", "direction": "minimize",
                "score_data": pair[1]},
    )
    assert result.best.search["params"] == {"model.alpha": best}
    assert {trial["params"]["model.alpha"]: trial["score"] for trial in searches(result)[0]["trials"]} == pytest.approx({alpha: scores[0] for alpha, scores in expected.items()}, rel=1e-5)
    predicted = numbers(nirs4all.predict(result, X[test]).predicted)
    assert np.sqrt(np.mean((predicted - PROTEIN[test]) ** 2)) == pytest.approx(expected[best][1], rel=1e-5)


def test_classifier_keeps_its_classes(tmp_path: Path) -> None:
    classes = np.where(PROTEIN > 30, 9, 5)
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[ROWS["train"]], classes[ROWS["train"]])
    accuracy = {part: float(np.mean(model.predict(X[rows]) == classes[rows])) for part, rows in ROWS.items()}
    result = _tune(classes, LogisticRegression(), "model.C", [1.0], "accuracy", "maximize", tmp_path)
    assert result.best.search["score"] == pytest.approx(accuracy["val"])
    assert result.best.score(partition="test") == pytest.approx(accuracy["test"])

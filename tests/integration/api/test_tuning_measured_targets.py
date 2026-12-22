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

RNG = np.random.default_rng(3)
X = RNG.normal(size=(60, 6)).astype(np.float32)
PROTEIN = np.round(30 + 5 * X[:, 0] + 2 * X[:, 1] + RNG.normal(0, 0.5, 60), 2)
WHOLE = np.round(PROTEIN).astype(int)
ROWS = {"train": slice(0, 30), "val": slice(30, 45), "test": slice(45, 60)}


def _tune(targets: np.ndarray, model: Any, path: str, grid: list[float], metric: str, direction: str, score: float, workspace: Path) -> Any:
    def cohort(partition: str) -> dict[str, Any]:
        dataset = SpectroDataset("cohort")
        for part, rows in ROWS.items():
            dataset.add_samples(X[rows], {"partition": part})
            dataset.add_targets(targets[rows])
        return {"dataset": dataset, "selector": {"partition": partition}}

    return nirs4all.run(
        [StandardScaler(), {"model": model}], cohort("train"), engine="dag-ml", workspace_path=workspace, verbose=0,
        tuning={"engine": "optuna", "sampler": "grid", "n_trials": len(grid), "space": {path: grid}, "metric": metric, "direction": direction,
                "score_data": cohort("val"), "winner": {**cohort("test"), "score": score, "metric": metric}},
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
    result = _tune(given, Ridge(), "model.alpha", grid, "rmse", "minimize", rmse(best, "test"), tmp_path)

    assert result.tuning_best_params == {"model.alpha": best}
    for trial in result.tuning_result.trials:
        assert trial.value == pytest.approx(rmse(trial.params["model.alpha"], "val"), rel=1e-5)
    assert result.best_score == pytest.approx(rmse(best, "test"), rel=1e-5)
    np.testing.assert_allclose(np.ravel(result.filter(fold_id="final")[0]["y_true"]), measured[ROWS["test"]], rtol=1e-6)


def test_classifier_keeps_its_classes(tmp_path: Path) -> None:
    classes = np.where(PROTEIN > 30, 9, 5)
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[ROWS["train"]], classes[ROWS["train"]])
    accuracy = {part: float(np.mean(model.predict(X[rows]) == classes[rows])) for part, rows in ROWS.items()}
    result = _tune(classes, LogisticRegression(), "model.C", [1.0], "accuracy", "maximize", accuracy["test"], tmp_path)
    assert result.tuning_best_value == pytest.approx(accuracy["val"])
    assert result.best_score == pytest.approx(accuracy["test"])

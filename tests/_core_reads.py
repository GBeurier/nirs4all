"""What the tests read of Core next to the public functions."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from nirs4all import RunResult

import nirs4all
from nirs4all import open_workspace


def predict_stored(workspace: str | Path, run_id: str, data: Any) -> nirs4all.PredictResult:
    """Predict with the model that a workspace keeps of a run."""
    with TemporaryDirectory() as folder, open_workspace(workspace) as opened:
        return nirs4all.predict(opened.export_model(run_id, Path(folder) / "model.n4a"), data)


def score_set(result: RunResult) -> dict[str, Any]:
    """The score reports of DAG-ML for a run."""
    scores: dict[str, Any] = result.pipeline._record["results"]["score_set"]
    return scores


def assert_validation_rows(result: RunResult) -> None:
    """The cross-validation gave a score, and each of its rows a finite prediction."""
    assert np.isfinite(result.cv_best_score)
    rows = result.filter(partition="val")
    assert rows
    for row in rows:
        predicted, measured = np.asarray(row["y_pred"], float), np.asarray(row["y_true"], float)
        assert len(row["sample_indices"]) == len(predicted) == len(measured) > 0
        assert np.isfinite(predicted).all() and np.isfinite(measured).all()

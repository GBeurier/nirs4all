"""Model selection uses DAG-ML scopes, even when called from a Python host."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from tests._core_reads import lines

pytestmark = pytest.mark.sklearn


def _dataset(shift: float) -> SpectroDataset:
    dataset = SpectroDataset("steps")
    dataset.add_samples(np.arange(36, dtype=np.float32).reshape(18, 2), {"partition": ["train"] * 15 + ["test"] * 3})
    y = np.arange(18, dtype=np.float32)
    y[:5] += shift
    dataset.add_targets(y)
    dataset.set_task_type("regression")
    return dataset


def _tuned_model() -> dict[str, Any]:
    tuning = {"sampler": "grid", "approach": "grouped", "n_trials": 2, "seed": 42, "verbose": 0, "model_params": {"alpha": [0.1, 100.0]}}
    return {"model": Ridge(), "finetune_params": tuning}


def test_tuning_never_selects_on_the_predicted_outer_fold(tmp_path: Path) -> None:
    def predictions(shift: int) -> np.ndarray:
        result = nirs4all.run(
            [KFold(3), _tuned_model()], _dataset(shift), workspace_path=tmp_path / str(shift), save_artifacts=False, save_charts=False, verbose=0
        )
        assert isinstance(result, nirs4all.Results)
        with result:
            row, = [r for r in lines(result) if r["partition"] == "cv" and r["fold"] == "fold0"]
            np.testing.assert_array_equal(row["positions"], np.arange(5))
            return np.ravel(row["predicted"])

    np.testing.assert_array_equal(predictions(0), predictions(1000))

"""Model selection uses DAG-ML scopes, even when called from a Python host."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.controllers.models.base_model import BaseModelController
from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
from nirs4all.pipeline.steps import StepRunner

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


@pytest.mark.parametrize("step", [KFold(3), {"model": Ridge()}, _tuned_model()])
def test_standalone_runner_refuses_local_training(step: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("Unexpected local model fit"))
    runner = StepRunner(mode="train", show_spinner=False)
    runtime = RuntimeContext(step_runner=runner, save_artifacts=False, save_charts=False)
    runtime.step_number = 1
    with pytest.raises(RuntimeError, match="nirs4all.run") as exc:
        runner.execute(step, _dataset(0), ExecutionContext().with_step_number(1), runtime)
    assert isinstance(exc.value.__cause__, NotImplementedError)
    assert not hasattr(BaseModelController, "_train_with_folds")


def test_tuning_never_selects_on_the_predicted_outer_fold(tmp_path: Path) -> None:
    def predictions(shift: int) -> np.ndarray:
        result = nirs4all.run(
            [KFold(3), _tuned_model()], _dataset(shift), workspace_path=tmp_path / str(shift), save_artifacts=False, save_charts=False, verbose=0
        )
        assert isinstance(result, nirs4all.RunResult)
        with result:
            row, = [r for r in result.predictions.to_dicts() if r["partition"] == "val" and r["fold_id"] == "0"]
            np.testing.assert_array_equal(row["sample_indices"], np.arange(5))
            return np.ravel(row["y_pred"])

    np.testing.assert_array_equal(predictions(0), predictions(1000))

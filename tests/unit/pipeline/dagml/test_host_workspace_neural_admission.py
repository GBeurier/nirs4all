"""Exercise the closed measured TensorFlow and JAX host profiles."""

from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import open_workspace
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.dagml.framework_estimator import DagMLFrameworkEstimator
from nirs4all.pipeline.dagml.host_workspace import check_host_pipeline


@pytest.mark.parametrize("framework", [
    pytest.param("tensorflow", marks=pytest.mark.tensorflow),
    pytest.param("jax", marks=pytest.mark.jax),
])
def test_measured_neural_factory_replays_the_retained_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, framework: str) -> None:
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    pytest.importorskip(framework)
    if framework == "jax":
        pytest.importorskip("flax")
    factory = import_module(f"nirs4all.operators.models.{framework}.nicon").customizable_decon
    step = {"model": factory, "model_params": {"dense_units2": 16}, "train_params": {"epochs": 1, "batch_size": 4}}
    with pytest.raises(ValueError, match="cannot replace the factory"):
        check_host_pipeline([{**step, "refit_params": {"factory_path": "unmeasured.factory"}}])
    with pytest.raises(ValueError, match="built-in training controls"):
        check_host_pipeline([{**step, "refit_params": {"optimizer": {"class_name": "Adam", "config": {}}}}])

    x = np.random.default_rng(42).uniform(0, 1, (12, 128)).astype(np.float32)
    y = (x[:, 0] + x[:, 1]) / 2
    workspace = tmp_path / "workspace"
    with nirs4all.run(
        [KFold(2), step], (x, y), engine="dag-ml", workspace_path=workspace,
        save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        assert np.isfinite(result.cv_best_score)
        fitted = result._dagml_refit_artifacts[0]["estimator"]
        expected = np.asarray(fitted.predict(x[:3])).ravel()
    with open_workspace(workspace) as opened:
        (run,) = opened.runs()
        assert run["model_retained"]
        run_id = run["run_id"]

    request = {"chain_id": run_id, "workspace_path": workspace, "data": x[:3], "verbose": 0}
    with patch.object(DagMLFrameworkEstimator, "fit", side_effect=AssertionError("cold replay attempted training")):
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(**request)
        predictions = nirs4all.predict(**request, trust_host_state=True)
    np.testing.assert_allclose(predictions.y_pred, expected, rtol=1e-6, atol=1e-6)

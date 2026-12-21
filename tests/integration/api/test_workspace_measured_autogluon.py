"""Public CPU AutoGluon fit and verified cold replay from a Core project."""

import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import open_workspace
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.dagml.host_workspace import check_host_pipeline


def test_native_workspace_replays_measured_autogluon_without_its_fit_directory(tmp_path):
    tabular = pytest.importorskip("autogluon.tabular")
    rng = np.random.default_rng(43)
    x = rng.normal(size=(100, 4)).astype(np.float32)
    y = (2 * x[:, 0] - x[:, 1] + 0.1 * rng.normal(size=len(x))).astype(np.float32)
    project = tmp_path / "workspace"
    recipe = [KFold(2, shuffle=True, random_state=4), {
        "framework": "autogluon",
        "train_params": {
            "hyperparameters": {"GBM": {"num_boost_round": 10}},
            "presets": "medium_quality",
            "time_limit": 30,
            "num_cpus": 1,
            "num_gpus": 0,
        },
    }]
    with nirs4all.run(recipe, (x, y), engine="dag-ml", workspace_path=project, save_charts=False, verbose=0) as fit:
        (receipt,) = fit.per_dataset.values()
        run_id = receipt["run_id"]
        fitted = fit._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 -- inspect the fitted provider's source directory
        source = Path(fitted.predictor_.path)
        assert any("LightGBM" in model for model in fitted.predictor_.model_names())
        heldout = rng.normal(size=(5, 4)).astype(np.float32)
        expected = np.asarray(fitted.predict(heldout)).ravel()

    assert source.is_dir()
    shutil.rmtree(source)
    sample_ids = ["hold.10", "hold.Z", "hold.2", "hold.a", "hold.B"]
    request = {"X": heldout, "sample_ids": sample_ids}
    with patch.object(tabular.TabularPredictor, "load", side_effect=AssertionError("inspection or untrusted replay loaded state")):
        with open_workspace(project) as workspace:
            assert workspace.runs()[0]["model_retained"]
            assert workspace.query_predictions(run_id)
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(data=request, chain_id=run_id, workspace_path=project, verbose=0)
    with patch.object(tabular.TabularPredictor, "fit", side_effect=AssertionError("replay refitted the predictor")):
        replay = nirs4all.predict(
            data=request, chain_id=run_id, workspace_path=project, trust_host_state=True, verbose=0,
        )
    assert list(replay.sample_ids) == sample_ids
    np.testing.assert_array_equal(np.asarray(replay.y_pred).ravel(), expected)


@pytest.mark.parametrize("families", [{"RF": {}}, {"GBM": {}, "NN_TORCH": {}}, {"GBM": {"device_type": "gpu"}}])
def test_measured_autogluon_refuses_unmeasured_model_families_and_backends(families):
    recipe = [{"model": {"framework": "autogluon"}, "train_params": {"hyperparameters": families}}]
    with pytest.raises(ValueError, match="fixed CPU GBM controls"):
        check_host_pipeline(recipe)

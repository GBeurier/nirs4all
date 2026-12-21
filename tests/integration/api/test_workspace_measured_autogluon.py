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


@pytest.mark.parametrize("classification", [False, True], ids=["integer-regression", "unicode-classification"])
def test_measured_autogluon_preserves_declared_task_and_training_vocabulary(tmp_path, classification):
    tabular = pytest.importorskip("autogluon.tabular")
    import pandas as pd

    from nirs4all.data.dataset import SpectroDataset

    rng = np.random.default_rng(42)
    codes = np.tile([0, 1, 2], 40)
    rng.shuffle(codes)
    labels = np.array(["nacre", "Ångström", "β"])
    x = rng.normal(scale=0.07, size=(len(codes), 4)).astype(np.float32)
    x[:, 0] += codes
    y = labels[codes] if classification else (codes * 10 + 7).astype(np.int64)
    dataset = SpectroDataset("declared-autogluon-task")
    dataset.add_samples(x, {"partition": "train"})
    dataset.set_task_type("multiclass_classification" if classification else "regression")
    dataset.add_targets(y)
    project = tmp_path / "workspace"
    recipe = [KFold(2, shuffle=True, random_state=4), {
        "framework": "autogluon",
        "train_params": {
            "hyperparameters": {"GBM": {"num_boost_round": 10}},
            "time_limit": 30, "num_cpus": 1, "num_gpus": 0,
        },
    }]
    requested = np.flatnonzero(codes == 0)[:5][::-1]
    expected_classes = sorted(labels.tolist())
    with nirs4all.run(recipe, dataset, engine="dag-ml", workspace_path=project, save_charts=False, verbose=0) as fit:
        (receipt,) = fit.per_dataset.values()
        run_id = receipt["run_id"]
        fitted = fit._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 -- verify third-party fit task and class axis
        assert fitted.predictor_.problem_type == ("multiclass" if classification else "regression")
        expected = np.asarray(fitted.predict(x[requested])).ravel()
        assert np.isfinite(expected).all()
        if classification:
            direct = fitted.predictor_.predict_proba(pd.DataFrame(x[requested]))
            np.testing.assert_array_equal(fitted.classes_, direct.columns.to_numpy())
            np.testing.assert_array_equal(fitted.predict_proba(x[requested]), direct.to_numpy())
            assert direct.shape == (len(requested), len(expected_classes))
            np.testing.assert_allclose(direct.sum(axis=1), 1.0, atol=1e-6)
            assert np.any((direct.to_numpy() > 0) & (direct.to_numpy() < 1))
            expected = np.asarray(expected_classes)[expected.astype(int)]
        else:
            assert not hasattr(fitted, "classes_")
            assert np.any(expected != np.rint(expected))

    with open_workspace(project) as workspace:
        (summary,) = workspace.score_summaries(run_id)
        assert summary["task_type"] == ("classification" if classification else "regression")
        assert summary["metric"] == ("balanced_accuracy" if classification else "rmse")

    sample_ids = [f"probe.{index}" for index in requested]
    with patch.object(tabular.TabularPredictor, "fit", side_effect=AssertionError("replay refitted the predictor")):
        replay = nirs4all.predict(
            data={"X": x[requested], "sample_ids": sample_ids}, chain_id=run_id, workspace_path=project,
            trust_host_state=True, save_to_workspace=classification, verbose=0,
        )
    assert list(replay.sample_ids) == sample_ids
    np.testing.assert_array_equal(np.asarray(replay.y_pred).ravel(), expected)
    if classification:
        with open_workspace(project) as workspace:
            stored = workspace.read_prediction(replay.metadata["workspace_prediction_id"])
        assert stored["prediction"]["vocabulary"]["label_names"] == expected_classes

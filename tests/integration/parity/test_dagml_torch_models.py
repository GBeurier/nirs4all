"""Public CPU Torch training, controls and archive replay."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from sklearn.model_selection import KFold

pytest.importorskip("dag_ml")
torch = pytest.importorskip("torch")


@pytest.mark.torch
@pytest.mark.parity
def test_torch_optimizer_mapping_is_stable_across_cv_and_refit(tmp_path, monkeypatch) -> None:
    """The actual SGD optimizer receives stable configuration on CV and REFIT."""
    import nirs4all
    from nirs4all.operators.models.pytorch.nicon import customizable_decon

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    original_sgd = torch.optim.SGD
    optimizer_calls = []

    def tracked_sgd(parameters, **kwargs):
        optimizer_calls.append(kwargs.copy())
        return original_sgd(parameters, **kwargs)

    monkeypatch.setattr(torch.optim, "SGD", tracked_sgd)
    rng = np.random.default_rng(23)
    x = rng.uniform(0, 1, (10, 64)).astype(np.float32)
    y = rng.uniform(0, 1, (10, 1)).astype(np.float32)
    pipeline = [
        KFold(2),
        {"model": customizable_decon, "train_params": {
            "epochs": 1, "batch_size": 5,
            "optimizer": {"type": "SGD", "lr": 0.001, "momentum": 0.2},
        }},
    ]

    result = nirs4all.run(
        pipeline, (x, y), engine="dag-ml", workspace_path=tmp_path / "sgd",
        save_charts=False, save_artifacts=False, verbose=0,
    )
    assert np.isfinite(result.cv_best_score)
    validation_folds = {row["fold_id"] for row in result.predictions.filter_predictions(partition="val")}
    assert {"0", "1"} <= validation_folds
    assert len(optimizer_calls) == 3
    assert all(call == {"lr": 0.001, "momentum": 0.2} for call in optimizer_calls)
    result.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.torch
@pytest.mark.parity
def test_builtin_customizable_decon_run_export_replay(tmp_path, monkeypatch, mechanism: str) -> None:
    """Both DAG runtimes refit and export the built-in PyTorch model."""
    import nirs4all
    from nirs4all.operators.models.pytorch.nicon import customizable_decon

    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")

    rng = np.random.default_rng(4)
    x = rng.uniform(0, 1, (12, 128)).astype(np.float32)
    y = rng.uniform(0.1, 0.9, (12, 2)).astype(np.float32)
    pipeline = [
        KFold(n_splits=2, shuffle=True, random_state=1),
        {"model": customizable_decon, "model_params": {"output_units": 2}, "train_params": {"epochs": 1, "batch_size": 4}},
    ]

    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", save_charts=False)
    assert result.execution_engine == "dag-ml"
    assert np.isfinite(result.cv_best_score)
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 - verify captured refit identity
    assert fitted.model_._nirs4all_input_shape == (1, 128)
    expected = np.asarray(fitted.predict(x[:3]))
    assert expected.shape == (3, 2)

    archive = result.export(tmp_path / "decon.n4a")
    from nirs4all.pipeline.dagml.torch_estimator import DagMLTorchEstimator

    sample_ids = ["scan.Z", "scan-012", "scan.A"]
    with patch.object(DagMLTorchEstimator, "fit", side_effect=AssertionError("archive replay attempted training")):
        prediction = nirs4all.predict(archive, {"X": x[:3], "sample_ids": sample_ids})
    assert list(prediction.sample_ids) == sample_ids
    assert all(parameter.device.type == "cpu" for parameter in fitted.model_.parameters())
    np.testing.assert_allclose(np.asarray(prediction.y_pred), expected, rtol=1e-6, atol=1e-6)
    result.close()


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.torch
@pytest.mark.parity
def test_builtin_customizable_decon_multiclass_logits_replay(tmp_path, monkeypatch, mechanism: str) -> None:
    """Class-index training and archived predictions retain the task contract."""
    import nirs4all
    from nirs4all.operators.models.pytorch.nicon import customizable_decon_classification

    if mechanism == "subprocess":
        from ._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")

    rng = np.random.default_rng(16)
    x = rng.uniform(0, 1, (12, 64)).astype(np.float32)
    y = np.tile(np.arange(3), 4)
    pipeline = [
        KFold(n_splits=2, shuffle=True, random_state=1),
        {
            "model": customizable_decon_classification,
            "model_params": {"dense_units2": 16},
            "train_params": {"epochs": 1, "batch_size": 4, "loss": "CrossEntropyLoss"},
        },
    ]

    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", save_charts=False)
    assert result.execution_engine == "dag-ml"
    assert np.isfinite(result.cv_best_score)
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 - captured refit model
    assert fitted.model_._nirs4all_task_type == "multiclass_classification"
    assert fitted.model_._nirs4all_input_shape == (1, 64)
    expected = np.asarray(fitted.predict(x[:3])).reshape(-1)
    assert set(expected).issubset({0, 1, 2})

    archive = result.export(tmp_path / "torch_multiclass.n4a")
    from nirs4all.pipeline.dagml.torch_estimator import DagMLTorchEstimator

    sample_ids = ["scan.Z", "scan-012", "scan.A"]
    with patch.object(DagMLTorchEstimator, "fit", side_effect=AssertionError("archive replay attempted training")):
        prediction = nirs4all.predict(archive, {"X": x[:3], "sample_ids": sample_ids})
    assert list(prediction.sample_ids) == sample_ids
    assert all(parameter.device.type == "cpu" for parameter in fitted.model_.parameters())
    np.testing.assert_array_equal(np.asarray(prediction.y_pred).reshape(-1), expected)
    result.close()


@pytest.mark.torch
@pytest.mark.parity
def test_raw_torch_module_keeps_flat_input_and_multiple_regression_outputs(tmp_path) -> None:
    """A supplied module keeps its constructor state and regression output width."""
    import nirs4all

    rng = np.random.default_rng(5)
    x = rng.normal(size=(12, 16)).astype(np.float32)
    y = rng.normal(size=(12, 2)).astype(np.float32)
    model = torch.nn.Linear(16, 2)
    pipeline = [KFold(n_splits=2, shuffle=True, random_state=1), {"model": model, "train_params": {"epochs": 1, "batch_size": 4}}]

    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", save_charts=False)
    assert result.execution_engine == "dag-ml"
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 - verify captured refit identity
    assert fitted.input_layout_ == "flat"
    expected = np.asarray(fitted.predict(x[:3]))
    assert expected.shape == (3, 2)

    archive = result.export(tmp_path / "raw_torch.n4a")
    np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x[:3]).y_pred), expected)
    result.close()


@pytest.mark.torch
@pytest.mark.parity
def test_raw_torch_conv_module_receives_channel_axis(tmp_path) -> None:
    """A caller-supplied CNN retains the channel layout it used in legacy."""
    import nirs4all

    rng = np.random.default_rng(6)
    x = rng.normal(size=(12, 24)).astype(np.float32)
    y = rng.normal(size=(12, 1)).astype(np.float32)
    model = torch.nn.Sequential(
        torch.nn.Conv1d(1, 2, kernel_size=3),
        torch.nn.AdaptiveAvgPool1d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(2, 1),
    )
    pipeline = [KFold(n_splits=2, shuffle=True, random_state=1), {"model": model, "train_params": {"epochs": 1, "batch_size": 4}}]

    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", workspace_path=tmp_path / "ws", save_charts=False)
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 - verify captured refit identity
    assert fitted.input_layout_ == "channels_first"
    assert fitted.model_._nirs4all_input_shape == (1, 24)
    expected = np.asarray(fitted.predict(x[:3]))
    assert expected.shape == (3, 1)
    metadata, = result.per_dataset.values()
    result.close()
    replay = nirs4all.predict(data=x[:3], chain_id=metadata["run_id"], workspace_path=tmp_path / "ws", trust_host_state=True)
    np.testing.assert_array_equal(np.ravel(replay.y_pred), np.ravel(expected))


@pytest.mark.torch
@pytest.mark.parity
def test_builtin_factory_deterministic_finetune_replay(tmp_path) -> None:
    """A legacy model-local grid sets factory parameters on each candidate."""
    import nirs4all
    from nirs4all.operators.models.pytorch.nicon import customizable_decon

    rng = np.random.default_rng(9)
    x = rng.uniform(0, 1, (8, 64)).astype(np.float32)
    y = rng.uniform(0, 1, (8, 1)).astype(np.float32)
    pipeline = [
        KFold(n_splits=2),
        {
            "model": customizable_decon,
            "train_params": {"epochs": 1, "batch_size": 4},
            "finetune_params": {
                "engine": "dag-ml",
                "approach": "grouped",
                "eval_mode": "mean",
                "model_params": {"filters1": [4, 8]},
            },
        },
    ]

    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", save_charts=False)
    assert result.execution_engine == "dag-ml"
    assert np.isfinite(result.cv_best_score)
    assert result.num_predictions >= 4  # both candidate architectures emit fold scores
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 - selected refit candidate
    assert fitted.factory_params["filters1"] in {4, 8}
    expected = np.asarray(fitted.predict(x[:2]))

    archive = result.export(tmp_path / "decon_finetuned.n4a")
    np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x[:2]).y_pred).reshape(-1), expected.reshape(-1))
    result.close()


@pytest.mark.torch
@pytest.mark.parity
@pytest.mark.parametrize("approach", ["single", "grouped", "individual"])
def test_builtin_factory_host_optuna_finetune_replay(tmp_path, approach) -> None:
    """The host optimizer selects factory arguments inside DAG training scopes."""
    pytest.importorskip("optuna")
    import nirs4all
    from nirs4all.operators.models.pytorch.nicon import customizable_decon

    rng = np.random.default_rng(10)
    x = rng.uniform(0, 1, (12, 64)).astype(np.float32)
    y = rng.uniform(0, 1, (12, 1)).astype(np.float32)
    pipeline = [
        KFold(n_splits=2),
        {
            "model": customizable_decon,
            "train_params": {"epochs": 1, "batch_size": 4},
            "finetune_params": {
                "engine": "optuna",
                "approach": approach,
                "eval_mode": "best",
                "n_trials": 2,
                "sample": "grid",
                "model_params": {"filters1": [4, 8]},
            },
        },
    ]

    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", save_charts=False)
    assert np.isfinite(result.cv_best_score)
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 - selected refit candidate
    assert fitted.factory_params["filters1"] in {4, 8}
    expected = np.asarray(fitted.predict(x[:2])).reshape(-1)
    archive = result.export(tmp_path / f"decon_optuna_{approach}.n4a")
    np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x[:2]).y_pred).reshape(-1), expected)
    result.close()


@pytest.mark.torch
@pytest.mark.parity
def test_host_optuna_sampled_training_control_is_trial_scoped() -> None:
    """A sampled fit control reaches trials; terminal refit keeps step controls."""
    pytest.importorskip("optuna")
    import nirs4all
    from nirs4all.operators.models.pytorch.nicon import customizable_decon

    rng = np.random.default_rng(15)
    x = rng.uniform(0, 1, (10, 64)).astype(np.float32)
    y = rng.uniform(0, 1, (10, 1)).astype(np.float32)
    pipeline = [
        KFold(2),
        {
            "model": customizable_decon,
            "train_params": {"epochs": 1, "batch_size": 4},
            "finetune_params": {
                "engine": "optuna",
                "approach": "single",
                "sample": "grid",
                "n_trials": 1,
                "model_params": {"filters1": [4]},
                "train_params": {"batch_size": [2]},
            },
        },
    ]

    result = nirs4all.run(pipeline, (x, y), engine="dag-ml", save_charts=False)
    assert np.isfinite(result.cv_best_score)
    fitted = result._dagml_refit_artifacts[0]["estimator"]  # noqa: SLF001 - selected refit candidate
    assert fitted.factory_params["filters1"] == 4
    assert fitted.batch_size == 4
    assert fitted._nirs4all_host_hpo["trials"][0]["effective_model_params"]["batch_size"] == 2  # noqa: SLF001
    assert fitted._nirs4all_host_hpo["effective_selected_model_params"]["batch_size"] == 4  # noqa: SLF001
    result.close()


@pytest.mark.torch
@pytest.mark.parity
def test_measured_torch_factory_preserves_identity_on_trusted_workspace_replay(tmp_path, monkeypatch) -> None:
    from nirs4all_core import native_workspace

    import nirs4all
    from nirs4all.pipeline.dagml.torch_estimator import DagMLTorchEstimator
    from nirs4all.workspace.store import WorkspaceStore

    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    rng = np.random.default_rng(42)
    x = rng.uniform(0, 1, (12, 64)).astype(np.float32)
    y = (x[:, 0] + x[:, 1]) / 2
    project = tmp_path / "workspace"
    fixed = DagMLTorchEstimator(
        factory_path="nirs4all.operators.models.pytorch.nicon.customizable_decon",
        factory_params={"filters1": 4}, epochs=1, batch_size=4, device="cpu",
    )
    order = [11, 0, 6]
    with nirs4all.run(
        [KFold(2), fixed], (x, y), engine="dag-ml", workspace_path=project, save_charts=False, verbose=0,
    ) as trained:
        (run,) = trained.per_dataset.values()
        (artifact,) = trained._dagml_refit_artifacts
        fitted = artifact["estimator"]
        assert fitted.model_._nirs4all_input_shape == (1, 64)
        assert all(parameter.device.type == "cpu" for parameter in fitted.model_.parameters())
        expected = np.asarray(fitted.predict(x[order]))

    catalog = native_workspace(project, "list", read_only=True)
    (entry,) = catalog["result"]["runs"]
    assert entry["model_retained"]
    assert entry["run_id"] == run["run_id"]
    assert catalog["workspace_id"] == run["workspace_id"]
    assert catalog["revision"] == run["workspace_revision"]
    assert not (project / "store.sqlite").exists()

    sample_ids = ["test.Z", "test.01", "test.2"]
    request = {
        "chain_id": run["run_id"], "workspace_path": project, "engine": "dag-ml",
        "data": {"X": x[order], "sample_ids": sample_ids},
    }
    with patch.object(DagMLTorchEstimator, "fit", side_effect=AssertionError("workspace replay attempted training")):
        with patch("joblib.load", side_effect=AssertionError("untrusted replay hydrated the model")):
            with WorkspaceStore.open_readonly(project) as workspace:
                workspace.check_identity(run["workspace_id"], run["workspace_revision"])
                assert workspace.get_chain(run["run_id"]) is not None
            with pytest.raises(ValueError, match="trust_host_state"):
                nirs4all.predict(**request)
        restored = nirs4all.predict(**request, trust_host_state=True)
    assert list(restored.sample_ids) == sample_ids
    np.testing.assert_array_equal(np.asarray(restored.y_pred).reshape(expected.shape), expected)
    assert native_workspace(project, "list", read_only=True) == catalog


@pytest.mark.torch
@pytest.mark.parity
def test_other_torch_build_keeps_its_fitted_model(tmp_path, monkeypatch) -> None:
    """A Torch wheel without a closed CPU profile is measured by its version."""
    import json

    from nirs4all_core import native_workspace

    import nirs4all
    from nirs4all.operators.models.pytorch.nicon import customizable_decon
    from nirs4all.pipeline.dagml import host_dependencies

    def accelerator_build():
        raise ValueError("Measured Torch requires a CPU runtime")

    monkeypatch.setattr(host_dependencies, "_torch_provider_files", accelerator_build)
    rng = np.random.default_rng(3)
    x, y = rng.uniform(0, 1, (12, 64)).astype(np.float32), rng.uniform(0, 1, 12).astype(np.float32)
    project = tmp_path / "project"
    with nirs4all.run(
        [KFold(2), {"model": customizable_decon, "train_params": {"epochs": 1, "batch_size": 4}}], (x, y),
        workspace_path=project, save_charts=False, verbose=0,
    ) as result:
        metadata, = result.per_dataset.values()
        expected = np.asarray(result._dagml_refit_artifacts[0]["estimator"].predict(x[:3]))  # noqa: SLF001 - fitted model of this run
    record = native_workspace(project, "read_record", read_only=True, profile="nirs4all.python.run.v1", record_id=metadata["run_id"])
    providers = json.loads(record["result"]["payload_json"])["provenance"]["python_providers"]
    assert "python-package:torch" in providers
    assert "python-module:nirs4all.operators.models.pytorch.nicon" in providers
    replay = nirs4all.predict(data=x[:3], chain_id=metadata["run_id"], workspace_path=project, trust_host_state=True)
    np.testing.assert_array_equal(np.ravel(replay.y_pred), np.ravel(expected))

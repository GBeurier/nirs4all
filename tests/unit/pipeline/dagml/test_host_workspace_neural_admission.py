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


@pytest.mark.parametrize(("framework", "width"), [
    pytest.param("tensorflow", 19, marks=pytest.mark.tensorflow),
    pytest.param("jax", 23, marks=pytest.mark.jax),
])
def test_measured_neural_template_preserves_its_constructor_and_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, framework: str, width: int,
) -> None:
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    runtime = pytest.importorskip(framework)
    x = np.random.default_rng(98).uniform(0, 1, (12, width)).astype(np.float32)
    y = (x[:, 0] + x[:, -1]) / 2
    observed = []
    if framework == "tensorflow":
        from nirs4all.controllers.models.tensorflow_model import TensorFlowModelController

        keras = runtime.keras

        def sequential():
            return keras.Sequential([keras.layers.Input((width, 1)), keras.layers.Flatten(), keras.layers.Dense(1)])

        donor = sequential()
        donor.compile(optimizer="sgd", loss="mse")
        before = donor.get_weights()
        donor.train_on_batch(x[:, :, None], y)
        fitted_initial = donor.get_weights()
        assert any(not np.array_equal(a, b) for a, b in zip(before, fitted_initial, strict=True))
        template = sequential()
        template.set_weights(fitted_initial)
        controller = TensorFlowModelController

        def check_model(model):
            assert type(model) is keras.Sequential
            assert model.input_shape == (None, width, 1)
            assert [type(layer) for layer in model.layers] == [keras.layers.Flatten, keras.layers.Dense]
            for actual, expected in zip(model.get_weights(), fitted_initial, strict=True):
                assert actual.dtype == expected.dtype == np.dtype("float32")
                np.testing.assert_array_equal(actual, expected)

    else:
        nn = pytest.importorskip("flax.linen")
        from nirs4all.controllers.models.jax_model import JaxModelController
        from nirs4all.operators.models.jax.nicon import DynamicModel, Flatten

        template = DynamicModel(layers=[Flatten(), nn.Dense(features=1, use_bias=False)])
        controller = JaxModelController

        def check_model(model):
            assert type(model) is DynamicModel
            assert [type(layer) for layer in model.layers] == [Flatten, nn.Dense]
            assert model.layers[1].features == 1
            assert model.layers[1].use_bias is False

    train_model = controller._train_model

    def observe(instance, model, features, targets, *args, **kwargs):
        assert model is not template
        assert features.shape[1:] == (width, 1)
        check_model(model)
        observed.append(len(features))
        return train_model(instance, model, features, targets, *args, **kwargs)

    project = tmp_path / "workspace"
    pipeline = [KFold(2), {"model": template, "train_params": {"epochs": 1, "batch_size": 4}}]
    with pytest.raises(ValueError, match=r"(?i)measured|template"):
        check_host_pipeline([{**pipeline[1], "refit_params": {"factory_path": "unmeasured.factory"}}])
    with patch.object(controller, "_train_model", observe), nirs4all.run(
        pipeline, (x, y), engine="dag-ml", workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        assert sorted(observed) == [6, 6, 12]
        assert np.isfinite(result.cv_best_score)
        fitted = result._dagml_refit_artifacts[0]["estimator"]
        rows = [9, 1, 7]
        expected = np.asarray(fitted.predict(x[rows])).reshape(-1)
    check_model(template)

    with open_workspace(project) as workspace:
        (run,) = workspace.runs()
        assert run["model_retained"]
    options = {"chain_id": run["run_id"], "workspace_path": project, "data": x[rows], "verbose": 0}
    with (
        patch.object(DagMLFrameworkEstimator, "fit", side_effect=AssertionError("cold replay attempted training")),
        patch.object(controller, "_train_model", side_effect=AssertionError("cold replay reached the training controller")),
    ):
        with patch("joblib.load", side_effect=AssertionError("untrusted replay hydrated model state")), pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(**options)
        replay = nirs4all.predict(**options, trust_host_state=True)
    np.testing.assert_allclose(np.asarray(replay.y_pred).reshape(-1), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("framework", [
    pytest.param("tensorflow", marks=pytest.mark.tensorflow),
    pytest.param("jax", marks=pytest.mark.jax),
])
def test_a_network_with_own_layers_trains_and_keeps_its_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, framework: str,
) -> None:
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    runtime = pytest.importorskip(framework)
    x = np.random.default_rng(201).normal(size=(8, 17)).astype(np.float32)
    options = {"dataset": (x, x[:, 0]), "engine": "dag-ml", "save_charts": False, "verbose": 0}
    train = {"epochs": 1, "batch_size": 4}

    if framework == "tensorflow":
        keras = runtime.keras

        @keras.saving.register_keras_serializable()
        class RegisteredDense(keras.layers.Dense):
            pass

        class OtherDense(keras.layers.Dense):
            pass

        template = keras.Sequential([keras.layers.Flatten(), RegisteredDense(1)])
        refused, message = keras.Sequential([keras.layers.Flatten(), OtherDense(1)]), "register_keras_serializable"
    else:
        nn = pytest.importorskip("flax.linen")
        from nirs4all.operators.models.jax.nicon import DynamicModel, Flatten

        def start_at_zero(key, shape, dtype=np.float32):
            return runtime.numpy.zeros(shape, dtype)

        template = DynamicModel(layers=[Flatten(), nn.Dense(1, kernel_init=start_at_zero)])
        refused, message = DynamicModel(layers=[Flatten(), nn.Dense(1)]).bind({}), "pickle"

    with pytest.raises(Exception, match=message):
        nirs4all.run([KFold(2), {"model": refused, "train_params": train}], workspace_path=tmp_path / "refused", **options)
    project = tmp_path / "workspace"
    with nirs4all.run([KFold(2), {"model": template, "train_params": train}], workspace_path=project, **options) as result:
        assert np.isfinite(result.cv_best_score)
        expected = np.ravel(result._dagml_refit_artifacts[0]["estimator"].predict(x[:3]))
        archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[:3], verbose=0).y_pred), expected, rtol=1e-6, atol=1e-6)
    with open_workspace(project) as workspace:
        (run,) = workspace.runs()
        assert run["model_retained"]

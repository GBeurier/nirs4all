"""Exercise the closed measured TensorFlow and JAX host profiles."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import KFold

import nirs4all
from nirs4all import open_workspace
from tests._core_reads import lines, predict_stored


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
    options = {"dataset": (x, x[:, 0]), "save_charts": False, "verbose": 0}
    train = {"epochs": 1, "batch_size": 4}

    if framework == "tensorflow":
        keras = runtime.keras

        @keras.utils.register_keras_serializable()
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
        assert np.isfinite(result.best.score())
        archive = result.export(tmp_path / "model.n4a")
        final, = lines(result, partition="train", fold="refit")
        run = result.best.run
    with open_workspace(project) as workspace:
        assert workspace.results().best.refitted
    for replay in (nirs4all.predict(archive, x), predict_stored(project, run, x)):
        np.testing.assert_allclose(np.ravel(replay.predicted)[final["positions"]], np.ravel(final["predicted"]), rtol=1e-6, atol=1e-6)

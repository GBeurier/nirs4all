"""Exercise the closed measured TensorFlow and JAX host profiles."""

from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.workspace import open_workspace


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
        assert np.isfinite(result.cv_best_score)
        archive = result.export(tmp_path / "model.n4a")
    with open_workspace(project) as workspace:
        (run,) = workspace.runs()
        assert run["model_retained"]

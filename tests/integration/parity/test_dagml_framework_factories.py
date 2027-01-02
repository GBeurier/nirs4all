"""Public DAG-ML training and archive replay for built-in neural factories."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.model_selection import KFold

from tests._core_reads import numbers

pytest.importorskip("dag_ml")


@pytest.mark.tensorflow
@pytest.mark.parity
def test_tensorflow_customizable_decon_run_export_replay(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    pytest.importorskip("tensorflow")

    import nirs4all
    from nirs4all.operators.models.tensorflow.nicon import customizable_decon

    rng = np.random.default_rng(7)
    x = rng.uniform(0, 1, (12, 128)).astype(np.float32)
    y = rng.uniform(0.1, 0.9, (12, 1)).astype(np.float32)
    pipeline = [KFold(n_splits=2, shuffle=True, random_state=1), {"model": customizable_decon, "model_params": {"dense_units2": 16}, "train_params": {"epochs": 1, "batch_size": 4}}]

    result = nirs4all.run(pipeline, (x, y), save_charts=False)
    assert np.isfinite(result.best.score())

    archive = result.export(tmp_path / "tensorflow_decon.n4a")
    np.testing.assert_allclose(numbers(nirs4all.predict(archive, x).predicted), numbers(result.best.predictions("test").predicted), rtol=1e-6, atol=1e-6)
    result.close()


@pytest.mark.jax
@pytest.mark.parity
def test_jax_customizable_decon_run_export_replay(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("JAX_PLATFORM_NAME", "cpu")
    pytest.importorskip("jax")
    pytest.importorskip("flax")

    import nirs4all
    from nirs4all.operators.models.jax.nicon import customizable_decon

    rng = np.random.default_rng(8)
    x = rng.uniform(0, 1, (8, 64)).astype(np.float32)
    y = rng.uniform(0.1, 0.9, (8, 1)).astype(np.float32)
    pipeline = [KFold(n_splits=2, shuffle=True, random_state=1), {"model": customizable_decon, "model_params": {"dense_units2": 16}, "train_params": {"epochs": 1, "batch_size": 4}}]

    result = nirs4all.run(pipeline, (x, y), save_charts=False)
    assert np.isfinite(result.best.score())

    archive = result.export(tmp_path / "jax_decon.n4a")
    np.testing.assert_allclose(numbers(nirs4all.predict(archive, x).predicted), numbers(result.best.predictions("test").predicted), rtol=1e-6, atol=1e-6)
    result.close()


@pytest.mark.parity
@pytest.mark.parametrize("library", [pytest.param("tensorflow", marks=pytest.mark.tensorflow), pytest.param("jax", marks=pytest.mark.jax)])
def test_a_ready_classifier_has_an_output_for_each_class(library, tmp_path, monkeypatch) -> None:
    """The recipe does not give the number of classes. Their labels are not the numbers 0, 1 and 2."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("JAX_PLATFORM_NAME", "cpu")
    pytest.importorskip(library)
    import importlib

    import nirs4all

    factory = importlib.import_module(f"nirs4all.operators.models.{library}.nicon").customizable_decon_classification
    rng = np.random.default_rng(11)
    x, y = rng.uniform(0, 1, (18, 64)), np.tile([4, 7, 9], 6)
    x += (y == 7)[:, None] * 2.0 - (y == 9)[:, None] * 2.0
    steps = [KFold(2, shuffle=True, random_state=1), {"model": factory, "model_params": {"dense_units2": 16}, "train_params": {"epochs": 60, "batch_size": 6}}]
    with nirs4all.run(steps, (x, y, {"train": 15}), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        shares = np.asarray(result.best.predictions("test").probabilities)
        assert shares.shape == (3, 3)
        np.testing.assert_allclose(shares.sum(axis=1), 1, atol=1e-6)
        labels = np.array([4, 7, 9])[shares.argmax(axis=1)]
        np.testing.assert_array_equal(numbers(result.best.predictions("test").predicted), labels)
        answer = nirs4all.predict(result.export(tmp_path / "model.n4a"), x)
    np.testing.assert_array_equal(numbers(answer.predicted)[15:], labels)
    assert np.mean(numbers(answer.predicted) == y) > 0.6


@pytest.mark.tensorflow
@pytest.mark.parity
def test_raw_tensorflow_model_retrains_from_its_file(tmp_path, monkeypatch) -> None:
    """The description of a network that is not compiled goes through the reader of a recipe."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    tf = pytest.importorskip("tensorflow")
    import nirs4all

    rng = np.random.default_rng(13)
    x, y = rng.normal(size=(18, 6)).astype(np.float32), rng.normal(size=18).astype(np.float32)
    tf.keras.utils.set_random_seed(1)
    model = tf.keras.Sequential([tf.keras.layers.Input((6,)), tf.keras.layers.Dense(4, activation="tanh"), tf.keras.layers.Dense(1)])
    pipeline = [KFold(3), {"model": model, "train_params": {"epochs": 2, "batch_size": 6, "verbose": 0}}]
    data, options = (x, y, {"train": 12}), {"verbose": 0, "random_state": 0}
    with nirs4all.run(pipeline, data, save_charts=False, **options) as result:
        archive, score = result.export(tmp_path / "network.n4a"), result.best.score(partition="test")
    with nirs4all.retrain(archive, data, mode="full", **options) as again:
        assert again.best.score(partition="test") == pytest.approx(score, rel=1e-5)

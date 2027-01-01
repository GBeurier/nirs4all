"""A fitted torch pipeline must survive prediction through the Core archive."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

import nirs4all


@pytest.mark.torch
@pytest.mark.parametrize("outputs", [1, 2])
def test_export_dense_pipeline(tmp_path, outputs):
    torch = pytest.importorskip("torch", exc_type=ModuleNotFoundError)
    pytest.importorskip("onnx", exc_type=ModuleNotFoundError)
    pytest.importorskip("onnxruntime", exc_type=ModuleNotFoundError)
    from nirs4all_core import inspect_onnx_neural

    nn = torch.nn
    features = ["a", "b", "c"]
    targets = ["protein", "fat"][:outputs]
    axes = {"feature_names": features, "target_names": targets, "input_representation": "raw", "output_representation": "original"}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(173)
        rows = torch.randn(24, 3)
        network = nn.Sequential(nn.Linear(3, 5), nn.ReLU(), nn.Linear(5, outputs))
        optimizer = torch.optim.Adam(network.parameters(), lr=0.02)
        for _ in range(10):
            optimizer.zero_grad()
            loss = (network(rows[:17]) - rows[:17, :outputs].relu()).square().mean()
            loss.backward()
            optimizer.step()
    with pytest.raises(ValueError, match="eval"):
        nirs4all.export_onnx_neural(network, **axes)
    archive = nirs4all.export_onnx_neural(network.eval(), **axes)
    path = tmp_path / "pipeline"
    path.write_bytes(archive)
    info = inspect_onnx_neural(archive)
    assert info["input_dtype"] == "float32"
    assert info["container_sha256"] == hashlib.sha256(archive).hexdigest()
    assert info["profile"] == "onnx-neural-regression@1"
    for count in (1, 7):
        x = rows[17:17+count]
        ids = [f"sample-{i}" for i in reversed(range(count))]
        data = {"profile": info["profile"], "X": x.numpy(), "sample_ids": ids, "feature_names": features, "input_representation": "raw"}
        result = nirs4all.predict(path, data)
        assert result.sample_ids == ids
        assert result.metadata["target_names"] == targets
        assert result.metadata["model_fingerprint"] == info["model_fingerprint"]
        np.testing.assert_allclose(result.y_pred.reshape(count, outputs), network(x).detach().numpy(), atol=2e-6, rtol=0)

    for overrides in ({"feature_names": features[::-1]}, {"sample_ids": ["one"] * 7}, {"input_representation": "scaled"},
                      {"X": np.full((7, 3), np.nan)}, {"X": pd.DataFrame(x.numpy(), columns=features[::-1])}):
        with pytest.raises(ValueError):
            nirs4all.predict(archive, {**data, **overrides})
    with pytest.raises(ValueError):
        nirs4all.predict(archive[:-1], data)
    with pytest.raises(ValueError):
        nirs4all.export_onnx_neural(nn.Sequential(nn.Linear(3, 5), nn.Sigmoid(), nn.Linear(5, outputs)).eval(), **axes)


@pytest.mark.torch
def test_export_run_preserves_the_refitted_transform():
    torch = pytest.importorskip("torch", exc_type=ModuleNotFoundError)
    pytest.importorskip("onnx", exc_type=ModuleNotFoundError)
    pytest.importorskip("onnxruntime", exc_type=ModuleNotFoundError)
    from nirs4all_core import inspect_onnx_neural
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    features = list("abcde")
    x = np.random.default_rng(72).normal(size=(44, 5)) + np.arange(5) * 2
    y = np.column_stack((x[:, 0] ** 2 + x[:, 1], x[:, 3] - x[:, 4]))
    # Every raw row is identical after a premature conversion to float32.
    x = 1.0 + x * 1e-9
    assert np.unique(x.astype(np.float32), axis=0).shape[0] == 1
    axes = {"feature_names": features, "target_names": ["a1", "a2"], "input_representation": "raw", "output_representation": "original"}

    def fit(step):
        nn = torch.nn
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(173)
            model = nn.Sequential(nn.Linear(5, 12), nn.ReLU(), nn.Linear(12, 2))
            recipe = [KFold(2), step, {"model": model, "train_params": {"epochs": 3, "batch_size": 16, "device": "cpu", "verbose": 0}}]
            return nirs4all.run(recipe, (x[:36], y[:36]), verbose=0, random_state=5, save_artifacts=False)

    result = fit(StandardScaler())
    archive = nirs4all.export_onnx_neural(result, **axes)
    info = inspect_onnx_neural(archive)
    assert info["scaled"] and info["input_dtype"] == "float64"
    rows = {"X": x[36:], "profile": "onnx-neural-regression@1", "sample_ids": list("abcdefgh"), "feature_names": features, "input_representation": "raw"}
    expected = nirs4all.predict(result, x[36:]).y_pred
    assert np.unique(expected, axis=0).shape[0] > 1
    np.testing.assert_allclose(nirs4all.predict(archive, rows).y_pred, expected, rtol=0, atol=2e-6)
    with pytest.raises(ValueError, match="StandardScaler"):
        nirs4all.export_onnx_neural(fit(MinMaxScaler()), **axes)


@pytest.mark.torch
def test_export_run_on_wavelengths():
    """The names of the exported columns are the wavelengths of the training data."""
    torch = pytest.importorskip("torch", exc_type=ModuleNotFoundError)
    pytest.importorskip("onnx", exc_type=ModuleNotFoundError)
    pytest.importorskip("onnxruntime", exc_type=ModuleNotFoundError)
    from sklearn.model_selection import KFold

    bands = ["1000", "1000.5", "1002"]
    x = np.random.default_rng(3).normal(size=(24, 3))
    network = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.ReLU(), torch.nn.Linear(5, 1))
    recipe = [KFold(2), {"model": network, "train_params": {"epochs": 2, "device": "cpu", "verbose": 0}}]
    result = nirs4all.run(recipe, (pd.DataFrame(x, columns=bands), x[:, 0]), verbose=0, random_state=5, save_artifacts=False)
    axes = {"target_names": ["y"], "input_representation": "raw", "output_representation": "original"}
    archive = nirs4all.export_onnx_neural(result, feature_names=bands, **axes)
    rows = {"X": x, "profile": "onnx-neural-regression@1", "feature_names": bands, "input_representation": "raw",
            "sample_ids": [f"r{row}" for row in range(24)]}
    np.testing.assert_allclose(nirs4all.predict(archive, rows).y_pred, nirs4all.predict(result, x).y_pred, rtol=0, atol=1e-5)
    for other in (bands[::-1], list("abc")):
        with pytest.raises(ValueError, match="must match the fitted columns in order"):
            nirs4all.export_onnx_neural(result, feature_names=other, **axes)

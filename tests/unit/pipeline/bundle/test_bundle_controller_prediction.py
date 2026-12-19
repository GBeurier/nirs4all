"""Controller prediction coverage for deprecated legacy Python bundles."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from nirs4all.pipeline.bundle.generator import write_single_model_bundle
from nirs4all.pipeline.bundle.loader import BundleArtifactProvider, BundleLoader


class _ArtifactProvider:
    def __init__(self, *, folds: list[tuple[int, Any]] | None = None, single: Any | None = None):
        self.folds = folds or []
        self.single = single

    def get_fold_artifacts(self, step_idx: int, branch_path: list[int] | None = None) -> list[tuple[int, Any]]:
        return self.folds

    def get_artifacts_for_step(self, step_idx: int, branch_path: list[int] | None = None) -> list[tuple[str, Any]]:
        return [] if self.single is None else [("artifact", self.single)]


def _bare_loader(provider: _ArtifactProvider | None = None) -> BundleLoader:
    loader = BundleLoader.__new__(BundleLoader)
    loader.artifact_provider = cast(BundleArtifactProvider | None, provider)
    loader._artifact_index = {}
    loader.fold_weights = {}
    loader.trace = None
    loader._chain_data = {}
    return loader


@pytest.mark.torch
def test_legacy_bundle_routes_torch_artifact_through_framework_controller() -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.0, -1.0]]))
        model.bias.copy_(torch.tensor([0.5]))

    X = np.asarray([[1.0, 3.0], [2.0, 4.0]], dtype=np.float32)
    actual = _bare_loader()._predict_legacy_model_artifact(model, X)

    np.testing.assert_allclose(actual, np.asarray([[-0.5], [0.5]], dtype=np.float32))


@pytest.mark.torch
def test_legacy_bundle_restores_old_single_channel_cnn_input() -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(torch.nn.Conv1d(1, 1, kernel_size=1), torch.nn.Flatten())
    with torch.no_grad():
        model[0].weight.fill_(2.0)
        model[0].bias.fill_(0.5)

    X = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    actual = _bare_loader()._predict_legacy_model_artifact(model, X)

    np.testing.assert_allclose(actual, 2 * X + 0.5)


@pytest.mark.torch
def test_legacy_bundle_preserves_all_regression_targets_and_saved_channel_layout() -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(torch.nn.Conv1d(2, 2, kernel_size=1), torch.nn.Flatten())
    model._nirs4all_task_type = "regression"
    model._nirs4all_input_shape = (2, 3)
    X = np.arange(12, dtype=np.float32).reshape(2, 6)

    actual = _bare_loader()._predict_legacy_model_artifact(model, X)
    with torch.no_grad():
        expected = model(torch.from_numpy(X.reshape(2, 2, 3))).numpy()

    assert actual.shape == (2, 6)
    np.testing.assert_allclose(actual, expected)


@pytest.mark.torch
def test_serialized_legacy_cnn_bundle_replays_flat_input(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(torch.nn.Conv1d(1, 1, kernel_size=1), torch.nn.Flatten())
    model._nirs4all_task_type = "regression"
    model._nirs4all_input_shape = (1, 3)
    X = np.arange(6, dtype=np.float32).reshape(2, 3)
    path = write_single_model_bundle(model, tmp_path / "cnn.n4a")

    with torch.no_grad():
        expected = model(torch.from_numpy(X[:, None, :])).numpy()
    actual = BundleLoader(path).predict(X)

    np.testing.assert_allclose(actual, expected)


def test_legacy_bundle_preserves_sklearn_prediction_shape() -> None:
    X = np.asarray([[0.0], [1.0], [2.0]])
    model = LinearRegression().fit(X, np.asarray([1.0, 3.0, 5.0]))

    actual = _bare_loader()._predict_legacy_model_artifact(model, X)

    assert actual.shape == (3,)
    np.testing.assert_allclose(actual, model.predict(X))


@pytest.mark.parametrize("artifact_mode", ["refit", "folds", "single"])
def test_all_legacy_model_artifact_modes_use_controller_dispatch(monkeypatch: pytest.MonkeyPatch, artifact_mode: str) -> None:
    model = object()
    provider = _ArtifactProvider(
        folds=[(0, model), (1, model)] if artifact_mode == "folds" else None,
        single=model if artifact_mode == "single" else None,
    )
    loader = _bare_loader(provider)
    monkeypatch.setattr(loader, "_get_refit_model", lambda step_idx: model if artifact_mode == "refit" else None)
    calls: list[Any] = []

    def predict(artifact: Any, X: np.ndarray) -> np.ndarray:
        calls.append(artifact)
        return np.ones((len(X), 1))

    monkeypatch.setattr(loader, "_predict_legacy_model_artifact", predict)
    actual = loader._predict_model_step(np.zeros((3, 2)), 4)

    assert len(calls) == (2 if artifact_mode == "folds" else 1)
    np.testing.assert_array_equal(actual, np.ones((3, 1)))


@pytest.mark.parametrize("artifact_mode", ["folds", "single"])
def test_all_legacy_meta_model_modes_use_controller_dispatch(monkeypatch: pytest.MonkeyPatch, artifact_mode: str) -> None:
    model = object()
    provider = _ArtifactProvider(
        folds=[(0, model), (1, model)] if artifact_mode == "folds" else None,
        single=model if artifact_mode == "single" else None,
    )
    loader = _bare_loader(provider)
    monkeypatch.setattr(loader, "_predict_model_step", lambda X, step_idx, branch_path: np.ones((len(X), 1)))
    calls: list[Any] = []

    def predict(artifact: Any, X: np.ndarray) -> np.ndarray:
        calls.append(artifact)
        return np.full((len(X), 1), 2.0)

    monkeypatch.setattr(loader, "_predict_legacy_model_artifact", predict)
    meta_step = SimpleNamespace(step_index=5, metadata={"source_models": [{"step_index": 4}]})
    actual = loader._predict_meta_model(np.zeros((3, 2)), meta_step)

    assert len(calls) == (2 if artifact_mode == "folds" else 1)
    np.testing.assert_array_equal(actual, np.full((3, 1), 2.0))


@pytest.mark.parametrize("meta", [False, True])
def test_weighted_class_votes_preserve_non_numeric_labels(meta: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from sklearn.dummy import DummyClassifier

    inputs = np.ones((3, 1))
    models = [DummyClassifier(strategy="constant", constant=c).fit(inputs, ["low", "high", "low"]) for c in ["low", "high", "high"]]
    loader = _bare_loader(_ArtifactProvider(folds=list(enumerate(models))))
    loader.fold_weights = {0: 0.6, 1: 0.25, 2: 0.15}
    if meta:
        monkeypatch.setattr(loader, "_predict_model_step", lambda X, step_idx, branch_path: inputs)
        step = SimpleNamespace(step_index=5, metadata={"source_models": [{"step_index": 4}]})
        actual = loader._predict_meta_model(inputs, step)
    else:
        actual = loader._predict_model_step(inputs, 4)
    np.testing.assert_array_equal(actual, ["low", "low", "low"])

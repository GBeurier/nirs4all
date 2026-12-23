"""Verify that Torch runtime admission and cold measurement never load model state."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.pipeline.dagml.errors import DagMlUnsupported
from nirs4all.pipeline.dagml.host_dependencies import provider_files, torch_factory_provider
from nirs4all.pipeline.dagml.host_workspace import check_host_pipeline, open_host_refit
from nirs4all.pipeline.dagml.torch_estimator import DagMLTorchEstimator


def test_factory_measurement_records_the_source_without_import(tmp_path, monkeypatch):
    root = tmp_path / "factory_pkg"
    root.mkdir()
    (root / "__init__.py").write_text("raise AssertionError('package imported')\n", encoding="utf-8")
    source = root / "models.py"
    source.write_text("raise AssertionError('factory module imported')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    profile = torch_factory_provider("factory_pkg.models.make_model")
    model = DagMLTorchEstimator(factory_path="factory_pkg.models.make_model", factory_params={"width": 4}, device="cpu")
    assert check_host_pipeline([{"model": model, "refit_params": {"epochs": 4}}]) == {"torch", profile}
    assert provider_files([profile]) == {profile: str(source.resolve())}
    assert "factory_pkg" not in sys.modules
    assert "factory_pkg.models" not in sys.modules


def test_missing_factory_dependency_refuses_cold_replay_before_hydration(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    if torch.version.cuda or torch.version.hip or getattr(torch.version, "xpu", None):
        pytest.skip("a CPU build of torch is needed to measure the factory")
    name = "missing_factory_models"
    source = tmp_path / "code" / f"{name}.py"
    source.parent.mkdir()
    source.write_text(
        "from torch import nn\nfrom nirs4all.utils.backend import framework\n\n\n"
        "@framework('pytorch')\ndef make_model(input_shape, params=None):\n    return nn.Sequential(nn.Flatten(), nn.Linear(4, 1))\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(source.parent))
    x = np.random.default_rng(3).normal(size=(12, 4)).astype(np.float32)
    project = tmp_path / "project"
    model = DagMLTorchEstimator(factory_path=f"{name}.make_model", epochs=1, device="cpu")
    with nirs4all.run([KFold(2), {"model": model}], (x, x[:, 0], {"train": 10}), workspace_path=project, verbose=0, save_charts=False) as result:
        chain_id = result.best_final["chain_id"]
        expected = np.ravel(result.best_final["y_pred"])
    replayed = nirs4all.predict(data=x[10:], chain_id=chain_id, workspace_path=project, trust_host_state=True)
    np.testing.assert_allclose(np.ravel(replayed.y_pred), expected, atol=2e-6)

    source.unlink()
    sys.modules.pop(name, None)
    importlib.invalidate_caches()

    def forbid_hydration(*args, **kwargs):
        pytest.fail("unmeasured host state was hydrated")

    monkeypatch.setattr("nirs4all.pipeline.dagml.general_archive._read_general_archive", forbid_hydration)
    with pytest.raises(ValueError, match="trust_host_state=True"), open_host_refit(project, chain_id):
        pass
    with pytest.raises(ValueError, match=f"{name}.*was not found"), open_host_refit(project, chain_id, trust_host_state=True):
        pass


def test_concrete_torch_templates_are_inert_and_phase_controls_cannot_swap_dependencies(monkeypatch):
    def forbid_decode(*args, **kwargs):
        pytest.fail("measurement attempted to deserialize a Torch template")

    monkeypatch.setattr("cloudpickle.loads", forbid_decode)
    model = DagMLTorchEstimator(template_blob="declared-opaque-template", device="cpu")
    assert check_host_pipeline([model]) == {"torch"}
    with pytest.raises(ValueError, match="cannot replace the factory or template"):
        check_host_pipeline([{"model": model, "refit_params": {"template_blob": "different-template"}}])
    with pytest.raises(DagMlUnsupported, match="Torch step controls"):
        check_host_pipeline([{"model": model, "train_params": {"loss": forbid_decode}}])
    with pytest.raises(ValueError, match="requires CPU training"):
        check_host_pipeline([{"model": model, "refit_params": {"device": "cuda"}}])


def test_torch_inventory_records_the_installed_runtime():
    torch = pytest.importorskip("torch")
    if torch.version.cuda or torch.version.hip or getattr(torch.version, "xpu", None):
        with pytest.raises(ValueError, match="requires a CPU runtime"):
            provider_files(["torch"])
        return
    files = {key: Path(path) for key, path in provider_files(["torch"]).items()}
    assert files["torch-metadata"].name == "METADATA"
    assert files["torch-extension"].name.startswith("_C.")
    assert "torch_cpu" in files["torch-torch_cpu"].name
    assert files["sdk-named-torch-estimator"].name == "named_torch_estimator.py"
    assert files["sdk-torch-estimator"].name == "torch_estimator.py"
    assert all(path.is_file() for path in files.values())

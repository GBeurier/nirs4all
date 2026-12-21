"""Verify that Torch runtime admission and cold measurement never load model state."""

import json
import sys
from pathlib import Path

import pytest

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
    operations = []

    def native_workspace(path, operation, **kwargs):
        operations.append(operation)
        assert operation == "read_record"
        return {
            "workspace_id": "workspace:test",
            "revision": 7,
            "result": {"payload_json": json.dumps({"provenance": {"python_providers": ["torch-factory:no_such_package.factory"]}})},
        }

    def forbid_hydration(*args, **kwargs):
        pytest.fail("unmeasured host state was hydrated")

    monkeypatch.setattr("nirs4all_core.native_workspace", native_workspace)
    monkeypatch.setattr("nirs4all.pipeline.dagml.general_archive._read_general_archive", forbid_hydration)
    with pytest.raises(ValueError, match="trust_host_state=True"), open_host_refit(tmp_path, "run:test"):
        pass
    assert operations == []
    with pytest.raises(ValueError, match="Unmeasured installed module"), open_host_refit(tmp_path, "run:test", trust_host_state=True):
        pass
    assert operations == ["read_record"]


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

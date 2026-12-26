"""VIZ-10: installation smoke success requires the mandatory sklearn lane."""

import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nirs4all.cli import installation_test
from tests._runner_guard import forbid_pipeline_runner


def test_public_api_imports_without_pipeline_runner():
    """Require the actual package under test to load without the historical runner."""
    source = Path(installation_test.__file__).resolve().parents[2]
    script = """
import sys
sys.path.insert(0, sys.argv[1])
sys.modules["nirs4all.pipeline.runner"] = None
import nirs4all
for name in ("run", "predict", "session", "retrain", "explain"):
    assert callable(getattr(nirs4all, name)), name
"""
    subprocess.run([sys.executable, "-IB", "-c", script, str(source)], check=True)


@pytest.mark.parametrize("rows, passes", [(17, True), (0, False), (None, False)])
def test_integration_passes_only_with_predictions(monkeypatch, capsys, rows, passes):
    def run(*args, **kwargs):
        if rows is None:
            raise RuntimeError("pipeline execution is broken")
        return SimpleNamespace(predictions=SimpleNamespace(num_predictions=rows))

    monkeypatch.setattr("nirs4all.run", run)
    assert installation_test.test_integration() is passes
    assert ("PASSED" if passes else "FAILED") in capsys.readouterr().out


@pytest.mark.parametrize("failure", [None, "missing", "incompatible", "broken"])
def test_installation_checks_active_wheel_requirements_and_bindings(monkeypatch, failure):
    """Check that the wheel's active requirements control the outcome."""
    forbid_pipeline_runner(monkeypatch)
    requirements = ["nirs4all-core>=0.9,<0.10", "PyWavelets>=1.4", 'torch>=2.1; extra == "torch"']
    monkeypatch.setattr(installation_test, "check_dependency", lambda *args: (False, "Not installed"))
    monkeypatch.setattr(installation_test, "logger", MagicMock())
    imports = []

    def version(name):
        if name == "nirs4all-core":
            if failure == "missing":
                raise PackageNotFoundError(name)
            return "0.10.0" if failure == "incompatible" else "0.9.0"
        assert name == "pywavelets"
        return "1.9.0"

    def load(name):
        imports.append(name)
        if name == "nirs4all_core" and failure == "broken":
            raise OSError("missing native library")

    monkeypatch.setattr(installation_test, "metadata", SimpleNamespace(version=version, requires=lambda name: requirements))
    monkeypatch.setattr(installation_test, "importlib", SimpleNamespace(import_module=load))
    assert installation_test.test_installation() is (failure is None)
    assert imports == (["pywt"] if failure in ("missing", "incompatible") else ["nirs4all_core", "pywt"])

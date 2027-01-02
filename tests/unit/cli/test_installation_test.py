"""The two checks of the installation say what is missing."""

from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nirs4all.cli import installation_test


@pytest.mark.parametrize("rows, passes", [(17, True), (0, False), (None, False)])
def test_integration_passes_only_with_predictions(monkeypatch, capsys, rows, passes):
    def run(*args, **kwargs):
        if rows is None:
            raise RuntimeError("pipeline execution is broken")
        return SimpleNamespace(best=SimpleNamespace(predictions=lambda partition: range(rows)))

    monkeypatch.setattr("nirs4all.run", run)
    assert installation_test.test_integration() is passes
    assert ("PASSED" if passes else "FAILED") in capsys.readouterr().out


@pytest.mark.parametrize("failure", [None, "missing", "incompatible", "broken"])
def test_installation_checks_active_wheel_requirements_and_bindings(monkeypatch, failure):
    """Check that the wheel's active requirements control the outcome."""
    requirements = ["nirs4all-core>=0.9,<0.10", "scikit-learn>=1.5", 'torch>=2.1; extra == "torch"']
    monkeypatch.setattr(installation_test, "logger", MagicMock())
    imports = []

    def version(name):
        if name == "nirs4all-core":
            if failure == "missing":
                raise PackageNotFoundError(name)
            return "0.10.0" if failure == "incompatible" else "0.9.0"
        if name == "scikit-learn":
            return "1.7.2"
        raise PackageNotFoundError(name)

    def load(name):
        imports.append(name)
        if name == "nirs4all_core" and failure == "broken":
            raise OSError("missing native library")

    monkeypatch.setattr(installation_test, "metadata", SimpleNamespace(version=version, requires=lambda name: requirements, PackageNotFoundError=PackageNotFoundError))
    monkeypatch.setattr(installation_test, "importlib", SimpleNamespace(import_module=load))
    assert installation_test.test_installation() is (failure is None)
    assert imports == (["sklearn"] if failure == "missing" else ["nirs4all_core", "sklearn"])

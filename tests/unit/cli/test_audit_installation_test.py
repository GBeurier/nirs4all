"""VIZ-10: installation smoke success requires the mandatory sklearn lane."""

import builtins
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
for name in ("run", "predict", "session", "retrain", "explain", "generate"):
    assert callable(getattr(nirs4all, name)), name
"""
    subprocess.run([sys.executable, "-IB", "-c", script, str(source)], check=True)


@pytest.mark.parametrize('required_passes', [False, True])
@pytest.mark.parametrize('optional_state', ['passed', 'failed', 'unavailable'])
def test_integration_never_counts_optional_skips_as_required_success(monkeypatch, required_passes, optional_state):
    original_import = builtins.__import__

    def import_module(name, *args, **kwargs):
        if name == 'tensorflow' or name == 'optuna' and optional_state == 'unavailable':
            raise ImportError(f'{name} unavailable in smoke fixture')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', import_module)
    logger = MagicMock()
    monkeypatch.setattr(installation_test, 'logger', logger)
    runs = []

    def run(runner, *args, **kwargs):
        is_required = not runs
        runs.append(is_required)
        if is_required and not required_passes or not is_required and optional_state == 'failed':
            raise RuntimeError('pipeline execution is broken')
        return SimpleNamespace(predictions=SimpleNamespace(num_predictions=100))

    monkeypatch.setattr('nirs4all.run', run)
    assert installation_test.test_integration() is required_passes
    warnings = '\n'.join(str(call.args[0]) for call in logger.warning.call_args_list)
    successes = '\n'.join(str(call.args[0]) for call in logger.success.call_args_list)
    assert 'SKIP TensorFlow' in warnings
    assert 'PASS TensorFlow' not in successes
    if optional_state == 'unavailable':
        assert 'SKIP Optuna' in warnings
        assert 'PASS Optuna' not in successes
    if not required_passes:
        assert 'Basic pipeline functionality is working' not in successes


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

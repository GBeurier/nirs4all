from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = ROOT / "scripts" / "e2e" / "run_multimodal_roundtrip.py"
    spec = importlib.util.spec_from_file_location("run_multimodal_roundtrip", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_methods_root_honors_environment_override(tmp_path: Path) -> None:
    module = _load_module()
    configured = tmp_path / "methods"

    with mock.patch.dict(os.environ, {"NIRS4ALL_METHODS_ROOT": str(configured)}, clear=False):
        assert module._methods_root(tmp_path / "workspace") == configured.resolve()

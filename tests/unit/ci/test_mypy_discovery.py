"""Check whole-checkout discovery with repeated qualification filenames."""

import subprocess
import sys
from pathlib import Path

import pytest


def test_mypy_skips_captured_commands_but_checks_live_modules(tmp_path: Path) -> None:
    pytest.importorskip("mypy")
    config = Path(__file__).resolve().parents[3] / "pyproject.toml"
    for platform in ("linux", "windows"):
        capture = tmp_path / "qualification" / platform / "originals"
        capture.mkdir(parents=True)
        (capture / "6-run_sdk147_local_commands_v1.py").write_text("invalid syntax!\n")

    live = ["qualification/sdk148/assemble_evidence.py", "qualification/sdk149/assemble_evidence.py", "nirs4all/probe.py"]
    for name in live:
        path = tmp_path / name
        path.parent.mkdir(parents=True)
        path.write_text("value: int = 'wrong'\n")

    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--config-file", str(config), "."],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    diagnostics = result.stdout.replace("\\", "/")
    assert "originals/" not in diagnostics
    for name in live:
        assert f"{name}:1: error:" in diagnostics, diagnostics

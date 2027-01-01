"""The files that each release wrote once still open, predict the same and retrain in this version.

The files, the recorded values and the comparison live in ``core/conformance/archives``. The
other SDKs read the same files through their conformance launcher.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import n4m
import pytest

ROOT = Path(__file__).resolve().parents[2]
ARCHIVES = Path(os.environ.get("NIRS4ALL_CONFORMANCE", ROOT / "core" / "conformance")) / "archives"


def test_the_files_of_earlier_releases(tmp_path: Path) -> None:
    if not any(ARCHIVES.glob("*/expected.json")):
        pytest.skip(f"no files of an earlier release in {ARCHIVES}; NIRS4ALL_CONFORMANCE names core/conformance")
    check = ARCHIVES / "check.py"

    environment = {"N4M_LIBRARY_PATH": n4m.library_path(), **os.environ}

    def call(script: Path, *arguments: str) -> str:
        done = subprocess.run([sys.executable, str(script), *arguments], capture_output=True, text=True, check=False, cwd=tmp_path, env=environment)
        assert done.returncode == 0, done.stdout + done.stderr[-2000:]
        return done.stdout

    cases = call(check, "plan", str(tmp_path)).split()
    call(ROOT / "tests" / "conformance" / "run_scenarios.py", str(tmp_path), *cases)
    call(check, "judge", str(tmp_path), "python")

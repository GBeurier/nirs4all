"""The files that each release wrote once still open, predict the same and retrain in this version.

The files, the recorded values and the comparison live in ``conformance/archives`` of nirs4all-core. The
other SDKs read the same files through their conformance launcher.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ARCHIVES = Path(os.environ.get("NIRS4ALL_CONFORMANCE", ROOT.parent / "nirs4all-core" / "conformance")) / "archives"


def test_the_files_of_earlier_releases(tmp_path: Path) -> None:
    if not any(ARCHIVES.glob("*/expected.json")):
        pytest.skip(f"no files of an earlier release in {ARCHIVES}; NIRS4ALL_CONFORMANCE names nirs4all-core/conformance")
    check = ARCHIVES / "check.py"
    for command in ([check, "plan"], [ROOT / "tests" / "conformance" / "run_scenarios.py"], [check, "judge"]):
        host = ["python"] if command[-1] == "judge" else []
        done = subprocess.run([sys.executable, *map(str, command), str(tmp_path), *host], capture_output=True, text=True, check=False, cwd=tmp_path)
        assert done.returncode == 0, done.stdout + done.stderr[-2000:]

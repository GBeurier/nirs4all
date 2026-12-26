"""Predict with an exported model in a new process."""

import os
import subprocess
import sys
from pathlib import Path

import nirs4all


def run_cold_replay(script: str, arguments: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run ``script`` in a new Python process that shares nothing with the run that trained the model."""
    package = str(Path(nirs4all.__file__).resolve().parents[1])
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (package, os.environ.get("PYTHONPATH")))))
    return subprocess.run([sys.executable, "-B", "-c", "import nirs4all\n" + script, *arguments],
                          cwd=cwd, env=environment, capture_output=True, text=True)

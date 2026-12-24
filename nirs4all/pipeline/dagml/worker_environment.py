"""Keep generated workers on the parent's scientific package closure."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


def scientific_worker_environment(interpreter: str | None = None) -> dict[str, str]:
    """Prefer the parent's installed core packages while retaining user modules.

    ``-P -s`` removes the implicit current-directory and user-site imports in
    the child. The explicit path keeps the parent's scientific packages
    ahead of project modules and inherited ``PYTHONPATH`` entries, so a stale
    user installation cannot change the class loaded by cloudpickle.
    """
    environment = dict(os.environ)
    roots: list[str] = []
    # An explicitly different interpreter may use another Python ABI and its
    # own wheel set. Do not put this process's native packages on that path.
    if interpreter is None or os.path.abspath(interpreter) == os.path.abspath(sys.executable):
        for name in ("n4m", "nirs4all", "nirs4all_io", "dag_ml"):
            module_path = getattr(importlib.import_module(name), "__file__", None)
            if module_path is None:
                raise RuntimeError(f"{name} has no importable package location")
            roots.append(str(Path(module_path).resolve().parent.parent))
    roots.append(os.getcwd())
    roots.extend(part for part in environment.get("PYTHONPATH", "").split(os.pathsep) if part)
    environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(roots))
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def controlled_python(interpreter: str, worker_site: Path) -> list[str]:
    """Build a module launcher for one explicitly approved installed package tree.

    The caller owns trust in the interpreter and all files in the tree. Insert
    the tree as data after isolated startup, without processing .pth files,
    editable hooks, user sites or the parent's import paths. Keep the executable
    path intact even when the approved venv uses symlinks.
    """
    if not Path(interpreter).is_absolute() or not worker_site.is_absolute():
        raise ValueError("controlled workers require absolute interpreter and package paths")
    if not (worker_site / "nirs4all/pipeline/dagml/process_adapter.py").is_file():
        raise ValueError("controlled worker requires an installed nirs4all process adapter")
    bootstrap = (
        "import runpy, sys\n"
        "sys.path.append(sys.argv.pop(1))\n"
        "module = sys.argv.pop(1)\n"
        "runpy.run_module(module, run_name='__main__', alter_sys=True)\n"
    )
    return [interpreter, "-I", "-S", "-B", "-c", bootstrap, str(worker_site)]


def controlled_environment(directory: Path, cpu_threads: int) -> dict[str, str]:
    """Start a trusted CPU run with private caches and no inherited environment."""
    return {
        "PATH": os.defpath,
        "HOME": str(directory),
        "TMPDIR": str(directory),
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": str(cpu_threads),
        "OPENBLAS_NUM_THREADS": str(cpu_threads),
        "MKL_NUM_THREADS": str(cpu_threads),
    }

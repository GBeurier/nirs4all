"""Smoke tests for example plot flag semantics."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest


def _load_launcher():
    launcher = Path(__file__).resolve().parents[3] / "examples" / "ci_example_launcher.py"
    spec = spec_from_file_location("nirs4all_ci_example_launcher", launcher)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fast_mode_preserves_categorical_domains_used_by_conditions() -> None:
    """Runtime caps must not remove labels referenced by conditional axes."""
    launcher = _load_launcher()
    optimized = launcher._optimize_object(
        {
            "model_params": {
                "kernel": ["linear", "rbf", "poly"],
                "gamma": {"type": "float_log", "min": 1e-4, "max": 10.0, "when": {"kernel": ["rbf", "poly"]}},
                "degree": {"type": "int", "min": 2, "max": 4, "when": {"kernel": "poly"}},
            }
        }
    )

    assert optimized["model_params"]["kernel"] == ["linear", "rbf", "poly"]


@pytest.mark.parametrize(("solver", "expected"), [("nipals", 100), ("simpls", 500), ("kernel_algorithm", 500)])
def test_fast_mode_limits_the_iterations_of_iterative_solvers_only(solver: str, expected: int) -> None:
    """Methods refuses ``max_iter`` for a solver that does not iterate."""
    from n4m.roles import PLSRegression

    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 5))
    model = _load_launcher()._optimize_object({"model": PLSRegression(n_components=2, solver=solver)})["model"]
    assert model.get_params()["max_iter"] == expected
    model.fit(x, x[:, 0])


def test_launcher_only_skips_tabpfn_specific_environment_errors() -> None:
    launcher = _load_launcher()

    TabPFNLicenseError = type("TabPFNLicenseError", (RuntimeError,), {"__module__": "tabpfn.errors"})
    wrapped = RuntimeError("pipeline failed")
    wrapped.__cause__ = TabPFNLicenseError("license required")

    assert "TabPFNLicenseError" in launcher._qualification_skip_reason(wrapped)
    assert launcher._qualification_skip_reason(RuntimeError("real bug")) is None

    from_core = RuntimeError("python callback: TabPFN requires a one-time license acceptance to download model weights")
    assert "license acceptance required" in launcher._qualification_skip_reason(from_core)
    assert launcher._qualification_skip_reason(RuntimeError("python callback: another bug")) is None


def test_launcher_preserves_direct_script_sibling_imports(tmp_path: Path) -> None:
    """Launcher execution should expose the script directory on ``sys.path``."""
    repo_root = Path(__file__).resolve().parents[3]
    launcher = repo_root / "examples" / "ci_example_launcher.py"
    helper = tmp_path / "sibling_helper.py"
    example = tmp_path / "example.py"
    helper.write_text("VALUE = 'sibling-import-ok'\n", encoding="utf-8")
    example.write_text("from sibling_helper import VALUE\nprint(VALUE)\n", encoding="utf-8")

    env = os.environ.copy()
    env["NIRS4ALL_EXAMPLE_FAST"] = "0"
    result = subprocess.run(
        [sys.executable, str(launcher), str(example)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert result.stdout.strip() == "sibling-import-ok"


@pytest.mark.parametrize("flag", ["--plots", "--show"])
def test_example_plot_flags_generate_charts(flag: str, tmp_path: Path) -> None:
    """User examples should generate charts for both save and show requests."""
    repo_root = Path(__file__).resolve().parents[3]
    examples_dir = repo_root / "examples"
    launcher = examples_dir / "ci_example_launcher.py"
    example = Path("user/01_getting_started/U02_basic_regression.py")

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["NIRS4ALL_EXAMPLE_FAST"] = "1"
    env["NIRS4ALL_WORKSPACE"] = str(tmp_path)

    result = subprocess.run(
        [sys.executable, str(launcher), str(example), flag],
        cwd=examples_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert list((tmp_path / "charts").rglob("*.png"))

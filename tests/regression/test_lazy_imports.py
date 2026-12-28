"""Regression guard: ``import nirs4all`` must not eagerly load heavy optional deps.

matplotlib (charts) and shap (explainability, which drags numba/llvmlite) are
imported lazily — on first use, not at package import. This keeps cold-import cheap
for pure-inference users. The check runs in a subprocess because, within the test
process, another test may already have imported matplotlib/shap, which would make a
plain ``'matplotlib' in sys.modules`` assertion order-dependent and flaky.
"""
import os
import subprocess
import sys

# Heavy modules that must NOT be pulled in by a bare ``import nirs4all``.
LAZY_HEAVY_MODULES = ("nirs4all_core", "sklearn", "optuna", "torch", "tensorflow", "jax", "matplotlib", "matplotlib.pyplot", "shap", "numba", "llvmlite", "n4m")


def test_import_nirs4all_does_not_eagerly_load_matplotlib_or_shap() -> None:
    code = (
        "import sys, nirs4all\n"
        f"heavy = [m for m in {LAZY_HEAVY_MODULES!r} if m in sys.modules]\n"
        "assert nirs4all.generate_variants({'_or_': [1, 2]}) == [1, 2]\n"
        "assert 'sklearn' not in sys.modules\n"
        "print(','.join(heavy))\n"
        "sys.exit(1 if heavy else 0)\n"
    )
    # PYTHONSAFEPATH keeps the cwd off sys.path so the package resolves from its
    # install and the nirs4all/sklearn subpackage cannot shadow real sklearn.
    env = {**os.environ, "PYTHONSAFEPATH": "1"}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, (
        f"import nirs4all eagerly loaded: {result.stdout.strip()}\n{result.stderr}"
    )


def test_the_first_reads_of_public_names_can_come_from_several_threads() -> None:
    """A server imports the names on first use in its worker threads."""
    code = (
        "import threading, nirs4all\n"
        "names = list(nirs4all.__all__)\n"
        "start, errors = threading.Barrier(len(names)), []\n"
        "def read(name):\n"
        "    start.wait()\n"
        "    try:\n"
        "        getattr(nirs4all, name)\n"
        "    except BaseException as error:\n"
        "        errors.append(f'{name}: {error!r}')\n"
        "threads = [threading.Thread(target=read, args=(name,)) for name in names]\n"
        "[thread.start() for thread in threads]\n"
        "[thread.join() for thread in threads]\n"
        "assert not errors, errors\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONSAFEPATH": "1"})
    assert result.returncode == 0, result.stderr

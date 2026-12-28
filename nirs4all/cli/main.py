"""The command ``nirs4all``: the commands of Core, and the checks of the Python installation."""

import signal
import sys
from importlib.metadata import version

_CHECKS = """Usage: nirs4all <command> --option value ...

Python installation:
  --version             Show the version of nirs4all
  --test-install        Check the installed packages and their versions
  --test-integration    Fit a small pipeline

Commands of nirs4all Core:
"""


def main(args: list[str] | None = None) -> int:
    """Run one command and return its exit status. Core has all the commands except the checks of this installation."""
    if args is None:
        # Ctrl+C stops the program, also inside a command of Core, and the shell sees the status 130.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        args = sys.argv[1:]
    if args == ["--version"]:
        print(f"nirs4all {version('nirs4all')}")
        return 0
    if args in (["--test-install"], ["--test-integration"]):
        from nirs4all.core.logging import configure_logging

        from .installation_test import test_installation, test_integration

        configure_logging(verbose=1)
        return 0 if (test_installation if args == ["--test-install"] else test_integration)() else 1
    from nirs4all_core._native_pipeline import run_command

    if not args or args[0] in ("help", "--help", "-h"):
        print(_CHECKS, flush=True)
    return run_command(args)


if __name__ == "__main__":
    sys.exit(main())

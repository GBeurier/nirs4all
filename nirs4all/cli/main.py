"""
Main CLI entry point for nirs4all.
"""

import argparse
import logging
import sys


def get_version():
    """Get the current version of nirs4all."""
    try:
        # First try to get from pyproject.toml via importlib.metadata
        from importlib.metadata import version

        return version("nirs4all")
    except ImportError:
        try:
            # Fallback to package __version__
            from .. import __version__

            return __version__
        except ImportError:
            try:
                # Final fallback to pkg_resources
                import pkg_resources

                return pkg_resources.get_distribution("nirs4all").version
            except Exception:
                return "unknown"


def _show_messages():
    """Print the messages of the commands: information on stdout, warnings and errors on stderr."""
    for stream in (sys.stdout, sys.stderr):
        # The code page of Windows lacks many characters: print \u03b2, also valid in JSON, instead of failing.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    information, problems = logging.StreamHandler(sys.stdout), logging.StreamHandler(sys.stderr)
    information.addFilter(lambda record: record.levelno < logging.WARNING)
    problems.setLevel(logging.WARNING)
    commands = logging.getLogger("nirs4all.cli")
    commands.handlers[:] = [information, problems]
    commands.setLevel(logging.INFO)
    commands.propagate = False


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(prog="nirs4all", description="NIRS4ALL - Near-Infrared Spectroscopy Analysis Tool")

    parser.add_argument("-test_install", "-test-install", "--test-install", "--test_install", action="store_true", help="Test basic installation and show dependency versions")

    parser.add_argument("-test_integration", "-test-integration", "--test-integration", "--test_integration", action="store_true", help="Run integration test with sample data pipeline")

    parser.add_argument("--version", action="version", version=f"%(prog)s {get_version()}")

    # Add subcommands
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Add workspace commands
    from .commands.workspace import add_workspace_commands

    add_workspace_commands(subparsers)

    # Add artifacts commands
    from .commands.artifacts import add_artifacts_commands

    add_artifacts_commands(subparsers)

    # Add config commands
    from .commands.config import add_config_commands

    add_config_commands(subparsers)

    # Add dataset commands
    from .commands.dataset import add_dataset_commands

    add_dataset_commands(subparsers)

    # Add keyword/effect registry export command
    from .commands.keyword_registry import add_keyword_registry_command

    add_keyword_registry_command(subparsers)

    # Add robustness report artifact publication command
    from .commands.robustness_report import add_robustness_report_command

    add_robustness_report_command(subparsers)

    # Add robustness summary schema export command
    from .commands.robustness_summary_schema import add_robustness_summary_schema_command

    add_robustness_summary_schema_command(subparsers)

    # Add tuning summary schema export command
    from .commands.tuning_summary_schema import add_tuning_summary_schema_command

    add_tuning_summary_schema_command(subparsers)

    # Add tuning search-space inspection command
    from .commands.tuning_space import add_tuning_space_command

    add_tuning_space_command(subparsers)

    from .commands.results import add_results_commands

    add_results_commands(subparsers)

    from .commands.workflow import add_workflow_commands

    add_workflow_commands(subparsers)

    from .commands.tuning import add_tuning_commands

    add_tuning_commands(subparsers)

    args = parser.parse_args()

    if args.test_install or args.test_integration:
        from nirs4all.core.logging import configure_logging

        configure_logging(verbose=1)

    if args.test_install:
        from .installation_test import test_installation

        result = test_installation()
        sys.exit(0 if result else 1)
    elif args.test_integration:
        from .installation_test import test_integration

        result = test_integration()
        sys.exit(0 if result else 1)
    # Handle subcommands
    elif hasattr(args, "func"):
        _show_messages()
        try:
            args.func(args)
        except KeyboardInterrupt:
            sys.exit(130)
        except SystemExit:
            raise
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        parser.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()

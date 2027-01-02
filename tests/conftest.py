"""
Pytest configuration for nirs4all tests.

This file configures the test environment, including matplotlib backend
for headless/GUI-less test execution. Small spectral data for tests are in
tests/fixtures/spectra.py.
"""

# =============================================================================
# IMPORTANT: Set test workspace BEFORE any nirs4all imports
# This must happen at module load time, before pytest_configure
# =============================================================================
import os
import tempfile

# Create the test workspace directory immediately at module load
# This ensures it's set before any test file imports nirs4all
_TEST_WORKSPACE_DIR = tempfile.mkdtemp(prefix="nirs4all_test_")
os.environ["NIRS4ALL_WORKSPACE"] = _TEST_WORKSPACE_DIR

# Now safe to import other modules
from contextlib import suppress

# A process that loads TensorFlow before Triton, which torch needs, crashes.
with suppress(ImportError):
    import triton  # noqa: F401

import matplotlib


def pytest_configure(config):
    """
    Configure pytest environment before tests run.

    Sets matplotlib to use non-interactive 'Agg' backend to avoid
    GUI-related errors in test environments (CI/CD, headless systems).

    Args:
        config: pytest config object (required by pytest hook)
    """
    # Use non-interactive backend for all tests
    matplotlib.use('Agg')

def pytest_unconfigure(config):
    """
    Clean up after all tests complete.

    Removes the temporary workspace directory.

    Args:
        config: pytest config object (required by pytest hook)
    """
    import shutil

    shutil.rmtree(_TEST_WORKSPACE_DIR, ignore_errors=True)
    if "NIRS4ALL_WORKSPACE" in os.environ:
        del os.environ["NIRS4ALL_WORKSPACE"]

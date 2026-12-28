"""Each integration test has its own workspace."""

import pytest


@pytest.fixture(autouse=True)
def _isolated_workspace(tmp_path, monkeypatch):
    """Give each integration test its own workspace directory."""
    workspace = tmp_path / "_test_workspace"
    workspace.mkdir()
    monkeypatch.setenv("NIRS4ALL_WORKSPACE", str(workspace))

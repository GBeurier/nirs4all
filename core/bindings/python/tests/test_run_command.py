"""The command line of Core, started in the process of Python."""

import json

import pytest

from nirs4all_core import _native_pipeline

pytest.importorskip("nirs4all_core._native")


def test_a_command_writes_its_result_or_its_refusal(tmp_path, capfd):
    workspace = str(tmp_path / "results")
    assert _native_pipeline.run_command(["create_workspace", "--workspace", workspace]) == 0
    assert json.loads(capfd.readouterr().out)["project_id"] == "workspace"
    assert _native_pipeline.run_command(["workspace-runs", "--workspace", workspace]) == 0
    assert json.loads(capfd.readouterr().out) == []
    assert _native_pipeline.run_command(["create_workspace", "--workspace", workspace]) == 1
    assert "already a workspace" in capfd.readouterr().err

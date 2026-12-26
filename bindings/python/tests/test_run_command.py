"""The command line of Core, started in the process of Python."""

import json

import pytest

import nirs4all_core

pytest.importorskip("nirs4all_core._native")


def test_a_command_writes_its_result_or_its_refusal(tmp_path, capfd):
    workspace = str(tmp_path / "results")
    assert nirs4all_core.run_command(["workspace-create", "--workspace", workspace]) == 0
    assert json.loads(capfd.readouterr().out)["project_id"] == "workspace"
    assert nirs4all_core.run_command(["workspace-runs", "--workspace", workspace]) == 0
    assert json.loads(capfd.readouterr().out) == []
    assert nirs4all_core.run_command(["workspace-create", "--workspace", workspace]) == 1
    assert "already a workspace" in capfd.readouterr().err

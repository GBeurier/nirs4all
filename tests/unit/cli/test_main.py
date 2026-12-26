"""The command ``nirs4all`` starts the commands of Core and keeps the checks of this installation."""

import json
import sys
from importlib.metadata import version

import pytest

from nirs4all.cli import installation_test
from nirs4all.cli.main import main


def test_the_help_shows_the_checks_and_the_commands_of_core(capfd):
    for args in ([], ["help"], ["--help"], ["-h"]):
        assert main(args) == 0
        text = capfd.readouterr().out
        assert text.index("--test-install") < text.index("workspace-best")


def test_the_version_is_the_one_of_the_package(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["nirs4all", "--version"])
    assert main() == 0
    assert capsys.readouterr().out == f"nirs4all {version('nirs4all')}\n"


@pytest.mark.parametrize("passes", [True, False])
@pytest.mark.parametrize("check", ["install", "integration"])
def test_a_check_gives_its_result_as_exit_status(monkeypatch, check, passes):
    name = "test_installation" if check == "install" else "test_integration"
    monkeypatch.setattr(installation_test, name, lambda: passes)
    assert main([f"--test-{check}"]) == (0 if passes else 1)


def test_core_answers_and_refuses(tmp_path, capfd):
    workspace = str(tmp_path / "β")
    assert main(["workspace-create", "--workspace", workspace]) == 0
    assert json.loads(capfd.readouterr().out)["revision"] == 0
    assert main(["workspace-create", "--workspace", workspace]) == 1
    refused = capfd.readouterr()
    assert "already a workspace" in refused.err and not refused.out
    assert main(["workspace", "init", workspace]) == 1
    assert "`help` lists the commands" in capfd.readouterr().err

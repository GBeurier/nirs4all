"""The command ``nirs4all`` starts the commands of Core and keeps the checks of this installation."""

import json
import os
import signal
import subprocess
import sys
from importlib.metadata import metadata, requires, version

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


PROGRAM = [sys.executable, "-c", "import sys; from nirs4all.cli.main import main; sys.exit(main())"]


def test_a_greek_name_passes_a_console_of_windows(tmp_path):
    environment = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    for command in ("workspace-create", "workspace-runs"):
        done = subprocess.run([*PROGRAM, command, "--workspace", str(tmp_path / "βήτα")], capture_output=True, env=environment, check=True)
        assert not done.stderr
        json.loads(done.stdout)


@pytest.mark.skipif(sys.platform == "win32", reason="signals of POSIX")
def test_ctrl_c_stops_a_command_of_core(tmp_path):
    os.mkfifo(tmp_path / "recipe.json")
    process = subprocess.Popen([*PROGRAM, "recipe-check", "--input", str(tmp_path / "recipe.json")])
    try:
        with open(tmp_path / "recipe.json", "w"):  # Opens when the command reads, and gives it nothing.
            process.send_signal(signal.SIGINT)
            assert process.wait(30) == -signal.SIGINT  # A shell shows 130.
    finally:
        process.kill()


def test_no_extra_installs_the_old_workspace_converter():
    assert not {"migration", "transition"} & set(metadata("nirs4all").get_all("Provides-Extra") or [])
    assert not [name for name in requires("nirs4all") or [] if name.startswith("nirs4all-tools")]

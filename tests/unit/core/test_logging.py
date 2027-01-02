"""Messages of nirs4all: marks, levels, the file and the settings that a run keeps."""

import io
import json
import logging
import sys
import time
from datetime import datetime

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.core.logging import configure_logging, configure_run_logging, get_logger, reset_logging


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.delenv("NIRS4ALL_LOG_LEVEL", raising=False)
    reset_logging()
    yield
    reset_logging()


def test_marks_and_levels(capsys):
    logger = get_logger("script")
    assert logger.name == "nirs4all.script" and get_logger("nirs4all.data").name == "nirs4all.data"
    expected = ["[X] five", "[!] four", "[OK] three of 3", "> two", "one", "zero"]
    for verbose, count in ((0, 2), (1, 5), (2, 6)):
        configure_logging(verbose)
        logger.error("five")
        logger.warning("four")
        logger.success("three of %d", 3)
        logger.starting("two")
        logger.info("one")
        logger.debug("zero")
        assert capsys.readouterr().out.splitlines() == expected[:count]


def test_the_level_of_the_environment_wins(monkeypatch, capsys):
    monkeypatch.setenv("NIRS4ALL_LOG_LEVEL", "warning")
    configure_run_logging(2)
    get_logger("script").info("hidden")
    assert not capsys.readouterr().out
    monkeypatch.setenv("NIRS4ALL_LOG_LEVEL", "loud")
    with pytest.raises(ValueError, match="'LOUD'. Use one of DEBUG, INFO, WARNING, ERROR"):
        configure_run_logging(1)


def test_colors_on_a_terminal_only(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self):
            return True

    def shown(output, **settings):
        monkeypatch.setattr(sys, "stdout", output)
        configure_logging(**settings)
        get_logger("script").warning("low signal")
        return output.getvalue()

    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert shown(Terminal()) == "\033[33m[!] \033[0mlow signal\n"
    assert shown(Terminal(), use_colors=False) == shown(io.StringIO()) == "[!] low signal\n"
    monkeypatch.setenv("NO_COLOR", "1")
    assert shown(Terminal()) == "[!] low signal\n"


def test_a_narrow_console_replaces_the_characters_that_it_does_not_have(monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252", newline="\n"))
    configure_logging()
    get_logger("script").info("β-carotène")
    assert raw.getvalue().decode("cp1252") == "?-carotène\n"


def test_other_packages_keep_their_loggers():
    assert logging.getLoggerClass() is logging.Logger
    assert type(logging.getLogger("a_package_loaded_after_nirs4all")) is logging.Logger


def test_a_run_keeps_the_console_and_the_file_of_the_user(tmp_path, capsys):
    x = np.random.default_rng(0).normal(size=(20, 4))
    file = tmp_path / "logs" / "script.log"

    def run(**options):
        nirs4all.run([KFold(2), Ridge()], (x, x[:, 0]), workspace_path=tmp_path / "workspace", save_charts=False, **options).close()

    own = logging.StreamHandler(io.StringIO())
    logging.getLogger("nirs4all").addHandler(own)
    try:
        configure_logging(log_file=file, json_output=True)
        run(verbose=1)
        run(verbose=0)
        get_logger("script").warning("after the runs")
        lines = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        messages = [line["message"] for line in lines]
        assert [line["level"] for line in lines[-2:]] == ["INFO", "WARNING"]
        assert all(abs(datetime.fromisoformat(line["ts"]).timestamp() - time.time()) < 600 for line in lines)
        assert sum("no random_state given" in message for message in messages) == sum("Best model: Ridge" in message for message in messages) == 1 and messages[-1] == "after the runs"
        assert [json.loads(line)["message"] for line in capsys.readouterr().out.splitlines()] == messages
        assert own.stream.getvalue() == "\n".join([*messages, ""])
        with pytest.raises(nirs4all.UnsupportedRecipe, match="configure_logging"):
            run(log_file=file)
    finally:
        logging.getLogger("nirs4all").removeHandler(own)

    configure_logging()
    get_logger("script").warning("no file any more")
    assert "no file any more" not in file.read_text(encoding="utf-8")

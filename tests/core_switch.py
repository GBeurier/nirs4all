"""Count what `nirs4all.run` gives to Core in the tests.

Each request goes to Core first, and to the Python engine when Core refuses it as not supported yet. The end of the
session gives the number of tests that run entirely on Core and the refusals, the most frequent first.
`NIRS4ALL_CORE_SWITCH=1` closes the way to the Python engine: a refusal fails its test.
`NIRS4ALL_CORE_SWITCH_LOG` names a file that gets one JSON line for each request.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Any

import pytest

from nirs4all.api import core_run


class Switch:
    def __init__(self) -> None:
        self.test = ""
        self.runs: dict[str, list[str]] = {}
        self.passed: set[str] = set()
        self.run_on_core = core_run.run_on_core

    def run(self, *args: Any, **options: Any) -> Any:
        try:
            result = self.run_on_core(*args, **options)
        except core_run.UnsupportedRecipe as refusal:
            self._note(str(refusal) or "refused")
            if os.environ.get("NIRS4ALL_CORE_SWITCH"):
                pytest.fail(f"CORE {refusal}", pytrace=False)
            raise
        except Exception as error:
            self._note("", error=f"{type(error).__name__}: {error}")
            raise
        self._note("")
        return result

    def _note(self, refusal: str, **more: str) -> None:
        self.runs.setdefault(self.test, []).append(refusal)
        if path := os.environ.get("NIRS4ALL_CORE_SWITCH_LOG"):
            with open(path, "a", encoding="utf-8") as log:
                log.write(json.dumps({"test": self.test, "refusal": refusal, **more}) + "\n")

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        self.test = item.nodeid

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call" and report.passed:
            self.passed.add(report.nodeid)

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        if hasattr(session.config, "workeroutput"):  # A worker of pytest-xdist reports to the main process.
            session.config.workeroutput["core_runs"] = self.runs

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node: Any) -> None:
        for test, runs in getattr(node, "workeroutput", {}).get("core_runs", {}).items():
            self.runs.setdefault(test, []).extend(runs)

    def pytest_terminal_summary(self, terminalreporter: Any) -> None:
        if not self.runs:
            return
        ran = {test for test, runs in self.runs.items() if not any(runs)}
        refusals = Counter(re.sub(r"\d+", "#", next(filter(None, runs)))[:200] for runs in self.runs.values() if any(runs))
        write = terminalreporter.write_line
        write(f"Core: {len(self.runs)} tests call nirs4all.run, Core runs all calls of {len(ran)}, and {len(ran & self.passed)} of these pass")
        for refusal, tests in refusals.most_common(40):
            write(f"  {tests:4d}  {refusal}")


def install(config: pytest.Config) -> None:
    """Watch the calls of this session."""
    switch = Switch()
    core_run.run_on_core = switch.run
    config.pluginmanager.register(switch, "core-switch")

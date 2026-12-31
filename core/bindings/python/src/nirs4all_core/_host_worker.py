"""One Python process for each worker of ``n_jobs``.

Python computes one fit at a time in a process, and the global generators of its libraries
are those of the process. So each worker thread of Core has its own process, with its own
copy of the host of the run. It is the program of `host.py`, which first receives this copy.
"""

from __future__ import annotations

import json
import os
import pickle
import re
import subprocess
import sys
from contextlib import suppress
from multiprocessing.spawn import get_executable
from threading import Lock
from typing import Any
from weakref import finalize

from .host import read_answer, write_call

# The process does not import the main module of the caller again: that would run its script.
# It receives the classes and the functions of this module that the calls name.
_MAIN = re.compile(r"\b__main__\.(\w+)")
_START = "import pickle, sys; sys.path[:] = pickle.load(sys.stdin.buffer); from nirs4all_core.host import serve; serve(lambda: pickle.load(sys.stdin.buffer))"


class HostWorker:
    """A copy of `host` in its own process, which starts with the first call."""

    def __init__(self, host: Any) -> None:
        self.language: str = host.language
        self._host = host
        self._process: subprocess.Popen[bytes] | None = None
        self._one_call = Lock()
        self._sent: set[str] = set()

    def __call__(self, fields: str, x: Any, y: Any, state: bytes | None) -> tuple[str, bytes | None]:
        """Answer one frame of Core, as the host does."""
        with self._one_call:
            process = self._process or self._start()
            main = vars(sys.modules["__main__"])
            names = {name for name in _MAIN.findall(fields) if name in main} - self._sent
            if names:
                _ask(process, '{"action": "define"}', state=_written({name: main[name] for name in names}))
            answer = _ask(process, fields, x, y, state)
            self._sent |= names
            return answer

    def _start(self) -> subprocess.Popen[bytes]:
        host = _written(self._host)
        process = subprocess.Popen([os.fsdecode(get_executable()), "-c", _START], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._process = process
        finalize(self, _stop, process)
        try:
            _ask(process, start=pickle.dumps(sys.path) + host)
        except ValueError as error:
            raise RuntimeError(f"a worker process of `n_jobs` cannot read the operators ({error}): set `n_jobs` to 1") from error
        return process


def _written(operators: Any) -> bytes:
    try:
        import cloudpickle

        return bytes(cloudpickle.dumps(operators))
    except Exception as error:
        raise RuntimeError(f"`n_jobs` sends the operators to worker processes, and one of them cannot be sent ({type(error).__name__}: {error}): set `n_jobs` to 1, or write this operator as a class that Python can pickle") from error


def _ask(process: subprocess.Popen[bytes], fields: str = "", *blocks: Any, start: bytes = b"", state: bytes | None = None) -> tuple[str, bytes | None]:
    assert process.stdin is not None and process.stdout is not None
    try:
        if start:
            process.stdin.write(start)
            process.stdin.flush()
        else:
            write_call(process.stdin, fields, *(blocks or (None, None, state)))
        answer, block = read_answer(process.stdout)
    except (EOFError, OSError) as error:
        raise RuntimeError(f"a worker process of `n_jobs` ended with the exit code {process.wait()}: its error is above, or the memory was full and fewer workers can help") from error
    if answer.startswith('{"error"'):
        error = json.loads(answer)["error"]
        if stop := error.get("stop"):
            raise SystemExit(error["code"]) if stop == "SystemExit" else KeyboardInterrupt(error["message"].partition(": ")[2])
        name, _, text = error["message"].partition(": ")  # Core shows the class of the operator's error.
        raise type(name, (ValueError if error["refused"] else RuntimeError,), {})(text)
    return answer, block


def _stop(process: subprocess.Popen[bytes]) -> None:
    """A worker ends when its input does."""
    with suppress(OSError, subprocess.TimeoutExpired):
        process.communicate(timeout=10)
    process.kill()

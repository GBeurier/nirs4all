"""One Python process for each worker of ``n_jobs``.

Python computes one fit at a time in a process, and the global generators of its libraries
are those of the process. So each worker thread of Core has its own process, with its own
copy of the host of the run.
"""

from __future__ import annotations

import os
import pickle
import re
import signal
import subprocess
import sys
from contextlib import suppress
from multiprocessing.spawn import get_executable
from threading import Lock
from typing import Any
from weakref import finalize

# The process does not import the main module of the caller again: that would run its script.
# It receives the classes and the functions of this module that the calls name.
_MAIN = re.compile(r"\b__main__\.(\w+)")
_START = "import pickle, sys; sys.path[:] = pickle.load(sys.stdin.buffer); from nirs4all_core._host_worker import serve; serve()"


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
            defined = _written({name: main[name] for name in names}) if names else b""
            answer: tuple[str, bytes | None] = _ask(process, pickle.dumps((defined, (fields, x, y, state)), 5))
            self._sent |= names
            return answer

    def _start(self) -> subprocess.Popen[bytes]:
        host = _written(self._host)
        process = subprocess.Popen([os.fsdecode(get_executable()), "-c", _START], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self._process = process
        finalize(self, _stop, process)
        _ask(process, pickle.dumps(sys.path) + host)
        return process


def _written(operators: Any) -> bytes:
    try:
        import cloudpickle

        return bytes(cloudpickle.dumps(operators))
    except Exception as error:
        raise RuntimeError(f"`n_jobs` sends the operators to worker processes, and one of them cannot be sent ({_named(error)}): set `n_jobs` to 1, or write this operator as a class that Python can pickle") from error


def _ask(process: subprocess.Popen[bytes], message: bytes) -> Any:
    assert process.stdin is not None and process.stdout is not None
    try:
        process.stdin.write(message)
        process.stdin.flush()
        answer = pickle.load(process.stdout)
    except (EOFError, OSError, pickle.UnpicklingError) as error:
        raise RuntimeError(f"a worker process of `n_jobs` ended with the exit code {process.wait()}: its error is above, or the memory was full and fewer workers can help") from error
    if isinstance(answer, BaseException):
        raise answer
    return answer


def _stop(process: subprocess.Popen[bytes]) -> None:
    """A worker ends when its input does."""
    with suppress(OSError, subprocess.TimeoutExpired):
        process.communicate(timeout=10)
    process.kill()


def _named(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _sent(error: Exception) -> Exception:
    """The error as the caller can read it. A `ValueError` and an `ArithmeticError` refuse the rows."""
    with suppress(Exception):  # Any class can have its own way to fail here.
        if str(pickle.loads(pickle.dumps(error))) == str(error):
            return error
    kind = ValueError if isinstance(error, (ValueError, ArithmeticError)) else RuntimeError
    return kind(_named(error))


def serve() -> None:
    """The loop of the process: read a call, answer it."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # The caller stops the run.
    # What an operator prints goes to the error output, so it never mixes with the answers.
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    calls = sys.stdin.buffer
    host, answer = None, None
    try:
        host = pickle.load(calls)
    except Exception as error:  # noqa: BLE001
        answer = RuntimeError(f"a worker process of `n_jobs` cannot read the operators ({_named(error)}): set `n_jobs` to 1")
    while True:
        pickle.dump(answer, answers, 5)
        answers.flush()
        try:
            defined, call = pickle.load(calls)
        except EOFError:
            return
        assert host is not None
        try:
            if defined:
                vars(sys.modules["__main__"]).update(pickle.loads(defined))
            answer = host(*call)
        except Exception as error:  # noqa: BLE001
            answer = _sent(error)

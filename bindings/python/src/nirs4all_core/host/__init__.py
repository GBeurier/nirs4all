"""Python as a program that runs operators for Core: ``python -m nirs4all_core.host``.

Core starts it when a recipe of another language names an operator ``python:<module>.<class>``,
and `HostWorker` starts it for each worker of ``n_jobs``. It reads calls on its standard input
and writes answers on its standard output, as `docs/host_programs.md` describes them.
"""

from __future__ import annotations

import json
import os
import pickle
import platform
import signal
import struct
import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path
from typing import IO, Any

PROTOCOL = 1
ANSWER_MARK = b"N4AHOST1"
# An installed package that knows more libraries than scikit-learn gives its host here.
HOSTS = "nirs4all_core.host"


@dataclass(frozen=True)
class HostProgram:
    """The program of another language, for the ``host`` of a run or of a prediction.

    Core starts it for the operators of ``language``, as ``r:mixOmics::pls``. ``program`` is the
    path of ``Rscript`` for ``r``, of a Python for ``python``, or the ``executable`` that
    `prepare_r_runtime` and `prepare_python_runtime` give. Without it, Core takes the path in
    the variable ``NIRS4ALL_HOST_R`` or ``NIRS4ALL_HOST_PYTHON``.
    """

    language: str
    program: str | Path

    def recipe(self, value: Any) -> Any:
        """A recipe that already is text."""
        return value


def write_call(calls: IO[bytes], fields: str, x: Any = None, y: Any = None, state: bytes | None = None) -> None:
    """Send one call: four lengths, then the JSON fields and the blocks that are there."""
    parts = [fields.encode(), x, y, state]
    calls.write(struct.pack("<4q", *(-1 if part is None else len(part) for part in parts)))
    for part in parts:
        if part:
            calls.write(part)
    calls.flush()


def read_answer(answers: IO[bytes]) -> tuple[str, bytes | None]:
    """The JSON fields and the block of one answer, or an `EOFError`."""
    if _exactly(answers, len(ANSWER_MARK)) != ANSWER_MARK:
        raise EOFError("no answer")
    fields, block = struct.unpack("<2q", _exactly(answers, 16))
    return bytes(_exactly(answers, fields)).decode(), None if block < 0 else bytes(_exactly(answers, block))


def serve(find_host: Callable[[], Any]) -> None:
    """Answer the calls of Core with the host of `find_host`, until the input ends."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # The caller stops the run.
    # What an operator prints goes to the error output, so it never mixes with the answers.
    answers = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    try:
        host = find_host()
    except Exception as error:  # noqa: BLE001
        _answer(answers, *_failure(error))
        return
    _answer(answers, json.dumps({"protocol": PROTOCOL, "language": host.language, "version": f"Python {platform.python_version()}"}))
    calls = sys.stdin.buffer
    while head := calls.read(32):
        sizes = struct.unpack("<4q", head)
        fields, x, y, state = (None if size < 0 else _exactly(calls, size) for size in sizes)
        text = bytes(fields or b"").decode()
        try:
            if json.loads(text)["action"] == "define":  # Classes of the script of the caller.
                vars(sys.modules["__main__"]).update(pickle.loads(state or b""))
                _answer(answers, "{}")
            else:
                _answer(answers, *host(text, x, y, None if state is None else bytes(state)))
        except BaseException as error:  # noqa: BLE001
            _answer(answers, *_failure(error))


def _exactly(stream: IO[bytes], size: int) -> bytearray:
    """A block that a fitted model can keep and change."""
    block = bytearray(size)
    left = memoryview(block)
    while left:
        count = stream.readinto(left)  # type: ignore[attr-defined]
        if not count:
            raise EOFError("the other side stopped")
        left = left[count:]
    return block


def _answer(answers: IO[bytes], fields: str, block: bytes | None = None) -> None:
    text = fields.encode()
    answers.write(ANSWER_MARK + struct.pack("<2q", len(text), -1 if block is None else len(block)) + text)
    answers.write(block or b"")
    answers.flush()


def refusal(error: BaseException) -> tuple[bool, bool]:
    """Whether an operator refuses these rows or parameters, and whether it ends a trial with `optuna.TrialPruned`.

    A comparison goes on without what is refused. Torch and n4m raise a `RuntimeError` for a network or a method that
    these rows do not fit. A missing package or a mistake in the code stops the run, and Core reads in the text of any
    error that the memory is too small, which stops it too.
    """
    optuna = sys.modules.get("optuna")
    pruned = optuna is not None and isinstance(error, optuna.TrialPruned)
    mistake = isinstance(error, (NotImplementedError, RecursionError))
    return pruned or isinstance(error, (ValueError, ArithmeticError)) or (isinstance(error, RuntimeError) and not mistake), pruned


def _failure(error: BaseException) -> tuple[str]:
    """The answer of an operator that raised. `stop` names an error that is no `Exception`: it stops the run of the caller."""
    refused, pruned = refusal(error)
    answer = {"message": f"{type(error).__name__}: {error}", "refused": refused, "pruned": pruned}
    if not isinstance(error, Exception):
        code = getattr(error, "code", None)
        answer |= {"stop": type(error).__name__, "code": code if isinstance(code, int) else code and str(code)}
    return (json.dumps({"error": answer}),)


def installed_host() -> Any:
    """The host of the installed SDK, or the one of scikit-learn."""
    for entry in entry_points(group=HOSTS):
        return entry.load()()
    from .._sklearn_host import SklearnHost

    return SklearnHost()


def prediction_rows(datasets: list[Any], partitions: list[Any], scenario: Any = None, sources: Any = None) -> list[Any]:
    """The selected rows of each dataset for a host predictor, optionally after a change of spectra."""
    from .._native_pipeline import _invoke, _library, _record

    request = {"datasets": [_record(data) for data in datasets], "partitions": partitions, "scenario": scenario, "sources": sources}
    answer = _invoke(None, "robustness-datasets", request, methods_library=_library(None))
    return answer["datasets"]


def calibrate_points(data: Any, points: dict[str, Any], *, repetition: str | None = None, **options: Any) -> dict[str, Any]:
    """Calibrate a host prediction against its rows in a labelled dataset."""
    from .._conformal import _options
    from .._native_pipeline import _invoke, _library, _record, _warned

    request = {"dataset": _record(data), "points": points, "repetition": repetition, "options": _options(**options)}
    return _warned(_invoke(None, "conformal-pipeline", request, methods_library=_library(None), run_id="run:calibrate"))

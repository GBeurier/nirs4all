"""Messages of nirs4all: the ``logging`` module of Python with a console, an optional file and the level of a run.

Every module takes its logger with :func:`get_logger`. All loggers are below the logger ``nirs4all``, so
``logging.getLogger("nirs4all").addHandler(...)`` sends the messages anywhere else.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

_LEVELS = {"DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARNING": logging.WARNING, "ERROR": logging.ERROR}
_COLORS = {"[OK] ": "\033[32m", "> ": "\033[36m", "[!] ": "\033[33m", "[X] ": "\033[31m"}
_handlers: list[logging.Handler] = []


class Nirs4allLogger(logging.Logger):
    """A Python logger with two more messages of the level INFO."""

    def success(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Say that an operation is done."""
        if self.isEnabledFor(logging.INFO):
            self._log(logging.INFO, msg, args, extra={"mark": "[OK] "}, **kwargs)

    def starting(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Say that an operation starts."""
        if self.isEnabledFor(logging.INFO):
            self._log(logging.INFO, msg, args, extra={"mark": "> "}, **kwargs)


def get_logger(name: str) -> Nirs4allLogger:
    """Return the logger of a module, below the logger ``nirs4all``.

    Args:
        name: Usually ``__name__``.
    """
    logger = logging.getLogger(name if name.split(".")[0] == "nirs4all" else f"nirs4all.{name}")
    logger.__class__ = Nirs4allLogger
    return logger  # type: ignore[return-value]


class _TextFormatter(logging.Formatter):
    """The message after its mark, in color on a terminal."""

    def __init__(self, use_colors: bool | None) -> None:
        super().__init__()
        self.use_colors = use_colors

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        mark = getattr(record, "mark", "[X] " if record.levelno >= logging.ERROR else "[!] " if record.levelno >= logging.WARNING else "")
        colors = self.use_colors
        if colors is None:
            colors = sys.stdout.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"
        return f"{_COLORS[mark]}{mark}\033[0m{text}" if mark and colors else mark + text


class _JsonFormatter(logging.Formatter):
    """One JSON object for each message."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created).astimezone().isoformat(),
            "level": record.levelname, "logger": record.name, "message": record.getMessage(),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


class _Console(logging.Handler):
    """Write to the standard output of the moment, and replace the characters that it does not have."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
            sys.stdout.write(self.format(record).encode(encoding, "replace").decode(encoding) + "\n")
            sys.stdout.flush()
        except Exception:
            self.handleError(record)


def _set_level(verbose: int) -> None:
    name = os.environ.get("NIRS4ALL_LOG_LEVEL", "").upper()
    if name and name not in _LEVELS:
        raise ValueError(f"NIRS4ALL_LOG_LEVEL is {name!r}. Use one of {', '.join(_LEVELS)}")
    level = _LEVELS[name] if name else logging.WARNING if verbose <= 0 else logging.INFO if verbose == 1 else logging.DEBUG
    logging.getLogger("nirs4all").setLevel(level)


def configure_logging(
    verbose: int = 1,
    *,
    log_file: str | Path | None = None,
    json_output: bool = False,
    use_colors: bool | None = None,
) -> None:
    """Print the messages of nirs4all, and write them to a file on request.

    A run keeps these settings and changes the level only. The variable ``NIRS4ALL_LOG_LEVEL``
    (``DEBUG``, ``INFO``, ``WARNING`` or ``ERROR``) replaces ``verbose``, also in a run.

    Args:
        verbose: 0 for warnings and errors, 1 for information, 2 for the details.
        log_file: File that also receives the messages, after those it already has.
        json_output: Write one JSON object for each message, on the console and in the file.
        use_colors: ``None`` for colors on a terminal, unless the variable ``NO_COLOR`` is set.
    """
    reset_logging()
    _set_level(verbose)
    console = _Console()
    console.setFormatter(_JsonFormatter() if json_output else _TextFormatter(use_colors))
    _handlers.append(console)
    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file = logging.FileHandler(path, encoding="utf-8")
        file.setFormatter(_JsonFormatter() if json_output else logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        _handlers.append(file)
    root = logging.getLogger("nirs4all")
    for handler in _handlers:
        root.addHandler(handler)
    root.propagate = False


def configure_run_logging(verbose: int) -> None:
    """Set the level of a run. The console and the file of the user stay."""
    if _handlers:
        _set_level(verbose)
    else:
        configure_logging(verbose)


def reset_logging() -> None:
    """Remove the console and close the file of :func:`configure_logging`."""
    root = logging.getLogger("nirs4all")
    while _handlers:
        handler = _handlers.pop()
        root.removeHandler(handler)
        handler.close()
    root.setLevel(logging.NOTSET)
    root.propagate = True

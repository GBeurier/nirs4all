"""Look into a `.n4a` file without loading what it holds."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def inspect_n4a(path: str | Path) -> dict[str, Any]:
    """The contents of a `.n4a` file as Core lists them: its format, its members, and the parts of the model. No model is loaded.

    A file of nirs4all 1.10 that holds Python objects gives what 1.10 gave: the format and the members, under ``readability``.
    """
    from nirs4all_core import inspect_n4a_bytes, open_n4a_file

    from nirs4all.archive_1_10 import MANIFEST

    with open_n4a_file(path) as file:
        view: dict[str, Any] = file.view()
        old = any(member["path"] == MANIFEST for member in view["readability"]["manifest"]["members"])
        return view if old else inspect_n4a_bytes(file)

"""Look into a `.n4a` file without loading what it holds."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def inspect_n4a(path: str | Path) -> dict[str, Any]:
    """The contents of a `.n4a` file as Core lists them: its format, its members, and the parts of the model. No model is loaded."""
    from nirs4all_core import inspect_n4a_bytes, open_n4a_file

    with open_n4a_file(path) as file:
        return inspect_n4a_bytes(file)

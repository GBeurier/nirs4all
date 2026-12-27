"""Look into a `.n4a` file without loading what it holds."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any


def refuse_web_model(path: str | Path, manifest: Mapping[str, Any]) -> None:
    """Name the only reader of a model that nirs4all Web keeps in its own format."""
    if "nirs4all-web-host@1" in manifest.get("required_features", ()):
        raise ValueError(f"`{path}` was saved by nirs4all Web and opens only there.")


def inspect_n4a(path: str | Path) -> dict[str, Any]:
    """The contents of a `.n4a` file as Core lists them: its format, its members, and the parts of the model. No model is loaded.

    A file of nirs4all 1.10 that holds Python objects gives what 1.10 gave: the format and the members, under ``readability``.
    """
    from nirs4all_core import inspect_n4a_bytes, open_n4a_file

    from nirs4all.archive_1_10 import MANIFEST

    with open_n4a_file(path) as file:
        view: dict[str, Any] = file.view()
        manifest = view["readability"]["manifest"]
        refuse_web_model(path, manifest)
        old = any(member["path"] == MANIFEST for member in manifest["members"])
        return view if old else inspect_n4a_bytes(file)

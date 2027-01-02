"""Read a recipe as text for Core."""

import os.path
from pathlib import Path


def recipe_text(source: str | Path) -> str:
    """The text that the user gives directly or in a file."""
    return Path(source).read_bytes().decode("utf-8") if isinstance(source, Path) or _is_path(source) else source


def _is_path(source: str) -> bool:
    """Whether a text names a file. JSON and several lines are the recipe itself."""
    if "\n" in source or "\r" in source or source.lstrip().startswith(("[", "{")):
        return False
    return source.lower().endswith((".json", ".yaml", ".yml")) or os.path.exists(source)
